/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <liburing.h>
#include <pthread.h>
#include <sched.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <charconv>
#include <cstdint>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string_view>
#include <utility>

#include <kvikio/logger.hpp>

#include "experimental/http/placement/reactor_placement.hpp"

namespace kvikio::experimental::detail::http {

namespace {

constexpr int cap_sys_nice_bit     = 23;     // linux/capability.h CAP_SYS_NICE
constexpr int max_supported_cpu_id = 65535;  // bounds dynamic CPU_ALLOC size

std::atomic<bool> g_warned_empty_intersection{false};
std::atomic<bool> g_warned_priority{false};
std::atomic<bool> g_warned_iowq_aff{false};

struct cpu_set_deleter {
  void operator()(cpu_set_t* ptr) const noexcept
  {
    if (ptr != nullptr) { CPU_FREE(ptr); }
  }
};

using dynamic_cpu_set = std::unique_ptr<cpu_set_t, cpu_set_deleter>;

void warn_once(std::atomic<bool>& flag, std::string const& message) noexcept
{
  if (!flag.exchange(true, std::memory_order_relaxed)) {
    try {
      KVIKIO_LOG_WARN("%s", message.c_str());
    } catch (...) {
      // Best-effort diagnostics must not throw from noexcept placement paths.
    }
  }
  (void)message;
}

void warn_once_iowq_unsupported(int err) noexcept
{
  if (!g_warned_iowq_aff.exchange(true, std::memory_order_relaxed)) {
    try {
      KVIKIO_LOG_WARN(
        "kvikio: http: io_uring_register_iowq_aff unavailable (errno=%d); leaving io-wq affinity "
        "at default",
        err);
    } catch (...) {
      // Best-effort diagnostics must not throw from noexcept placement paths.
    }
  }
  (void)err;
}

/// Whether the calling thread's effective capability set holds `CAP_SYS_NICE`.
bool has_cap_sys_nice() noexcept
{
  try {
    for (char const* path : {"/proc/thread-self/status", "/proc/self/status"}) {
      std::ifstream in(path);
      if (!in) { continue; }
      std::string line;
      while (std::getline(in, line)) {
        constexpr std::string_view key = "CapEff:";
        if (line.compare(0, key.size(), key) != 0) { continue; }
        std::string_view hex{line};
        hex.remove_prefix(key.size());
        while (!hex.empty() && std::isspace(static_cast<unsigned char>(hex.front())) != 0) {
          hex.remove_prefix(1);
        }
        while (!hex.empty() && std::isspace(static_cast<unsigned char>(hex.back())) != 0) {
          hex.remove_suffix(1);
        }
        unsigned long long caps = 0;
        auto [ptr, ec]          = std::from_chars(hex.data(), hex.data() + hex.size(), caps, 16);
        if (ec != std::errc{} || ptr != hex.data() + hex.size()) { return false; }
        return ((caps >> cap_sys_nice_bit) & 1ULL) != 0;
      }
    }
  } catch (...) {
    return false;
  }
  return false;
}

/// Soft limit of `resource`, or `std::nullopt` when unreadable; `RLIM_INFINITY` is preserved.
std::optional<rlim_t> soft_limit(int resource) noexcept
{
  rlimit lim{};
  if (::getrlimit(resource, &lim) != 0) { return std::nullopt; }
  return lim.rlim_cur;
}

bool set_current_thread_fifo(int priority) noexcept
{
  if (priority < 1 || priority > 99) { return false; }
  sched_param param{};
  param.sched_priority = priority;
  return ::pthread_setschedparam(::pthread_self(), SCHED_FIFO, &param) == 0;
}

std::optional<int> get_current_thread_niceness() noexcept
{
  // Linux addresses individual threads via their kernel TID under PRIO_PROCESS.
  auto const tid = static_cast<::pid_t>(::syscall(SYS_gettid));
  errno          = 0;
  auto const nv  = ::getpriority(PRIO_PROCESS, static_cast<id_t>(tid));
  if (nv == -1 && errno != 0) { return std::nullopt; }
  return nv;
}

bool set_current_thread_niceness(int nice_value) noexcept
{
  if (nice_value < -20 || nice_value > 19) { return false; }
  auto const tid = static_cast<::pid_t>(::syscall(SYS_gettid));
  errno          = 0;
  return ::setpriority(PRIO_PROCESS, static_cast<id_t>(tid), nice_value) == 0;
}

std::vector<int> intersect_in_order(std::span<int const> cpus, std::vector<int> const& allowed)
{
  std::vector<int> allowed_sorted(allowed.begin(), allowed.end());
  std::sort(allowed_sorted.begin(), allowed_sorted.end());
  allowed_sorted.erase(std::unique(allowed_sorted.begin(), allowed_sorted.end()),
                       allowed_sorted.end());

  std::vector<int> out;
  out.reserve(std::min(cpus.size(), allowed_sorted.size()));
  for (int const cpu : cpus) {
    if (cpu >= 0 && std::binary_search(allowed_sorted.begin(), allowed_sorted.end(), cpu)) {
      if (std::find(out.begin(), out.end(), cpu) == out.end()) { out.push_back(cpu); }
    }
  }
  return out;
}

http_pool_placement discover_and_plan_impl(http_placement_config const& config,
                                           std::vector<int> const& inherited_cpus,
                                           discovery_roots const& roots,
                                           bool emit_warnings)
{
  std::optional<nic_topology> nic;
  try {
    if (auto const iface = select_egress_interface(config.interface, roots); iface.has_value()) {
      nic = discover_nic(*iface, roots);
    }
  } catch (...) {
    nic.reset();  // discovery failure degrades to default count, unpinned
  }
  auto plan = plan_http_reactors(config.num_reactors,
                                 config.cpus.empty() && config.pin_to_irq_cpus,
                                 nic,
                                 inherited_cpus,
                                 nic_topology::default_steered_max_cpus,
                                 emit_warnings);
  if (!config.cpus.empty()) {
    for (int cpu : config.cpus) {
      if (cpu < 0 || cpu >= CPU_SETSIZE) {
        throw std::invalid_argument("kvikio: HTTP CPU ID outside [0, CPU_SETSIZE)");
      }
    }
    plan.pin_cpus = intersect_in_order(config.cpus, inherited_cpus);
    if (plan.pin_cpus.empty()) {
      throw std::invalid_argument("kvikio: HTTP cpus have no overlap with inherited affinity");
    }
    plan.shared_mask = true;
    plan.reason      = "caller-specified CPU mask";
  }
  return http_pool_placement{std::move(nic), std::move(plan)};
}

}  // namespace

std::vector<int> get_current_thread_affinity() noexcept
{
  // Fast path for hosts with <= CPU_SETSIZE (1024) CPUs: avoids allocating the kernel mask.
  cpu_set_t stack_mask{};
  CPU_ZERO(&stack_mask);
  if (::sched_getaffinity(0, sizeof(stack_mask), &stack_mask) == 0) {
    std::vector<int> ids;
    try {
      ids.reserve(static_cast<std::size_t>(CPU_COUNT(&stack_mask)));
      for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
        if (CPU_ISSET(static_cast<std::size_t>(cpu), &stack_mask)) { ids.push_back(cpu); }
      }
    } catch (...) {
      return {};
    }
    return ids;
  }
  if (errno != EINVAL) { return {}; }

  // Fallback for kernels whose cpumask exceeds CPU_SETSIZE.
  constexpr std::size_t max_num_cpus = static_cast<std::size_t>(max_supported_cpu_id) + 1;
  for (std::size_t num_cpus = static_cast<std::size_t>(CPU_SETSIZE) * 2; num_cpus <= max_num_cpus;
       num_cpus *= 2) {
    dynamic_cpu_set mask{CPU_ALLOC(num_cpus)};
    if (!mask) { return {}; }
    auto const size = CPU_ALLOC_SIZE(num_cpus);
    CPU_ZERO_S(size, mask.get());
    if (::sched_getaffinity(0, size, mask.get()) == 0) {
      std::vector<int> ids;
      try {
        ids.reserve(static_cast<std::size_t>(CPU_COUNT_S(size, mask.get())));
        for (std::size_t cpu = 0; cpu < num_cpus; ++cpu) {
          if (CPU_ISSET_S(cpu, size, mask.get())) { ids.push_back(static_cast<int>(cpu)); }
        }
      } catch (...) {
        return {};
      }
      return ids;
    }
    if (errno != EINVAL) { return {}; }
  }
  return {};
}

bool set_current_thread_affinity(std::span<int const> cpu_ids) noexcept
{
  if (cpu_ids.empty()) { return false; }
  int max_cpu = -1;
  for (int const cpu : cpu_ids) {
    if (cpu < 0 || cpu > max_supported_cpu_id) { return false; }
    if (cpu > max_cpu) { max_cpu = cpu; }
  }
  if (max_cpu < CPU_SETSIZE) {
    cpu_set_t mask{};
    CPU_ZERO(&mask);
    for (int const cpu : cpu_ids) {
      CPU_SET(static_cast<std::size_t>(cpu), &mask);
    }
    return ::sched_setaffinity(0, sizeof(mask), &mask) == 0;
  }
  auto const num_cpus = static_cast<std::size_t>(max_cpu) + 1;
  dynamic_cpu_set mask{CPU_ALLOC(num_cpus)};
  if (!mask) { return false; }
  auto const size = CPU_ALLOC_SIZE(num_cpus);
  CPU_ZERO_S(size, mask.get());
  for (int const cpu : cpu_ids) {
    CPU_SET_S(static_cast<std::size_t>(cpu), size, mask.get());
  }
  return ::sched_setaffinity(0, size, mask.get()) == 0;
}

std::vector<int> compute_iowq_cpus(std::span<int const> inherited_cpus,
                                   std::span<int const> pin_cpus)
{
  std::vector<int> excluded(pin_cpus.begin(), pin_cpus.end());
  std::sort(excluded.begin(), excluded.end());
  excluded.erase(std::unique(excluded.begin(), excluded.end()), excluded.end());

  std::vector<int> out;
  out.reserve(inherited_cpus.size());
  for (int const cpu : inherited_cpus) {
    if (cpu < 0) { continue; }
    if (!std::binary_search(excluded.begin(), excluded.end(), cpu)) { out.push_back(cpu); }
  }
  std::sort(out.begin(), out.end());
  out.erase(std::unique(out.begin(), out.end()), out.end());
  return out;
}

http_pool_plan plan_http_reactors(std::size_t configured_num_reactors,
                                  bool pin_to_irq_cpus,
                                  std::optional<nic_topology> const& nic,
                                  std::vector<int> const& inherited_cpus,
                                  std::size_t steered_max_cpus_per_irq,
                                  bool emit_warnings)
{
  http_pool_plan plan;
  bool const steered = nic.has_value() && nic->irqs_steered(steered_max_cpus_per_irq);
  std::string const nic_state =
    !nic.has_value()
      ? "no NIC information"
      : (steered
           ? "nic " + nic->interface + " IRQs steered to CPUs " + format_cpu_list(nic->irq_cpus)
           : "nic " + nic->interface + " IRQs not steered to a strict subset of " +
               (nic->numa_node < 0 ? std::string{"unknown numa node"}
                                   : "numa node " + std::to_string(nic->numa_node)) +
               " CPUs");

  if (!steered) {
    plan.configured   = configured_num_reactors > 0;
    plan.num_reactors = plan.configured ? configured_num_reactors : default_http_num_reactors;
    plan.reason =
      nic_state + (plan.configured ? "; configured count" : "; default count") + ", unpinned";
    return plan;
  }

  auto const usable = intersect_in_order(nic->irq_cpus, inherited_cpus);
  bool const pin    = pin_to_irq_cpus && !usable.empty();
  std::string why_unpinned;
  if (!pin_to_irq_cpus) {
    why_unpinned = "pin_to_irq_cpus off";
  } else if (usable.empty()) {
    why_unpinned = inherited_cpus.empty()
                     ? "inherited affinity unavailable"
                     : "IRQ CPUs outside the inherited affinity " + format_cpu_list(inherited_cpus);
    if (emit_warnings) {
      warn_once(g_warned_empty_intersection,
                "kvikio: http: " + why_unpinned + "; reactors left unpinned");
    }
  }

  if (configured_num_reactors == 0) {
    plan.from_irqs    = true;
    plan.num_reactors = pin ? usable.size() : nic->irq_cpus.size();
    if (pin) { plan.pin_cpus = usable; }
    plan.reason = nic_state + "; one reactor per IRQ CPU";
    if (pin && usable.size() < nic->irq_cpus.size()) {
      plan.reason += " within the inherited affinity " + format_cpu_list(inherited_cpus);
    }
  } else {
    plan.configured   = true;
    plan.num_reactors = configured_num_reactors;
    if (pin) {
      plan.pin_cpus.reserve(configured_num_reactors);
      for (std::size_t i = 0; i < configured_num_reactors; ++i) {
        plan.pin_cpus.push_back(usable[i % usable.size()]);
      }
    }
    plan.reason = nic_state + "; configured count" + (pin ? ", pinned round-robin" : "");
  }
  plan.reason += pin ? "" : ", unpinned (" + why_unpinned + ")";
  return plan;
}

http_pool_plan plan_http_reactors(std::size_t configured_num_reactors,
                                  bool pin_to_irq_cpus,
                                  std::optional<nic_topology> const& nic)
{
  return plan_http_reactors(
    configured_num_reactors, pin_to_irq_cpus, nic, get_current_thread_affinity());
}

http_pool_placement discover_and_plan_http_reactors(http_placement_config const& config,
                                                    std::vector<int> const& inherited_cpus,
                                                    discovery_roots const& roots)
{
  return discover_and_plan_impl(config, inherited_cpus, roots, /*emit_warnings=*/true);
}

http_pool_placement discover_and_plan_http_reactors(http_placement_config const& config,
                                                    discovery_roots const& roots)
{
  return discover_and_plan_http_reactors(config, get_current_thread_affinity(), roots);
}

std::vector<int> planned_http_reactor_cpus(http_placement_config const& config,
                                           std::vector<int> const& inherited_cpus,
                                           discovery_roots const& roots)
{
  if (config.cpus.empty() && !config.pin_to_irq_cpus) { return {}; }
  auto cpus =
    discover_and_plan_impl(config, inherited_cpus, roots, /*emit_warnings=*/false).plan.pin_cpus;
  std::sort(cpus.begin(), cpus.end());
  cpus.erase(std::unique(cpus.begin(), cpus.end()), cpus.end());
  return cpus;
}

std::vector<int> planned_http_reactor_cpus(http_placement_config const& config,
                                           discovery_roots const& roots)
{
  if (config.cpus.empty() && !config.pin_to_irq_cpus) { return {}; }
  return planned_http_reactor_cpus(config, get_current_thread_affinity(), roots);
}

reactor_priority raise_reactor_priority() noexcept
{
  reactor_priority result;
  try {
    bool const cap      = has_cap_sys_nice();
    auto const rt_limit = soft_limit(RLIMIT_RTPRIO).value_or(0);

    // First try SCHED_FIFO at the ceiling CAP_SYS_NICE or RLIMIT_RTPRIO permits.
    int const fifo_max = ::sched_get_priority_max(SCHED_FIFO);
    if (fifo_max > 0 && (cap || rt_limit > 0)) {
      int const prio =
        cap || rt_limit == RLIM_INFINITY
          ? fifo_max
          : static_cast<int>(std::min<rlim_t>(rt_limit, static_cast<rlim_t>(fifo_max)));
      // Pre-format before the syscall so a bad_alloc cannot discard achieved/value after OS
      // scheduling policy has already changed.
      std::string desc = "SCHED_FIFO " + std::to_string(prio);
      if (set_current_thread_fifo(prio)) {
        result.achieved    = reactor_priority::kind::realtime_fifo;
        result.value       = prio;
        result.description = std::move(desc);
        return result;
      }
    }

    // Fall back to the lowest permitted nice value: -20 with CAP_SYS_NICE, else 20 - RLIMIT_NICE.
    auto const nice_limit = soft_limit(RLIMIT_NICE).value_or(0);
    int target            = 20;
    if (cap || nice_limit == RLIM_INFINITY || nice_limit >= 40) {
      target = -20;
    } else {
      target = 20 - static_cast<int>(nice_limit);
    }
    target            = std::clamp(target, -20, 19);
    auto const before = get_current_thread_niceness();
    if (before && target < *before) {
      std::string desc = "nice " + std::to_string(target);
      if (set_current_thread_niceness(target)) {
        result.achieved    = reactor_priority::kind::nice;
        result.value       = target;
        result.description = std::move(desc);
        return result;
      }
    }

    result.description =
      std::string{"default ("} + (cap ? "CAP_SYS_NICE" : "no CAP_SYS_NICE") + ", RLIMIT_RTPRIO " +
      (rt_limit == RLIM_INFINITY ? std::string{"unlimited"} : std::to_string(rt_limit)) +
      ", RLIMIT_NICE " +
      (nice_limit == RLIM_INFINITY ? std::string{"unlimited"} : std::to_string(nice_limit)) + ")";
    warn_once(g_warned_priority, "kvikio: http: reactor priority left at " + result.description);
  } catch (...) {
    // Guaranteed noexcept recovery: empty description renders as "default" in describe_http_pool().
    result.achieved = reactor_priority::kind::unchanged;
    result.value    = 0;
    result.description.clear();
  }
  return result;
}

reactor_placement apply_reactor_thread_placement(http_pool_plan const& plan,
                                                 std::size_t reactor_index,
                                                 bool raise_priority) noexcept
{
  reactor_placement placed;
  try {
    if (plan.shared_mask || reactor_index < plan.pin_cpus.size()) {
      auto const inherited = get_current_thread_affinity();
      auto const pins      = std::span<int const>{plan.pin_cpus};
      // A worker may inherit a narrower mask than the planning thread.
      auto const target =
        plan.shared_mask ? intersect_in_order(pins, inherited) : std::vector<int>{};
      auto const mask =
        plan.shared_mask ? std::span<int const>{target} : pins.subspan(reactor_index, 1);
      if (!mask.empty() &&
          (plan.shared_mask ||
           std::find(inherited.begin(), inherited.end(), mask.front()) != inherited.end()) &&
          set_current_thread_affinity(mask)) {
        placed.cpu       = mask.size() == 1 ? mask.front() : -1;
        placed.pinned    = true;
        placed.iowq_cpus = compute_iowq_cpus(inherited, pins);
        if (placed.iowq_cpus.empty()) {
          warn_once(g_warned_iowq_aff,
                    "kvikio: http: no spare CPUs for io-wq, retaining inherited affinity");
        }
      }
    }
    if (!placed.pinned) {
      placed.priority.description = "default (unpinned)";
    } else if (raise_priority) {
      placed.priority = raise_reactor_priority();
    } else {
      placed.priority.description = "default (raise_reactor_priority off)";
    }
  } catch (...) {
    // Keep any pin that already succeeded; leave io-wq on the thread's mask and priority unchanged.
    placed.iowq_cpus.clear();
    placed.priority.achieved = reactor_priority::kind::unchanged;
    placed.priority.value    = 0;
    placed.priority.description.clear();
  }
  return placed;
}

bool register_iowq_affinity(io_uring* ring, std::span<int const> iowq_cpus) noexcept
{
  if (ring == nullptr || iowq_cpus.empty()) { return false; }

  int max_cpu = -1;
  for (int const cpu : iowq_cpus) {
    if (cpu >= 0 && cpu <= max_supported_cpu_id && cpu > max_cpu) { max_cpu = cpu; }
  }
  if (max_cpu < 0) { return false; }

  int rc = 0;
  if (max_cpu < CPU_SETSIZE) {
    cpu_set_t mask{};
    CPU_ZERO(&mask);
    for (int const cpu : iowq_cpus) {
      if (cpu >= 0 && cpu <= max_supported_cpu_id) {
        CPU_SET(static_cast<std::size_t>(cpu), &mask);
      }
    }
    rc = ::io_uring_register_iowq_aff(ring, sizeof(mask), &mask);
  } else {
    auto const num_cpus = static_cast<std::size_t>(max_cpu) + 1;
    dynamic_cpu_set mask{CPU_ALLOC(num_cpus)};
    if (!mask) { return false; }
    auto const size = CPU_ALLOC_SIZE(num_cpus);
    CPU_ZERO_S(size, mask.get());
    for (int const cpu : iowq_cpus) {
      if (cpu >= 0 && cpu <= max_supported_cpu_id) {
        CPU_SET_S(static_cast<std::size_t>(cpu), size, mask.get());
      }
    }
    rc = ::io_uring_register_iowq_aff(ring, size, mask.get());
  }

  return handle_iowq_affinity_result(rc);
}

bool handle_iowq_affinity_result(int rc) noexcept
{
  if (rc == 0) { return true; }
  if (rc == -EINVAL || rc == -ENOSYS) {
    warn_once_iowq_unsupported(-rc);
    return false;
  }
  try {
    KVIKIO_LOG_DEBUG(
      "kvikio: http: io_uring_register_iowq_aff failed (errno=%d); leaving io-wq affinity at "
      "default",
      -rc);
  } catch (...) {
    // Best-effort diagnostics must not throw from noexcept placement paths.
  }
  return false;
}

std::string describe_http_pool(http_pool_plan const& plan,
                               std::optional<nic_topology> const& nic,
                               reactor_priority const& priority)
{
  std::string out = "http: " + std::to_string(plan.num_reactors) + " reactors (" +
                    (plan.from_irqs ? "from_irqs" : (plan.configured ? "configured" : "default")) +
                    "), ";
  if (nic) {
    out += "nic " + nic->interface + " numa " + std::to_string(nic->numa_node) + " mtu " +
           std::to_string(nic->mtu) + " queues " + std::to_string(nic->rx_queues) + " irqs ";
    std::vector<int> irqs;
    irqs.reserve(nic->queue_irqs.size());
    for (auto const& irq : nic->queue_irqs) {
      irqs.push_back(irq.irq);
    }
    out += (irqs.empty() ? std::string{"none"} : format_cpu_list(irqs)) + " on cpus " +
           (nic->irq_cpus.empty() ? std::string{"none"} : format_cpu_list(nic->irq_cpus));
  } else {
    out += "nic unknown";
  }
  out += " pinned " + (plan.pin_cpus.empty() ? std::string{"no"} : format_cpu_list(plan.pin_cpus)) +
         " prio " + (priority.description.empty() ? std::string{"default"} : priority.description) +
         "; " + plan.reason;
  return out;
}

void reset_placement_warnings_for_testing() noexcept
{
  g_warned_empty_intersection.store(false, std::memory_order_relaxed);
  g_warned_priority.store(false, std::memory_order_relaxed);
  g_warned_iowq_aff.store(false, std::memory_order_relaxed);
}

}  // namespace kvikio::experimental::detail::http
