/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <liburing.h>
#include <pthread.h>
#include <sched.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <sys/utsname.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <locale>
#include <memory>
#include <numeric>
#include <optional>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include <gtest/gtest.h>

#include <kvikio/logger.hpp>

#include "experimental/http/net/uring_transport.hpp"
#include "experimental/http/placement/net_topology.hpp"
#include "experimental/http/placement/reactor_placement.hpp"

using namespace kvikio::experimental::detail::http;
namespace fs = std::filesystem;

namespace {

/// Synthetic host directory tree containing `sys/` and `proc/` subtrees for offline tests.
class FakeHost {
 public:
  FakeHost()
  {
    static std::atomic<int> counter{0};
    _root = fs::temp_directory_path() / ("kvikio_http_placement_" + std::to_string(::getpid()) +
                                         "_" + std::to_string(counter.fetch_add(1)));
    fs::remove_all(_root);
    fs::create_directories(_root);
  }

  ~FakeHost()
  {
    std::error_code ec;
    fs::remove_all(_root, ec);
  }

  FakeHost(FakeHost const&)            = delete;
  FakeHost& operator=(FakeHost const&) = delete;

  [[nodiscard]] discovery_roots roots() const { return {_root, _root}; }

  void write(std::string const& rel, std::string const& content) const
  {
    auto const path = _root / rel;
    fs::create_directories(path.parent_path());
    std::ofstream(path) << content;
  }

  void node(int id, std::string const& cpulist) const
  {
    write("sys/devices/system/node/node" + std::to_string(id) + "/cpulist", cpulist + "\n");
  }

  void online(std::string const& cpulist) const
  {
    write("sys/devices/system/cpu/online", cpulist + "\n");
  }

  void nic(std::string const& ifname,
           std::string const& pci,
           int numa,
           int mtu,
           int num_queues,
           std::optional<std::vector<int>> const& msi_irqs) const
  {
    auto const dev = _root / "sys/devices/pci0000:00" / pci;
    fs::create_directories(dev);
    write("sys/devices/pci0000:00/" + pci + "/numa_node", std::to_string(numa) + "\n");
    if (msi_irqs) {
      fs::create_directories(dev / "msi_irqs");
      for (int const irq : *msi_irqs) {
        write("sys/devices/pci0000:00/" + pci + "/msi_irqs/" + std::to_string(irq), "msix\n");
      }
    }
    auto const if_dir = _root / "sys/class/net" / ifname;
    fs::create_directories(if_dir);
    fs::create_symlink(dev, if_dir / "device");
    write("sys/class/net/" + ifname + "/mtu", std::to_string(mtu) + "\n");
    for (int queue = 0; queue < num_queues; ++queue) {
      fs::create_directories(if_dir / "queues" / ("rx-" + std::to_string(queue)));
      fs::create_directories(if_dir / "queues" / ("tx-" + std::to_string(queue)));
    }
  }

  void irq(int irq_num,
           std::string const& name,
           std::string const& smp,
           std::string const& effective)
  {
    _interrupts +=
      std::to_string(irq_num) + ":          5          7  IR-PCI-MSI 1-edge      " + name + "\n";
    write("proc/interrupts", "           CPU0       CPU1\n" + _interrupts);
    write("proc/irq/" + std::to_string(irq_num) + "/smp_affinity_list", smp + "\n");
    if (!effective.empty()) {
      write("proc/irq/" + std::to_string(irq_num) + "/effective_affinity_list", effective + "\n");
    }
  }

 private:
  fs::path _root;
  std::string _interrupts;
};

template <typename AffinityFn>
void setup_eight_queue_host(FakeHost& host, AffinityFn effective)
{
  host.online("0-95");
  host.node(0, "0-47");
  host.node(1, "48-95");
  std::vector<int> msi{99};
  for (int queue = 0; queue < 8; ++queue) {
    msi.push_back(100 + queue);
  }
  host.nic("ens5", "0000:00:05.0", 0, 9001, 8, msi);
  host.irq(99, "ens5", "0-95", "3");  // bare interface misc vector
  for (int queue = 0; queue < 8; ++queue) {
    host.irq(100 + queue, "ens5-TxRx-" + std::to_string(queue), effective(queue), effective(queue));
  }
}

std::vector<int> iota_cpus(int first, int count)
{
  std::vector<int> cpus(static_cast<std::size_t>(count));
  std::iota(cpus.begin(), cpus.end(), first);
  return cpus;
}

nic_topology make_nic(std::vector<std::vector<int>> const& per_queue_cpus,
                      std::vector<int> node_cpus)
{
  nic_topology nic;
  nic.interface   = "ens5";
  nic.pci_address = "0000:00:05.0";
  nic.numa_node   = 0;
  nic.mtu         = 9001;
  nic.rx_queues   = static_cast<unsigned>(per_queue_cpus.size());
  nic.tx_queues   = nic.rx_queues;
  std::vector<int> all;
  for (std::size_t queue = 0; queue < per_queue_cpus.size(); ++queue) {
    nic.queue_irqs.push_back(nic_queue_irq{100 + static_cast<int>(queue),
                                           static_cast<int>(queue),
                                           per_queue_cpus[queue],
                                           per_queue_cpus[queue]});
    all.insert(all.end(), per_queue_cpus[queue].begin(), per_queue_cpus[queue].end());
  }
  std::sort(all.begin(), all.end());
  all.erase(std::unique(all.begin(), all.end()), all.end());
  nic.irq_cpus  = std::move(all);
  nic.node_cpus = std::move(node_cpus);
  return nic;
}

nic_topology steered_nic()
{
  std::vector<std::vector<int>> per_queue;
  for (int queue = 0; queue < 8; ++queue) {
    per_queue.push_back({queue});
  }
  return make_nic(per_queue, iota_cpus(0, 48));
}

nic_topology spread_nic()
{
  return make_nic(std::vector<std::vector<int>>(8, iota_cpus(0, 48)), iota_cpus(0, 48));
}

std::optional<rlim_t> get_soft_limit(int resource)
{
  rlimit lim{};
  if (::getrlimit(resource, &lim) != 0) { return std::nullopt; }
  return lim.rlim_cur;
}

bool thread_has_cap_sys_nice()
{
  std::ifstream in("/proc/self/status");
  std::string line;
  while (std::getline(in, line)) {
    if (line.rfind("CapEff:", 0) == 0) {
      return ((std::stoull(line.substr(7), nullptr, 16) >> 23) & 1ULL) != 0;
    }
  }
  return false;
}

std::optional<std::pair<int, int>> get_current_sched()
{
  int policy = 0;
  sched_param param{};
  if (::pthread_getschedparam(::pthread_self(), &policy, &param) != 0) { return std::nullopt; }
  return std::pair{policy, param.sched_priority};
}

std::optional<int> get_current_nice()
{
  auto const tid = static_cast<::pid_t>(::syscall(SYS_gettid));
  errno          = 0;
  int const nv   = ::getpriority(PRIO_PROCESS, static_cast<id_t>(tid));
  if (nv == -1 && errno != 0) { return std::nullopt; }
  return nv;
}

#if KVIKIO_LOG_ACTIVE_LEVEL <= RAPIDS_LOGGER_LOG_LEVEL_WARN
class ScopedLogCapture {
 public:
  ScopedLogCapture() : _logger(kvikio::default_logger()), _prev_level(_logger.level())
  {
    _sink = std::make_shared<rapids_logger::ostream_sink_mt>(_stream, /*force_flush=*/true);
    _logger.sinks().push_back(_sink);
    _logger.set_level(rapids_logger::level_enum::warn);
  }

  ~ScopedLogCapture()
  {
    _logger.flush();
    _logger.set_level(_prev_level);
    _logger.sinks().pop_back();
  }

  ScopedLogCapture(ScopedLogCapture const&)            = delete;
  ScopedLogCapture& operator=(ScopedLogCapture const&) = delete;

  [[nodiscard]] std::size_t count_occurrences(std::string_view needle)
  {
    _logger.flush();
    auto const text   = _stream.str();
    std::size_t count = 0;
    std::size_t pos   = 0;
    while ((pos = text.find(needle, pos)) != std::string::npos) {
      ++count;
      pos += needle.size();
    }
    return count;
  }

 private:
  std::ostringstream _stream;
  rapids_logger::logger& _logger;
  rapids_logger::level_enum _prev_level;
  rapids_logger::sink_ptr _sink;
};
#endif

struct RingGuard {
  io_uring* ring{nullptr};
  ~RingGuard()
  {
    if (ring != nullptr) { ::io_uring_queue_exit(ring); }
  }
};

struct IowqAffWrapState {
  std::size_t calls{0};
  io_uring* last_ring{nullptr};
  std::size_t last_cpusz{0};
  std::vector<int> last_cpus;
  std::optional<int> forced_rc;  // nullopt => pass through to real liburing call
};

IowqAffWrapState* g_iowq_wrap = nullptr;

struct ScopedIowqWrap {
  IowqAffWrapState state;
  explicit ScopedIowqWrap(std::optional<int> forced_rc = std::nullopt)
  {
    state.forced_rc = forced_rc;
    g_iowq_wrap     = &state;
  }
  ~ScopedIowqWrap() { g_iowq_wrap = nullptr; }
  ScopedIowqWrap(ScopedIowqWrap const&)            = delete;
  ScopedIowqWrap& operator=(ScopedIowqWrap const&) = delete;
};

bool kernel_at_least(int want_major, int want_minor)
{
  utsname uts{};
  if (::uname(&uts) != 0) { return false; }
  int major = 0;
  int minor = 0;
  if (std::sscanf(uts.release, "%d.%d", &major, &minor) != 2) { return false; }
  return major > want_major || (major == want_major && minor >= want_minor);
}

struct CommaNumPunct : std::numpunct<char> {
  char do_thousands_sep() const override { return ','; }
  std::string do_grouping() const override { return "\3"; }
};

struct ScopedGroupingLocale {
  std::locale prev;
  ScopedGroupingLocale()
    : prev(std::locale::global(std::locale(std::locale::classic(), new CommaNumPunct)))
  {
  }
  ~ScopedGroupingLocale() { std::locale::global(prev); }
  ScopedGroupingLocale(ScopedGroupingLocale const&)            = delete;
  ScopedGroupingLocale& operator=(ScopedGroupingLocale const&) = delete;
};

}  // namespace

extern "C" int __real_io_uring_register_iowq_aff(io_uring* ring,
                                                 std::size_t cpusz,
                                                 cpu_set_t const* mask);
extern "C" int __wrap_io_uring_register_iowq_aff(io_uring* ring,
                                                 std::size_t cpusz,
                                                 cpu_set_t const* mask)
{
  if (g_iowq_wrap != nullptr) {
    ++g_iowq_wrap->calls;
    g_iowq_wrap->last_ring  = ring;
    g_iowq_wrap->last_cpusz = cpusz;
    g_iowq_wrap->last_cpus.clear();
    if (mask != nullptr) {
      std::size_t const num_bits = cpusz * 8;
      for (std::size_t cpu = 0; cpu < num_bits; ++cpu) {
        if (CPU_ISSET_S(cpu, cpusz, mask)) {
          g_iowq_wrap->last_cpus.push_back(static_cast<int>(cpu));
        }
      }
    }
    if (g_iowq_wrap->forced_rc.has_value()) { return *g_iowq_wrap->forced_rc; }
  }
  return __real_io_uring_register_iowq_aff(ring, cpusz, mask);
}

// ============================================================================
// net_topology tests
// ============================================================================

TEST(HttpNetTopologyTest, parse_and_format_cpu_list)
{
  EXPECT_EQ(parse_cpu_list("0-3,8,10-11\n"), (std::vector<int>{0, 1, 2, 3, 8, 10, 11}));
  EXPECT_EQ(parse_cpu_list("5"), (std::vector<int>{5}));
  EXPECT_EQ(parse_cpu_list("8,0-1,1"), (std::vector<int>{0, 1, 8}));
  EXPECT_EQ(parse_cpu_list("0-7:2/4"), (std::vector<int>{0, 1, 4, 5}));
  EXPECT_EQ(parse_cpu_list("2048-2050,4096"), (std::vector<int>{2048, 2049, 2050, 4096}));
  EXPECT_EQ(parse_cpu_list("0-8191:1/4096"), (std::vector<int>{0, 4096}));

  // Repeated large ranges use the bounded bitmap path and deduplicate cleanly.
  auto const large = parse_cpu_list("0-5000,0-5000");
  ASSERT_EQ(large.size(), 5001U);
  EXPECT_EQ(large.front(), 0);
  EXPECT_EQ(large.back(), 5000);

  // Malformed inputs, trailing commas, overflows, and out-of-bound ranges.
  EXPECT_TRUE(parse_cpu_list("").empty());
  EXPECT_TRUE(parse_cpu_list("   \n").empty());
  EXPECT_TRUE(parse_cpu_list("3-1").empty());
  EXPECT_TRUE(parse_cpu_list("a").empty());
  EXPECT_TRUE(parse_cpu_list("1,,2").empty());
  EXPECT_TRUE(parse_cpu_list("0-3,").empty());
  EXPECT_TRUE(parse_cpu_list(",0").empty());
  EXPECT_TRUE(parse_cpu_list("0-1-2").empty());
  EXPECT_TRUE(parse_cpu_list("-1").empty());
  EXPECT_TRUE(parse_cpu_list("0-7:0/4").empty());
  EXPECT_TRUE(parse_cpu_list("0-7:5/4").empty());
  EXPECT_TRUE(parse_cpu_list("0-7:2/0").empty());
  EXPECT_TRUE(parse_cpu_list("0-7:2").empty());
  EXPECT_TRUE(parse_cpu_list("0-70000").empty());
  EXPECT_TRUE(parse_cpu_list("99999999999999999999").empty());

  EXPECT_EQ(format_cpu_list({5, 0, 1, 2, 8, 9, 2}), "0-2,5,8-9");
  EXPECT_EQ(format_cpu_list({1024}), "1024");
  EXPECT_EQ(parse_cpu_list(format_cpu_list({1024, 1025, 2048})),
            (std::vector<int>{1024, 1025, 2048}));
  EXPECT_TRUE(format_cpu_list({}).empty());
  int const max_int = std::numeric_limits<int>::max();
  EXPECT_EQ(format_cpu_list({max_int - 1, max_int}),
            std::to_string(max_int - 1) + "-" + std::to_string(max_int));

  // Locale-independent formatting: thousands separators must never appear in CPU lists.
  {
    ScopedGroupingLocale grouping_locale;
    EXPECT_EQ(format_cpu_list({1024}), "1024");
    EXPECT_EQ(format_cpu_list({1024, 1025, 2048}), "1024-1025,2048");
    EXPECT_EQ(parse_cpu_list(format_cpu_list({1024, 1025, 2048})),
              (std::vector<int>{1024, 1025, 2048}));
  }
}

TEST(HttpNetTopologyTest, steered_eight_queue_host)
{
  FakeHost host;
  setup_eight_queue_host(host, [](int queue) { return std::to_string(queue); });
  auto const nic = discover_nic("ens5", host.roots());
  ASSERT_TRUE(nic.has_value());
  EXPECT_EQ(nic->interface, "ens5");
  EXPECT_EQ(nic->pci_address, "0000:00:05.0");
  EXPECT_EQ(nic->numa_node, 0);
  EXPECT_EQ(nic->mtu, 9001);
  EXPECT_EQ(nic->rx_queues, 8U);
  EXPECT_EQ(nic->tx_queues, 8U);
  ASSERT_EQ(nic->queue_irqs.size(), 8U);  // bare misc vector (IRQ 99) excluded
  for (int queue = 0; queue < 8; ++queue) {
    EXPECT_EQ(nic->queue_irqs[static_cast<std::size_t>(queue)].queue, queue);
    EXPECT_EQ(nic->queue_irqs[static_cast<std::size_t>(queue)].irq, 100 + queue);
    EXPECT_EQ(nic->queue_irqs[static_cast<std::size_t>(queue)].cpus, (std::vector<int>{queue}));
    EXPECT_EQ(nic->queue_irqs[static_cast<std::size_t>(queue)].requested_cpus,
              (std::vector<int>{queue}));
  }
  EXPECT_EQ(nic->irq_cpus, (std::vector<int>{0, 1, 2, 3, 4, 5, 6, 7}));
  EXPECT_EQ(nic->node_cpus.size(), 48U);
  EXPECT_TRUE(nic->irqs_steered());
}

TEST(HttpNetTopologyTest, irqs_across_whole_node_are_spread)
{
  FakeHost host;
  setup_eight_queue_host(host, [](int) { return std::string{"0-47"}; });
  auto const nic = discover_nic("ens5", host.roots());
  ASSERT_TRUE(nic.has_value());
  EXPECT_EQ(nic->irq_cpus.size(), 48U);
  EXPECT_FALSE(nic->irqs_steered());
  EXPECT_FALSE(nic->irqs_steered(64));  // covers the node: not a strict subset
}

TEST(HttpNetTopologyTest, single_cpu_irqs_covering_node_are_spread)
{
  FakeHost host;
  host.online("0-7");
  host.node(0, "0-7");
  host.nic("eth0", "0000:3b:00.0", 0, 1500, 8, std::nullopt);
  for (int queue = 0; queue < 8; ++queue) {
    host.irq(200 + queue,
             "eth0-rx-" + std::to_string(queue),
             std::to_string(queue),
             std::to_string(queue));
  }
  auto const nic = discover_nic("eth0", host.roots());
  ASSERT_TRUE(nic.has_value());
  EXPECT_EQ(nic->queue_irqs.size(), 8U);
  EXPECT_FALSE(nic->irqs_steered());
}

TEST(HttpNetTopologyTest, wide_requested_mask_is_spread_and_fallback_works)
{
  // Untuned x86 host: effective_affinity_list is one CPU picked from a wide smp_affinity_list.
  FakeHost host;
  host.online("0-79");
  host.node(0, "0-79");
  host.nic("eno1", "0003:02:00.0", 0, 1500, 8, std::nullopt);
  for (int queue = 0; queue < 8; ++queue) {
    host.irq(288 + queue, "eno1-TxRx-" + std::to_string(queue), "0-79", std::to_string(37 + queue));
  }
  auto const nic = discover_nic("eno1", host.roots());
  ASSERT_TRUE(nic.has_value());
  EXPECT_EQ(nic->irq_cpus, (std::vector<int>{37, 38, 39, 40, 41, 42, 43, 44}));
  EXPECT_FALSE(nic->irqs_steered());

  // Fallback to smp_affinity_list when effective_affinity_list is absent.
  FakeHost fallback;
  fallback.online("0-79");
  fallback.node(0, "0-79");
  fallback.nic("eno1", "0003:02:00.0", 0, 1500, 1, std::nullopt);
  fallback.irq(288, "eno1-TxRx-0", "12", "");
  auto const fb = discover_nic("eno1", fallback.roots());
  ASSERT_TRUE(fb.has_value());
  EXPECT_EQ(fb->irq_cpus, (std::vector<int>{12}));
  EXPECT_TRUE(fb->irqs_steered());
}

TEST(HttpNetTopologyTest, per_irq_cpu_threshold)
{
  FakeHost host;
  setup_eight_queue_host(host, [](int queue) {
    return std::to_string(2 * queue) + "-" + std::to_string(2 * queue + 1);
  });
  auto const nic = discover_nic("ens5", host.roots());
  ASSERT_TRUE(nic.has_value());
  EXPECT_EQ(nic->irq_cpus.size(), 16U);
  EXPECT_FALSE(nic->irqs_steered(0));
  EXPECT_FALSE(nic->irqs_steered(1));
  EXPECT_TRUE(nic->irqs_steered(2));
}

TEST(HttpNetTopologyTest, unknown_numa_node_compares_against_online_cpus)
{
  FakeHost host;
  host.online("0-15");
  host.nic("ens5", "0000:00:05.0", -1, 1500, 4, std::vector<int>{10, 11, 12, 13});
  for (int queue = 0; queue < 4; ++queue) {
    host.irq(10 + queue,
             "ens5-Tx-Rx-" + std::to_string(queue),
             std::to_string(queue),
             std::to_string(queue));
  }
  auto nic = discover_nic("ens5", host.roots());
  ASSERT_TRUE(nic.has_value());
  EXPECT_EQ(nic->numa_node, -1);
  EXPECT_EQ(nic->node_cpus.size(), 16U);
  EXPECT_TRUE(nic->irqs_steered());

  nic->node_cpus = {0, 1, 2, 3};
  EXPECT_FALSE(nic->irqs_steered());

  // Unsteered NIC with unknown NUMA node logs "unknown numa node" rather than "numa node -1".
  auto const plan = plan_http_reactors(0, true, nic, iota_cpus(0, 16));
  EXPECT_NE(plan.reason.find("unknown numa node"), std::string::npos);
  EXPECT_EQ(plan.reason.find("numa node -1"), std::string::npos);

  // Sysfs numa_node < -1 is clamped to -1.
  FakeHost neg_host;
  neg_host.online("0-7");
  neg_host.nic("ens6", "0000:00:06.0", -5, 1500, 1, std::nullopt);
  auto const neg_nic = discover_nic("ens6", neg_host.roots());
  ASSERT_TRUE(neg_nic.has_value());
  EXPECT_EQ(neg_nic->numa_node, -1);

  // Cross-NUMA IRQs (single-CPU per IRQ but outside node_cpus) and 0-IRQ NICs are not steered.
  auto const cross_numa = make_nic({{48}, {49}}, iota_cpus(0, 48));
  EXPECT_FALSE(cross_numa.irqs_steered());
  auto const zero_irqs = make_nic({}, iota_cpus(0, 48));
  EXPECT_FALSE(zero_irqs.irqs_steered());
}

TEST(HttpNetTopologyTest, driver_irq_patterns_ena_mlx5_ice_i40e)
{
  // ENA
  {
    FakeHost host;
    host.online("0-31");
    host.node(0, "0-31");
    host.nic("ens5", "0000:00:05.0", 0, 9001, 4, std::nullopt);
    host.irq(30, "ena-mgmnt@pci:0000:00:05.0", "0-31", "0");
    host.irq(31, "ens5-Tx-Rx-0", "4", "4");
    host.irq(32, "ens5-Tx-Rx-1", "5", "5");
    host.irq(33, "ens50-Tx-Rx-0", "0-31", "6");  // different interface
    host.irq(34, "nvme0q1", "0-31", "7");
    auto const nic = discover_nic("ens5", host.roots());
    ASSERT_TRUE(nic.has_value());
    ASSERT_EQ(nic->queue_irqs.size(), 2U);
    EXPECT_EQ(nic->queue_irqs[0].irq, 31);
    EXPECT_EQ(nic->queue_irqs[1].irq, 32);
    EXPECT_EQ(nic->irq_cpus, (std::vector<int>{4, 5}));
    EXPECT_TRUE(nic->irqs_steered());
  }

  // mlx5
  {
    FakeHost host;
    host.online("0-63");
    host.node(1, "32-63");
    host.nic("enp8s0f0", "0000:08:00.0", 1, 1500, 3, std::nullopt);
    host.irq(50, "mlx5_async0@pci:0000:08:00.0", "32-63", "32");
    host.irq(51, "mlx5_comp0@pci:0000:08:00.0", "32", "");
    host.irq(52, "mlx5_comp1@pci:0000:08:00.0", "33", "");
    host.irq(53, "mlx5_comp3@pci:0000:08:00.0", "35", "");
    host.irq(54, "mlx5_comp2@pci:0000:08:00.1", "34", "");  // other port
    host.irq(55, "0000:08:00.0-cmd", "32-63", "40");
    host.irq(56, "mlx5_pages_eq@pci:0000:08:00.0", "32-63", "41");
    auto const nic = discover_nic("enp8s0f0", host.roots());
    ASSERT_TRUE(nic.has_value());
    EXPECT_EQ(nic->numa_node, 1);
    ASSERT_EQ(nic->queue_irqs.size(), 3U);
    EXPECT_EQ(nic->queue_irqs[0].queue, 0);
    EXPECT_EQ(nic->queue_irqs[1].queue, 1);
    EXPECT_EQ(nic->queue_irqs[2].queue, 3);
    EXPECT_EQ(nic->queue_irqs[2].irq, 53);
    EXPECT_EQ(nic->irq_cpus, (std::vector<int>{32, 33, 35}));
    EXPECT_TRUE(nic->irqs_steered());
  }

  // ice
  {
    FakeHost host;
    host.online("0-31");
    host.node(0, "0-31");
    host.nic("ens1f0", "0000:3b:00.0", 0, 9000, 3, std::nullopt);
    host.irq(60, "ice-0000:3b:00.0", "0-31", "0");
    host.irq(61, "ice-0000:3b:00.0-ctrl", "0-31", "1");
    host.irq(62, "ice-ens1f0-TxRx-0", "8", "8");
    host.irq(63, "ice-ens1f0-TxRx-1", "9", "9");
    host.irq(64, "ice-0000:3b:00.0-TxRx-2", "10", "10");
    auto const nic = discover_nic("ens1f0", host.roots());
    ASSERT_TRUE(nic.has_value());
    ASSERT_EQ(nic->queue_irqs.size(), 3U);
    EXPECT_EQ(nic->irq_cpus, (std::vector<int>{8, 9, 10}));
    EXPECT_TRUE(nic->irqs_steered());
  }

  // i40e
  {
    FakeHost host;
    host.online("0-15");
    host.node(0, "0-15");
    host.nic("eth1", "0000:5e:00.0", 0, 1500, 2, std::nullopt);
    host.irq(69, "i40e-0000:5e:00.0:misc", "0-15", "0");
    host.irq(70, "i40e-eth1-TxRx-0", "1", "1");
    host.irq(71, "i40e-eth1-TxRx-1", "2", "2");
    host.irq(72, "i40e-eth10-TxRx-0", "3", "3");
    auto const nic = discover_nic("eth1", host.roots());
    ASSERT_TRUE(nic.has_value());
    EXPECT_EQ(nic->irq_cpus, (std::vector<int>{1, 2}));
    EXPECT_TRUE(nic->irqs_steered());
  }

  // 5-hex-digit PCI domain mlx5 VF (VMD / Hyper-V) and 8-hex-digit domain acceptance.
  {
    FakeHost host;
    host.online("0-31");
    host.node(0, "0-31");
    host.nic("enp0s5", "10000:00:05.0", 0, 9001, 2, std::nullopt);
    host.irq(80, "mlx5_async0@pci:10000:00:05.0", "0-31", "0");
    host.irq(81, "mlx5_comp0@pci:10000:00:05.0", "2", "2");
    host.irq(82, "mlx5_comp1@pci:10000:00:05.0", "3", "3");
    auto const nic = discover_nic("enp0s5", host.roots());
    ASSERT_TRUE(nic.has_value());
    EXPECT_EQ(nic->pci_address, "10000:00:05.0");
    ASSERT_EQ(nic->queue_irqs.size(), 2U);
    EXPECT_EQ(nic->irq_cpus, (std::vector<int>{2, 3}));
    EXPECT_TRUE(nic->irqs_steered());
  }

  // Interface whose name contains a control token (e.g. "mgmt0") still matches its queue IRQs,
  // while actual control vectors outside the interface name remain excluded.
  {
    FakeHost host;
    host.online("0-15");
    host.node(0, "0-15");
    host.nic("mgmt0", "0000:00:06.0", 0, 1500, 2, std::nullopt);
    host.irq(90, "mgmt0-ctrl-0", "0-15", "0");
    host.irq(91, "mgmt0-TxRx-0", "4", "4");
    host.irq(92, "ice-mgmt0-TxRx-1", "5", "5");
    host.irq(93, "ctrl-mgmt0-TxRx-2", "6", "6");
    auto const nic = discover_nic("mgmt0", host.roots());
    ASSERT_TRUE(nic.has_value());
    ASSERT_EQ(nic->queue_irqs.size(), 2U);
    EXPECT_EQ(nic->queue_irqs[0].irq, 91);
    EXPECT_EQ(nic->queue_irqs[1].irq, 92);
    EXPECT_EQ(nic->irq_cpus, (std::vector<int>{4, 5}));
    EXPECT_TRUE(nic->irqs_steered());
  }
}

TEST(HttpNetTopologyTest, msi_irqs_restricts_matches_to_device_vectors)
{
  FakeHost host;
  host.online("0-15");
  host.node(0, "0-15");
  host.nic("eno1", "0003:02:00.0", 0, 1500, 2, std::vector<int>{287, 288, 289});
  host.irq(287, "eno1", "0-15", "1");
  host.irq(288, "eno1-TxRx-0", "2", "2");
  host.irq(289, "eno1-TxRx-1", "3", "3");
  host.irq(400, "eno1-TxRx-2", "4", "4");  // not in device's msi_irqs
  auto const nic = discover_nic("eno1", host.roots());
  ASSERT_TRUE(nic.has_value());
  EXPECT_EQ(nic->pci_address, "0003:02:00.0");
  EXPECT_EQ(nic->irq_cpus, (std::vector<int>{2, 3}));
}

TEST(HttpNetTopologyTest, missing_loopback_and_invalid_interfaces_rejected)
{
  FakeHost host;
  host.online("0-3");
  EXPECT_FALSE(discover_nic("eth9", host.roots()).has_value());
  EXPECT_FALSE(discover_nic("lo", host.roots()).has_value());
  EXPECT_FALSE(discover_nic("", host.roots()).has_value());
  EXPECT_FALSE(discover_nic("../x", host.roots()).has_value());
  EXPECT_FALSE(discover_nic(".", host.roots()).has_value());
  EXPECT_FALSE(discover_nic("..", host.roots()).has_value());
  EXPECT_FALSE(select_egress_interface("lo", host.roots()).has_value());
  EXPECT_FALSE(select_egress_interface("../x", host.roots()).has_value());
}

TEST(HttpNetTopologyTest, default_route_ipv4_ipv6_and_explicit_interface)
{
  std::string const header =
    "Iface\tDestination\tGateway \tFlags\tRefCnt\tUse\tMetric\tMask\t\tMTU\tWindow\tIRTT\n";

  // IPv4 lowest metric, skipping lo, down, reject, and non-default routes.
  {
    FakeHost host;
    host.write("proc/net/route",
               header +
                 "lo\t00000000\t00000000\t0001\t0\t0\t0\t00000000\t0\t0\t0\n"
                 "eth0\t0000750A\t00000000\t0001\t0\t0\t0\t00E0FFFF\t0\t0\t0\n"
                 "eth2\t00000000\t0100750A\t0002\t0\t0\t1\t00000000\t0\t0\t0\n"
                 "eth3\t00000000\t0100750A\t0203\t0\t0\t5\t00000000\t0\t0\t0\n"
                 "eth1\t00000000\t0100750A\t0003\t0\t0\t200\t00000000\t0\t0\t0\n"
                 "eno1\t00000000\t0100750A\t0003\t0\t0\t100\t00000000\t0\t0\t0\n");
    EXPECT_EQ(default_route_interface(host.roots()), std::optional<std::string>{"eno1"});
    EXPECT_EQ(select_egress_interface("", host.roots()), std::optional<std::string>{"eno1"});
    EXPECT_EQ(select_egress_interface("ens9", host.roots()), std::optional<std::string>{"ens9"});
    EXPECT_FALSE(select_egress_interface("lo", host.roots()).has_value());
  }

  // IPv4 route with UINT64_MAX metric is still selected when it is the sole valid default route.
  {
    FakeHost host;
    host.write("proc/net/route",
               header +
                 "ens8\t00000000\t0100750A\t0003\t0\t0\t18446744073709551615\t00000000"
                 "\t0\t0\t0\n");
    EXPECT_EQ(default_route_interface(host.roots()), std::optional<std::string>{"ens8"});
  }

  // IPv6 fallback when no IPv4 default route exists: hex metric ordering (`0000000a` < `00000010`),
  // skipping non-lo `!RTF_UP`, `RTF_REJECT`, `lo`, non-default dst, and source-specific
  // (`src_plen`) routes.
  {
    FakeHost host;
    host.write("proc/net/route", header);
    std::string const zero32(32, '0');
    host.write(
      "proc/net/ipv6_route",
      zero32 + " 00 " + zero32 + " 00 " + zero32 +
        " 00000001 00000001 00000000 00200200       lo\n" + "fe800000000000000000000000000000 40 " +
        zero32 + " 00 " + zero32 + " 00000001 00000001 00000000 00000001     ens6\n" + zero32 +
        " 00 " + zero32 +
        " 00 fe800000000000000000000000000001 00000001 00000001 00000000 00000002     ens1\n" +
        zero32 + " 00 " + zero32 +
        " 00 fe800000000000000000000000000001 00000002 00000001 00000000 00000203     ens2\n" +
        zero32 + " 00 20010db8000000000000000000000000 40 fe800000000000000000000000000001" +
        " 00000001 00000001 00000000 00000003     ens3\n" + zero32 + " 00 " + zero32 +
        " 00 fe800000000000000000000000000001 00000010 00000001 00000000 00000003     ens8\n" +
        zero32 + " 00 " + zero32 +
        " 00 fe800000000000000000000000000001 0000000a 00000001 00000000 00000003     ens7\n");
    EXPECT_EQ(default_route_interface(host.roots()), std::optional<std::string>{"ens7"});
  }

  // IPv6 route with UINT64_MAX hex metric (`ffffffffffffffff`) is still selected when sole valid.
  {
    FakeHost host;
    host.write("proc/net/route", header);
    std::string const zero32(32, '0');
    host.write("proc/net/ipv6_route",
               zero32 + " 00 " + zero32 +
                 " 00 fe800000000000000000000000000001 ffffffffffffffff 00000001 00000000"
                 " 00000003     ens9\n");
    EXPECT_EQ(default_route_interface(host.roots()), std::optional<std::string>{"ens9"});
  }

  // Dual-stack: valid IPv4 default route takes precedence over IPv6 regardless of metric.
  {
    FakeHost host;
    host.write("proc/net/route",
               header + "ens4\t00000000\t0100750A\t0003\t0\t0\t500\t00000000\t0\t0\t0\n");
    std::string const zero32(32, '0');
    host.write("proc/net/ipv6_route",
               zero32 + " 00 " + zero32 +
                 " 00 fe800000000000000000000000000001 00000001 00000001 00000000 00000003"
                 "     ens6\n");
    EXPECT_EQ(default_route_interface(host.roots()), std::optional<std::string>{"ens4"});
  }

  // No default route.
  {
    FakeHost host;
    host.write("proc/net/route", header);
    EXPECT_FALSE(default_route_interface(host.roots()).has_value());
    EXPECT_FALSE(select_egress_interface("", host.roots()).has_value());
  }
}

TEST(HttpNetTopologyTest, malformed_proc_and_sys_files_handled_safely)
{
  FakeHost host;
  host.online("0-15");
  host.node(0, "0-15");
  host.nic("ens5", "0000:00:05.0", 0, -500, 1, std::nullopt);
  host.write("proc/net/route",
             "Iface Destination Gateway Flags RefCnt Use Metric Mask\n"
             "short line\n"
             "badflags 00000000 00000000 ZZZZ 0 0 10 00000000\n"
             "overflow 00000000 00000000 0003 0 0 9999999999999999999999999 00000000\n");
  host.write("proc/net/ipv6_route", "truncated\n");
  host.write("proc/interrupts",
             "CPU0 CPU1\n"
             "garbage line\n"
             "-5: 0 0 MSI ens5-TxRx-0\n"
             "999999999999999999999: 0 0 MSI ens5-TxRx-1\n"
             "42: 0 0 MSI ens5-TxRx-999999999999999999999\n"
             "43: 0 0 MSI ens5-TxRx-0\n");
  host.write("proc/irq/43/smp_affinity_list", "not-a-cpu-list\n");
  host.write("proc/irq/43/effective_affinity_list", "2\n");

  EXPECT_FALSE(default_route_interface(host.roots()).has_value());
  auto const nic = discover_nic("ens5", host.roots());
  ASSERT_TRUE(nic.has_value());
  EXPECT_EQ(nic->mtu, 0);
  ASSERT_EQ(nic->queue_irqs.size(), 1U);
  EXPECT_EQ(nic->queue_irqs[0].irq, 43);
  EXPECT_EQ(nic->irq_cpus, (std::vector<int>{2}));
  EXPECT_TRUE(nic->irqs_steered());
}

TEST(HttpNetTopologyTest, numa_node_and_online_cpu_sets)
{
  FakeHost host;
  host.online("0-3,8-11");
  host.node(1, "8-11");
  EXPECT_EQ(online_cpus(host.roots()), (std::vector<int>{0, 1, 2, 3, 8, 9, 10, 11}));
  EXPECT_EQ(cpus_of_numa_node(1, host.roots()), (std::vector<int>{8, 9, 10, 11}));
  EXPECT_TRUE(cpus_of_numa_node(0, host.roots()).empty());
  EXPECT_TRUE(cpus_of_numa_node(-1, host.roots()).empty());
}

TEST(HttpNetTopologyTest, live_host_discovery_smoke)
{
  auto const iface = select_egress_interface("");
  if (!iface) { GTEST_SKIP() << "no default egress interface on this host"; }
  auto const nic = discover_nic(*iface);
  ASSERT_TRUE(nic.has_value());
  EXPECT_EQ(nic->interface, *iface);
}

// ============================================================================
// reactor_placement tests
// ============================================================================

TEST(HttpReactorPlacementTest, auto_sizing_follows_steered_irqs)
{
  auto const all  = iota_cpus(0, 96);
  auto const plan = plan_http_reactors(0, true, steered_nic(), all);
  EXPECT_EQ(plan.num_reactors, 8U);
  EXPECT_EQ(plan.pin_cpus, iota_cpus(0, 8));
  EXPECT_TRUE(plan.from_irqs);
  EXPECT_FALSE(plan.configured);
  EXPECT_NE(plan.reason.find("steered"), std::string::npos);

  // pin_to_irq_cpus off keeps the steered count and drops pins.
  auto const unpinned = plan_http_reactors(0, false, steered_nic(), all);
  EXPECT_EQ(unpinned.num_reactors, 8U);
  EXPECT_TRUE(unpinned.pin_cpus.empty());
  EXPECT_TRUE(unpinned.from_irqs);
  EXPECT_NE(unpinned.reason.find("pin_to_irq_cpus off"), std::string::npos);
}

TEST(HttpReactorPlacementTest, auto_sizing_without_steering_uses_default_count)
{
  auto const all = iota_cpus(0, 96);
  for (auto const& nic :
       {std::optional<nic_topology>{spread_nic()}, std::optional<nic_topology>{std::nullopt}}) {
    auto const plan = plan_http_reactors(0, true, nic, all);
    EXPECT_EQ(plan.num_reactors, default_http_num_reactors);
    EXPECT_TRUE(plan.pin_cpus.empty());
    EXPECT_FALSE(plan.from_irqs);
    EXPECT_FALSE(plan.configured);
  }

  // Two-CPU IRQs are spread at threshold 1 and steered at threshold 2.
  std::vector<std::vector<int>> pairs;
  for (int queue = 0; queue < 4; ++queue) {
    pairs.push_back({2 * queue, 2 * queue + 1});
  }
  auto const nic = make_nic(pairs, iota_cpus(0, 48));
  EXPECT_EQ(plan_http_reactors(0, true, nic, all).num_reactors, default_http_num_reactors);
  auto const at2 = plan_http_reactors(0, true, nic, all, 2);
  EXPECT_EQ(at2.num_reactors, 8U);
  EXPECT_EQ(at2.pin_cpus, iota_cpus(0, 8));
}

TEST(HttpReactorPlacementTest, configured_count_pins_round_robin_only_when_steered)
{
  auto const all = iota_cpus(0, 96);

  auto const twelve = plan_http_reactors(12, true, steered_nic(), all);
  EXPECT_EQ(twelve.num_reactors, 12U);
  EXPECT_EQ(twelve.pin_cpus, (std::vector<int>{0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3}));
  EXPECT_TRUE(twelve.configured);
  EXPECT_FALSE(twelve.from_irqs);

  auto const three = plan_http_reactors(3, true, steered_nic(), all);
  EXPECT_EQ(three.num_reactors, 3U);
  EXPECT_EQ(three.pin_cpus, (std::vector<int>{0, 1, 2}));

  auto const off = plan_http_reactors(4, false, steered_nic(), all);
  EXPECT_EQ(off.num_reactors, 4U);
  EXPECT_TRUE(off.pin_cpus.empty());

  auto const spread = plan_http_reactors(4, true, spread_nic(), all);
  EXPECT_EQ(spread.num_reactors, 4U);
  EXPECT_TRUE(spread.pin_cpus.empty());
  EXPECT_TRUE(spread.configured);

  auto const unknown = plan_http_reactors(5, true, std::nullopt, all);
  EXPECT_EQ(unknown.num_reactors, 5U);
  EXPECT_TRUE(unknown.pin_cpus.empty());
}

TEST(HttpReactorPlacementTest, inherited_affinity_trims_and_empty_intersection_warns_once)
{
  std::vector<int> const narrow{2, 3, 4, 100};

  auto const autosized = plan_http_reactors(0, true, steered_nic(), narrow);
  EXPECT_EQ(autosized.num_reactors, 3U);
  EXPECT_EQ(autosized.pin_cpus, (std::vector<int>{2, 3, 4}));
  EXPECT_TRUE(autosized.from_irqs);

  auto const configured = plan_http_reactors(5, true, steered_nic(), narrow);
  EXPECT_EQ(configured.num_reactors, 5U);
  EXPECT_EQ(configured.pin_cpus, (std::vector<int>{2, 3, 4, 2, 3}));

  reset_placement_warnings_for_testing();
#if KVIKIO_LOG_ACTIVE_LEVEL <= RAPIDS_LOGGER_LOG_LEVEL_WARN
  ScopedLogCapture capture;
#endif
  std::vector<int> const disjoint{40, 41};
  auto const auto_disjoint = plan_http_reactors(0, true, steered_nic(), disjoint);
  EXPECT_EQ(auto_disjoint.num_reactors, 8U);
  EXPECT_TRUE(auto_disjoint.pin_cpus.empty());
  EXPECT_TRUE(auto_disjoint.from_irqs);
  EXPECT_NE(auto_disjoint.reason.find("inherited affinity"), std::string::npos);

  auto const configured_disjoint = plan_http_reactors(3, true, steered_nic(), disjoint);
  EXPECT_EQ(configured_disjoint.num_reactors, 3U);
  EXPECT_TRUE(configured_disjoint.pin_cpus.empty());

  // Unreadable/empty inherited affinity never pins.
  EXPECT_TRUE(plan_http_reactors(0, true, steered_nic(), {}).pin_cpus.empty());

#if KVIKIO_LOG_ACTIVE_LEVEL <= RAPIDS_LOGGER_LOG_LEVEL_WARN
  EXPECT_EQ(capture.count_occurrences("reactors left unpinned"), 1U);
#endif
}

TEST(HttpReactorPlacementTest, explicit_mask_overrides_irq_pinning_without_sizing_the_pool)
{
  FakeHost host;
  setup_eight_queue_host(host, [](int queue) { return std::to_string(queue); });
  std::vector<int> const cpus{8, 6, 8};
  http_placement_config cfg;
  cfg.interface = "ens5";
  cfg.cpus      = cpus;
  for (bool pin : {false, true}) {
    cfg.pin_to_irq_cpus = pin;
    std::vector<int> const allowed{4, 6, 8};
    cfg.num_reactors     = 0;
    auto const placement = discover_and_plan_http_reactors(cfg, allowed, host.roots());
    EXPECT_EQ(placement.plan.pin_cpus, (std::vector<int>{8, 6}));
    EXPECT_TRUE(placement.plan.shared_mask);
    EXPECT_EQ(placement.plan.num_reactors, 8U);
    cfg.num_reactors = 4;
    EXPECT_EQ(discover_and_plan_http_reactors(cfg, allowed, host.roots()).plan.num_reactors, 4U);
    EXPECT_EQ(planned_http_reactor_cpus(cfg, allowed, host.roots()), (std::vector<int>{6, 8}));
    std::vector<int> const narrow{4, 6};
    EXPECT_EQ(planned_http_reactor_cpus(cfg, narrow, host.roots()), (std::vector<int>{6}));
    std::vector<int> const disjoint{4};
    EXPECT_THROW((void)planned_http_reactor_cpus(cfg, disjoint, host.roots()),
                 std::invalid_argument);
    EXPECT_THROW((void)discover_and_plan_http_reactors(cfg, disjoint, host.roots()),
                 std::invalid_argument);
  }
}

TEST(HttpReactorPlacementTest, end_to_end_discovery_and_planned_http_reactor_cpus)
{
  FakeHost host;
  setup_eight_queue_host(host, [](int queue) { return std::to_string(queue); });
  std::string const header =
    "Iface\tDestination\tGateway \tFlags\tRefCnt\tUse\tMetric\tMask\t\tMTU\tWindow\tIRTT\n";
  host.write("proc/net/route",
             header + "ens5\t00000000\t0100750A\t0003\t0\t0\t100\t00000000\t0\t0\t0\n");

  auto const all = iota_cpus(0, 96);

  // Default egress, auto sizing, pinning on.
  {
    http_placement_config cfg;
    auto const cpus = planned_http_reactor_cpus(cfg, all, host.roots());
    EXPECT_EQ(cpus, (std::vector<int>{0, 1, 2, 3, 4, 5, 6, 7}));
  }

  // Pinning off -> empty planned CPUs (both 3-arg and 2-arg overloads).
  {
    http_placement_config cfg;
    cfg.pin_to_irq_cpus = false;
    EXPECT_TRUE(planned_http_reactor_cpus(cfg, all, host.roots()).empty());
    EXPECT_TRUE(planned_http_reactor_cpus(cfg, host.roots()).empty());
    cfg.num_reactors = 4;
    EXPECT_TRUE(planned_http_reactor_cpus(cfg, all, host.roots()).empty());
    EXPECT_TRUE(planned_http_reactor_cpus(cfg, host.roots()).empty());
  }

  // Read-only planned_http_reactor_cpus probe does not consume the warn-once latch.
  {
    reset_placement_warnings_for_testing();
#if KVIKIO_LOG_ACTIVE_LEVEL <= RAPIDS_LOGGER_LOG_LEVEL_WARN
    ScopedLogCapture capture;
#endif
    http_placement_config cfg;
    std::vector<int> const disjoint{40, 41};
    EXPECT_TRUE(planned_http_reactor_cpus(cfg, disjoint, host.roots()).empty());
#if KVIKIO_LOG_ACTIVE_LEVEL <= RAPIDS_LOGGER_LOG_LEVEL_WARN
    EXPECT_EQ(capture.count_occurrences("reactors left unpinned"), 0U);
#endif
    auto const snapshot = discover_and_plan_http_reactors(cfg, disjoint, host.roots());
    EXPECT_TRUE(snapshot.plan.pin_cpus.empty());
#if KVIKIO_LOG_ACTIVE_LEVEL <= RAPIDS_LOGGER_LOG_LEVEL_WARN
    EXPECT_EQ(capture.count_occurrences("reactors left unpinned"), 1U);
#endif
  }

  // Explicit num_reactors > available IRQ CPUs wraps round-robin in plan, sorted+deduped in query.
  {
    http_placement_config cfg;
    cfg.num_reactors = 10;
    cfg.interface    = "ens5";
    std::vector<int> const narrow{5, 2, 7, 20};
    auto const snapshot = discover_and_plan_http_reactors(cfg, narrow, host.roots());
    ASSERT_TRUE(snapshot.nic.has_value());
    EXPECT_EQ(snapshot.plan.num_reactors, 10U);
    EXPECT_EQ(snapshot.plan.pin_cpus, (std::vector<int>{2, 5, 7, 2, 5, 7, 2, 5, 7, 2}));
    EXPECT_EQ(planned_http_reactor_cpus(cfg, narrow, host.roots()), (std::vector<int>{2, 5, 7}));
  }

  // IPv6-only default route discovers and plans the IPv6 egress NIC.
  {
    FakeHost v6_host;
    v6_host.online("0-31");
    v6_host.node(0, "0-31");
    v6_host.nic("ens7", "0000:00:07.0", 0, 9001, 2, std::nullopt);
    v6_host.irq(110, "ens7-Tx-Rx-0", "4", "4");
    v6_host.irq(111, "ens7-Tx-Rx-1", "5", "5");
    v6_host.write("proc/net/route", header);
    std::string const zero32(32, '0');
    v6_host.write("proc/net/ipv6_route",
                  zero32 + " 00 " + zero32 +
                    " 00 fe800000000000000000000000000001 00000400 00000001 00000000 00000003"
                    "     ens7\n");
    http_placement_config cfg;
    EXPECT_EQ(planned_http_reactor_cpus(cfg, iota_cpus(0, 32), v6_host.roots()),
              (std::vector<int>{4, 5}));
  }

  // Large CPU ids (> CPU_SETSIZE = 1024) flow cleanly end-to-end.
  {
    FakeHost big_host;
    big_host.online("2048-2063");
    big_host.node(4, "2048-2063");
    big_host.nic("ens9", "0000:00:09.0", 4, 9001, 4, std::nullopt);
    for (int queue = 0; queue < 4; ++queue) {
      big_host.irq(300 + queue,
                   "ens9-TxRx-" + std::to_string(queue),
                   std::to_string(2048 + queue),
                   std::to_string(2048 + queue));
    }
    http_placement_config cfg;
    cfg.interface        = "ens9";
    auto const inherited = iota_cpus(2048, 16);
    auto const planned   = planned_http_reactor_cpus(cfg, inherited, big_host.roots());
    EXPECT_EQ(planned, (std::vector<int>{2048, 2049, 2050, 2051}));
    auto const iowq = compute_iowq_cpus(inherited, planned);
    EXPECT_EQ(iowq, iota_cpus(2052, 12));
  }
}

TEST(HttpReactorPlacementTest, convenience_overload_uses_calling_thread_affinity)
{
  auto const mine = get_current_thread_affinity();
  ASSERT_FALSE(mine.empty());
  auto const plan = plan_http_reactors(0, true, steered_nic());
  for (int const cpu : plan.pin_cpus) {
    EXPECT_NE(std::find(mine.begin(), mine.end(), cpu), mine.end());
  }
}

TEST(HttpReactorPlacementTest, compute_iowq_cpus_non_empty_and_empty)
{
  std::vector<int> const inherited{0, 1, 2, 3, 4, 5};
  std::vector<int> const pinned{2, 0, 2};
  EXPECT_EQ(compute_iowq_cpus(inherited, pinned), (std::vector<int>{1, 3, 4, 5}));

  // When pinned covers the entire inherited set, iowq_cpus is empty.
  std::vector<int> const two{0, 1};
  EXPECT_TRUE(compute_iowq_cpus(two, two).empty());

  // Unsorted / duplicate / negative entries are normalized cleanly.
  std::vector<int> const messy{5, -1, 1, 3, 1};
  std::vector<int> const excl{3, 3};
  EXPECT_EQ(compute_iowq_cpus(messy, excl), (std::vector<int>{1, 5}));
}

TEST(HttpReactorPlacementTest, apply_reactor_thread_placement_pins_and_computes_iowq)
{
  auto const mine = get_current_thread_affinity();
  ASSERT_FALSE(mine.empty());

  http_pool_plan plan;
  plan.num_reactors = 2;
  plan.pin_cpus     = {mine.front(), mine.back()};

  reactor_placement placed;
  std::vector<int> affinity_after;
  std::thread([&] {
    placed         = apply_reactor_thread_placement(plan, 1, /*raise_priority=*/true);
    affinity_after = get_current_thread_affinity();
  }).join();
  EXPECT_TRUE(placed.pinned);
  EXPECT_EQ(placed.cpu, mine.back());
  EXPECT_EQ(affinity_after, (std::vector<int>{mine.back()}));
  EXPECT_FALSE(placed.priority.description.empty());
  EXPECT_NE(placed.priority.description, "default (raise_reactor_priority off)");

  std::vector<int> expected_iowq;
  for (int const cpu : mine) {
    if (cpu != mine.front() && cpu != mine.back()) { expected_iowq.push_back(cpu); }
  }
  EXPECT_EQ(placed.iowq_cpus, expected_iowq);

  // Unpinned plan leaves affinity untouched and never raises priority even if requested.
  http_pool_plan const unpinned{2, {}, false, false, "test"};
  std::thread([&] {
    placed         = apply_reactor_thread_placement(unpinned, 0, /*raise_priority=*/true);
    affinity_after = get_current_thread_affinity();
  }).join();
  EXPECT_FALSE(placed.pinned);
  EXPECT_EQ(placed.cpu, -1);
  EXPECT_EQ(placed.priority.achieved, reactor_priority::kind::unchanged);
  EXPECT_EQ(placed.priority.description, "default (unpinned)");
  EXPECT_EQ(affinity_after, mine);
  EXPECT_TRUE(placed.iowq_cpus.empty());

  // Narrow 1-CPU worker affinity matching pin_cpus yields empty iowq_cpus.
  reset_placement_warnings_for_testing();
#if KVIKIO_LOG_ACTIVE_LEVEL <= RAPIDS_LOGGER_LOG_LEVEL_WARN
  ScopedLogCapture capture;
#endif
  http_pool_plan single_plan;
  single_plan.num_reactors = 1;
  single_plan.pin_cpus     = {mine.front()};
  bool narrowed            = false;
  std::thread([&] {
    std::array<int, 1> const one{mine.front()};
    narrowed = set_current_thread_affinity(one);
    placed   = apply_reactor_thread_placement(single_plan, 0, /*raise_priority=*/false);
    (void)apply_reactor_thread_placement(single_plan, 0, /*raise_priority=*/false);
  }).join();
#if KVIKIO_LOG_ACTIVE_LEVEL <= RAPIDS_LOGGER_LOG_LEVEL_WARN
  EXPECT_EQ(capture.count_occurrences("no spare CPUs for io-wq"), 1U);
#endif
  ASSERT_TRUE(narrowed);
  EXPECT_TRUE(placed.pinned);
  EXPECT_EQ(placed.cpu, mine.front());
  EXPECT_TRUE(placed.iowq_cpus.empty());
}

TEST(HttpReactorPlacementTest, apply_reactor_thread_placement_never_widens_worker_affinity)
{
  auto const mine = get_current_thread_affinity();
  if (mine.size() < 2) { GTEST_SKIP() << "needs at least two CPUs in inherited affinity"; }

  http_pool_plan plan;
  plan.num_reactors = 1;
  plan.pin_cpus     = {mine.back()};

  reactor_placement placed;
  std::vector<int> affinity_after;
  bool narrowed = false;
  std::thread([&] {
    std::array<int, 1> const narrow{mine.front()};
    narrowed       = set_current_thread_affinity(narrow);
    placed         = apply_reactor_thread_placement(plan, 0, /*raise_priority=*/true);
    affinity_after = get_current_thread_affinity();
  }).join();
  ASSERT_TRUE(narrowed);
  EXPECT_FALSE(placed.pinned);
  EXPECT_EQ(placed.cpu, -1);
  EXPECT_TRUE(placed.iowq_cpus.empty());
  EXPECT_EQ(affinity_after, (std::vector<int>{mine.front()}));
}

TEST(HttpReactorPlacementTest, raise_reactor_priority_opt_in_default_off_and_best_effort)
{
  // Default config disables priority elevation (opt-in only).
  EXPECT_FALSE(http_placement_config{}.raise_reactor_priority);

  auto const mine = get_current_thread_affinity();
  ASSERT_FALSE(mine.empty());
  http_pool_plan plan;
  plan.num_reactors = 1;
  plan.pin_cpus     = {mine.front()};

  // raise_priority == false leaves scheduling policy and niceness untouched.
  {
    reactor_placement placed;
    std::optional<std::pair<int, int>> sched_before;
    std::optional<std::pair<int, int>> sched_after;
    std::optional<int> nice_before;
    std::optional<int> nice_after;
    std::vector<int> affinity_after;
    std::thread([&] {
      sched_before   = get_current_sched();
      nice_before    = get_current_nice();
      placed         = apply_reactor_thread_placement(plan, 0, /*raise_priority=*/false);
      sched_after    = get_current_sched();
      nice_after     = get_current_nice();
      affinity_after = get_current_thread_affinity();
    }).join();
    EXPECT_TRUE(placed.pinned);
    EXPECT_EQ(placed.cpu, mine.front());
    EXPECT_EQ(affinity_after, (std::vector<int>{mine.front()}));
    EXPECT_EQ(placed.priority.achieved, reactor_priority::kind::unchanged);
    EXPECT_EQ(placed.priority.value, 0);
    EXPECT_EQ(placed.priority.description, "default (raise_reactor_priority off)");
    ASSERT_TRUE(sched_before.has_value());
    ASSERT_TRUE(sched_after.has_value());
    EXPECT_EQ(*sched_after, *sched_before);
    EXPECT_EQ(nice_after, nice_before);
  }

  // Direct raise_reactor_priority() degrades gracefully without throwing on a fresh thread.
  {
    reactor_priority got;
    std::optional<std::pair<int, int>> sched_before;
    std::optional<std::pair<int, int>> sched_after;
    std::optional<int> nice_before;
    std::optional<int> nice_after;
    std::thread([&] {
      sched_before = get_current_sched();
      nice_before  = get_current_nice();
      got          = raise_reactor_priority();
      sched_after  = get_current_sched();
      nice_after   = get_current_nice();
    }).join();
    ASSERT_TRUE(sched_before.has_value());
    ASSERT_TRUE(sched_after.has_value());
    switch (got.achieved) {
      case reactor_priority::kind::realtime_fifo:
        EXPECT_EQ(sched_after->first, SCHED_FIFO);
        EXPECT_EQ(sched_after->second, got.value);
        EXPECT_EQ(got.description, "SCHED_FIFO " + std::to_string(got.value));
        break;
      case reactor_priority::kind::nice:
        EXPECT_EQ(nice_after, got.value);
        EXPECT_EQ(got.description, "nice " + std::to_string(got.value));
        break;
      case reactor_priority::kind::unchanged:
        EXPECT_EQ(*sched_after, *sched_before);
        EXPECT_EQ(nice_after, nice_before);
        EXPECT_EQ(got.description.rfind("default (", 0), 0U);
        break;
    }

    auto const nice_limit   = get_soft_limit(RLIMIT_NICE).value_or(0);
    bool const unprivileged = !thread_has_cap_sys_nice() &&
                              get_soft_limit(RLIMIT_RTPRIO) == rlim_t{0} &&
                              nice_before.has_value() && nice_limit != RLIM_INFINITY &&
                              nice_limit < 40 && 20 - static_cast<int>(nice_limit) >= *nice_before;
    if (unprivileged) {
      EXPECT_EQ(got.achieved, reactor_priority::kind::unchanged);
      EXPECT_NE(got.description.find("no CAP_SYS_NICE"), std::string::npos);
    }
  }
}

TEST(HttpReactorPlacementTest, thread_affinity_and_iowq_result_handling)
{
  // Empty and invalid-CPU spans fail cleanly without syscalls or crashes.
  std::array<int, 2> const negative_cpus{-1, -42};
  std::array<int, 1> const oversized_cpu{70000};
  EXPECT_FALSE(set_current_thread_affinity({}));
  EXPECT_FALSE(set_current_thread_affinity(negative_cpus));
  EXPECT_FALSE(set_current_thread_affinity(oversized_cpu));

  // Dynamic CPU_ALLOC path (>= CPU_SETSIZE) cleans up cleanly without leaking or crashing.
  std::array<int, 1> const high_cpu{CPU_SETSIZE + 64};
  std::thread([&] { (void)set_current_thread_affinity(high_cpu); }).join();

  // Null ring skips liburing completely (0 wrapper invocations).
  {
    ScopedIowqWrap wrap{0};
    std::array<int, 1> const dummy_cpu{0};
    EXPECT_FALSE(register_iowq_affinity(nullptr, {}));
    EXPECT_FALSE(register_iowq_affinity(nullptr, dummy_cpu));
    EXPECT_EQ(wrap.state.calls, 0U);
  }

  // Pure-CPU verification of handle_iowq_affinity_result across all return codes and warn-once.
  EXPECT_TRUE(handle_iowq_affinity_result(0));
  EXPECT_FALSE(handle_iowq_affinity_result(-EPERM));

  reset_placement_warnings_for_testing();
  {
#if KVIKIO_LOG_ACTIVE_LEVEL <= RAPIDS_LOGGER_LOG_LEVEL_WARN
    ScopedLogCapture capture;
#endif
    EXPECT_FALSE(handle_iowq_affinity_result(-EINVAL));
    EXPECT_FALSE(handle_iowq_affinity_result(-EINVAL));
    EXPECT_FALSE(handle_iowq_affinity_result(-ENOSYS));
#if KVIKIO_LOG_ACTIVE_LEVEL <= RAPIDS_LOGGER_LOG_LEVEL_WARN
    EXPECT_EQ(capture.count_occurrences("io_uring_register_iowq_aff unavailable"), 1U);
#endif
  }

  reset_placement_warnings_for_testing();
  {
#if KVIKIO_LOG_ACTIVE_LEVEL <= RAPIDS_LOGGER_LOG_LEVEL_WARN
    ScopedLogCapture capture;
#endif
    EXPECT_FALSE(handle_iowq_affinity_result(-ENOSYS));
    EXPECT_FALSE(handle_iowq_affinity_result(-ENOSYS));
#if KVIKIO_LOG_ACTIVE_LEVEL <= RAPIDS_LOGGER_LOG_LEVEL_WARN
    EXPECT_EQ(capture.count_occurrences("io_uring_register_iowq_aff unavailable"), 1U);
#endif
  }
}

TEST(HttpReactorPlacementTest, register_iowq_affinity_with_real_io_uring)
{
  io_uring ring{};
  int const init_rc = ::io_uring_queue_init(8, &ring, 0);
  if (init_rc < 0) {
    GTEST_SKIP() << "io_uring_queue_init unavailable: " << std::strerror(-init_rc);
  }
  RingGuard guard{&ring};

  // 1. Empty and invalid-only spans make 0 calls to io_uring_register_iowq_aff.
  {
    ScopedIowqWrap wrap{0};
    std::array<int, 2> const negative_cpus{-1, -42};
    std::array<int, 1> const oversized_cpu{70000};
    EXPECT_FALSE(register_iowq_affinity(&ring, {}));
    EXPECT_FALSE(register_iowq_affinity(&ring, negative_cpus));
    EXPECT_FALSE(register_iowq_affinity(&ring, oversized_cpu));
    EXPECT_EQ(wrap.state.calls, 0U);
  }

  // 2. Stack mask path (< CPU_SETSIZE) passes exact cpusz and CPU bitmask.
  {
    ScopedIowqWrap wrap{0};
    std::array<int, 3> const small_cpus{0, 3, 7};
    EXPECT_TRUE(register_iowq_affinity(&ring, small_cpus));
    EXPECT_EQ(wrap.state.calls, 1U);
    EXPECT_EQ(wrap.state.last_ring, &ring);
    EXPECT_EQ(wrap.state.last_cpusz, sizeof(cpu_set_t));
    EXPECT_EQ(wrap.state.last_cpus, (std::vector<int>{0, 3, 7}));
  }

  // 3. Dynamic CPU_ALLOC path (>= CPU_SETSIZE) passes exact cpusz and filtered CPU bitmask.
  {
    ScopedIowqWrap wrap{0};
    int const high_id = CPU_SETSIZE + 64;
    std::array<int, 3> const mixed_high_cpus{-1, 2, high_id};
    EXPECT_TRUE(register_iowq_affinity(&ring, mixed_high_cpus));
    EXPECT_EQ(wrap.state.calls, 1U);
    EXPECT_EQ(wrap.state.last_ring, &ring);
    EXPECT_EQ(wrap.state.last_cpusz, CPU_ALLOC_SIZE(static_cast<std::size_t>(high_id) + 1));
    EXPECT_EQ(wrap.state.last_cpus, (std::vector<int>{2, high_id}));
  }

  // Exercise the production call site as well as the mask builder.
  {
    namespace net = kvikio::experimental::detail::net;
    ScopedIowqWrap wrap{0};
    net::transport_options opts{};
    opts.iowq_cpus = {-1, 2, CPU_SETSIZE + 64};
    net::uring_transport transport{opts, {}};
    EXPECT_EQ(wrap.state.calls, 1U);
    EXPECT_EQ(wrap.state.last_cpus, (std::vector<int>{2, CPU_SETSIZE + 64}));
  }

  // 4. End-to-end -EINVAL / -ENOSYS warn-once degradation through register_iowq_affinity.
  std::array<int, 1> const single_cpu{0};
  reset_placement_warnings_for_testing();
  {
    ScopedIowqWrap wrap{-EINVAL};
#if KVIKIO_LOG_ACTIVE_LEVEL <= RAPIDS_LOGGER_LOG_LEVEL_WARN
    ScopedLogCapture capture;
#endif
    EXPECT_FALSE(register_iowq_affinity(&ring, single_cpu));
    EXPECT_FALSE(register_iowq_affinity(&ring, single_cpu));
    wrap.state.forced_rc = -ENOSYS;
    EXPECT_FALSE(register_iowq_affinity(&ring, single_cpu));
    EXPECT_EQ(wrap.state.calls, 3U);
#if KVIKIO_LOG_ACTIVE_LEVEL <= RAPIDS_LOGGER_LOG_LEVEL_WARN
    EXPECT_EQ(capture.count_occurrences("io_uring_register_iowq_aff unavailable"), 1U);
#endif
  }

  reset_placement_warnings_for_testing();
  {
    ScopedIowqWrap wrap{-ENOSYS};
#if KVIKIO_LOG_ACTIVE_LEVEL <= RAPIDS_LOGGER_LOG_LEVEL_WARN
    ScopedLogCapture capture;
#endif
    EXPECT_FALSE(register_iowq_affinity(&ring, single_cpu));
    EXPECT_FALSE(register_iowq_affinity(&ring, single_cpu));
    EXPECT_EQ(wrap.state.calls, 2U);
#if KVIKIO_LOG_ACTIVE_LEVEL <= RAPIDS_LOGGER_LOG_LEVEL_WARN
    EXPECT_EQ(capture.count_occurrences("io_uring_register_iowq_aff unavailable"), 1U);
#endif
  }

  // 5. Real kernel passthrough succeeds on Linux >= 5.15 (graceful degrade only on < 5.15).
  auto const mine = get_current_thread_affinity();
  ASSERT_FALSE(mine.empty());
  {
    ScopedIowqWrap passthrough;
    bool const registered = register_iowq_affinity(&ring, mine);
    EXPECT_EQ(passthrough.state.calls, 1U);
    EXPECT_EQ(passthrough.state.last_ring, &ring);
    EXPECT_EQ(passthrough.state.last_cpus, mine);
    if (kernel_at_least(5, 15)) {
      EXPECT_TRUE(registered);
    } else {
      (void)registered;
    }
  }
}

TEST(HttpReactorPlacementTest, describe_http_pool_formats_startup_line)
{
  auto const nic  = std::optional<nic_topology>{steered_nic()};
  auto const plan = plan_http_reactors(0, true, nic, iota_cpus(0, 48));
  reactor_priority prio;
  prio.description = "nice -20";
  auto const line  = describe_http_pool(plan, nic, prio);
  EXPECT_EQ(line.rfind("http: 8 reactors (from_irqs), nic ens5 numa 0 mtu 9001 "
                       "queues 8 irqs 100-107 on cpus 0-7 pinned 0-7 prio nice -20; ",
                       0),
            0U);

  auto const fallback =
    describe_http_pool(plan_http_reactors(0, true, std::nullopt, {}), std::nullopt, {});
  EXPECT_EQ(fallback.rfind("http: 2 reactors (default), nic unknown pinned no prio default; ", 0),
            0U);

  // Locale-independent formatting: numeric fields (e.g. mtu 9001) never gain thousands separators.
  {
    ScopedGroupingLocale grouping_locale;
    EXPECT_EQ(describe_http_pool(plan, nic, prio), line);
  }
}

TEST(HttpReactorPlacementTest, live_host_pool_plan_smoke)
{
  http_placement_config cfg;
  auto const snapshot = discover_and_plan_http_reactors(cfg);
  EXPECT_GE(snapshot.plan.num_reactors, 1U);

  reactor_placement placed;
  std::thread([&] {
    placed = apply_reactor_thread_placement(snapshot.plan, 0, cfg.raise_reactor_priority);
  }).join();
  auto const summary = describe_http_pool(snapshot.plan, snapshot.nic, placed.priority);
  EXPECT_FALSE(summary.empty());

  auto expected = snapshot.plan.pin_cpus;
  std::sort(expected.begin(), expected.end());
  expected.erase(std::unique(expected.begin(), expected.end()), expected.end());
  EXPECT_EQ(planned_http_reactor_cpus(cfg), expected);
}
