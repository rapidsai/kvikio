/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <algorithm>
#include <array>
#include <cctype>
#include <charconv>
#include <cstdint>
#include <fstream>
#include <limits>
#include <set>
#include <system_error>
#include <unordered_set>
#include <utility>

#include "experimental/http/placement/net_topology.hpp"

namespace kvikio::experimental::detail::http {

namespace {

namespace fs = std::filesystem;

constexpr unsigned rtf_up     = 0x0001;
constexpr unsigned rtf_reject = 0x0200;
constexpr int max_cpu_id      = 65535;  // bounds malformed ranges while covering huge hosts

struct cpu_range_item {
  int lo{0};
  int hi{0};
  int used{0};
  int group{0};
};

fs::path sys_path(discovery_roots const& roots, std::string_view rel)
{
  return roots.sysfs_root / "sys" / fs::path(rel);
}

fs::path proc_path(discovery_roots const& roots, std::string_view rel)
{
  return roots.procfs_root / "proc" / fs::path(rel);
}

std::string_view trim(std::string_view text)
{
  while (!text.empty() && std::isspace(static_cast<unsigned char>(text.front())) != 0) {
    text.remove_prefix(1);
  }
  while (!text.empty() && std::isspace(static_cast<unsigned char>(text.back())) != 0) {
    text.remove_suffix(1);
  }
  return text;
}

bool is_valid_interface_name(std::string_view interface)
{
  return !interface.empty() && interface != "lo" && interface != "." && interface != ".." &&
         interface.find('/') == std::string_view::npos &&
         interface.find('\0') == std::string_view::npos;
}

/// First line of `path`, trimmed; `std::nullopt` when unreadable.
std::optional<std::string> read_line(fs::path const& path)
{
  std::ifstream in(path);
  if (!in) { return std::nullopt; }
  std::string line;
  std::getline(in, line);
  if (in.bad()) { return std::nullopt; }
  return std::string{trim(line)};
}

template <typename T>
std::optional<T> parse_number(std::string_view text, int base = 10)
{
  text = trim(text);
  if (text.empty()) { return std::nullopt; }
  T value{};
  auto const* first = text.data();
  auto const* last  = text.data() + text.size();
  auto [ptr, ec]    = std::from_chars(first, last, value, base);
  if (ec != std::errc{} || ptr != last) { return std::nullopt; }
  return value;
}

std::optional<int> read_int(fs::path const& path)
{
  auto const line = read_line(path);
  if (!line) { return std::nullopt; }
  return parse_number<int>(*line);
}

std::vector<int> read_cpu_list(fs::path const& path)
{
  auto const line = read_line(path);
  if (!line) { return {}; }
  return parse_cpu_list(*line);
}

std::vector<std::string_view> split_ws(std::string_view text)
{
  std::vector<std::string_view> out;
  std::size_t i = 0;
  while (i < text.size()) {
    while (i < text.size() && std::isspace(static_cast<unsigned char>(text[i])) != 0) {
      ++i;
    }
    auto const start = i;
    while (i < text.size() && std::isspace(static_cast<unsigned char>(text[i])) == 0) {
      ++i;
    }
    if (i > start) { out.push_back(text.substr(start, i - start)); }
  }
  return out;
}

/// Match `<domain>:BB:DD.F` in hex with 4-8 hex-digit PCI domain (e.g. `0000:00:05.0`,
/// `10000:00:05.0` on VMD / Hyper-V hosts).
bool looks_like_pci_address(std::string_view text)
{
  auto const n = text.size();
  if (n < 12 || n > 16) { return false; }
  for (std::size_t i = 0; i < n; ++i) {
    char const ch = text[i];
    if (i == n - 8 || i == n - 5) {
      if (ch != ':') { return false; }
    } else if (i == n - 2) {
      if (ch != '.') { return false; }
    } else if (std::isxdigit(static_cast<unsigned char>(ch)) == 0) {
      return false;
    }
  }
  return true;
}

/// Control/management vectors are never data queues.
bool is_control_vector_name(std::string_view name)
{
  static constexpr std::array<std::string_view, 6> control_tokens{
    "async", "cmd", "mgmnt", "mgmt", "ctrl", "aenq"};
  std::string lower(name);
  std::transform(lower.begin(), lower.end(), lower.begin(), [](unsigned char ch) {
    return static_cast<char>(std::tolower(ch));
  });
  return std::any_of(control_tokens.begin(), control_tokens.end(), [&](std::string_view token) {
    return lower.find(token) != std::string_view::npos;
  });
}

/// Trailing decimal token (e.g. `"TxRx-3"` -> 3, `"3"` -> 3, `"mlx5_comp12"` -> 12).
std::optional<int> trailing_index(std::string_view text, bool require_separator)
{
  std::size_t digits = 0;
  while (digits < text.size() &&
         std::isdigit(static_cast<unsigned char>(text[text.size() - 1 - digits])) != 0) {
    ++digits;
  }
  if (digits == 0) { return std::nullopt; }
  auto const head = text.substr(0, text.size() - digits);
  if (require_separator && !head.empty() && head.back() != '-' && head.back() != '_') {
    return std::nullopt;
  }
  return parse_number<int>(text.substr(text.size() - digits));
}

/// Queue index parsed from an interrupt action name servicing `ifname` or PCI device `pci`.
std::optional<int> queue_of_irq_name(std::string_view name,
                                     std::string_view ifname,
                                     std::string_view pci)
{
  if (name.empty()) { return std::nullopt; }

  // Handles `<if>-TxRx-N`, `<if>-Tx-Rx-N`, `<if>-rx-N`, `<if>-tx-N`, `<if>-N`, and
  // driver-prefixed `<drv>-<if>-TxRx-N` / `<drv>-<pci>-TxRx-N` (ENA, ice, i40e, generic).
  auto const prefixed = [&](std::string_view token,
                            bool check_control_outside) -> std::optional<int> {
    if (token.empty()) { return std::nullopt; }
    for (auto pos = name.find(token); pos != std::string_view::npos;
         pos      = name.find(token, pos + 1)) {
      auto const end = pos + token.size();
      if (pos != 0 && name[pos - 1] != '-') { continue; }
      if (end + 1 >= name.size() || name[end] != '-') { continue; }
      auto const prefix = name.substr(0, pos);
      auto const suffix = name.substr(end + 1);
      if (check_control_outside &&
          (is_control_vector_name(prefix) || is_control_vector_name(suffix))) {
        return std::nullopt;
      }
      return trailing_index(suffix, /*require_separator=*/true);
    }
    return std::nullopt;
  };
  if (auto queue = prefixed(ifname, /*check_control_outside=*/true)) { return queue; }
  if (is_control_vector_name(name)) { return std::nullopt; }
  if (pci.empty()) { return std::nullopt; }
  if (auto queue = prefixed(pci, /*check_control_outside=*/false)) { return queue; }

  // Handles `<driver>_comp<N>@pci:<addr>` (mlx5) and `<name><N>@<addr>`.
  auto const at_pos = name.rfind('@');
  if (at_pos == std::string_view::npos) { return std::nullopt; }
  auto owner = name.substr(at_pos + 1);
  if (owner.substr(0, 4) == "pci:") { owner.remove_prefix(4); }
  if (owner != pci) { return std::nullopt; }
  return trailing_index(name.substr(0, at_pos), /*require_separator=*/false);
}

/// Read `(irq, action_name)` pairs from `/proc/interrupts`.
std::vector<std::pair<int, std::string>> read_interrupt_names(discovery_roots const& roots)
{
  std::vector<std::pair<int, std::string>> out;
  std::ifstream in(proc_path(roots, "interrupts"));
  if (!in) { return out; }
  std::string line;
  std::getline(in, line);  // CPU header
  while (std::getline(in, line)) {
    auto const tokens = split_ws(line);
    if (tokens.size() < 2) { continue; }
    auto label = tokens.front();
    if (label.empty() || label.back() != ':') { continue; }
    label.remove_suffix(1);
    auto const irq = parse_number<int>(label);
    if (!irq || *irq < 0) { continue; }  // NMI, LOC, malformed negative
    auto name = tokens.back();
    if (!name.empty() && name.back() == ',') { name.remove_suffix(1); }
    out.emplace_back(*irq, std::string{name});
  }
  return out;
}

/// Read the device's MSI/MSI-X vector numbers; `std::nullopt` when `msi_irqs` is absent.
std::optional<std::unordered_set<int>> read_msi_irqs(fs::path const& device_dir)
{
  std::error_code ec;
  auto const dir = device_dir / "msi_irqs";
  if (!fs::is_directory(dir, ec) || ec) { return std::nullopt; }
  auto it = fs::directory_iterator(dir, ec);
  if (ec) { return std::nullopt; }
  std::unordered_set<int> irqs;
  for (; !ec && it != fs::directory_iterator(); it.increment(ec)) {
    auto const irq = parse_number<int>(it->path().filename().string());
    if (irq && *irq >= 0) { irqs.insert(*irq); }
  }
  return irqs;
}

std::string pci_address_of(fs::path const& device_link)
{
  std::error_code ec;
  fs::path target;
  if (fs::is_symlink(device_link, ec) && !ec) {
    target = fs::read_symlink(device_link, ec);
  } else if (fs::exists(device_link, ec) && !ec) {
    target = fs::canonical(device_link, ec);
  }
  if (ec || target.empty()) { return {}; }
  // Strip any trailing separator so `.filename()` yields the PCI directory component.
  auto const normalized = target.lexically_normal();
  auto name             = normalized.filename().string();
  if (name.empty() || name == ".") { name = normalized.parent_path().filename().string(); }
  return looks_like_pci_address(name) ? name : std::string{};
}

unsigned count_queue_dirs(fs::path const& queues_dir, std::string_view prefix)
{
  std::error_code ec;
  unsigned count = 0;
  if (!fs::is_directory(queues_dir, ec) || ec) { return 0; }
  for (auto it = fs::directory_iterator(queues_dir, ec); !ec && it != fs::directory_iterator();
       it.increment(ec)) {
    auto const name = it->path().filename().string();
    if (name.size() > prefix.size() && std::string_view{name}.substr(0, prefix.size()) == prefix) {
      ++count;
    }
  }
  return count;
}

bool is_all_zero_hex(std::string_view text)
{
  return !text.empty() && std::all_of(text.begin(), text.end(), [](char ch) { return ch == '0'; });
}

std::optional<std::string> default_route_v4(discovery_roots const& roots)
{
  std::ifstream in(proc_path(roots, "net/route"));
  if (!in) { return std::nullopt; }
  std::string line;
  std::getline(in, line);  // header
  std::optional<std::string> best;
  std::uint64_t best_metric = 0;
  while (std::getline(in, line)) {
    // Iface Destination Gateway Flags RefCnt Use Metric Mask MTU Window IRTT
    auto const fields = split_ws(line);
    if (fields.size() < 8) { continue; }
    if (!is_valid_interface_name(fields[0]) || !is_all_zero_hex(fields[1]) ||
        !is_all_zero_hex(fields[7])) {
      continue;
    }
    auto const flags  = parse_number<unsigned>(fields[3], 16);
    auto const metric = parse_number<std::uint64_t>(fields[6]);
    if (!flags || !metric || (*flags & rtf_up) == 0 || (*flags & rtf_reject) != 0) { continue; }
    if (!best.has_value() || *metric < best_metric) {
      best_metric = *metric;
      best        = std::string{fields[0]};
    }
  }
  return best;
}

std::optional<std::string> default_route_v6(discovery_roots const& roots)
{
  std::ifstream in(proc_path(roots, "net/ipv6_route"));
  if (!in) { return std::nullopt; }
  std::string line;
  std::optional<std::string> best;
  std::uint64_t best_metric = 0;
  while (std::getline(in, line)) {
    // dst dst_plen src src_plen next_hop metric refcnt use flags dev
    auto const fields = split_ws(line);
    if (fields.size() < 10) { continue; }
    if (!is_valid_interface_name(fields[9]) || !is_all_zero_hex(fields[0]) ||
        !is_all_zero_hex(fields[1]) || !is_all_zero_hex(fields[3])) {
      continue;
    }
    auto const flags  = parse_number<unsigned>(fields[8], 16);
    auto const metric = parse_number<std::uint64_t>(fields[5], 16);
    if (!flags || !metric || (*flags & rtf_up) == 0 || (*flags & rtf_reject) != 0) { continue; }
    if (!best.has_value() || *metric < best_metric) {
      best_metric = *metric;
      best        = std::string{fields[9]};
    }
  }
  return best;
}

}  // namespace

bool nic_topology::irqs_steered(std::size_t max_cpus_per_irq) const noexcept
{
  if (max_cpus_per_irq == 0 || queue_irqs.empty() || irq_cpus.empty() || node_cpus.empty()) {
    return false;
  }
  for (auto const& irq : queue_irqs) {
    if (irq.cpus.empty() || irq.cpus.size() > max_cpus_per_irq) { return false; }
    // On x86, effective affinity is typically one CPU picked from the requested mask; steering
    // requires that the requested mask itself (when readable) is also no wider than the threshold.
    if (irq.requested_cpus.size() > max_cpus_per_irq) { return false; }
  }
  // Strict subset: every IRQ CPU belongs to the node and the node has additional cores.
  if (irq_cpus.size() >= node_cpus.size()) { return false; }
  return std::includes(node_cpus.begin(), node_cpus.end(), irq_cpus.begin(), irq_cpus.end());
}

std::vector<int> parse_cpu_list(std::string_view text)
{
  text = trim(text);
  if (text.empty()) { return {}; }

  // Validate all range items up front before expanding so malformed trailing tokens never cause
  // large intermediate allocations.
  std::vector<cpu_range_item> ranges;
  int max_seen            = 0;
  std::size_t total_count = 0;

  while (true) {
    auto const comma = text.find(',');
    auto item        = trim(text.substr(0, comma));
    if (item.empty()) { return {}; }

    int used  = 0;
    int group = 0;
    if (auto const colon = item.find(':'); colon != std::string_view::npos) {
      auto const stride = item.substr(colon + 1);
      auto const slash  = stride.find('/');
      if (slash == std::string_view::npos) { return {}; }
      auto const parsed_used  = parse_number<int>(stride.substr(0, slash));
      auto const parsed_group = parse_number<int>(stride.substr(slash + 1));
      if (!parsed_used || !parsed_group || *parsed_used <= 0 || *parsed_group <= 0 ||
          *parsed_used > *parsed_group) {
        return {};
      }
      used  = *parsed_used;
      group = *parsed_group;
      item  = item.substr(0, colon);
    }

    auto const dash      = item.find('-');
    auto const parsed_lo = parse_number<int>(item.substr(0, dash));
    auto const parsed_hi =
      dash == std::string_view::npos ? parsed_lo : parse_number<int>(item.substr(dash + 1));
    if (!parsed_lo || !parsed_hi || *parsed_lo < 0 || *parsed_hi < *parsed_lo ||
        *parsed_hi > max_cpu_id) {
      return {};
    }

    ranges.push_back(cpu_range_item{*parsed_lo, *parsed_hi, used, group});
    max_seen = std::max(max_seen, *parsed_hi);
    if (total_count <= 4096) {
      total_count += static_cast<std::size_t>(*parsed_hi - *parsed_lo) + 1;
    }

    if (comma == std::string_view::npos) { break; }
    text = text.substr(comma + 1);
    if (text.empty()) { return {}; }  // reject trailing comma
  }

  // Use a bounded bitmap for large/repeated expansions (<= 64 KiB for max_cpu_id = 65535);
  // sort+unique a small vector otherwise to avoid allocating a bitmap for sparse high CPU ids.
  if (total_count > 4096) {
    std::vector<std::uint8_t> present(static_cast<std::size_t>(max_seen) + 1, 0);
    std::size_t unique_count = 0;
    for (auto const& range : ranges) {
      for (int cpu = range.lo; cpu <= range.hi; ++cpu) {
        if (range.group == 0 || (cpu - range.lo) % range.group < range.used) {
          auto& slot = present[static_cast<std::size_t>(cpu)];
          if (slot == 0) {
            slot = 1;
            ++unique_count;
          }
        }
      }
    }
    std::vector<int> out;
    out.reserve(unique_count);
    for (std::size_t i = 0; i < present.size(); ++i) {
      if (present[i] != 0) { out.push_back(static_cast<int>(i)); }
    }
    return out;
  }

  std::vector<int> out;
  out.reserve(total_count);
  for (auto const& range : ranges) {
    for (int cpu = range.lo; cpu <= range.hi; ++cpu) {
      if (range.group == 0 || (cpu - range.lo) % range.group < range.used) { out.push_back(cpu); }
    }
  }
  std::sort(out.begin(), out.end());
  out.erase(std::unique(out.begin(), out.end()), out.end());
  return out;
}

std::string format_cpu_list(std::vector<int> const& cpus)
{
  std::vector<int> sorted(cpus);
  std::sort(sorted.begin(), sorted.end());
  sorted.erase(std::unique(sorted.begin(), sorted.end()), sorted.end());
  std::string out;
  for (std::size_t i = 0; i < sorted.size();) {
    auto end = i;
    while (end + 1 < sorted.size() && sorted[end] < std::numeric_limits<int>::max() &&
           sorted[end + 1] == sorted[end] + 1) {
      ++end;
    }
    if (i != 0) { out.push_back(','); }
    out += std::to_string(sorted[i]);
    if (end > i) {
      out.push_back('-');
      out += std::to_string(sorted[end]);
    }
    i = end + 1;
  }
  return out;
}

std::vector<int> online_cpus(discovery_roots const& roots)
{
  return read_cpu_list(sys_path(roots, "devices/system/cpu/online"));
}

std::vector<int> cpus_of_numa_node(int node, discovery_roots const& roots)
{
  if (node < 0) { return {}; }
  return read_cpu_list(
    sys_path(roots, "devices/system/node/node" + std::to_string(node) + "/cpulist"));
}

std::optional<std::string> default_route_interface(discovery_roots const& roots)
{
  if (auto iface = default_route_v4(roots)) { return iface; }
  return default_route_v6(roots);
}

std::optional<std::string> select_egress_interface(std::string_view configured,
                                                   discovery_roots const& roots)
{
  if (!configured.empty()) {
    if (!is_valid_interface_name(configured)) { return std::nullopt; }
    return std::string{configured};
  }
  return default_route_interface(roots);
}

std::optional<nic_topology> discover_nic(std::string_view interface, discovery_roots const& roots)
{
  if (!is_valid_interface_name(interface)) { return std::nullopt; }
  std::error_code ec;
  auto const if_dir = sys_path(roots, "class/net") / std::string{interface};
  if (!fs::is_directory(if_dir, ec) || ec) { return std::nullopt; }

  nic_topology topo;
  topo.interface      = std::string{interface};
  auto const dev      = if_dir / "device";
  topo.pci_address    = pci_address_of(dev);
  auto const raw_numa = read_int(dev / "numa_node").value_or(-1);
  topo.numa_node      = raw_numa < -1 ? -1 : raw_numa;
  auto const raw_mtu  = read_int(if_dir / "mtu").value_or(0);
  topo.mtu            = raw_mtu > 0 ? raw_mtu : 0;
  topo.rx_queues      = count_queue_dirs(if_dir / "queues", "rx-");
  topo.tx_queues      = count_queue_dirs(if_dir / "queues", "tx-");

  auto const msi = read_msi_irqs(dev);
  for (auto const& [irq, name] : read_interrupt_names(roots)) {
    if (msi && msi->count(irq) == 0) { continue; }
    auto const queue = queue_of_irq_name(name, interface, topo.pci_address);
    if (!queue) { continue; }
    nic_queue_irq entry;
    entry.irq            = irq;
    entry.queue          = *queue;
    auto const irq_dir   = proc_path(roots, "irq") / std::to_string(irq);
    entry.requested_cpus = read_cpu_list(irq_dir / "smp_affinity_list");
    entry.cpus           = read_cpu_list(irq_dir / "effective_affinity_list");
    if (entry.cpus.empty()) { entry.cpus = entry.requested_cpus; }
    topo.queue_irqs.push_back(std::move(entry));
  }
  std::sort(topo.queue_irqs.begin(), topo.queue_irqs.end(), [](auto const& lhs, auto const& rhs) {
    return std::pair{lhs.queue, lhs.irq} < std::pair{rhs.queue, rhs.irq};
  });

  std::set<int> irq_cpu_set;
  for (auto const& entry : topo.queue_irqs) {
    irq_cpu_set.insert(entry.cpus.begin(), entry.cpus.end());
  }
  topo.irq_cpus.assign(irq_cpu_set.begin(), irq_cpu_set.end());

  topo.node_cpus = cpus_of_numa_node(topo.numa_node, roots);
  if (topo.node_cpus.empty()) { topo.node_cpus = online_cpus(roots); }
  return topo;
}

}  // namespace kvikio::experimental::detail::http
