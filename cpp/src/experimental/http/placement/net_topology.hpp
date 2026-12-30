/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

/// @file net_topology.hpp
/// @brief Linux sysfs/procfs network-interface topology discovery for HTTP reactor placement.
///
/// Inspects which NUMA node the egress NIC belongs to, how many queues it has, and which CPUs
/// service those queues' interrupts. All paths resolve under configurable roots
/// (`discovery_roots`) so tests can supply synthetic `/sys` and `/proc` directory trees without
/// privileges, netlink, CUDA, or OpenSSL.

#include <cstddef>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace kvikio::experimental::detail::http {

/// Mount roots for kernel pseudo filesystems. Paths resolve as `sysfs_root/"sys/..."` and
/// `procfs_root/"proc/..."`; defaults address the live host.
struct discovery_roots {
  std::filesystem::path sysfs_root{"/"};
  std::filesystem::path procfs_root{"/"};
};

/// One interrupt servicing a NIC queue.
struct nic_queue_irq {
  int irq{-1};
  /// Queue index parsed from the interrupt action name (e.g. `ens5-TxRx-3` -> 3,
  /// `mlx5_comp3@pci:...` -> 3).
  int queue{-1};
  /// Effective delivery CPUs from `/proc/irq/<irq>/effective_affinity_list`, falling back to
  /// `smp_affinity_list` when absent. Ascending, distinct.
  std::vector<int> cpus;
  /// Requested affinity mask from `/proc/irq/<irq>/smp_affinity_list` (empty when unreadable).
  /// On x86, effective affinity is typically a single CPU selected by the kernel from this mask,
  /// so steering requires a narrow requested mask as well.
  std::vector<int> requested_cpus;
};

/// Discovered topology of one network interface.
struct nic_topology {
  std::string interface;
  /// PCI address of the backing device (e.g. `0000:00:05.0`); empty for virtual interfaces.
  std::string pci_address;
  int numa_node{-1};  ///< -1 when unknown
  int mtu{0};
  unsigned rx_queues{0};
  unsigned tx_queues{0};
  /// Queue IRQs ordered by `(queue, irq)`. Control/misc vectors are excluded.
  std::vector<nic_queue_irq> queue_irqs;
  /// Ascending, distinct union of `queue_irqs[*].cpus`.
  std::vector<int> irq_cpus;
  /// CPUs of `numa_node`, or online CPUs when the node is unknown/unreadable. Ascending, distinct.
  std::vector<int> node_cpus;

  /// Default threshold for `irqs_steered()`: each queue IRQ delivered to a single CPU.
  static constexpr std::size_t default_steered_max_cpus = 1;

  /// Whether queue IRQs are steered onto a strict subset of `node_cpus` rather than spread.
  [[nodiscard]] bool irqs_steered(
    std::size_t max_cpus_per_irq = default_steered_max_cpus) const noexcept;
};

/// Parse a Linux kernel CPU list (e.g. `"0-3,8,10-11"` or `"0-31:2/4"`).
/// Returns ascending, distinct CPU ids, or empty on empty/malformed input.
[[nodiscard]] std::vector<int> parse_cpu_list(std::string_view text);

/// Format CPU ids as a compact kernel-style list (e.g. `{0,1,2,5}` -> `"0-2,5"`).
[[nodiscard]] std::string format_cpu_list(std::vector<int> const& cpus);

/// Online CPUs from `/sys/devices/system/cpu/online` (empty if unreadable).
[[nodiscard]] std::vector<int> online_cpus(discovery_roots const& roots = {});

/// CPUs of NUMA node `node` from `/sys/devices/system/node/node<N>/cpulist` (empty if missing or
/// `node < 0`).
[[nodiscard]] std::vector<int> cpus_of_numa_node(int node, discovery_roots const& roots = {});

/// Default egress route interface: IPv4 (`/proc/net/route`, lowest metric) first, then IPv6
/// (`/proc/net/ipv6_route`, `::/0`, lowest metric). Down, reject, and `lo` routes are skipped.
[[nodiscard]] std::optional<std::string> default_route_interface(discovery_roots const& roots = {});

/// Select the egress interface: `configured` when non-empty, otherwise `default_route_interface`.
/// Never returns `lo`.
[[nodiscard]] std::optional<std::string> select_egress_interface(std::string_view configured,
                                                                 discovery_roots const& roots = {});

/// Discover topology and queue IRQs of `interface`.
/// Queue IRQs are read from `/sys/class/net/<if>/device/msi_irqs` (when present) and matched
/// against `/proc/interrupts` queue action names for ENA, mlx5, ice, i40e, and generic MSI-X
/// drivers, excluding control/misc vectors. Returns `std::nullopt` when `interface` does not exist,
/// is `lo`, or contains invalid path characters.
[[nodiscard]] std::optional<nic_topology> discover_nic(std::string_view interface,
                                                       discovery_roots const& roots = {});

}  // namespace kvikio::experimental::detail::http
