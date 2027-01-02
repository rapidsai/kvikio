/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

/// @file reactor_placement.hpp
/// @brief Sizing, CPU affinity pinning, optional priority elevation, and io-wq affinity
///        registration for HTTP transport reactor threads derived from egress NIC IRQ steering.

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "experimental/http/placement/net_topology.hpp"

struct io_uring;

namespace kvikio::experimental {
struct HttpOptions;
}

namespace kvikio::experimental::detail::http {

/// Reactor count used when `num_reactors == 0` and the NIC does not have steered queue IRQs.
inline constexpr std::size_t default_http_num_reactors = 2;

/// Placement inputs mirrored from `HttpOptions`.
struct http_placement_config {
  http_placement_config() = default;
  explicit http_placement_config(HttpOptions const& options);
  std::span<int const> cpus{};         ///< borrowed from options during planning
  std::size_t num_reactors{0};         ///< 0 = auto from steered NIC IRQs (else default 2)
  std::string interface;               ///< empty = default egress route interface
  bool pin_to_irq_cpus{true};          ///< pin reactors to steered NIC IRQ CPUs
  bool raise_reactor_priority{false};  ///< opt-in best-effort SCHED_FIFO / nice elevation
};

/// Outcome of sizing and planning the HTTP reactor pool.
struct http_pool_plan {
  /// Number of reactors to start (always >= 1).
  std::size_t num_reactors{0};
  /// Shared explicit mask, one IRQ CPU per reactor, or empty when unpinned.
  std::vector<int> pin_cpus;
  /// True when `num_reactors` was derived from steered NIC IRQs.
  bool from_irqs{false};
  /// True when `num_reactors` is the caller-configured (non-zero) count.
  bool configured{false};
  /// One-line human explanation of the placement decision for startup logging.
  std::string reason;
  bool shared_mask{false};  ///< every worker uses the entire mask
};

/// Result of attempting to elevate a pinned reactor thread's scheduling priority.
struct reactor_priority {
  enum class kind : std::uint8_t { unchanged, realtime_fifo, nice };
  kind achieved{kind::unchanged};
  /// `SCHED_FIFO` priority for `realtime_fifo`, nice value for `nice`, 0 for `unchanged`.
  int value{0};
  /// e.g. `"SCHED_FIFO 99"`, `"nice -20"`, or `"default (<why>)"`; empty reads as `"default"`.
  std::string description;
};

/// Result of applying a pool plan to the calling reactor thread.
struct reactor_placement {
  int cpu{-1};  ///< single CPU id, or -1 for a mask or no pin
  bool pinned{false};
  /// io-wq affinity for a pinned reactor's ring: the thread's inherited affinity minus every
  /// pinned CPU in the pool (ascending, distinct). Empty means leave io-wq at its default mask.
  std::vector<int> iowq_cpus;
  reactor_priority priority;
};

/// Combined NIC discovery and reactor pool plan snapshot.
struct http_pool_placement {
  std::optional<nic_topology> nic;
  http_pool_plan plan;
};

/// Read the calling thread's inherited CPU affinity mask (ascending, distinct).
/// Supports kernel CPU sets larger than `CPU_SETSIZE`. Returns empty on syscall or allocation
/// failure.
[[nodiscard]] std::vector<int> get_current_thread_affinity() noexcept;

/// Pin the calling thread to `cpu_ids` (must be non-empty, valid non-negative CPU ids).
/// Supports CPU ids >= `CPU_SETSIZE`. Returns false on invalid input or syscall failure.
[[nodiscard]] bool set_current_thread_affinity(std::span<int const> cpu_ids) noexcept;

/// Compute `inherited_cpus - unique(pin_cpus)` as an ascending, distinct CPU list.
[[nodiscard]] std::vector<int> compute_iowq_cpus(std::span<int const> inherited_cpus,
                                                 std::span<int const> pin_cpus);

/// Size and place the HTTP reactor pool given a discovered `nic` and explicit `inherited_cpus`.
/// Pins are always intersected with `inherited_cpus` and never widen the calling thread's cpuset.
/// When `pin_to_irq_cpus` is true and steered IRQ CPUs have an empty intersection with
/// `inherited_cpus`, emits a one-time warning (when `emit_warnings` is true) and degrades to
/// unpinned.
[[nodiscard]] http_pool_plan plan_http_reactors(
  std::size_t configured_num_reactors,
  bool pin_to_irq_cpus,
  std::optional<nic_topology> const& nic,
  std::vector<int> const& inherited_cpus,
  std::size_t steered_max_cpus_per_irq = nic_topology::default_steered_max_cpus,
  bool emit_warnings                   = true);

/// Convenience overload of `plan_http_reactors` using the calling thread's current CPU affinity.
[[nodiscard]] http_pool_plan plan_http_reactors(std::size_t configured_num_reactors,
                                                bool pin_to_irq_cpus,
                                                std::optional<nic_topology> const& nic);

/// Discover the egress NIC under `roots` and compute the HTTP reactor pool plan using explicit
/// `inherited_cpus`.
[[nodiscard]] http_pool_placement discover_and_plan_http_reactors(
  http_placement_config const& config,
  std::vector<int> const& inherited_cpus,
  discovery_roots const& roots = {});

/// Discover the egress NIC under `roots` and compute the HTTP reactor pool plan using the calling
/// thread's current CPU affinity.
[[nodiscard]] http_pool_placement discover_and_plan_http_reactors(
  http_placement_config const& config, discovery_roots const& roots = {});

/// Sorted, deduplicated CPU ids that HTTP reactors would pin to under `config` and explicit
/// `inherited_cpus` (empty when unpinned). Read-only query: does not emit placement warnings.
[[nodiscard]] std::vector<int> planned_http_reactor_cpus(http_placement_config const& config,
                                                         std::vector<int> const& inherited_cpus,
                                                         discovery_roots const& roots = {});

/// Sorted, deduplicated CPU ids that HTTP reactors would pin to under `config` using the calling
/// thread's current CPU affinity (empty when unpinned). Read-only query: does not emit placement
/// warnings.
[[nodiscard]] std::vector<int> planned_http_reactor_cpus(http_placement_config const& config,
                                                         discovery_roots const& roots = {});

/// Best-effort priority elevation for a pinned reactor thread (`SCHED_FIFO`, then `nice`).
/// Never throws.
[[nodiscard]] reactor_priority raise_reactor_priority() noexcept;

/// Apply `plan` to the calling thread for reactor `reactor_index`:
/// - Applies the shared CPU mask or the indexed IRQ pin within the inherited affinity;
/// - Computes `iowq_cpus = inherited_affinity - unique(plan.pin_cpus)` (sorted, distinct);
/// - When pinned and `raise_priority` is true, attempts `raise_reactor_priority()`.
/// Never throws; on partial allocation failure preserves any applied pin and clears `iowq_cpus`
/// and priority description cleanly.
[[nodiscard]] reactor_placement apply_reactor_thread_placement(http_pool_plan const& plan,
                                                               std::size_t reactor_index,
                                                               bool raise_priority) noexcept;

/// Best-effort `io_uring_register_iowq_aff` when `iowq_cpus` is non-empty.
/// Skips the syscall when `ring == nullptr` or `iowq_cpus` contains no valid CPU ids.
/// On `EINVAL` / `ENOSYS` (e.g. Linux < 5.15), logs a one-time warning and returns false without
/// throwing.
/// @return true if `io_uring_register_iowq_aff` succeeded, false if skipped or unsupported.
[[nodiscard]] bool register_iowq_affinity(io_uring* ring, std::span<int const> iowq_cpus) noexcept;

/// Process an `io_uring_register_iowq_aff` return code (`0` or negative `-errno`): returns true on
/// `0`, logs a one-time warning and returns false on `-EINVAL`/`-ENOSYS`, and returns false on any
/// other error without throwing.
[[nodiscard]] bool handle_iowq_affinity_result(int rc) noexcept;

/// Format a one-line startup diagnostic summarizing the reactor pool plan and NIC topology.
[[nodiscard]] std::string describe_http_pool(http_pool_plan const& plan,
                                             std::optional<nic_topology> const& nic,
                                             reactor_priority const& priority);

/// Reset process-wide warn-once latches so unit tests can deterministically verify warning output.
void reset_placement_warnings_for_testing() noexcept;

}  // namespace kvikio::experimental::detail::http
