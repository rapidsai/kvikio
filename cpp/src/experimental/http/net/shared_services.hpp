/*
 * SPDX-FileCopyrightText: Copyright (c) 2026-2027, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

/**
 * @file shared_services.hpp
 * @brief Context-wide services shared by all HTTP reactors: OpenSSL TLS provider and the
 *        single asynchronous DNS resolver thread.
 *
 * Constructed explicitly during HTTP context initialization (no lazy initialization on first
 * request). Both TLS provider creation (`tls::make_openssl_provider`) and DNS resolver thread
 * startup (`dns_resolver`) execute in the constructor so any configuration, trust-store, or
 * thread-creation error propagates immediately and rolls back construction cleanly.
 */

#include <memory>
#include <string_view>

#include "experimental/http/net/dns_resolver.hpp"
#include "experimental/http/tls/tls.hpp"

namespace kvikio::experimental::detail::net {

/// DMI / hypervisor hint of an EC2 instance (`<sysfs>/devices/virtual/dmi/id/{sys,board}_vendor`
/// == "Amazon EC2", or `<sysfs>/hypervisor/uuid` starting with "ec2").
[[nodiscard]] bool ec2_platform(std::string_view sysfs_root = "/sys") noexcept;

/// Whether kTLS receive SQEs (head, body, and control-record drain after `-EIO`) use `IOSQE_ASYNC`.
/// Enabled for `iowq` and for `automatic` on EC2. Disabled for `inline_`.
[[nodiscard]] bool ktls_recv_async(tls::recv_placement placement, bool on_ec2) noexcept;

/// Context-wide services shared by all reactors of one HTTP transport context.
class shared_services {
 public:
  /// Explicitly initialize the OpenSSL TLS provider and start the DNS resolver thread.
  /// @throws std::system_error / std::bad_alloc on TLS config/trust-store error or thread-start
  ///         failure (clean RAII rollback).
  explicit shared_services(tls::config const& tls_policy, dns_options const& dns_opts = {});

  shared_services(shared_services const&)            = delete;
  shared_services& operator=(shared_services const&) = delete;

  [[nodiscard]] dns_resolver& dns() noexcept { return *_dns; }
  [[nodiscard]] dns_resolver const& dns() const noexcept { return *_dns; }
  [[nodiscard]] std::shared_ptr<tls::provider const> const& tls() const noexcept { return _tls; }
  [[nodiscard]] bool on_ec2() const noexcept { return _on_ec2; }

 private:
  std::shared_ptr<tls::provider const> _tls;
  std::unique_ptr<dns_resolver> _dns;
  bool _on_ec2{false};
};

}  // namespace kvikio::experimental::detail::net
