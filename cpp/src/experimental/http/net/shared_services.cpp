/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "experimental/http/net/shared_services.hpp"

#include <cstdio>
#include <cstring>
#include <string>

namespace kvikio::experimental::detail::net {

namespace {

[[nodiscard]] bool read_sysfs_prefix(std::string const& path, char const* prefix) noexcept
{
  FILE* f = std::fopen(path.c_str(), "rb");
  if (f == nullptr) { return false; }
  char buf[64]{};
  std::size_t const n = std::fread(buf, 1, sizeof(buf) - 1, f);
  std::fclose(f);
  std::size_t const plen = std::strlen(prefix);
  return n >= plen && std::memcmp(buf, prefix, plen) == 0;
}

}  // namespace

bool ec2_platform(std::string_view sysfs_root) noexcept
{
  try {
    std::string const root(sysfs_root);
    if (read_sysfs_prefix(root + "/devices/virtual/dmi/id/sys_vendor", "Amazon EC2")) {
      return true;
    }
    if (read_sysfs_prefix(root + "/devices/virtual/dmi/id/board_vendor", "Amazon EC2")) {
      return true;
    }
    if (read_sysfs_prefix(root + "/hypervisor/uuid", "ec2")) { return true; }
    if (read_sysfs_prefix(root + "/hypervisor/uuid", "EC2")) { return true; }
  } catch (...) {
    return false;
  }
  return false;
}

bool ktls_recv_async(tls::recv_placement placement, bool on_ec2) noexcept
{
  switch (placement) {
    case tls::recv_placement::iowq: return true;
    case tls::recv_placement::inline_: return false;
    case tls::recv_placement::automatic: return on_ec2;
  }
  return false;
}

shared_services::shared_services(tls::config const& tls_policy, dns_options const& dns_opts)
  : _tls(tls::make_openssl_provider(tls_policy)),
    _dns(std::make_unique<dns_resolver>(dns_opts)),
    _on_ec2(ec2_platform())
{
}

}  // namespace kvikio::experimental::detail::net
