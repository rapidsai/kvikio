/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <chrono>
#include <string>
#include <string_view>

#include "experimental/http/s3/sigv4.hpp"

#include <kvikio/experimental/http_options.hpp>

namespace kvikio::experimental::detail::http::s3 {

/// Internal state shared by `SigV4PresignedAuthorizer` and `SigV4HeaderAuthorizer`.
class sigv4_authorizer_core {
 public:
  sigv4_authorizer_core(S3Credentials credentials, std::string region, std::string endpoint);
  ~sigv4_authorizer_core() noexcept;
  sigv4_authorizer_core(sigv4_authorizer_core const&)            = delete;
  sigv4_authorizer_core& operator=(sigv4_authorizer_core const&) = delete;
  sigv4_authorizer_core(sigv4_authorizer_core&&)                 = delete;
  sigv4_authorizer_core& operator=(sigv4_authorizer_core&&)      = delete;

  [[nodiscard]] AuthorizedRequest authorize_presigned(ObjectRef const& object,
                                                      HttpMethod method,
                                                      std::chrono::seconds timeout,
                                                      std::chrono::seconds default_ttl) const;

  [[nodiscard]] AuthorizedRequest authorize_list_presigned(std::string_view bucket,
                                                           std::string_view canonical_query,
                                                           std::chrono::seconds timeout,
                                                           std::chrono::seconds default_ttl) const;

  [[nodiscard]] AuthorizedRequest authorize_header(ObjectRef const& object,
                                                   HttpMethod method) const;

  [[nodiscard]] AuthorizedRequest authorize_list_header(std::string_view bucket,
                                                        std::string_view canonical_query) const;

 private:
  struct cleansed_signer {
    sigv4_signer_config config{};

    cleansed_signer() = default;
    ~cleansed_signer() noexcept;
    cleansed_signer(cleansed_signer const&)            = delete;
    cleansed_signer& operator=(cleansed_signer const&) = delete;
    cleansed_signer(cleansed_signer&&)                 = delete;
    cleansed_signer& operator=(cleansed_signer&&)      = delete;
  };

  cleansed_signer _signer{};
  std::string _scheme{};
  std::string _host{};
};

}  // namespace kvikio::experimental::detail::http::s3
