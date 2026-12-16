/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cstddef>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <kvikio/defaults.hpp>
#include <kvikio/detail/utils.hpp>
#include <kvikio/hdfs.hpp>
#include <kvikio/remote_handle.hpp>
#include <kvikio/shim/libcurl.hpp>

#include "utils/env.hpp"
#include "utils/utils.hpp"

using ::testing::AllOf;
using ::testing::HasSubstr;
using ::testing::ThrowsMessage;

class CountingEndpoint : public kvikio::RemoteEndpoint {
 public:
  CountingEndpoint() : RemoteEndpoint{kvikio::RemoteEndpointType::HTTP} {}

  void setopt(kvikio::CurlHandle&) override { ++setopt_calls; }

  std::string str() const override { return "http://example.com/test"; }

  std::size_t get_file_size() override { return file_size; }

  void setup_range_request(kvikio::CurlHandle&, std::size_t, std::size_t) override
  {
    ++range_request_calls;
  }

  std::size_t file_size{100};
  int setopt_calls{};
  int range_request_calls{};
};

// libcurl reads a local file URL `file://` with the system call read(), and honors `CURLOPT_RANGE`.
// This endpoint therefore needs no server.
class LocalFileEndpoint : public kvikio::RemoteEndpoint {
 public:
  LocalFileEndpoint(std::string const& path, std::size_t size)
    : RemoteEndpoint{kvikio::RemoteEndpointType::HTTP}, url{"file://" + path}, file_size{size}
  {
  }

  void setopt(kvikio::CurlHandle& curl) override { curl.setopt(CURLOPT_URL, url.c_str()); }

  std::string str() const override { return url; }

  std::size_t get_file_size() override { return file_size; }

  void setup_range_request(kvikio::CurlHandle& curl,
                           std::size_t file_offset,
                           std::size_t size) override
  {
    auto const range = std::to_string(file_offset) + "-" + std::to_string(file_offset + size - 1);
    curl.setopt(CURLOPT_RANGE, range.c_str());
    curl.set_per_attempt_header_builder([this]() -> std::vector<std::string> {
      if (header_builder_throws) { throw std::runtime_error("header builder failed"); }
      return {};
    });
  }

  std::string url;
  std::size_t file_size;
  bool header_builder_throws{false};
};

class RemoteHandleTest : public testing::Test {
 protected:
  void SetUp() override
  {
    _sample_urls = {
      // Endpoint type: S3
      {"s3://bucket-name/object-key-name", kvikio::RemoteEndpointType::S3_PUBLIC},
      {"s3://bucket-name/object-key-name-dir/object-key-name-file",
       kvikio::RemoteEndpointType::S3_PUBLIC},
      {"https://bucket-name.s3.region-code.amazonaws.com/object-key-name",
       kvikio::RemoteEndpointType::S3_PUBLIC},
      {"https://s3.region-code.amazonaws.com/bucket-name/object-key-name",
       kvikio::RemoteEndpointType::S3_PUBLIC},
      {"https://bucket-name.s3.amazonaws.com/object-key-name",
       kvikio::RemoteEndpointType::S3_PUBLIC},
      {"https://s3.amazonaws.com/bucket-name/object-key-name",
       kvikio::RemoteEndpointType::S3_PUBLIC},
      {"https://bucket-name.s3-region-code.amazonaws.com/object-key-name",
       kvikio::RemoteEndpointType::S3_PUBLIC},
      {"https://s3-region-code.amazonaws.com/bucket-name/object-key-name",
       kvikio::RemoteEndpointType::S3_PUBLIC},

      // Endpoint type: S3 presigned URL
      {"https://bucket-name.s3.region-code.amazonaws.com/"
       "object-key-name?X-Amz-Algorithm=AWS4-HMAC-SHA256&X-Amz-Signature=sig&X-Amz-Credential=cred&"
       "X-Amz-SignedHeaders=host",
       kvikio::RemoteEndpointType::S3_PRESIGNED_URL},

      // Endpoint type: WebHDFS
      {"https://host:1234/webhdfs/v1/data.bin", kvikio::RemoteEndpointType::WEBHDFS},
    };
  }

  void TearDown() override {}

  void test_helper(kvikio::RemoteEndpointType expected_endpoint_type,
                   std::function<bool(const std::string&)> url_validity_checker)
  {
    for (auto const& [url, endpoint_type] : _sample_urls) {
      if (endpoint_type == expected_endpoint_type) {
        // Given that the URL is the expected endpoint type

        // Test URL validity checker
        EXPECT_TRUE(url_validity_checker(url));

        // Test unified interface
        {
          // Here we pass the 1-byte argument to RemoteHandle::open. For all endpoints except
          // kvikio::RemoteEndpointType::S3 and the two Azure Blob types in AUTO mode, this prevents
          // querying the file size and sending requests to the server, thus allowing us to use
          // dummy URLs for testing.
          // For kvikio::RemoteEndpointType::S3 with AUTO, RemoteHandle::open sends a HEAD request
          // as a connectivity check (and reuses that size when nbytes is not provided). It will
          // fail on the syntactically valid dummy URL, and kvikio::RemoteEndpointType::S3_PUBLIC
          // will then be used as the endpoint.
          auto remote_handle =
            kvikio::RemoteHandle::open(url, kvikio::RemoteEndpointType::AUTO, std::nullopt, 1);
          EXPECT_EQ(remote_handle.remote_endpoint_type(), expected_endpoint_type);
        }

        // Test explicit endpoint type specification
        {
          EXPECT_NO_THROW({
            auto remote_handle =
              kvikio::RemoteHandle::open(url, expected_endpoint_type, std::nullopt, 1);
          });
        }
      } else {
        // Given that the URL is NOT the expected endpoint type

        // Test URL validity checker
        EXPECT_FALSE(url_validity_checker(url));

        // Test explicit endpoint type specification
        {
          EXPECT_ANY_THROW({
            auto remote_handle =
              kvikio::RemoteHandle::open(url, expected_endpoint_type, std::nullopt, 1);
          });
        }
      }
    }
  }

  std::vector<std::pair<std::string, kvikio::RemoteEndpointType>> _sample_urls;

 private:
  kvikio::test::EnvVarContext _no_aws_env_vars{{"AWS_DEFAULT_REGION", std::nullopt},
                                               {"AWS_ACCESS_KEY_ID", std::nullopt},
                                               {"AWS_SECRET_ACCESS_KEY", std::nullopt},
                                               {"AWS_SESSION_TOKEN", std::nullopt},
                                               {"AWS_ENDPOINT_URL", std::nullopt}};
};

TEST_F(RemoteHandleTest, s3_endpoint_constructor)
{
  kvikio::test::EnvVarContext env_var_ctx{{"AWS_DEFAULT_REGION", "my_aws_default_region"},
                                          {"AWS_ACCESS_KEY_ID", "my_aws_access_key_id"},
                                          {"AWS_SECRET_ACCESS_KEY", "my_aws_secrete_access_key"},
                                          {"AWS_ENDPOINT_URL", "https://my_aws_endpoint_url"}};
  std::string url        = "https://my_aws_endpoint_url/bucket_name/object_name";
  std::string aws_region = "my_aws_region";
  // Use the overload where the full url and the optional aws_region are specified.
  kvikio::S3Endpoint s1(url, aws_region);

  std::string bucket_name = "bucket_name";
  std::string object_name = "object_name";
  // Use the other overload where the bucket and object names are specified.
  kvikio::S3Endpoint s2(std::make_pair(bucket_name, object_name));

  EXPECT_EQ(s1.str(), s2.str());
}

TEST_F(RemoteHandleTest, s3_endpoints_accept_s3_and_s3a_urls)
{
  kvikio::test::EnvVarContext env_var_ctx{{"AWS_DEFAULT_REGION", "my-region"},
                                          {"AWS_ACCESS_KEY_ID", "my_aws_access_key_id"},
                                          {"AWS_SECRET_ACCESS_KEY", "my_aws_secret_access_key"}};
  std::string const expected_url{"https://bucket-name.s3.my-region.amazonaws.com/object-key-name"};
  for (std::string const url :
       {"s3://bucket-name/object-key-name", "s3a://bucket-name/object-key-name"}) {
    EXPECT_EQ(kvikio::S3Endpoint(url).str(), expected_url) << url;
    EXPECT_EQ(kvikio::S3PublicEndpoint(url).str(), expected_url) << url;
  }

  kvikio::test::EnvVarContext endpoint_url_ctx{{"AWS_ENDPOINT_URL", "https://my-endpoint"}};
  EXPECT_EQ(kvikio::S3PublicEndpoint("s3://bucket-name/object-key-name").str(),
            "https://my-endpoint/bucket-name/object-key-name");
}

TEST_F(RemoteHandleTest, s3_endpoints_ignore_endpoint_url_for_http_urls)
{
  kvikio::test::EnvVarContext env_var_ctx{{"AWS_DEFAULT_REGION", "my-region"},
                                          {"AWS_ACCESS_KEY_ID", "my_aws_access_key_id"},
                                          {"AWS_SECRET_ACCESS_KEY", "my_aws_secret_access_key"}};
  std::string const url{"https://bucket-name.s3.my-region.amazonaws.com/object-key-name"};
  std::string const endpoint_url{"https://my-endpoint"};
  kvikio::S3Endpoint const endpoint{
    url, std::nullopt, std::nullopt, std::nullopt, std::nullopt, endpoint_url};
  EXPECT_EQ(endpoint.str(), url);
  EXPECT_EQ(kvikio::S3PublicEndpoint(url, "other-region", endpoint_url).str(), url);
}

TEST_F(RemoteHandleTest, test_http_url)
{
  // Invalid URLs
  {
    std::vector<std::string> const invalid_urls{// Incorrect scheme
                                                "s3://example.com",
                                                "hdfs://example.com",
                                                // Missing file path
                                                "http://example.com"};
    for (auto const& invalid_url : invalid_urls) {
      EXPECT_FALSE(kvikio::HttpEndpoint::is_url_valid(invalid_url));
    }
  }
}

TEST_F(RemoteHandleTest, read_zero_size_returns_without_range_request)
{
  auto endpoint      = std::make_unique<CountingEndpoint>();
  auto* endpoint_ptr = endpoint.get();
  kvikio::RemoteHandle remote_handle(std::move(endpoint), endpoint_ptr->file_size);

  std::vector<char> output(1);
  EXPECT_EQ(remote_handle.read(output.data(), 0, 0), 0);
  EXPECT_EQ(endpoint_ptr->setopt_calls, 0);
  EXPECT_EQ(endpoint_ptr->range_request_calls, 0);
}

TEST_F(RemoteHandleTest, read_overflowing_range_throws_without_range_request)
{
  auto endpoint      = std::make_unique<CountingEndpoint>();
  auto* endpoint_ptr = endpoint.get();
  kvikio::RemoteHandle remote_handle(std::move(endpoint), endpoint_ptr->file_size);

  std::vector<char> output(1);
  auto constexpr file_offset = std::numeric_limits<std::size_t>::max() - 1;
  auto constexpr size        = std::size_t{4};
  EXPECT_THAT([&] { remote_handle.read(output.data(), size, file_offset); },
              ThrowsMessage<std::invalid_argument>(HasSubstr("cannot read ")));
  EXPECT_EQ(endpoint_ptr->setopt_calls, 0);
  EXPECT_EQ(endpoint_ptr->range_request_calls, 0);
}

TEST_F(RemoteHandleTest, test_s3_url)
{
  kvikio::test::EnvVarContext env_var_ctx{{"AWS_DEFAULT_REGION", "my_aws_default_region"},
                                          {"AWS_ACCESS_KEY_ID", "my_aws_access_key_id"},
                                          {"AWS_SECRET_ACCESS_KEY", "my_aws_secrete_access_key"}};

  {
    test_helper(kvikio::RemoteEndpointType::S3_PUBLIC, kvikio::S3Endpoint::is_url_valid);
  }

  // Invalid URLs
  {
    std::vector<std::string> const invalid_urls{
      // Lack object-name
      "s3://bucket-name",
      "https://bucket-name.s3.region-code.amazonaws.com",
      // Presigned URL
      "https://bucket-name.s3.region-code.amazonaws.com/"
      "object-key-name?X-Amz-Algorithm=AWS4-HMAC-SHA256&X-Amz-Signature=sig&X-Amz-Credential="
      "cred&"
      "X-Amz-SignedHeaders=host"};
    for (auto const& invalid_url : invalid_urls) {
      EXPECT_FALSE(kvikio::S3Endpoint::is_url_valid(invalid_url));
    }
  }

  // S3_PUBLIC is not in the allowlist. So when the connectivity check fails on the dummy URL,
  // KvikIO cannot fall back to S3_PUBLIC.
  {
    EXPECT_ANY_THROW({
      kvikio::RemoteHandle::open(
        "s3://bucket-name/object-key-name",
        kvikio::RemoteEndpointType::AUTO,
        std::vector<kvikio::RemoteEndpointType>{kvikio::RemoteEndpointType::S3,
                                                kvikio::RemoteEndpointType::HTTP},
        1);
    });
  }
}

TEST_F(RemoteHandleTest, test_s3_url_with_presigned_url)
{
  {
    test_helper(kvikio::RemoteEndpointType::S3_PRESIGNED_URL,
                kvikio::S3EndpointWithPresignedUrl::is_url_valid);
  }

  // Invalid URLs
  {
    std::vector<std::string> const invalid_urls{
      // Presigned URL should not use S3 scheme
      "s3://bucket-name/object-key-name",

      // Completely missing query
      "https://bucket-name.s3.region-code.amazonaws.com/object-key-name",

      // Missing key parameters ("X-Amz-..."") in query
      "https://bucket-name.s3.region-code.amazonaws.com/object-key-name?k0=v0&k1=v2"};
    for (auto const& invalid_url : invalid_urls) {
      EXPECT_FALSE(kvikio::S3EndpointWithPresignedUrl::is_url_valid(invalid_url));
    }
  }
}

TEST_F(RemoteHandleTest, test_webhdfs_url)
{
  {
    test_helper(kvikio::RemoteEndpointType::WEBHDFS, kvikio::WebHdfsEndpoint::is_url_valid);
  }

  // Invalid URLs
  {
    std::vector<std::string> const invalid_urls{// Missing file
                                                "https://host:1234/webhdfs/v1",
                                                "https://host:1234/webhdfs/v1/",

                                                // Missing WebHDFS identifier
                                                "https://host:1234/data.bin",

                                                // Missing port number
                                                "https://host/webhdfs/v1/data.bin"};
    for (auto const& invalid_url : invalid_urls) {
      EXPECT_FALSE(kvikio::WebHdfsEndpoint::is_url_valid(invalid_url));
    }
  }
}

TEST_F(RemoteHandleTest, test_open)
{
  // Missing scheme
  {
    std::vector<std::string> const urls{
      "example.com/path", "example.com:8080/path", "//example.com/path", "://example.com/path"};
    for (auto const& url : urls) {
      EXPECT_THROW(
        { kvikio::RemoteHandle::open(url, kvikio::RemoteEndpointType::AUTO, std::nullopt, 1); },
        std::runtime_error);
    }
  }

  // Unsupported type
  {
    std::string const url{"unsupported://example.com/path"};
    EXPECT_THAT(
      [&] { kvikio::RemoteHandle::open(url, kvikio::RemoteEndpointType::AUTO, std::nullopt, 1); },
      ThrowsMessage<std::runtime_error>(HasSubstr("Unsupported endpoint URL")));
  }

  // Specified URL not in the allowlist
  {
    std::string const url{"https://host:1234/webhdfs/v1/data.bin"};
    std::vector<std::vector<kvikio::RemoteEndpointType>> const wrong_allowlists{
      {},
      {kvikio::RemoteEndpointType::S3},
    };
    for (auto const& wrong_allowlist : wrong_allowlists) {
      EXPECT_THAT(
        [&] {
          kvikio::RemoteHandle::open(url, kvikio::RemoteEndpointType::WEBHDFS, wrong_allowlist, 1);
        },
        ThrowsMessage<std::runtime_error>(HasSubstr("is not in the allowlist")));
    }
  }

  // Invalid URLs
  {
    std::vector<std::pair<std::string, kvikio::RemoteEndpointType>> const invalid_urls{
      {"s3://bucket-name", kvikio::RemoteEndpointType::S3},
      {"https://bucket-name.s3.region-code.amazonaws.com/object-key-name",
       kvikio::RemoteEndpointType::S3_PRESIGNED_URL},
      {"https://host:1234/webhdfs/v1", kvikio::RemoteEndpointType::WEBHDFS},
      {"http://example.com", kvikio::RemoteEndpointType::HTTP},
    };
    for (auto const& [invalid_url, endpoint_type] : invalid_urls) {
      EXPECT_THAT([&] { kvikio::RemoteHandle::open(invalid_url, endpoint_type, std::nullopt, 1); },
                  ThrowsMessage<std::runtime_error>(HasSubstr("Invalid URL")));
    }
  }
}

TEST_F(RemoteHandleTest, test_infer_remote_endpoint_type)
{
  kvikio::test::EnvVarContext env_var_ctx{{"AWS_DEFAULT_REGION", "my_aws_default_region"},
                                          {"AWS_ACCESS_KEY_ID", "my_aws_access_key_id"},
                                          {"AWS_SECRET_ACCESS_KEY", "my_aws_secrete_access_key"}};

  EXPECT_EQ(kvikio::infer_remote_endpoint_type("s3://bucket-name/object-key-name"),
            kvikio::RemoteEndpointType::S3);
  EXPECT_EQ(kvikio::infer_remote_endpoint_type("https://host:1234/webhdfs/v1/data.bin"),
            kvikio::RemoteEndpointType::WEBHDFS);
  EXPECT_EQ(kvikio::infer_remote_endpoint_type("https://example.com/path/file.bin"),
            kvikio::RemoteEndpointType::HTTP);
  EXPECT_EQ(kvikio::infer_remote_endpoint_type(
              "https://bucket-name.s3.region-code.amazonaws.com/"
              "object-key-name?X-Amz-Algorithm=AWS4-HMAC-SHA256&X-Amz-Signature=sig&"
              "X-Amz-Credential=cred&X-Amz-SignedHeaders=host"),
            kvikio::RemoteEndpointType::S3_PRESIGNED_URL);

  EXPECT_THAT([&] { kvikio::infer_remote_endpoint_type("unsupported://example.com/path"); },
              ThrowsMessage<std::runtime_error>(HasSubstr("Unsupported endpoint URL")));
  EXPECT_THAT([&] { kvikio::infer_remote_endpoint_type("example.com/path"); },
              ThrowsMessage<std::runtime_error>(HasSubstr("Bad scheme")));
}

TEST_F(RemoteHandleTest, infer_remote_endpoint_type_throws_for_s3_url_without_region)
{
  EXPECT_THAT(
    [] { kvikio::infer_remote_endpoint_type("s3://bucket-name/object-key-name"); },
    ThrowsMessage<std::runtime_error>(AllOf(HasSubstr("No endpoint type could open the URL"),
                                            HasSubstr("must provide `aws_region`"))));
}

TEST_F(RemoteHandleTest, auto_mode_reports_the_error_of_a_failed_head_request)
{
  auto const original_max_attempts = kvikio::defaults::http_max_attempts();
  kvikio::detail::ScopeExit restore_max_attempts(
    [&] { kvikio::defaults::set_http_max_attempts(original_max_attempts); });
  kvikio::defaults::set_http_max_attempts(1);

  // Nothing listens on port 1. The HEAD request that AUTO mode sends for the S3 type fails.
  kvikio::test::EnvVarContext env_var_ctx{{"AWS_DEFAULT_REGION", "my_aws_default_region"},
                                          {"AWS_ACCESS_KEY_ID", "my_aws_access_key_id"},
                                          {"AWS_SECRET_ACCESS_KEY", "my_aws_secrete_access_key"},
                                          {"AWS_ENDPOINT_URL", "http://127.0.0.1:1"}};
  EXPECT_THAT(
    [] {
      kvikio::RemoteHandle::open("s3://bucket-name/object-key-name",
                                 kvikio::RemoteEndpointType::AUTO,
                                 std::vector{kvikio::RemoteEndpointType::S3});
    },
    ThrowsMessage<std::runtime_error>(HasSubstr("S3 failed:")));
}

TEST_F(RemoteHandleTest, infer_remote_endpoint_type_returns_s3_public_without_credentials)
{
  kvikio::test::EnvVarContext env_var_ctx{{"AWS_DEFAULT_REGION", "my-region"}};
  std::string const url{"s3://bucket-name/object-key-name"};
  EXPECT_EQ(kvikio::infer_remote_endpoint_type(url), kvikio::RemoteEndpointType::S3_PUBLIC);

  // The file size 1 is given. Therefore `RemoteHandle::open()` does not send a request for the file
  // size.
  auto const handle =
    kvikio::RemoteHandle::open(url, kvikio::RemoteEndpointType::S3_PUBLIC, std::nullopt, 1);
  EXPECT_EQ(handle.endpoint().str(),
            "https://bucket-name.s3.my-region.amazonaws.com/object-key-name");
}

TEST_F(RemoteHandleTest, read_after_header_builder_throws)
{
  kvikio::test::TempDir tmp_dir;
  auto const path             = (tmp_dir.path() / "data.bin").string();
  std::size_t const num_bytes = 4 * 1024 * 1024;
  std::vector<std::byte> expected(num_bytes);
  for (std::size_t i = 0; i < num_bytes; ++i) {
    expected[i] = static_cast<std::byte>(i % 251);
  }
  std::ofstream file(path, std::ios::binary);
  file.write(reinterpret_cast<char const*>(expected.data()), num_bytes);
  file.close();
  ASSERT_TRUE(file.good());

  auto endpoint      = std::make_unique<LocalFileEndpoint>(path, num_bytes);
  auto* endpoint_ptr = endpoint.get();
  kvikio::RemoteHandle remote_handle(std::move(endpoint), num_bytes);
  std::size_t const task_size = 1024 * 1024;
  std::vector<std::byte> output(num_bytes);

  endpoint_ptr->header_builder_throws = true;
  EXPECT_THAT([&] { remote_handle.pread(output.data(), num_bytes, 0, task_size).get(); },
              ThrowsMessage<std::runtime_error>(HasSubstr("header builder failed")));

  endpoint_ptr->header_builder_throws = false;
  EXPECT_EQ(remote_handle.pread(output.data(), num_bytes, 0, task_size).get(), num_bytes);
  EXPECT_EQ(output, expected);
}
