/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cassert>
#include <cstddef>
#include <cstring>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <kvikio/defaults.hpp>
#include <kvikio/detail/curl_header_list.hpp>
#include <kvikio/error.hpp>
#include <kvikio/threadpool_wrapper.hpp>
#include <kvikio/utils.hpp>

namespace kvikio {

class CurlHandle;  // Prototype

/**
 * @brief Types of remote file endpoints supported by KvikIO.
 *
 * This enum defines the different protocols and services that can be used to access remote files.
 * It is used to specify or detect the type of remote endpoint when opening files.
 */
enum class RemoteEndpointType : uint8_t {
  AUTO,  ///< Automatically detect the endpoint type from the URL. KvikIO will attempt to infer the
         ///< appropriate protocol based on the URL format.
  S3,    ///< AWS S3 endpoint using credentials-based authentication. Requires AWS environment
         ///< variables (such as AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY, AWS_DEFAULT_REGION) to be
         ///< set.
  S3_PUBLIC,  ///< AWS S3 endpoint for publicly accessible objects. No credentials required as the
              ///< objects have public read permissions enabled. Used for open datasets and public
              ///< buckets.
  S3_PRESIGNED_URL,  ///< AWS S3 endpoint using a presigned URL. No credentials required as
                     ///< authentication is embedded in the URL with time-limited access.
  WEBHDFS,  ///< Apache Hadoop WebHDFS (Web-based Hadoop Distributed File System) endpoint for
            ///< accessing files stored in HDFS over HTTP/HTTPS.
  HTTP,  ///< Generic HTTP or HTTPS endpoint for accessing files from web servers. This is used for
         ///< standard web resources that do not fit the other specific categories.
  AZURE_BLOB_SHARED_KEY,  ///< Azure Blob Storage endpoint that signs every request with the
                          ///< storage account key, which Azure calls Shared Key. The key comes
                          ///< from the AZURE_STORAGE_ACCOUNT_KEY, AZURE_STORAGE_ACCESS_KEY or
                          ///< AZURE_STORAGE_KEY environment variable, or is passed to
                          ///< `AzureBlobSharedKeyEndpoint` directly.
  AZURE_BLOB_OAUTH,  ///< Azure Blob Storage endpoint that sends a Microsoft Entra ID access token,
                     ///< which is an OAuth 2.0 bearer token, with every request. The token comes
                     ///< from the AZURE_STORAGE_TOKEN environment variable, or is passed to
                     ///< `AzureBlobOAuthEndpoint` directly.
};

/**
 * @brief Selects the remote I/O backend.
 *
 * Naming scheme is `<libcurl-API-flavor>_<execution-method>`. Selection is controlled by the
 * environment variable `KVIKIO_REMOTE_IO_BACKEND`.
 */
enum class RemoteIOBackend : uint8_t {
  EASY_THREADPOOL =
    0,  ///< Libcurl easy API running in the KvikIO thread pool. Each sub-range of a `pread()` is
        ///< dispatched to a worker thread that blocks in `curl_easy_perform()` until its transfer
        ///< completes. Concurrency is bounded by the thread pool size: one busy thread per
        ///< in-flight transfer.
  MULTI_POLL = 1,  ///< Libcurl multi API driven by N reactor threads, each of which blocks in
                   ///< `curl_multi_poll()`. A single reactor multiplexes many in-flight easy
                   ///< handles concurrently, so the number of simultaneous transfers is not bounded
                   ///< by the reactor count. See `KVIKIO_REMOTE_IO_NUM_REACTORS` and
                   ///< `KVIKIO_REMOTE_IO_MAX_CONCURRENT_REQUESTS`.
};

/**
 * @brief How sub-ranges are distributed across reactor threads when the `MULTI_POLL` backend is
 * active.
 *
 * @deprecated Reactor dispatch is no longer configurable. The reactors always take sub-ranges from
 * one shared queue, which is what `SHARED_QUEUE` used to select. This enum remains only for the
 * deprecated `defaults::remote_io_reactor_dispatch()` and
 * `defaults::set_remote_io_reactor_dispatch()`.
 */
enum class RemoteReactorDispatch : uint8_t {
  PER_CHUNK    = 0,  ///< Formerly submitted sub-ranges to reactors round-robin.
  PER_PREAD    = 1,  ///< Formerly submitted all sub-ranges of one `pread()` to the same reactor.
  SHARED_QUEUE = 2,  ///< Sub-ranges wait in one queue shared by all reactors. Now always the case.
};

/**
 * @brief Abstract base class for remote endpoints.
 *
 * In this context, an endpoint refers to a remote file using a specific communication protocol.
 *
 * Each communication protocol, such as HTTP or S3, needs to implement this ABC and implement
 * its own ctor that takes communication protocol specific arguments.
 */
class RemoteEndpoint {
 protected:
  RemoteEndpointType _remote_endpoint_type{RemoteEndpointType::AUTO};
  RemoteEndpoint(RemoteEndpointType remote_endpoint_type);

 public:
  virtual ~RemoteEndpoint() = default;

  /**
   * @brief Set needed connection options on a curl handle.
   *
   * Subsequently, a call to `curl.perform()` should connect to the endpoint.
   *
   * @param curl The curl handle.
   */
  virtual void setopt(CurlHandle& curl) = 0;

  /**
   * @brief Get a description of this remote point instance.
   *
   * @returns A string description.
   */
  virtual std::string str() const = 0;

  /**
   * @brief Get the size of the remote file.
   *
   * @return The file size
   */
  virtual std::size_t get_file_size() = 0;

  /**
   * @brief Set up the range request in order to read part of a file given the file offset and read
   * size.
   */
  virtual void setup_range_request(CurlHandle& curl, std::size_t file_offset, std::size_t size) = 0;

  /**
   * @brief Get the type of the remote file.
   *
   * @return The type of the remote file.
   */
  [[nodiscard]] RemoteEndpointType remote_endpoint_type() const noexcept;
};

/**
 * @brief A remote endpoint for HTTP/HTTPS resources
 *
 * This endpoint is for accessing files via standard HTTP/HTTPS protocols without any specialized
 * authentication.
 */
class HttpEndpoint : public RemoteEndpoint {
 private:
  std::string _url;

 public:
  /**
   * @brief Create an http endpoint from a url.
   *
   * @param url The full http url to the remote file.
   */
  HttpEndpoint(std::string url);

  ~HttpEndpoint() override = default;
  void setopt(CurlHandle& curl) override;
  std::string str() const override;
  std::size_t get_file_size() override;
  void setup_range_request(CurlHandle& curl, std::size_t file_offset, std::size_t size) override;

  /**
   * @brief Whether the given URL is valid for HTTP/HTTPS endpoints.
   *
   * @param url A URL.
   * @return Boolean answer.
   */
  static bool is_url_valid(std::string const& url) noexcept;
};

/**
 * @brief A remote endpoint for AWS S3 storage requiring credentials
 *
 * This endpoint is for accessing private S3 objects using AWS credentials (access key, secret key,
 * region and optional session token).
 */
class S3Endpoint : public RemoteEndpoint {
 private:
  std::string _url;
  std::string _aws_sigv4;
  std::string _aws_userpwd;
  detail::CurlHeaderList _curl_header_list;

 public:
  /**
   * @brief Get url from a AWS S3 bucket and object name.
   *
   * @exception std::invalid_argument if no region is specified and no default region is
   * specified in the environment.
   *
   * @param bucket_name The name of the S3 bucket.
   * @param object_name The name of the S3 object.
   * @param aws_region The AWS region, such as "us-east-1", to use. If nullopt, the value of the
   * `AWS_DEFAULT_REGION` environment variable is used.
   * @param aws_endpoint_url Overwrite the endpoint url (including the protocol part) by using
   * the scheme: "<aws_endpoint_url>/<bucket_name>/<object_name>". If nullopt, the value of the
   * `AWS_ENDPOINT_URL` environment variable is used. If this is also not set, the regular AWS
   * url scheme is used: "https://<bucket_name>.s3.<region>.amazonaws.com/<object_name>".
   */
  static std::string url_from_bucket_and_object(std::string bucket_name,
                                                std::string object_name,
                                                std::optional<std::string> aws_region,
                                                std::optional<std::string> aws_endpoint_url);

  /**
   * @brief Given an url like "s3://<bucket>/<object>" or "s3a://<bucket>/<object>", return the name
   * of the bucket and object.
   *
   * @exception std::invalid_argument if url is ill-formed or is missing the bucket or object name.
   *
   * @param s3_url S3 url.
   * @return Pair of strings: [bucket-name, object-name].
   */
  [[nodiscard]] static std::pair<std::string, std::string> parse_s3_url(std::string const& s3_url);

  /**
   * @brief Create a S3 endpoint from a url.
   *
   * Unlike the bucket-and-object constructor, this constructor takes `aws_session_token` before
   * `aws_endpoint_url`. Both parameters have the same type. Beware that a call that mistakenly
   * swaps them would still compile.
   *
   * @note This endpoint does not follow HTTP redirects. Use the Region-specific endpoint of the
   * bucket. For other endpoints, such as the legacy global endpoint
   * "https://<bucket_name>.s3.amazonaws.com", S3 may reply with a redirect, which KvikIO reports as
   * an error. See "Legacy global endpoint" in
   * <https://docs.aws.amazon.com/AmazonS3/latest/userguide/VirtualHosting.html>.
   *
   * @param url The URL of the S3 file. It starts with "http://" or "https://", or has the form
   * "s3://<bucket>/<object>" or "s3a://<bucket>/<object>". The last two forms are turned into an
   * HTTP URL by `S3Endpoint::url_from_bucket_and_object()`.
   * @param aws_region The AWS region, such as "us-east-1", to use. If nullopt, the value of the
   * `AWS_DEFAULT_REGION` environment variable is used.
   * @param aws_access_key The AWS access key to use. If nullopt, the value of the
   * `AWS_ACCESS_KEY_ID` environment variable is used.
   * @param aws_secret_access_key The AWS secret access key to use. If nullopt, the value of the
   * `AWS_SECRET_ACCESS_KEY` environment variable is used.
   * @param aws_session_token The AWS session token to use. If nullopt, the value of the
   * `AWS_SESSION_TOKEN` environment variable is used.
   * @param aws_endpoint_url Used only for the "s3://" and "s3a://" forms of `url`. If `url`
   * starts with "http://" or "https://", this parameter is ignored and no error is raised. See
   * `S3Endpoint::url_from_bucket_and_object()`.
   */
  S3Endpoint(std::string url,
             std::optional<std::string> aws_region            = std::nullopt,
             std::optional<std::string> aws_access_key        = std::nullopt,
             std::optional<std::string> aws_secret_access_key = std::nullopt,
             std::optional<std::string> aws_session_token     = std::nullopt,
             std::optional<std::string> aws_endpoint_url      = std::nullopt);

  /**
   * @brief Create a S3 endpoint from a bucket and object name.
   *
   * Unlike the URL constructor, this constructor takes `aws_endpoint_url` before
   * `aws_session_token`. Both parameters have the same type. Beware that a call that mistakenly
   * swaps them would still compile.
   *
   * @param bucket_and_object_names The bucket and object names of the S3 bucket.
   * @param aws_region The AWS region, such as "us-east-1", to use. If nullopt, the value of the
   * `AWS_DEFAULT_REGION` environment variable is used.
   * @param aws_access_key The AWS access key to use. If nullopt, the value of the
   * `AWS_ACCESS_KEY_ID` environment variable is used.
   * @param aws_secret_access_key The AWS secret access key to use. If nullopt, the value of the
   * `AWS_SECRET_ACCESS_KEY` environment variable is used.
   * @param aws_endpoint_url Overwrite the endpoint url (including the protocol part) by using
   * the scheme: "<aws_endpoint_url>/<bucket_name>/<object_name>". If nullopt, the value of the
   * `AWS_ENDPOINT_URL` environment variable is used. If this is also not set, the regular AWS
   * url scheme is used: "https://<bucket_name>.s3.<region>.amazonaws.com/<object_name>".
   * @param aws_session_token The AWS session token to use. If nullopt, the value of the
   * `AWS_SESSION_TOKEN` environment variable is used.
   */
  S3Endpoint(std::pair<std::string, std::string> bucket_and_object_names,
             std::optional<std::string> aws_region            = std::nullopt,
             std::optional<std::string> aws_access_key        = std::nullopt,
             std::optional<std::string> aws_secret_access_key = std::nullopt,
             std::optional<std::string> aws_endpoint_url      = std::nullopt,
             std::optional<std::string> aws_session_token     = std::nullopt);

  ~S3Endpoint() override = default;
  void setopt(CurlHandle& curl) override;
  std::string str() const override;
  std::size_t get_file_size() override;
  void setup_range_request(CurlHandle& curl, std::size_t file_offset, std::size_t size) override;

  /**
   * @brief Whether the given URL is valid for S3 endpoints (excluding presigned URL).
   *
   * @param url A URL.
   * @return Boolean answer.
   */
  static bool is_url_valid(std::string const& url) noexcept;
};

/**
 * @brief A remote endpoint for publicly accessible S3 objects without authentication
 *
 * This endpoint is for accessing S3 objects configured with public read permissions,
 * requiring no authentication. Supports AWS S3 services with anonymous access enabled.
 */
class S3PublicEndpoint : public RemoteEndpoint {
 private:
  std::string _url;

 public:
  /**
   * @brief Create a public S3 endpoint from a URL.
   *
   * @note This endpoint does not follow HTTP redirects. See the note on the URL constructor of
   * `S3Endpoint`.
   *
   * @param url The URL of the S3 file, in any form that `S3Endpoint` accepts.
   * @param aws_region Used only for the "s3://" and "s3a://" forms of `url`. If `url` starts
   * with "http://" or "https://", this parameter is ignored and no error is raised. See
   * `S3Endpoint::url_from_bucket_and_object()`.
   * @param aws_endpoint_url Used only for the "s3://" and "s3a://" forms of `url`. If `url`
   * starts with "http://" or "https://", this parameter is ignored and no error is raised. See
   * `S3Endpoint::url_from_bucket_and_object()`.
   */
  explicit S3PublicEndpoint(std::string url,
                            std::optional<std::string> aws_region       = std::nullopt,
                            std::optional<std::string> aws_endpoint_url = std::nullopt);

  ~S3PublicEndpoint() override = default;
  void setopt(CurlHandle& curl) override;
  std::string str() const override;
  std::size_t get_file_size() override;
  void setup_range_request(CurlHandle& curl, std::size_t file_offset, std::size_t size) override;

  /**
   * @brief Whether the given URL is valid for S3 public endpoints.
   *
   * @param url A URL.
   * @return Boolean answer.
   */
  static bool is_url_valid(std::string const& url) noexcept;
};

/**
 * @brief A remote endpoint for AWS S3 storage using presigned URLs.
 *
 * This endpoint is for accessing S3 objects via presigned URLs, which provide time-limited access
 * without requiring AWS credentials on the client side.
 */
class S3EndpointWithPresignedUrl : public RemoteEndpoint {
 private:
  std::string _url;

 public:
  explicit S3EndpointWithPresignedUrl(std::string presigned_url);

  ~S3EndpointWithPresignedUrl() override = default;
  void setopt(CurlHandle& curl) override;
  std::string str() const override;
  std::size_t get_file_size() override;
  void setup_range_request(CurlHandle& curl, std::size_t file_offset, std::size_t size) override;

  /**
   * @brief Whether the given URL is valid for S3 endpoints with presigned URL.
   *
   * @param url A URL.
   * @return Boolean answer.
   */
  static bool is_url_valid(std::string const& url) noexcept;
};

/**
 * @brief Infer remote endpoint type from URL.
 *
 * This function follows the same endpoint-selection order as `RemoteHandle::open()` in
 * `RemoteEndpointType::AUTO` mode, but only infers the endpoint type and does not create a handle.
 * It sends no HTTP request. It returns `RemoteEndpointType::S3_PUBLIC` only when the S3 endpoint
 * cannot be created, for example when no AWS credentials are set.
 *
 * @param url The URL of the remote file.
 * @return The inferred endpoint type.
 * @exception std::runtime_error if `url` starts with "s3://" or "s3a://" and neither the
 * `AWS_DEFAULT_REGION` nor the `AWS_ENDPOINT_URL` environment variable is set.
 */
RemoteEndpointType infer_remote_endpoint_type(std::string const& url);

/**
 * @brief Handle of remote file.
 */
class RemoteHandle {
 private:
  std::unique_ptr<RemoteEndpoint> _endpoint;
  std::size_t _nbytes;
  std::string _source;  // Reported to the monitors, see `Observation::source`.

 public:
  /**
   * @brief Create a remote file handle from a URL.
   *
   * This function creates a RemoteHandle for reading data from various remote endpoints
   * including AWS S3 buckets, S3 presigned URLs, Azure Blob Storage, WebHDFS, and HTTP/HTTPS
   * servers. The endpoint type can be automatically detected from the URL or explicitly specified.
   *
   * @note KvikIO currently has no endpoint type for an Azure Blob shared access signature (SAS)
   * token. To read a blob with a SAS token, pass a URL in the form
   * `https://<account>.blob.core.windows.net/<container>/<blob>?<SAS token>` and use
   * RemoteEndpointType::HTTP or AUTO mode. If RemoteEndpointType::HTTP is in the allow list, AUTO
   * mode picks it for this URL. The Azure Blob URL forms that do not start with `https://`, such as
   * `abfss://`, are not accepted with a SAS token.
   *
   * @param url The URL of the remote file. Supported formats include:
   *   - S3 with credentials
   *   - S3 presigned URL
   *   - Azure Blob with Shared Key
   *   - Azure Blob with OAuth
   *   - Azure Blob with a shared access signature (SAS) token
   *   - WebHDFS
   *   - HTTP/HTTPS
   * @param remote_endpoint_type The type of remote endpoint. Default is RemoteEndpointType::AUTO
   * which automatically detects the endpoint type from the URL. Can be explicitly set to
   * RemoteEndpointType::S3, RemoteEndpointType::S3_PRESIGNED_URL,
   * RemoteEndpointType::AZURE_BLOB_SHARED_KEY, RemoteEndpointType::AZURE_BLOB_OAUTH,
   * RemoteEndpointType::WEBHDFS, or RemoteEndpointType::HTTP to force a specific endpoint type.
   * @param allow_list Optional list of allowed endpoint types. If provided:
   *   - If remote_endpoint_type is RemoteEndpointType::AUTO, Types are tried in the exact order
   *     specified until a match is found.
   *   - In explicit mode, the specified type must be in this list, otherwise an exception is
   *     thrown.
   *
   * If not provided, defaults to all supported types in this order: RemoteEndpointType::S3,
   * RemoteEndpointType::S3_PUBLIC, RemoteEndpointType::S3_PRESIGNED_URL,
   * RemoteEndpointType::AZURE_BLOB_OAUTH, RemoteEndpointType::AZURE_BLOB_SHARED_KEY,
   * RemoteEndpointType::WEBHDFS, and RemoteEndpointType::HTTP.
   *
   * AUTO mode skips a type if:
   *   - The URL does not fit it,
   *   - Its endpoint cannot be created, for example because no credential is given, or
   *   - Its HEAD request fails for file size query (applicable to RemoteEndpointType::S3,
   * RemoteEndpointType::AZURE_BLOB_OAUTH and RemoteEndpointType::AZURE_BLOB_SHARED_KEY).
   *
   * If every type that fits the URL is skipped, a `std::runtime_error` is thrown. Its message
   * lists the error of every skipped type. The error of every skipped type is also logged at the
   * DEBUG level. Set the environment variable `KVIKIO_LOG_LEVEL` to `DEBUG` to see the log. With
   * the default list:
   *   - An S3 URL falls back to RemoteEndpointType::S3_PUBLIC,
   *   - An Azure Blob URL falls back from OAuth to Shared Key. A URL that starts with `https://`
   *     then falls back to plain HTTP.
   * @param nbytes Optional file size in bytes. If not provided, the function sends additional
   * request to the server to query the file size.
   * @return A RemoteHandle object that can be used to read data from the remote file.
   * @exception std::runtime_error If:
   *   - If the URL is malformed or missing required components.
   *   - RemoteEndpointType::AUTO mode is used and no endpoint type takes the URL. The message
   *     lists the error of each type that fits the URL.
   *   - The specified endpoint type is not in the `allow_list`.
   *   - The URL is invalid for the specified endpoint type.
   *   - Unable to connect to the remote server or determine file size (when nbytes not provided).
   *
   * Example:
   * - Auto-detect endpoint type from URL
   *   @code{.cpp}
   *   auto handle = kvikio::RemoteHandle::open(
   *       "https://bucket.s3.amazonaws.com/object?X-Amz-Algorithm=AWS4-HMAC-SHA256"
   *       "&X-Amz-Credential=...&X-Amz-Signature=..."
   *   );
   *   @endcode
   *
   * - Open S3 file with explicit endpoint type
   *   @code{.cpp}
   *
   *   auto handle = kvikio::RemoteHandle::open(
   *       "https://my-bucket.s3.us-east-1.amazonaws.com/data.bin",
   *       kvikio::RemoteEndpointType::S3
   *   );
   *   @endcode
   *
   * - Restrict endpoint type candidates
   *   @code{.cpp}
   *   std::vector<kvikio::RemoteEndpointType> allow_list = {
   *       kvikio::RemoteEndpointType::HTTP,
   *       kvikio::RemoteEndpointType::S3_PRESIGNED_URL
   *   };
   *   auto handle = kvikio::RemoteHandle::open(
   *       user_provided_url,
   *       kvikio::RemoteEndpointType::AUTO,
   *       allow_list
   *   );
   *   @endcode
   *
   * - Provide known file size to skip HEAD request
   *   @code{.cpp}
   *   auto handle = kvikio::RemoteHandle::open(
   *       "https://example.com/large-file.bin",
   *       kvikio::RemoteEndpointType::HTTP,
   *       std::nullopt,
   *       1024 * 1024 * 100  // 100 MB
   *   );
   *   @endcode
   */
  static RemoteHandle open(std::string const& url,
                           RemoteEndpointType remote_endpoint_type = RemoteEndpointType::AUTO,
                           std::optional<std::vector<RemoteEndpointType>> allow_list = std::nullopt,
                           std::optional<std::size_t> nbytes = std::nullopt);

  /**
   * @brief Create a new remote handle from an endpoint and a file size.
   *
   * @param endpoint Remote endpoint used for subsequent IO.
   * @param nbytes The size of the remote file (in bytes).
   */
  RemoteHandle(std::unique_ptr<RemoteEndpoint> endpoint, std::size_t nbytes);

  /**
   * @brief Create a new remote handle from an endpoint (infers the file size).
   *
   * The file size is received from the remote server using `endpoint`.
   *
   * @param endpoint Remote endpoint used for subsequently IO.
   */
  RemoteHandle(std::unique_ptr<RemoteEndpoint> endpoint);

  // A remote handle is moveable but not copyable.
  RemoteHandle(RemoteHandle&& o)               = default;
  RemoteHandle& operator=(RemoteHandle&& o)    = default;
  RemoteHandle(RemoteHandle const&)            = delete;
  RemoteHandle& operator=(RemoteHandle const&) = delete;

  /**
   * @brief Get the type of the remote file.
   *
   * @return The type of the remote file.
   */
  [[nodiscard]] RemoteEndpointType remote_endpoint_type() const noexcept;

  /**
   * @brief Get the file size.
   *
   * Note, the file size is retrieved at construction so this method is very fast, no communication
   * needed.
   *
   * @return The number of bytes.
   */
  [[nodiscard]] std::size_t nbytes() const noexcept;

  /**
   * @brief Get a const reference to the underlying remote endpoint.
   *
   * @return The remote endpoint.
   */
  [[nodiscard]] RemoteEndpoint const& endpoint() const noexcept;

  /**
   * @brief Read from remote source into buffer (host or device memory).
   *
   * When reading into device memory, a bounce buffer is used to avoid many small memory
   * copies to device. Use `kvikio::default::bounce_buffer_size_reset()` to set the size
   * of this bounce buffer (default 16 MiB).
   *
   * @param buf Pointer to host or device memory.
   * @param size Number of bytes to read.
   * @param file_offset File offset in bytes.
   * @return Number of bytes read, which is always `size`.
   */
  std::size_t read(void* buf, std::size_t size, std::size_t file_offset = 0);

  /**
   * @brief Read from a remote source into a buffer in parallel.
   *
   * The parallel async counterpart of `read()`. The byte range is partitioned into sub-ranges of
   * size `task_size` and dispatched to the active remote-IO backend.
   *
   *  - `EASY_THREADPOOL`: each sub-range runs on a worker of the supplied `thread_pool`,
   *     blocking in `curl_easy_perform()`.
   *  - `MULTI_POLL` (default): each sub-range is handed to a process-wide reactor pool that drives
   *     many libcurl easy handles via `curl_multi_poll()`. The `thread_pool` argument is ignored.
   *     The first failure surfaces via the returned future. See `KVIKIO_REMOTE_IO_NUM_REACTORS` and
   *     `KVIKIO_REMOTE_IO_MAX_CONCURRENT_REQUESTS` for tuning knobs.
   *
   * @param buf Pointer to host or device memory.
   * @param size Number of bytes to read.
   * @param file_offset File offset in bytes.
   * @param task_size Size of each sub-range in bytes.
   * @param thread_pool Thread pool to use under EASY_THREADPOOL. Ignored under MULTI_POLL. Defaults
   * to the global default thread pool. The caller is responsible for keeping the thread pool valid
   * until the returned future is consumed.
   * @return Future that on completion returns the number of bytes read, which is always `size`.
   *
   * @note The returned `std::future` must not outlive the `RemoteHandle` (both backends). Under
   * EASY_THREADPOOL it must additionally not outlive the supplied `thread_pool`. Calling `wait()`
   * or `get()` on the future after either has been destroyed results in undefined behavior.
   */
  std::future<std::size_t> pread(void* buf,
                                 std::size_t size,
                                 std::size_t file_offset = 0,
                                 std::size_t task_size   = defaults::task_size(),
                                 ThreadPool* thread_pool = &defaults::thread_pool());

 private:
  /**
   * @brief Throw if `[file_offset, file_offset + size)` reaches past the end of the remote object.
   *
   * @param size Number of bytes to read.
   * @param file_offset File offset in bytes.
   *
   * @exception std::invalid_argument if the range is out of bounds.
   */
  void expect_read_in_bounds(std::size_t size, std::size_t file_offset) const;

  /// The read itself, without what the public `read()` wraps around it.
  std::size_t read_impl(void* buf, std::size_t size, std::size_t file_offset, bool is_host_mem);
};

}  // namespace kvikio
