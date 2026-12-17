/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <cstring>
#include <exception>
#include <format>
#include <future>
#include <iostream>
#include <memory>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <string>

#include <kvikio/azure.hpp>
#include <kvikio/bounce_buffer.hpp>
#include <kvikio/defaults.hpp>
#include <kvikio/detail/curl_header_list.hpp>
#include <kvikio/detail/env.hpp>
#include <kvikio/detail/http_retry.hpp>
#include <kvikio/detail/io_event_barrier.hpp>
#include <kvikio/detail/multi_poll_reactor.hpp>
#include <kvikio/detail/nvtx.hpp>
#include <kvikio/detail/observation_recorder.hpp>
#include <kvikio/detail/parallel_operation.hpp>
#include <kvikio/detail/remote_callback.hpp>
#include <kvikio/detail/remote_handle.hpp>
#include <kvikio/detail/stream.hpp>
#include <kvikio/detail/url.hpp>
#include <kvikio/error.hpp>
#include <kvikio/hdfs.hpp>
#include <kvikio/logger.hpp>
#include <kvikio/remote_handle.hpp>
#include <kvikio/shim/libcurl.hpp>
#include <kvikio/statistics/counters.hpp>
#include <kvikio/utils.hpp>

namespace kvikio {

namespace detail {

/**
 * @brief Bounce buffer in pinned host memory.
 *
 * @note Not thread-safe.
 */
class BounceBufferH2D {
  CUstream _stream;                                 // The CUDA stream to use.
  CUdeviceptr _dev;                                 // The output device buffer.
  CudaPinnedBounceBufferPool::Buffer _host_buffer;  // The host buffer to bounce data on.
  std::ptrdiff_t _dev_offset{0};                    // Number of bytes written to `_dev`.
  std::ptrdiff_t _host_offset{0};  // Number of bytes written to `_host` (resets on flush).

 public:
  /**
   * @brief Create a bounce buffer for an output device buffer.
   *
   * @param stream The CUDA stream used throughout the lifetime of the bounce buffer.
   * @param device_buffer The output device buffer (final destination of the data).
   */
  BounceBufferH2D(CUstream stream, void* device_buffer)
    : _stream{stream},
      _dev{convert_void2deviceptr(device_buffer)},
      _host_buffer{CudaPinnedBounceBufferPool::instance().get()}
  {
    KVIKIO_NVTX_FUNC_RANGE();
  }

  /**
   * @brief The bounce buffer if flushed to device on destruction.
   */
  ~BounceBufferH2D() noexcept
  {
    KVIKIO_NVTX_FUNC_RANGE();
    try {
      flush();
    } catch (CUfileException const& e) {
      std::cerr << "BounceBufferH2D error on final flush: ";
      std::cerr << e.what();
      std::cerr << std::endl;
    }
  }

 private:
  /**
   * @brief Write host memory to the output device buffer.
   *
   * @param src The host memory source.
   * @param size Number of bytes to write.
   */
  void write_to_device(void const* src, std::size_t size)
  {
    KVIKIO_NVTX_FUNC_RANGE();
    if (size > 0) {
      KVIKIO_CUDA_DRIVER_TRY(
        cudaAPI::cuda_memcpy_async(_dev + _dev_offset, convert_void2deviceptr(src), size, _stream));
      KVIKIO_CUDA_DRIVER_TRY(cudaAPI::instance().StreamSynchronize(_stream));
      _dev_offset += size;
    }
  }

  /**
   * @brief Flush the bounce buffer by writing everything to the output device buffer.
   */
  void flush()
  {
    KVIKIO_NVTX_FUNC_RANGE();
    write_to_device(_host_buffer.get(), _host_offset);
    _host_offset = 0;
  }

 public:
  /**
   * @brief Write host memory to the bounce buffer (also host memory).
   *
   * Only when the bounce buffer has been filled up is data copied to the output device buffer.
   *
   * @param data The host memory source.
   * @param size Number of bytes to write.
   * @param range_size Size of the range request the data belongs to.
   */
  void write(char const* data, std::size_t size, std::size_t range_size)
  {
    KVIKIO_NVTX_FUNC_RANGE();
    if (_host_buffer.size() - _host_offset < size) {  // Not enough space left in the bounce buffer
      flush();
      assert(_host_offset == 0);
    }
    if (_host_buffer.size() < size) {
      // If still not enough space, we just copy the data to the device. This only happens when
      // `defaults::bounce_buffer_size()` is smaller than 16kb thus no need to performance
      // optimize for this case.
      write_to_device(data, size);
    } else if (size > 0) {
      copy_received_data(static_cast<std::byte*>(_host_buffer.get(_host_offset)),
                         reinterpret_cast<std::byte const*>(data),
                         size,
                         range_size);
      _host_offset += size;
    }
  }

  /**
   * @brief Reset the internal counters for retry.
   */
  void reset_for_retry() noexcept;
};

void BounceBufferH2D::reset_for_retry() noexcept
{
  _dev_offset  = 0;
  _host_offset = 0;
}

}  // namespace detail

namespace {

bool is_read_out_of_bounds(std::size_t file_offset, std::size_t size, std::size_t nbytes) noexcept
{
  return file_offset > nbytes || size > nbytes - file_offset;
}

/**
 * @brief Whether the given URL is compatible with the S3 endpoint (including the credential-based
 * access and presigned URL) which uses HTTP/HTTPS.
 *
 * @param url A URL.
 * @return Boolean answer.
 */
bool url_has_aws_s3_http_format(std::string const& url)
{
  // Currently KvikIO supports the following AWS S3 HTTP URL formats:
  static std::array const s3_patterns = {
    // Virtual host style: https://<bucket-name>.s3.<region-code>.amazonaws.com/<object-key-name>
    std::regex(R"(https?://[^/]+\.s3\.[^.]+\.amazonaws\.com/.+$)", std::regex_constants::icase),

    // Path style (deprecated but still popular):
    // https://s3.<region-code>.amazonaws.com/<bucket-name>/<object-key-name>
    std::regex(R"(https?://s3\.[^.]+\.amazonaws\.com/[^/]+/.+$)", std::regex_constants::icase),

    // Legacy global endpoint: no region code
    std::regex(R"(https?://[^/]+\.s3\.amazonaws\.com/.+$)", std::regex_constants::icase),
    std::regex(R"(https?://s3\.amazonaws\.com/[^/]+/.+$)", std::regex_constants::icase),

    // Legacy regional endpoint: s3 and region code are delimited by - instead of .
    std::regex(R"(https?://[^/]+\.s3-[^.]+\.amazonaws\.com/.+$)", std::regex_constants::icase),
    std::regex(R"(https?://s3-[^.]+\.amazonaws\.com/[^/]+/.+$)", std::regex_constants::icase)};

  return std::any_of(s3_patterns.begin(), s3_patterns.end(), [&url = url](auto const& pattern) {
    std::smatch match_result;
    return std::regex_match(url, match_result, pattern);
  });
}

/**
 * @brief Turn an S3 URL of the form "s3://<bucket>/<object>" or "s3a://<bucket>/<object>" into an
 * HTTP URL that libcurl can send.
 *
 * @param url A URL. A URL with another scheme is returned unchanged.
 * @param aws_region The AWS region. If nullopt, the value of the `AWS_DEFAULT_REGION` environment
 * variable is used.
 * @param aws_endpoint_url The endpoint URL. If nullopt, the value of the `AWS_ENDPOINT_URL`
 * environment variable is used. See `S3Endpoint::url_from_bucket_and_object()`.
 * @return The HTTP URL.
 */
std::string s3_url_to_http_url(std::string url,
                               std::optional<std::string> aws_region,
                               std::optional<std::string> aws_endpoint_url)
{
  std::regex static const s3_scheme_pattern{R"(^s3a?://)", std::regex_constants::icase};
  if (!std::regex_search(url, s3_scheme_pattern)) { return url; }
  auto [bucket, object] = S3Endpoint::parse_s3_url(url);
  return S3Endpoint::url_from_bucket_and_object(
    std::move(bucket), std::move(object), std::move(aws_region), std::move(aws_endpoint_url));
}

char const* get_remote_endpoint_type_name(RemoteEndpointType remote_endpoint_type)
{
  switch (remote_endpoint_type) {
    case RemoteEndpointType::S3: return "S3";
    case RemoteEndpointType::S3_PUBLIC: return "S3 public";
    case RemoteEndpointType::S3_PRESIGNED_URL: return "S3 with presigned URL";
    case RemoteEndpointType::AZURE_BLOB_SHARED_KEY: return "Azure Blob with Shared Key";
    case RemoteEndpointType::AZURE_BLOB_OAUTH: return "Azure Blob with OAuth";
    case RemoteEndpointType::WEBHDFS: return "WebHDFS";
    case RemoteEndpointType::HTTP: return "HTTP";
    case RemoteEndpointType::AUTO: return "AUTO";
    default:
      KVIKIO_FAIL("Unknown RemoteEndpointType: " +
                  std::to_string(static_cast<int>(remote_endpoint_type)));
  }
}

std::string encode_special_chars_in_path(std::string const& url)
{
  auto components = detail::UrlParser::parse(url);
  components.path = detail::UrlEncoder::encode_path(components.path.value());
  return detail::UrlBuilder::build_manually(components);
}

std::vector<RemoteEndpointType> const& get_default_allow_list()
{
  static std::vector const res{RemoteEndpointType::S3,
                               RemoteEndpointType::S3_PUBLIC,
                               RemoteEndpointType::S3_PRESIGNED_URL,
                               RemoteEndpointType::AZURE_BLOB_OAUTH,
                               RemoteEndpointType::AZURE_BLOB_SHARED_KEY,
                               RemoteEndpointType::WEBHDFS,
                               RemoteEndpointType::HTTP};
  return res;
}

std::unique_ptr<RemoteEndpoint> create_endpoint_from_type(std::string const& url,
                                                          RemoteEndpointType type)
{
  switch (type) {
    case RemoteEndpointType::S3:
      if (!S3Endpoint::is_url_valid(url)) { return nullptr; }
      return std::make_unique<S3Endpoint>(url);

    case RemoteEndpointType::S3_PUBLIC:
      if (!S3PublicEndpoint::is_url_valid(url)) { return nullptr; }
      return std::make_unique<S3PublicEndpoint>(url);

    case RemoteEndpointType::S3_PRESIGNED_URL:
      if (!S3EndpointWithPresignedUrl::is_url_valid(url)) { return nullptr; }
      return std::make_unique<S3EndpointWithPresignedUrl>(url);

    case RemoteEndpointType::AZURE_BLOB_SHARED_KEY:
      if (!AzureBlobSharedKeyEndpoint::is_url_valid(url)) { return nullptr; }
      return std::make_unique<AzureBlobSharedKeyEndpoint>(url);

    case RemoteEndpointType::AZURE_BLOB_OAUTH:
      if (!AzureBlobOAuthEndpoint::is_url_valid(url)) { return nullptr; }
      return std::make_unique<AzureBlobOAuthEndpoint>(url);

    case RemoteEndpointType::WEBHDFS:
      if (!WebHdfsEndpoint::is_url_valid(url)) { return nullptr; }
      return std::make_unique<WebHdfsEndpoint>(url);

    case RemoteEndpointType::HTTP:
      if (!HttpEndpoint::is_url_valid(url)) { return nullptr; }
      return std::make_unique<HttpEndpoint>(url);

    default: return nullptr;
  }
}

bool uses_credential(RemoteEndpointType type)
{
  return type == RemoteEndpointType::S3 || type == RemoteEndpointType::AZURE_BLOB_SHARED_KEY ||
         type == RemoteEndpointType::AZURE_BLOB_OAUTH;
}

std::pair<std::unique_ptr<RemoteEndpoint>, std::optional<std::size_t>> infer_endpoint_impl(
  std::string const& url,
  std::vector<RemoteEndpointType> const& allow_list,
  bool probe_connectivity)
{
  KVIKIO_EXPECT(
    detail::UrlParser::extract_component(url, CURLUPART_SCHEME, CURLU_NON_SUPPORT_SCHEME)
      .has_value(),
    "Missing scheme in URL.");

  std::string err_msg;
  for (auto const& type : allow_list) {
    try {
      auto endpoint = create_endpoint_from_type(url, type);
      if (endpoint == nullptr) { continue; }

      std::optional<std::size_t> probed_nbytes = std::nullopt;
      if (probe_connectivity && uses_credential(type)) {
        // This HEAD request checks that the server accepts the credential. If the request fails,
        // AUTO mode skips this type and tries the next one. The request is sent even when the
        // caller of RemoteHandle::open() gives the file size. When the caller gives no file size,
        // RemoteHandle::open() reuses the size returned here and sends no second HEAD request.
        // TODO: Regardless of credentials, send absolutely no request when the caller gives the
        // file size.
        probed_nbytes = endpoint->get_file_size();
      }
      return {std::move(endpoint), probed_nbytes};
    } catch (std::exception const& e) {
      // This type failed, and AUTO mode tries the next one.
      auto const failure =
        std::format("{} failed: {}", get_remote_endpoint_type_name(type), e.what());
      KVIKIO_LOG_DEBUG("AUTO mode: %s", failure.c_str());
      err_msg += "\n  " + failure;
    }
  }
  auto const final_err_msg = err_msg.empty() ? std::string{"Unsupported endpoint URL."}
                                             : "No endpoint type could open the URL:" + err_msg;
  KVIKIO_FAIL(final_err_msg, std::runtime_error);
}
}  // namespace

RemoteEndpoint::RemoteEndpoint(RemoteEndpointType remote_endpoint_type)
  : _remote_endpoint_type{remote_endpoint_type}
{
}

RemoteEndpointType RemoteEndpoint::remote_endpoint_type() const noexcept
{
  return _remote_endpoint_type;
}

HttpEndpoint::HttpEndpoint(std::string url)
  : RemoteEndpoint{RemoteEndpointType::HTTP}, _url{std::move(url)}
{
}

std::string HttpEndpoint::str() const { return _url; }

std::size_t HttpEndpoint::get_file_size()
{
  KVIKIO_NVTX_FUNC_RANGE();
  return detail::get_file_size_using_head_impl(*this);
}

void HttpEndpoint::setup_range_request(CurlHandle& curl, std::size_t file_offset, std::size_t size)
{
  detail::setup_range_request_impl(curl, file_offset, size);
}

bool HttpEndpoint::is_url_valid(std::string const& url) noexcept
{
  try {
    auto parsed_url = detail::UrlParser::parse(url);
    if ((parsed_url.scheme != "http") && (parsed_url.scheme != "https")) { return false; };

    // Check whether the file path exists, excluding the leading "/"
    return parsed_url.path->length() > 1;
  } catch (...) {
    return false;
  }
}

void HttpEndpoint::setopt(CurlHandle& curl)
{
  curl.setopt(CURLOPT_URL, _url.c_str());
  curl.setopt(CURLOPT_FOLLOWLOCATION, 1L);
  curl.setopt(CURLOPT_REDIR_PROTOCOLS_STR, "http,https");
}

void S3Endpoint::setopt(CurlHandle& curl)
{
  auto new_url = encode_special_chars_in_path(_url);
  curl.setopt(CURLOPT_URL, new_url.c_str());

  curl.setopt(CURLOPT_AWS_SIGV4, _aws_sigv4.c_str());
  curl.setopt(CURLOPT_USERPWD, _aws_userpwd.c_str());
  if (_curl_header_list) { curl.setopt(CURLOPT_HTTPHEADER, _curl_header_list.get()); }
}

std::string S3Endpoint::url_from_bucket_and_object(std::string bucket_name,
                                                   std::string object_name,
                                                   std::optional<std::string> aws_region,
                                                   std::optional<std::string> aws_endpoint_url)
{
  KVIKIO_NVTX_FUNC_RANGE();
  auto const endpoint_url = detail::unwrap_or_env(std::move(aws_endpoint_url), "AWS_ENDPOINT_URL");
  std::stringstream ss;
  if (!endpoint_url.has_value()) {
    auto const region =
      detail::unwrap_or_env(std::move(aws_region),
                            "AWS_DEFAULT_REGION",
                            "S3: must provide `aws_region` if AWS_DEFAULT_REGION isn't set.");
    // "s3" is a non-standard URI scheme used by AWS CLI and AWS SDK, and cannot be identified by
    // libcurl. A valid HTTP/HTTPS URL needs to be constructed for use in libcurl. Here the AWS
    // virtual host style is used.
    ss << "https://" << bucket_name << ".s3." << region.value() << ".amazonaws.com/" << object_name;
  } else {
    ss << endpoint_url.value() << "/" << bucket_name << "/" << object_name;
  }
  return ss.str();
}

std::pair<std::string, std::string> S3Endpoint::parse_s3_url(std::string const& s3_url)
{
  KVIKIO_NVTX_FUNC_RANGE();
  // Regular expression to match s3://<bucket>/<object> or s3a://<bucket>/<object>
  std::regex static const pattern{R"(^s3a?://([^/]+)/(.+))", std::regex_constants::icase};
  std::smatch matches;
  if (std::regex_match(s3_url, matches, pattern)) { return {matches[1].str(), matches[2].str()}; }
  KVIKIO_FAIL("Input string does not match the expected S3 URL format.", std::invalid_argument);
}

S3Endpoint::S3Endpoint(std::string url,
                       std::optional<std::string> aws_region,
                       std::optional<std::string> aws_access_key,
                       std::optional<std::string> aws_secret_access_key,
                       std::optional<std::string> aws_session_token,
                       std::optional<std::string> aws_endpoint_url)
  : RemoteEndpoint{RemoteEndpointType::S3},
    _url{s3_url_to_http_url(std::move(url), aws_region, std::move(aws_endpoint_url))}
{
  KVIKIO_NVTX_FUNC_RANGE();
  // Regular expression to match http[s]://
  std::regex static const pattern{R"(^https?://.*)", std::regex_constants::icase};
  KVIKIO_EXPECT(std::regex_search(_url, pattern),
                "url must start with http://, https://, s3:// or s3a://",
                std::invalid_argument);

  auto const region =
    detail::unwrap_or_env(std::move(aws_region),
                          "AWS_DEFAULT_REGION",
                          "S3: must provide `aws_region` if AWS_DEFAULT_REGION isn't set.");

  auto const access_key =
    detail::unwrap_or_env(std::move(aws_access_key),
                          "AWS_ACCESS_KEY_ID",
                          "S3: must provide `aws_access_key` if AWS_ACCESS_KEY_ID isn't set.");

  auto const secret_access_key = detail::unwrap_or_env(
    std::move(aws_secret_access_key),
    "AWS_SECRET_ACCESS_KEY",
    "S3: must provide `aws_secret_access_key` if AWS_SECRET_ACCESS_KEY isn't set.");

  // Create the CURLOPT_AWS_SIGV4 option
  {
    std::stringstream ss;
    ss << "aws:amz:" << region.value() << ":s3";
    _aws_sigv4 = ss.str();
  }
  // Create the CURLOPT_USERPWD option
  // Notice, curl uses `secret_access_key` to generate a AWS V4 signature. It is NOT included
  // in the http header. See
  // <https://docs.aws.amazon.com/IAM/latest/UserGuide/reference_sigv-create-signed-request.html>
  {
    std::stringstream ss;
    ss << access_key.value() << ":" << secret_access_key.value();
    _aws_userpwd = ss.str();
  }
  // Access key IDs beginning with ASIA are temporary credentials that are created using AWS STS
  // operations. They need a session token to work.
  if (access_key->compare(0, 4, std::string("ASIA")) == 0) {
    // Create a Custom Curl header for the session token.
    auto session_token =
      detail::unwrap_or_env(std::move(aws_session_token),
                            "AWS_SESSION_TOKEN",
                            "When using temporary credentials, AWS_SESSION_TOKEN must be set.");
    std::stringstream ss;
    ss << "x-amz-security-token: " << session_token.value();
    _curl_header_list = detail::make_curl_header_list({ss.str()});
  }
}

S3Endpoint::S3Endpoint(std::pair<std::string, std::string> bucket_and_object_names,
                       std::optional<std::string> aws_region,
                       std::optional<std::string> aws_access_key,
                       std::optional<std::string> aws_secret_access_key,
                       std::optional<std::string> aws_endpoint_url,
                       std::optional<std::string> aws_session_token)
  : S3Endpoint(url_from_bucket_and_object(std::move(bucket_and_object_names.first),
                                          std::move(bucket_and_object_names.second),
                                          aws_region,
                                          std::move(aws_endpoint_url)),
               aws_region,
               std::move(aws_access_key),
               std::move(aws_secret_access_key),
               std::move(aws_session_token))
{
  KVIKIO_NVTX_FUNC_RANGE();
}

std::string S3Endpoint::str() const { return _url; }

std::size_t S3Endpoint::get_file_size()
{
  KVIKIO_NVTX_FUNC_RANGE();
  return detail::get_file_size_using_head_impl(*this);
}

void S3Endpoint::setup_range_request(CurlHandle& curl, std::size_t file_offset, std::size_t size)
{
  KVIKIO_NVTX_FUNC_RANGE();
  detail::setup_range_request_impl(curl, file_offset, size);
}

bool S3Endpoint::is_url_valid(std::string const& url) noexcept
{
  try {
    auto parsed_url = detail::UrlParser::parse(url, CURLU_NON_SUPPORT_SCHEME);

    if (parsed_url.scheme == "s3" || parsed_url.scheme == "s3a") {
      if (!parsed_url.host.has_value()) { return false; }
      if (!parsed_url.path.has_value()) { return false; }

      // Check whether the S3 object key exists
      std::regex static const pattern(R"(^/.+$)");
      return std::regex_search(parsed_url.path.value(), pattern);
    } else if ((parsed_url.scheme == "http") || (parsed_url.scheme == "https")) {
      return url_has_aws_s3_http_format(url) && !S3EndpointWithPresignedUrl::is_url_valid(url);
    }
  } catch (...) {
  }
  return false;
}

S3PublicEndpoint::S3PublicEndpoint(std::string url,
                                   std::optional<std::string> aws_region,
                                   std::optional<std::string> aws_endpoint_url)
  : RemoteEndpoint{RemoteEndpointType::S3_PUBLIC},
    _url{s3_url_to_http_url(std::move(url), std::move(aws_region), std::move(aws_endpoint_url))}
{
}

void S3PublicEndpoint::setopt(CurlHandle& curl)
{
  auto new_url = encode_special_chars_in_path(_url);
  curl.setopt(CURLOPT_URL, new_url.c_str());
}

std::string S3PublicEndpoint::str() const { return _url; }

std::size_t S3PublicEndpoint::get_file_size()
{
  KVIKIO_NVTX_FUNC_RANGE();
  return detail::get_file_size_using_head_impl(*this);
}

void S3PublicEndpoint::setup_range_request(CurlHandle& curl,
                                           std::size_t file_offset,
                                           std::size_t size)
{
  KVIKIO_NVTX_FUNC_RANGE();
  detail::setup_range_request_impl(curl, file_offset, size);
}

bool S3PublicEndpoint::is_url_valid(std::string const& url) noexcept
{
  return S3Endpoint::is_url_valid(url);
}

S3EndpointWithPresignedUrl::S3EndpointWithPresignedUrl(std::string presigned_url)
  : RemoteEndpoint{RemoteEndpointType::S3_PRESIGNED_URL}, _url{std::move(presigned_url)}
{
}

void S3EndpointWithPresignedUrl::setopt(CurlHandle& curl)
{
  curl.setopt(CURLOPT_URL, _url.c_str());
}

std::string S3EndpointWithPresignedUrl::str() const { return _url; }

namespace {
/**
 * @brief Callback for the `CURLOPT_HEADERFUNCTION` parameter in libcurl
 *
 * The header callback is called once for each header and only complete header lines are passed on
 * to the callback. The provided header line is not null-terminated.
 *
 * @param data Transfer buffer where new data is received
 * @param size Curl internal implementation always sets this parameter to 1
 * @param num_bytes The size of new data received
 * @param userdata User-defined data
 * @return The number of bytes consumed by the callback
 * @exception std::invalid_argument if the server does not know the file size, thereby using "*" as
 * the filler text in the content-range header of the HTTP message.
 */
std::size_t callback_header(char* data, std::size_t size, std::size_t num_bytes, void* userdata)
{
  auto new_data_size = size * num_bytes;
  auto* file_size    = reinterpret_cast<long*>(userdata);

  // The header line is not null-terminated. This constructor overload ensures header_line.data() is
  // null-terminated.
  std::string const header_line{data, new_data_size};

  // The content-range header has the format
  // Content-Range: <unit> <range>/<size>
  // Content-Range: <unit> <range>/*
  // Content-Range: <unit> */<size>
  std::regex static const pattern(R"(Content-Range:[^/]+/(.*))", std::regex::icase);
  std::smatch match_result;
  bool found = std::regex_search(header_line, match_result, pattern);
  if (found) {
    // If the file size is unknown (represented by "*" in the content-range header), string-to-long
    // conversion will throw an `std::invalid_argument` exception. The exception message from
    // `std::stol` is usually too concise to be useful (being simply a string of "stol"), so a
    // custom exception is used instead.
    try {
      *file_size = std::stol(match_result[1].str());
    } catch (...) {
      KVIKIO_FAIL("File size information missing on the server side.", std::invalid_argument);
    }
  }
  return new_data_size;
}

/**
 * @brief Callback for the `CURLOPT_WRITEFUNCTION` parameter in libcurl that drops the received
 * data.
 *
 * @param data Transfer buffer where new data is received. Unused.
 * @param size Curl internal implementation always sets this parameter to 1
 * @param num_bytes The size of new data received
 * @param userdata The pointer set by `CURLOPT_WRITEDATA`. Unused.
 * @return The number of bytes consumed by the callback
 */
std::size_t callback_discard(char* /*data*/,
                             std::size_t size,
                             std::size_t num_bytes,
                             void* /*userdata*/)
{
  return size * num_bytes;
}
}  // namespace

std::size_t S3EndpointWithPresignedUrl::get_file_size()
{
  // Usually the `HEAD` request is used to obtain the content-length (file size). However, AWS S3
  // does not allow it for presigned URL. The workaround here is to send the `GET` request with
  // 1-byte range, so that we can still obtain the header information at a negligible cost. Since
  // the content-length header is now at a fixed value of 1, we instead extract the file size value
  // from content-range.

  KVIKIO_NVTX_FUNC_RANGE();

  CurlHandle curl(LibCurl::instance().get_handle());
  curl.setopt(CURLOPT_URL, _url.c_str());

  // 1-byte range, specified in the format "<start-byte>-<end-byte>""
  std::string my_range{"0-0"};
  curl.setopt(CURLOPT_RANGE, my_range.c_str());

  // -1 means that the response has no Content-Range header.
  long file_size{-1};
  curl.setopt(CURLOPT_HEADERDATA, static_cast<void*>(&file_size));
  curl.setopt(CURLOPT_HEADERFUNCTION, callback_header);

  // Without a write callback, libcurl writes the response body to stdout.
  curl.setopt(CURLOPT_WRITEFUNCTION, callback_discard);

  {
    detail::ScopedTimer const probe{detail::count_remote_size_probe};
    curl.perform();
  }
  KVIKIO_EXPECT(file_size >= 0,
                "cannot get the file size, Content-Range not provided by the server",
                std::runtime_error);
  return file_size;
}

void S3EndpointWithPresignedUrl::setup_range_request(CurlHandle& curl,
                                                     std::size_t file_offset,
                                                     std::size_t size)
{
  KVIKIO_NVTX_FUNC_RANGE();
  detail::setup_range_request_impl(curl, file_offset, size);
}

bool S3EndpointWithPresignedUrl::is_url_valid(std::string const& url) noexcept
{
  try {
    if (!url_has_aws_s3_http_format(url)) { return false; }

    auto parsed_url = detail::UrlParser::parse(url);
    if (!parsed_url.query.has_value()) { return false; }

    // Reference: https://docs.aws.amazon.com/AmazonS3/latest/API/sigv4-query-string-auth.html
    return parsed_url.query->find("X-Amz-Algorithm") != std::string::npos &&
           parsed_url.query->find("X-Amz-Signature") != std::string::npos;
  } catch (...) {
    return false;
  }
}

RemoteEndpointType infer_remote_endpoint_type(std::string const& url)
{
  KVIKIO_NVTX_FUNC_RANGE();
  auto [endpoint, _] = infer_endpoint_impl(url, get_default_allow_list(), false);
  return endpoint->remote_endpoint_type();
}

RemoteHandle RemoteHandle::open(std::string const& url,
                                RemoteEndpointType remote_endpoint_type,
                                std::optional<std::vector<RemoteEndpointType>> allow_list,
                                std::optional<std::size_t> nbytes)
{
  KVIKIO_NVTX_FUNC_RANGE();
  if (!allow_list.has_value()) { allow_list = get_default_allow_list(); }

  std::unique_ptr<RemoteEndpoint> endpoint;
  std::optional<std::size_t> probed_nbytes;

  if (remote_endpoint_type == RemoteEndpointType::AUTO) {
    auto inferred = infer_endpoint_impl(url, allow_list.value(), true);
    endpoint      = std::move(inferred.first);
    probed_nbytes = inferred.second;
  } else {
    // Validate it is in the allow list
    KVIKIO_EXPECT(
      std::find(allow_list->begin(), allow_list->end(), remote_endpoint_type) != allow_list->end(),
      std::string{get_remote_endpoint_type_name(remote_endpoint_type)} +
        " is not in the allowlist.",
      std::runtime_error);

    // Create the specific type
    KVIKIO_EXPECT(
      detail::UrlParser::extract_component(url, CURLUPART_SCHEME, CURLU_NON_SUPPORT_SCHEME)
        .has_value(),
      "Missing scheme in URL.");
    endpoint = create_endpoint_from_type(url, remote_endpoint_type);
    KVIKIO_EXPECT(endpoint.get() != nullptr,
                  std::string{"Invalid URL for "} +
                    get_remote_endpoint_type_name(remote_endpoint_type) + " endpoint",
                  std::runtime_error);
  }

  if (nbytes.has_value()) { return RemoteHandle(std::move(endpoint), nbytes.value()); }
  if (probed_nbytes.has_value()) {
    return RemoteHandle(std::move(endpoint), probed_nbytes.value());
  }
  return RemoteHandle(std::move(endpoint));
}

RemoteHandle::RemoteHandle(std::unique_ptr<RemoteEndpoint> endpoint, std::size_t nbytes)
  : _endpoint{std::move(endpoint)}, _nbytes{nbytes}, _source{_endpoint->str()}
{
  KVIKIO_NVTX_FUNC_RANGE();
}

RemoteHandle::RemoteHandle(std::unique_ptr<RemoteEndpoint> endpoint)
{
  KVIKIO_NVTX_FUNC_RANGE();
  _nbytes   = endpoint->get_file_size();
  _endpoint = std::move(endpoint);
  _source   = _endpoint->str();
}

RemoteEndpointType RemoteHandle::remote_endpoint_type() const noexcept
{
  return _endpoint->remote_endpoint_type();
}

std::size_t RemoteHandle::nbytes() const noexcept { return _nbytes; }

RemoteEndpoint const& RemoteHandle::endpoint() const noexcept { return *_endpoint; }

namespace detail {

// TODO: Move `callback_device_memory` to detail/remote_callback.cpp once device buffer is
// supported for the multi-poll backend, which depends on the bounce buffer ring and event pool PRs.

/**
 * @brief A "CURLOPT_WRITEFUNCTION" to copy downloaded data to the output device buffer.
 *
 * See <https://curl.se/libcurl/c/CURLOPT_WRITEFUNCTION.html>.
 *
 * @param data Data downloaded by libcurl that is ready for consumption.
 * @param size Size of each element in `nmemb`. Size is always 1.
 * @param nmemb Size of the data in `nmemb`.
 * @param context A pointer to an instance of `CallbackContext`.
 */
std::size_t callback_device_memory(char* data, std::size_t size, std::size_t nmemb, void* context)
{
  KVIKIO_NVTX_FUNC_RANGE();
  auto ctx                 = reinterpret_cast<CallbackContext*>(context);
  std::size_t const nbytes = size * nmemb;
  if (ctx->offset == 0 && !check_http_code(ctx)) { return CURL_WRITEFUNC_ERROR; }
  if (ctx->size < ctx->offset + nbytes) {
    ctx->overflow_error = true;
    return CURL_WRITEFUNC_ERROR;
  }
  KVIKIO_NVTX_FUNC_RANGE(nbytes);

  ctx->bounce_buffer->write(data, nbytes, ctx->size);
  ctx->offset += nbytes;
  return nbytes;
}
}  // namespace detail

namespace {

/// WebHDFS is its own backend; everything else this handle speaks is HTTP(S), S3 included.
[[nodiscard]] IoBackend remote_io_backend_of(RemoteEndpoint const& endpoint) noexcept
{
  return endpoint.remote_endpoint_type() == RemoteEndpointType::WEBHDFS ? IoBackend::REMOTE_HDFS
                                                                        : IoBackend::REMOTE_HTTP;
}

/**
 * @brief Submit each `task_size` sub-range of a read to `thread_pool` as an independent task.
 *
 * The task that finishes last resolves the returned future, and no worker is block-waiting on its
 * siblings.
 *
 * @tparam Task Callable that performs one sub-range read. Must be copy-constructible.
 * @param task Performs one sub-range read.
 * @param buf Destination buffer.
 * @param size Number of bytes to read. Must be positive.
 * @param file_offset File offset in bytes.
 * @param task_size Size of each sub-range in bytes. Must be positive.
 * @param thread_pool Thread pool to run the tasks on. Must not be null.
 * @param recorder Records the logical operation. Null when nobody is observing.
 * @return Future that on completion returns the number of bytes read, which is always `size`.
 */
template <typename Task>
std::future<std::size_t> submit_subrange_reads(
  Task task,
  std::byte* buf,
  std::size_t size,
  std::size_t file_offset,
  std::size_t task_size,
  ThreadPool* thread_pool,
  std::shared_ptr<detail::LogicalObservationRecorder> recorder)
{
  KVIKIO_NVTX_FUNC_RANGE(size);

  std::size_t const num_subranges = (task_size >= size) ? 1 : (size + task_size - 1) / task_size;
  auto aggregate      = std::make_shared<detail::RemoteMultiAggregateContext>(num_subranges);
  aggregate->recorder = std::move(recorder);
  auto fut            = aggregate->get_future();

  auto const& [nvtx_color, call_idx] = detail::get_next_color_and_call_idx();

  std::size_t remaining = size;
  std::size_t cur_off   = file_offset;
  auto cur_buf          = buf;
  for (std::size_t i = 0; i < num_subranges; ++i) {
    std::size_t const subrange_size = std::min(task_size, remaining);
    thread_pool->detach_task([task,
                              aggregate,
                              cur_buf,
                              subrange_size,
                              cur_off,
                              call_idx   = call_idx,
                              nvtx_color = nvtx_color] {
      KVIKIO_NVTX_SCOPED_RANGE("task", call_idx, nvtx_color);
      try {
        auto const nbytes = task(cur_buf, subrange_size, cur_off);
        aggregate->on_subrange_complete(nbytes);
      } catch (...) {
        aggregate->on_subrange_failed(std::current_exception());
      }
    });
    cur_buf += subrange_size;
    cur_off += subrange_size;
    remaining -= subrange_size;
  }

  return fut;
}

}  // namespace

std::size_t RemoteHandle::read(void* buf, std::size_t size, std::size_t file_offset)
{
  KVIKIO_NVTX_FUNC_RANGE(size);
  if (size == 0) { return 0; }
  // Before the buffer is classified and before any monitor is told: a call rejected on its
  // arguments never became an I/O operation.
  expect_read_in_bounds(size, file_offset);

  detail::expect_not_in_monitor();
  bool const is_host_mem = is_host_memory(buf);
  detail::LogicalObservationRecorder recorder{remote_io_backend_of(*_endpoint),
                                              TransferDirection::READ,
                                              is_host_mem ? MemoryKind::HOST : MemoryKind::DEVICE,
                                              file_offset,
                                              size,
                                              _source,
                                              "GET"};
  // One request for the whole range, with no chunking and no queue in front of it, so the physical
  // record duplicates the logical one. Emitted anyway, so that a monitor watching only physical
  // observations still sees every byte.
  detail::PhysicalObservationContext const physical{
    .backend     = remote_io_backend_of(*_endpoint),
    .direction   = TransferDirection::READ,
    .memory_kind = is_host_mem ? MemoryKind::HOST : MemoryKind::DEVICE,
    .parent_id   = recorder.id(),
    .source      = _source,
    .http_method = "GET"};
  detail::PhysicalObservationRecorder physical_recorder{physical, file_offset, size};
  auto const nbytes = read_impl(buf, size, file_offset, is_host_mem);
  physical_recorder.finish(nbytes);
  recorder.finish(nbytes);
  return nbytes;
}

void RemoteHandle::expect_read_in_bounds(std::size_t size, std::size_t file_offset) const
{
  if (!is_read_out_of_bounds(file_offset, size, _nbytes)) { return; }
  std::stringstream ss;
  ss << "cannot read " << file_offset << "+" << size << " bytes into a " << _nbytes
     << " bytes file (" << _endpoint->str() << ")";
  KVIKIO_FAIL(ss.str(), std::invalid_argument);
}

std::size_t RemoteHandle::read_impl(void* buf,
                                    std::size_t size,
                                    std::size_t file_offset,
                                    bool is_host_mem)
{
  if (size == 0) { return 0; }

  expect_read_in_bounds(size, file_offset);
  CurlHandle curl(LibCurl::instance().get_handle());
  _endpoint->setopt(curl);
  _endpoint->setup_range_request(curl, file_offset, size);

  if (is_host_mem) {
    curl.setopt(CURLOPT_WRITEFUNCTION, detail::callback_host_memory);
  } else {
    curl.setopt(CURLOPT_WRITEFUNCTION, detail::callback_device_memory);
  }
  detail::CallbackContext ctx{buf, size};
  detail::attach(ctx, curl);

  try {
    if (is_host_mem) {
      curl.perform([&ctx] { ctx.reset_for_retry(); });
    } else {
      PushAndPopContext c(get_context_from_pointer(buf));
      // We use a bounce buffer to avoid many small memory copies to device. Libcurl has a
      // maximum chunk size of 16kb (`CURL_MAX_WRITE_SIZE`) but chunks are often much smaller.
      detail::BounceBufferH2D bounce_buffer(detail::StreamCachePerThreadAndContext::get(), buf);
      ctx.bounce_buffer = &bounce_buffer;
      curl.perform([&ctx, &bounce_buffer] {
        ctx.reset_for_retry();
        bounce_buffer.reset_for_retry();
      });
    }
  } catch (std::runtime_error const& e) {
    if (ctx.rejected_http_code != 0) {
      std::stringstream ss;
      ss << "the server returned HTTP status " << ctx.rejected_http_code
         << " instead of the requested bytes";
      KVIKIO_FAIL(ss.str(), std::runtime_error);
    }
    if (ctx.overflow_error) {
      std::stringstream ss;
      ss << "maybe the server doesn't support file ranges? [" << e.what() << "]";
      KVIKIO_FAIL(ss.str(), std::overflow_error);
    }
    throw;
  }
  if (static_cast<std::size_t>(ctx.offset) != size) {
    long http_code{0};
    curl.getinfo(CURLINFO_RESPONSE_CODE, &http_code);
    KVIKIO_FAIL("the server sent " + std::to_string(ctx.offset) + " of the " +
                  std::to_string(size) + " requested bytes, with HTTP status " +
                  std::to_string(http_code),
                std::runtime_error);
  }
  return size;
}

std::future<std::size_t> RemoteHandle::pread(void* buf,
                                             std::size_t size,
                                             std::size_t file_offset,
                                             std::size_t task_size,
                                             ThreadPool* thread_pool)
{
  KVIKIO_NVTX_FUNC_RANGE(size);

  if (size == 0) { return make_ready_future(static_cast<std::size_t>(0)); }
  expect_read_in_bounds(size, file_offset);

  detail::expect_not_in_monitor();
  bool const is_host_mem = is_host_memory(buf);
  auto const io_backend  = defaults::remote_io_backend();

  // Everything that can reject the call is checked before the recorder exists, so a call that never
  // reaches the I/O is not observed. The bounds check above does the same.
  KVIKIO_EXPECT(task_size > 0, "`task_size` must be positive", std::invalid_argument);
  if (io_backend == RemoteIOBackend::EASY_THREADPOOL) {
    KVIKIO_EXPECT(thread_pool != nullptr, "The thread pool must not be nullptr");
  } else {
    KVIKIO_EXPECT(io_backend == RemoteIOBackend::MULTI_POLL,
                  "Unknown RemoteIOBackend value",
                  std::runtime_error);
    if (!is_host_mem) {
      KVIKIO_EXPECT(task_size <= defaults::bounce_buffer_size(),
                    "MULTI_POLL backend with a device buffer requires task_size <= "
                    "KVIKIO_BOUNCE_BUFFER_SIZE. Lower KVIKIO_TASK_SIZE or raise "
                    "KVIKIO_BOUNCE_BUFFER_SIZE.",
                    std::invalid_argument);
    }
  }

  auto recorder = detail::monitoring_enabled(ObservationKind::LOGICAL)
                    ? std::make_shared<detail::LogicalObservationRecorder>(
                        remote_io_backend_of(*_endpoint),
                        TransferDirection::READ,
                        is_host_mem ? MemoryKind::HOST : MemoryKind::DEVICE,
                        file_offset,
                        size,
                        _source,
                        "GET")
                    : nullptr;

  // One observation per request, so the transfers are seen apart from the queueing in front of
  // them.
  detail::PhysicalObservationContext const physical{
    .backend     = remote_io_backend_of(*_endpoint),
    .direction   = TransferDirection::READ,
    .memory_kind = is_host_mem ? MemoryKind::HOST : MemoryKind::DEVICE,
    .parent_id   = recorder ? recorder->id() : std::nullopt,
    .source      = _source,
    .http_method = "GET"};

  if (io_backend == RemoteIOBackend::EASY_THREADPOOL) {
    if (detail::nonblocking_task_join()) {
      auto task = [this, is_host_mem](
                    std::byte* dst, std::size_t size, std::size_t file_offset) -> std::size_t {
        return read_impl(dst, size, file_offset, is_host_mem);
      };
      return submit_subrange_reads(std::move(task),
                                   static_cast<std::byte*>(buf),
                                   size,
                                   file_offset,
                                   task_size,
                                   thread_pool,
                                   std::move(recorder));
    }

    auto& [nvtx_color, call_idx] = detail::get_next_color_and_call_idx();

    auto task = [this, is_host_mem, physical](void* devPtr_base,
                                              std::size_t size,
                                              std::size_t file_offset,
                                              std::size_t devPtr_offset) -> std::size_t {
      detail::PhysicalObservationRecorder physical_recorder{physical, file_offset, size};
      auto const bytes_read =
        read_impl(static_cast<char*>(devPtr_base) + devPtr_offset, size, file_offset, is_host_mem);
      physical_recorder.finish(bytes_read);
      return bytes_read;
    };
    return detail::parallel_io(task,
                               buf,
                               size,
                               file_offset,
                               task_size,
                               0,
                               {.thread_pool = thread_pool,
                                .call_idx    = call_idx,
                                .nvtx_color  = nvtx_color,
                                .recorder    = std::move(recorder)});
  }

  // MULTI_POLL path. The lifecycle of one pread() call uses four cooperating pieces:
  // - One `RemoteMultiAggregateContext` per pread(). It owns the std::promise that the
  //   caller will observe and counts down as completions arrive.
  // - N `RemoteMultiTransfer` objects, one per sub-range. Each owns its own `CurlHandle`
  //   (a libcurl easy handle wrapper) plus a per-transfer `CallbackContext`, and holds a
  //   shared_ptr back to the aggregate.
  // - The `MultiReactorPool` queues the N transfers, and `MultiPollReactor` threads take
  //   them as they have room. Each reactor drives its easy handles via
  //   curl_multi_poll() and fires the aggregate's per-subrange callback on completion or
  //   failure.
  // - The aggregate fulfills the promise as soon as all sub-ranges have reported (or one
  //   of them fails).
  //
  // Build all N transfers here, then hand them off in a single pool call.
  std::size_t const num_subranges = (task_size >= size) ? 1 : (size + task_size - 1) / task_size;
  auto aggregate      = std::make_shared<detail::RemoteMultiAggregateContext>(num_subranges);
  aggregate->recorder = recorder;
  auto fut            = aggregate->get_future();

  std::shared_ptr<detail::IoEventBarrier> io_event_barrier;
  if (!is_host_mem) {
    io_event_barrier = std::make_shared<detail::IoEventBarrier>(get_context_from_pointer(buf));
    aggregate->io_event_barrier = io_event_barrier;
  }

  auto const retry_policy = std::make_shared<detail::HttpRetryPolicy const>();

  std::vector<std::unique_ptr<detail::RemoteMultiTransfer>> transfers;
  transfers.reserve(num_subranges);

  std::size_t remaining = size;
  std::size_t cur_off   = file_offset;
  auto cur_buf          = static_cast<char*>(buf);
  for (std::size_t i = 0; i < num_subranges; ++i) {
    std::size_t const subrange_size = std::min(task_size, remaining);
    auto transfer                   = std::make_unique<detail::RemoteMultiTransfer>();
    // MULTI_POLL uses multi handle's DNS cache sharing, and does not need the share handle.
    transfer->curl = std::make_unique<CurlHandle>(LibCurl::instance().get_handle(),
                                                  /* use_shared_dns_cache = */ false);
    _endpoint->setopt(*transfer->curl);
    _endpoint->setup_range_request(*transfer->curl, cur_off, subrange_size);
    transfer->ctx.size     = subrange_size;
    transfer->aggregate    = aggregate;
    transfer->retry_policy = retry_policy;
    transfer->file_offset  = cur_off;
    transfer->physical     = physical;
    if (is_host_mem) {
      transfer->ctx.buf = cur_buf;
      transfer->curl->setopt(CURLOPT_WRITEFUNCTION, &detail::callback_host_memory);
    } else {
      transfer->is_device  = true;
      transfer->device_ctx = io_event_barrier->cuda_context();
      transfer->device_dst = cur_buf;
      transfer->curl->setopt(CURLOPT_WRITEFUNCTION, &detail::callback_pinned_buffer);
    }
    detail::attach(transfer->ctx, *transfer->curl);
    transfers.push_back(std::move(transfer));
    cur_buf += subrange_size;
    cur_off += subrange_size;
    remaining -= subrange_size;
  }

  // One pool call per pread().
  detail::MultiReactorPool::instance().submit_pread(std::move(transfers));

  if (is_host_mem) { return fut; }

  return std::async(std::launch::deferred,
                    [fut = std::move(fut), io_event_barrier]() mutable -> std::size_t {
                      auto const n = fut.get();
                      io_event_barrier->sync_all_events();
                      return n;
                    });
}

}  // namespace kvikio
