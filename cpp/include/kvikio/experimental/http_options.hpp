/*
 * SPDX-FileCopyrightText: Copyright (c) 2026-2027, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include <kvikio/experimental/io_types.hpp>

/**
 * @file http_options.hpp
 * @brief Pure-STL configuration, authorization, error, listing, and observability vocabulary of
 * the experimental `io_uring` HTTP/1.1 + S3 transport.
 *
 * Intentionally free of CUDA, `<stdexec/execution.hpp>`, OpenSSL, and `liburing` headers so it
 * can be included safely in host-only and `.cu` translation units with an unconditional ABI
 * independent of build-time `KvikIO_IO_URING_HTTP_SUPPORT`.
 */

namespace kvikio::experimental {

/// Default cap on entries collected by `list_objects`.
inline constexpr std::size_t default_list_max_matches = 100'000;

/// Default cap on total S3 entries scanned across pages before failing closed.
inline constexpr std::size_t default_list_max_scanned = 1'000'000;

/**
 * @brief HTTP verb authorized by a `RequestAuthorizer`.
 */
enum class HttpMethod : std::uint8_t {
  GET,   ///< HTTP GET
  HEAD,  ///< HTTP HEAD
};

/**
 * @brief How an HTTP reactor sleeps between I/O passes.
 */
enum class HttpWaitMode : std::uint8_t {
  EPOLL,  ///< wait on epoll over the io_uring fd and wakeup eventfd (default)
  URING,  ///< wait directly inside `io_uring_submit_and_wait_timeout` with poll-add wakeup
};

/**
 * @brief TLS protocol version bound.
 */
enum class TlsVersionBound : std::uint8_t {
  TLS_1_2,  ///< TLS 1.2
  TLS_1_3,  ///< TLS 1.3
};

/**
 * @brief Whether a TLS connection may, must, or must not move record protection into kTLS.
 */
enum class KtlsMode : std::uint8_t {
  PREFER,   ///< fall back to user space only when neither direction was offloaded
  REQUIRE,  ///< fail the connection when kTLS cannot be installed
  DISABLE,  ///< never ask the kernel for kTLS
};

/**
 * @brief Receive-side record layer used when kTLS is not engaged.
 */
enum class HttpTlsUserSpaceRx : std::uint8_t {
  RECORD_LAYER,  ///< built-in AES-GCM user-space record layer (default)
  LIBRARY,       ///< TLS library record layer (OpenSSL `SSL_read_ex`)
};

/**
 * @brief kTLS decryption for receive SQEs (head, body, and control-record drain after `-EIO`).
 */
enum class HttpRecvPlacement : std::uint8_t {
  AUTOMATIC,  ///< `IOWQ` on EC2 (DMI/hypervisor vendor), `INLINE` elsewhere
  IOWQ,       ///< set `IOSQE_ASYNC` for io-wq. Idle connection checks stay on the reactor.
  INLINE,     ///< submit without `IOSQE_ASYNC`, allowing the kernel to try inline execution
};

/**
 * @brief Logical address of an object in an S3-compatible object store.
 */
struct ObjectRef {
  std::string bucket{};  ///< bucket name
  std::string key{};     ///< verbatim key after the bucket separator, including leading slashes

  friend bool operator==(ObjectRef const&, ObjectRef const&) = default;
};

/**
 * @brief Wire URL and dynamic headers produced by a `RequestAuthorizer` for one physical attempt.
 */
struct AuthorizedRequest {
  std::string url{};                  ///< absolute `http://` or `https://` target URL
  std::vector<HttpHeader> headers{};  ///< dynamic headers attached to this attempt

  friend bool operator==(AuthorizedRequest const&, AuthorizedRequest const&) = default;
};

/**
 * @brief Static or temporary AWS SigV4 credentials.
 */
struct S3Credentials {
  std::string access_key_id{};      ///< AWS access key ID (required)
  std::string secret_access_key{};  ///< AWS secret access key (required)
  std::string session_token{};      ///< optional STS session token
  /// Optional credential expiry timestamp (informational metadata).
  std::optional<std::chrono::system_clock::time_point> expires_at{};
};

/**
 * @brief One object entry returned by S3 `ListObjectsV2`.
 */
struct ListEntry {
  std::string key{};    ///< object key (XML-unescaped)
  std::size_t size{0};  ///< object size in bytes
  std::string etag{};   ///< object ETag as reported by S3 (XML-unescaped; may be empty)

  friend bool operator==(ListEntry const&, ListEntry const&) = default;
};

/**
 * @brief One parsed page of an S3 `ListObjectsV2` response.
 */
struct ListObjectsV2Page {
  std::vector<ListEntry> entries{};       ///< objects returned in this page
  bool is_truncated{false};               ///< true when more pages follow
  std::string next_continuation_token{};  ///< continuation token when `is_truncated` is true
  std::size_t key_count{0};  ///< parsed `<KeyCount>` when present, else `entries.size()`
};

/**
 * @brief Thrown when a remote object's validator (ETag) changed between open and a later read.
 *
 * `object_path()` preserves the exact opened path (for cache invalidation), while `what()` redacts
 * `?query` and `#fragment` from `http(s)://` URLs so presigned tokens never leak into diagnostics.
 * `s3://` paths keep literal `?` characters untouched.
 */
class KVIKIO_EXPORT ObjectChangedError : public std::runtime_error {
 public:
  ObjectChangedError(std::string object_path, std::string expected_tag, std::string observed_tag);
  ObjectChangedError(ObjectChangedError const&)            = default;
  ObjectChangedError& operator=(ObjectChangedError const&) = default;
  ObjectChangedError(ObjectChangedError&&)                 = default;
  ObjectChangedError& operator=(ObjectChangedError&&)      = default;
  ~ObjectChangedError() noexcept override;

  /// Exact path of the opened object (`IoObject::path()`).
  [[nodiscard]] std::string const& object_path() const noexcept { return _object_path; }

  /// Validator pinned when the object was opened (or on the first unvalidated read).
  [[nodiscard]] std::string const& expected_tag() const noexcept { return _expected_tag; }

  /// Validator observed in the failing response (empty when the response omitted one).
  [[nodiscard]] std::string const& observed_tag() const noexcept { return _observed_tag; }

 private:
  std::string _object_path;
  std::string _expected_tag;
  std::string _observed_tag;
};

/**
 * @brief Thrown when request authorization fails or produces an invalid/disallowed URL or header.
 *
 * Any `http(s)://` `?query` substrings in the error message are redacted in `what()` so presigned
 * tokens cannot leak into logs or exception strings.
 */
class KVIKIO_EXPORT CredentialError : public std::runtime_error {
 public:
  explicit CredentialError(std::string const& message);
  explicit CredentialError(char const* message);
  CredentialError(CredentialError const&)            = default;
  CredentialError& operator=(CredentialError const&) = default;
  CredentialError(CredentialError&&)                 = default;
  CredentialError& operator=(CredentialError&&)      = default;
  ~CredentialError() noexcept override;
};

/**
 * @brief Pluggable request signer / URL authorizer for remote HTTP and S3 requests.
 *
 * Implementations must be thread-safe: `authorize()`, `authorize_url()`, and `authorize_list()`
 * may be called concurrently from multiple reactor threads and caller threads. Calls are expected
 * to be lightweight and non-blocking (or bounded by `timeout`), because they execute inline before
 * each physical HTTP attempt.
 */
class KVIKIO_EXPORT RequestAuthorizer {
 public:
  RequestAuthorizer() = default;
  virtual ~RequestAuthorizer() noexcept;
  RequestAuthorizer(RequestAuthorizer const&)            = delete;
  RequestAuthorizer& operator=(RequestAuthorizer const&) = delete;

  /**
   * @brief Authorize one S3 object request (GET or HEAD).
   *
   * Default implementation throws `CredentialError`. Override for S3 authorizers.
   */
  [[nodiscard]] virtual AuthorizedRequest authorize(ObjectRef const& object,
                                                    HttpMethod method,
                                                    std::chrono::seconds timeout);

  /**
   * @brief Whether this authorizer dynamically authenticates direct `http(s)://` URLs.
   *
   * Defaults to `false`. Override to return `true` when `authorize_url()` injects dynamic
   * credentials or rotates query tokens so the transport enables 401/403 re-authorization retries
   * and disables cross-open cache identity reuse.
   */
  [[nodiscard]] virtual bool handles_url_auth() const noexcept { return false; }

  /**
   * @brief Authorize one direct `http(s)://` URL request.
   *
   * Default implementation passes `url` through verbatim with no dynamic headers. The transport
   * enforces origin, scheme, path, and effective `Host` binding on every returned request.
   * It trusts the authorizer to keep the same logical object and tenant for the entire open,
   * including HEAD, probes, segmented GETs and retries. Rotate only authentication parameters
   * and same-tenant credentials. If a query, header or opaque token would switch the object or
   * tenant, throw `CredentialError` before returning the request.
   */
  [[nodiscard]] virtual AuthorizedRequest authorize_url(std::string_view url,
                                                        HttpMethod method,
                                                        std::chrono::seconds timeout);

  /**
   * @brief Authorize one bucket-level S3 `ListObjectsV2` request.
   *
   * @param bucket Target bucket name.
   * @param canonical_query Pre-encoded canonical query string sorted by parameter name (must not
   * contain any `X-Amz-*` parameters).
   * @param timeout Call budget / presigned URL TTL hint.
   *
   * Default implementation throws `CredentialError`. Override to opt into `list_objects*()`.
   */
  [[nodiscard]] virtual AuthorizedRequest authorize_list(std::string_view bucket,
                                                         std::string_view canonical_query,
                                                         std::chrono::seconds timeout);
};

/**
 * @brief Built-in AWS Signature Version 4 presigned-URL authorizer (path-style S3 endpoints).
 *
 * Throws `std::system_error(ENOTSUP)` when built without `KvikIO_IO_URING_HTTP_SUPPORT`.
 */
class KVIKIO_EXPORT SigV4PresignedAuthorizer final : public RequestAuthorizer {
 public:
  /**
   * @brief Construct a presigned-URL SigV4 authorizer.
   *
   * @param credentials AWS credentials (`access_key_id` and `secret_access_key` must be non-empty).
   * @param region AWS region (e.g. `"us-east-1"`).
   * @param endpoint Service endpoint (`"http://host[:port]"` or `"https://host[:port]"`, no path,
   * query, fragment, or userinfo).
   * @param default_ttl Default presigned URL TTL when `authorize()` receives `timeout <= 0`.
   */
  SigV4PresignedAuthorizer(S3Credentials credentials,
                           std::string region,
                           std::string endpoint,
                           std::chrono::seconds default_ttl = std::chrono::minutes{5});
  ~SigV4PresignedAuthorizer() noexcept override;

  [[nodiscard]] AuthorizedRequest authorize(ObjectRef const& object,
                                            HttpMethod method,
                                            std::chrono::seconds timeout) override;

  [[nodiscard]] AuthorizedRequest authorize_list(std::string_view bucket,
                                                 std::string_view canonical_query,
                                                 std::chrono::seconds timeout) override;

 private:
  struct Impl;
  std::unique_ptr<Impl> _impl;
};

/**
 * @brief Built-in AWS Signature Version 4 Authorization-header authorizer (path-style S3).
 *
 * Throws `std::system_error(ENOTSUP)` when built without `KvikIO_IO_URING_HTTP_SUPPORT`.
 */
class KVIKIO_EXPORT SigV4HeaderAuthorizer final : public RequestAuthorizer {
 public:
  /**
   * @brief Construct a header-signing SigV4 authorizer.
   *
   * @param credentials AWS credentials (`access_key_id` and `secret_access_key` must be non-empty).
   * @param region AWS region (e.g. `"us-east-1"`).
   * @param endpoint Service endpoint (`"http://host[:port]"` or `"https://host[:port]"`, no path,
   * query, fragment, or userinfo).
   */
  SigV4HeaderAuthorizer(S3Credentials credentials, std::string region, std::string endpoint);
  ~SigV4HeaderAuthorizer() noexcept override;

  [[nodiscard]] AuthorizedRequest authorize(ObjectRef const& object,
                                            HttpMethod method,
                                            std::chrono::seconds timeout) override;

  [[nodiscard]] AuthorizedRequest authorize_list(std::string_view bucket,
                                                 std::string_view canonical_query,
                                                 std::chrono::seconds timeout) override;

 private:
  struct Impl;
  std::unique_ptr<Impl> _impl;
};

/**
 * @brief TLS client policy for the experimental HTTP transport.
 *
 * Defaults fail closed: certificate and hostname verification enabled, TLS 1.2 minimum, AES-GCM
 * cipher suites only, and kTLS preferred. With PREFER, a failed installation falls back to the
 * user-space record layer only if neither direction was offloaded. A one-sided installation
 * retires the connection with a non-retryable kTLS error.
 */
struct HttpTlsOptions {
  TlsVersionBound min_version{TlsVersionBound::TLS_1_2};
  /// Optional upper TLS version bound (`nullopt` = automatic based on kernel kTLS capability).
  std::optional<TlsVersionBound> max_version{};
  KtlsMode ktls{KtlsMode::PREFER};
  HttpTlsUserSpaceRx fallback_rx{HttpTlsUserSpaceRx::RECORD_LAYER};
  HttpRecvPlacement recv_placement{HttpRecvPlacement::AUTOMATIC};
  /// Set `TLS_RX_EXPECT_NO_PAD` on TLS 1.3 kTLS sockets.
  bool expect_no_pad{true};
  /// Verify server certificate and hostname. Disable for development endpoints only.
  bool verify{true};
  /// Optional CA bundle file path (empty = environment / system defaults).
  std::string ca_file{};
  /// Optional CA certificate directory path.
  std::string ca_dir{};
  /// Optional in-memory PEM CA bundle.
  std::string ca_blob{};
  /// TLS 1.3 ciphersuites (OpenSSL syntax).
  std::string ciphersuites{"TLS_AES_128_GCM_SHA256:TLS_AES_256_GCM_SHA384"};
  /// TLS 1.2 cipher list (OpenSSL syntax).
  std::string cipher_list{
    "ECDHE-ECDSA-AES128-GCM-SHA256:ECDHE-RSA-AES128-GCM-SHA256:"
    "ECDHE-ECDSA-AES256-GCM-SHA384:ECDHE-RSA-AES256-GCM-SHA384"};
  /// Key-exchange groups (empty = TLS library default).
  std::string groups{};
  /// Non-empty: sent as SNI and verified as certificate identity instead of URL host.
  std::string sni_override{};
  /// Advertise `http/1.1` via ALPN.
  bool alpn_http11{true};
  /// Enable client TLS session cache (useful for MinIO, nginx, Ceph; S3 never resumes).
  bool session_cache{false};
  /// Maximum cached TLS sessions per endpoint when `session_cache` is enabled.
  unsigned session_cache_per_endpoint{256};
  /// Close a connection at check-in after carrying this many bytes (0 = unlimited).
  std::uint64_t max_connection_bytes{std::uint64_t{64} << 30};
  /// Allow TLS 1.3 on kernels 6.0–6.13 where KeyUpdate cannot re-key kTLS.
  bool allow_tls13_without_rekey{true};
  /// Optional client mTLS certificate PEM file path.
  std::string client_cert_file{};
  /// Optional client mTLS private key PEM file path.
  std::string client_key_file{};
  /// Honor `SSLKEYLOGFILE` for debugging (writes session secrets to disk when enabled).
  bool keylog_env{false};
};

/**
 * @brief Cumulative counters exported by `IoContext::http_stats()`.
 */
struct HttpTransportStats {
  // Scheduler / request counters
  std::uint64_t requests_started{0};
  std::uint64_t gets{0};
  std::uint64_t get_bytes{0};
  std::uint64_t heads{0};
  std::uint64_t control_requests{0};
  std::uint64_t warmups{0};
  std::uint64_t upkeeps{0};
  std::uint64_t retries{0};
  std::uint64_t auth_retries{0};
  std::uint64_t stale_retries{0};
  std::uint64_t failures{0};
  std::uint64_t h2d_copies{0};
  std::uint64_t staging_waits{0};
  std::uint64_t passes{0};
  std::uint64_t waits{0};
  std::uint64_t max_inflight{0};
  std::uint64_t established{0};
  std::uint64_t responses_2xx{0};
  std::uint64_t responses_3xx{0};
  std::uint64_t responses_4xx{0};
  std::uint64_t responses_5xx{0};

  // Transport / connection counters
  std::uint64_t connects{0};
  std::uint64_t connect_failures{0};
  std::uint64_t handshakes{0};
  std::uint64_t ktls_sessions{0};
  std::uint64_t userspace_tls_sessions{0};
  std::uint64_t ktls_fallbacks{0};
  std::uint64_t reused{0};
  std::uint64_t closed{0};
  std::uint64_t idle_closes{0};
  std::uint64_t dead_closes{0};
  std::uint64_t stale_failures{0};
  std::uint64_t sends{0};
  std::uint64_t recvs{0};
  std::uint64_t bytes_sent{0};
  std::uint64_t recv_direct_bytes{0};
  std::uint64_t recv_scratch_bytes{0};
  std::uint64_t timeouts{0};
  std::uint64_t stalls{0};
  std::uint64_t net_errors{0};
  std::uint64_t control_records{0};
  std::uint64_t mtu_rejects{0};
  std::uint64_t mtu_fallbacks{0};
  std::uint64_t mss_min{0};
  std::uint64_t mss_max{0};

  /// Accumulate another reactor's counters into `*this`.
  void merge(HttpTransportStats const& other) noexcept
  {
    requests_started += other.requests_started;
    gets += other.gets;
    get_bytes += other.get_bytes;
    heads += other.heads;
    control_requests += other.control_requests;
    warmups += other.warmups;
    upkeeps += other.upkeeps;
    retries += other.retries;
    auth_retries += other.auth_retries;
    stale_retries += other.stale_retries;
    failures += other.failures;
    h2d_copies += other.h2d_copies;
    staging_waits += other.staging_waits;
    passes += other.passes;
    waits += other.waits;
    max_inflight = std::max(max_inflight, other.max_inflight);
    established += other.established;
    responses_2xx += other.responses_2xx;
    responses_3xx += other.responses_3xx;
    responses_4xx += other.responses_4xx;
    responses_5xx += other.responses_5xx;

    connects += other.connects;
    connect_failures += other.connect_failures;
    handshakes += other.handshakes;
    ktls_sessions += other.ktls_sessions;
    userspace_tls_sessions += other.userspace_tls_sessions;
    ktls_fallbacks += other.ktls_fallbacks;
    reused += other.reused;
    closed += other.closed;
    idle_closes += other.idle_closes;
    dead_closes += other.dead_closes;
    stale_failures += other.stale_failures;
    sends += other.sends;
    recvs += other.recvs;
    bytes_sent += other.bytes_sent;
    recv_direct_bytes += other.recv_direct_bytes;
    recv_scratch_bytes += other.recv_scratch_bytes;
    timeouts += other.timeouts;
    stalls += other.stalls;
    net_errors += other.net_errors;
    control_records += other.control_records;
    mtu_rejects += other.mtu_rejects;
    mtu_fallbacks += other.mtu_fallbacks;
    if (other.mss_min != 0) {
      mss_min = mss_min == 0 ? other.mss_min : std::min(mss_min, other.mss_min);
    }
    mss_max = std::max(mss_max, other.mss_max);
  }
};

/**
 * @brief Configuration of the experimental `io_uring` HTTP/1.1 + S3 transport.
 */
struct HttpOptions {
  /// Sentinel value meaning derive the footer-resolve limit automatically from pool capacity.
  static constexpr std::size_t footer_resolve_auto = std::numeric_limits<std::size_t>::max();

  // Connection & protocol
  std::size_t max_connections{64};                           ///< max simultaneous sockets/reactor
  std::size_t queue_depth{1024};                             ///< io_uring SQ entries per reactor
  std::size_t receive_buffer_bytes{std::size_t{256} << 10};  ///< scratch recv buffer (16K..4M)
  std::size_t max_recv_iovecs{64};                           ///< max iovecs per recvmsg (1..1024)
  bool recv_waitall{false};                                  ///< pass MSG_WAITALL on body recvs
  std::chrono::seconds conn_max_age{std::chrono::seconds{20}};  ///< max idle keep-alive age (0=off)
  bool upkeep_http1{false};                                     ///< send idle zero-key S3 LISTs
  std::chrono::milliseconds upkeep_interval{
    std::chrono::seconds{15}};  ///< idle upkeep cadence (0 = off)
  std::chrono::milliseconds connect_timeout{std::chrono::seconds{3}};  ///< TCP + TLS connect limit
  long request_timeout_s{30};               ///< control request timeout (0=off)
  long stall_speed_limit_bytes{64L << 10};  ///< low-speed stall floor (0=off)
  long stall_time_s{30};                    ///< stall window in seconds (0=off)
  int keepalive_idle_s{60};                 ///< TCP_KEEPIDLE (> 0)
  int keepalive_interval_s{60};             ///< TCP_KEEPINTVL (> 0)
  int keepalive_count{0};                   ///< TCP_KEEPCNT (0 = kernel default)
  int so_rcvbuf{0};                         ///< SO_RCVBUF (0 = kernel default)
  int so_sndbuf{0};                         ///< SO_SNDBUF (0 = kernel default)
  int busy_poll_us{0};                      ///< SO_BUSY_POLL microseconds (0=off)
  unsigned tcp_user_timeout_ms{0};          ///< TCP_USER_TIMEOUT ms (0=default)
  std::size_t min_mtu{0};                   ///< minimum effective MTU
  unsigned mtu_reject_max_attempts{8};      ///< max retries before MTU fallback
  bool close_with_rst{true};                ///< send SO_LINGER RST on close

  // Ring & wait mode
  HttpWaitMode wait_mode{HttpWaitMode::EPOLL};  ///< reactor wait mechanism
  bool sqpoll{false};                           ///< enable IORING_SETUP_SQPOLL
  bool single_issuer{false};                    ///< enable IORING_SETUP_SINGLE_ISSUER
  bool defer_taskrun{false};                    ///< enable IORING_SETUP_DEFER_TASKRUN (URING only)
  bool register_ring_fd{true};                  ///< register ring fd for lower syscall overhead
  unsigned iowq_max_unbound{0};                 ///< io-wq unbound worker cap (0 = automatic)
  unsigned iowq_max_bound{0};                   ///< io-wq bound worker cap (0 = default)

  // Segmentation, scheduling, copy & retry
  std::size_t min_segment_bytes{std::size_t{4} << 20};   ///< minimum range split size (4 MiB)
  std::size_t max_segment_bytes{std::size_t{16} << 20};  ///< maximum range split size (16 MiB)
  std::size_t fan_out{2};                                ///< max reactors fanned out per read
  std::chrono::microseconds copy_poll_interval{1000};    ///< GPU H2D event poll interval (> 0)
  bool hold_slot_during_copy{true};                      ///< hold connection slot until H2D
  std::size_t max_retry_attempts{10};                    ///< attempt cap excluding one stale retry
  std::size_t max_auth_retry_attempts{3};                ///< max 401/403 re-auth attempts (>= 1)
  std::chrono::milliseconds retry_backoff_base{50};      ///< exponential backoff base (>= 0)
  std::chrono::milliseconds retry_jitter{50};            ///< random backoff jitter ceiling (>= 0)
  bool honor_retry_after{true};                          ///< respect Retry-After response header

  // Reactor placement
  /// Optional CPU mask shared by all HTTP workers, like ReactorGroup::cpus. Overrides IRQ
  /// pinning. The mask is intersected with inherited affinity and must retain at least one
  /// CPU. It does not set the number of workers. Failure to apply the mask fails startup.
  std::vector<int> cpus{};
  std::size_t num_reactors{0};         ///< explicit reactor count (0 = automatic from NIC IRQs)
  std::string interface{};             ///< optional NIC interface name (empty = auto-discover)
  bool pin_to_irq_cpus{true};          ///< pin reactors to discovered steered NIC IRQ CPUs
  bool raise_reactor_priority{false};  ///< best-effort SCHED_FIFO / nice elevation on workers

  // DNS, TLS, staging & control plane
  std::chrono::seconds dns_ttl{60};   ///< cached DNS entry lifetime (> 0)
  bool dns_accumulate{false};         ///< accumulate A/AAAA records across refreshes
  std::size_t dns_max_addresses{64};  ///< cap on retained IPs per host (1..4096)
  HttpTlsOptions tls{};               ///< TLS / kTLS client configuration
  HostStagingOptions host_staging{};  ///< dedicated pinned host staging pool for HTTP H2D
  std::shared_ptr<RequestAuthorizer> authorizer{};  ///< request authorizer (required for `s3://`)
  /// Non-sensitive headers safe to send to every origin in this context. Use per-object
  /// headers or an origin-aware authorizer for credentials.
  std::vector<HttpHeader> default_headers{};
  std::size_t footer_probe_bytes{std::size_t{512} << 10};  ///< tail probe size (0..1 GiB)
  std::size_t list_max_matches{default_list_max_matches};  ///< default `list_objects` match cap
  std::size_t list_max_scanned{default_list_max_scanned};  ///< default `list_objects*` scan cap
  std::size_t footer_resolve_max_inflight{footer_resolve_auto};  ///< max concurrent footer probes
  std::size_t footer_resolve_stash_budget{footer_resolve_auto};  ///< max stashed footer tail bytes

  /**
   * @brief Validate all configuration invariants and `default_headers`.
   *
   * Connection and request timeouts, the stall window, idle age, upkeep interval and DNS TTL
   * must fit in half the positive range of the steady clock duration.
   * Throws `std::invalid_argument` on the first violated constraint. Does not touch `/sys`,
   * `/proc`, CUDA, or the network.
   */
  KVIKIO_EXPORT void validate() const;
};

/**
 * @brief Preview the CPU IDs that HTTP reactors would pin to for @p options.
 *
 * Returns a sorted, deduplicated list of CPU IDs. An explicit list takes precedence. With no
 * list, returns empty if IRQ pinning is disabled or unavailable. Does not spawn threads, open
 * rings, or emit warnings.
 *
 * Throws `std::invalid_argument` for invalid options or a disjoint CPU mask, or
 * `std::system_error(ENOTSUP)` when built without `KvikIO_IO_URING_HTTP_SUPPORT`.
 */
[[nodiscard]] KVIKIO_EXPORT std::vector<int> planned_http_reactor_cpus(HttpOptions const& options);

}  // namespace kvikio::experimental
