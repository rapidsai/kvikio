/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cstddef>

namespace kvikio {
class CurlHandle;
}  // namespace kvikio

namespace kvikio::detail {

// Defined in cpp/src/remote_handle.cpp. Only used by callback_device_memory(). The host path leaves
// CallbackContext::bounce_buffer as nullptr.
class BounceBufferH2D;

/**
 * @brief Context used by the libcurl CURLOPT_WRITEFUNCTION callbacks for remote reads.
 *
 * One instance per byte-range transfer. Captures the destination buffer, the total size requested,
 * and how many bytes have been written so far. Exactly one of `buf`, `bounce_buffer`, or
 * `pinned_buffer` is the live destination for any given transfer, depending on which callback is
 * wired up:
 * - `callback_host_memory`: writes to `buf`.
 * - `callback_device_memory` (easy-path): writes to device memory via `bounce_buffer`.
 * - `callback_pinned_buffer` (multi-poll device-path): writes to `pinned_buffer`. The surrounding
 *   reactor later copies the pinned buffer to device.
 */
struct CallbackContext {
  char* buf{nullptr};          ///< Host output buffer (used by `callback_host_memory`).
  std::size_t size{0};         ///< Total number of bytes the caller asked us to read.
  std::ptrdiff_t offset{0};    ///< Bytes received so far.
  bool overflow_error{false};  ///< Set when the server returned more than `size`.
  BounceBufferH2D* bounce_buffer{nullptr};  ///< Used by `callback_device_memory` (easy-path).
  void* pinned_buffer{nullptr};  ///< Used by `callback_pinned_buffer` (multi-poll device-path).
  CurlHandle* curl{nullptr};   ///< The curl handle of this transfer. Set by `attach()`.
  long rejected_http_code{0};  ///< The HTTP code that `check_http_code()` rejected, or 0.

  // Default-constructible so the multi-handle backend can build a `RemoteMultiTransfer`
  // and fill `buf`/`size` once the surrounding sub-range has been computed.
  CallbackContext() = default;

  // Convenience constructor used by the easy-path read() in remote_handle.cpp.
  CallbackContext(void* buf, std::size_t size) : buf{static_cast<char*>(buf)}, size{size} {}

  /**
   * @brief Reset the internal counters for retry.
   */
  void reset_for_retry() noexcept;
};

/**
 * @brief Store `curl` in `ctx.curl`, and make libcurl pass `ctx` to the write callback.
 *
 * Calling this function ensures that the write callback can read the HTTP code through `ctx.curl`.
 *
 * @param ctx The context of the transfer.
 * @param curl The curl handle of the transfer.
 */
void attach(CallbackContext& ctx, CurlHandle& curl);

/**
 * @brief Check the HTTP code of the response before its body is copied.
 *
 * Our curl handle is configured with `CURLOPT_FAILONERROR`, which fails a transfer for a code of
 * 400 or more. For a curl handle that is not configured to follow redirection, a 3xx (Redirection)
 * code would cause libcurl to pass the body of the response to the write callback. That body is not
 * file data. This function exists to distinguish this case.
 *
 * This function is called inside the write callbacks on the first chunk of a response, where
 * `ctx->offset` is 0.
 *
 * The check accepts any 2xx (Successful) code. It also accepts 0, which libcurl reports when there
 * is no HTTP code, as for a `file://` URL.
 *
 * @param ctx The context of the transfer, with `ctx->curl` set. On failure, this function stores
 * the code in `ctx->rejected_http_code`.
 * @return True if the HTTP code is 2xx (Successful) or 0; false otherwise.
 */
bool check_http_code(CallbackContext* ctx) noexcept;

/**
 * @brief Copy with non-temporal stores, which skip fetching the destination cache lines.
 *
 * It requires x86-64 with AVX2, and falls back to `memcpy` elsewhere.
 *
 * @param dst Destination.
 * @param src Source.
 * @param nbytes Number of bytes to copy.
 */
void copy_nontemporal(std::byte* dst, std::byte const* src, std::size_t nbytes);

/**
 * @brief Copy received data into host memory, with non-temporal stores if
 * `KVIKIO_REMOTE_IO_NONTEMPORAL_COPY` is enabled and the range request is at least
 * `KVIKIO_REMOTE_IO_NONTEMPORAL_COPY_THRESHOLD` bytes.
 *
 * @param dst Destination in host memory.
 * @param src Source in libcurl's buffer.
 * @param nbytes Number of bytes to copy.
 * @param range_size Size of the range request the data belongs to.
 */
void copy_received_data(std::byte* dst,
                        std::byte const* src,
                        std::size_t nbytes,
                        std::size_t range_size);

/**
 * @brief Callback for `CURLOPT_WRITEFUNCTION` that copies received bytes directly into a host
 * buffer.
 *
 * The `context->buf` must be the destination host buffer. On overflow the function sets
 * `context->overflow_error = true` and returns `CURL_WRITEFUNC_ERROR`, which causes the surrounding
 * `curl_easy_perform()` / `curl_multi_perform()` to fail with `CURLE_WRITE_ERROR`.
 *
 * @param data Pointer to the libcurl-owned buffer of received bytes.
 * @param size Size of each element (always 1 per libcurl convention).
 * @param nmemb Number of bytes received
 * @param context Pointer to a `CallbackContext`.
 * @return Number of bytes consumed, or `CURL_WRITEFUNC_ERROR` if `check_http_code()` fails or on
 * overflow.
 */
std::size_t callback_host_memory(char* data, std::size_t size, std::size_t nmemb, void* context);

/**
 * @brief Callback for `CURLOPT_WRITEFUNCTION` that stages received bytes through a pinned host
 * bounce buffer into device memory.
 *
 * The `context->bounce_buffer` must be a `BounceBufferH2D`.
 *
 * @param data Pointer to the libcurl-owned buffer of received bytes.
 * @param size Size of each element (always 1 per libcurl convention).
 * @param nmemb Number of bytes received
 * @param context Pointer to a `CallbackContext` with a non-null `bounce_buffer`.
 * @return Number of bytes consumed, or `CURL_WRITEFUNC_ERROR` if `check_http_code()` fails or on
 * overflow.
 */
std::size_t callback_device_memory(char* data, std::size_t size, std::size_t nmemb, void* context);

/**
 * @brief Callback for `CURLOPT_WRITEFUNCTION` that copies received bytes into a pinned host
 * buffer.
 *
 * Used by the multi-poll backend's device-buffer path. `context->pinned_buffer` must point to a
 * pinned host allocation of at least `context->size` bytes. The reactor schedules the H2D from
 * `pinned_buffer` to the user's device buffer outside this callback (after `CURLMSG_DONE`).
 *
 * On overflow the function sets `context->overflow_error = true` and returns
 * `CURL_WRITEFUNC_ERROR`.
 *
 * @param data Pointer to the libcurl-owned buffer of received bytes.
 * @param size Size of each element (always 1 per libcurl convention).
 * @param nmemb Number of bytes received.
 * @param context Pointer to a `CallbackContext` with a non-null `pinned_buffer`.
 * @return Number of bytes consumed, or `CURL_WRITEFUNC_ERROR` if `check_http_code()` fails or on
 * overflow.
 */
std::size_t callback_pinned_buffer(char* data, std::size_t size, std::size_t nmemb, void* context);

/**
 * @brief Callback for `CURLOPT_WRITEFUNCTION` that copies received data into a `std::string`.
 *
 * @param data Pointer to the libcurl-owned buffer of received bytes.
 * @param size Size of each element (always 1 per libcurl convention).
 * @param num_bytes Number of bytes received
 * @param userdata Must be cast from `std::string*`
 * @return The number of bytes consumed by the callback
 */
std::size_t callback_get_string_response(char* data,
                                         std::size_t size,
                                         std::size_t num_bytes,
                                         void* userdata);
}  // namespace kvikio::detail
