/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cstddef>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <kvikio/detail/curl_header_list.hpp>
#include <kvikio/remote_handle.hpp>

namespace kvikio {

/**
 * @brief A remote endpoint for Azure Blob Storage that signs every request with the storage account
 * key. Azure calls this way of signing "Shared Key".
 */
class AzureBlobSharedKeyEndpoint : public RemoteEndpoint {
 private:
  // The URL in the form `https://<account>.blob.core.windows.net/<container>/<blob>`. The
  // constructor converts the other forms listed in `is_url_valid()` into this form.
  std::string _url;
  // The URL that is sent, with special characters in the path encoded.
  std::string _encoded_url;
  // The storage account name.
  std::string _account;
  // The path of `_encoded_url`, "/<container>/<blob>".
  std::string _encoded_path;
  // The account key, decoded from base64.
  std::vector<std::byte> _account_key;

  /**
   * @brief Build the headers for one request.
   *
   * KvikIO calls this function right before it sends each request, including each retry.
   * Therefore a signature based on the current time is always fresh when the request goes out.
   *
   * @param verb The HTTP method, `"GET"` or `"HEAD"`.
   * @param range The value of the `x-ms-range` header, such as `"bytes=0-15"`, or `std::nullopt` to
   * send no range.
   * @return The header lines, each formatted as `"<name>: <value>"`.
   */
  [[nodiscard]] std::vector<std::string> request_headers(
    std::string_view verb, std::optional<std::string_view> range) const;

 public:
  /**
   * @brief Create an Azure Blob endpoint that signs every request with the storage account key.
   *
   * If `account_key` is not given, the key comes from an environment variable. Tools name this
   * variable differently, and KvikIO accepts the names that these tools read:
   * - Azure CLI: `AZURE_STORAGE_KEY`
   * - Python package adlfs: `AZURE_STORAGE_ACCOUNT_KEY`
   * - Rust crate object_store: `AZURE_STORAGE_ACCOUNT_KEY` or `AZURE_STORAGE_ACCESS_KEY`
   *
   * If more than one of these variables is set, all must have the same value.
   *
   * @param url The URL of the blob, in one of the forms listed in `is_url_valid()`.
   * @param account_key The storage account key, in base64 as Azure shows it. If not given, the key
   * comes from one of the environment variables listed above.
   * @param account_name The storage account name. Used only for a short form of `url` that has no
   * account, such as `abfss://<container>/<blob>`. If `url` has an account, this parameter is
   * ignored and no error is raised. If not given, the value of the `AZURE_STORAGE_ACCOUNT_NAME`
   * (Rust crate object_store) or `AZURE_STORAGE_ACCOUNT` (Azure CLI) environment variable is used.
   * @exception std::invalid_argument If:
   *   - `url` is not valid for this endpoint.
   *   - `url` has no account, and no account name is given or set in an environment variable.
   *   - The environment variables for the account name are set to different values.
   *   - No account key is given or set in an environment variable.
   *   - The environment variables for the account key are set to different values.
   *   - The account key is empty or not valid base64.
   */
  explicit AzureBlobSharedKeyEndpoint(std::string url,
                                      std::optional<std::string> account_key  = std::nullopt,
                                      std::optional<std::string> account_name = std::nullopt);

  ~AzureBlobSharedKeyEndpoint() override = default;

  /**
   * @brief Set the URL of the blob on a curl handle.
   *
   * The signed headers are not set here. `get_file_size()` and `setup_range_request()` set them.
   *
   * @param curl The curl handle.
   */
  void setopt(CurlHandle& curl) override;

  /**
   * @brief Get the URL of the blob, in the form
   * `https://<account>.blob.core.windows.net/<container>/<blob>`.
   *
   * @return The URL.
   */
  std::string str() const override;

  /**
   * @brief Get the size of the blob from a signed HEAD request.
   *
   * @return The size of the blob in bytes.
   * @exception std::runtime_error if the HTTP status of the response is not 2xx (Successful).
   */
  std::size_t get_file_size() override;

  /**
   * @brief Set up a curl handle to read part of the blob, with the range in a signed `x-ms-range`
   * header.
   *
   * @param curl The curl handle.
   * @param file_offset The offset in the blob of the first byte to read.
   * @param size The number of bytes to read.
   * @exception std::invalid_argument if `size` is 0.
   */
  void setup_range_request(CurlHandle& curl, std::size_t file_offset, std::size_t size) override;

  /**
   * @brief Whether the given URL is valid for the Azure Blob endpoint with Shared Key.
   *
   * A valid URL has no query, no port and no `.` in the container name, and has one of these
   * forms:
   * - `https://<account>.blob.core.windows.net/<container>/<blob>`
   * - `https://<account>.dfs.core.windows.net/<container>/<blob>`, the Data Lake Storage URL.
   *   KvikIO converts it into the `blob` URL above and reads the file through the Blob Storage REST
   *   API.
   * - `abfss://<container>/<blob>`, also with the scheme `abfs`, `az`, `adl` or `azure`. The
   *   account comes from outside the URL. See the constructor.
   * - `abfss://<container>@<account>.dfs.core.windows.net/<blob>`, also with the scheme `abfs` or
   *   `az`, or with `blob` in place of `dfs`
   *
   * The last two forms, whose scheme is not `https`, are called short forms. Both `abfs` and
   * `abfss` are converted into HTTPS.
   *
   * These forms are currently not accepted:
   * - Other Azure clouds, such as `https://<account>.blob.core.chinacloudapi.cn/...`
   * - Custom domains
   * - The path-style URLs of the Azurite emulator, such as
   *   `http://127.0.0.1:10000/devstoreaccount1/<container>/<blob>`.
   * - A URL with a shared access signature (SAS) token as its query, such as
   *   `https://<account>.blob.core.windows.net/<container>/<blob>?<SAS token>`.
   *
   * @param url A URL.
   * @return Boolean answer.
   */
  static bool is_url_valid(std::string const& url) noexcept;
};

/**
 * @brief A remote endpoint for Azure Blob Storage that sends a Microsoft Entra ID access token with
 * every request.
 *
 * The token is an OAuth 2.0 bearer token. KvikIO sends it as given and never renews it. Therefore
 * the token must stay valid until the last read through this endpoint ends.
 */
class AzureBlobOAuthEndpoint : public RemoteEndpoint {
 private:
  // The URL in the form `https://<account>.blob.core.windows.net/<container>/<blob>`. The
  // constructor converts the other forms listed in `is_url_valid()` into this form.
  std::string _url;
  // The URL that is sent, with special characters in the path encoded.
  std::string _encoded_url;
  // The `Authorization` and `x-ms-version` headers, as the list that libcurl takes.
  detail::CurlHeaderList _headers;

 public:
  /**
   * @brief Create an Azure Blob endpoint that sends a Microsoft Entra ID access token with every
   * request.
   *
   * @param url The URL of the blob, in one of the forms listed in
   * `AzureBlobSharedKeyEndpoint::is_url_valid()`.
   * @param token The access token, issued for Azure Storage (`https://storage.azure.com/`). If not
   * given, the value of the `AZURE_STORAGE_TOKEN` environment variable is used. The Rust crate
   * object_store uses the same name.
   * @param account_name The storage account name. Used only for a short form of `url` that has no
   * account, as in `AzureBlobSharedKeyEndpoint`. If `url` has an account, this parameter is
   * ignored and no error is raised.
   * @exception std::invalid_argument If:
   *   - `url` is not valid for this endpoint.
   *   - `url` has no account, and no account name is given or set in an environment variable.
   *   - The environment variables for the account name are set to different values.
   *   - No token is given or set in `AZURE_STORAGE_TOKEN`.
   *   - The token is empty or contains a control character, such as a newline.
   */
  explicit AzureBlobOAuthEndpoint(std::string url,
                                  std::optional<std::string> token        = std::nullopt,
                                  std::optional<std::string> account_name = std::nullopt);

  ~AzureBlobOAuthEndpoint() override = default;

  /**
   * @brief Set the URL of the blob and the `Authorization` and `x-ms-version` headers on a curl
   * handle.
   *
   * @param curl The curl handle.
   */
  void setopt(CurlHandle& curl) override;

  /**
   * @brief Get the URL of the blob, in the form
   * `https://<account>.blob.core.windows.net/<container>/<blob>`.
   *
   * @return The URL.
   */
  std::string str() const override;

  /**
   * @brief Get the size of the blob from a HEAD request.
   *
   * @return The size of the blob in bytes.
   */
  std::size_t get_file_size() override;

  /**
   * @brief Set up a curl handle to read part of the blob, with the range in a `Range` header.
   *
   * @param curl The curl handle.
   * @param file_offset The offset in the blob of the first byte to read.
   * @param size The number of bytes to read.
   * @exception std::invalid_argument if `size` is 0.
   */
  void setup_range_request(CurlHandle& curl, std::size_t file_offset, std::size_t size) override;

  /**
   * @brief Whether the given URL is valid for the Azure Blob endpoint with OAuth.
   *
   * The same forms are accepted as by `AzureBlobSharedKeyEndpoint::is_url_valid()`.
   *
   * @param url A URL.
   * @return Boolean answer.
   */
  static bool is_url_valid(std::string const& url) noexcept;
};

}  // namespace kvikio
