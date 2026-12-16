/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <optional>
#include <stdexcept>
#include <string>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <kvikio/azure.hpp>
#include <kvikio/remote_handle.hpp>

#include "utils/env.hpp"

using kvikio::AzureBlobOAuthEndpoint;
using kvikio::AzureBlobSharedKeyEndpoint;
using kvikio::RemoteEndpointType;
using kvikio::RemoteHandle;
using ::testing::AllOf;
using ::testing::HasSubstr;
using ::testing::Not;
using ::testing::ThrowsMessage;

namespace {

std::string const blob_url{"https://myaccount.blob.core.windows.net/mycontainer/myblob"};

// A made-up account key. These tests send no request. Therefore any valid base64 text works.
std::string const account_key{"Zm9v"};

// A made-up access token. These tests send no request. Therefore any non-empty text works.
std::string const access_token{"made-up-token"};

}  // namespace

class AzureTest : public testing::Test {
 private:
  kvikio::test::EnvVarContext _no_azure_env_vars{{"AZURE_STORAGE_TOKEN", std::nullopt},
                                                 {"AZURE_STORAGE_ACCOUNT_KEY", std::nullopt},
                                                 {"AZURE_STORAGE_ACCESS_KEY", std::nullopt},
                                                 {"AZURE_STORAGE_KEY", std::nullopt},
                                                 {"AZURE_STORAGE_ACCOUNT_NAME", std::nullopt},
                                                 {"AZURE_STORAGE_ACCOUNT", std::nullopt}};
};

TEST_F(AzureTest, shared_key_is_url_valid_accepts_blob_urls)
{
  for (auto const& url : {
         blob_url,
         // A blob name can contain `/`.
         std::string{"https://myaccount.blob.core.windows.net/mycontainer/mydir/myblob"},
       }) {
    EXPECT_TRUE(AzureBlobSharedKeyEndpoint::is_url_valid(url)) << url;
  }
}

TEST_F(AzureTest, shared_key_is_url_valid_rejects_other_urls)
{
  for (auto const& url : {
         // The scheme is not `https`.
         std::string{"http://myaccount.blob.core.windows.net/mycontainer/myblob"},
         // The URL has a query.
         std::string{"https://myaccount.blob.core.windows.net/mycontainer/myblob?comp=list"},
         // The host is not `<account>.blob.core.windows.net`.
         std::string{"https://example.com/mycontainer/myblob"},
         // The account name has fewer than 3 characters.
         std::string{"https://ab.blob.core.windows.net/mycontainer/myblob"},
         // The account name has a character other than a lowercase letter or a digit.
         std::string{"https://my-account.blob.core.windows.net/mycontainer/myblob"},
         // The path has no blob name.
         std::string{"https://myaccount.blob.core.windows.net/mycontainer"},
         std::string{"https://myaccount.blob.core.windows.net/mycontainer/"},
       }) {
    EXPECT_FALSE(AzureBlobSharedKeyEndpoint::is_url_valid(url)) << url;
  }
}

TEST_F(AzureTest, shared_key_constructor_rejects_invalid_arguments)
{
  // The URL has no blob name.
  EXPECT_THROW(
    AzureBlobSharedKeyEndpoint("https://myaccount.blob.core.windows.net/mycontainer", account_key),
    std::invalid_argument);
  // The account key is empty.
  EXPECT_THROW(AzureBlobSharedKeyEndpoint(blob_url, ""), std::invalid_argument);
  // The account key is not valid base64.
  EXPECT_THROW(AzureBlobSharedKeyEndpoint(blob_url, "Zm9vYmF"), std::invalid_argument);
}

TEST_F(AzureTest, shared_key_constructor_rejects_different_keys_in_env_vars)
{
  std::string const other_account_key{"QUJD"};
  kvikio::test::EnvVarContext env_var_ctx{{"AZURE_STORAGE_ACCOUNT_KEY", account_key},
                                          {"AZURE_STORAGE_ACCESS_KEY", account_key},
                                          {"AZURE_STORAGE_KEY", other_account_key}};

  // The error message names the environment variables but must not show either key.
  EXPECT_THAT([] { AzureBlobSharedKeyEndpoint{blob_url}; },
              ThrowsMessage<std::invalid_argument>(AllOf(HasSubstr("with a different value"),
                                                         Not(HasSubstr(account_key)),
                                                         Not(HasSubstr(other_account_key)))));
}

TEST_F(AzureTest, open_with_shared_key_type)
{
  // `RemoteHandle::open()` creates the endpoint without an account key. Therefore the endpoint
  // reads the key from the environment.
  kvikio::test::EnvVarContext env_var_ctx{{"AZURE_STORAGE_ACCOUNT_KEY", account_key}};

  // The file size, 1, is given. Therefore `RemoteHandle::open()` does not ask the server for it.
  auto const handle =
    RemoteHandle::open(blob_url, RemoteEndpointType::AZURE_BLOB_SHARED_KEY, std::nullopt, 1);
  EXPECT_EQ(handle.remote_endpoint_type(), RemoteEndpointType::AZURE_BLOB_SHARED_KEY);
}

TEST_F(AzureTest, oauth_constructor_rejects_invalid_arguments)
{
  // The URL has no blob name.
  EXPECT_THROW(
    AzureBlobOAuthEndpoint("https://myaccount.blob.core.windows.net/mycontainer", access_token),
    std::invalid_argument);
  // The token is empty.
  EXPECT_THROW(AzureBlobOAuthEndpoint(blob_url, ""), std::invalid_argument);
  // The token ends with a newline.
  EXPECT_THROW(AzureBlobOAuthEndpoint(blob_url, access_token + "\n"), std::invalid_argument);
}

TEST_F(AzureTest, oauth_token_argument_wins_over_env_var)
{
  kvikio::test::EnvVarContext env_var_ctx{{"AZURE_STORAGE_TOKEN", ""}};
  EXPECT_NO_THROW(AzureBlobOAuthEndpoint(blob_url, access_token));
}

TEST_F(AzureTest, oauth_constructor_rejects_missing_token)
{
  EXPECT_THAT([] { AzureBlobOAuthEndpoint{blob_url}; },
              ThrowsMessage<std::invalid_argument>(HasSubstr("must provide `token`")));
}

TEST_F(AzureTest, open_with_oauth_type)
{
  // `RemoteHandle::open()` creates the endpoint without a token. Therefore the endpoint reads the
  // token from the environment.
  kvikio::test::EnvVarContext env_var_ctx{{"AZURE_STORAGE_TOKEN", access_token}};

  // The file size, 1, is given. Therefore `RemoteHandle::open()` does not ask the server for it.
  auto const handle =
    RemoteHandle::open(blob_url, RemoteEndpointType::AZURE_BLOB_OAUTH, std::nullopt, 1);
  EXPECT_EQ(handle.remote_endpoint_type(), RemoteEndpointType::AZURE_BLOB_OAUTH);
}

TEST_F(AzureTest, other_url_forms_become_https_blob_urls)
{
  std::string const account_name{"myaccount"};
  for (auto const& url : {std::string{"az://mycontainer/myblob"},
                          std::string{"adl://mycontainer/myblob"},
                          std::string{"azure://mycontainer/myblob"},
                          std::string{"abfs://mycontainer/myblob"},
                          std::string{"abfss://mycontainer/myblob"}}) {
    EXPECT_EQ(AzureBlobOAuthEndpoint(url, access_token, account_name).str(), blob_url) << url;
  }

  // These URLs have an account. Therefore the account name "otheraccount" is ignored.
  for (auto const& url : {
         blob_url,
         std::string{"https://myaccount.dfs.core.windows.net/mycontainer/myblob"},
         std::string{"abfss://mycontainer@myaccount.dfs.core.windows.net/myblob"},
         std::string{"abfs://mycontainer@myaccount.blob.core.windows.net/myblob"},
       }) {
    EXPECT_EQ(AzureBlobOAuthEndpoint(url, access_token, "otheraccount").str(), blob_url) << url;
  }

  std::string const short_url{"az://mycontainer/myblob"};
  EXPECT_EQ(AzureBlobSharedKeyEndpoint(short_url, account_key, account_name).str(), blob_url);
  EXPECT_TRUE(AzureBlobSharedKeyEndpoint::is_url_valid(short_url));
  EXPECT_TRUE(AzureBlobOAuthEndpoint::is_url_valid(short_url));

  for (auto const& url : {
         // The path has no blob name.
         std::string{"az://mycontainer"},
         std::string{"az://mycontainer/"},
         // The URL has a query.
         std::string{"az://mycontainer/myblob?comp=list"},
         // The account name has a character other than a lowercase letter or a digit.
         std::string{"abfss://mycontainer@my-account.dfs.core.windows.net/myblob"},
       }) {
    EXPECT_FALSE(AzureBlobOAuthEndpoint::is_url_valid(url)) << url;
  }
}

TEST_F(AzureTest, account_name_comes_from_argument_then_env_vars)
{
  std::string const short_url{"az://mycontainer/myblob"};
  std::string const env_blob_url{"https://envaccount.blob.core.windows.net/mycontainer/myblob"};

  // Without the argument and both environment variables, the constructor throws.
  EXPECT_THAT([&] { AzureBlobOAuthEndpoint(short_url, access_token); },
              ThrowsMessage<std::invalid_argument>(HasSubstr("must provide `account_name`")));

  {
    kvikio::test::EnvVarContext env_var_ctx{{"AZURE_STORAGE_ACCOUNT_NAME", "envaccount"}};
    // The argument wins over the environment variable.
    EXPECT_EQ(AzureBlobOAuthEndpoint(short_url, access_token, "myaccount").str(), blob_url);
    // Without the argument, the environment variable gives the account.
    EXPECT_EQ(AzureBlobOAuthEndpoint(short_url, access_token).str(), env_blob_url);
  }

  {
    kvikio::test::EnvVarContext env_var_ctx{{"AZURE_STORAGE_ACCOUNT", "envaccount"}};
    EXPECT_EQ(AzureBlobOAuthEndpoint(short_url, access_token).str(), env_blob_url);
  }
}

TEST_F(AzureTest, constructor_rejects_different_account_names_in_env_vars)
{
  kvikio::test::EnvVarContext env_var_ctx{{"AZURE_STORAGE_ACCOUNT_NAME", "myaccount"},
                                          {"AZURE_STORAGE_ACCOUNT", "otheraccount"}};
  EXPECT_THAT([] { AzureBlobOAuthEndpoint("az://mycontainer/myblob", access_token); },
              ThrowsMessage<std::invalid_argument>(HasSubstr("with a different value")));
}

TEST_F(AzureTest, auto_mode_picks_oauth_when_token_and_account_key_are_set)
{
  kvikio::test::EnvVarContext env_var_ctx{{"AZURE_STORAGE_TOKEN", access_token},
                                          {"AZURE_STORAGE_ACCOUNT_KEY", account_key}};
  EXPECT_EQ(kvikio::infer_remote_endpoint_type(blob_url), RemoteEndpointType::AZURE_BLOB_OAUTH);
}

TEST_F(AzureTest, auto_mode_picks_shared_key_when_only_account_key_is_set)
{
  kvikio::test::EnvVarContext env_var_ctx{{"AZURE_STORAGE_ACCOUNT_KEY", account_key}};
  EXPECT_EQ(kvikio::infer_remote_endpoint_type(blob_url),
            RemoteEndpointType::AZURE_BLOB_SHARED_KEY);
}

TEST_F(AzureTest, auto_mode_picks_http_when_no_credential_is_set)
{
  EXPECT_EQ(kvikio::infer_remote_endpoint_type(blob_url), RemoteEndpointType::HTTP);
}
