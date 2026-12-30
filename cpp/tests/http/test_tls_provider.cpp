/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/**
 * @file test_tls_provider.cpp
 * @brief The OpenSSL provider's policy: `tls::config` -> SSL_CTX settings read back through
 * OpenSSL getters, rejected policies, the kernel-dependent automatic max version, and CA discovery
 * on a fake tree.
 */

#include <openssl/pem.h>
#include <openssl/ssl.h>
#include <openssl/x509.h>
#include <stdlib.h>

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <optional>
#include <string>
#include <system_error>
#include <vector>

#include <gtest/gtest.h>

#include "experimental/http/tls/kernel_version.hpp"
#include "experimental/http/tls/ktls.hpp"
#include "experimental/http/tls/openssl_internal.hpp"
#include "experimental/http/tls/tls.hpp"
#include "tls_test_pki.hpp"

using namespace kvikio::experimental::detail::tls;
namespace ossl = kvikio::experimental::detail::tls::openssl;
namespace pki  = kvikio::test::tls;
using source   = ossl::trust_choice::source;

namespace {

std::vector<std::string> cipher_names(SSL_CTX* c)
{
  std::vector<std::string> out;
  STACK_OF(SSL_CIPHER)* sk = SSL_CTX_get_ciphers(c);
  for (int i = 0; i < sk_SSL_CIPHER_num(sk); ++i) {
    out.emplace_back(SSL_CIPHER_get_name(sk_SSL_CIPHER_value(sk, i)));
  }
  return out;
}

bool contains(std::vector<std::string> const& v, std::string const& s)
{
  return std::find(v.begin(), v.end(), s) != v.end();
}

config no_verify()
{
  config c;
  c.verify = false;
  return c;
}

struct kernel_override {
  kernel_override(unsigned major, unsigned minor)
  {
    ktls::override_kernel_version_for_testing(major, minor);
  }
  ~kernel_override() { ktls::override_kernel_version_for_testing(0, 0); }
  kernel_override(kernel_override const&)            = delete;
  kernel_override& operator=(kernel_override const&) = delete;
};

/// RAII setenv/unsetenv restoring the previous value.
class scoped_env {
 public:
  scoped_env(char const* name, std::optional<std::string> value) : _name(name)
  {
    if (char const* old = std::getenv(name)) { _old = old; }
    if (value) {
      ::setenv(name, value->c_str(), 1);
    } else {
      ::unsetenv(name);
    }
  }
  ~scoped_env()
  {
    if (_old) {
      ::setenv(_name.c_str(), _old->c_str(), 1);
    } else {
      ::unsetenv(_name.c_str());
    }
  }
  scoped_env(scoped_env const&)            = delete;
  scoped_env& operator=(scoped_env const&) = delete;

 private:
  std::string _name;
  std::optional<std::string> _old;
};

/// The error a policy is rejected with.
std::error_code rejection(config const& cfg)
{
  try {
    (void)make_openssl_provider(cfg);
  } catch (std::system_error const& e) {
    return e.code();
  }
  return {};
}

/// A fake root with a nix-like OpenSSL's defaults: default file is the Debian path, default dir
/// is a store path that does not exist.
struct fake_tree {
  pki::temp_dir dir{"trust"};
  ossl::trust_probe probe;

  fake_tree()
  {
    probe.root              = dir.path().string();
    probe.default_cert_file = "/etc/ssl/certs/ca-certificates.crt";
    probe.default_cert_dir  = "/nix/store/xxxx-openssl-3.6.1/etc/ssl/certs";
  }
  /// Create root + rel holding @p n freshly generated CA certificates.
  std::string bundle(std::string const& rel, int n = 1) const
  {
    std::string pem;
    for (int i = 0; i < n; ++i) {
      pem += pki::make_pki().ca.cert_pem;
    }
    return dir.write(rel.substr(1), pem);
  }
  /// An OpenSSL hashed directory (one certificate, linked by its subject hash).
  std::string hashed_dir(std::string const& rel) const
  {
    std::string const cert = pki::make_pki().ca.cert_pem;
    std::string const f    = dir.write(rel.substr(1) + "/cert.pem", cert);
    BIO* b                 = BIO_new_mem_buf(cert.data(), static_cast<int>(cert.size()));
    X509* x                = PEM_read_bio_X509(b, nullptr, nullptr, nullptr);
    char name[32];
    std::snprintf(name, sizeof name, "%08lx.0", X509_subject_name_hash(x));
    X509_free(x);
    BIO_free(b);
    std::filesystem::path const d = std::filesystem::path(f).parent_path();
    std::filesystem::create_symlink("cert.pem", d / name);
    return d.string();
  }
};

}  // namespace

TEST(TlsProviderTest, DefaultsMapToSslCtxSettings)
{
  config cfg;
  cfg.ca_blob  = pki::default_pki().ca.cert_pem;  // verify on, explicit anchor
  auto const p = make_openssl_provider(cfg);
  ASSERT_NE(p, nullptr);
  SSL_CTX* c = ossl::native_context(*p);
  ASSERT_NE(c, nullptr);

  EXPECT_EQ(SSL_CTX_get_min_proto_version(c), TLS1_2_VERSION);
  if (ktls::probe().tls13_rekey) {
    EXPECT_EQ(p->max_version(), protocol_version::tls1_3);
    EXPECT_EQ(SSL_CTX_get_max_proto_version(c), TLS1_3_VERSION);
  }

  // AES-GCM only: TLS 1.3 suites and the four ECDHE AES-GCM TLS 1.2 ciphers.
  auto const names = cipher_names(c);
  EXPECT_TRUE(contains(names, "TLS_AES_128_GCM_SHA256"));
  EXPECT_TRUE(contains(names, "TLS_AES_256_GCM_SHA384"));
  EXPECT_FALSE(contains(names, "TLS_CHACHA20_POLY1305_SHA256"));
  EXPECT_TRUE(contains(names, "ECDHE-ECDSA-AES128-GCM-SHA256"));
  EXPECT_TRUE(contains(names, "ECDHE-RSA-AES128-GCM-SHA256"));
  EXPECT_TRUE(contains(names, "ECDHE-ECDSA-AES256-GCM-SHA384"));
  EXPECT_TRUE(contains(names, "ECDHE-RSA-AES256-GCM-SHA384"));
  EXPECT_EQ(names.size(), 6U);
  for (auto const& n : names) {
    EXPECT_NE(n.find("GCM"), std::string::npos);
  }

  // KvikIO installs kTLS itself: SSL_OP_ENABLE_KTLS stays off.
  std::uint64_t const opts = SSL_CTX_get_options(c);
  EXPECT_EQ(opts & SSL_OP_ENABLE_KTLS, 0U);
  EXPECT_NE(opts & SSL_OP_NO_RENEGOTIATION, 0U);
  EXPECT_NE(opts & SSL_OP_NO_COMPRESSION, 0U);
  EXPECT_EQ(opts & SSL_OP_NO_TICKET, 0U);
  EXPECT_NE(SSL_CTX_get_mode(c) & SSL_MODE_RELEASE_BUFFERS, 0);
  EXPECT_EQ(SSL_CTX_get_read_ahead(c), 0);
  EXPECT_EQ(SSL_CTX_get_verify_mode(c), SSL_VERIFY_PEER);
  EXPECT_EQ(SSL_CTX_get_session_cache_mode(c), SSL_SESS_CACHE_OFF);
  // kTLS (prefer) needs both TLS 1.3 secrets: the capture hook is installed; keylog_env stays off.
  EXPECT_NE(SSL_CTX_get_keylog_callback(c), nullptr);
  EXPECT_EQ(p->policy().fallback_rx, user_space_rx::record_layer);
  EXPECT_FALSE(p->policy().keylog_env);
  EXPECT_EQ(p->policy().ktls, ktls_mode::prefer);
  EXPECT_TRUE(p->policy().groups.empty());  // library default (PQ hybrid first on newer OpenSSL)
  EXPECT_NE(p->trust_source().find("ca_blob"), std::string_view::npos);
  EXPECT_EQ(ossl::trust_store_size(*p), 1U);
  EXPECT_EQ(p->name().rfind("OpenSSL 3.", 0), 0U);
}

TEST(TlsProviderTest, VerifyOffSkipsStoreAndCaParse)
{
  auto cfg = no_verify();
  cfg.ktls = ktls_mode::disable;
  auto p   = make_openssl_provider(cfg);
  EXPECT_EQ(SSL_CTX_get_verify_mode(ossl::native_context(*p)), SSL_VERIFY_NONE);
  EXPECT_EQ(p->trust_source(), "none (verify disabled)");
  EXPECT_EQ(ossl::trust_store_size(*p), 0U);
  EXPECT_EQ(p->max_version(), protocol_version::tls1_3);  // kTLS off: no kernel constraint
}

TEST(TlsProviderTest, SecretCaptureHookFollowsEnabledTiers)
{
  scoped_env no_keylog("SSLKEYLOGFILE", std::nullopt);
  auto cfg        = no_verify();
  cfg.ktls        = ktls_mode::disable;
  cfg.fallback_rx = user_space_rx::library;  // tier 1 only: no secret needed
  auto p1         = make_openssl_provider(cfg);
  cfg.fallback_rx = user_space_rx::record_layer;  // tier 2: the server secret
  auto p2         = make_openssl_provider(cfg);
  cfg.ktls        = ktls_mode::require;  // kTLS: both secrets
  auto p3         = make_openssl_provider(cfg);
  EXPECT_EQ(SSL_CTX_get_keylog_callback(ossl::native_context(*p1)), nullptr);
  EXPECT_NE(SSL_CTX_get_keylog_callback(ossl::native_context(*p2)), nullptr);
  EXPECT_NE(SSL_CTX_get_keylog_callback(ossl::native_context(*p3)), nullptr);
  auto const& o2 = dynamic_cast<ossl::openssl_provider const&>(*p2);
  auto const& o3 = dynamic_cast<ossl::openssl_provider const&>(*p3);
  EXPECT_TRUE(o2.capture_server());
  EXPECT_FALSE(o2.capture_client());
  EXPECT_TRUE(o3.capture_server());
  EXPECT_TRUE(o3.capture_client());
}

TEST(TlsProviderTest, SslKeylogFileHonouredOnlyWhenOptedIn)
{
  pki::temp_dir dir("keylog");
  scoped_env keylog("SSLKEYLOGFILE", (dir.path() / "keys.log").string());
  auto cfg        = no_verify();
  cfg.ktls        = ktls_mode::disable;
  cfg.fallback_rx = user_space_rx::library;
  cfg.keylog_env  = true;
  auto p          = make_openssl_provider(cfg);
  EXPECT_NE(SSL_CTX_get_keylog_callback(ossl::native_context(*p)), nullptr);
  cfg.keylog_env = false;
  auto p2        = make_openssl_provider(cfg);
  EXPECT_EQ(SSL_CTX_get_keylog_callback(ossl::native_context(*p2)), nullptr);
}

TEST(TlsProviderTest, SessionCacheOptInClientCacheNoInternalStore)
{
  auto cfg          = no_verify();
  cfg.session_cache = true;
  auto p            = make_openssl_provider(cfg);
  SSL_CTX* c        = ossl::native_context(*p);
  EXPECT_EQ(SSL_CTX_get_session_cache_mode(c),
            static_cast<long>(SSL_SESS_CACHE_CLIENT | SSL_SESS_CACHE_NO_INTERNAL));
  EXPECT_NE(SSL_CTX_sess_get_new_cb(c), nullptr);
}

TEST(TlsProviderTest, ExplicitVersionsAndGroups)
{
  auto cfg        = no_verify();
  cfg.min_version = version_bound::tls1_3;
  cfg.max_version = version_bound::tls1_3;
  cfg.groups      = "X25519:P-256";
  auto p          = make_openssl_provider(cfg);
  EXPECT_EQ(SSL_CTX_get_min_proto_version(ossl::native_context(*p)), TLS1_3_VERSION);
  EXPECT_EQ(SSL_CTX_get_max_proto_version(ossl::native_context(*p)), TLS1_3_VERSION);
  EXPECT_EQ(p->max_version(), protocol_version::tls1_3);
  cfg.min_version = version_bound::tls1_2;
  cfg.max_version = version_bound::tls1_2;
  auto p12        = make_openssl_provider(cfg);
  EXPECT_EQ(SSL_CTX_get_max_proto_version(ossl::native_context(*p12)), TLS1_2_VERSION);
  EXPECT_EQ(p12->max_version(), protocol_version::tls1_2);
}

TEST(TlsProviderTest, AlpnDisabledBuildsCleanly)
{
  auto cfg        = no_verify();
  cfg.alpn_http11 = false;
  EXPECT_NO_THROW((void)make_openssl_provider(cfg));
}

TEST(TlsProviderTest, InvalidPoliciesAreRejected)
{
  auto cfg         = no_verify();
  cfg.ciphersuites = "TLS_NOT_A_SUITE";
  EXPECT_EQ(rejection(cfg), make_error_code(errc::invalid_config));
  cfg             = no_verify();
  cfg.cipher_list = "NOT-A-CIPHER";
  EXPECT_EQ(rejection(cfg), make_error_code(errc::invalid_config));
  cfg        = no_verify();
  cfg.groups = "not-a-group";
  EXPECT_EQ(rejection(cfg), make_error_code(errc::invalid_config));
  cfg             = no_verify();
  cfg.min_version = version_bound::tls1_3;
  cfg.max_version = version_bound::tls1_2;
  EXPECT_EQ(rejection(cfg), make_error_code(errc::invalid_config));
  cfg                            = no_verify();
  cfg.session_cache              = true;
  cfg.session_cache_per_endpoint = 0;
  EXPECT_EQ(rejection(cfg), make_error_code(errc::invalid_config));
  cfg                  = no_verify();
  cfg.client_cert_file = "/nonexistent/cert.pem";
  EXPECT_EQ(rejection(cfg), make_error_code(errc::invalid_config));  // key missing
  cfg                  = no_verify();
  cfg.client_cert_file = "/nonexistent/cert.pem";
  cfg.client_key_file  = "/nonexistent/key.pem";
  EXPECT_EQ(rejection(cfg), make_error_code(errc::invalid_config));
  cfg         = config{};
  cfg.ca_file = "/nonexistent/ca.pem";
  EXPECT_EQ(rejection(cfg), make_error_code(errc::invalid_config));  // explicit CA not loadable
  cfg        = config{};
  cfg.ca_dir = "/nonexistent/ca_dir";
  EXPECT_EQ(rejection(cfg), make_error_code(errc::invalid_config));  // nonexistent explicit ca_dir
  cfg         = config{};
  cfg.ca_blob = "not a PEM";
  EXPECT_EQ(rejection(cfg), make_error_code(errc::invalid_config));
  // Explicit ca_dir pointing to a regular file or containing an empty/missing component is
  // rejected.
  auto const& k = pki::default_pki();
  pki::temp_dir d("client");
  std::string const reg_file = d.write("not_a_dir.pem", k.ca.cert_pem);
  cfg                        = config{};
  cfg.ca_dir                 = reg_file;
  EXPECT_EQ(rejection(cfg), make_error_code(errc::invalid_config));
  cfg        = config{};
  cfg.ca_dir = d.path().string() + ":/nonexistent/ca_dir";
  EXPECT_EQ(rejection(cfg), make_error_code(errc::invalid_config));
  cfg        = config{};
  cfg.ca_dir = d.path().string() + ":";
  EXPECT_EQ(rejection(cfg), make_error_code(errc::invalid_config));
  cfg        = config{};
  cfg.ca_dir = d.path().string();
  EXPECT_FALSE(rejection(cfg));
  // A client certificate that loads is accepted.
  cfg                  = no_verify();
  cfg.client_cert_file = d.write("c.pem", k.server.cert_pem);
  cfg.client_key_file  = d.write("k.pem", k.server.key_pem);
  EXPECT_FALSE(rejection(cfg));
}

TEST(TlsProviderTest, AutoMaxVersionFollowsKernel)
{
  using v = version_bound;
  config cfg;
  EXPECT_EQ(ossl::auto_max_version(cfg, {true, true}), v::tls1_3);   // >= 6.14
  EXPECT_EQ(ossl::auto_max_version(cfg, {true, false}), v::tls1_3);  // 6.0-6.13, allowed
  cfg.allow_tls13_without_rekey = false;
  EXPECT_EQ(ossl::auto_max_version(cfg, {true, false}), v::tls1_2);
  EXPECT_EQ(ossl::auto_max_version(cfg, {false, false}), v::tls1_2);  // < 6.0: no NO_PAD
  cfg.allow_tls13_without_rekey = true;
  EXPECT_EQ(ossl::auto_max_version(cfg, {false, false}), v::tls1_2);
  cfg.ktls = ktls_mode::disable;
  EXPECT_EQ(ossl::auto_max_version(cfg, {false, false}),
            v::tls1_3);  // user space: kernel irrelevant

  // Through the factory: the override drives max_version() and the SSL_CTX.
  {
    kernel_override k(5, 10);
    EXPECT_FALSE(ktls::probe().tls13);
    auto p = make_openssl_provider(no_verify());
    EXPECT_EQ(p->max_version(), protocol_version::tls1_2);
    EXPECT_EQ(SSL_CTX_get_max_proto_version(ossl::native_context(*p)), TLS1_2_VERSION);
  }
  {
    kernel_override k(6, 13);
    EXPECT_TRUE(ktls::probe().tls13);
    EXPECT_FALSE(ktls::probe().tls13_rekey);
    auto cfg13                      = no_verify();
    cfg13.allow_tls13_without_rekey = false;
    EXPECT_EQ(make_openssl_provider(cfg13)->max_version(), protocol_version::tls1_2);
    EXPECT_EQ(make_openssl_provider(no_verify())->max_version(), protocol_version::tls1_3);
  }
  {
    kernel_override k(6, 14);
    EXPECT_TRUE(ktls::probe().tls13_rekey);
    EXPECT_EQ(make_openssl_provider(no_verify())->max_version(), protocol_version::tls1_3);
  }
  auto explicit_cfg        = no_verify();
  explicit_cfg.max_version = v::tls1_2;
  EXPECT_EQ(make_openssl_provider(explicit_cfg)->max_version(), protocol_version::tls1_2);
}

TEST(TlsProviderTest, KernelReleaseStringParsing)
{
  using ktls::kernel_release;
  EXPECT_EQ(ktls::parse_kernel_release("7.0.0-38-generic"), (kernel_release{7, 0}));
  EXPECT_EQ(ktls::parse_kernel_release("6.14.2"), (kernel_release{6, 14}));
  EXPECT_EQ(ktls::parse_kernel_release("6.1.112-122.189.amzn2023.x86_64"), (kernel_release{6, 1}));
  EXPECT_EQ(ktls::parse_kernel_release("garbage"), (kernel_release{0, 0}));
  EXPECT_EQ(ktls::parse_kernel_release("6"), (kernel_release{0, 0}));
  EXPECT_GE(ktls::running_kernel().major, 5U);
  {
    kernel_override k(6, 2);
    EXPECT_EQ(ktls::running_kernel(), (kernel_release{6, 2}));
  }
  EXPECT_NE(ktls::running_kernel(), (kernel_release{6, 2}));
}

TEST(TlsProviderTest, TrustExplicitConfigWinsOverEnvAndSystem)
{
  fake_tree t;
  t.bundle("/etc/ssl/certs/ca-certificates.crt");
  t.probe.env_ssl_cert_file = t.bundle("/env/bundle.pem");
  config cfg;
  cfg.ca_file  = t.bundle("/explicit/ca.pem");
  auto const c = ossl::choose_trust_source(cfg, t.probe);
  EXPECT_EQ(c.from, source::explicit_config);
  EXPECT_EQ(c.file, cfg.ca_file);
  EXPECT_NE(c.description.find("ca_file="), std::string::npos);

  config blob;
  blob.ca_blob  = "PEM";
  auto const cb = ossl::choose_trust_source(blob, t.probe);
  EXPECT_EQ(cb.from, source::explicit_config);
  EXPECT_TRUE(cb.blob);
  EXPECT_TRUE(cb.file.empty());
}

TEST(TlsProviderTest, TrustEnvironmentOrderNixOverSslCertFileAndDir)
{
  fake_tree t;
  t.bundle("/etc/ssl/certs/ca-certificates.crt");
  t.probe.env_ssl_cert_file = t.bundle("/env/ssl_cert_file.pem");
  auto c                    = ossl::choose_trust_source(config{}, t.probe);
  EXPECT_EQ(c.from, source::environment);
  EXPECT_EQ(c.file, t.probe.env_ssl_cert_file);

  t.probe.env_nix_ssl_cert_file = t.bundle("/env/nix.pem");
  c                             = ossl::choose_trust_source(config{}, t.probe);
  EXPECT_EQ(c.from, source::environment);
  EXPECT_EQ(c.file, t.probe.env_nix_ssl_cert_file);
  EXPECT_NE(c.description.find("NIX_SSL_CERT_FILE"), std::string::npos);

  t.probe.env_ssl_cert_dir = "/nonexistent:" + t.hashed_dir("/env/certs");  // ':' list
  c                        = ossl::choose_trust_source(config{}, t.probe);
  EXPECT_EQ(c.dir, t.probe.env_ssl_cert_dir);
  EXPECT_NE(c.description.find("SSL_CERT_DIR"), std::string::npos);
}

TEST(TlsProviderTest, TrustEnvPointingNowhereFallsThroughToOpensslDefault)
{
  fake_tree t;
  std::string const def         = t.bundle("/etc/ssl/certs/ca-certificates.crt");
  t.probe.env_ssl_cert_file     = "/nonexistent/file.pem";
  t.probe.env_nix_ssl_cert_file = t.dir.write("empty.pem", "");  // empty files do not count
  auto const c                  = ossl::choose_trust_source(config{}, t.probe);
  EXPECT_EQ(c.from, source::openssl_default);
  EXPECT_EQ(c.file, def);
}

TEST(TlsProviderTest, TrustNixDefaultAbsentFallsBackToRhelBundle)
{
  fake_tree t;
  std::string const rhel = t.bundle("/etc/pki/tls/certs/ca-bundle.crt");
  auto const c           = ossl::choose_trust_source(config{}, t.probe);
  EXPECT_EQ(c.from, source::system_bundle);
  EXPECT_EQ(c.file, rhel);
}

TEST(TlsProviderTest, TrustDirectoriesRequireOpensslHashLinks)
{
  fake_tree t;
  t.dir.write("etc/ssl/certs/plain.pem", pki::make_pki().ca.cert_pem);  // no hash link
  auto c = ossl::choose_trust_source(config{}, t.probe);
  EXPECT_EQ(c.from, source::none);
  std::string const d = t.hashed_dir("/etc/pki/tls/certs");
  c                   = ossl::choose_trust_source(config{}, t.probe);
  EXPECT_EQ(c.from, source::system_bundle);
  EXPECT_EQ(c.dir, d);
}

TEST(TlsProviderTest, TrustNothingFoundFailsClosedVerifyOffNeedsNothing)
{
  fake_tree t;
  EXPECT_EQ(ossl::choose_trust_source(config{}, t.probe).from, source::none);
  try {
    (void)ossl::make_provider(config{}, t.probe);
    FAIL() << "a provider without trust anchors was built";
  } catch (std::system_error const& e) {
    EXPECT_EQ(e.code(), make_error_code(errc::verify_failed));
  }
  EXPECT_NE(ossl::make_provider(no_verify(), t.probe), nullptr);
}

TEST(TlsProviderTest, TrustChosenBundleLoadedIntoSingleStore)
{
  fake_tree t;
  t.bundle("/etc/ssl/cert.pem", 3);  // Alpine path, three certificates
  auto const p = ossl::make_provider(config{}, t.probe);
  EXPECT_NE(p->trust_source().find("system bundle"), std::string_view::npos);
  EXPECT_EQ(ossl::trust_store_size(*p), 3U);
  // CA file from the test PKI through ca_file.
  pki::ca_file const ca;
  config cfg;
  cfg.ca_file   = ca.path();
  auto const p2 = make_openssl_provider(cfg);
  EXPECT_EQ(ossl::trust_store_size(*p2), 1U);
}

TEST(TlsProviderTest, SessionCacheBucketsSingleUseAndLruEndpoints)
{
  ossl::session_cache sc(2);
  auto const a = sc.bucket("a.example", 443);
  auto const b = sc.bucket("b.example", 443);
  EXPECT_NE(a, ossl::session_cache::no_bucket);
  EXPECT_NE(b, ossl::session_cache::no_bucket);
  EXPECT_NE(a, b);
  EXPECT_EQ(sc.bucket("a.example", 443), a);
  EXPECT_NE(sc.bucket("a.example", 8443), a);
  EXPECT_EQ(sc.bucket(std::string(300, 'x'), 443), ossl::session_cache::no_bucket);
  EXPECT_EQ(sc.take(a), nullptr);
  sc.put(a, nullptr);
  EXPECT_EQ(sc.count(a), 0U);
  sc.drop(a);
  EXPECT_EQ(sc.count(ossl::session_cache::no_bucket), 0U);
  for (unsigned i = 0; i < ossl::session_cache::max_endpoints + 3; ++i) {
    // evicts LRU entries, never fails
    EXPECT_NE(sc.bucket("host" + std::to_string(i), 1), ossl::session_cache::no_bucket);
  }
}

TEST(TlsProviderTest, SessionCacheEvictedHandleCannotReachReplacement)
{
  ossl::session_cache c(2);
  auto const old = c.bucket("old.example", 443);
  ASSERT_NE(old, ossl::session_cache::no_bucket);
  // Fill every other slot without touching "old", so it stays the least recently used.
  for (unsigned i = 1; i < ossl::session_cache::max_endpoints; ++i) {
    ASSERT_NE(c.bucket("host" + std::to_string(i) + ".example", 443),
              ossl::session_cache::no_bucket);
  }
  auto const repl = c.bucket("new.example", 443);  // evicts "old" (the LRU)
  ASSERT_NE(repl, ossl::session_cache::no_bucket);
  EXPECT_NE(repl, old);  // same slot, new generation
  auto tls13 = [] {
    SSL_SESSION* s = SSL_SESSION_new();
    EXPECT_NE(s, nullptr);
    if (s != nullptr) { EXPECT_EQ(SSL_SESSION_set_protocol_version(s, TLS1_3_VERSION), 1); }
    return s;
  };
  c.put(repl, tls13());
  ASSERT_EQ(c.count(repl), 1U);
  c.put(old, tls13());  // a ticket of the evicted endpoint: freed, not stored
  EXPECT_EQ(c.count(repl), 1U);
  EXPECT_EQ(c.count(old), 0U);
  c.drop(old);  // a verify failure on the evicted endpoint must not wipe the replacement
  EXPECT_EQ(c.count(repl), 1U);
  EXPECT_EQ(c.take(old), nullptr);
  auto const again = c.bucket("old.example", 443);  // re-claimed under a new generation
  EXPECT_NE(again, ossl::session_cache::no_bucket);
  EXPECT_NE(again, old);
}
