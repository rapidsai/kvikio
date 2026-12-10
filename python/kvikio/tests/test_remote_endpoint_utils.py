# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

import kvikio

pytestmark = pytest.mark.skipif(
    not kvikio.is_remote_file_available(),
    reason=(
        "RemoteFile not available, please build KvikIO "
        "with libcurl (-DKvikIO_REMOTE_SUPPORT=ON)"
    ),
)


@pytest.fixture(autouse=True)
def no_aws_or_azure_env_vars(monkeypatch):
    """Start every test with none of the AWS and Azure environment variables set.

    A test then sets only the variables it is about. Without this, a variable
    that is already set on the machine that runs the tests could change a result.
    """
    for name in (
        "AWS_DEFAULT_REGION",
        "AWS_ACCESS_KEY_ID",
        "AWS_SECRET_ACCESS_KEY",
        "AWS_SESSION_TOKEN",
        "AWS_ENDPOINT_URL",
        "AZURE_STORAGE_TOKEN",
        "AZURE_STORAGE_ACCOUNT_KEY",
        "AZURE_STORAGE_ACCESS_KEY",
        "AZURE_STORAGE_KEY",
        "AZURE_STORAGE_ACCOUNT_NAME",
        "AZURE_STORAGE_ACCOUNT",
    ):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def aws_env(monkeypatch):
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "test-access-key")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test-secret-key")


def test_infer_remote_endpoint_type(aws_env):
    assert (
        kvikio.infer_remote_endpoint_type("s3://bucket-name/object-key-name")
        == kvikio.RemoteEndpointType.S3
    )
    assert (
        kvikio.infer_remote_endpoint_type("https://host:1234/webhdfs/v1/data.bin")
        == kvikio.RemoteEndpointType.WEBHDFS
    )
    assert (
        kvikio.infer_remote_endpoint_type("https://example.com/path/file.bin")
        == kvikio.RemoteEndpointType.HTTP
    )
    assert (
        kvikio.infer_remote_endpoint_type(
            "https://bucket-name.s3.region-code.amazonaws.com/"
            "object-key-name?X-Amz-Algorithm=AWS4-HMAC-SHA256&X-Amz-Signature=sig&"
            "X-Amz-Credential=cred&X-Amz-SignedHeaders=host"
        )
        == kvikio.RemoteEndpointType.S3_PRESIGNED_URL
    )


def test_infer_remote_endpoint_type_azure(monkeypatch):
    url = "https://myaccount.blob.core.windows.net/mycontainer/myblob"

    # A made-up account key. No request is sent. Therefore any valid base64 text
    # works.
    monkeypatch.setenv("AZURE_STORAGE_ACCOUNT_KEY", "Zm9v")
    assert (
        kvikio.infer_remote_endpoint_type(url)
        == kvikio.RemoteEndpointType.AZURE_BLOB_SHARED_KEY
    )

    # With a token set as well, OAuth is tried before Shared Key.
    monkeypatch.setenv("AZURE_STORAGE_TOKEN", "made-up-token")
    assert (
        kvikio.infer_remote_endpoint_type(url)
        == kvikio.RemoteEndpointType.AZURE_BLOB_OAUTH
    )


def test_infer_remote_endpoint_type_invalid_url():
    with pytest.raises(RuntimeError, match="Bad scheme"):
        kvikio.infer_remote_endpoint_type("example.com/path")

    with pytest.raises(RuntimeError, match="Unsupported endpoint URL"):
        kvikio.infer_remote_endpoint_type("unsupported://example.com/path")


def test_infer_remote_endpoint_type_throws_for_s3_url_without_region():
    with pytest.raises(ValueError, match="must provide `aws_region`"):
        kvikio.infer_remote_endpoint_type("s3://bucket-name/object-key-name")


def test_infer_remote_endpoint_type_returns_s3_public_without_credentials(monkeypatch):
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")
    url = "s3://bucket-name/object-key-name"
    assert kvikio.infer_remote_endpoint_type(url) == kvikio.RemoteEndpointType.S3_PUBLIC

    # The file size 1 is given. Therefore `RemoteFile.open()` does not send a request
    # for the file size.
    expected_url = "https://bucket-name.s3.us-east-1.amazonaws.com/object-key-name"
    with kvikio.RemoteFile.open(
        url, kvikio.RemoteEndpointType.S3_PUBLIC, nbytes=1
    ) as f:
        # TODO: `RemoteFile` has no method that returns the URL. Therefore the
        # URL is checked through the hacky `str(f)`.
        assert str(f) == f'<RemoteFile "{expected_url}">'


def test_open_s3_public_with_endpoint_url_and_region(monkeypatch):
    # Without the arguments below, this environment variable would give the URL
    # "https://bucket-name.s3.us-east-1.amazonaws.com/object-key-name".
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")
    url = "s3://bucket-name/object-key-name"
    expected_url = "http://127.0.0.1:9000/bucket-name/object-key-name"
    with kvikio.RemoteFile.open_s3_public(
        url, nbytes=1, aws_endpoint_url="http://127.0.0.1:9000"
    ) as f:
        assert str(f) == f'<RemoteFile "{expected_url}">'

    expected_url = "https://bucket-name.s3.us-west-2.amazonaws.com/object-key-name"
    with kvikio.RemoteFile.open_s3_public(
        url, nbytes=1, aws_region_name="us-west-2"
    ) as f:
        assert str(f) == f'<RemoteFile "{expected_url}">'
