# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import enum
import functools
from typing import Optional

from kvikio.cufile import IOFuture


class RemoteEndpointType(enum.Enum):
    """
    Types of remote file endpoints supported by KvikIO.

    This enum defines the different protocols and services that can be used
    to access remote files. It is used to specify or detect the type of
    remote endpoint when opening files.

    Attributes
    ----------
    AUTO : int
        Automatically detect the endpoint type from the URL. KvikIO will
        attempt to infer the appropriate protocol based on the URL format.
    S3 : int
        AWS S3 endpoint using credentials-based authentication. Requires
        AWS environment variables (such as AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY,
        AWS_DEFAULT_REGION) to be set.
    S3_PUBLIC : INT
        AWS S3 endpoint for publicly accessible objects. No credentials required as the
        objects have public read permissions enabled. Used for open datasets and public
        buckets.
    S3_PRESIGNED_URL : int
        AWS S3 endpoint using a presigned URL. No credentials required as
        authentication is embedded in the URL with time-limited access.
    WEBHDFS : int
        Apache Hadoop WebHDFS (Web-based Hadoop Distributed File System)
        endpoint for accessing files stored in HDFS over HTTP/HTTPS.
    HTTP : int
        Generic HTTP or HTTPS endpoint for accessing files from web servers.
        This is used for standard web resources that do not fit the other
        specific categories.
    AZURE_BLOB_SHARED_KEY : int
        Azure Blob Storage endpoint that signs every request with the storage
        account key, which Azure calls Shared Key. The key comes from the
        AZURE_STORAGE_ACCOUNT_KEY, AZURE_STORAGE_ACCESS_KEY or AZURE_STORAGE_KEY
        environment variable.
    AZURE_BLOB_OAUTH : int
        Azure Blob Storage endpoint that sends a Microsoft Entra ID access token,
        which is an OAuth 2.0 bearer token, with every request. The token comes
        from the AZURE_STORAGE_TOKEN environment variable.

    See Also
    --------
    RemoteFile.open : Factory method that uses this enum to specify endpoint types.
    """

    AUTO = 0
    S3 = 1
    S3_PUBLIC = 2
    S3_PRESIGNED_URL = 3
    WEBHDFS = 4
    HTTP = 5
    AZURE_BLOB_SHARED_KEY = 6
    AZURE_BLOB_OAUTH = 7

    @staticmethod
    def _map_to_internal(remote_endpoint_type: RemoteEndpointType):
        return _get_remote_module().RemoteEndpointType[remote_endpoint_type.name]


@functools.cache
def is_remote_file_available() -> bool:
    """Check if the remote module is available"""
    try:
        import kvikio._lib.remote_handle  # noqa: F401
    except ImportError:
        return False
    else:
        return True


@functools.cache
def _get_remote_module():
    """Get the remote module or raise an error"""
    if not is_remote_file_available():
        raise RuntimeError(
            "RemoteFile not available, please build KvikIO "
            "with libcurl (-DKvikIO_REMOTE_SUPPORT=ON)"
        )
    import kvikio._lib.remote_handle

    return kvikio._lib.remote_handle


def infer_remote_endpoint_type(url: str) -> RemoteEndpointType:
    """Infer endpoint type from URL using AUTO endpoint resolution rules."""
    result = _get_remote_module().infer_remote_endpoint_type(url)
    return RemoteEndpointType[result.name]


class RemoteFile:
    """File handle of a remote file."""

    def __init__(self, handle):
        """Create a remote file from a Cython handle.

        This constructor should not be called directly instead use a
        factory method like `RemoteFile.open_http()`

        Parameters
        ----------
        handle : kvikio._lib.remote_handle.RemoteFile
            The Cython handle
        """
        # Internal factory invariant, not an authorization check.
        assert isinstance(handle, _get_remote_module().RemoteFile)  # nosec B101
        self._handle = handle

    @classmethod
    def open_http(
        cls,
        url: str,
        nbytes: Optional[int] = None,
    ) -> RemoteFile:
        """Open a HTTP/HTTPS file.

        Parameters
        ----------
        url
            URL to the remote file.
        nbytes
            The size of the file. If None, KvikIO will ask the server
            for the file size.
        """
        return cls(_get_remote_module().RemoteFile.open_http(url, nbytes))

    @classmethod
    def open_s3(
        cls,
        bucket_name: str,
        object_name: str,
        nbytes: Optional[int] = None,
        aws_region_name: Optional[str] = None,
        aws_access_key_id: Optional[str] = None,
        aws_secret_access_key: Optional[str] = None,
        aws_endpoint_url: Optional[str] = None,
        aws_session_token: Optional[str] = None,
    ) -> RemoteFile:
        """Open a AWS S3 file from a bucket name and object name.

        This is the same as `RemoteFile.open_s3_url()` with the url
        "s3://<bucket_name>/<object_name>".

        AWS credentials can be provided as keyword arguments or through
        environment variables:

        - ``AWS_DEFAULT_REGION`` (or aws_region_name parameter)
        - ``AWS_ACCESS_KEY_ID`` (or aws_access_key_id parameter)
        - ``AWS_SECRET_ACCESS_KEY`` (or aws_secret_access_key parameter)
        - ``AWS_SESSION_TOKEN`` (or aws_session_token parameter, when using
          temporary credentials)

        Additionally, to overwrite the AWS endpoint, set `AWS_ENDPOINT_URL`
        (or aws_endpoint_url parameter).
        See <https://docs.aws.amazon.com/cli/v1/userguide/cli-configure-envvars.html>

        Parameters
        ----------
        bucket_name
            The bucket name of the file.
        object_name
            The object name of the file.
        nbytes
            The size of the file. If None, KvikIO will ask the server
            for the file size.
        aws_region_name
            The AWS region, such as "us-east-1", to use. If None, the value of the
            `AWS_DEFAULT_REGION` environment variable is used.
        aws_access_key_id
            The AWS access key to use. If None, the value of the
            `AWS_ACCESS_KEY_ID` environment variable is used.
        aws_secret_access_key
            The AWS secret access key to use. If None, the value of the
            `AWS_SECRET_ACCESS_KEY` environment variable is used.
        aws_endpoint_url
            Overwrite the endpoint url (including the protocol part) by using
            the scheme: "<aws_endpoint_url>/<bucket_name>/<object_name>". If None,
            the value of the `AWS_ENDPOINT_URL` environment variable is used. If
            this is also not set, the regular AWS url scheme is used:
            "https://<bucket_name>.s3.<region>.amazonaws.com/<object_name>".
        aws_session_token
            The AWS session token to use. If None, the value of the
            `AWS_SESSION_TOKEN` environment variable is used.

        Raises
        ------
        ValueError
            - If `object_name` is empty.
            - If neither `aws_region_name` nor `aws_endpoint_url` is given, and
              neither `AWS_DEFAULT_REGION` nor `AWS_ENDPOINT_URL` is set.
        """
        return cls.open_s3_url(
            f"s3://{bucket_name}/{object_name}",
            nbytes,
            aws_region_name,
            aws_access_key_id,
            aws_secret_access_key,
            aws_endpoint_url,
            aws_session_token,
        )

    @classmethod
    def open_s3_url(
        cls,
        url: str,
        nbytes: Optional[int] = None,
        aws_region_name: Optional[str] = None,
        aws_access_key_id: Optional[str] = None,
        aws_secret_access_key: Optional[str] = None,
        aws_endpoint_url: Optional[str] = None,
        aws_session_token: Optional[str] = None,
    ) -> RemoteFile:
        """Open a AWS S3 file from an URL.

        The `url` can take two forms:
          - A full http url such as "http://127.0.0.1/my/file" or
            "https://<bucket>.s3.<region>.amazonaws.com/<object>", or
          - A S3 url such as "s3://<bucket>/<object>" or "s3a://<bucket>/<object>".

        AWS credentials can be provided as keyword arguments or through
        environment variables:

        - ``AWS_DEFAULT_REGION`` (or aws_region_name parameter)
        - ``AWS_ACCESS_KEY_ID`` (or aws_access_key_id parameter)
        - ``AWS_SECRET_ACCESS_KEY`` (or aws_secret_access_key parameter)
        - ``AWS_SESSION_TOKEN`` (or aws_session_token parameter, when using
          temporary credentials)

        Additionally, if `url` is a S3 url, it is possible to overwrite the AWS endpoint
        by setting `AWS_ENDPOINT_URL` (or aws_endpoint_url parameter).
        See <https://docs.aws.amazon.com/cli/v1/userguide/cli-configure-envvars.html>

        Parameters
        ----------
        url
            Either a http url or a S3 url.
        nbytes
            The size of the file. If None, KvikIO will ask the server
            for the file size.
        aws_region_name
            The AWS region, such as "us-east-1", to use. If None, the value of the
            `AWS_DEFAULT_REGION` environment variable is used.
        aws_access_key_id
            The AWS access key to use. If None, the value of the
            `AWS_ACCESS_KEY_ID` environment variable is used.
        aws_secret_access_key
            The AWS secret access key to use. If None, the value of the
            `AWS_SECRET_ACCESS_KEY` environment variable is used.
        aws_endpoint_url
            Overwrite the endpoint url (including the protocol part) by using
            the scheme: "<aws_endpoint_url>/<bucket_name>/<object_name>". If None,
            the value of the `AWS_ENDPOINT_URL` environment variable is used. If
            this is also not set, the regular AWS url scheme is used:
            "https://<bucket_name>.s3.<region>.amazonaws.com/<object_name>".
        aws_session_token
            The AWS session token to use. If None, the value of the
            `AWS_SESSION_TOKEN` environment variable is used.
        """
        return cls(
            _get_remote_module().RemoteFile.open_s3_url(
                url,
                nbytes,
                aws_region_name,
                aws_access_key_id,
                aws_secret_access_key,
                aws_endpoint_url,
                aws_session_token,
            )
        )

    @classmethod
    def open_s3_public(
        cls,
        url: str,
        nbytes: Optional[int] = None,
        aws_region_name: Optional[str] = None,
        aws_endpoint_url: Optional[str] = None,
    ) -> RemoteFile:
        """Open a publicly accessible AWS S3 file.

        Parameters
        ----------
        url
            URL to the remote file, in any form that `RemoteFile.open_s3_url()`
            accepts.
        nbytes
            The size of the file. If None, KvikIO will ask the server
            for the file size.
        aws_region_name
            Used only if `url` is a S3 url. The AWS region, such as "us-east-1". If
            None, the value of the `AWS_DEFAULT_REGION` environment variable is used.
        aws_endpoint_url
            Used only if `url` is a S3 url. Overwrite the endpoint url (including the
            protocol part) by using the scheme:
            "<aws_endpoint_url>/<bucket_name>/<object_name>". If None, the value of
            the `AWS_ENDPOINT_URL` environment variable is used.
        """
        return cls(
            _get_remote_module().RemoteFile.open_s3_public(
                url, nbytes, aws_region_name, aws_endpoint_url
            )
        )

    @classmethod
    def open_s3_presigned_url(
        cls,
        presigned_url: str,
        nbytes: Optional[int] = None,
    ) -> RemoteFile:
        """Open a AWS S3 file from a presigned URL.

        Parameters
        ----------
        presigned_url
            Presigned URL to the remote file.
        nbytes
            The size of the file. If None, KvikIO will ask the server
            for the file size.
        """
        return cls(
            _get_remote_module().RemoteFile.open_s3_presigned_url(presigned_url, nbytes)
        )

    @classmethod
    def open_webhdfs(
        cls,
        url: str,
        nbytes: Optional[int] = None,
    ) -> RemoteFile:
        """Open a file on Apache Hadoop Distributed File System (HDFS) using WebHDFS.

        If KvikIO is run within a Docker, the argument ``--network host`` needs to be
        passed to the ``docker run`` command.

        Parameters
        ----------
        url
            URL to the remote file.
        nbytes
            The size of the file. If None, KvikIO will ask the server for the file
            size.
        """
        return cls(_get_remote_module().RemoteFile.open_webhdfs(url, nbytes))

    @classmethod
    def open(
        cls,
        url: str,
        remote_endpoint_type: RemoteEndpointType = RemoteEndpointType.AUTO,
        allow_list: Optional[list] = None,
        nbytes: Optional[int] = None,
    ) -> RemoteFile:
        """
        Create a remote file handle from a URL.

        This function creates a RemoteFile for reading data from various remote
        endpoints including AWS S3 buckets, S3 for public access, S3 presigned URLs,
        Azure Blob Storage, WebHDFS, and HTTP/HTTPS servers. The endpoint type can be
        automatically detected from the URL or explicitly specified.

        Parameters
        ----------
        url : str
            The URL of the remote file. Supported formats include:

            - S3 with credentials, and S3 for public access:

              - "s3://<bucket>/<object>" or "s3a://<bucket>/<object>"
              - "https://<bucket>.s3.<region>.amazonaws.com/<object>"
              - "https://s3.<region>.amazonaws.com/<bucket>/<object>"

              The two "https" forms are also accepted without ".<region>", and with
              "s3-<region>" in place of "s3.<region>".

            - S3 presigned URL: one of the "https" forms above, with a query that
              contains "X-Amz-Algorithm" and "X-Amz-Signature".
            - Azure Blob with Shared Key, and Azure Blob with OAuth. The URL has no
              query, no port and no "." in the container name:

              - "https://<account>.blob.core.windows.net/<container>/<blob>"
              - "https://<account>.dfs.core.windows.net/<container>/<blob>", the Data
                Lake Storage URL
              - "abfss://<container>@<account>.dfs.core.windows.net/<blob>", also with
                the scheme "abfs" or "az", or with "blob" in place of "dfs"
              - "abfss://<container>/<blob>", also with the scheme "abfs", "az", "adl"
                or "azure". The account name comes from the environment variable
                ``AZURE_STORAGE_ACCOUNT_NAME`` or ``AZURE_STORAGE_ACCOUNT``.

            - Azure Blob with a shared access signature (SAS) token:
              "https://<account>.blob.core.windows.net/<container>/<blob>?<SAS token>".
              KvikIO currently has no endpoint type for a SAS token. Use
              :class:`RemoteEndpointType.HTTP` or :class:`RemoteEndpointType.AUTO`.
              If :class:`RemoteEndpointType.HTTP` is in the allow list, AUTO mode
              picks it for this URL. The Azure Blob forms that do not start with
              "https://", such as "abfss://", are not accepted with a SAS token.
            - WebHDFS: "http://<host>:<port>/webhdfs/v1/<path>" or the same with
              "https"
            - HTTP/HTTPS: any other URL that starts with "http://" or "https://"
        remote_endpoint_type : RemoteEndpointType, optional
            The type of remote endpoint. Default is :class:`RemoteEndpointType.AUTO`
            which automatically detects the endpoint type from the URL. Can be
            explicitly set to :class:`RemoteEndpointType.S3`,
            :class:`RemoteEndpointType.S3_PUBLIC`,
            :class:`RemoteEndpointType.S3_PRESIGNED_URL`,
            :class:`RemoteEndpointType.AZURE_BLOB_SHARED_KEY`,
            :class:`RemoteEndpointType.AZURE_BLOB_OAUTH`,
            :class:`RemoteEndpointType.WEBHDFS`, or :class:`RemoteEndpointType.HTTP`
            to force a specific endpoint type.
        allow_list : list of RemoteEndpointType, optional
            List of allowed endpoint types. If provided:

            - If remote_endpoint_type is :class:`RemoteEndpointType.AUTO`, types are
              tried in the exact order specified until a match is found.
            - In explicit mode, the specified type must be in this list, otherwise an
              exception is thrown.

            If not provided, defaults to all supported types in this order:
            :class:`RemoteEndpointType.S3`,
            :class:`RemoteEndpointType.S3_PUBLIC`,
            :class:`RemoteEndpointType.S3_PRESIGNED_URL`,
            :class:`RemoteEndpointType.AZURE_BLOB_OAUTH`,
            :class:`RemoteEndpointType.AZURE_BLOB_SHARED_KEY`,
            :class:`RemoteEndpointType.WEBHDFS`, and :class:`RemoteEndpointType.HTTP`.
        nbytes : int, optional
            File size in bytes. If not provided, the function sends an additional
            request to the server to query the file size.

        Returns
        -------
        RemoteFile
            A RemoteFile object that can be used to read data from the remote file.

        Raises
        ------
        RuntimeError
            - If the URL is malformed or missing required components.
            - :class:`RemoteEndpointType.AUTO` mode is used and no endpoint type takes
              the URL. The message lists the error of each type that fits the URL.
            - The specified endpoint type is not in the `allow_list`.
            - The URL is invalid for the specified endpoint type.
            - Unable to connect to the remote server or determine file size
              (when nbytes not provided).

        Examples
        --------
        - Auto-detect endpoint type from URL:

          .. code-block::

             handle = RemoteFile.open(
                 "https://bucket.s3.amazonaws.com/object?X-Amz-Algorithm=AWS4-HMAC-SHA256"
                 "&X-Amz-Credential=...&X-Amz-Signature=..."
             )

        - Open S3 file with explicit endpoint type:

          .. code-block::

             handle = RemoteFile.open(
                 "https://my-bucket.s3.us-east-1.amazonaws.com/data.bin",
                 remote_endpoint_type=RemoteEndpointType.S3
             )

        - Restrict endpoint type candidates:

          .. code-block::

             handle = RemoteFile.open(
                 user_provided_url,
                 remote_endpoint_type=RemoteEndpointType.AUTO,
                 allow_list=[
                     RemoteEndpointType.HTTP,
                     RemoteEndpointType.S3_PRESIGNED_URL
                 ]
             )

        - Provide known file size to skip HEAD request:

          .. code-block::

             handle = RemoteFile.open(
                 "https://example.com/large-file.bin",
                 remote_endpoint_type=RemoteEndpointType.HTTP,
                 nbytes=1024 * 1024 * 100  # 100 MB
             )
        """
        # TODO: The docstring mentions that the account name of an Azure URL such as
        # "abfss://<container>/<blob>" comes from an environment variable. Update it
        # when storage_options is implemented which lets credentials be passed as
        # arguments.
        return cls(
            _get_remote_module().RemoteFile.open(
                url,
                RemoteEndpointType._map_to_internal(remote_endpoint_type),
                allow_list,
                nbytes,
            )
        )

    def close(self) -> None:
        """Close the file"""
        pass

    def __enter__(self) -> RemoteFile:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def __str__(self) -> str:
        return str(self._handle)

    def remote_endpoint_type(self) -> RemoteEndpointType:
        """Get the type of the remote file.

        Returns
        -------
        The type of the remote file.
        """
        return RemoteEndpointType[self._handle.remote_endpoint_type().name]

    def nbytes(self) -> int:
        """Get the file size.

        Note, this is very fast, no communication needed.

        Returns
        -------
        The number of bytes.
        """
        return self._handle.nbytes()

    def read(self, buf, size: Optional[int] = None, file_offset: int = 0) -> int:
        """Read from remote source into buffer (host or device memory) in parallel.

        Parameters
        ----------
        buf : buffer-like or array-like
            Device or host buffer to read into.
        size
            Size in bytes to read.
        file_offset
            Offset in the file to read from.

        Returns
        -------
        The size of bytes that were successfully read.
        """
        return self.pread(buf, size, file_offset).get()

    def pread(self, buf, size: Optional[int] = None, file_offset: int = 0) -> IOFuture:
        """Read from remote source into buffer (host or device memory) in parallel.

        Parameters
        ----------
        buf : buffer-like or array-like
            Device or host buffer to read into.
        size
            Size in bytes to read.
        file_offset
            Offset in the file to read from.

        Returns
        -------
        Future that on completion returns the size of bytes that were successfully
        read.
        """
        return IOFuture(self._handle.pread(buf, size, file_offset))
