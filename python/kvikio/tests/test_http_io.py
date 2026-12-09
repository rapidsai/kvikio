# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0


import ctypes
import http
import io
import re
import time
from http.server import SimpleHTTPRequestHandler
from typing import Literal

import numpy as np
import pytest
import utils
from RangeHTTPServer import RangeRequestHandler, parse_byte_range

import kvikio
import kvikio.defaults
from kvikio.utils import LocalHttpServer

pytestmark = pytest.mark.skipif(
    not kvikio.is_remote_file_available(),
    reason=(
        "RemoteFile not available, please build KvikIO "
        "with libcurl (-DKvikIO_REMOTE_SUPPORT=ON)"
    ),
)


class RequestCounter:
    # ThreadedHTTPServer creates a new handler per request.
    # This lets us share some state between requests.
    def __init__(self):
        self.error_count = 0
        self.delay_count = 0
        self.stall_count = 0


# Each handler type intentionally shares its default counter across requests.
_DEFAULT_ERROR_COUNTER = RequestCounter()
_DEFAULT_STALL_COUNTER = RequestCounter()


class HTTP503Handler(SimpleHTTPRequestHandler):
    """
    An HTTP handler that initially responds with a 503 before responding normally.

    Parameters
    ----------
    request_counter : RequestCounter
        A class with a mutable values to track the number of 503 errors and delayed
        responses that have been returned.
    max_error_count : int
        The number of times to respond with a 503 before responding normally.
    delay_duration : int
        The duration, in seconds, to sleep before responding to a GET request
        when this handler has handled fewer than `max_delay_count` requests.
    max_delay_count : int
        The maximum number of requests to delay for `delay_duration`.
    """

    def __init__(
        self,
        *args,
        directory=None,
        request_counter: RequestCounter = _DEFAULT_ERROR_COUNTER,
        max_error_count: int = 1,
        delay_duration: int = 0,
        max_delay_count: int = 1,
        **kwargs,
    ):
        self.max_error_count = max_error_count
        self.request_counter = request_counter
        self.delay_duration = delay_duration
        self.max_delay_count = max_delay_count
        super().__init__(*args, directory=directory, **kwargs)

    def _do_with_error_count(self, method: Literal["GET", "HEAD"]) -> None:
        if self.request_counter.error_count < self.max_error_count:
            self.request_counter.error_count += 1
            self.send_error(http.HTTPStatus.SERVICE_UNAVAILABLE)
            self.send_header("CurrentErrorCount", str(self.request_counter.error_count))
            self.send_header("MaxErrorCount", str(self.max_error_count))
            return None
        else:
            if method == "GET":
                if (
                    self.delay_duration > 0
                    and self.request_counter.delay_count < self.max_delay_count
                ):
                    self.request_counter.delay_count += 1
                    time.sleep(self.delay_duration)
                return super().do_GET()
            else:
                return super().do_HEAD()

    def do_GET(self) -> None:
        return self._do_with_error_count("GET")

    def do_HEAD(self) -> None:
        return self._do_with_error_count("HEAD")


class PartialBodyHandler(SimpleHTTPRequestHandler):
    """
    An HTTP handler that delivers part of the body and then stalls or ends the
    response.

    - With a stall of non-zero time, the client times out with bytes already written
    into its destination buffer.
    - With a stall of zero, the server closes the connection and the client receives a
    truncated body.

    In both cases, the client then performs retries on the whole byte range. Only GET
    requests are affected.

    Parameters
    ----------
    request_counter : RequestCounter
        A class with mutable values to track how many responses have been stalled.
    max_stall_count : int
        The number of GET requests to stall before responding normally.
    stall_duration : int
        The duration, in seconds, to sleep after sending half the body. Must exceed the
        client's ``http_timeout``, or be 0 to truncate the body.
    """

    def __init__(
        self,
        *args,
        directory=None,
        request_counter: RequestCounter = _DEFAULT_STALL_COUNTER,
        max_stall_count: int = 1,
        stall_duration: int = 5,
        **kwargs,
    ):
        self.request_counter = request_counter
        self.max_stall_count = max_stall_count
        self.stall_duration = stall_duration
        super().__init__(*args, directory=directory, **kwargs)

    def copyfile(self, source, outputfile) -> None:
        # The base class's `copyfile` copies data from `source` to `outputfile`.
        # See: https://github.com/python/cpython/blob/3.15/Lib/http/server.py
        # This method changes the server's `do_GET` behavior such that the client only
        # receives half of the data for the first request, and then the full data for
        # the subsequent retries.
        if self.request_counter.stall_count >= self.max_stall_count:
            return super().copyfile(source, outputfile)

        self.request_counter.stall_count += 1
        data = source.read()
        # Send half of the data and then deliberately stall. If the stall duration is
        # zero, the server closes the connection.
        outputfile.write(data[: len(data) // 2])
        outputfile.flush()
        time.sleep(self.stall_duration)


class RedirectHandler(RangeRequestHandler):
    """
    An HTTP handler that redirects a request for the URL path `/redirect/<path>` to
    `/<path>` on the same server, with a 302 (found). This handler's 302 has a short
    text body. A client that does not follow the redirect receives this text instead of
    the file data.
    """

    def send_head(self):
        prefix = "/redirect"
        if not self.path.startswith(prefix + "/"):
            return super().send_head()
        body = b"Found. Redirecting to " + self.path[len(prefix) :].encode()
        # This branch skips `RangeRequestHandler.send_head()`, which sets `self.range`.
        # `None` makes the inherited `copyfile()` send the whole redirect body.
        self.range = None
        self.send_response(http.HTTPStatus.FOUND)
        self.send_header("Location", self.path[len(prefix) :])
        self.send_header("Content-Type", "text/plain")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        return io.BytesIO(body)


class ShortBodyHandler(RangeRequestHandler):
    """
    An HTTP handler that responds to a range request with only the first half of the
    range.
    """

    def send_head(self):
        if "Range" in self.headers:
            first, last = parse_byte_range(self.headers["Range"])
            half_last = first + (last - first + 1) // 2 - 1
            del self.headers["Range"]
            self.headers["Range"] = f"bytes={first}-{half_last}"
        return super().send_head()


@pytest.fixture
def http_server(request, tmpdir):
    """Fixture to set up http server in separate process"""
    range_support = True
    if hasattr(request, "param"):
        range_support = request.param.get("range_support", True)

    with LocalHttpServer(tmpdir, range_support, max_lifetime=60) as server:
        yield server.url


@pytest.mark.parametrize(
    "backend",
    [kvikio.RemoteIOBackend.MULTI_POLL, kvikio.RemoteIOBackend.EASY_THREADPOOL],
)
def test_physical_observations_account_for_every_byte(http_server, tmpdir, backend):
    """A remote read is one call and several requests, on either backend."""
    a = np.arange(1_000_000)
    a.tofile(tmpdir / "a")

    logical = kvikio.SummaryMonitor(kvikio.ObservationKind.LOGICAL)
    physical = kvikio.SummaryMonitor(kvikio.ObservationKind.PHYSICAL)
    with kvikio.defaults.set(
        {"remote_io_backend": backend, "task_size": a.nbytes // 4, "num_threads": 4}
    ):
        with kvikio.RemoteFile.open_http(f"{http_server}/a") as f:
            b = np.empty_like(a)
            assert f.read(b) == a.nbytes
    logical_summary = logical.get()
    physical_summary = physical.get()
    logical.stop()
    physical.stop()

    assert logical_summary.num_ops == 1
    assert physical_summary.num_ops == 4, "one observation per range request"
    assert physical_summary.bytes_transferred == logical_summary.bytes_transferred
    assert physical_summary.num_errors == 0

    assert physical_summary.by_backend["REMOTE_HTTP"]["bytes_transferred"] == a.nbytes


def test_file_size(http_server, tmpdir):
    a = np.arange(100)
    a.tofile(tmpdir / "a")
    with kvikio.RemoteFile.open_http(f"{http_server}/a") as f:
        assert f.nbytes() == a.nbytes


def test_s3_presigned_url_file_size(http_server, tmpdir, capfd):
    a = np.arange(100)
    a.tofile(tmpdir / "a")
    with kvikio.RemoteFile.open_s3_presigned_url(f"{http_server}/a") as f:
        assert f.nbytes() == a.nbytes

    # Python's `sys.stdout` cannot access the buffer of C's `stdout`. Therefore C's
    # fflush() is used here to flush C's `stdout` for `capfd` to see.
    # If the write callback is missing, libcurl will write the response body to C's
    # `stdout`.
    ctypes.CDLL(None).fflush(None)
    assert capfd.readouterr().out == ""


@pytest.mark.parametrize("http_server", [{"range_support": False}], indirect=True)
def test_s3_presigned_url_no_range_support(http_server, tmpdir):
    a = np.arange(100)
    a.tofile(tmpdir / "a")
    # A server without range support sends no `Content-Range` header
    with pytest.raises(RuntimeError, match="Content-Range not provided"):
        kvikio.RemoteFile.open_s3_presigned_url(f"{http_server}/a")


def test_a_failed_size_probe_is_still_counted(http_server):
    """A probe that threw cost the same round trip as one that returned."""
    monitor = kvikio.SummaryMonitor()
    with pytest.raises(RuntimeError):
        kvikio.RemoteFile.open_http(f"{http_server}/not-there")

    spent = monitor.get().counters
    assert spent["remote_size_probes"] == 1, "a failed probe was not counted"
    assert spent["remote_size_probing_ns"] > 0


def test_counters_count_what_the_endpoint_cost(http_server, tmpdir):
    """The http counters are the only ones a local read cannot exercise."""
    a = np.arange(1000)
    a.tofile(tmpdir / "a")

    monitor = kvikio.SummaryMonitor()
    with kvikio.RemoteFile.open_http(f"{http_server}/a") as f:
        b = np.empty_like(a)
        assert f.read(b) == a.nbytes
    spent = monitor.get().counters

    # Opening the file asks how big it is, which is a round trip of its own.
    assert spent["remote_size_probes"] >= 1
    assert spent["remote_size_probing_ns"] > 0
    # Something had to be connected to, and nothing was turned away.
    assert spent["http_connections"] >= 1
    assert spent["http_tcp_ns"] > 0
    assert spent["http_retries"] == 0
    assert spent["http_retry_backoff_ns"] == 0

    # Stopping freezes them, so a stopped summary does not keep growing with the process.
    monitor.stop()
    stopped = monitor.get().counters
    with kvikio.RemoteFile.open_http(f"{http_server}/a") as f:
        f.read(np.empty_like(a))
    assert monitor.get().counters == stopped, "a stopped monitor kept counting"


@pytest.mark.parametrize("size", [10, 100, 1000])
@pytest.mark.parametrize("nthreads", [1, 3])
@pytest.mark.parametrize("tasksize", [99, 999])
def test_read(http_server, tmpdir, xp, size, nthreads, tasksize):
    a = xp.arange(size)
    a.tofile(tmpdir / "a")

    with kvikio.defaults.set({"num_threads": nthreads, "task_size": tasksize}):
        with kvikio.RemoteFile.open_http(f"{http_server}/a") as f:
            assert f.nbytes() == a.nbytes
            assert f"{http_server}/a" in str(f)
            b = xp.empty_like(a)
            assert f.read(b) == a.nbytes
            xp.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("nthreads", [1, 10])
def test_large_read(http_server, tmpdir, xp, nthreads):
    a = xp.arange(16_000_000)
    a.tofile(tmpdir / "a")

    with kvikio.defaults.set("num_threads", nthreads):
        with kvikio.RemoteFile.open_http(f"{http_server}/a") as f:
            assert f.nbytes() == a.nbytes
            assert f"{http_server}/a" in str(f)
            b = xp.empty_like(a)
            assert f.read(b) == a.nbytes
            xp.testing.assert_array_equal(a, b)


def test_error_too_small_file(http_server, tmpdir, xp):
    a = xp.arange(10, dtype="uint8")
    b = xp.empty(100, dtype="uint8")
    a.tofile(tmpdir / "a")
    with kvikio.RemoteFile.open_http(f"{http_server}/a") as f:
        assert f.nbytes() == a.nbytes
        assert f"{http_server}/a" in str(f)
        with pytest.raises(
            ValueError, match=r"cannot read 0\+100 bytes into a 10 bytes file"
        ):
            f.read(b)
        with pytest.raises(
            ValueError, match=r"cannot read 100\+5 bytes into a 10 bytes file"
        ):
            f.read(b, size=5, file_offset=100)


@pytest.mark.parametrize("http_server", [{"range_support": False}], indirect=True)
def test_no_range_support(http_server, tmpdir, xp):
    a = xp.arange(100, dtype="uint8")
    a.tofile(tmpdir / "a")
    b = xp.empty_like(a)
    with kvikio.RemoteFile.open_http(f"{http_server}/a") as f:
        assert f.nbytes() == a.nbytes
        assert f"{http_server}/a" in str(f)
        with pytest.raises(
            OverflowError, match="maybe the server doesn't support file ranges?"
        ):
            f.read(b, size=10, file_offset=0)
        with pytest.raises(
            OverflowError, match="maybe the server doesn't support file ranges?"
        ):
            f.read(b, size=10, file_offset=10)


@pytest.mark.parametrize(
    "backend",
    [kvikio.RemoteIOBackend.MULTI_POLL, kvikio.RemoteIOBackend.EASY_THREADPOOL],
)
def test_read_follows_redirect(tmpdir, xp, backend):
    a = xp.arange(100, dtype="uint8")
    a.tofile(tmpdir / "a")
    b = xp.empty_like(a)
    with LocalHttpServer(tmpdir, max_lifetime=60, handler=RedirectHandler) as server:
        with kvikio.defaults.set("remote_io_backend", backend):
            with kvikio.RemoteFile.open_http(f"{server.url}/redirect/a") as f:
                assert f.nbytes() == a.nbytes
                assert f.read(b) == a.nbytes
    xp.testing.assert_array_equal(a, b)


@pytest.mark.parametrize(
    "backend",
    [kvikio.RemoteIOBackend.MULTI_POLL, kvikio.RemoteIOBackend.EASY_THREADPOOL],
)
def test_read_rejects_unfollowed_redirect(tmpdir, xp, backend):
    a = xp.arange(100, dtype="uint8")
    a.tofile(tmpdir / "a")
    b = xp.empty_like(a)
    with LocalHttpServer(tmpdir, max_lifetime=60, handler=RedirectHandler) as server:
        with kvikio.defaults.set("remote_io_backend", backend):
            # The presigned URL endpoint does not follow redirects. `nbytes` skips its
            # size query.
            url = f"{server.url}/redirect/a"
            with kvikio.RemoteFile.open_s3_presigned_url(url, nbytes=a.nbytes) as f:
                with pytest.raises(
                    RuntimeError, match="the server returned HTTP status 302"
                ):
                    f.read(b)


def test_size_query_rejects_unfollowed_redirect(tmpdir):
    with LocalHttpServer(tmpdir, max_lifetime=60, handler=RedirectHandler) as server:
        # The S3 public endpoint does not follow redirects. Without `nbytes`, opening
        # the file sends a HEAD request for its size.
        with pytest.raises(RuntimeError, match="the server returned HTTP status 302"):
            kvikio.RemoteFile.open_s3_public(f"{server.url}/redirect/a")


@pytest.mark.parametrize(
    "backend",
    [kvikio.RemoteIOBackend.MULTI_POLL, kvikio.RemoteIOBackend.EASY_THREADPOOL],
)
def test_short_read_raises(tmpdir, xp, backend):
    a = xp.arange(100, dtype="uint8")
    a.tofile(tmpdir / "a")
    b = xp.empty_like(a)
    with LocalHttpServer(tmpdir, max_lifetime=60, handler=ShortBodyHandler) as server:
        with kvikio.defaults.set("remote_io_backend", backend):
            with kvikio.RemoteFile.open_http(f"{server.url}/a") as f:
                with pytest.raises(
                    RuntimeError,
                    match="the server sent 50 of the 100 requested bytes",
                ):
                    f.read(b)


def test_retry_http_503_ok(tmpdir, xp):
    a = xp.arange(100, dtype="uint8")
    a.tofile(tmpdir / "a")

    with LocalHttpServer(
        tmpdir,
        max_lifetime=60,
        handler=HTTP503Handler,
        handler_options={"request_counter": RequestCounter()},
    ) as server:
        http_server = server.url
        b = xp.empty_like(a)
        with kvikio.RemoteFile.open_http(f"{http_server}/a") as f:
            assert f.nbytes() == a.nbytes
            assert f"{http_server}/a" in str(f)
            f.read(b)


def test_a_retried_request_is_one_observation_per_attempt(tmpdir):
    """A backoff is a gap between two observations, not one long transfer."""
    a = np.arange(100, dtype="uint8")
    a.tofile(tmpdir / "a")

    with LocalHttpServer(
        tmpdir,
        max_lifetime=60,
        handler=HTTP503Handler,
        handler_options={"request_counter": RequestCounter()},
    ) as server:
        physical = kvikio.SummaryMonitor(kvikio.ObservationKind.PHYSICAL)
        with kvikio.defaults.set(
            {"remote_io_backend": kvikio.RemoteIOBackend.MULTI_POLL}
        ):
            # The size is given, so the first request the server sees is the GET.
            with kvikio.RemoteFile.open_http(f"{server.url}/a", a.nbytes) as f:
                assert f.read(np.empty_like(a)) == a.nbytes
        summary = physical.get()
        physical.stop()

    # The 503 is one attempt that moved nothing, the retry is another that moved everything.
    assert summary.num_ops == 2
    assert summary.num_errors == 1
    assert summary.bytes_transferred == a.nbytes


def test_retry_http_503_fails(tmpdir, xp, capfd):
    with LocalHttpServer(
        tmpdir,
        max_lifetime=60,
        handler=HTTP503Handler,
        handler_options={"request_counter": RequestCounter(), "max_error_count": 100},
    ) as server:
        a = xp.arange(100, dtype="uint8")
        a.tofile(tmpdir / "a")
        b = xp.empty_like(a)

        with (
            pytest.raises(RuntimeError) as m,
            kvikio.defaults.set("http_max_attempts", 2),
        ):
            with kvikio.RemoteFile.open_http(f"{server.url}/a") as f:
                f.read(b)

        assert m.match(r"KvikIO: HTTP request reached maximum number of attempts \(2\)")
        assert m.match("Got HTTP code 503")
        captured = capfd.readouterr()
        notices = re.findall(
            r"KvikIO: Got HTTP code 503\. Retrying after 500ms \(attempt 1 of 2\)\.",
            captured.err,
        )
        assert len(notices) == 1, captured.err


def test_no_retries_ok(tmpdir):
    a = np.arange(100, dtype="uint8")
    a.tofile(tmpdir / "a")

    with LocalHttpServer(
        tmpdir,
        max_lifetime=60,
    ) as server:
        http_server = server.url
        b = np.empty_like(a)
        with kvikio.defaults.set("http_max_attempts", 1):
            with kvikio.RemoteFile.open_http(f"{http_server}/a") as f:
                assert f.nbytes() == a.nbytes
                assert f"{http_server}/a" in str(f)
                f.read(b)


def test_retry_timeout_ok(tmpdir):
    a = np.arange(100, dtype="uint8")
    a.tofile(tmpdir / "a")
    with LocalHttpServer(
        tmpdir,
        max_lifetime=60,
        handler=HTTP503Handler,
        handler_options={
            "request_counter": RequestCounter(),
            "delay_duration": 2,
            "max_error_count": 0,
        },
    ) as server:
        http_server = server.url
        b = np.empty_like(a)
        with kvikio.defaults.set({"http_timeout": 1}):
            with kvikio.RemoteFile.open_http(f"{http_server}/a") as f:
                assert f.nbytes() == a.nbytes
                assert f"{http_server}/a" in str(f)
                f.read(b)


@pytest.mark.parametrize(
    "stall_duration, reason",
    [(5, "Timeout was reached"), (0, "Transferred a partial file")],
    ids=["timeout", "truncated"],
)
def test_retry_after_partial_body(tmpdir, xp, capfd, stall_duration, reason):
    a = xp.arange(10000, dtype="int64")
    a.tofile(tmpdir / "a")

    with LocalHttpServer(
        tmpdir,
        max_lifetime=60,
        handler=PartialBodyHandler,
        handler_options={
            "request_counter": RequestCounter(),
            "stall_duration": stall_duration,
        },
    ) as server:
        b = xp.empty_like(a)
        with kvikio.defaults.set({"http_timeout": 1}):
            with kvikio.RemoteFile.open_http(f"{server.url}/a") as f:
                assert f.nbytes() == a.nbytes
                assert f.read(b) == a.nbytes
        xp.testing.assert_array_equal(a, b)

    # The retry was caused by the expected transport error.
    captured = capfd.readouterr()
    notices = re.findall(
        rf"KvikIO: Transport error: {reason}\. Retrying after", captured.err
    )
    assert len(notices) == 1, captured.err


def test_set_http_status_code(tmpdir):
    with LocalHttpServer(
        tmpdir,
        max_lifetime=60,
        handler=HTTP503Handler,
        handler_options={"request_counter": RequestCounter()},
    ) as server:
        http_server = server.url
        with kvikio.defaults.set("http_status_codes", [429]):
            # this raises on the first 503 error, since it's not in the list.
            assert kvikio.defaults.get("http_status_codes") == [429]
            with pytest.raises(RuntimeError, match="503"):
                with kvikio.RemoteFile.open_http(f"{http_server}/a"):
                    pass


def test_timeout_raises(tmpdir, capfd):
    # This server / settings setup will make 2 requests.
    # The first request times out after 1s and is retried.
    # The second request times out after 1s and throws an exception.
    a = np.arange(100, dtype="uint8")
    a.tofile(tmpdir / "a")

    with LocalHttpServer(
        tmpdir,
        max_lifetime=60,
        handler=HTTP503Handler,
        handler_options={
            "request_counter": RequestCounter(),
            "max_error_count": 0,
            "delay_duration": 2,
            "max_delay_count": 10,
        },
    ) as server:
        http_server = server.url
        b = np.empty_like(a)
        with kvikio.defaults.set({"http_max_attempts": 2, "http_timeout": 1}):
            # TODO: this should raise a TimeoutError
            with pytest.raises(RuntimeError) as m:
                with kvikio.RemoteFile.open_http(f"{http_server}/a") as f:
                    assert f.nbytes() == a.nbytes
                    f.read(b)
            assert m.match("KvikIO: HTTP request reached maximum number of attempts")
            assert m.match("Transport error: Timeout was reached.")

    captured = capfd.readouterr()
    notices = re.findall(
        r"KvikIO: Transport error: Timeout was reached\. Retrying after 500ms "
        r"\(attempt 1 of 2\)\.",
        captured.err,
    )
    assert len(notices) == 1, captured.err


# Rerun with a tight concurrent request cap.
test_http_io_under_multiple_reactors = utils.rerun_in_new_process(
    __file__,
    {
        "KVIKIO_REMOTE_IO_BACKEND": "MULTI_POLL",
        "KVIKIO_REMOTE_IO_NUM_REACTORS": "4",
        "KVIKIO_REMOTE_IO_MAX_CONCURRENT_REQUESTS": "8",
    },
)

test_http_io_under_easy_threadpool = utils.rerun_in_new_process(
    __file__, {"KVIKIO_REMOTE_IO_BACKEND": "EASY_THREADPOOL"}
)
