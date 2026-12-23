"""
W9: the proxy reads Jellyfin's throttle bytes (p/u/q) from its stdin and
relays them via send_job_control, in order, only when stdin is a pipe.
"""

import asyncio
import os
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from ulid import ULID

from dffmpeg.client import cli
from dffmpeg.client.config import ClientConfig
from dffmpeg.client.stdin_control import (
    StdinControlForwarder,
    filter_control_bytes,
    stdin_is_control_pipe,
)
from dffmpeg.common.models import JOB_CONTROL_FEATURE, JobRecord, JobStatusMessage, JobStatusPayload

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
def pipe():
    r, w = os.pipe()
    fds = {"r": r, "w": w}
    yield fds
    for fd in fds.values():
        try:
            os.close(fd)
        except OSError:
            pass


def _close_w(fds):
    os.close(fds["w"])
    fds["w"] = -1


async def _until(cond, timeout=2.0):
    deadline = asyncio.get_running_loop().time() + timeout
    while not cond():
        if asyncio.get_running_loop().time() > deadline:
            raise AssertionError("condition not met in time")
        await asyncio.sleep(0.005)


def _calls(mock):
    return [
        (c.args[1] if len(c.args) > 1 else c.kwargs.get("control", ""), c.kwargs.get("eof", False))
        for c in mock.await_args_list
    ]


# --------------------------------------------------------------------------
# capability detection
# --------------------------------------------------------------------------


async def test_detects_pipe(pipe):
    assert stdin_is_control_pipe(pipe["r"]) is True


async def test_devnull_tty_and_closed_are_not_pipes():
    fd = os.open(os.devnull, os.O_RDONLY)
    try:
        assert stdin_is_control_pipe(fd) is False
    finally:
        os.close(fd)

    master, slave = os.openpty()
    try:
        assert stdin_is_control_pipe(slave) is False
    finally:
        os.close(master)
        os.close(slave)

    r, w = os.pipe()
    os.close(r)
    os.close(w)
    assert stdin_is_control_pipe(r) is False
    assert stdin_is_control_pipe(-1) is False


async def test_filter_keeps_only_allowed_bytes_in_order():
    assert filter_control_bytes(b"p\nu\r\nxq") == "puq"
    assert filter_control_bytes(b"\n") == ""


# --------------------------------------------------------------------------
# forwarder
# --------------------------------------------------------------------------


def _client(side_effect=None, return_value=True):
    client = MagicMock()
    client.send_job_control = AsyncMock(side_effect=side_effect, return_value=return_value)
    return client


async def test_p_then_u_separately_gives_two_calls_in_order(pipe):
    client = _client()
    fwd = StdinControlForwarder(client, "job1", fd=pipe["r"])
    assert fwd.start()
    os.write(pipe["w"], b"p")
    await _until(lambda: client.send_job_control.await_count == 1)
    os.write(pipe["w"], b"u")
    await _until(lambda: client.send_job_control.await_count == 2)
    await fwd.stop()
    assert _calls(client.send_job_control) == [("p", False), ("u", False)]


async def test_p_and_u_together_gives_one_call(pipe):
    client = _client()
    os.write(pipe["w"], b"pu\n")
    fwd = StdinControlForwarder(client, "job1", fd=pipe["r"])
    assert fwd.start()
    await _until(lambda: client.send_job_control.await_count == 1)
    await asyncio.sleep(0.05)
    await fwd.stop()
    assert _calls(client.send_job_control) == [("pu", False)]


async def test_eof_sends_one_eof_and_ends_reader(pipe):
    client = _client()
    fwd = StdinControlForwarder(client, "job1", fd=pipe["r"])
    assert fwd.start()
    os.write(pipe["w"], b"q")
    _close_w(pipe)
    await asyncio.wait_for(fwd.wait_done(), 2)
    assert _calls(client.send_job_control) == [("q", False), ("", True)]
    await fwd.stop()


async def test_newline_only_sends_nothing(pipe):
    client = _client()
    fwd = StdinControlForwarder(client, "job1", fd=pipe["r"])
    assert fwd.start()
    os.write(pipe["w"], b"\n\n")
    await asyncio.sleep(0.05)
    await fwd.stop()
    client.send_job_control.assert_not_awaited()


async def test_send_error_is_logged_not_retried_and_reader_continues(pipe):
    request = httpx.Request("POST", "http://c/jobs/x/control")
    err = httpx.HTTPStatusError("boom", request=request, response=httpx.Response(500, request=request))
    client = _client(side_effect=[err, True, True])
    fwd = StdinControlForwarder(client, "job1", fd=pipe["r"])
    assert fwd.start()
    os.write(pipe["w"], b"p")
    await _until(lambda: client.send_job_control.await_count == 1)
    os.write(pipe["w"], b"u")
    await _until(lambda: client.send_job_control.await_count == 2)
    _close_w(pipe)
    await asyncio.wait_for(fwd.wait_done(), 2)
    assert _calls(client.send_job_control) == [("p", False), ("u", False), ("", True)]


async def test_undelivered_bytes_go_in_front_of_next_byte(pipe):
    client = _client(side_effect=[False, True])
    fwd = StdinControlForwarder(client, "job1", fd=pipe["r"], retry_delay=5.0)
    assert fwd.start()
    os.write(pipe["w"], b"p")
    await _until(lambda: client.send_job_control.await_count == 1)
    os.write(pipe["w"], b"u")
    await _until(lambda: client.send_job_control.await_count == 2)
    await fwd.stop()
    assert _calls(client.send_job_control) == [("p", False), ("pu", False)]


async def test_undelivered_bytes_retried_once_then_dropped(pipe):
    client = _client(side_effect=[False, False, True])
    fwd = StdinControlForwarder(client, "job1", fd=pipe["r"], retry_delay=0.02)
    assert fwd.start()
    os.write(pipe["w"], b"p")
    await _until(lambda: client.send_job_control.await_count == 2)
    await asyncio.sleep(0.1)
    assert client.send_job_control.await_count == 2  # no endless retry
    os.write(pipe["w"], b"u")
    await _until(lambda: client.send_job_control.await_count == 3)
    await fwd.stop()
    assert _calls(client.send_job_control) == [("p", False), ("p", False), ("u", False)]


# --------------------------------------------------------------------------
# proxy path (_run_dffmpeg_job)
# --------------------------------------------------------------------------


def _config():
    return ClientConfig(
        client_id="client1", hmac_key="secret", paths={}, pushgateway_enabled=False, coordinator_request_timeout=5.0
    )


def _job():
    return JobRecord(
        job_id=ULID(),
        requester_id="client1",
        binary_name="ffmpeg",
        arguments=[],
        status="running",
        transport="http_polling",
        transport_metadata={},
        heartbeat_interval=5,
        monitor=True,
    )


def _status(job_id, status, exit_code=None):
    return JobStatusMessage(
        recipient_id="client1", job_id=job_id, payload=JobStatusPayload(status=status, exit_code=exit_code)
    )


def _proxy_client(config, job, agen, send_side_effect=None):
    client = MagicMock()
    client.config = config
    client._start_heartbeat_loop = AsyncMock()
    client.cancel_job = AsyncMock()
    client.submit_job = AsyncMock(return_value=job)
    client.stream_job = MagicMock(return_value=agen)
    client.send_job_control = AsyncMock(side_effect=send_side_effect, return_value=True)
    return client


async def test_proxy_forwards_p_u_then_eof_and_job_completes(monkeypatch, pipe):
    monkeypatch.setattr(cli, "STDIN_CONTROL_FD", pipe["r"])
    config = _config()
    job = _job()
    holder = {}

    async def agen():
        yield _status(job.job_id, "running")
        sent = holder["client"].send_job_control
        os.write(pipe["w"], b"p")
        await _until(lambda: sent.await_count == 1)
        os.write(pipe["w"], b"u")
        await _until(lambda: sent.await_count == 2)
        _close_w(pipe)
        await _until(lambda: sent.await_count == 3)
        yield _status(job.job_id, "completed", 0)

    client = _proxy_client(config, job, agen())
    holder["client"] = client
    rc = await cli._run_dffmpeg_job(client, config, "ffmpeg", ["-i", "in.mkv", "out.m3u8"])

    assert rc == 0
    assert client.submit_job.await_args.kwargs["supported_features"] == [JOB_CONTROL_FEATURE]
    assert _calls(client.send_job_control) == [("p", False), ("u", False), ("", True)]
    assert all(c.args[0] == str(job.job_id) for c in client.send_job_control.await_args_list)


async def test_proxy_bytes_written_before_first_signal_are_forwarded_together(monkeypatch, pipe):
    monkeypatch.setattr(cli, "STDIN_CONTROL_FD", pipe["r"])
    config = _config()
    job = _job()
    os.write(pipe["w"], b"pu")
    holder = {}

    async def agen():
        yield _status(job.job_id, "running")
        await _until(lambda: holder["client"].send_job_control.await_count == 1)
        yield _status(job.job_id, "completed", 0)

    client = _proxy_client(config, job, agen())
    holder["client"] = client
    rc = await cli._run_dffmpeg_job(client, config, "ffmpeg", ["-i", "in.mkv", "out.m3u8"])
    assert rc == 0
    assert _calls(client.send_job_control) == [("pu", False)]


async def test_proxy_failing_control_does_not_fail_job(monkeypatch, pipe):
    monkeypatch.setattr(cli, "STDIN_CONTROL_FD", pipe["r"])
    config = _config()
    job = _job()
    holder = {}

    async def agen():
        yield _status(job.job_id, "running")
        os.write(pipe["w"], b"p")
        _close_w(pipe)
        await _until(lambda: holder["client"].send_job_control.await_count == 2)
        yield _status(job.job_id, "completed", 0)

    client = _proxy_client(config, job, agen(), send_side_effect=RuntimeError("coordinator down"))
    holder["client"] = client
    rc = await cli._run_dffmpeg_job(client, config, "ffmpeg", ["-i", "in.mkv", "out.m3u8"])
    assert rc == 0
    assert _calls(client.send_job_control) == [("p", False), ("", True)]


@pytest.mark.parametrize("kind", ["devnull", "tty", "closed"])
async def test_proxy_without_pipe_stdin_advertises_nothing_and_reads_nothing(monkeypatch, kind):
    to_close = []
    if kind == "devnull":
        fd = os.open(os.devnull, os.O_RDONLY)
        to_close.append(fd)
    elif kind == "tty":
        master, fd = os.openpty()
        to_close += [master, fd]
    else:
        fd = -1
    monkeypatch.setattr(cli, "STDIN_CONTROL_FD", fd)
    started = []
    monkeypatch.setattr(cli.StdinControlForwarder, "start", lambda self: started.append(self) or True)
    try:
        config = _config()
        job = _job()

        async def agen():
            yield _status(job.job_id, "completed", 0)

        client = _proxy_client(config, job, agen())
        rc = await cli._run_dffmpeg_job(client, config, "ffmpeg", ["-i", "in.mkv", "out.m3u8"])
        assert rc == 0
        assert "supported_features" not in client.submit_job.await_args.kwargs
        assert started == []
        client.send_job_control.assert_not_awaited()
    finally:
        for f in to_close:
            os.close(f)


async def test_proxy_fallback_reads_nothing_from_stdin(monkeypatch, pipe):
    """A pre-output fallback must leave the pipe untouched for the local ffmpeg."""
    monkeypatch.setattr(cli, "STDIN_CONTROL_FD", pipe["r"])
    config = ClientConfig(
        client_id="client1", hmac_key="secret", paths={}, pushgateway_enabled=False, coordinator_request_timeout=0.05
    )
    job = _job()
    os.write(pipe["w"], b"p")

    async def never():
        await asyncio.sleep(3600)
        yield None  # pragma: no cover

    client = _proxy_client(config, job, never())
    with pytest.raises(cli.PreOutputFailure):
        await cli._run_dffmpeg_job(client, config, "ffmpeg", ["-i", "in.mkv", "out.m3u8"])
    assert client.submit_job.await_args.kwargs["supported_features"] == [JOB_CONTROL_FEATURE]
    client.send_job_control.assert_not_awaited()
    assert os.read(pipe["r"], 10) == b"p"
