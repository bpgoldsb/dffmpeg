# pyright: reportPrivateUsage = false
"""
job_control: client stdin control bytes (`p` pause / `u` resume / `q` quit)
forwarded to the worker's ffmpeg, the bounded auto-resume, and the
resume-before-terminate rule on every teardown path.

Real-process tests run a tiny Python stand-in for ffmpeg that appends every
byte it reads from stdin to a file (and `EOF` on end of input), so they prove
the bytes reach the process verbatim.
"""

import asyncio
import logging
import sys
from pathlib import Path
from typing import List
from unittest.mock import AsyncMock, MagicMock, Mock, patch

import pytest
from ulid import ULID

from dffmpeg.common.models import (
    JOB_CONTROL_FEATURE,
    BaseMessage,
    JobControlMessage,
    JobControlPayload,
    JobRequestMessage,
    JobRequestPayload,
    JobStatusMessage,
    JobStatusPayload,
)
from dffmpeg.worker import executor as executor_mod
from dffmpeg.worker.config import CoordinatorConnectionConfig, WorkerConfig
from dffmpeg.worker.executor import SubprocessJobExecutor
from dffmpeg.worker.job import JobRunner
from dffmpeg.worker.transport import WorkerTransportManager
from dffmpeg.worker.worker import Worker

# Fake ffmpeg: record each stdin byte; exit 0 on `q`, on EOF, or (with the
# "exit-on-resume" flag) on the first `u` after a `p` -- a paused encode that
# finishes once resumed.
FAKE_FFMPEG = r"""
import sys
out = open(sys.argv[1], "ab", buffering=0)
exit_on_resume = len(sys.argv) > 2 and sys.argv[2] == "exit-on-resume"
seen_p = False
while True:
    b = sys.stdin.buffer.read(1)
    if not b:
        out.write(b"EOF")
        break
    out.write(b)
    if b == b"q":
        break
    if b == b"p":
        seen_p = True
    if b == b"u" and seen_p and exit_on_resume:
        break
"""


def _fake_executor(tmp_path: Path, job_control: bool = True, max_pause_seconds: float = 600.0, *extra: str):
    script = tmp_path / "fake_ffmpeg.py"
    script.write_text(FAKE_FFMPEG)
    record = tmp_path / "stdin.bytes"
    record.write_bytes(b"")
    ex = SubprocessJobExecutor(
        job_id="job-1",
        binary_path=sys.executable,
        arguments=[str(script), str(record), *extra],
        path_map={},
        job_control=job_control,
        max_pause_seconds=max_pause_seconds,
    )
    return ex, record


async def _wait_for(predicate, timeout: float = 3.0):
    deadline = asyncio.get_running_loop().time() + timeout
    while not predicate():
        if asyncio.get_running_loop().time() > deadline:
            raise AssertionError("condition not met in time")
        await asyncio.sleep(0.01)


def _messages(caplog) -> List[str]:
    return [r.getMessage() for r in caplog.records]


def _index(msgs: List[str], needle: str) -> int:
    for i, m in enumerate(msgs):
        if needle in m:
            return i
    raise AssertionError(f"{needle!r} not logged; got {msgs}")


class _FakeProcess:
    """A stand-in process that only exits when signalled, recording call order."""

    def __init__(self, write_error: Exception | None = None, ignore_sigterm: bool = False):
        self.calls: List[str] = []
        self.pid = 4242
        self.returncode: int | None = None
        self._exited = asyncio.Event()
        self._ignore_sigterm = ignore_sigterm
        self.stdout = AsyncMock()
        self.stdout.read.side_effect = self._read_until_exit
        self.stdout.readline.side_effect = self._read_until_exit
        self.stderr = AsyncMock()
        self.stderr.read.side_effect = self._read_until_exit
        self.stderr.readline.side_effect = self._read_until_exit
        self.stdin = Mock()
        self.stdin.write.side_effect = self._write if write_error is None else self._raise(write_error)
        self.stdin.drain = AsyncMock()
        self.stdin.close.side_effect = lambda: self.calls.append("close")

    def _raise(self, err):
        def _w(data):
            self.calls.append(f"write-failed:{data.decode()}")
            raise err

        return _w

    def _write(self, data: bytes):
        self.calls.append(f"write:{data.decode()}")

    async def _read_until_exit(self, *args, **kwargs):
        await self._exited.wait()
        return b""

    def _exit(self, code: int):
        self.returncode = code
        self._exited.set()

    def terminate(self):
        self.calls.append("terminate")
        if not self._ignore_sigterm:
            self._exit(-15)

    def kill(self):
        self.calls.append("kill")
        self._exit(-9)

    async def wait(self):
        await self._exited.wait()
        return self.returncode


async def _start_with_fake(ex: SubprocessJobExecutor, proc: _FakeProcess):
    patcher = patch("asyncio.create_subprocess_exec", new_callable=AsyncMock, return_value=proc)
    mock_exec = patcher.start()
    task = asyncio.create_task(ex.execute(AsyncMock()))
    await _wait_for(lambda: ex._process is not None)
    return task, mock_exec, patcher


# --- capability gating: stdin unchanged unless the client opted in ---------


@pytest.mark.asyncio
async def test_no_capability_job_keeps_todays_stdin(caplog):
    caplog.set_level(logging.INFO)
    ex = SubprocessJobExecutor(job_id="j", binary_path="ffmpeg", arguments=[], path_map={})
    assert ex.job_control is False
    proc = _FakeProcess()
    task, mock_exec, patcher = await _start_with_fake(ex, proc)
    try:
        # No stdin argument at all: the process inherits stdin exactly as before.
        assert "stdin" not in mock_exec.call_args.kwargs
        assert await ex.send_control("p") is False
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    finally:
        patcher.stop()
    # Teardown is today's: straight to SIGTERM, no stdin writes, no stdin close.
    assert proc.calls == ["terminate"]


@pytest.mark.asyncio
async def test_capability_job_gets_stdin_pipe():
    ex = SubprocessJobExecutor(job_id="j", binary_path="ffmpeg", arguments=[], path_map={}, job_control=True)
    proc = _FakeProcess()
    task, mock_exec, patcher = await _start_with_fake(ex, proc)
    try:
        assert mock_exec.call_args.kwargs["stdin"] == asyncio.subprocess.PIPE
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    finally:
        patcher.stop()


@pytest.mark.asyncio
async def test_control_bytes_reach_real_process_verbatim(tmp_path):
    ex, record = _fake_executor(tmp_path)
    task = asyncio.create_task(ex.execute(AsyncMock()))
    await _wait_for(lambda: ex._process is not None)

    assert await ex.send_control("p") is True
    assert ex.paused is True
    assert await ex.send_control("u") is True
    assert ex.paused is False
    assert await ex.send_control("q") is True

    assert await asyncio.wait_for(task, 5) == 0
    assert record.read_bytes() == b"puq"
    # stdin is closed once ffmpeg has exited.
    assert ex._stdin_closed is True
    assert await ex.send_control("p") is False


@pytest.mark.asyncio
async def test_disallowed_bytes_are_not_written(tmp_path):
    ex, record = _fake_executor(tmp_path)
    task = asyncio.create_task(ex.execute(AsyncMock()))
    await _wait_for(lambda: ex._process is not None)
    assert await ex.send_control("x") is False
    assert await ex.send_control("q") is True
    await asyncio.wait_for(task, 5)
    assert record.read_bytes() == b"q"


# --- client EOF --------------------------------------------------------------


@pytest.mark.asyncio
async def test_client_eof_while_paused_resumes_then_closes_stdin(tmp_path):
    ex, record = _fake_executor(tmp_path)
    task = asyncio.create_task(ex.execute(AsyncMock()))
    await _wait_for(lambda: ex._process is not None)
    await ex.send_control("p")
    await ex.close_stdin()
    assert await asyncio.wait_for(task, 5) == 0
    assert record.read_bytes() == b"puEOF"


@pytest.mark.asyncio
async def test_client_eof_not_paused_just_closes_stdin(tmp_path):
    ex, record = _fake_executor(tmp_path)
    task = asyncio.create_task(ex.execute(AsyncMock()))
    await _wait_for(lambda: ex._process is not None)
    await ex.close_stdin()
    assert await asyncio.wait_for(task, 5) == 0
    assert record.read_bytes() == b"EOF"


# --- bounded auto-resume -----------------------------------------------------


@pytest.mark.asyncio
async def test_paused_past_bound_is_force_resumed_not_killed(tmp_path, caplog):
    caplog.set_level(logging.INFO)
    ex, record = _fake_executor(tmp_path, True, 0.1)  # N = 0.1 s for the test
    task = asyncio.create_task(ex.execute(AsyncMock()))
    await _wait_for(lambda: ex._process is not None)

    await ex.send_control("p")
    await _wait_for(lambda: not ex.paused)
    await _wait_for(lambda: record.read_bytes() == b"pu")

    msgs = _messages(caplog)
    assert any("forcing resume" in m for m in msgs)
    assert any("forced resume after" in m for m in msgs)
    # Still running: resumed, never killed.
    assert ex._process is not None and ex._process.returncode is None
    assert not any("terminating subprocess" in m for m in msgs)

    await ex.send_control("q")
    assert await asyncio.wait_for(task, 5) == 0
    assert record.read_bytes() == b"puq"


@pytest.mark.asyncio
async def test_resume_before_bound_cancels_auto_resume(tmp_path, caplog):
    caplog.set_level(logging.INFO)
    ex, record = _fake_executor(tmp_path, True, 0.2)
    task = asyncio.create_task(ex.execute(AsyncMock()))
    await _wait_for(lambda: ex._process is not None)
    await ex.send_control("p")
    await ex.send_control("u")
    await asyncio.sleep(0.4)
    assert not any("forcing resume" in m for m in _messages(caplog))
    await ex.send_control("q")
    await asyncio.wait_for(task, 5)
    assert record.read_bytes() == b"puq"


# --- teardown: `u` first, then SIGTERM / SIGKILL -----------------------------


@pytest.mark.asyncio
async def test_pause_then_cancel_writes_u_before_terminate(caplog):
    caplog.set_level(logging.INFO)
    ex = SubprocessJobExecutor(job_id="j", binary_path="ffmpeg", arguments=[], path_map={}, job_control=True)
    proc = _FakeProcess()
    task, _mock_exec, patcher = await _start_with_fake(ex, proc)
    try:
        await ex.send_control("p")
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    finally:
        patcher.stop()
    assert proc.calls == ["write:p", "write:u", "terminate", "close"]
    msgs = _messages(caplog)
    assert _index(msgs, "before terminate (was paused=True)") < _index(msgs, "(SIGTERM)")


@pytest.mark.asyncio
async def test_u_write_failure_falls_through_to_sigterm(caplog):
    caplog.set_level(logging.INFO)
    ex = SubprocessJobExecutor(job_id="j", binary_path="ffmpeg", arguments=[], path_map={}, job_control=True)
    ex._paused = True  # paused, then the pipe broke
    proc = _FakeProcess(write_error=BrokenPipeError("broken pipe"))
    task, _mock_exec, patcher = await _start_with_fake(ex, proc)
    try:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    finally:
        patcher.stop()
    assert proc.calls[:2] == ["write-failed:u", "terminate"]
    assert "kill" not in proc.calls
    assert any("falling through to SIGTERM/SIGKILL" in m for m in _messages(caplog))


@pytest.mark.asyncio
async def test_u_write_failure_then_ignored_sigterm_gets_sigkill(monkeypatch):
    monkeypatch.setattr(executor_mod, "TERMINATE_TIMEOUT", 0.05)
    ex = SubprocessJobExecutor(job_id="j", binary_path="ffmpeg", arguments=[], path_map={}, job_control=True)
    ex._paused = True
    proc = _FakeProcess(write_error=BrokenPipeError("broken pipe"), ignore_sigterm=True)
    task, _mock_exec, patcher = await _start_with_fake(ex, proc)
    try:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    finally:
        patcher.stop()
    assert proc.calls[:3] == ["write-failed:u", "terminate", "kill"]


@pytest.mark.asyncio
async def test_hung_u_write_times_out_and_falls_through(monkeypatch):
    monkeypatch.setattr(executor_mod, "STDIN_WRITE_TIMEOUT", 0.05)
    ex = SubprocessJobExecutor(job_id="j", binary_path="ffmpeg", arguments=[], path_map={}, job_control=True)
    proc = _FakeProcess()

    async def _never():
        await asyncio.Event().wait()

    proc.stdin.drain = AsyncMock(side_effect=_never)
    task, _mock_exec, patcher = await _start_with_fake(ex, proc)
    try:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    finally:
        patcher.stop()
    assert proc.calls[:2] == ["write:u", "terminate"]


# --- runner / worker paths: forced client loss, drain, shutdown --------------


def _worker(**overrides) -> Worker:
    cfg = WorkerConfig(
        client_id="test-worker",
        hmac_key="x" * 44,
        coordinator=CoordinatorConnectionConfig(host="localhost", port=8000),
        **overrides,
    )
    w = Worker(config=cfg)
    w.client = AsyncMock()
    w.client.is_closed = False
    return w


def _add_runner(worker: Worker, ex: SubprocessJobExecutor) -> JobRunner:
    job_id = ULID()
    runner = JobRunner(
        config=worker.config,
        client=worker.client,
        job_id=job_id,
        job_payload={"binary_name": "ffmpeg", "arguments": [], "paths": []},
        cleanup_callback=worker._cleanup_job,
        executor=ex,
    )
    worker._active_jobs[job_id] = runner
    return runner


def _control(job_id: ULID, control: str = "", eof: bool = False) -> JobControlMessage:
    return JobControlMessage(
        recipient_id="test-worker",
        job_id=job_id,
        payload=JobControlPayload(job_id=str(job_id), control=control, eof=eof),
    )


@pytest.mark.asyncio
async def test_forced_client_loss_logs_u_then_terminate(tmp_path, caplog):
    """Client heartbeat loss -> coordinator cancels -> `u`, then SIGTERM; never a bare kill."""
    caplog.set_level(logging.INFO)
    worker = _worker()
    ex, record = _fake_executor(tmp_path)
    runner = _add_runner(worker, ex)
    await runner.start()
    await _wait_for(lambda: ex._process is not None)

    await worker._handle_job_control(_control(runner.job_id, "p"))
    assert ex.paused is True

    # The coordinator marks the job canceled after the client's heartbeats stop.
    await worker._handle_job_status(
        JobStatusMessage(recipient_id="test-worker", job_id=runner.job_id, payload=JobStatusPayload(status="canceled"))
    )
    assert runner._main_task is not None
    await asyncio.wait_for(asyncio.gather(runner._main_task, return_exceptions=True), 5)

    msgs = _messages(caplog)
    assert _index(msgs, "before terminate (was paused=True)") < _index(msgs, "(SIGTERM)")
    assert not any("did not terminate, killing" in m for m in msgs)
    assert runner.job_id not in worker._active_jobs


@pytest.mark.asyncio
async def test_pause_then_cancel_via_worker(tmp_path, caplog):
    caplog.set_level(logging.INFO)
    worker = _worker()
    ex, _record = _fake_executor(tmp_path)
    runner = _add_runner(worker, ex)
    await runner.start()
    await _wait_for(lambda: ex._process is not None)
    await worker._handle_job_control(_control(runner.job_id, "p"))
    await runner.cancel()
    msgs = _messages(caplog)
    assert _index(msgs, "before terminate (was paused=True)") < _index(msgs, "(SIGTERM)")
    status_bodies = [c.kwargs.get("json") for c in worker.client.post.call_args_list if c.args[0].endswith("/status")]
    assert {"status": "canceled", "exit_code": None} in status_bodies


@pytest.mark.asyncio
async def test_pause_then_drain_resumes_so_job_can_finish(tmp_path, caplog):
    caplog.set_level(logging.INFO)
    worker = _worker(min_drain_time_seconds=0.0)
    ex, record = _fake_executor(tmp_path, True, 600.0, "exit-on-resume")
    runner = _add_runner(worker, ex)
    await runner.start()
    await _wait_for(lambda: ex._process is not None)
    await worker._handle_job_control(_control(runner.job_id, "p"))

    # Without the drain resume this would wait on the paused job until the bound.
    await asyncio.wait_for(worker.drain(), 5)

    assert record.read_bytes() == b"pu"
    assert any("worker draining" in m for m in _messages(caplog))
    assert runner.job_id not in worker._active_jobs


@pytest.mark.asyncio
async def test_pause_then_shutdown_writes_u_before_terminate(tmp_path, caplog):
    caplog.set_level(logging.INFO)
    worker = _worker()
    ex, _record = _fake_executor(tmp_path)
    runner = _add_runner(worker, ex)
    await runner.start()
    await _wait_for(lambda: ex._process is not None)
    await worker._handle_job_control(_control(runner.job_id, "p"))

    with patch.object(worker, "_stop_transport", new_callable=AsyncMock):
        await asyncio.wait_for(worker.stop(), 5)

    msgs = _messages(caplog)
    assert _index(msgs, "before terminate (was paused=True)") < _index(msgs, "(SIGTERM)")
    assert not any("did not terminate, killing" in m for m in msgs)


@pytest.mark.asyncio
async def test_job_control_eof_message_closes_stdin(tmp_path):
    worker = _worker()
    ex, record = _fake_executor(tmp_path)
    runner = _add_runner(worker, ex)
    await runner.start()
    await _wait_for(lambda: ex._process is not None)
    await worker._handle_job_control(_control(runner.job_id, "p"))
    await worker._handle_job_control(_control(runner.job_id, eof=True))
    if runner._main_task:
        await asyncio.wait_for(runner._main_task, 5)
    assert record.read_bytes() == b"puEOF"


# --- tolerance / compatibility ----------------------------------------------


@pytest.mark.asyncio
async def test_job_control_for_unknown_job_is_ignored():
    worker = _worker()
    await worker._handle_job_control(_control(ULID(), "p"))  # must not raise


@pytest.mark.asyncio
async def test_job_control_for_no_capability_job_is_ignored(tmp_path, caplog):
    caplog.set_level(logging.INFO)
    worker = _worker()
    ex, record = _fake_executor(tmp_path, job_control=False)
    runner = _add_runner(worker, ex)
    proc = _FakeProcess()
    with patch("asyncio.create_subprocess_exec", new_callable=AsyncMock, return_value=proc):
        await runner.start()
        await _wait_for(lambda: ex._process is not None)
        await worker._handle_job_control(_control(runner.job_id, "p"))
        await runner.cancel()
    assert not any(c.startswith("write") for c in proc.calls)
    assert any("without the capability" in m for m in _messages(caplog))


@pytest.mark.asyncio
async def test_runner_with_executor_lacking_stdin_support_ignores_job_control(caplog):
    caplog.set_level(logging.WARNING)
    runner = JobRunner(
        config=WorkerConfig(client_id="w", hmac_key="x" * 44),
        client=AsyncMock(),
        job_id=ULID(),
        job_payload={},
        cleanup_callback=MagicMock(),
        executor=object(),  # type: ignore[arg-type]
    )
    await runner.job_control("p")
    assert await runner.resume_if_paused("test") is False
    assert any("no stdin control" in m for m in _messages(caplog))


class _FutureMessage(BaseMessage):
    message_type: str = "some_future_type"
    payload: dict = {}


@pytest.mark.asyncio
async def test_listen_loop_logs_and_ignores_unknown_message_types(caplog):
    caplog.set_level(logging.INFO)
    worker = _worker()
    job_id = ULID()
    runner = AsyncMock()
    worker._active_jobs[job_id] = runner

    async def _batches(debounce=0.1):
        yield [
            _FutureMessage(recipient_id="test-worker"),
            JobStatusMessage(recipient_id="test-worker", job_id=job_id, payload=JobStatusPayload(status="canceling")),
        ]

    worker.transport_manager.listen_batch = _batches  # type: ignore[method-assign]
    await worker._listen_loop()
    await asyncio.sleep(0)
    assert any("Ignored message type: some_future_type" in m for m in _messages(caplog))
    runner.cancel.assert_called_once()  # later messages still processed


def test_collapse_batch_never_merges_job_control_with_status():
    job_id = ULID()
    p = _control(job_id, "p")
    cancel = JobStatusMessage(recipient_id="w", job_id=job_id, payload=JobStatusPayload(status="canceling"))
    u = _control(job_id, "u")
    out = WorkerTransportManager.collapse_batch([p, cancel, u])
    assert [m.message_id for m in out] == [p.message_id, cancel.message_id, u.message_id]


@pytest.mark.asyncio
async def test_old_coordinator_job_request_spawns_without_stdin_pipe():
    """An old coordinator's job_request (no supported_features) leaves behaviour unchanged."""
    worker = _worker(binaries={"ffmpeg": "/usr/bin/ffmpeg"})
    old_payload = {"job_id": str(ULID()), "binary_name": "ffmpeg", "arguments": ["-i", "x"], "paths": []}
    msg = JobRequestMessage(recipient_id="test-worker", payload=JobRequestPayload.model_validate(old_payload))
    with (
        patch("dffmpeg.worker.worker.SubprocessJobExecutor") as mock_exec_cls,
        patch("dffmpeg.worker.worker.JobRunner") as mock_runner_cls,
    ):
        mock_runner_cls.return_value.start = AsyncMock()
        await worker._handle_job_request(msg)
    assert mock_exec_cls.call_args.kwargs["job_control"] is False


@pytest.mark.asyncio
async def test_capable_client_job_request_spawns_with_job_control():
    worker = _worker(binaries={"ffmpeg": "/usr/bin/ffmpeg"}, job_control_max_pause_minutes=2)
    payload = JobRequestPayload(
        job_id=str(ULID()), binary_name="ffmpeg", arguments=[], paths=[], supported_features=[JOB_CONTROL_FEATURE]
    )
    msg = JobRequestMessage(recipient_id="test-worker", payload=payload)
    with (
        patch("dffmpeg.worker.worker.SubprocessJobExecutor") as mock_exec_cls,
        patch("dffmpeg.worker.worker.JobRunner") as mock_runner_cls,
    ):
        mock_runner_cls.return_value.start = AsyncMock()
        await worker._handle_job_request(msg)
    assert mock_exec_cls.call_args.kwargs["job_control"] is True
    assert mock_exec_cls.call_args.kwargs["max_pause_seconds"] == 120.0


def test_max_pause_config_default():
    assert WorkerConfig(client_id="w").job_control_max_pause_minutes == 10.0
