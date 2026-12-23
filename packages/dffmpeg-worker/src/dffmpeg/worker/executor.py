import asyncio
import logging
from typing import Any, Awaitable, Callable, Dict, List, Optional, Protocol

from dffmpeg.common.models import JOB_CONTROL_ALLOWED_BYTES, LogEntry
from dffmpeg.common.paths import resolve_arguments, resolve_path
from dffmpeg.common.stdio_stream_handler import StdioHandler
from dffmpeg.worker import metrics as worker_metrics

logger = logging.getLogger(__name__)

# Bound on any single stdin write (control bytes, the teardown resume). A write
# that cannot complete in this long is treated as failed, so a wedged pipe can
# never hold up SIGTERM/SIGKILL.
STDIN_WRITE_TIMEOUT = 1.0

# How long a SIGTERMed process gets to exit before SIGKILL.
TERMINATE_TIMEOUT = 5.0


class JobExecutor(Protocol):
    """
    Protocol for job executors.
    """

    async def execute(
        self,
        log_callback: Callable[[LogEntry], Awaitable[None]],
        binary_callback: Optional[Callable[[bytes], Awaitable[None]]] = None,
    ) -> int:
        """
        Executes a job.

        Args:
            log_callback (Callable): A callback to handle log entries.
            binary_callback (Optional[Callable]): A callback to handle raw binary data.
        """
        ...


class SubprocessJobExecutor:
    """
    Executor that runs a subprocess.
    """

    def __init__(
        self,
        job_id: str,
        binary_path: str,
        arguments: List[str],
        path_map: Dict[str, str],
        working_directory: str | None = None,
        job_control: bool = False,
        max_pause_seconds: float = 600.0,
    ):
        """
        Args:
            job_control (bool): The client forwards its stdin control bytes
                (job_control messages). Only then is the process spawned with a
                stdin pipe; otherwise stdin is inherited exactly as before.
            max_pause_seconds (float): A job_control job paused longer than this
                is resumed (`u`) with a logged forced resume, never killed.
        """
        self.job_id = job_id
        self.binary_path = binary_path
        self.raw_arguments = arguments
        self.path_map = path_map

        self.resolved_arguments = resolve_arguments(arguments, path_map)

        self.working_directory = working_directory
        self.resolved_working_directory = resolve_path(working_directory, path_map) if working_directory else None

        self.job_control = job_control
        self.max_pause_seconds = max_pause_seconds
        self._process: Optional[asyncio.subprocess.Process] = None
        self._paused: bool = False
        self._stdin_closed: bool = False
        self._resume_timer: Optional[asyncio.Task[None]] = None
        self._stdin_lock = asyncio.Lock()

    @property
    def paused(self) -> bool:
        """True while the last control byte written to a live process was `p`."""
        return self._paused

    def _stdin_writable(self) -> bool:
        return (
            self.job_control
            and self._process is not None
            and self._process.stdin is not None
            and self._process.returncode is None
            and not self._stdin_closed
        )

    async def _write_stdin(self, data: bytes) -> None:
        """Writes bytes to the process stdin. Raises on any failure (BrokenPipe, timeout...)."""
        assert self._process is not None and self._process.stdin is not None
        stdin = self._process.stdin
        stdin.write(data)
        await asyncio.wait_for(stdin.drain(), timeout=STDIN_WRITE_TIMEOUT)

    def _set_paused(self, paused: bool) -> None:
        if paused == self._paused:
            # A repeated `p` keeps the original pause start, so the bound holds.
            return
        self._paused = paused
        if paused:
            self._resume_timer = asyncio.create_task(self._auto_resume_after(self.max_pause_seconds))
        else:
            timer, self._resume_timer = self._resume_timer, None
            if timer is not None and timer is not asyncio.current_task() and not timer.done():
                timer.cancel()

    async def send_control(self, control: str) -> bool:
        """
        Writes client control bytes (`p`, `u`, `q`) verbatim to the process stdin
        and tracks the paused state. Returns False if they were not delivered.
        """
        if not self.job_control:
            logger.warning(f"Job {self.job_id}: job_control {control!r} for a job without the capability; ignored")
            return False
        bad = set(control) - set(JOB_CONTROL_ALLOWED_BYTES)
        if bad:
            logger.warning(f"Job {self.job_id}: job_control {control!r} has disallowed bytes {sorted(bad)}; ignored")
            return False
        async with self._stdin_lock:
            if not self._stdin_writable():
                logger.info(f"Job {self.job_id}: job_control {control!r} with no live process stdin; ignored")
                return False
            try:
                await self._write_stdin(control.encode("ascii"))
            except Exception as e:
                logger.warning(f"Job {self.job_id}: failed to write job_control {control!r} to stdin: {e!r}")
                return False
            for ch in control:
                if ch == "p":
                    self._set_paused(True)
                elif ch == "u":
                    self._set_paused(False)
            logger.info(f"Job {self.job_id}: wrote job_control {control!r} to stdin (paused={self._paused})")
            return True

    async def resume(self, reason: str) -> bool:
        """Writes `u` if the job is paused. Returns True if it was paused and is now resumed."""
        async with self._stdin_lock:
            return await self._resume_locked(reason)

    async def _resume_locked(self, reason: str) -> bool:
        if not self._paused or not self._stdin_writable():
            return False
        try:
            await self._write_stdin(b"u")
        except Exception as e:
            logger.warning(f"Job {self.job_id}: failed to write 'u' ({reason}): {e!r}")
            return False
        self._set_paused(False)
        logger.info(f"Job {self.job_id}: wrote 'u' (resume) to stdin: {reason}")
        return True

    async def _auto_resume_after(self, delay: float) -> None:
        await asyncio.sleep(delay)
        async with self._stdin_lock:
            if not self._paused:
                return
            logger.warning(
                f"Job {self.job_id}: paused for more than {delay / 60:g} min; forcing resume (the job is not killed)"
            )
            if not await self._resume_locked(f"forced resume after {delay / 60:g} min paused"):
                # The process is gone or stdin is broken; nothing left to resume.
                self._paused = False
                self._resume_timer = None

    async def close_stdin(self) -> None:
        """
        The client's stdin reached EOF: close the process stdin, writing `u`
        first if the job is paused so it is never left paused for good.
        """
        if not self.job_control:
            return
        async with self._stdin_lock:
            if self._stdin_closed:
                return
            await self._resume_locked("client stdin EOF")
            self._close_stdin_now()
            logger.info(f"Job {self.job_id}: closed process stdin after client EOF")

    def _close_stdin_now(self) -> None:
        self._stdin_closed = True
        timer, self._resume_timer = self._resume_timer, None
        if timer is not None and timer is not asyncio.current_task() and not timer.done():
            timer.cancel()
        if self._process is not None and self._process.stdin is not None:
            try:
                self._process.stdin.close()
            except Exception as e:
                logger.debug(f"Job {self.job_id}: error closing process stdin: {e!r}")

    async def _resume_before_teardown(self) -> None:
        """
        Teardown step 1, before SIGTERM: write `u`, unconditionally (harmless if
        not paused), so a paused ffmpeg is resumed and can act on SIGTERM. Never
        raises: any failure (BrokenPipe, timeout...) falls through to SIGTERM.
        Deliberately skips the stdin lock, which a wedged write could be holding.
        """
        if not self.job_control or self._process is None or self._process.stdin is None or self._stdin_closed:
            return
        was_paused = self._paused
        try:
            await self._write_stdin(b"u")
            self._paused = False
            logger.info(f"Job {self.job_id}: wrote 'u' (resume) to stdin before terminate (was paused={was_paused})")
        except (Exception, asyncio.CancelledError) as e:
            # CancelledError too: a second cancel landing mid-write must not skip
            # the SIGTERM below and orphan the process.
            logger.warning(
                f"Job {self.job_id}: could not write 'u' before terminate (was paused={was_paused}): {e!r}; "
                "falling through to SIGTERM/SIGKILL"
            )

    async def execute(
        self,
        log_callback: Callable[[LogEntry], Awaitable[None]],
        binary_callback: Optional[Callable[[bytes], Awaitable[None]]] = None,
    ) -> int:
        """
        Executes the subprocess, using an adaptive classifier on stdout.
        """
        logger.info(f"Executing command: {self.binary_path} {' '.join(self.resolved_arguments)}")

        # stdin is piped only for job_control jobs; every other job keeps the
        # inherited stdin it always had (no `stdin` argument at all).
        extra_kwargs: Dict[str, Any] = {}
        if self.job_control:
            extra_kwargs["stdin"] = asyncio.subprocess.PIPE

        process = await asyncio.create_subprocess_exec(
            self.binary_path,
            *self.resolved_arguments,
            cwd=self.resolved_working_directory,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            **extra_kwargs,
        )
        self._process = process

        assert process.stdout is not None, "process.stdout must be piped"
        assert process.stderr is not None, "process.stderr must be piped"

        stdout_reader = StdioHandler(
            stream_name="stdout",
            stream=process.stdout,
            log_callback=log_callback,
            binary_callback=binary_callback,
        )
        stderr_reader = StdioHandler(
            stream_name="stderr",
            stream=process.stderr,
            log_callback=log_callback,
            binary_callback=None,
        )

        # Which video encoder this job selected is recorded in the finally
        # block below (see metrics.py). Here rather than in JobRunner because
        # this is the only place holding both the resolved argv and how the
        # process ended -- and in `finally` specifically because a CANCELED
        # job must still be counted: client aborts are ~95% of real traffic,
        # and ffmpeg had already chosen and started its encoder when the
        # viewer stopped watching. Defaults to "failed" so any unforeseen exit
        # path lands in the bucket alerts ignore rather than a bogus one.
        outcome = worker_metrics.OUTCOME_FAILED

        try:
            await asyncio.gather(
                stdout_reader.read_loop(),
                stderr_reader.read_loop(),
            )

            return_code = await process.wait()
            outcome = worker_metrics.OUTCOME_COMPLETED if return_code == 0 else worker_metrics.OUTCOME_FAILED

            return return_code

        except asyncio.CancelledError:
            outcome = worker_metrics.OUTCOME_CANCELED
            logger.warning(f"Job {self.job_id} canceled, stopping subprocess...")
            raise
        finally:
            worker_metrics.METRICS.record_job(self.binary_path, self.resolved_arguments, outcome)

            if self._resume_timer is not None and not self._resume_timer.done():
                self._resume_timer.cancel()
            self._resume_timer = None

            if process.returncode is None:
                # A paused ffmpeg gets `u` first; failure falls through to SIGTERM.
                await self._resume_before_teardown()
                try:
                    logger.info(f"Job {self.job_id}: terminating subprocess {process.pid} (SIGTERM)")
                    process.terminate()
                    try:
                        await asyncio.wait_for(process.wait(), timeout=TERMINATE_TIMEOUT)
                    except asyncio.TimeoutError:
                        logger.warning(f"Process {process.pid} did not terminate, killing...")
                        process.kill()
                        await process.wait()
                except Exception as e:
                    logger.error(f"Failed to ensure process termination: {e}")

            # The process has exited (or could not be stopped): release its stdin.
            if self.job_control and not self._stdin_closed:
                self._close_stdin_now()
            self._paused = False
