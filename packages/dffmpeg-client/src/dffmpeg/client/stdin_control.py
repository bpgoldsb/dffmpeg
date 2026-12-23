"""
Forward the proxy's own stdin control bytes to the job's worker (job_control).

Jellyfin runs the dffmpeg proxy as if it were ffmpeg, so the proxy inherits
Jellyfin's stdin pipe. Jellyfin's TranscodingThrottler writes single bytes to
it with no newline: ``p`` (pause), ``u`` (resume) and ``q`` (graceful quit).
This module reads those bytes from fd 0 on the event loop (``add_reader``,
never a blocking read) and relays them through
``DFFmpegClient.send_job_control`` so the worker can write them into the real
ffmpeg's stdin.

Rules:

* Only bytes in ``JOB_CONTROL_ALLOWED_BYTES`` are forwarded; anything else
  (stray newlines, garbage) is dropped and logged at debug level.
* Order is never changed. One sender task drains a FIFO queue, one POST at a
  time. Each POST carries at most the bytes that arrived in one read (split
  into ``MAX_CONTROL_CHARS`` slices if a single read was larger), plus any
  undelivered bytes held back from the previous send, which go in front.
* A send that returns False (409 ``job_not_assigned`` and friends) keeps its
  bytes pending. They are sent again in front of the next byte that arrives,
  or by a single delayed retry after ``PENDING_RETRY_DELAY`` seconds if nothing
  else arrives. If that retry also fails they are dropped with a warning: the
  job is gone or does not accept control, and retrying forever would not help.
* A send that raises is logged and its bytes are dropped. It never fails the
  job and is never retried.
* EOF (or a read error on the pipe) removes the reader and sends exactly one
  ``eof=True`` control after flushing any pending bytes once.
"""

import asyncio
import logging
import os
import stat
from typing import Optional, Union

from dffmpeg.common.models import JOB_CONTROL_ALLOWED_BYTES

logger = logging.getLogger(__name__)

# JobControlPayload.control max_length.
MAX_CONTROL_CHARS = 64
# Read size per readiness callback; Jellyfin writes single bytes.
READ_SIZE = 4096
# One delayed resend for bytes that were not deliverable (e.g. 409 before assignment).
PENDING_RETRY_DELAY = 1.0

_EOF = object()


def stdin_is_control_pipe(fd: int = 0) -> bool:
    """
    True only when ``fd`` is an open pipe/FIFO -- the shape Jellyfin's HLS jobs
    give the proxy. A TTY, /dev/null, a regular file or a closed fd all answer
    False, so those invocations keep behaving exactly as before (no job_control
    capability advertised, no reader started).
    """
    try:
        return stat.S_ISFIFO(os.fstat(fd).st_mode)
    except (OSError, ValueError):
        return False


def filter_control_bytes(data: bytes) -> str:
    """Keep only allowed control bytes, preserving order."""
    kept = "".join(chr(b) for b in data if chr(b) in JOB_CONTROL_ALLOWED_BYTES)
    dropped = len(data) - len(kept)
    if dropped:
        logger.debug(f"job_control: dropped {dropped} non-control byte(s) from stdin")
    return kept


class StdinControlForwarder:
    """Reads control bytes from ``fd`` and relays them for ``job_id`` until stopped or EOF."""

    def __init__(self, client, job_id: str, fd: int = 0, retry_delay: float = PENDING_RETRY_DELAY):
        self.client = client
        self.job_id = str(job_id)
        self.fd = fd
        self.retry_delay = retry_delay
        self._queue: "asyncio.Queue[Union[str, object]]" = asyncio.Queue()
        self._pending = ""
        self._reader_active = False
        self._task: Optional[asyncio.Task[None]] = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None

    def start(self) -> bool:
        """Registers the fd reader and the sender task. Returns False if the fd can't be watched."""
        self._loop = asyncio.get_running_loop()
        try:
            self._loop.add_reader(self.fd, self._on_readable)
        except (OSError, ValueError, NotImplementedError) as e:
            logger.warning(f"job_control: cannot watch stdin (fd {self.fd}); control bytes will not be forwarded: {e}")
            return False
        self._reader_active = True
        self._task = asyncio.create_task(self._sender())
        return True

    async def stop(self) -> None:
        """Removes the reader and cancels the sender. Safe to call more than once."""
        self._remove_reader()
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            except Exception as e:  # pragma: no cover - sender swallows its own errors
                logger.debug(f"job_control: sender ended with error: {e}")
            self._task = None

    async def wait_done(self) -> None:
        """Waits for the sender to finish (after EOF). Test helper."""
        if self._task is not None:
            await self._task

    def _remove_reader(self) -> None:
        if self._reader_active and self._loop is not None:
            try:
                self._loop.remove_reader(self.fd)
            except Exception:  # pragma: no cover - loop already closing
                pass
            self._reader_active = False

    def _on_readable(self) -> None:
        try:
            data = os.read(self.fd, READ_SIZE)
        except (BlockingIOError, InterruptedError):
            return
        except OSError as e:
            logger.debug(f"job_control: stdin read failed, treating as EOF: {e}")
            data = b""
        if not data:
            self._remove_reader()
            self._queue.put_nowait(_EOF)
            return
        control = filter_control_bytes(data)
        for i in range(0, len(control), MAX_CONTROL_CHARS):
            self._queue.put_nowait(control[i : i + MAX_CONTROL_CHARS])

    async def _send(self, control: str = "", eof: bool = False) -> Optional[bool]:
        """One POST. Returns the API's bool, or None when it raised (already logged)."""
        try:
            return await self.client.send_job_control(self.job_id, control, eof=eof)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            logger.warning(f"job_control: send failed for job {self.job_id} (control={control!r}, eof={eof}): {e}")
            return None

    async def _send_with_pending(self, control: str) -> None:
        combined = self._pending + control
        if len(combined) > MAX_CONTROL_CHARS:
            # Keep the newest bytes: the throttler's latest p/u is what matters.
            combined = combined[-MAX_CONTROL_CHARS:]
        self._pending = ""
        result = await self._send(combined)
        if result is False:
            self._pending = combined

    async def _sender(self) -> None:
        while True:
            if self._pending:
                try:
                    item = await asyncio.wait_for(self._queue.get(), timeout=self.retry_delay)
                except asyncio.TimeoutError:
                    held = self._pending
                    await self._send_with_pending("")
                    if self._pending:
                        logger.warning(
                            f"job_control: dropping undeliverable control {held!r} "
                            f"for job {self.job_id} after one retry"
                        )
                        self._pending = ""
                    continue
            else:
                item = await self._queue.get()

            if item is _EOF:
                if self._pending:
                    await self._send_with_pending("")
                    self._pending = ""
                await self._send(eof=True)
                return

            assert isinstance(item, str)
            if item:
                await self._send_with_pending(item)
