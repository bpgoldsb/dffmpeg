import json
from unittest.mock import AsyncMock

import httpx
import pytest
from pydantic import ValidationError

from dffmpeg.client.api import DFFmpegClient
from dffmpeg.client.config import ClientConfig
from dffmpeg.common.models import JOB_CONTROL_FEATURE

JOB_ID = "01JFQ7Z8Y9X0A1B2C3D4E5F6G7"


def _client(status_code: int) -> tuple[DFFmpegClient, AsyncMock]:
    client = DFFmpegClient(ClientConfig(client_id="client1", hmac_key="k" * 44, paths={}))
    request = httpx.Request("POST", f"http://test/jobs/{JOB_ID}/control")
    post = AsyncMock(return_value=httpx.Response(status_code, json={"detail": "x"}, request=request))
    client.client.post = post  # type: ignore[method-assign]
    return client, post


@pytest.mark.anyio
async def test_send_job_control_posts_payload():
    client, post = _client(202)
    assert await client.send_job_control(JOB_ID, "p") is True
    post.assert_awaited_once()
    args, kwargs = post.call_args
    assert args[0] == f"/jobs/{JOB_ID}/control"
    assert kwargs["json"] == {"job_id": JOB_ID, "control": "p", "eof": False}


@pytest.mark.anyio
async def test_send_job_control_eof_only():
    client, post = _client(202)
    assert await client.send_job_control(JOB_ID, eof=True) is True
    assert post.call_args.kwargs["json"] == {"job_id": JOB_ID, "control": "", "eof": True}


@pytest.mark.anyio
@pytest.mark.parametrize("status", [404, 409, 410])
async def test_send_job_control_benign_statuses_return_false(status):
    client, _ = _client(status)
    assert await client.send_job_control(JOB_ID, "u") is False


@pytest.mark.anyio
@pytest.mark.parametrize("status", [400, 401, 403, 500])
async def test_send_job_control_other_errors_raise(status):
    client, _ = _client(status)
    with pytest.raises(httpx.HTTPStatusError):
        await client.send_job_control(JOB_ID, "u")


@pytest.mark.anyio
async def test_send_job_control_validates_locally():
    client, post = _client(202)
    with pytest.raises(ValidationError):
        await client.send_job_control(JOB_ID, "x")
    with pytest.raises(ValidationError):
        await client.send_job_control(JOB_ID)
    post.assert_not_awaited()


@pytest.mark.anyio
async def test_submit_job_forwards_supported_features():
    client = DFFmpegClient(ClientConfig(client_id="client1", hmac_key="k" * 44, paths={}))
    record = {
        "job_id": JOB_ID,
        "requester_id": "client1",
        "binary_name": "ffmpeg",
        "arguments": [],
        "paths": [],
        "status": "pending",
        "transport": "http_polling",
        "transport_metadata": {},
    }
    request = httpx.Request("POST", "http://test/jobs/submit")
    client.client.post = AsyncMock(  # type: ignore[method-assign]
        return_value=httpx.Response(200, content=json.dumps(record), request=request)
    )
    await client.submit_job("ffmpeg", [], [], supported_features=[JOB_CONTROL_FEATURE])
    assert client.client.post.call_args.kwargs["json"]["supported_features"] == [JOB_CONTROL_FEATURE]
