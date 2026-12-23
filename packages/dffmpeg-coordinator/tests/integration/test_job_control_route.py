import json

import pytest
from httpx import ASGITransport, AsyncClient
from pydantic import TypeAdapter
from ulid import ULID

from dffmpeg.common.auth.request_signer import RequestSigner
from dffmpeg.common.models import JOB_CONTROL_FEATURE, JobControlMessage, Message

CLIENT_ID = "client01"
OTHER_ID = "client02"
ADMIN_ID = "admin01"
WORKER_ID = "worker01"


async def _setup(test_app, create_auth_identity, create_worker_record):
    keys = {cid: RequestSigner.generate_key() for cid in (CLIENT_ID, OTHER_ID, ADMIN_ID, WORKER_ID)}
    await create_auth_identity(test_app, CLIENT_ID, "client", keys[CLIENT_ID])
    await create_auth_identity(test_app, OTHER_ID, "client", keys[OTHER_ID])
    await create_auth_identity(test_app, ADMIN_ID, "admin", keys[ADMIN_ID])
    await create_auth_identity(test_app, WORKER_ID, "worker", keys[WORKER_ID])
    metadata = test_app.state.transports["http_polling"].get_metadata(WORKER_ID)
    await create_worker_record(test_app, WORKER_ID, transport="http_polling", transport_metadata=metadata)
    return {cid: RequestSigner(k) for cid, k in keys.items()}


async def _post_control(client, sign_request, signer, caller_id, job_id, body=None, path_id=None):
    path = f"/jobs/{path_id or job_id}/control"
    if body is None:
        body = {"job_id": str(job_id), "control": "p"}
    body_str = json.dumps(body)
    headers = await sign_request(signer, caller_id, "POST", path, body_str)
    return await client.post(path, content=body_str, headers=headers)


async def _worker_controls(test_app):
    messages = await test_app.state.db.messages.get_messages(WORKER_ID)
    return [m for m in messages if m.message_type == "job_control"]


@pytest.mark.anyio
async def test_job_control_reaches_assigned_worker(
    test_app, sign_request, create_auth_identity, create_worker_record, create_job_record
):
    job_id = ULID()
    async with test_app.router.lifespan_context(test_app):
        signers = await _setup(test_app, create_auth_identity, create_worker_record)
        await create_job_record(
            test_app,
            job_id,
            CLIENT_ID,
            worker_id=WORKER_ID,
            status="running",
            supported_features=[JOB_CONTROL_FEATURE],
        )
        async with AsyncClient(transport=ASGITransport(app=test_app), base_url="http://test") as client:
            resp = await _post_control(
                client, sign_request, signers[CLIENT_ID], CLIENT_ID, job_id, {"job_id": str(job_id), "control": "pu"}
            )
            assert resp.status_code == 202
            assert resp.json()["status"] == "ok"

            resp = await _post_control(
                client, sign_request, signers[CLIENT_ID], CLIENT_ID, job_id, {"job_id": str(job_id), "eof": True}
            )
            assert resp.status_code == 202

            # The worker receives them over its real http_polling endpoint, in order.
            record = await test_app.state.db.workers.get_worker(WORKER_ID)
            poll_path = record.transport_metadata["path"]
            headers = await sign_request(signers[WORKER_ID], WORKER_ID, "GET", poll_path)
            resp = await client.get(poll_path, headers=headers)
            assert resp.status_code == 200
            polled = [TypeAdapter(Message).validate_python(m) for m in resp.json()["messages"]]
            polled = [m for m in polled if isinstance(m, JobControlMessage)]
            assert [(m.payload.control, m.payload.eof) for m in polled] == [("pu", False), ("", True)]

        first = polled[0]
        assert first.recipient_id == WORKER_ID
        assert first.sender_id == CLIENT_ID
        assert first.job_id == job_id
        assert first.payload.job_id == str(job_id)


@pytest.mark.anyio
async def test_job_control_admin_allowed_on_assigned_job(
    test_app, sign_request, create_auth_identity, create_worker_record, create_job_record
):
    job_id = ULID()
    async with test_app.router.lifespan_context(test_app):
        signers = await _setup(test_app, create_auth_identity, create_worker_record)
        await create_job_record(
            test_app,
            job_id,
            CLIENT_ID,
            worker_id=WORKER_ID,
            status="assigned",
            supported_features=[JOB_CONTROL_FEATURE],
        )
        async with AsyncClient(transport=ASGITransport(app=test_app), base_url="http://test") as client:
            resp = await _post_control(client, sign_request, signers[ADMIN_ID], ADMIN_ID, job_id)
            assert resp.status_code == 202
        assert len(await _worker_controls(test_app)) == 1


@pytest.mark.anyio
async def test_job_control_requires_authentication(
    test_app, sign_request, create_auth_identity, create_worker_record, create_job_record
):
    job_id = ULID()
    async with test_app.router.lifespan_context(test_app):
        await _setup(test_app, create_auth_identity, create_worker_record)
        await create_job_record(
            test_app, job_id, CLIENT_ID, worker_id=WORKER_ID, status="running", supported_features=[JOB_CONTROL_FEATURE]
        )
        async with AsyncClient(transport=ASGITransport(app=test_app), base_url="http://test") as client:
            path = f"/jobs/{job_id}/control"
            body = json.dumps({"job_id": str(job_id), "control": "p"})
            # Unsigned
            resp = await client.post(path, content=body, headers={"Content-Type": "application/json"})
            assert resp.status_code == 401
            # Signed with the wrong key
            bad = RequestSigner(RequestSigner.generate_key())
            resp = await _post_control(client, sign_request, bad, CLIENT_ID, job_id)
            assert resp.status_code == 401
        assert await _worker_controls(test_app) == []


@pytest.mark.anyio
async def test_job_control_rejects_other_requester(
    test_app, sign_request, create_auth_identity, create_worker_record, create_job_record
):
    job_id = ULID()
    async with test_app.router.lifespan_context(test_app):
        signers = await _setup(test_app, create_auth_identity, create_worker_record)
        await create_job_record(
            test_app, job_id, CLIENT_ID, worker_id=WORKER_ID, status="running", supported_features=[JOB_CONTROL_FEATURE]
        )
        async with AsyncClient(transport=ASGITransport(app=test_app), base_url="http://test") as client:
            resp = await _post_control(client, sign_request, signers[OTHER_ID], OTHER_ID, job_id)
            assert resp.status_code == 403
        assert await _worker_controls(test_app) == []


@pytest.mark.anyio
async def test_job_control_not_found(test_app, sign_request, create_auth_identity, create_worker_record):
    job_id = ULID()
    async with test_app.router.lifespan_context(test_app):
        signers = await _setup(test_app, create_auth_identity, create_worker_record)
        async with AsyncClient(transport=ASGITransport(app=test_app), base_url="http://test") as client:
            resp = await _post_control(client, sign_request, signers[CLIENT_ID], CLIENT_ID, job_id)
            assert resp.status_code == 404


@pytest.mark.anyio
@pytest.mark.parametrize("status", ["completed", "failed", "canceled", "canceling"])
async def test_job_control_finished_job_is_benign_410(
    status, test_app, sign_request, create_auth_identity, create_worker_record, create_job_record
):
    job_id = ULID()
    async with test_app.router.lifespan_context(test_app):
        signers = await _setup(test_app, create_auth_identity, create_worker_record)
        await create_job_record(
            test_app, job_id, CLIENT_ID, worker_id=WORKER_ID, status=status, supported_features=[JOB_CONTROL_FEATURE]
        )
        async with AsyncClient(transport=ASGITransport(app=test_app), base_url="http://test") as client:
            resp = await _post_control(client, sign_request, signers[CLIENT_ID], CLIENT_ID, job_id)
            assert resp.status_code == 410
        assert await _worker_controls(test_app) == []


@pytest.mark.anyio
async def test_job_control_pending_job_is_409(
    test_app, sign_request, create_auth_identity, create_worker_record, create_job_record
):
    job_id = ULID()
    async with test_app.router.lifespan_context(test_app):
        signers = await _setup(test_app, create_auth_identity, create_worker_record)
        await create_job_record(test_app, job_id, CLIENT_ID, status="pending", supported_features=[JOB_CONTROL_FEATURE])
        async with AsyncClient(transport=ASGITransport(app=test_app), base_url="http://test") as client:
            resp = await _post_control(client, sign_request, signers[CLIENT_ID], CLIENT_ID, job_id)
            assert resp.status_code == 409
            assert resp.json()["detail"] == "job_not_assigned"
        assert await _worker_controls(test_app) == []


@pytest.mark.anyio
async def test_job_control_without_capability_sends_nothing(
    test_app, sign_request, create_auth_identity, create_worker_record, create_job_record
):
    job_id = ULID()
    async with test_app.router.lifespan_context(test_app):
        signers = await _setup(test_app, create_auth_identity, create_worker_record)
        await create_job_record(test_app, job_id, CLIENT_ID, worker_id=WORKER_ID, status="running")
        async with AsyncClient(transport=ASGITransport(app=test_app), base_url="http://test") as client:
            resp = await _post_control(client, sign_request, signers[CLIENT_ID], CLIENT_ID, job_id)
            assert resp.status_code == 409
            assert resp.json()["detail"] == "job_control_unsupported"
        assert await _worker_controls(test_app) == []


@pytest.mark.anyio
async def test_job_control_body_validation(
    test_app, sign_request, create_auth_identity, create_worker_record, create_job_record
):
    job_id = ULID()
    async with test_app.router.lifespan_context(test_app):
        signers = await _setup(test_app, create_auth_identity, create_worker_record)
        await create_job_record(
            test_app, job_id, CLIENT_ID, worker_id=WORKER_ID, status="running", supported_features=[JOB_CONTROL_FEATURE]
        )
        signer = signers[CLIENT_ID]
        async with AsyncClient(transport=ASGITransport(app=test_app), base_url="http://test") as client:
            # Body job_id differs from the path
            resp = await _post_control(
                client, sign_request, signer, CLIENT_ID, job_id, {"job_id": str(ULID()), "control": "p"}
            )
            assert resp.status_code == 400
            # Disallowed byte
            resp = await _post_control(
                client, sign_request, signer, CLIENT_ID, job_id, {"job_id": str(job_id), "control": "x"}
            )
            assert resp.status_code == 422
            # Neither control nor eof
            resp = await _post_control(client, sign_request, signer, CLIENT_ID, job_id, {"job_id": str(job_id)})
            assert resp.status_code == 422
            # Invalid path id
            resp = await _post_control(client, sign_request, signer, CLIENT_ID, job_id, path_id="not-a-ulid")
            assert resp.status_code == 400
        assert await _worker_controls(test_app) == []
