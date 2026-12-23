import ipaddress
import time
from datetime import datetime, timezone
from enum import StrEnum
from typing import Annotated, Any, Dict, List, Literal, Optional, Union

from pydantic import BaseModel, Discriminator, Field, Tag, model_validator
from ulid import ULID

ClientId: str = Field(min_length=1)
OptionalClientId: str | None = Field(default=None, min_length=1)

type IdentityRole = Literal["client", "worker", "admin"]

type CIDR = ipaddress.IPv4Network | ipaddress.IPv6Network


class AuthenticatedIdentity(BaseModel):
    """
    Represents an identity that has been authenticated via HMAC.

    Attributes:
        authenticated (bool): Whether the identity is authenticated.
        client_id (str): The client ID.
        role (Literal["client", "worker", "admin"]): The role of the client.
        timestamp (float): The timestamp of the request/authentication.
        hmac_key (Optional[str]): The HMAC key used for signing (usually filtered out in responses).
        allowed_cidrs (List[CIDR]): Optional list of allowed network addresses. (Defaults to "0.0.0.0/0", "::/0")
    """

    authenticated: bool = False
    client_id: str = ClientId
    role: IdentityRole
    timestamp: float = Field(default_factory=time.time)
    hmac_key: Optional[str] = Field(min_length=44, max_length=44)
    allowed_cidrs: List[CIDR] = Field(
        default_factory=lambda: [
            ipaddress.ip_network("0.0.0.0/0"),
            ipaddress.ip_network("::/0"),
        ],
    )


TransportMetadata = Dict[str, Any]


class TransportRecord(BaseModel):
    """
    Represents transport-specific configuration and metadata.

    Attributes:
        transport (str): The name of the transport (e.g., "http_polling").
        transport_metadata (Dict[str, Any]): Transport-specific configuration details (e.g., poll paths).
    """

    transport: str = Field(min_length=1)
    transport_metadata: TransportMetadata = Field(default_factory=dict)


type JobStatus = Literal["pending", "assigned", "running", "completed", "failed", "canceled", "canceling"]

default_job_heartbeat_interval = 5

# Capability a client puts in JobRequest.supported_features to say it forwards
# its stdin control bytes as job_control messages (see JobControlMessage). The
# worker then spawns the job's process with a stdin pipe. supported_features is
# already persisted by the coordinator and forwarded to the worker in
# JobRequestPayload, so the capability needs no coordinator change to arrive.
JOB_CONTROL_FEATURE = "job_control"

# The bytes a job_control message may carry: p (pause), u (resume), q (quit).
JOB_CONTROL_ALLOWED_BYTES = "puq"


class Job(BaseModel):
    """
    Represents a FFmpeg job.

    Attributes:
        job_id (ULID): Unique identifier for the job.
        requester_id (str): The client ID who requested the job.
        binary_name (str): The binary to execute.
        arguments (List[str]): List of arguments to pass to the binary.
        paths (List[str]): List of path variables required by the job.
        working_directory (Optional[str]): Job's expected working directory
        status (Literal): Current status of the job.
        worker_id (Optional[str]): The worker assigned to the job, if any.
        created_at (datetime): Timestamp of creation.
        last_update (datetime): Timestamp of last record modification.
        worker_last_seen (datetime): Timestamp of last worker heartbeat.
        client_last_seen (Optional[datetime]): Timestamp of last client heartbeat.
        heartbeat_interval (int): Number of seconds between heartbeats (worker and client).
        monitor (bool): Whether the job is actively monitored by the client.
        supported_features (List[str]): List of optional advanced features supported by the client.
    """

    job_id: ULID = Field(default_factory=ULID)
    requester_id: str = ClientId
    binary_name: str = Field(min_length=1)
    arguments: List[str] = Field(default_factory=list)
    paths: List[str] = Field(default_factory=list)
    working_directory: Optional[str] = None
    status: JobStatus
    exit_code: Optional[int] = None
    worker_id: str | None = OptionalClientId
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    last_update: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    worker_last_seen: Optional[datetime] = None
    client_last_seen: Optional[datetime] = None
    heartbeat_interval: int = default_job_heartbeat_interval
    monitor: bool = False
    supported_features: List[str] = Field(default_factory=list)

    @property
    def supports_job_control(self) -> bool:
        """True if the client advertised JOB_CONTROL_FEATURE (stdin pipe + job_control messages)."""
        return JOB_CONTROL_FEATURE in self.supported_features


class JobRequest(BaseModel):
    """
    Payload for submitting a new job.

    Attributes:
        binary_name (str): The binary to execute.
        arguments (List[str]): List of arguments to pass to the binary.
        paths (List[str]): List of path variables required by the job.
        working_directory (Optional[str]): Job's expected working directory
        supported_transports (List[str]): List of transports supported by the client for updates.
        monitor (bool): Whether to enable active client monitoring.
        heartbeat_interval (Optional[int]): Requested heartbeat interval.
        supported_features (List[str]): List of optional advanced features supported by the client.
    """

    binary_name: str = Field(min_length=1)
    arguments: List[str] = Field(default_factory=list)
    paths: List[str] = Field(default_factory=list)
    working_directory: Optional[str] = None
    supported_transports: List[str] = Field(min_length=1)
    monitor: bool = False
    heartbeat_interval: Optional[int] = None
    supported_features: List[str] = Field(default_factory=list)

    @property
    def supports_job_control(self) -> bool:
        """True if the client advertised JOB_CONTROL_FEATURE (stdin pipe + job_control messages)."""
        return JOB_CONTROL_FEATURE in self.supported_features


class JobRecord(Job, TransportRecord):
    """
    Complete Job record including transport details.
    """

    pass


type CommandStatus = Literal["ok"]


class CommandResponse(BaseModel):
    """
    Generic response for command acknowledgments.
    """

    status: CommandStatus
    detail: Optional[str] = None


class WorkerDeregistration(BaseModel):
    """
    Payload for worker deregistration.
    """

    worker_id: str = ClientId


class EOFPayload(BaseModel):
    """
    Payload for stream EOF signaling.
    """

    final_sequence: Optional[int] = Field(default=None, ge=-1)
    total_bytes: int = Field(ge=0)


class JobStatusPayload(BaseModel):
    """
    Payload for job status updates.
    """

    status: JobStatus
    exit_code: Optional[int] = None
    last_update: Optional[datetime] = None


class JobRequestPayload(BaseModel):
    """
    Payload for job requests sent to workers.
    """

    job_id: str
    binary_name: str = Field(min_length=1)
    arguments: List[str]
    paths: List[str]
    working_directory: Optional[str] = None
    heartbeat_interval: int = default_job_heartbeat_interval
    supported_features: List[str] = Field(default_factory=list)

    @property
    def supports_job_control(self) -> bool:
        """True if the client advertised JOB_CONTROL_FEATURE (stdin pipe + job_control messages)."""
        return JOB_CONTROL_FEATURE in self.supported_features


type JobStatusUpdateStatus = Literal["completed", "failed", "canceled"]


class JobStatusUpdate(BaseModel):
    """
    Payload for updating job status (completion/failure).
    """

    status: JobStatusUpdateStatus
    exit_code: Optional[int] = None


class LogEnding(StrEnum):
    LF = "lf"
    CRLF = "crlf"
    CR = "cr"
    NONE = "none"

    def as_str(self) -> str:
        """Returns the raw string representation for rendering."""
        mapping = {
            LogEnding.LF: "\n",
            LogEnding.CRLF: "\r\n",
            LogEnding.CR: "\r",
            LogEnding.NONE: "",
        }
        return mapping[self]


class LogEntry(BaseModel):
    """
    Represents a single log line from a job.
    """

    id: ULID = Field(default_factory=ULID)
    stream: Literal["stdout", "stderr"]
    content: str
    ending: LogEnding = LogEnding.LF
    timestamp: datetime | None = None


class JobLogsPayload(BaseModel):
    """
    Payload for submitting a batch of job logs.
    """

    logs: List[LogEntry] = Field(min_length=1)


class JobLogsResponse(BaseModel):
    """
    Response containing a batch of job logs and a cursor for the next request.
    """

    logs: List[LogEntry]
    last_message_id: ULID | None = None


class VerifyRegistrationPayload(BaseModel):
    """
    Payload for registration verification messages over transport.
    """

    registration_token: str = Field(min_length=1)


type MessageType = Literal[
    "job_status", "job_request", "job_logs", "verify_registration", "job_stream_mode_switch", "job_control"
]


class BaseMessage(BaseModel):
    """
    Base class for messages sent between coordinator and clients/workers.
    """

    message_id: ULID = Field(default_factory=ULID)
    sender_id: str | None = OptionalClientId
    recipient_id: str = ClientId
    job_id: ULID | None = None
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    sent_at: datetime | None = None
    message_type: Any
    payload: Any


class JobStatusMessage(BaseMessage):
    message_type: Literal["job_status"] = "job_status"
    payload: JobStatusPayload


class JobRequestMessage(BaseMessage):
    message_type: Literal["job_request"] = "job_request"
    payload: JobRequestPayload


class JobLogsMessage(BaseMessage):
    message_type: Literal["job_logs"] = "job_logs"
    payload: JobLogsPayload


class VerifyRegistrationMessage(BaseMessage):
    message_type: Literal["verify_registration"] = "verify_registration"
    payload: VerifyRegistrationPayload


# StreamName Literal supporting 'stdout' initially
# "stdin" and "stderr" can be added here when supported in the future
StreamName = Literal["stdout"]


class JobStreamModeSwitchPayload(BaseModel):
    """
    Payload for notifying about a transition in the job's streaming mode (e.g., to binary).
    """

    stream: StreamName
    mode: Literal["binary"]
    endpoint_path: str = Field(min_length=1)


class JobStreamModeSwitchMessage(BaseMessage):
    message_type: Literal["job_stream_mode_switch"] = "job_stream_mode_switch"
    payload: JobStreamModeSwitchPayload


# Job control: forward the single-byte interactive commands a client writes to
# ffmpeg's stdin (Jellyfin throttles HLS encodes with `p` = pause, `u` = resume)
# to the worker's ffmpeg. Additive and fire-and-forget: no sequence number, no
# ack. A worker only acts on it for jobs whose client advertised
# JOB_CONTROL_FEATURE in `supported_features` (the job was then spawned with a
# stdin pipe); for any other job, and on workers that predate this message, it
# is logged and ignored.


class JobControlPayload(BaseModel):
    """
    Payload for forwarding stdin control bytes to a running job's process.

    Attributes:
        job_id (str): The job the control bytes are for.
        control (str): Raw control bytes, written verbatim to the process stdin,
            in order. Restricted to JOB_CONTROL_ALLOWED_BYTES; may be empty only
            when `eof` is set.
        eof (bool): The client's own stdin reached EOF. The worker closes the
            process stdin, after a resume (`u`) if the job is paused, so a job
            is never left paused with no way to resume it.
    """

    job_id: str = Field(min_length=1)
    control: str = Field(default="", max_length=64, pattern=f"^[{JOB_CONTROL_ALLOWED_BYTES}]*$")
    eof: bool = False

    @model_validator(mode="after")
    def _control_or_eof(self) -> "JobControlPayload":
        if not self.control and not self.eof:
            raise ValueError("job_control payload needs control bytes or eof")
        return self


class JobControlMessage(BaseMessage):
    message_type: Literal["job_control"] = "job_control"
    payload: JobControlPayload


class StreamProgress(BaseModel):
    """
    Represents the client's current consumption progress in bytes for a specific job stream.
    """

    bytes_read: int = Field(ge=0)


class ClientHeartbeatPayload(BaseModel):
    """
    Payload for client heartbeat requests, allowing tracking of stream consumption progress.
    """

    streams_progress: Optional[Dict[StreamName, StreamProgress]] = None


type Message = Annotated[
    Union[
        Annotated[JobStatusMessage, Tag("job_status")],
        Annotated[JobRequestMessage, Tag("job_request")],
        Annotated[JobLogsMessage, Tag("job_logs")],
        Annotated[VerifyRegistrationMessage, Tag("verify_registration")],
        Annotated[JobStreamModeSwitchMessage, Tag("job_stream_mode_switch")],
        Annotated[JobControlMessage, Tag("job_control")],
    ],
    Discriminator("message_type"),
]


class WorkerBase(BaseModel):
    """
    Base model for Worker attributes.

    Attributes:
        worker_id (str): The unique ID of the worker.
        capabilities (List[str]): List of capabilities (e.g., "h264").
        binaries (List[str]): List of available binaries (e.g., "ffmpeg", "ffprobe").
        paths (List[str]): List of available paths/mounts.
        registration_interval (int): How often the worker is expected to check in (seconds).
        version (Optional[str]): The version of the worker package.
    """

    worker_id: str = ClientId
    capabilities: List[str] = Field(default_factory=list)
    binaries: List[str] = Field(default_factory=list)
    paths: List[str] = Field(default_factory=list)
    registration_interval: int
    version: Optional[str] = None


type WorkerStatus = Literal["online", "offline", "error", "registering", "draining"]


class Worker(WorkerBase):
    """
    Represents a Worker's full state.

    Attributes:
        status (Literal): Connection status (online, offline, error, draining).
        last_seen (datetime): Timestamp when the worker was last seen.
    """

    status: WorkerStatus
    last_seen: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class WorkerRegistration(WorkerBase):
    """
    Payload for worker registration.

    Attributes:
        supported_transports (List[str]): List of transports supported by the worker.
        status (Literal): The worker's current desired state (e.g. online, draining).
    """

    supported_transports: List[str] = Field(min_length=1)
    status: Literal["online", "draining"] = "online"


class WorkerVerifyRequest(BaseModel):
    """
    Payload for worker verification handshake.

    Attributes:
        registration_token (str): The verification token issued by the coordinator.
    """

    registration_token: str = Field(min_length=1)


class WorkerRecord(Worker, TransportRecord):
    registration_token: Optional[str] = None
    last_registration_attempt: Optional[datetime] = None


class ComponentHealth(BaseModel):
    """
    Represents the health status of a single component.

    Attributes:
        status (Literal["online", "unhealthy", "shutdown"]): The status of the component.
        detail (Optional[str]): Additional details about the status.
    """

    status: Literal["online", "unhealthy", "shutdown"]
    detail: Optional[str] = None


class HealthResponse(BaseModel):
    """
    Standardized response for health check endpoints.

    Attributes:
        status (Literal["online", "unhealthy", "shutdown"]): Overall status of the service.
        version (Optional[str]): The version of the service.
        databases (Optional[Dict[str, ComponentHealth]]): Health status of database repositories.
        transports (Optional[Dict[str, ComponentHealth]]): Health status of transport implementations.
    """

    status: Literal["online", "unhealthy", "shutdown"]
    version: Optional[str] = None
    databases: Optional[Dict[str, ComponentHealth]] = None
    transports: Optional[Dict[str, ComponentHealth]] = None


class MetricCounts(BaseModel):
    """
    Standard count representation for metrics broken down by time.
    """

    current: int = 0
    last_1m: int = 0
    last_5m: int = 0


class JobMetricsResponse(BaseModel):
    """
    Response model for the cluster's current job metrics.
    """

    total: MetricCounts
    per_binary: Dict[str, MetricCounts]
    per_worker: Dict[str, MetricCounts]
    # Job counts broken down by terminal status (completed/failed/canceled --
    # see terminal_statuses in metrics.py), seeded the same way per_binary/
    # per_worker are seeded so all three always render even at zero. This
    # family is terminal-only by construction, so -- like `succeeded` below --
    # only `last_1m`/`last_5m` are ever populated; `current` is intentionally
    # left at its default of 0 and never rendered, since reaching one of these
    # three statuses is exactly what makes a job non-current.
    per_status: Dict[str, MetricCounts]
    # Success-only tally (job.status == "completed"), keyed on job.last_update.
    # Only `last_1m`/`last_5m` are ever populated -- `current` is intentionally left
    # at its default of 0 and never rendered, since a "completed" job is by
    # definition no longer current (see metrics.py for the rationale).
    succeeded: MetricCounts = Field(default_factory=MetricCounts)
    # Sum of per-job duration (last_update - created_at, seconds) for jobs that
    # reached status=completed, keyed the same way as `succeeded` above (window ->
    # sum). Only "last_1m"/"last_5m" keys are ever populated, for the same reason
    # `succeeded` excludes "current". No paired count series is needed -- divide
    # this by the matching `succeeded.last_1m`/`succeeded.last_5m` for mean job
    # duration (see metrics.py).
    duration_seconds_sum: Dict[str, float] = Field(default_factory=dict)


class JanitorActionRequest(BaseModel):
    """
    Payload for submitting a manual janitor action.
    """

    action: Literal["run_all", "clean_workers", "clean_jobs"]
