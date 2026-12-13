"""Private semantic inspection contract and bounded native process ownership."""

from __future__ import annotations

import re
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from shutil import rmtree
from subprocess import TimeoutExpired
from tempfile import mkdtemp
from threading import Event, Lock
from typing import Annotated, Literal

from pydantic import UUID4, BaseModel, Field, model_validator

from homesec.models.clip import Clip
from homesec.models.config import PreviewConfig, WebRTCPreviewConfig
from homesec.sources.rtsp.helper_client import (
    CaptureProtocolMismatch,
    HelperClient,
    HelperError,
    HelperMessage,
    HelperTimeoutError,
    require_capture_protocol,
)
from homesec.sources.rtsp.recording_profile import RecordingTimestampMode
from homesec.sources.rtsp.utils import bounded_rtsp_timeout

# Both native media profiles are built from the same pinned source archive.
_FFMPEG_VERSION = "8.1.3"


def select_helper_path(preview: PreviewConfig | None) -> str:
    """Use the source's existing override, including when preview is disabled."""
    if preview is not None and isinstance(preview.config, WebRTCPreviewConfig):
        return preview.config.helper_path
    return "homesec-webrtc"


class InspectionModel(BaseModel):
    model_config = {"extra": "forbid"}


class InspectionRole(InspectionModel):
    role: str = Field(min_length=1, max_length=32)
    rtsp_url: str = Field(min_length=1, max_length=8192)
    kind: Literal["metadata", "decode", "recording"] = "decode"
    backend: str = "software"
    device: str | None = None
    audio_mode: Literal["copy", "aac", "none"] = "none"
    timestamp_mode: RecordingTimestampMode = "stream"
    output_path: str | None = None


class InspectionRequest(InspectionModel):
    request_id: str
    command: Literal[
        "stop",
        "inspect_capabilities",
        "inspect_metadata",
        "inspect_decode",
        "inspect_recording",
        "inspect_completion",
        "inspect_overlap",
    ]
    root: str | None = Field(default=None, max_length=4096)
    filename: str | None = Field(default=None, max_length=255)
    report_capture_protocol: bool | None = None
    report_wallclock_aac_pre_roll: bool | None = None
    rtsp_url: str | None = Field(default=None, max_length=8192)
    operation_timeout_s: float | None = Field(default=None, gt=0, le=3600)
    connect_timeout_s: float | None = Field(default=None, gt=0, le=120)
    io_timeout_s: float | None = Field(default=None, gt=0, le=120)
    backend: str | None = None
    device: str | None = None
    sample_frames: int | None = Field(default=None, ge=1, le=32)
    audio_mode: Literal["copy", "aac", "none"] | None = None
    timestamp_mode: RecordingTimestampMode | None = None
    output_path: str | None = None
    duration_s: float | None = Field(default=None, gt=0, le=120)
    overlap_s: float | None = Field(default=None, gt=0, le=120)
    roles: list[InspectionRole] | None = Field(default=None, min_length=1, max_length=3)


class MetadataEvidence(InspectionModel):
    kind: Literal["metadata"]
    video_codec: str | None = None
    audio_codec: str | None = None
    width: int | None = Field(default=None, gt=0)
    height: int | None = Field(default=None, gt=0)
    fps: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    fps_raw: str | None = None
    audio_sample_rate: int | None = None
    audio_channels: int | None = None


class DecodeEvidence(InspectionModel):
    kind: Literal["decode"]
    frames_decoded: int = Field(ge=0)
    backend: str


class StabilitySignals(InspectionModel):
    non_monotonic_dts: int = Field(default=0, ge=0)
    queue_input_backward: int = Field(default=0, ge=0)
    dts_discontinuity: int = Field(default=0, ge=0)
    sei_truncated: int = Field(default=0, ge=0)


class RecordingEvidence(InspectionModel):
    kind: Literal["recording"]
    finalized: bool
    video_packets: int = Field(ge=0)
    audio_packets: int = Field(ge=0)
    output_bytes: int = Field(ge=0)
    signals: StabilitySignals = Field(default_factory=StabilitySignals)


class RecordingIdentity(InspectionModel):
    completion_id: UUID4
    clip_id: str = Field(min_length=1, max_length=255)
    camera_name: str = Field(min_length=1, max_length=255, pattern=r"^[^/\\\p{Cc}]+$")

    @model_validator(mode="after")
    def validate_names(self) -> RecordingIdentity:
        name = self.camera_name
        if len(name.encode()) > 255 or len(self.clip_id.encode()) > 255:
            raise ValueError("Recording identity exceeds component length")
        if re.fullmatch(r"[\w-]+", name) and re.fullmatch(r"[\w-]+", self.clip_id):
            return self
        # RTSPSource preserves a symbol-only name when sanitization would leave it empty.
        if (
            not name.strip()
            or name in {".", ".."}
            or any(c.isalnum() or c == "-" for c in name)
            or not re.fullmatch(re.escape(name) + r"_[\w-]+", self.clip_id)
        ):
            raise ValueError("Invalid recording identity")
        return self


class RecordingCompletion(InspectionModel):
    version: Literal[1]
    source_backend: Literal["rtsp"]
    identity: RecordingIdentity
    start_us: int = Field(strict=True, ge=0)
    end_us: int = Field(strict=True, ge=0, le=253_402_300_799_999_999)
    duration_us: int = Field(strict=True, ge=0)

    @model_validator(mode="after")
    def validate_clock(self) -> RecordingCompletion:
        if self.start_us + self.duration_us != self.end_us:
            raise ValueError("Inconsistent recording duration")
        return self

    def clip(self, path: Path) -> Clip:
        epoch = datetime(1970, 1, 1, tzinfo=timezone.utc)
        return Clip(
            completion_id=self.identity.completion_id,
            clip_id=self.identity.clip_id,
            camera_name=self.identity.camera_name,
            source_backend=self.source_backend,
            start_ts=epoch + timedelta(microseconds=self.start_us),
            end_ts=epoch + timedelta(microseconds=self.end_us),
            duration_s=self.duration_us / 1_000_000,
            local_path=path,
        )


class CompletionEvidence(InspectionModel):
    kind: Literal["completion"]
    completion: RecordingCompletion | None


class RoleEvidence(InspectionModel):
    role: str
    ok: bool
    error_code: str | None = None
    frames_decoded: int = 0
    video_packets: int = 0
    audio_packets: int = 0


class OverlapEvidence(InspectionModel):
    kind: Literal["overlap"]
    status: Literal["supported", "session_limit", "failed"]
    roles: list[RoleEvidence] = Field(max_length=3)


class DeviceEvidence(InspectionModel):
    backend: str
    compiled: bool
    available: bool
    reason: str | None = None


class CapabilityEvidence(InspectionModel):
    kind: Literal["capabilities"]
    library_version: str = Field(min_length=1, max_length=96, pattern=r"^[A-Za-z0-9._+ /-]+$")
    build_id: str = Field(min_length=1, max_length=96, pattern=r"^[A-Za-z0-9._+-]+$")
    decoders: list[str]
    encoders: list[str]
    parsers: list[str]
    demuxers: list[str] = Field(default_factory=list)
    muxers: list[str]
    filters: list[str]
    hwaccels: list[str]
    device: DeviceEvidence | None = None

    def baseline_ready(self) -> bool:
        return (
            self.library_version == _FFMPEG_VERSION
            and re.fullmatch(rf"ffmpeg-{re.escape(_FFMPEG_VERSION)}-[0-9a-f]{{20}}", self.build_id)
            is not None
            and {
                "h264",
                "hevc",
                "libdav1d",
                "aac",
                "aac_latm",
                "pcm_alaw",
                "pcm_mulaw",
                "opus",
                "ac3",
                "eac3",
                "alac",
                "mp2",
                "mp3",
            }.issubset(self.decoders)
            and {"aac", "libx264", "libopus"}.issubset(self.encoders)
            and {"h264", "hevc", "aac", "av1"}.issubset(self.parsers)
            and {"rtsp", "mov"}.issubset(self.demuxers)
            and {"mp4", "hls", "mpegts"}.issubset(self.muxers)
            and {
                "buffer",
                "buffersink",
                "fps",
                "scale",
                "format",
                "abuffer",
                "abuffersink",
                "aresample",
                "anull",
                "aformat",
            }.issubset(self.filters)
        )


InspectionEvidence = Annotated[
    MetadataEvidence
    | DecodeEvidence
    | RecordingEvidence
    | OverlapEvidence
    | CapabilityEvidence
    | CompletionEvidence,
    Field(discriminator="kind"),
]


class InspectionReply(HelperMessage):
    model_config = {"extra": "forbid"}
    inspection_version: int | None = None
    capture_protocol_version: int | None = None
    recording_completion_version: int | None = None
    wallclock_aac_pre_roll: bool = False
    inspection: InspectionEvidence | None = None


class InspectionFailure(HelperError):
    """Stable secret-safe local/native failure."""

    def __init__(self, code: str, *, terminal: bool = False) -> None:
        # Do not expose arbitrary helper strings through setup responses or logs.
        safe_codes = {
            CaptureProtocolMismatch.code,
            "local_capability_unavailable",
            "local_hardware_unavailable",
            "timeout",
            "authentication_failed",
            "connection_failed",
            "no_video",
            "invalid_video",
            "profile_validation_failed",
            "recording_completion_invalid",
            "recording_file_invalid",
            "session_limit",
            "cancelled",
            "helper_failure",
            "cleanup_failed",
        }
        self.code = code if code in safe_codes else "helper_failure"
        self.terminal = terminal
        message = (
            CaptureProtocolMismatch.message
            if self.code == CaptureProtocolMismatch.code
            else f"Native inspection: {self.code}"
        )
        super().__init__(message)


def inspect_completed_clip(
    path: Path, *, root: Path, helper_path: str = "homesec-webrtc"
) -> Clip | None:
    """Read a local final MP4. Unmarked files are outside native recovery."""
    root = root.absolute()
    if path.absolute().parent != root or path.suffix != ".mp4":
        raise InspectionFailure("recording_file_invalid")
    with InspectionGroup(helper_path=helper_path, total_timeout_s=3.0) as group:
        evidence = group.request(
            "inspect_completion", timeout_s=3.0, root=str(root), filename=path.name
        )
    if not isinstance(evidence, CompletionEvidence):
        raise InspectionFailure("helper_failure")
    return evidence.completion.clip(path) if evidence.completion else None


class InspectionGroup:
    """One finite helper lifetime, including camera work and private trial writers.

    Cancellation is callable from another thread. Closing/reaping the helper precedes
    temporary-directory removal, so an abandoned worker cannot open another input.
    """

    CLEANUP_BUDGET_S = 0.8
    # Reserve space inside the IPC deadline for native input/role teardown and the reply.
    _REPLY_BUDGET_S = 0.25
    _OVERLAP_REPLY_BUDGET_S = 0.45

    def __init__(
        self,
        *,
        helper_path: str = "homesec-webrtc",
        total_timeout_s: float,
        connect_timeout_s: float = 5.0,
        io_timeout_s: float = 5.0,
    ) -> None:
        self._helper_path = helper_path
        self._total_timeout_s = max(0.1, total_timeout_s)
        # Zero disables the per-phase timeout. The operation deadline still applies.
        self._connect_timeout_s = bounded_rtsp_timeout(connect_timeout_s)
        self._io_timeout_s = bounded_rtsp_timeout(io_timeout_s)
        self._deadline: float | None = None
        self._cancelled = Event()
        self._closed = False
        self._terminal_code: str | None = None
        self._lock = Lock()
        self._helper: HelperClient[InspectionRequest, InspectionReply] | None = None
        self._trial: Path | None = None
        self.wallclock_aac_pre_roll = False

    def __enter__(self) -> InspectionGroup:
        self._deadline = time.monotonic() + self._total_timeout_s
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()

    def cancel(self) -> None:
        self._cancelled.set()
        self.close()

    def close(self) -> None:
        with self._lock:
            self._closed = True
            helper = self._helper
            if helper is not None:
                try:
                    helper.stop(timeout_s=self.CLEANUP_BUDGET_S)
                except HelperError as exc:
                    # Keep artifacts owned if an actual writer could still be alive.
                    self._terminal_code = "cleanup_failed"
                    raise InspectionFailure("cleanup_failed", terminal=True) from exc
                self._helper = None
            if self._trial is not None:
                try:
                    rmtree(self._trial.parent)
                except FileNotFoundError:
                    pass
                except OSError as exc:
                    self._terminal_code = "cleanup_failed"
                    raise InspectionFailure("cleanup_failed", terminal=True) from exc
                self._trial = None

    def trial_path(self) -> Path:
        with self._lock:
            self._check_remaining()
            if self._trial is None:
                # Only explicit close may remove this directory after a failed reap.
                self._trial = Path(mkdtemp(prefix="homesec-native-inspection-")) / "trial.mp4"
            return self._trial

    def release_trial(self) -> None:
        """Release a completed trial for reuse. A closing owner handles its own artifacts."""
        with self._lock:
            if not self._closed and self._trial is not None:
                self._trial.unlink(missing_ok=True)

    def _check_remaining(self) -> float:
        if self._cancelled.is_set():
            raise InspectionFailure("cancelled", terminal=True)
        if self._closed:
            raise InspectionFailure(self._terminal_code or "cancelled", terminal=True)
        if self._deadline is None:
            self._deadline = time.monotonic() + self._total_timeout_s
        remaining = self._deadline - time.monotonic() - self.CLEANUP_BUDGET_S
        if remaining <= 0:
            raise InspectionFailure("timeout", terminal=True)
        return remaining

    def _verify_capture_helper(
        self, helper: HelperClient[InspectionRequest, InspectionReply]
    ) -> None:
        try:
            ready = helper.wait_ready(min(2.0, self._check_remaining()))
        except HelperTimeoutError:
            raise
        except HelperError as exc:
            # Clap exits with a usage error when a historical binary does not recognize --inspect.
            try:
                exit_code = helper.process.wait(timeout=0.1)
            except TimeoutExpired:
                exit_code = None
            if exit_code == 2:
                raise InspectionFailure(CaptureProtocolMismatch.code, terminal=True) from exc
            raise
        if not ready.ok:
            raise InspectionFailure("local_capability_unavailable", terminal=True)
        if ready.inspection_version != 1:
            raise InspectionFailure(CaptureProtocolMismatch.code, terminal=True)
        # Old supervisors accept the original strict ready payload. Negotiate the
        # capture contract on a camera-free request before any RTSP operation.
        proof = helper.request(
            "inspect_capabilities",
            timeout_s=min(2.0, self._check_remaining()),
            report_capture_protocol=True,
            report_wallclock_aac_pre_roll=True,
        )
        if not proof.ok:
            raise InspectionFailure(proof.error_code or "helper_failure", terminal=True)
        try:
            require_capture_protocol(
                proof.capture_protocol_version, proof.recording_completion_version
            )
        except CaptureProtocolMismatch as exc:
            raise InspectionFailure(exc.code, terminal=True) from exc
        if (
            not isinstance(proof.inspection, CapabilityEvidence)
            or not proof.inspection.baseline_ready()
        ):
            raise InspectionFailure("local_capability_unavailable", terminal=True)
        self.wallclock_aac_pre_roll = proof.wallclock_aac_pre_roll

    def request(self, command: str, *, timeout_s: float, **fields: object) -> InspectionEvidence:
        try:
            with self._lock:
                remaining = self._check_remaining()
                if self._helper is None:
                    self._helper = HelperClient(
                        [self._helper_path, "--inspect"],
                        request_model=InspectionRequest,
                        reply_model=InspectionReply,
                        context="Inspection",
                    )
                    try:
                        self._verify_capture_helper(self._helper)
                    except (OSError, HelperError):
                        self._closed = True
                        raise
                helper = self._helper
                remaining = min(timeout_s, self._check_remaining())
            # Release the owner lock while waiting, so cancellation can kill native work.
            shared: dict[str, object] = {}
            if command != "inspect_capabilities":
                reply_budget = (
                    self._OVERLAP_REPLY_BUDGET_S
                    if command == "inspect_overlap"
                    else self._REPLY_BUDGET_S
                )
                operation_timeout = min(120.0, remaining - min(reply_budget, remaining / 2))
                shared = {
                    "operation_timeout_s": operation_timeout,
                    "connect_timeout_s": min(self._connect_timeout_s, operation_timeout),
                    "io_timeout_s": min(self._io_timeout_s, operation_timeout),
                }
            reply = helper.request(command, timeout_s=remaining, **shared, **fields)
            if not reply.ok:
                raise InspectionFailure(reply.error_code or "helper_failure")
            expected_evidence = {
                "inspect_capabilities": CapabilityEvidence,
                "inspect_metadata": MetadataEvidence,
                "inspect_decode": DecodeEvidence,
                "inspect_recording": RecordingEvidence,
                "inspect_completion": CompletionEvidence,
                "inspect_overlap": OverlapEvidence,
            }.get(command)
            if (
                reply.inspection is None
                or expected_evidence is None
                or not isinstance(reply.inspection, expected_evidence)
            ):
                raise InspectionFailure("helper_failure")
            return reply.inspection
        except (OSError, HelperError) as exc:
            fatal = (
                not isinstance(exc, InspectionFailure)
                or exc.terminal
                or exc.code
                in {
                    "helper_failure",
                    "cancelled",
                    "cleanup_failed",
                }
            )
            if fatal:
                self._terminal_code = (
                    exc.code
                    if isinstance(exc, InspectionFailure)
                    else "timeout"
                    if isinstance(exc, HelperTimeoutError)
                    else "helper_failure"
                )
                self.close()
            if isinstance(exc, InspectionFailure):
                raise
            raise InspectionFailure(self._terminal_code or "helper_failure", terminal=True) from exc
