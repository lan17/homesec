"""Source-owned consumers of one bounded Rust media helper.

Only control, observations, and completed file paths cross the Python boundary.
Consumer teardown detaches that consumer; the source owns process teardown.
"""

from __future__ import annotations

import logging
import re
import subprocess
import uuid
from collections.abc import Callable
from pathlib import Path
from threading import Event, RLock
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from homesec.models.clip import Clip
from homesec.models.config import WebRTCPreviewConfig
from homesec.sources.rtsp.admission import CameraSessionAdmission
from homesec.sources.rtsp.helper_client import (
    CaptureProtocolMismatch,
    HelperCancelledError,
    HelperClient,
    HelperError,
    HelperTimeoutError,
    require_capture_protocol,
)
from homesec.sources.rtsp.inspection import RecordingCompletion
from homesec.sources.rtsp.motion_input import MotionObservation
from homesec.sources.rtsp.recorder import RecordingHandle
from homesec.sources.rtsp.recording_profile import (
    MAX_PRE_ROLL_S,
    RecordingProfile,
    RecordingTimestampMode,
    can_share_recording,
)
from homesec.sources.rtsp.rust_motion import (
    _HardwareBackend,
    _MotionBackend,
    _MotionReply,
    _MotionSettings,
)
from homesec.sources.rtsp.utils import bounded_rtsp_timeout
from homesec.sources.rtsp.webrtc_publisher import (
    _HelperClient,
    _HelperMessage,
    _PreviewHelper,
    _PreviewSettings,
)

logger = logging.getLogger(__name__)
_RECORDING_STARTUP_TIMEOUT_S = 10.0
_RECORDING_ERROR_CODE = re.compile(r"[a-z][a-z0-9_]{0,63}")


def _recording_reason(code: str | None, fallback: str) -> str:
    return code if code is not None and _RECORDING_ERROR_CODE.fullmatch(code) else fallback


class _SharedRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    request_id: str = Field(max_length=128)
    command: Literal[
        "start",
        "offer",
        "renew",
        "close",
        "status",
        "stop_preview",
        "stop",
        "start_motion",
        "read_motion",
        "discard_frame",
        "stop_motion",
        "start_recording",
        "stop_recording",
        "recording_status",
    ]
    rtsp_url: str | None = Field(default=None, min_length=1, max_length=16 * 1024)
    preview_settings: _PreviewSettings | None = None
    session_id: str | None = Field(default=None, max_length=128)
    sdp: str | None = Field(default=None, max_length=48_000)
    lease_seconds: float | None = Field(default=None, gt=0, le=86400)
    lease_expires_at: float | None = Field(default=None, gt=0)
    motion_config: _MotionSettings | None = None
    motion_id: str | None = Field(default=None, min_length=1, max_length=128)
    backend: _HardwareBackend | None = None
    device: str | None = Field(default=None, min_length=1, max_length=4096)
    pre_roll_s: float | None = Field(default=None, ge=0, le=MAX_PRE_ROLL_S)
    frame_queue_size: int | None = Field(default=None, ge=1)
    connect_timeout_s: float | None = Field(default=None, gt=0, le=120)
    io_timeout_s: float | None = Field(default=None, gt=0, le=120)
    wait_timeout_s: float | None = Field(default=None, ge=0, le=120)
    threshold: float | None = Field(default=None, ge=0)
    recording_id: str | None = Field(default=None, min_length=1, max_length=128)
    completion_camera: str | None = Field(default=None, min_length=1, max_length=255)
    output_path: str | None = Field(default=None, min_length=1, max_length=16 * 1024)
    audio_mode: Literal["copy", "aac", "none"] | None = None
    timestamp_mode: RecordingTimestampMode | None = None
    use_pre_roll: bool | None = None
    repair_small_stream_dts: bool | None = None
    report_finalized: bool | None = None

    @model_validator(mode="after")
    def require_fields(self) -> _SharedRequest:
        if self.command == "start" and self.rtsp_url is None:
            raise ValueError("Preview startup requires an RTSP input")
        if self.preview_settings is not None and (self.command != "start" or self.rtsp_url is None):
            raise ValueError("Native preview settings require an RTSP input")
        if self.command in ("start_motion", "start_recording") and not self.rtsp_url:
            raise ValueError("Media startup requires an input")
        if self.backend is not None and self.command != "start_motion":
            raise ValueError("Only motion startup can select a decoder")
        if self.device is not None and self.backend is None:
            raise ValueError("A motion device requires a hardware decoder")
        if self.pre_roll_s is not None and self.command != "start_motion":
            raise ValueError("Only motion startup can configure a pre-roll buffer")
        if self.use_pre_roll is not None and self.command != "start_recording":
            raise ValueError("Only recording startup can request pre-roll")
        if self.command == "start_motion" and any(
            value is None
            for value in (
                self.motion_config,
                self.frame_queue_size,
                self.connect_timeout_s,
                self.io_timeout_s,
            )
        ):
            raise ValueError("Motion startup requires validated settings")
        if self.command in ("read_motion", "discard_frame") and self.wait_timeout_s is None:
            raise ValueError("Frame consumption requires a deadline")
        if self.command == "read_motion" and self.threshold is None:
            raise ValueError("Motion consumption requires a threshold")
        if self.command in ("start_recording", "stop_recording", "recording_status"):
            if self.recording_id is None:
                raise ValueError("Recording commands require an owner")
        if self.command == "start_recording" and any(
            value is None
            for value in (
                self.output_path,
                self.completion_camera,
                self.audio_mode,
                self.connect_timeout_s,
                self.io_timeout_s,
            )
        ):
            raise ValueError("Recording startup requires an output and selected profile")
        if self.command in ("offer", "renew", "close") and not self.session_id:
            raise ValueError("Peer commands require a session")
        if self.command == "offer" and not self.sdp:
            raise ValueError("Negotiation requires an offer")
        if self.command in ("offer", "renew") and self.lease_seconds is None:
            raise ValueError("Peer authorization requires a lease")
        return self


class _SharedReply(_HelperMessage):
    recording_id: str | None = None
    motion_id: str | None = None
    motion_hardware_decode: bool = False
    motion_backend: _MotionBackend | None = None
    observation: MotionObservation | None = None
    frame_available: bool = False
    recording_active: bool | None = None
    recording_finished: bool = False
    recording_finalized: bool = False
    recording_clock_selection: bool = False
    recording_pre_roll: bool = False
    wallclock_aac_pre_roll: bool = False
    capture_protocol_version: int | None = None
    recording_completion_version: int | None = None
    recording_completion: RecordingCompletion | None = None

    def supports_shared_recording(self, profile: RecordingProfile) -> bool:
        return not profile.uses_compatible_input or (
            self.recording_pre_roll and self.wallclock_aac_pre_roll
        )


class SharedMediaSession:
    """One lazy helper per source, with independently detachable consumers."""

    def __init__(
        self,
        *,
        helper_path: str,
        preview_config: WebRTCPreviewConfig | None,
        connect_timeout_s: float = 10.0,
        io_timeout_s: float = 10.0,
    ) -> None:
        self._connect_timeout_s = connect_timeout_s
        self._io_timeout_s = io_timeout_s
        self._args = [helper_path, "--shared"]
        if preview_config is not None and preview_config.advertised_ip is not None:
            self._args.extend(
                [
                    "--advertised-ip",
                    preview_config.advertised_ip,
                    "--udp-port-start",
                    str(preview_config.udp_port_start),
                    "--udp-port-end",
                    str(preview_config.udp_port_end),
                    "--max-viewers",
                    str(preview_config.max_viewers),
                    "--negotiation-timeout-s",
                    str(preview_config.negotiation_timeout_s),
                    "--max-session-duration-s",
                    str(preview_config.max_session_duration_s),
                ]
            )
        self._lock = RLock()
        self._motion_lock = RLock()
        self._preview_lock = RLock()
        self._helper: HelperClient[_SharedRequest, _SharedReply] | None = None
        self._ready: _SharedReply | None = None
        self._motion: _SharedMotionClient | None = None
        self._pre_roll: tuple[RecordingProfile, float] | None = None
        self._preview: _SharedPreviewClient | None = None
        self._closed = False
        self._retiring = False

    def configure_pre_roll(self, profile: RecordingProfile, seconds: float) -> None:
        """Select the negotiated recording profile to buffer at motion startup."""
        with self._lock:
            self._pre_roll = (profile, seconds) if seconds > 0 else None

    def _configure_shared_input(
        self, fields: dict[str, object], ready: _SharedReply
    ) -> tuple[RecordingProfile, float] | None:
        # Preview may open the input first. Every consumer must select the
        # same clock and DTS policy before the first RTSP open.
        with self._lock:
            pre_roll = self._pre_roll
        if pre_roll is None or fields.get("rtsp_url") != pre_roll[0].input_url:
            return None
        profile, _ = pre_roll
        if not ready.recording_pre_roll or not ready.supports_shared_recording(profile):
            logger.warning("RTSP helper lacks pre-roll support. Recording will start live.")
            return None
        if profile.timestamp_mode == "wallclock":
            fields["timestamp_mode"] = "wallclock"
        elif profile.uses_compatible_input:
            fields["repair_small_stream_dts"] = True
        return pre_roll

    def _can_use_pre_roll(
        self, helper: HelperClient[_SharedRequest, _SharedReply], profile: RecordingProfile
    ) -> bool:
        with self._lock:
            motion = self._motion
            return (
                motion is not None
                and motion.helper is helper
                and not motion.stopped
                and motion.pre_roll_profile == profile
            )

    def _message(self, message: _SharedReply) -> None:
        if message.event != "frame":
            return
        with self._lock:
            if self._closed or self._retiring:
                return
            motion = self._motion
        if (
            motion is not None
            and not motion.stopped
            and message.motion_id in (None, motion.motion_id)
        ):
            motion.callback(_MotionReply.model_validate(message.model_dump()))

    def _client(self) -> tuple[HelperClient[_SharedRequest, _SharedReply], _SharedReply]:
        expired: HelperClient[_SharedRequest, _SharedReply] | None = None
        with self._lock:
            if self._closed:
                raise HelperError("Media source has stopped")
            if self._retiring and self._helper is not None and self._helper.process.poll() is None:
                raise HelperError("Media owner teardown has not completed")
            if self._helper is not None and self._helper.process.poll() is not None:
                expired = self._helper
                self._helper = None
                self._ready = None
                self._retiring = False
                if self._motion is not None and self._motion.helper is expired:
                    self._motion.stopped = True
                    self._motion = None
        if expired is not None:
            expired.stop()
        with self._lock:
            if self._closed:
                raise HelperError("Media source has stopped")
            if self._retiring:
                raise HelperError("Media owner teardown has not completed")
            if self._helper is None:
                helper = HelperClient(
                    self._args,
                    request_model=_SharedRequest,
                    reply_model=_SharedReply,
                    on_message=self._message,
                    context="Media",
                )
                try:
                    ready = helper.wait_ready(timeout_s=5.0)
                    require_capture_protocol(
                        ready.capture_protocol_version, ready.recording_completion_version
                    )
                except HelperError:
                    helper.stop()
                    raise
                self._helper = helper
                self._ready = ready
            assert self._ready is not None
            return self._helper, self._ready

    def _retire(self, helper: HelperClient[_SharedRequest, _SharedReply]) -> bool:
        """Resolve lost recording ownership by retiring its private process."""
        with self._lock:
            if self._helper is helper:
                self._retiring = True
        # Reader callbacks need the owner lock; process teardown must not hold it.
        try:
            helper.stop()
        except (OSError, HelperError, subprocess.TimeoutExpired):
            pass
        dead = helper.process.poll() is not None
        if dead:
            with self._lock:
                if self._helper is helper:
                    self._helper = None
                    self._ready = None
                    self._retiring = False
                if self._motion is not None and self._motion.helper is helper:
                    self._motion.stopped = True
                    self._motion = None
            with self._preview_lock:
                if self._preview is not None and self._preview.helper is helper:
                    self._preview.stopped = True
                    self._preview = None
        return dead

    def motion_client(self, callback: Callable[[_MotionReply], None]) -> _SharedMotionClient:
        with self._motion_lock:
            helper, ready = self._client()
            with self._lock:
                previous = self._motion
            if previous is not None:
                previous.stop()
            client = _SharedMotionClient(self, helper, ready, callback)
            with self._lock:
                self._motion = client
            return client

    def preview_client(self, args: list[str]) -> _PreviewHelper:
        try:
            helper, ready = self._client()
        except CaptureProtocolMismatch:
            raise
        except (OSError, HelperError):
            with self._lock:
                if self._closed or self._retiring:
                    raise HelperError("Media source is unavailable") from None
            # Older installations retain the established standalone preview behavior.
            return _HelperClient(args)
        with self._preview_lock:
            if self._preview is not None:
                self._preview.stop()
            client = _SharedPreviewClient(self, helper, ready)
            self._preview = client
            return client

    def shutdown(self) -> None:
        with self._lock:
            self._closed = True
            helper = self._helper
        if helper is not None:
            if not self._retire(helper):
                raise HelperError("Media source teardown was not confirmed")


class _SharedMotionClient:
    def __init__(
        self,
        owner: SharedMediaSession,
        helper: HelperClient[_SharedRequest, _SharedReply],
        ready: _SharedReply,
        callback: Callable[[_MotionReply], None],
    ) -> None:
        self.owner = owner
        self.helper = helper
        self.ready = ready
        self.callback = callback
        self.motion_id = uuid.uuid4().hex
        self.pre_roll_profile: RecordingProfile | None = None
        self.stopped = False

    @property
    def process(self) -> subprocess.Popen[bytes]:
        return self.helper.process

    def wait_ready(self, timeout_s: float) -> _MotionReply:
        return _MotionReply.model_validate(self.ready.model_dump())

    def request(self, command: str, *, timeout_s: float = 2.0, **fields: object) -> _MotionReply:
        return self.request_cancellable(command, timeout_s=timeout_s, cancel_event=None, **fields)

    def request_cancellable(
        self,
        command: str,
        *,
        timeout_s: float,
        cancel_event: Event | None,
        **fields: object,
    ) -> _MotionReply:
        command = "start_motion" if command == "start" else command
        fields["motion_id"] = self.motion_id
        with self.owner._motion_lock:
            with self.owner._lock:
                if self.stopped or self.owner._motion is not self:
                    raise HelperError("Motion consumer has stopped")
            if command == "start_motion":
                profile = None
                pre_roll = self.owner._configure_shared_input(fields, self.ready)
                if pre_roll is not None:
                    profile, seconds = pre_roll
                    fields.update(pre_roll_s=seconds, audio_mode=profile.audio_mode)
                response = self.helper.request_cancellable(
                    command, timeout_s=timeout_s, cancel_event=cancel_event, **fields
                )
                reply = _MotionReply.model_validate(response.model_dump())
                if response.ok:
                    with self.owner._lock:
                        self.pre_roll_profile = profile
                    if profile is not None and profile.uses_compatible_input:
                        reply.recording_startup_timeout_s = _RECORDING_STARTUP_TIMEOUT_S
                return reply
        # Consuming a frame may wait on slow detection. Keep cancellation free
        # to detach it; the native owner ID rejects a delayed old dispatch.
        response = self.helper.request_cancellable(
            command, timeout_s=timeout_s, cancel_event=cancel_event, **fields
        )
        return _MotionReply.model_validate(response.model_dump())

    def stop(self) -> None:
        with self.owner._motion_lock:
            with self.owner._lock:
                self.stopped = True
                if self.owner._motion is not self:
                    return
            try:
                response = self.helper.request(
                    "stop_motion", timeout_s=0.5, motion_id=self.motion_id
                )
            except HelperError:
                if self.helper.process.poll() is None:
                    # Retain the owner until detach or process death is confirmed.
                    # An ordinary motion failure must not kill an active recorder.
                    raise
            else:
                if not response.ok:
                    raise HelperError("Motion detach was not confirmed")
            with self.owner._lock:
                if self.owner._motion is self:
                    self.owner._motion = None


class _SharedPreviewClient:
    shares_camera_input = True

    def __init__(
        self,
        owner: SharedMediaSession,
        helper: HelperClient[_SharedRequest, _SharedReply],
        ready: _SharedReply,
    ) -> None:
        self.owner = owner
        self.helper = helper
        self.ready = ready
        self.stopped = False

    @property
    def process(self) -> subprocess.Popen[bytes]:
        return self.helper.process

    def wait_ready(self, timeout_s: float) -> _HelperMessage:
        # A shared native worker can retry a busy port when preview starts.
        if self.ready.media_port is None and not self.ready.native_preview:
            raise HelperError("Preview helper did not become ready")
        return self.ready

    def request(self, command: str, *, timeout_s: float = 2.0, **fields: object) -> _HelperMessage:
        # Dispatch and reply belong to the same preview lifetime as startup and
        # detach. Recording and motion use this transport independently of the lock.
        with self.owner._preview_lock:
            if self.stopped or self.owner._preview is not self:
                raise HelperError("Preview consumer has stopped")
            if command == "start" and "rtsp_url" in fields:
                fields.setdefault("connect_timeout_s", self.owner._connect_timeout_s)
                fields.setdefault("io_timeout_s", self.owner._io_timeout_s)
                preview = fields.get("preview_settings")
                if not (isinstance(preview, _PreviewSettings) and preview.isolated_input):
                    self.owner._configure_shared_input(fields, self.ready)
            return self.helper.request(command, timeout_s=timeout_s, **fields)

    def stop(self) -> None:
        with self.owner._preview_lock:
            self.stopped = True
            if self.owner._preview is not self:
                return
            try:
                response = self.helper.request("stop_preview", timeout_s=1.0)
            except HelperError:
                if self.helper.process.poll() is not None:
                    self.owner._preview = None
                    return
                # Keep ownership so a successor cannot race an input whose stop
                # was never acknowledged. Recording keeps its healthy process.
                raise
            if not response.ok:
                raise HelperError("Preview detach was not confirmed")
            self.owner._preview = None


class _NativeRecordingHandle:
    def __init__(
        self,
        owner: NativeRecorder,
        session: SharedMediaSession,
        helper: HelperClient[_SharedRequest, _SharedReply],
        recording_id: str,
        output_file: Path,
    ) -> None:
        self.owner = owner
        self.session = session
        self.helper = helper
        self.recording_id = recording_id
        self.output_file = output_file
        self.clip: Clip | None = None
        self.exit_code: int | None = None
        self.finalized: bool | None = None

    def accept_completion(self, reply: _SharedReply) -> bool:
        completion = reply.recording_completion
        if not reply.ok or not reply.recording_finalized or completion is None:
            return False
        identity = completion.identity
        if (
            str(identity.completion_id) != self.recording_id
            or identity.clip_id != self.output_file.stem
            or identity.camera_name != self.owner.camera_name
        ):
            return False
        self.clip = completion.clip(self.output_file)
        return True

    def status(self, *, timeout_s: float = 2.0) -> _SharedReply:
        reply = self.helper.request(
            "recording_status", recording_id=self.recording_id, timeout_s=timeout_s
        )
        if reply.recording_id != self.recording_id:
            raise HelperError("Recording status did not identify the requested owner")
        return reply

    def input_detached(self) -> bool:
        if self.helper.process.poll() is not None:
            return True
        try:
            return self.status(timeout_s=0.5).recording_active is False
        except HelperError:
            return self.helper.process.poll() is not None

    @property
    def pid(self) -> int:
        return self.helper.process.pid

    @property
    def returncode(self) -> int | None:
        return self.exit_code if self.exit_code is not None else self.helper.process.poll()


class NativeRecorder:
    """Use the camera's shared input when eligible, or own one input per clip."""

    def __init__(
        self,
        *,
        session: SharedMediaSession | None,
        camera_name: str,
        helper_path: str,
        connect_timeout_s: float,
        io_timeout_s: float,
        stop_event: Event | None = None,
        admission: CameraSessionAdmission | None = None,
    ) -> None:
        self._session = session
        self.camera_name = camera_name
        self._admission = admission
        self._helper_path = helper_path
        self._stop_event = stop_event if stop_event is not None else Event()
        self._connect_timeout_s = bounded_rtsp_timeout(connect_timeout_s)
        self._io_timeout_s = bounded_rtsp_timeout(io_timeout_s)
        self._profile: RecordingProfile | None = None
        self._shareable = False
        self._shared_failed = False
        self._codecs: tuple[str | None, str | None] | None = None
        self._uncertain: dict[str, _NativeRecordingHandle] = {}
        self.failure_reason: str | None = None

    def configure_profile(
        self,
        profile: RecordingProfile,
        *,
        video_codec: str | None,
        audio_codec: str | None,
        shared_pre_roll: bool = False,
    ) -> bool:
        codecs = (video_codec, audio_codec)
        if self._profile != profile or self._codecs != codecs:
            self._shared_failed = False
        self._codecs = codecs
        self._profile = profile
        self._shareable = can_share_recording(
            profile, video_codec, audio_codec, shared_pre_roll=shared_pre_roll
        )
        return self._session is not None and self._shareable

    def start(
        self, output_file: Path, stderr_log: Path, *, use_pre_roll: bool = False
    ) -> RecordingHandle | None:
        self.failure_reason = None
        profile = self._profile
        if self._stop_event.is_set():
            return None
        if profile is None:
            self.failure_reason = "recording_profile_unavailable"
            return None
        if not self._resolve_uncertain():
            self.failure_reason = "recording_owner_unconfirmed"
            return None
        if self._output_exists(output_file):
            self.failure_reason = "recording_path_exists"
            return None
        if self._session is not None and self._shareable and not self._shared_failed:
            handle, retryable = self._start_on(
                self._session, profile, output_file, use_pre_roll=use_pre_roll
            )
            if handle is not None:
                return handle
            if self._stop_event.is_set():
                return None
            if not retryable:
                return None
            if self._output_exists(output_file):
                # A failed writer may have reserved this path. Try the compatible
                # reader on the next fresh path without overwriting the partial.
                self._shared_failed = self.failure_reason not in (
                    "camera_session_budget_exceeded",
                    "recording_path_exists",
                )
                return None
            logger.info(
                "Using separate native recording input",
                extra={"event_type": "recording_backend_fallback", "reason": "shared_unavailable"},
            )
        session = SharedMediaSession(helper_path=self._helper_path, preview_config=None)
        budget_fallback = self.failure_reason == "camera_session_budget_exceeded"
        handle, _ = self._start_on(session, profile, output_file, fallback=budget_fallback)
        # Pin the alternative only once it actually starts a writer. A saturated
        # camera or a temporary transport failure must leave sharing retryable.
        self._shared_failed = handle is not None and not budget_fallback
        return handle

    @staticmethod
    def _output_exists(output_file: Path) -> bool:
        partial = output_file.with_name(output_file.name + ".partial")
        if any(path.exists() or path.is_symlink() for path in (output_file, partial)):
            logger.warning(
                "Recording output already exists; retrying requires a new path",
                extra={"recording_id": output_file.name},
            )
            return True
        return False

    def _start_on(
        self,
        session: SharedMediaSession,
        profile: RecordingProfile,
        output_file: Path,
        *,
        fallback: bool = False,
        use_pre_roll: bool = False,
    ) -> tuple[_NativeRecordingHandle | None, bool]:
        try:
            helper, ready = session._client()
        except CaptureProtocolMismatch as exc:
            self.failure_reason = exc.code
            logger.error("%s", exc)
            return None, False
        except (OSError, HelperError):
            self.failure_reason = "recording_worker_unavailable"
            return None, True
        independent = session is not self._session
        if not independent and not ready.supports_shared_recording(profile):
            # The executable may have changed since preflight. Preserve the
            # negotiated clock and conversion in a separate live writer.
            self.failure_reason = "shared_recording_unavailable"
            return None, True
        handle = _NativeRecordingHandle(self, session, helper, str(uuid.uuid4()), output_file)
        if profile.timestamp_mode == "wallclock" and not ready.recording_clock_selection:
            self._settle(handle, False)
            self.failure_reason = "recording_clock_unavailable"
            return None, False
        if self._admission is not None and not self._admission.acquire(
            handle,
            role="recording",
            shared_url=None if independent else profile.input_url,
            fallback=fallback,
        ):
            if independent:
                self._settle(handle, False)
            self.failure_reason = "camera_session_budget_exceeded"
            return None, False
        compatible_input = independent or profile.uses_compatible_input
        repair_small_stream_dts = compatible_input and profile.timestamp_mode == "stream"
        startup_timeout_s = self._connect_timeout_s + self._io_timeout_s
        if compatible_input:
            startup_timeout_s = max(startup_timeout_s, _RECORDING_STARTUP_TIMEOUT_S)
        use_pre_roll = use_pre_roll and session._can_use_pre_roll(helper, profile)
        try:
            response = helper.request_cancellable(
                "start_recording",
                timeout_s=startup_timeout_s + 1.0,
                cancel_event=self._stop_event,
                recording_id=handle.recording_id,
                completion_camera=self.camera_name,
                rtsp_url=profile.input_url,
                output_path=str(output_file.absolute()),
                audio_mode=profile.audio_mode,
                timestamp_mode=profile.timestamp_mode,
                use_pre_roll=use_pre_roll or None,
                repair_small_stream_dts=repair_small_stream_dts or None,
                connect_timeout_s=self._connect_timeout_s,
                io_timeout_s=self._io_timeout_s,
            )
            if response.ok and response.recording_active is True:
                self.failure_reason = None
                return handle, False
            self.failure_reason = _recording_reason(response.error_code, "recording_start_failed")
        except HelperCancelledError:
            self.failure_reason = None
        except HelperTimeoutError:
            self.failure_reason = "recording_start_timeout"
        except HelperError:
            self.failure_reason = "recording_worker_unavailable"
        # A lost or cancelled startup reply may still have allocated a writer.
        closed, finalized, _ = self._request_stop(handle, timeout_s=2.0)
        if closed is None:
            self._uncertain[handle.recording_id] = handle
            self._resolve_uncertain()
            return None, False
        self._settle(handle, finalized, input_closed=closed)
        if finalized:
            self.failure_reason = None
            return handle, False
        # Without admission evidence, never open another reader alongside a still-closing one.
        return None, closed or self._admission is not None

    @staticmethod
    def _request_stop(
        handle: _NativeRecordingHandle, *, timeout_s: float
    ) -> tuple[bool | None, bool, str | None]:
        # None means writer ownership is unresolved. False means the writer has
        # finished but its physical input is still retiring.
        response = None
        unconfirmed = "recording_worker_unavailable"
        try:
            try:
                response = handle.helper.request(
                    "stop_recording",
                    recording_id=handle.recording_id,
                    report_finalized=True,
                    timeout_s=timeout_s,
                )
            except HelperTimeoutError:
                # A lost stop reply or delayed reader can hide a finished (even failed) writer.
                unconfirmed = "recording_stop_timeout"
                response = handle.status(timeout_s=0.5)
        except HelperError:
            pass
        if response is not None:
            if response.recording_id != handle.recording_id:
                return None, False, "recording_owner_unconfirmed"
            finalized = handle.accept_completion(response)
            if response.recording_active is False or (
                response.recording_active is True and (response.recording_finished or finalized)
            ):
                reason = (
                    None
                    if finalized
                    else _recording_reason(response.error_code, "recording_finalize_failed")
                )
                return response.recording_active is False, finalized, reason
            unconfirmed = _recording_reason(response.error_code, unconfirmed)
        return True if handle.helper.process.poll() is not None else None, False, unconfirmed

    def _settle(
        self, handle: _NativeRecordingHandle, finalized: bool, *, input_closed: bool = True
    ) -> None:
        handle.exit_code = 0 if finalized else 1
        handle.finalized = finalized
        if handle.session is not self._session and not handle.session._retire(handle.helper):
            self._uncertain[handle.recording_id] = handle
        elif self._admission is not None:
            if handle.session is self._session and not input_closed:
                self._admission.retain_until_detached(handle, handle.input_detached)
            else:
                self._admission.release(handle)

    def _resolve_uncertain(self) -> bool:
        for recording_id, handle in tuple(self._uncertain.items()):
            if not handle.session._retire(handle.helper):
                return False
            if handle.finalized is None:
                handle.exit_code = 1
                handle.finalized = False
            self._uncertain.pop(recording_id, None)
            if self._admission is not None:
                self._admission.release(handle)
        return True

    def shutdown(self) -> None:
        if not self._resolve_uncertain():
            raise HelperError("Recording owner teardown was not confirmed")

    def _check_handle(self, handle: RecordingHandle) -> _NativeRecordingHandle:
        if not isinstance(handle, _NativeRecordingHandle) or handle.owner is not self:
            raise TypeError("Recording handle belongs to another recorder")
        return handle

    def stop(self, proc: RecordingHandle, output_file: Path | None) -> bool:
        handle = self._check_handle(proc)
        if handle.finalized is not None:
            return handle.finalized
        closed, finalized, self.failure_reason = self._request_stop(handle, timeout_s=5.0)
        if closed is not None:
            self._settle(handle, finalized, input_closed=closed)
        else:
            handle.exit_code = 1
            self._uncertain[handle.recording_id] = handle
            self._resolve_uncertain()
        if not finalized:
            self._shared_failed = handle.session is self._session
        return finalized

    def completed_clip(self, proc: RecordingHandle) -> Clip | None:
        return self._check_handle(proc).clip

    def is_alive(self, proc: RecordingHandle) -> bool:
        handle = self._check_handle(proc)
        self.failure_reason = None
        if handle.exit_code == 0:
            return False
        if handle.returncode is not None:
            self.failure_reason = "recording_worker_exited"
        else:
            try:
                response = handle.status()
                if response.recording_finalized and response.recording_active is not None:
                    finalized = handle.accept_completion(response)
                    if not finalized:
                        self.failure_reason = "recording_completion_invalid"
                    self._settle(handle, finalized, input_closed=response.recording_active is False)
                    return False
                if response.ok and response.recording_active is True:
                    return True
                self.failure_reason = _recording_reason(response.error_code, "recording_inactive")
            except HelperTimeoutError:
                self.failure_reason = "recording_status_timeout"
            except HelperError:
                self.failure_reason = "recording_worker_unavailable"
        handle.exit_code = 1
        self._shared_failed = handle.session is self._session
        return False
