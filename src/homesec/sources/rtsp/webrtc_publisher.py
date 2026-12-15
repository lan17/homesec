"""Source-owned supervision for the Rust WebRTC preview helper.

Typed signaling and media settings cross the runtime boundary. The native helper
owns encoded media and keeps camera credentials out of diagnostics.
"""

from __future__ import annotations

import logging
import subprocess
import time
import uuid
from collections.abc import Callable
from threading import Event, Lock, RLock, Thread
from typing import Literal, Protocol, runtime_checkable

from pydantic import BaseModel, Field, model_validator

from homesec.models.config import WebRTCPreviewConfig
from homesec.models.preview import (
    PreviewAnswer,
    PreviewOffer,
    PreviewSessionAction,
    PreviewSessionRefusal,
    PreviewSessionRefusalReason,
)
from homesec.sources.rtsp.admission import CameraSessionAdmission
from homesec.sources.rtsp.helper_client import HelperClient, HelperError, HelperMessage
from homesec.sources.rtsp.live_publisher import (
    LivePublisherRefusalReason,
    LivePublisherStartRefusal,
    LivePublisherState,
    LivePublisherStatus,
)
from homesec.sources.rtsp.utils import bounded_rtsp_timeout

logger = logging.getLogger(__name__)

# Helper overrides can return arbitrary text. Log only known, actionable media failures.
_PREVIEW_FAILURE_CODES = {
    "authentication_failed",
    "camera_session_budget_exceeded",
    "codec_parameters_changed",
    "media_audio_invalid",
    "media_frame_invalid",
    "media_port_unavailable",
    "media_queue_overflow",
    "media_timestamp_invalid",
    "preview_decoder_unavailable",
    "preview_encoder_unavailable",
    "preview_shape_invalid",
    "preview_timestamp_invalid",
    "rtsp_connection_failed",
    "rtsp_keyframe_timeout",
    "rtsp_packet_corrupt",
    "rtsp_source_failed",
    "rtsp_stream_ended",
    "rtsp_timeout",
    "rtsp_timestamp_invalid",
    "session_limit",
    "source_timeout",
    "unsupported_codec",
    "unsupported_codec_change",
    "unsupported_frame_reordering",
    "unsupported_preview_audio_codec",
    "unsupported_preview_codec",
}


@runtime_checkable
class WebRTCPreviewPublisher(Protocol):
    def negotiate(
        self, offer: PreviewOffer, lease_expires_at: float
    ) -> PreviewAnswer | PreviewSessionRefusal: ...

    def renew(
        self, session_id: str, lease_expires_at: float
    ) -> PreviewSessionAction | PreviewSessionRefusal: ...

    def close(self, session_id: str) -> PreviewSessionAction | PreviewSessionRefusal: ...


class _HelperMessage(HelperMessage):
    sdp: str | None = Field(default=None, max_length=48_000)
    viewer_count: int = Field(default=0, ge=0, le=32)
    active_session_count: int = Field(default=0, ge=0, le=32)
    media_active: bool = True
    state: Literal["starting", "ready", "error"] | None = None
    media_port: int | None = Field(default=None, ge=1, le=65535)
    native_preview: bool = False
    isolated_preview: bool = False

    @property
    def failure_reason(self) -> str:
        if self.error_code is not None and self.error_code in _PREVIEW_FAILURE_CODES:
            return self.error_code
        return "preview_media_unavailable"


class _PreviewSettings(BaseModel):
    model_config = {"extra": "forbid"}

    video_codec: Literal["copy", "h264"]
    audio_enabled: bool
    isolated_input: bool | None = None


class _HelperRequest(BaseModel):
    model_config = {"extra": "forbid"}

    request_id: str
    command: Literal["start", "offer", "renew", "close", "status", "stop_preview", "stop"]
    rtsp_url: str | None = Field(default=None, min_length=1, max_length=16 * 1024)
    connect_timeout_s: float | None = Field(default=None, gt=0, le=120)
    io_timeout_s: float | None = Field(default=None, gt=0, le=120)
    preview_settings: _PreviewSettings | None = None
    session_id: str | None = None
    sdp: str | None = Field(default=None, max_length=48_000)
    lease_seconds: float | None = Field(default=None, gt=0.0, le=86400.0)
    lease_expires_at: float | None = Field(default=None, gt=0.0)

    @model_validator(mode="after")
    def require_command_fields(self) -> _HelperRequest:
        if self.command == "start" and self.rtsp_url is None:
            raise ValueError("Media startup requires an RTSP input")
        if self.preview_settings is not None and (self.command != "start" or self.rtsp_url is None):
            raise ValueError("Native preview settings require an RTSP input")
        if self.command in ("offer", "renew", "close") and not self.session_id:
            raise ValueError("Peer commands require a session")
        if self.command == "offer" and not self.sdp:
            raise ValueError("Negotiation requires an offer")
        if self.command in ("offer", "renew") and self.lease_seconds is None:
            raise ValueError("Peer authorization requires a lease")
        return self


class _PreviewBudgetExceeded(HelperError):
    """The requested input would exceed the camera's demonstrated capacity."""


class _HelperClient(HelperClient[_HelperRequest, _HelperMessage]):
    def __init__(self, args: list[str]) -> None:
        super().__init__(
            args, request_model=_HelperRequest, reply_model=_HelperMessage, context="Preview"
        )

    def wait_ready(self, timeout_s: float) -> _HelperMessage:
        result = super().wait_ready(timeout_s)
        if result.media_port is None:
            raise HelperError("Preview helper did not become ready")
        return result


class _PreviewHelper(Protocol):
    @property
    def process(self) -> subprocess.Popen[bytes]: ...

    def wait_ready(self, timeout_s: float) -> _HelperMessage: ...

    def request(
        self, command: str, *, timeout_s: float = 2.0, **fields: object
    ) -> _HelperMessage: ...

    def stop(self) -> None: ...


class RustWebRTCLivePublisher:
    """One bounded helper and one RTSP reader per active camera preview."""

    def __init__(
        self,
        *,
        camera_name: str,
        rtsp_url: str,
        config: WebRTCPreviewConfig,
        idle_timeout_s: float,
        recording_policy: Literal["stop_on_recording", "allow_during_recording"],
        rtsp_connect_timeout_s: float,
        rtsp_io_timeout_s: float,
        helper_factory: Callable[[list[str]], _PreviewHelper] | None = None,
        admission: CameraSessionAdmission | None = None,
    ) -> None:
        advertised_ip = config.advertised_ip
        if advertised_ip is None:
            raise ValueError("WebRTC preview requires advertised_ip")
        self._camera_name = camera_name
        self._rtsp_url = rtsp_url
        self._config = config
        self._advertised_ip = advertised_ip
        self._audio_available = False
        self._idle_timeout_s = idle_timeout_s
        self._recording_policy = recording_policy
        self._connect_timeout_s = bounded_rtsp_timeout(rtsp_connect_timeout_s)
        self._io_timeout_s = bounded_rtsp_timeout(rtsp_io_timeout_s)
        self._helper_factory = helper_factory
        self._admission = admission
        self._retiring_helpers: set[_PreviewHelper] = set()
        self._lock = RLock()
        self._startup_lock = Lock()
        self._helper: _PreviewHelper | None = None
        self._isolated_input = False
        self._isolation_supported = False
        self._generation = 0
        self._recording_active = False
        self._degraded_reason: str | None = None
        self._status = LivePublisherStatus(state=LivePublisherState.IDLE, viewer_count=0)
        self._last_viewer_at = time.monotonic()
        self._media_start_at = self._last_viewer_at
        self._shutdown = Event()
        self._maintenance = Thread(
            target=self._maintain, name="webrtc-preview-maintenance", daemon=True
        )
        self._maintenance.start()

    def status(self) -> LivePublisherStatus:
        with self._lock:
            return self._status

    def set_audio_available(self, available: bool) -> None:
        """Reuse startup discovery rather than opening another camera probe session."""
        self._audio_available = available

    def ensure_active(self) -> LivePublisherStatus | LivePublisherStartRefusal:
        with self._lock:
            generation = self._generation
        with self._startup_lock:
            with self._lock:
                if self._recording_blocks():
                    return self._recording_refusal()
                if generation != self._generation or self._shutdown.is_set():
                    return self._unavailable()
                if self._helper is not None and self._helper.process.poll() is None:
                    return self._status
                expired_helper = self._helper
                self._helper = None
                self._status = LivePublisherStatus(
                    state=LivePublisherState.STARTING, viewer_count=0
                )
                self._media_start_at = time.monotonic()
            helper: _PreviewHelper | None = None
            failure_reason: str | None = None
            try:
                if not self._reap_detaching():
                    raise HelperError("Previous preview input has not stopped")
                if expired_helper is not None:
                    self._detach(expired_helper)
                with self._lock:
                    if generation != self._generation or self._shutdown.is_set():
                        return (
                            self._recording_refusal()
                            if self._recording_blocks()
                            else self._unavailable()
                        )
                factory = self._helper_factory or _HelperClient
                helper = factory(
                    [
                        self._config.helper_path,
                        "--advertised-ip",
                        self._advertised_ip,
                        "--udp-port-start",
                        str(self._config.udp_port_start),
                        "--udp-port-end",
                        str(self._config.udp_port_end),
                        "--max-viewers",
                        str(self._config.max_viewers),
                        "--negotiation-timeout-s",
                        str(self._config.negotiation_timeout_s),
                        "--max-session-duration-s",
                        str(self._config.max_session_duration_s),
                    ]
                )
                with self._lock:
                    if generation != self._generation or self._recording_blocks():
                        self._detach(helper)
                        return (
                            self._recording_refusal()
                            if self._recording_blocks()
                            else self._unavailable()
                        )
                    self._helper = helper
                ready = helper.wait_ready(timeout_s=5.0)
                with self._lock:
                    if self._helper is not helper or generation != self._generation:
                        return (
                            self._recording_refusal()
                            if self._recording_blocks()
                            else self._unavailable()
                        )
                    self._isolation_supported = ready.isolated_preview
                    if not self._isolation_supported:
                        # An older shared helper rejects the new nested request field.
                        self._isolated_input = False
                if ready.native_preview:
                    try:
                        response = self._start_media(helper)
                    except _PreviewBudgetExceeded:
                        if not self._isolated_input:
                            raise
                        # A previously working separate input may no longer fit.
                        self._isolated_input = False
                        response = self._start_media(helper)
                    except HelperError:
                        response = _HelperMessage(ok=False)
                    if (
                        not response.ok
                        and response.error_code != "media_port_unavailable"
                        and self._can_isolate(helper)
                    ):
                        response = self._restart_isolated(
                            helper, generation, response.failure_reason
                        )
                elif self._config.video_codec == "copy" and not (
                    self._config.audio_enabled and self._audio_available
                ):
                    # Older standalone helpers support native video-only RTSP
                    # copy through start without preview settings.
                    self._acquire_input(helper, shared=False)
                    response = helper.request("start", rtsp_url=self._rtsp_url, timeout_s=10.0)
                else:
                    raise HelperError("Preview helper lacks native media support")
                if not response.ok:
                    failure_reason = response.failure_reason
                    raise HelperError("Preview media startup failed")
                with self._lock:
                    if self._helper is not helper or generation != self._generation:
                        return (
                            self._recording_refusal()
                            if self._recording_blocks()
                            else self._unavailable()
                        )
                    self._last_viewer_at = time.monotonic()
                    self._status = self._running_status(response)
                    return self._status
            except (OSError, HelperError) as exc:
                if helper is not None:
                    try:
                        self._detach(helper)
                    except (OSError, HelperError):
                        # Shared consumer teardown retains unconfirmed ownership;
                        # the source may still have a healthy active recorder.
                        pass
                with self._lock:
                    if generation != self._generation:
                        return (
                            self._recording_refusal()
                            if self._recording_blocks()
                            else self._unavailable()
                        )
                    self._helper = None
                    self._isolated_input = False
                    self._status = LivePublisherStatus(
                        state=LivePublisherState.ERROR,
                        viewer_count=0,
                        last_error="WebRTC preview helper is unavailable",
                    )
                logger.warning(
                    "WebRTC preview startup failed",
                    extra={
                        "camera_name": self._camera_name,
                        "event_type": "preview_start_failed",
                        "error_type": type(exc).__name__,
                        "reason": failure_reason,
                    },
                )
                if isinstance(exc, _PreviewBudgetExceeded):
                    return LivePublisherStartRefusal(
                        reason=LivePublisherRefusalReason.SESSION_BUDGET_EXHAUSTED,
                        message="Preview requires another camera connection",
                    )
                return self._unavailable()

    def negotiate(
        self, offer: PreviewOffer, lease_expires_at: float
    ) -> PreviewAnswer | PreviewSessionRefusal:
        if lease_expires_at <= time.time():
            return self._session_unavailable()
        outcome = self.ensure_active()
        if isinstance(outcome, LivePublisherStartRefusal):
            return PreviewSessionRefusal(
                reason=PreviewSessionRefusalReason(outcome.reason.value), message=outcome.message
            )
        if lease_expires_at <= time.time():
            return self._session_unavailable()
        session_id = str(uuid.uuid4())
        response = self._session_request(
            "offer",
            session_id=session_id,
            sdp=offer.sdp,
            lease_expires_at=lease_expires_at,
            lease_seconds=min(lease_expires_at - time.time(), self._config.max_session_duration_s),
            timeout_s=self._config.negotiation_timeout_s + 2.0,
        )
        if isinstance(response, PreviewSessionRefusal):
            return response
        if response.sdp is None:
            self.close(session_id)
            return self._session_unavailable()
        return PreviewAnswer(session_id=session_id, sdp=response.sdp)

    def renew(
        self, session_id: str, lease_expires_at: float
    ) -> PreviewSessionAction | PreviewSessionRefusal:
        remaining_s = lease_expires_at - time.time()
        if remaining_s <= 0:
            return self._session_unavailable()
        response = self._session_request(
            "renew",
            session_id=session_id,
            lease_expires_at=lease_expires_at,
            lease_seconds=min(remaining_s, self._config.max_session_duration_s),
        )
        if isinstance(response, PreviewSessionRefusal):
            return response
        return PreviewSessionAction(accepted=True)

    def close(self, session_id: str) -> PreviewSessionAction | PreviewSessionRefusal:
        with self._lock:
            if self._helper is None:
                return PreviewSessionAction(accepted=True)
        response = self._session_request("close", session_id=session_id)
        if isinstance(response, PreviewSessionRefusal):
            return response
        return PreviewSessionAction(accepted=True)

    def _session_request(
        self, command: str, *, timeout_s: float = 2.0, **fields: object
    ) -> _HelperMessage | PreviewSessionRefusal:
        with self._lock:
            helper = self._helper
            if command != "close" and self._recording_blocks():
                return self._session_recording_refusal()
            if command != "close" and self._shutdown.is_set():
                return self._session_unavailable()
        if helper is None:
            return self._session_unavailable()
        response: _HelperMessage | None
        try:
            response = helper.request(command, timeout_s=timeout_s, **fields)
        except HelperError:
            # Negotiation timeout must not leave an untracked viewer behind.
            if command == "offer":
                try:
                    helper.request("close", session_id=fields.get("session_id"))
                except HelperError:
                    self._stop_owned_helper(
                        expected=helper, error="WebRTC preview helper disconnected"
                    )
            response = None
        with self._lock:
            if command != "close" and self._recording_blocks():
                return self._session_recording_refusal()
            if command != "close" and (self._helper is not helper or self._shutdown.is_set()):
                return self._session_unavailable()
            if command == "offer" and response is not None and response.ok:
                self._last_viewer_at = time.monotonic()
        if response is None:
            return self._session_unavailable()
        if not response.ok:
            try:
                reason = PreviewSessionRefusalReason(
                    response.error_code or "preview_temporarily_unavailable"
                )
            except ValueError:
                reason = PreviewSessionRefusalReason.PREVIEW_TEMPORARILY_UNAVAILABLE
            return PreviewSessionRefusal(reason=reason, message="Preview session was refused")
        return response

    def downgrade_concurrent_preview(self, reason: str) -> None:
        with self._lock:
            self._degraded_reason = reason
            recording = self._recording_active
        if recording:
            self.request_stop()

    def sync_recording_active(self, recording_active: bool) -> None:
        with self._lock:
            self._recording_active = recording_active
            stop = self._recording_blocks()
        if stop:
            self.request_stop()

    def note_viewer_activity(self, viewer_id: str | None = None) -> None:
        # HTTP polling must never extend WebRTC peer leases or input lifetime.
        _ = viewer_id

    def request_stop(self) -> None:
        self._stop_owned_helper()

    def _stop_owned_helper(
        self,
        *,
        expected: _PreviewHelper | None = None,
        error: str | None = None,
        media_failure: str | None = None,
        idle_since: float | None = None,
    ) -> None:
        with self._lock:
            if expected is not None and self._helper is not expected:
                return
            if idle_since is not None and (
                self._last_viewer_at != idle_since
                or time.monotonic() - idle_since < self._idle_timeout_s
            ):
                return
            self._generation += 1
            generation = self._generation
            helper = self._helper
            self._helper = None
            if helper is not None:
                self._retiring_helpers.add(helper)
            self._status = LivePublisherStatus(state=LivePublisherState.STOPPING, viewer_count=0)
        if not self._reap_detaching():
            error = error or "WebRTC preview detach was not confirmed"
        with self._lock:
            # An old teardown must never overwrite the state of a newer activation.
            if self._generation == generation and self._helper is None:
                self._status = LivePublisherStatus(
                    state=LivePublisherState.ERROR if error else LivePublisherState.IDLE,
                    viewer_count=0,
                    degraded_reason=self._degraded_reason,
                    last_error=error,
                )
                if media_failure is not None:
                    logger.warning(
                        "WebRTC preview media failed",
                        extra={
                            "camera_name": self._camera_name,
                            "event_type": "preview_media_failed",
                            "reason": media_failure,
                        },
                    )

    def shutdown(self) -> None:
        self._shutdown.set()
        self.request_stop()
        self._maintenance.join(timeout=3.0)

    def _maintain(self) -> None:
        while not self._shutdown.wait(0.5):
            # Startup and input replacement have their own bounded deadlines.
            # Do not classify an intermediate media state as another failure.
            if self._startup_lock.locked():
                continue
            self._reap_detaching()
            self._poll_helper()

    def _poll_helper(self) -> None:
        with self._lock:
            helper = self._helper
            observed_activity_at = self._last_viewer_at
            ready = self._status.state in (
                LivePublisherState.STARTING,
                LivePublisherState.READY,
                LivePublisherState.DEGRADED,
            )
        if helper is None or not ready:
            return
        try:
            response = helper.request("status")
        except HelperError:
            self._stop_owned_helper(expected=helper, error="WebRTC preview helper exited")
            return
        if self._startup_lock.locked():
            return
        if (
            response.ok
            and response.state == "starting"
            and time.monotonic() - self._media_start_at < 10.0
        ):
            with self._lock:
                if self._helper is helper:
                    self._status = LivePublisherStatus(
                        state=LivePublisherState.STARTING, viewer_count=response.viewer_count
                    )
            return
        if not response.ok or not response.media_active:
            with self._lock:
                generation = self._generation
            if self._can_isolate(helper):
                try:
                    with self._startup_lock:
                        response = self._restart_isolated(
                            helper, generation, response.failure_reason
                        )
                except HelperError:
                    # Recovery produced no reply. Keep the failure reported by status.
                    pass
                else:
                    if response.ok:
                        with self._lock:
                            if self._helper is helper and generation == self._generation:
                                self._status = self._running_status(response)
                        return
            self._stop_owned_helper(
                expected=helper,
                error="WebRTC preview media is unavailable",
                media_failure=response.failure_reason,
            )
            return
        with self._lock:
            if self._helper is not helper:
                return
            if response.active_session_count:
                self._last_viewer_at = time.monotonic()
            elif self._last_viewer_at != observed_activity_at:
                # An accepted offer made this no-session observation stale.
                return
            idle = (
                not response.active_session_count
                and time.monotonic() - self._last_viewer_at >= self._idle_timeout_s
            )
            idle_since = self._last_viewer_at
            self._status = self._running_status(response)
        if idle:
            self._stop_owned_helper(expected=helper, idle_since=idle_since)

    def _acquire_input(self, helper: _PreviewHelper, *, shared: bool) -> None:
        # Stop clears the current owner under this same lock before detaching
        # and releasing it. A cancelled recovery must never reacquire its slot.
        with self._lock:
            if self._helper is not helper or self._shutdown.is_set():
                raise HelperError("Preview activation was cancelled")
            if self._admission is not None and not self._admission.acquire(
                helper,
                role="preview",
                shared_url=self._rtsp_url if shared else None,
                fallback=self._helper_factory is not None and not shared,
            ):
                raise _PreviewBudgetExceeded("Camera session budget exhausted")

    def _reap_detaching(self) -> bool:
        with self._lock:
            retiring = tuple(self._retiring_helpers)
        for helper in retiring:
            try:
                self._detach(helper)
            except (OSError, HelperError):
                continue
        with self._lock:
            return not self._retiring_helpers

    def _detach(self, helper: _PreviewHelper) -> None:
        try:
            helper.stop()
        except (OSError, HelperError):
            if helper.process.poll() is None:
                with self._lock:
                    self._retiring_helpers.add(helper)
                raise
        with self._lock:
            self._retiring_helpers.discard(helper)
        if self._admission is not None:
            self._admission.release(helper)

    def _start_media(self, helper: _PreviewHelper) -> _HelperMessage:
        self._acquire_input(
            helper,
            shared=bool(getattr(helper, "shares_camera_input", False)) and not self._isolated_input,
        )
        return helper.request(
            "start",
            rtsp_url=self._rtsp_url,
            preview_settings=_PreviewSettings(
                video_codec=self._config.video_codec,
                audio_enabled=self._config.audio_enabled and self._audio_available,
                isolated_input=True if self._isolated_input else None,
            ),
            connect_timeout_s=self._connect_timeout_s,
            io_timeout_s=self._io_timeout_s,
            timeout_s=11.0,
        )

    def _can_isolate(self, helper: _PreviewHelper) -> bool:
        with self._lock:
            return (
                self._helper_factory is not None
                and self._isolation_supported
                and self._helper is helper
                and not self._isolated_input
            )

    def _restart_isolated(
        self, helper: _PreviewHelper, generation: int, reason: str
    ) -> _HelperMessage:
        with self._lock:
            if (
                not self._can_isolate(helper)
                or generation != self._generation
                or self._recording_blocks()
                or self._shutdown.is_set()
            ):
                raise HelperError("Preview activation was cancelled")
        # A lost startup reply can leave a consumer attached. Confirm its
        # detach before opening another input while recording stays active.
        detached = helper.request("stop_preview")
        if not detached.ok:
            raise HelperError("Native preview detach was not confirmed")
        if self._admission is not None:
            self._admission.release(helper)
        with self._lock:
            if (
                self._helper is not helper
                or generation != self._generation
                or self._recording_blocks()
                or self._shutdown.is_set()
            ):
                raise HelperError("Preview activation was cancelled")
            self._isolated_input = True
            self._media_start_at = time.monotonic()
        logger.info(
            "Retrying preview with a separate native input",
            extra={
                "camera_name": self._camera_name,
                "event_type": "preview_backend_fallback",
                "reason": reason,
            },
        )
        try:
            return self._start_media(helper)
        except _PreviewBudgetExceeded:
            with self._lock:
                self._isolated_input = False
            raise

    def _running_status(self, response: _HelperMessage) -> LivePublisherStatus:
        return LivePublisherStatus(
            state=LivePublisherState.DEGRADED
            if self._degraded_reason
            else LivePublisherState.READY,
            viewer_count=response.viewer_count,
            degraded_reason=self._degraded_reason,
            idle_shutdown_at=(
                self._last_viewer_at + self._idle_timeout_s
                if not response.active_session_count
                else None
            ),
        )

    def _recording_blocks(self) -> bool:
        return self._recording_active and (
            self._recording_policy == "stop_on_recording" or self._degraded_reason is not None
        )

    @staticmethod
    def _recording_refusal() -> LivePublisherStartRefusal:
        return LivePublisherStartRefusal(
            reason=LivePublisherRefusalReason.RECORDING_PRIORITY,
            message="Preview yields to active recording",
        )

    @staticmethod
    def _unavailable() -> LivePublisherStartRefusal:
        return LivePublisherStartRefusal(
            reason=LivePublisherRefusalReason.PREVIEW_TEMPORARILY_UNAVAILABLE,
            message="WebRTC preview is unavailable",
        )

    @staticmethod
    def _session_recording_refusal() -> PreviewSessionRefusal:
        return PreviewSessionRefusal(
            reason=PreviewSessionRefusalReason.RECORDING_PRIORITY,
            message="Preview yields to active recording",
        )

    @staticmethod
    def _session_unavailable() -> PreviewSessionRefusal:
        return PreviewSessionRefusal(
            reason=PreviewSessionRefusalReason.PREVIEW_TEMPORARILY_UNAVAILABLE,
            message="WebRTC preview is unavailable",
        )
