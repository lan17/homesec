"""RTSP motion-detecting clip source.

Ported from motion_recorder.py to keep functionality within homesec.
"""

from __future__ import annotations

import asyncio
import logging
import os
import random
import shutil
import time
from datetime import datetime, timedelta
from enum import Enum
from pathlib import Path
from threading import Lock
from urllib.parse import urlsplit

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, Field, field_validator, model_validator

from homesec.interfaces import RecordingSource
from homesec.models.clip import Clip
from homesec.models.config import (
    CameraTalkConfig,
    HLSPreviewConfig,
    PreviewConfig,
    TalkConfig,
    WebRTCPreviewConfig,
)
from homesec.models.preview import (
    PreviewAnswer,
    PreviewOffer,
    PreviewSessionAction,
    PreviewSessionRefusal,
    PreviewSessionRefusalReason,
)
from homesec.models.talk import (
    CameraTalkStatus,
    TalkCapabilityProbeResult,
    TalkCapabilityState,
    TalkRefusalReason,
    TalkSessionOpenRequest,
    TalkSessionPrepareRequest,
    TalkSessionPrepareResult,
    TalkState,
)
from homesec.recordings import RecordingRoot
from homesec.sources.base import ThreadedClipSource
from homesec.sources.rtsp.admission import CameraSessionAdmission
from homesec.sources.rtsp.clock import Clock, SystemClock
from homesec.sources.rtsp.discovery import CameraProbeResult, NativeStreamDiscovery, ProbeStreamInfo
from homesec.sources.rtsp.frame_pipeline import FramePipeline
from homesec.sources.rtsp.hardware import HardwareAccelConfig
from homesec.sources.rtsp.helper_client import HelperError
from homesec.sources.rtsp.inspection import (
    InspectionFailure,
    InspectionGroup,
    inspect_completed_clip,
    select_helper_path,
)
from homesec.sources.rtsp.live_publisher import (
    HLSLivePublisher,
    LivePublisher,
    LivePublisherRefusalReason,
    LivePublisherStartRefusal,
    LivePublisherState,
    LivePublisherStatus,
    NoopLivePublisher,
    hls_needs_stream_probe,
)
from homesec.sources.rtsp.motion import MotionDetector
from homesec.sources.rtsp.motion_input import FrameMotionInput, MotionInput, MotionObservation
from homesec.sources.rtsp.preflight import (
    CameraPreflightOutcome,
    PreflightError,
    RTSPStartupPreflight,
)
from homesec.sources.rtsp.recorder import Recorder, RecordingHandle
from homesec.sources.rtsp.recording_profile import MAX_PRE_ROLL_S
from homesec.sources.rtsp.rust_motion import build_motion_input
from homesec.sources.rtsp.shared_media import NativeRecorder, SharedMediaSession
from homesec.sources.rtsp.talk.backend import validate_rtsp_talk_backend_config
from homesec.sources.rtsp.talk.manager import TalkManager, TalkManagerError, TalkSession
from homesec.sources.rtsp.url_derivation import derive_detect_rtsp_url
from homesec.sources.rtsp.utils import (
    _next_backoff,
    _redact_rtsp_url,
    bounded_rtsp_timeout,
)
from homesec.sources.rtsp.webrtc_publisher import RustWebRTCLivePublisher, WebRTCPreviewPublisher
from homesec.talk.backends import (
    CameraTalkFingerprint,
    TalkBackendConfigError,
    TalkBackendContext,
    TalkBackendOpenError,
)
from homesec.talk.registry import build_default_talk_backend_registry
from homesec.talk.selector import TalkBackendSelector
from homesec.talk.tapo.backend import TAPO_LOCAL_BACKEND, TAPO_LOCAL_DISCOVERY_HINT
from homesec.talk.tapo.client import (
    TapoClientError,
    TapoUnsupportedEndpointError,
    detect_tapo_local_endpoint,
)
from homesec.talk.tapo.config import TapoLocalTalkConfig

logger = logging.getLogger(__name__)


class RTSPMotionConfig(BaseModel):
    """Motion detection configuration."""

    model_config = {"extra": "forbid"}

    pixel_threshold: int = Field(
        default=45,
        ge=0,
        description="Pixel intensity delta required to count a pixel as changed.",
    )
    min_changed_pct: float = Field(
        default=1.0,
        ge=0.0,
        description="Percent of pixels that must change to trigger motion (idle state).",
    )
    recording_sensitivity_factor: float = Field(
        default=2.0,
        ge=1.0,
        description="Factor to reduce the threshold while recording (>=1.0).",
    )
    blur_kernel: int = Field(
        default=5,
        ge=0,
        description="Gaussian blur kernel size (odd or zero; even values are normalized).",
    )


class RTSPRecordingConfig(BaseModel):
    """Recording lifecycle configuration."""

    model_config = {"extra": "forbid"}

    pre_roll_s: float = Field(
        default=5.0,
        ge=0.0,
        le=MAX_PRE_ROLL_S,
        description=(
            "Seconds of compressed history for new motion events on a shared main stream. "
            "Zero disables buffering and restores automatic motion substream selection."
        ),
    )
    stop_delay: float = Field(
        default=10.0,
        ge=0.0,
        description="Seconds to keep recording after motion stops.",
    )
    max_recording_s: float = Field(
        default=60.0,
        gt=0.0,
        description="Live seconds before rotating, excluding any pre-roll.",
    )


class RTSPStreamConfig(BaseModel):
    """RTSP transport configuration."""

    model_config = {"extra": "forbid"}

    connect_timeout_s: float = Field(
        default=2.0,
        ge=0.0,
        description="RTSP connect timeout for native inspection and compatible media execution.",
    )
    io_timeout_s: float = Field(
        default=2.0,
        ge=0.0,
        description="RTSP I/O timeout for native inspection and compatible media execution.",
    )
    ffmpeg_flags: list[str] = Field(
        default_factory=list,
        description=(
            "Deprecated. Individual flags are ignored. "
            "A nonempty list uses separate native media inputs."
        ),
    )
    disable_hwaccel: bool = Field(
        default=False,
        description="Disable hardware-accelerated decoding.",
    )

    @property
    def allows_shared_input(self) -> bool:
        return (
            not self.ffmpeg_flags
            and 0 < self.connect_timeout_s <= 120
            and 0 < self.io_timeout_s <= 120
        )


class RTSPReconnectConfig(BaseModel):
    """Reconnect and fallback policy."""

    model_config = {"extra": "forbid"}

    max_attempts: int = Field(
        default=0,
        ge=0,
        description="Max reconnect attempts (0 = retry forever).",
    )
    backoff_s: float = Field(
        default=1.0,
        ge=0.0,
        description="Base backoff (seconds) between reconnect attempts.",
    )
    detect_fallback_attempts: int = Field(
        default=3,
        ge=0,
        description="Failures before falling back from detect stream to main stream.",
    )


class RTSPRuntimeConfig(BaseModel):
    """Runtime loop configuration."""

    model_config = {"extra": "forbid"}

    frame_timeout_s: float = Field(
        default=2.0,
        ge=0.0,
        description="Seconds without frames before considering the pipeline stalled.",
    )
    frame_queue_size: int = Field(
        default=20,
        ge=1,
        description="Frame queue size used by the frame reader thread.",
    )
    heartbeat_s: float = Field(
        default=30.0,
        ge=0.0,
        description="Seconds between heartbeat logs.",
    )
    debug_motion: bool = Field(
        default=False,
        description="Enable verbose motion detection logging.",
    )


class RTSPCameraIdentityConfig(BaseModel):
    """Safe, non-secret camera identity discovered outside the RTSP source."""

    model_config = {"extra": "forbid"}

    manufacturer: str | None = Field(
        default=None,
        description="Camera manufacturer from discovery metadata.",
    )
    model: str | None = Field(
        default=None,
        description="Camera model from discovery metadata.",
    )
    firmware: str | None = Field(
        default=None,
        description="Camera firmware version from discovery metadata.",
    )
    profile_names: list[str] = Field(
        default_factory=list,
        description="Media profile names from discovery metadata.",
    )
    local_protocol_hints: list[str] = Field(
        default_factory=list,
        description="Safe local protocol fingerprints discovered by the source runtime.",
    )

    @field_validator("manufacturer", "model", "firmware", mode="before")
    @classmethod
    def _strip_optional_string(cls, value: object) -> object:
        if isinstance(value, str):
            stripped = value.strip()
            return stripped or None
        return value

    @field_validator("profile_names", "local_protocol_hints", mode="before")
    @classmethod
    def _normalize_string_list(cls, value: object) -> object:
        if value is None:
            return []
        if isinstance(value, tuple):
            return list(value)
        return value


class RTSPSourceConfig(BaseModel):
    """RTSP source configuration."""

    model_config = {"extra": "forbid"}

    camera_name: str | None = Field(
        default=None,
        description="Optional human-friendly camera name.",
    )
    runtime_preview: PreviewConfig | None = Field(
        default=None,
        alias="__runtime_preview__",
        exclude=True,
        repr=False,
        description="Runtime-injected live preview settings.",
    )
    runtime_talk: TalkConfig | None = Field(
        default=None,
        alias="__runtime_talk__",
        exclude=True,
        repr=False,
        description="Runtime-injected push-to-talk settings.",
    )
    camera_talk: CameraTalkConfig | None = Field(
        default=None,
        alias="__camera_talk__",
        exclude=True,
        repr=False,
        description="Runtime-injected per-camera push-to-talk settings.",
    )
    rtsp_url_env: str | None = Field(
        default=None,
        description="Environment variable containing the RTSP URL.",
    )
    rtsp_url: str | None = Field(
        default=None,
        description="RTSP URL for the main stream.",
    )
    detect_rtsp_url_env: str | None = Field(
        default=None,
        description="Environment variable containing the detect stream RTSP URL.",
    )
    detect_rtsp_url: str | None = Field(
        default=None,
        description="RTSP URL for the detect stream.",
    )
    output_dir: str = Field(
        default="./recordings",
        description="Directory to store recordings and logs.",
    )
    camera_identity: RTSPCameraIdentityConfig = Field(
        default_factory=RTSPCameraIdentityConfig,
        description="Non-secret camera identity and local protocol hints for auto selection.",
    )

    motion: RTSPMotionConfig = Field(default_factory=RTSPMotionConfig)
    recording: RTSPRecordingConfig = Field(default_factory=RTSPRecordingConfig)
    stream: RTSPStreamConfig = Field(default_factory=RTSPStreamConfig)
    reconnect: RTSPReconnectConfig = Field(default_factory=RTSPReconnectConfig)
    runtime: RTSPRuntimeConfig = Field(default_factory=RTSPRuntimeConfig)

    @model_validator(mode="after")
    def _require_rtsp_url(self) -> RTSPSourceConfig:
        if not (self.rtsp_url or self.rtsp_url_env):
            raise ValueError("rtsp_url_env or rtsp_url required for RTSP source")
        return self

    @model_validator(mode="after")
    def _validate_talk_backchannel_config(self) -> RTSPSourceConfig:
        runtime_talk = self.runtime_talk
        camera_talk = self.camera_talk
        if (
            runtime_talk is None
            or camera_talk is None
            or not runtime_talk.enabled
            or not camera_talk.policy_enabled
        ):
            return self

        validate_rtsp_talk_backend_config(
            TalkBackendContext(
                camera_name="",
                source_backend="rtsp",
                runtime_talk=runtime_talk,
                camera_talk=camera_talk,
                source_host=_host_from_uri(self.rtsp_url),
                source_uri=self.rtsp_url,
                source_uri_env=self.rtsp_url_env,
                resolved_source_uri=self.rtsp_url,
                fingerprint=_fingerprint_from_camera_identity(
                    self.camera_identity,
                    source_host=_host_from_uri(self.rtsp_url),
                ),
            )
        )
        return self


def _host_from_uri(uri: str | None) -> str | None:
    if not uri:
        return None
    return urlsplit(uri).hostname


def _fingerprint_from_camera_identity(
    identity: RTSPCameraIdentityConfig,
    *,
    source_host: str | None,
    local_protocol_hints: set[str] | None = None,
) -> CameraTalkFingerprint:
    hints = set(_safe_string_tuple(identity.local_protocol_hints))
    if local_protocol_hints is not None:
        hints.update(local_protocol_hints)
    return CameraTalkFingerprint(
        manufacturer=identity.manufacturer,
        model=identity.model,
        firmware=identity.firmware,
        profile_names=_safe_string_tuple(identity.profile_names),
        rtsp_hosts=(source_host,) if source_host else (),
        local_protocol_hints=tuple(sorted(hints)),
    )


def _safe_string_tuple(values: list[str]) -> tuple[str, ...]:
    result: list[str] = []
    seen: set[str] = set()
    for value in values:
        stripped = value.strip()
        if not stripped or stripped in seen:
            continue
        seen.add(stripped)
        result.append(stripped)
    return tuple(result)


class RTSPRunState(str, Enum):
    IDLE = "idle"
    RECORDING = "recording"
    STALLED = "stalled"
    RECONNECTING = "reconnecting"


class RTSPSource(ThreadedClipSource, RecordingSource):
    """RTSP clip source with motion detection.

    Uses source-owned media workers for frame extraction and recording; detects motion from
    downscaled grayscale frames and emits clips when recordings finish.
    """

    def __init__(
        self,
        config: RTSPSourceConfig,
        camera_name: str,
        *,
        frame_pipeline: FramePipeline | None = None,
        live_publisher: LivePublisher | None = None,
        recorder: Recorder | None = None,
        clock: Clock | None = None,
    ) -> None:
        """Initialize RTSP source."""
        super().__init__()
        self._clock = clock or SystemClock()
        rtsp_url = config.rtsp_url
        if config.rtsp_url_env:
            env_value = os.getenv(config.rtsp_url_env)
            if env_value:
                rtsp_url = env_value
        if not rtsp_url:
            raise ValueError("rtsp_url_env or rtsp_url required for RTSP source")

        self.rtsp_url = rtsp_url

        detect_rtsp_url = config.detect_rtsp_url
        if config.detect_rtsp_url_env:
            env_value = os.getenv(config.detect_rtsp_url_env)
            if env_value:
                detect_rtsp_url = env_value

        derived_detect = derive_detect_rtsp_url(self.rtsp_url)
        if detect_rtsp_url:
            self.detect_rtsp_url = detect_rtsp_url
            self._detect_rtsp_url_source = "explicit"
        elif derived_detect:
            self.detect_rtsp_url = derived_detect.url
            self._detect_rtsp_url_source = derived_detect.source
        else:
            self.detect_rtsp_url = self.rtsp_url
            self._detect_rtsp_url_source = "same_as_rtsp_url"

        self.output_dir = Path(config.output_dir)
        sanitized_name = self._sanitize_camera_name(camera_name)
        self.camera_name = sanitized_name or camera_name

        self.pixel_threshold = int(config.motion.pixel_threshold)
        self.min_changed_pct = float(config.motion.min_changed_pct)
        self.recording_sensitivity_factor = float(config.motion.recording_sensitivity_factor)
        self.blur_kernel = self._normalize_blur_kernel(config.motion.blur_kernel)
        self.pre_roll_s = config.recording.pre_roll_s
        self.motion_stop_delay = float(config.recording.stop_delay)
        self.max_recording_s = float(config.recording.max_recording_s)
        self.max_reconnect_attempts = int(config.reconnect.max_attempts)
        self.detect_fallback_attempts = int(config.reconnect.detect_fallback_attempts)
        self.debug_motion = bool(config.runtime.debug_motion)
        self.heartbeat_s = float(config.runtime.heartbeat_s)
        self.frame_timeout_s = float(config.runtime.frame_timeout_s)
        self.frame_queue_size = int(config.runtime.frame_queue_size)
        self.reconnect_backoff_s = float(config.reconnect.backoff_s)
        self.rtsp_connect_timeout_s = float(config.stream.connect_timeout_s)
        self.rtsp_io_timeout_s = float(config.stream.io_timeout_s)
        self._legacy_ffmpeg_flags = list(config.stream.ffmpeg_flags)
        self._inspection_helper_path = select_helper_path(config.runtime_preview)
        self._preflight = RTSPStartupPreflight(
            rtsp_connect_timeout_s=self.rtsp_connect_timeout_s,
            rtsp_io_timeout_s=self.rtsp_io_timeout_s,
            helper_path=self._inspection_helper_path,
            stop_event=self._stop_event,
            probe_hardware=not config.stream.disable_hwaccel,
        )
        self._recovery_inspection_lock = Lock()
        self._recovery_inspection: InspectionGroup | None = None
        self._preflight_outcome: CameraPreflightOutcome | None = None
        self._session_admission = CameraSessionAdmission()
        self._preview_concurrency_requested = (
            config.runtime_preview is not None
            and config.runtime_preview.enabled
            and config.runtime_preview.recording_policy == "allow_during_recording"
        )
        self._preview_startup_probe_required = False
        self._preview_audio_enabled = False
        if config.runtime_preview is not None:
            preview_hls_config = config.runtime_preview.config
            self._preview_audio_enabled = preview_hls_config.audio_enabled
            if isinstance(preview_hls_config, HLSPreviewConfig):
                self._preview_startup_probe_required = hls_needs_stream_probe(
                    video_codec=preview_hls_config.video_codec,
                    audio_enabled=preview_hls_config.audio_enabled,
                    audio_codec=preview_hls_config.audio_codec,
                )

        # Motion and HLS share this selection. Populate it once during startup,
        # after discovery chooses the actual motion input and before either starts.
        self.hwaccel_config = HardwareAccelConfig(hwaccel=None)
        self._hwaccel_failed = False

        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.recording_process: RecordingHandle | None = None
        # At most the active writer and its rotation successor. The scanner
        # runs off-thread and checks membership without waiting for camera I/O.
        self._publishing: set[str] = set()
        self._publishing_lock = Lock()
        self.last_motion_time: float | None = None
        self._pre_roll_pending = False
        self.recording_start_time: float | None = None
        self.recording_start_wall: datetime | None = None
        self.output_file: Path | None = None
        self._stderr_log: Path | None = None
        self._recording_id: str | None = None
        self._recording_restart_backoff_s = 0.0
        self._recording_restart_backoff_max_s = 10.0
        self._recording_restart_base_s = 0.5
        self._recording_next_restart_at: float | None = None
        self._stall_grace_until: float | None = None
        self._motion_detector = MotionDetector(
            pixel_threshold=self.pixel_threshold,
            min_changed_pct=self.min_changed_pct,
            blur_kernel=self.blur_kernel,
            debug=False,
        )
        self._last_motion_observation = MotionObservation(
            motion=False, changed_pixels=0, changed_pct=0.0
        )
        self._motion_debug_frame_count = 0
        self._owns_frame_pipeline = frame_pipeline is None
        helper_path = self._inspection_helper_path
        native_preview_config: WebRTCPreviewConfig | None = None
        if config.runtime_preview is not None and isinstance(
            config.runtime_preview.config, WebRTCPreviewConfig
        ):
            if config.runtime_preview.enabled:
                native_preview_config = config.runtime_preview.config
        self._shared_media: SharedMediaSession | None = None
        if self._owns_frame_pipeline and recorder is None and config.stream.allows_shared_input:
            resolved_helper = shutil.which(helper_path)
            if resolved_helper is not None:
                self._shared_media = SharedMediaSession(
                    helper_path=resolved_helper,
                    preview_config=native_preview_config,
                    connect_timeout_s=self.rtsp_connect_timeout_s,
                    io_timeout_s=self.rtsp_io_timeout_s,
                )
        self._live_publisher: LivePublisher = live_publisher or self._build_live_publisher(
            config,
            camera_name=camera_name,
        )
        self._live_publisher_shutdown = False
        self._talk_backend_selector: TalkBackendSelector | None = None
        self._talk_context_config = config
        self._talk_context_camera_name = camera_name
        self._talk_discovery_hints: set[str] = set(
            _safe_string_tuple(config.camera_identity.local_protocol_hints)
        )
        self._talk_tapo_discovery_attempted = False
        self._talk_manager = self._build_talk_manager(config, camera_name=camera_name)
        self._talk_manager_shutdown = False
        self._owns_recorder = recorder is None

        if frame_pipeline is not None:
            self._motion_input: MotionInput = FrameMotionInput(
                frame_pipeline, self._motion_detector
            )
        else:
            self._motion_input = build_motion_input(
                pixel_threshold=self.pixel_threshold,
                min_changed_pct=self.min_changed_pct,
                blur_kernel=self.blur_kernel,
                recording_sensitivity_factor=self.recording_sensitivity_factor,
                frame_queue_size=self.frame_queue_size,
                rtsp_connect_timeout_s=bounded_rtsp_timeout(self.rtsp_connect_timeout_s),
                rtsp_io_timeout_s=bounded_rtsp_timeout(self.rtsp_io_timeout_s),
                hwaccel_active=not config.stream.disable_hwaccel,
                hwaccel_config=self.hwaccel_config,
                on_hwaccel_failure=self._note_hwaccel_failure,
                helper_path=helper_path,
                admission=self._session_admission,
                stop_event=self._stop_event,
                on_frame=self._touch_heartbeat,
                helper_factory=(
                    self._shared_media.motion_client if self._shared_media is not None else None
                ),
            )
        self._recorder: Recorder = recorder or NativeRecorder(
            session=self._shared_media,
            camera_name=self.camera_name,
            admission=self._session_admission,
            helper_path=helper_path,
            connect_timeout_s=self.rtsp_connect_timeout_s,
            io_timeout_s=self.rtsp_io_timeout_s,
            stop_event=self._stop_event,
        )
        self._run_state = RTSPRunState.IDLE
        self._motion_rtsp_url = self.detect_rtsp_url
        self._detect_stream_available = self.detect_rtsp_url != self.rtsp_url
        self._detect_fallback_active = False
        self._detect_fallback_deferred = False
        self._detect_failure_count = 0
        self._detect_next_probe_at: float | None = None
        self._detect_probe_interval_s = 25.0
        self._detect_probe_backoff_s = self._detect_probe_interval_s
        self._detect_probe_backoff_max_s = 60.0
        self.reconnect_count = 0
        self.last_successful_frame = self._clock.now()

        logger.info(
            "RTSPSource initialized: camera=%s, output_dir=%s",
            self.camera_name,
            self.output_dir,
        )

    def is_healthy(self) -> bool:
        """Check if source is healthy."""
        if not self._thread_is_healthy():
            return False
        if self._preflight_outcome is None:
            return False

        age = self._clock.now() - self.last_successful_frame
        return age < (self.frame_timeout_s * 3)

    def preview_status(self) -> LivePublisherStatus:
        """Return the current preview publisher status for this camera."""
        try:
            return self._live_publisher.status()
        except Exception as exc:
            logger.warning("Preview status lookup failed: %s", exc, exc_info=True)
            return LivePublisherStatus(
                state=LivePublisherState.ERROR,
                last_error="Preview publisher status unavailable",
            )

    def ensure_preview_active(self) -> LivePublisherStatus | LivePublisherStartRefusal:
        """Ensure the preview publisher is active for this camera."""
        if self._preview_preflight_pending():
            return LivePublisherStartRefusal(
                reason=LivePublisherRefusalReason.PREVIEW_TEMPORARILY_UNAVAILABLE,
                message="Preview is waiting for camera discovery",
            )
        try:
            return self._live_publisher.ensure_active()
        except Exception as exc:
            logger.warning("Preview activation failed: %s", exc, exc_info=True)
            return LivePublisherStartRefusal(
                reason=LivePublisherRefusalReason.PREVIEW_TEMPORARILY_UNAVAILABLE,
                message="Preview publisher activation failed",
            )

    def stop_preview(self) -> None:
        """Request preview shutdown for this camera."""
        try:
            self._live_publisher.request_stop()
        except Exception as exc:
            logger.warning("Preview stop failed: %s", exc, exc_info=True)

    def note_preview_viewer_activity(self, viewer_id: str | None = None) -> None:
        """Record viewer activity for preview idle-timeout decisions."""
        try:
            self._live_publisher.note_viewer_activity(viewer_id=viewer_id)
        except Exception as exc:
            logger.warning("Preview viewer activity update failed: %s", exc, exc_info=True)

    def negotiate_preview(
        self, offer: PreviewOffer, lease_expires_at: float
    ) -> PreviewAnswer | PreviewSessionRefusal:
        """Negotiate with the source-owned media helper, never the recording reader."""
        publisher = self._live_publisher
        if not isinstance(publisher, WebRTCPreviewPublisher):
            return self._unsupported_preview_transport()
        if self._preview_preflight_pending():
            return PreviewSessionRefusal(
                reason=PreviewSessionRefusalReason.PREVIEW_TEMPORARILY_UNAVAILABLE,
                message="Preview is waiting for camera discovery",
            )
        return publisher.negotiate(offer, lease_expires_at)

    def _preview_preflight_pending(self) -> bool:
        return (
            isinstance(self._live_publisher, (RustWebRTCLivePublisher, HLSLivePublisher))
            and self._preflight_outcome is None
        )

    def renew_preview_session(
        self, session_id: str, lease_expires_at: float
    ) -> PreviewSessionAction | PreviewSessionRefusal:
        publisher = self._live_publisher
        if isinstance(publisher, WebRTCPreviewPublisher):
            return publisher.renew(session_id, lease_expires_at)
        return self._unsupported_preview_transport()

    def close_preview_session(
        self, session_id: str
    ) -> PreviewSessionAction | PreviewSessionRefusal:
        publisher = self._live_publisher
        if isinstance(publisher, WebRTCPreviewPublisher):
            return publisher.close(session_id)
        return self._unsupported_preview_transport()

    @staticmethod
    def _unsupported_preview_transport() -> PreviewSessionRefusal:
        return PreviewSessionRefusal(
            reason=PreviewSessionRefusalReason.UNSUPPORTED_TRANSPORT,
            message="WebRTC preview is not configured",
        )

    def talk_status(self) -> CameraTalkStatus:
        """Return the current push-to-talk status for this camera."""
        manager = self._talk_manager
        if manager is None:
            return CameraTalkStatus(
                camera_name=self.camera_name,
                enabled=False,
                state=TalkState.DISABLED,
            )
        return self._with_talk_backend_diagnostics(manager.status())

    async def refresh_talk_status(self) -> CameraTalkStatus:
        """Refresh discovered push-to-talk capability and return current status."""
        manager = self._talk_manager
        if manager is None:
            return CameraTalkStatus(
                camera_name=self.camera_name,
                enabled=False,
                state=TalkState.DISABLED,
            )
        return self._with_talk_backend_diagnostics(await manager.refresh_status())

    def _with_talk_backend_diagnostics(self, status: CameraTalkStatus) -> CameraTalkStatus:
        selector = self._talk_backend_selector
        if (
            selector is None
            or not status.enabled
            or not status.policy_enabled
            or status.capability in {TalkCapabilityState.UNKNOWN, TalkCapabilityState.PROBING}
        ):
            return status.model_copy(update={"backend": None, "backend_reason": None})
        return status.model_copy(
            update={
                "backend": selector.backend,
                "backend_reason": selector.backend_reason,
            }
        )

    async def prepare_talk_session(
        self,
        request: TalkSessionPrepareRequest,
    ) -> TalkSessionPrepareResult:
        """Reserve a push-to-talk session slot for this source."""
        manager = self._talk_manager
        if manager is None:
            return TalkSessionPrepareResult(
                accepted=False,
                refusal_reason=TalkRefusalReason.TALK_DISABLED,
                message="Talk is disabled for this camera",
                input=request.input,
            )
        return await manager.prepare_session(request)

    async def open_talk_session(self, request: TalkSessionOpenRequest) -> TalkSession:
        """Open a push-to-talk camera session for a reserved slot."""
        manager = self._talk_manager
        if manager is None:
            raise TalkManagerError(
                "Talk is disabled for this camera",
                reason=TalkRefusalReason.TALK_DISABLED,
            )
        return await manager.open_session(request)

    async def write_talk_frame(self, session_id: str, frame: bytes) -> None:
        """Forward one PCM talk frame to the source-side talk manager."""
        manager = self._talk_manager
        if manager is None:
            raise TalkManagerError(
                "Talk is disabled for this camera",
                reason=TalkRefusalReason.TALK_DISABLED,
            )
        await manager.write_pcm_frame(session_id, frame)

    async def stop_talk_session(self, session_id: str) -> bool:
        """Stop a push-to-talk session for this source."""
        manager = self._talk_manager
        if manager is None:
            return False
        return await manager.stop_session(session_id)

    async def shutdown(self, timeout: float | None = None) -> None:
        """Stop talk state on the runtime loop before the threaded source shuts down."""
        await self._shutdown_talk_manager_async()
        await super().shutdown(timeout)

    def stop(self, timeout: float | None = None) -> None:
        """Stop the source and release preview resources even if start never ran."""
        if self._thread is None:
            self._cancel_recovery_inspection()
            self._shutdown_live_publisher_once()
            self._shutdown_talk_manager_once()
            return
        super().stop(timeout)

    def _touch_heartbeat(self) -> None:
        self.last_successful_frame = self._clock.now()
        super()._touch_heartbeat()

    def _stop_timeout(self) -> float:
        return 10.0

    def recording_root(self) -> RecordingRoot:
        directory = self.output_dir.absolute()
        root = directory.parent.resolve() / directory.name

        def inspect(path: Path) -> Clip | None:
            return inspect_completed_clip(path, root=root, helper_path=self._inspection_helper_path)

        def publishing(filename: str) -> bool:
            with self._publishing_lock:
                return filename in self._publishing

        return RecordingRoot(self.output_dir, self.camera_name, inspect, publishing)

    def _on_start(self) -> None:
        logger.info("Starting RTSPSource: %s", self.camera_name)

    def _on_stop(self) -> None:
        logger.info("Stopping RTSPSource...")
        try:
            self._preflight.cancel()
        finally:
            self._cancel_recovery_inspection()

    def _cancel_recovery_inspection(self) -> None:
        with self._recovery_inspection_lock:
            inspection = self._recovery_inspection
        if inspection is not None:
            inspection.cancel()
            with self._recovery_inspection_lock:
                if self._recovery_inspection is inspection:
                    self._session_admission.release(inspection)
                    self._recovery_inspection = None

    def _on_stopped(self) -> None:
        logger.info("RTSPSource stopped")

    def _run_startup_preflight_until_ready(self) -> bool:
        """Run startup preflight inside the source worker until it succeeds.

        Camera network liveness is runtime state, not a process startup invariant. The
        RTSP source should therefore keep its worker thread alive and retry preflight
        instead of raising from start(), which causes the runtime worker process to fail
        before the control plane can report or recover from the offline camera.
        """
        if self._preflight_outcome is not None:
            return True

        attempt = 0
        backoff_s = self.reconnect_backoff_s
        backoff_cap_s = 10.0
        first_attempt = True

        while not self._stop_event.is_set():
            attempt += 1
            try:
                self._run_startup_preflight()
            except Exception as exc:
                max_attempts: int | None = self.max_reconnect_attempts or None
                if max_attempts is not None and attempt >= max_attempts:
                    logger.error(
                        "RTSP startup preflight exhausted: camera=%s attempts=%s error=%s",
                        self.camera_name,
                        attempt,
                        exc,
                        exc_info=exc,
                        extra=self._event_extra(
                            "rtsp_startup_preflight_exhausted",
                            attempt=attempt,
                            max_attempts=max_attempts,
                        ),
                    )
                    return False

                self._set_run_state(RTSPRunState.RECONNECTING)
                logger.warning(
                    "RTSP startup preflight failed; retrying in background: "
                    "camera=%s attempt=%s max_attempts=%s error=%s",
                    self.camera_name,
                    attempt,
                    "inf" if max_attempts is None else max_attempts,
                    exc,
                    exc_info=exc,
                    extra=self._event_extra(
                        "rtsp_startup_preflight_retry",
                        attempt=attempt,
                        max_attempts=max_attempts,
                    ),
                )

                sleep_s = self._reconnect_sleep_s(
                    backoff_s=backoff_s,
                    aggressive=True,
                    first_attempt=first_attempt,
                )
                first_attempt = False
                if sleep_s > 0:
                    self._clock.sleep(sleep_s)
                backoff_s = self._bump_reconnect_backoff(
                    backoff_s,
                    backoff_cap_s,
                    aggressive=True,
                )
                continue

            return True

        return False

    def _run_startup_preflight(self) -> None:
        if self._preflight_outcome is not None:
            return

        if self._legacy_ffmpeg_flags:
            logger.warning(
                "Ignoring deprecated stream.ffmpeg_flags for RTSP source %s; startup preflight auto-negotiation is enabled",
                self.camera_name,
            )

        result = self._preflight.run(
            camera_name=self.camera_name,
            primary_rtsp_url=self.rtsp_url,
            detect_rtsp_url=self.detect_rtsp_url,
            shared_media=self._shared_media is not None,
            prefer_shared_main=self.pre_roll_s > 0,
            shared_preview=isinstance(self._live_publisher, RustWebRTCLivePublisher),
            preview_rtsp_url=self.rtsp_url if self._preview_concurrency_requested else None,
            preview_probe_rtsp_url=(
                self.rtsp_url
                if self._preview_concurrency_requested and self._preview_startup_probe_required
                else None
            ),
            preview_audio_enabled=(
                self._preview_concurrency_requested and self._preview_audio_enabled
            ),
        )
        match result:
            case CameraPreflightOutcome() as outcome:
                self._apply_preflight_outcome(outcome)
            case PreflightError() as err:
                logger.warning(
                    "RTSP startup preflight failed: camera=%s stage=%s reason=%s",
                    self.camera_name,
                    err.stage,
                    err.message,
                )
                raise RuntimeError(
                    f"RTSP preflight failed for {self.camera_name} at {err.stage}: {err.message}"
                ) from err
            case _:
                raise RuntimeError(
                    "RTSP startup preflight returned unexpected result type: "
                    f"{type(result).__name__}"
                )

    def _apply_preflight_outcome(self, outcome: CameraPreflightOutcome) -> None:
        self._motion_rtsp_url = outcome.motion_profile.input_url
        if outcome.motion_hardware is not None:
            self.hwaccel_config.hwaccel_device = outcome.motion_hardware.hwaccel_device
            self.hwaccel_config.hwaccel = outcome.motion_hardware.hwaccel

        if isinstance(self._live_publisher, RustWebRTCLivePublisher):
            self._live_publisher.set_audio_available(
                any(
                    probe.url == self.rtsp_url and probe.probe_ok and probe.audio_codec is not None
                    for probe in outcome.diagnostics.probes
                )
            )

        if self._owns_frame_pipeline:
            self._motion_input.set_motion_profile(outcome.motion_profile)
        shared_recording = False
        if self._owns_recorder and isinstance(self._recorder, NativeRecorder):
            recording_probe = next(
                (
                    probe
                    for probe in outcome.diagnostics.probes
                    if probe.probe_ok and probe.url == outcome.recording_profile.input_url
                ),
                None,
            )
            shared_recording = self._recorder.configure_profile(
                outcome.recording_profile,
                video_codec=recording_probe.video_codec if recording_probe is not None else None,
                audio_codec=recording_probe.audio_codec if recording_probe is not None else None,
                shared_pre_roll=self.pre_roll_s > 0
                and outcome.diagnostics.session_mode == "single_stream",
            )

        if (
            self.pre_roll_s > 0
            and self._shared_media is not None
            and shared_recording
            and self._motion_rtsp_url == outcome.recording_profile.input_url
        ):
            self._shared_media.configure_pre_roll(outcome.recording_profile, self.pre_roll_s)

        self._session_admission.configure(
            limit=outcome.diagnostics.session_limit,
            validated_sessions=outcome.diagnostics.validated_sessions,
            motion_shared_url=self._motion_rtsp_url if self._shared_media is not None else None,
            recording_shared_url=outcome.recording_profile.input_url if shared_recording else None,
            stop_preview=self._live_publisher.request_stop,
        )

        if outcome.concurrent_preview_supported is False:
            reason = (
                outcome.concurrent_preview_downgrade_reason
                or "concurrent_preview_unsupported_by_startup_preflight"
            )
            logger.warning(
                "RTSP concurrent preview while recording unavailable; "
                "downgrading preview policy for this process: camera=%s reason=%s",
                self.camera_name,
                reason,
            )
            try:
                self._live_publisher.downgrade_concurrent_preview(reason)
            except Exception as exc:
                logger.warning(
                    "Preview concurrent downgrade sync failed: %s",
                    exc,
                    exc_info=True,
                )

        if self._motion_rtsp_url != self.detect_rtsp_url:
            # Motion stream is pinned away from detect stream, so runtime fallback probing
            # would only introduce nondeterministic behavior.
            self._detect_stream_available = False
            self._detect_fallback_active = False
            self._detect_next_probe_at = None

        # Publish readiness only after discovery-dependent media configuration is applied.
        self._preflight_outcome = outcome
        logger.info(
            "RTSP preflight complete: camera=%s profile=%s session_mode=%s",
            self.camera_name,
            outcome.recording_profile.profile_id(),
            outcome.diagnostics.session_mode,
        )

    def _sanitize_camera_name(self, name: str | None) -> str | None:
        if not name:
            return None
        raw = str(name).strip()
        if not raw:
            return None
        out: list[str] = []
        for ch in raw:
            if ch.isalnum() or ch in ("-", "_"):
                out.append(ch)
            elif ch.isspace():
                out.append("_")
            else:
                out.append("_")
        cleaned = "".join(out).strip("_")
        while "__" in cleaned:
            cleaned = cleaned.replace("__", "_")
        return cleaned or None

    def _recording_prefix(self) -> str:
        if not self.camera_name:
            return ""
        return f"{self.camera_name}_"

    def _make_recording_paths(self, timestamp: str) -> tuple[Path, Path]:
        prefix = self._recording_prefix()
        extension = "mp4"
        if self._preflight_outcome is not None:
            extension = self._preflight_outcome.recording_profile.output_extension
        output_file = self.output_dir / f"{prefix}motion_{timestamp}.{extension}"
        stderr_log = self.output_dir / f"{prefix}recording_{timestamp}.log"
        return output_file, stderr_log

    def _set_recording_state(
        self,
        *,
        proc: RecordingHandle,
        output_file: Path,
        stderr_log: Path,
        start_mono: float,
        start_wall: datetime,
    ) -> None:
        self.recording_process = proc
        self.output_file = output_file
        self._stderr_log = None if isinstance(self._recorder, NativeRecorder) else stderr_log
        self.recording_start_time = start_mono
        self.recording_start_wall = start_wall
        self._recording_id = output_file.name
        self._sync_live_publisher_recording_state()

    def _clear_recording_state(
        self,
    ) -> tuple[
        RecordingHandle | None,
        Path | None,
        float | None,
        datetime | None,
    ]:
        proc = self.recording_process
        output_file = self.output_file
        start_mono = self.recording_start_time
        start_wall = self.recording_start_wall
        self.recording_process = None
        self.output_file = None
        self._stderr_log = None
        self.recording_start_time = None
        self.recording_start_wall = None
        self._recording_id = None
        self._sync_live_publisher_recording_state()
        return proc, output_file, start_mono, start_wall

    def _sync_live_publisher_recording_state(self) -> None:
        try:
            self._live_publisher.sync_recording_active(self.recording_process is not None)
        except Exception as exc:
            logger.warning("Preview recording-state sync failed: %s", exc, exc_info=True)

    def _build_talk_manager(
        self,
        config: RTSPSourceConfig,
        *,
        camera_name: str,
    ) -> TalkManager | None:
        runtime_talk = config.runtime_talk
        camera_talk = config.camera_talk
        if runtime_talk is None or camera_talk is None:
            return None
        enabled = runtime_talk.enabled and camera_talk.policy_enabled
        if not enabled:
            return TalkManager(
                camera_name=self.camera_name,
                enabled=False,
                policy_enabled=camera_talk.policy_enabled,
                supported_codecs=[],
                open_session_factory=self._open_disabled_talk_session,
                max_session_s=runtime_talk.max_session_s,
                idle_timeout_s=runtime_talk.idle_timeout_s,
            )
        selector = self._rebuild_talk_backend_selector()
        return TalkManager(
            camera_name=self.camera_name,
            enabled=True,
            policy_enabled=camera_talk.policy_enabled,
            supported_codecs=selector.supported_codecs,
            supported_codecs_factory=self._selected_talk_supported_codecs,
            open_session_factory=self._open_selected_talk_session,
            capability_probe_factory=self._probe_talk_capability,
            prepare_capability_probe_factory=self._probe_talk_capability_for_session_open,
            prepare_probe_cleanup=self._clear_talk_prepared_probe,
            max_session_s=runtime_talk.max_session_s,
            idle_timeout_s=runtime_talk.idle_timeout_s,
        )

    def _rebuild_talk_backend_selector(self) -> TalkBackendSelector:
        context = self._build_talk_backend_context()
        selector = TalkBackendSelector(
            registry=build_default_talk_backend_registry(),
            context=context,
        )
        self._talk_backend_selector = selector
        return selector

    def _build_talk_backend_context(self) -> TalkBackendContext:
        config = self._talk_context_config
        runtime_talk = config.runtime_talk
        camera_talk = config.camera_talk
        if runtime_talk is None or camera_talk is None:
            raise TalkManagerError(
                "Talk backend selector is not configured",
                reason=TalkRefusalReason.SOURCE_NOT_TALK_CAPABLE,
            )
        source_host = _host_from_uri(self.rtsp_url)
        return TalkBackendContext(
            camera_name=self._talk_context_camera_name,
            source_backend="rtsp",
            runtime_talk=runtime_talk,
            camera_talk=camera_talk,
            source_host=source_host,
            source_uri=config.rtsp_url,
            source_uri_env=config.rtsp_url_env,
            resolved_source_uri=self.rtsp_url,
            source_connect_timeout_s=self.rtsp_connect_timeout_s,
            source_io_timeout_s=self.rtsp_io_timeout_s,
            fingerprint=_fingerprint_from_camera_identity(
                config.camera_identity,
                source_host=source_host,
                local_protocol_hints=self._talk_discovery_hints,
            ),
            resolve_env=os.getenv,
            redact=_redact_rtsp_url,
        )

    def _selected_talk_supported_codecs(self) -> list[str] | None:
        selector = self._talk_backend_selector
        if selector is None:
            return None
        return selector.selected_supported_codecs

    async def _probe_talk_capability(self) -> TalkCapabilityProbeResult:
        return await self._probe_talk_capability_with_auto_discovery(for_session_open=False)

    async def _probe_talk_capability_for_session_open(self) -> TalkCapabilityProbeResult:
        return await self._probe_talk_capability_with_auto_discovery(for_session_open=True)

    async def _clear_talk_prepared_probe(self) -> None:
        selector = self._talk_backend_selector
        if selector is not None:
            await selector.clear_prepared_probe()

    async def _probe_talk_capability_with_auto_discovery(
        self,
        *,
        for_session_open: bool,
    ) -> TalkCapabilityProbeResult:
        selector = self._talk_backend_selector
        if selector is None:
            return TalkCapabilityProbeResult(
                capability=TalkCapabilityState.ERROR,
                refusal_reason=TalkRefusalReason.SOURCE_NOT_TALK_CAPABLE,
                message="Talk backend selector is not configured",
            )

        result = (
            await selector.probe_for_session_open() if for_session_open else await selector.probe()
        )
        if result.capability == TalkCapabilityState.SUPPORTED:
            return result

        if not await self._discover_tapo_local_hint_after_standards_failure():
            return result

        await selector.clear_prepared_probe()
        selector = self._rebuild_talk_backend_selector()
        return (
            await selector.probe_for_session_open() if for_session_open else await selector.probe()
        )

    async def _discover_tapo_local_hint_after_standards_failure(self) -> bool:
        config = self._talk_context_config
        camera_talk = config.camera_talk
        if camera_talk is None or camera_talk.backend != "auto":
            return False
        if self._talk_tapo_discovery_attempted:
            return False
        if TAPO_LOCAL_DISCOVERY_HINT in self._talk_discovery_hints:
            return False
        if TAPO_LOCAL_BACKEND in camera_talk.backends:
            return False

        self._talk_tapo_discovery_attempted = True
        try:
            await detect_tapo_local_endpoint(
                TapoLocalTalkConfig(),
                self._build_talk_backend_context(),
            )
        except (TalkBackendConfigError, TapoUnsupportedEndpointError):
            return False
        except (TapoClientError, asyncio.TimeoutError, TimeoutError, EOFError, OSError):
            logger.debug(
                "Passive Tapo talk discovery failed",
                extra={"camera_name": self.camera_name},
                exc_info=True,
            )
            return False

        self._talk_discovery_hints.add(TAPO_LOCAL_DISCOVERY_HINT)
        logger.info(
            "Passive Tapo talk discovery detected local endpoint",
            extra={"camera_name": self.camera_name},
        )
        return True

    async def _open_selected_talk_session(self, request: TalkSessionOpenRequest) -> TalkSession:
        selector = self._talk_backend_selector
        if selector is None:
            raise TalkManagerError(
                "Talk backend selector is not configured",
                reason=TalkRefusalReason.SOURCE_NOT_TALK_CAPABLE,
            )
        try:
            return await selector.open_session(request)
        except TalkBackendOpenError as exc:
            raise TalkManagerError(str(exc), reason=exc.reason) from exc

    async def _open_disabled_talk_session(self, request: TalkSessionOpenRequest) -> TalkSession:
        _ = request
        raise TalkManagerError(
            "Talk is disabled for this camera",
            reason=TalkRefusalReason.TALK_DISABLED,
        )

    def _build_live_publisher(
        self,
        config: RTSPSourceConfig,
        *,
        camera_name: str,
    ) -> LivePublisher:
        preview_config = config.runtime_preview
        if preview_config is None or not preview_config.enabled:
            return NoopLivePublisher()

        hls_config = preview_config.config
        if isinstance(hls_config, WebRTCPreviewConfig):
            return RustWebRTCLivePublisher(
                camera_name=camera_name,
                rtsp_url=self.rtsp_url,
                config=hls_config,
                idle_timeout_s=preview_config.idle_timeout_s,
                recording_policy=preview_config.recording_policy,
                rtsp_connect_timeout_s=self.rtsp_connect_timeout_s,
                rtsp_io_timeout_s=self.rtsp_io_timeout_s,
                admission=self._session_admission,
                helper_factory=(
                    self._shared_media.preview_client if self._shared_media is not None else None
                ),
            )
        return HLSLivePublisher(
            admission=self._session_admission,
            camera_name=camera_name,
            inspection_helper_path=self._inspection_helper_path,
            rtsp_url=self.rtsp_url,
            storage_dir=hls_config.storage_dir,
            segment_duration_ms=hls_config.segment_duration_ms,
            live_window_segments=hls_config.live_window_segments,
            idle_timeout_s=preview_config.idle_timeout_s,
            recording_policy=preview_config.recording_policy,
            audio_enabled=hls_config.audio_enabled,
            audio_codec=hls_config.audio_codec,
            video_codec=hls_config.video_codec,
            hwaccel_config=self.hwaccel_config,
            rtsp_connect_timeout_s=self.rtsp_connect_timeout_s,
            rtsp_io_timeout_s=self.rtsp_io_timeout_s,
            clock=self._clock,
        )

    def _telemetry_common_fields(self) -> dict[str, object]:
        return {
            "pixel_threshold": self.pixel_threshold,
            "min_changed_pct": self.min_changed_pct,
            "recording_sensitivity_factor": self.recording_sensitivity_factor,
            "blur_kernel": self.blur_kernel,
            "stop_delay": self.motion_stop_delay,
            "max_recording_s": self.max_recording_s,
            "detect_fallback_attempts": self.detect_fallback_attempts,
            "hwaccel": None if self._hwaccel_failed else self.hwaccel_config.hwaccel,
            "hwaccel_device": None if self._hwaccel_failed else self.hwaccel_config.hwaccel_device,
        }

    def _event_extra(self, event_type: str, **fields: object) -> dict[str, object]:
        extra: dict[str, object] = {
            "kind": "event",
            "event_type": event_type,
            "camera_name": self.camera_name,
            "recording_id": self._recording_id,
        }
        extra.update(self._telemetry_common_fields())
        extra.update(fields)
        return extra

    def _note_hwaccel_failure(self) -> None:
        self._hwaccel_failed = True

    def _retry_recovery_cleanup(self, inspection: InspectionGroup) -> bool:
        # Admission can ask from another consumer while stop or recovery owns the inspection.
        if not self._recovery_inspection_lock.acquire(blocking=False):
            return False
        try:
            if self._recovery_inspection is inspection:
                inspection.close()
                self._recovery_inspection = None
            return True
        except InspectionFailure:
            return False
        finally:
            self._recovery_inspection_lock.release()

    def _probe_stream_info(
        self,
        rtsp_url: str,
        *,
        timeout_s: float = 10.0,
    ) -> ProbeStreamInfo | None:
        with self._recovery_inspection_lock:
            if self._stop_event.is_set():
                return None
            if self._recovery_inspection is not None:
                # A failed cleanup retains the camera slot. Retry it before
                # starting the next scheduled recovery probe.
                self._recovery_inspection.close()
                self._session_admission.release(self._recovery_inspection)
                self._recovery_inspection = None
            inspection = InspectionGroup(
                helper_path=self._inspection_helper_path,
                total_timeout_s=timeout_s + 3.0,
                connect_timeout_s=self.rtsp_connect_timeout_s,
                io_timeout_s=self.rtsp_io_timeout_s,
            )
            if not self._session_admission.acquire(inspection, role="inspection"):
                return None
            self._recovery_inspection = inspection
        try:
            result = NativeStreamDiscovery(
                rtsp_connect_timeout_s=self.rtsp_connect_timeout_s,
                rtsp_io_timeout_s=self.rtsp_io_timeout_s,
                command_timeout_s=timeout_s,
                inspection=inspection,
            ).probe(camera_key=self.camera_name, candidate_urls=[rtsp_url])
        finally:
            with self._recovery_inspection_lock:
                try:
                    inspection.close()
                except InspectionFailure:
                    self._session_admission.retain_until_detached(
                        inspection, lambda: self._retry_recovery_cleanup(inspection)
                    )
                    raise
                self._session_admission.release(inspection)
                self._recovery_inspection = None
        if isinstance(result, CameraProbeResult):
            return next((stream for stream in result.streams if stream.probe_ok), None)
        return None

    def _redact_rtsp_url(self, url: str) -> str:
        return _redact_rtsp_url(url)

    def detect_motion(
        self, frame: npt.NDArray[np.uint8], *, threshold: float | None = None
    ) -> bool:
        """Return True if motion detected in frame."""
        return self._motion_detector.detect(frame, threshold=threshold)

    def _recording_failure_fields(self) -> dict[str, object]:
        if isinstance(self._recorder, NativeRecorder) and self._recorder.failure_reason is not None:
            return {"reason": self._recorder.failure_reason}
        return {}

    def check_recording_health(self) -> bool:
        """Check if recording process is still alive."""
        if self.recording_process and not self._recorder.is_alive(self.recording_process):
            proc = self.recording_process
            output_file = self.output_file
            exit_code = proc.returncode
            if isinstance(self._recorder, NativeRecorder) and exit_code == 0:
                self.stop_recording()
                return False

            logger.warning("Recording process died unexpectedly (exit code: %s)", exit_code)
            if output_file:
                logger.error(
                    "Recording process died",
                    extra=self._event_extra(
                        "recording_process_died",
                        recording_id=output_file.name,
                        recording_path=str(output_file),
                        exit_code=exit_code,
                        pid=proc.pid,
                        **self._recording_failure_fields(),
                    ),
                )

            log_file: Path | None = None
            if self._stderr_log and self._stderr_log.exists():
                log_file = self._stderr_log
            elif output_file and not isinstance(self._recorder, NativeRecorder):
                stem = output_file.stem
                if "motion_" in stem:
                    prefix_part, timestamp = stem.split("motion_", 1)
                    candidate = output_file.parent / f"{prefix_part}recording_{timestamp}.log"
                    if candidate.exists():
                        log_file = candidate

            if log_file:
                try:
                    with open(log_file) as f:
                        error_lines = f.read()
                        if error_lines:
                            logger.warning("Recording error log:\n%s", error_lines[-1000:])
                except Exception as e:
                    logger.warning("Could not read log file: %s", e, exc_info=True)

            cleared_proc, cleared_output, start_mono, start_wall = self._clear_recording_state()
            if cleared_proc is not None:
                self._finish_writer(cleared_proc, cleared_output, start_wall, start_mono)
            return False
        return True

    def start_recording(self) -> None:
        """Start a recording with the selected audio profile."""
        if self.recording_process or self._stop_event.is_set():
            return
        now = self._clock.now()
        if not self._recording_backoff_ready(now):
            return

        self.output_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        output_file, stderr_log = self._make_recording_paths(timestamp)
        log_fields = (
            {} if isinstance(self._recorder, NativeRecorder) else {"stderr_log": str(stderr_log)}
        )

        proc = self._start_writer(output_file, stderr_log)
        if not proc:
            if self._stop_event.is_set():
                return
            self._bump_recording_backoff(now)
            logger.error(
                "Recording failed to start",
                extra=self._event_extra(
                    "recording_start_error",
                    recording_id=output_file.name,
                    recording_path=str(output_file),
                    **log_fields,
                    **self._recording_failure_fields(),
                ),
            )
            return

        self._set_recording_state(
            proc=proc,
            output_file=output_file,
            stderr_log=stderr_log,
            start_mono=self._clock.now(),
            start_wall=datetime.now(),
        )
        self._reset_recording_backoff()

        logger.info("Started recording: %s (PID: %s)", output_file, proc.pid)
        if log_fields:
            logger.debug("Recording logs: %s", stderr_log)
        recording_url = (
            self._preflight_outcome.recording_profile.input_url
            if self._preflight_outcome is not None
            else self.rtsp_url
        )
        logger.info(
            "Recording started",
            extra=self._event_extra(
                "recording_start",
                recording_id=output_file.name,
                recording_path=str(output_file),
                pid=proc.pid,
                detect_stream_source=(
                    self._detect_rtsp_url_source
                    if self._motion_rtsp_url == self.detect_rtsp_url
                    else "recording_stream"
                ),
                detect_stream_is_same=self._motion_rtsp_url == recording_url,
                **log_fields,
            ),
        )

    def stop_recording(self) -> None:
        """Stop the recorder and hand off successfully finalized clips."""
        if not self.recording_process:
            return

        proc, output_file, started_at, started_wall = self._clear_recording_state()
        if proc is not None:
            self._finish_writer(proc, output_file, started_wall, started_at)

        if output_file:
            duration_s = (self._clock.now() - started_at) if started_at else None
            logger.info(
                "Recording stopped",
                extra=self._event_extra(
                    "recording_stop",
                    recording_id=output_file.name,
                    recording_path=str(output_file),
                    duration_s=duration_s,
                    last_changed_pct=self._last_motion_observation.changed_pct,
                    last_changed_pixels=self._last_motion_observation.changed_pixels,
                ),
            )

    def _start_writer(self, output_file: Path, stderr_log: Path) -> RecordingHandle | None:
        with self._publishing_lock:
            self._publishing.add(output_file.name)
        proc = None
        try:
            # A previous event's backoff can delay the first attempt. Consume
            # the request here so retries and rotation always start live.
            use_pre_roll = self._pre_roll_pending
            self._pre_roll_pending = False
            if use_pre_roll and isinstance(self._recorder, NativeRecorder):
                proc = self._recorder.start(output_file, stderr_log, use_pre_roll=True)
            else:
                proc = self._recorder.start(output_file, stderr_log)
            return proc
        finally:
            if proc is None:
                with self._publishing_lock:
                    self._publishing.discard(output_file.name)

    def _finish_writer(
        self,
        proc: RecordingHandle,
        output_file: Path | None,
        started_wall: datetime | None,
        started_mono: float | None,
    ) -> None:
        try:
            if self._stop_recording_process(proc, output_file):
                self._finalize_clip(proc, output_file, started_wall, started_mono)
        finally:
            if output_file is not None:
                with self._publishing_lock:
                    self._publishing.discard(output_file.name)

    def _stop_recording_process(self, proc: RecordingHandle, output_file: Path | None) -> bool:
        try:
            finalized = self._recorder.stop(proc, output_file)
        except Exception:
            logger.exception("Failed while stopping recording process (PID: %s)", proc.pid)
            return False
        if finalized is False:
            logger.warning(
                "Skipping clip handoff because recording was not finalized: %s",
                output_file,
                extra={
                    "recording_id": output_file.name if output_file else None,
                    **self._recording_failure_fields(),
                },
            )
            return False
        return True

    def _rotate_recording_if_needed(self) -> None:
        if self.recording_process is None or self.recording_start_time is None:
            return

        now = self._clock.now()
        if (now - self.recording_start_time) < self.max_recording_s:
            return

        if self.last_motion_time is None:
            return

        if (now - self.last_motion_time) > self.motion_stop_delay:
            return

        old_proc = self.recording_process
        old_output = self.output_file
        old_started_wall = self.recording_start_wall
        old_started_mono = self.recording_start_time

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        new_output, new_log = self._make_recording_paths(timestamp)

        logger.info(
            "Max recording length reached (%.1fs), rotating to: %s",
            self.max_recording_s,
            new_output,
        )

        new_proc = self._start_writer(new_output, new_log)
        if new_proc:
            self.last_motion_time = now
            self._set_recording_state(
                proc=new_proc,
                output_file=new_output,
                stderr_log=new_log,
                start_mono=self._clock.now(),
                start_wall=datetime.now(),
            )

            if old_output:
                logger.info(
                    "Recording rotated",
                    extra=self._event_extra(
                        "recording_rotate",
                        recording_id=old_output.name,
                        recording_path=str(old_output),
                        new_recording_id=new_output.name,
                        new_recording_path=str(new_output),
                    ),
                )

            self._finish_writer(old_proc, old_output, old_started_wall, old_started_mono)
            return

        if self._stop_event.is_set():
            return  # Normal source cleanup still owns the previous clip.
        logger.warning(
            "Rotation start failed; stopping current recording and retrying",
            extra=self._recording_failure_fields(),
        )
        proc, output_file, started_mono, started_wall = self._clear_recording_state()
        if proc is not None:
            self._finish_writer(proc, output_file, started_wall, started_mono)
        self.start_recording()

    def _start_frame_pipeline(self) -> None:
        try:
            self._motion_input.stop()
        except Exception:
            logger.exception("Error stopping frame pipeline before start")
        self._motion_input.start(self._motion_rtsp_url)
        self._motion_detector.reset()
        self._last_motion_observation = MotionObservation(
            motion=False, changed_pixels=0, changed_pct=0.0
        )
        self._motion_debug_frame_count = 0

    def _stop_frame_pipeline(self) -> None:
        self._motion_input.stop()
        self._motion_detector.reset()
        self._last_motion_observation = MotionObservation(
            motion=False, changed_pixels=0, changed_pct=0.0
        )
        self._motion_debug_frame_count = 0

    def _wait_for_first_frame(self, timeout_s: float) -> bool:
        return self._motion_input.discard_frame(timeout_s)

    def _on_reconnect_attempt_failed(self, attempted_url: str) -> None:
        if not self._detect_fallback_active:
            return
        if not self._detect_stream_available:
            return

        if attempted_url == self.rtsp_url:
            self._motion_rtsp_url = self.detect_rtsp_url
            logger.info(
                "Reconnect fallback: retrying detect stream",
                extra=self._event_extra(
                    "detect_fallback_reconnect_probe",
                    detect_stream_source=getattr(self, "_detect_rtsp_url_source", None),
                    detect_stream_is_same=False,
                ),
            )
            return

        if attempted_url == self.detect_rtsp_url:
            self._motion_rtsp_url = self.rtsp_url

    def _on_reconnect_attempt_succeeded(self, attempted_url: str) -> None:
        if not self._detect_fallback_active:
            return
        if attempted_url != self.detect_rtsp_url:
            return

        self._detect_fallback_active = False
        self._detect_next_probe_at = None
        self._detect_probe_backoff_s = self._detect_probe_interval_s
        logger.info(
            "Detect stream restored during reconnect; using detect stream again",
            extra=self._event_extra(
                "detect_fallback_recovered",
                detect_stream_source=getattr(self, "_detect_rtsp_url_source", None),
                detect_stream_is_same=False,
            ),
        )

    def _reconnect_frame_pipeline(self, *, aggressive: bool) -> bool:
        initial_backoff_s = 0.2 if aggressive else float(self.reconnect_backoff_s)
        backoff_s = initial_backoff_s
        backoff_cap_s = 10.0 if aggressive else float(self.reconnect_backoff_s)

        first_attempt = True
        while not self._stop_event.is_set():
            if self.recording_process is not None:
                self.check_recording_health()
            self.reconnect_count += 1

            if self.max_reconnect_attempts == 0:
                logger.warning(
                    "Reconnect attempt %s (mode=%s max=inf)...",
                    self.reconnect_count,
                    "aggressive" if aggressive else "normal",
                    extra=self._event_extra(
                        "rtsp_reconnect_attempt",
                        attempt=self.reconnect_count,
                        max_attempts=None,
                        mode="aggressive" if aggressive else "normal",
                        detect_is_fallback=self._detect_fallback_active,
                        motion_rtsp_url=self._redact_rtsp_url(self._motion_rtsp_url),
                    ),
                )
            else:
                logger.warning(
                    "Reconnect attempt %s/%s (mode=%s)...",
                    self.reconnect_count,
                    self.max_reconnect_attempts,
                    "aggressive" if aggressive else "normal",
                    extra=self._event_extra(
                        "rtsp_reconnect_attempt",
                        attempt=self.reconnect_count,
                        max_attempts=self.max_reconnect_attempts,
                        mode="aggressive" if aggressive else "normal",
                        detect_is_fallback=self._detect_fallback_active,
                        motion_rtsp_url=self._redact_rtsp_url(self._motion_rtsp_url),
                    ),
                )

            sleep_s = self._reconnect_sleep_s(
                backoff_s=backoff_s,
                aggressive=aggressive,
                first_attempt=first_attempt,
            )
            first_attempt = False

            if sleep_s > 0:
                logger.debug("Waiting %.2fs before reconnect...", sleep_s)
                self._clock.sleep(sleep_s)

            attempted_url = self._motion_rtsp_url
            try:
                self._start_frame_pipeline()
            except Exception as exc:
                logger.warning("Failed to restart frame pipeline: %s", exc, exc_info=True)
                triggered_fallback = self._note_detect_failure(self._clock.now())
                if self._reconnect_exhausted(aggressive=aggressive):
                    return False
                if triggered_fallback:
                    backoff_s = initial_backoff_s
                    first_attempt = True
                    continue
                self._on_reconnect_attempt_failed(attempted_url)
                backoff_s = self._bump_reconnect_backoff(
                    backoff_s,
                    backoff_cap_s,
                    aggressive=aggressive,
                )
                continue

            startup_timeout_s = min(2.0, max(0.5, float(self.frame_timeout_s)))
            if self._wait_for_first_frame(startup_timeout_s):
                logger.info(
                    "Reconnected successfully",
                    extra=self._event_extra(
                        "rtsp_reconnect_success",
                        attempt=self.reconnect_count,
                        mode="aggressive" if aggressive else "normal",
                        detect_is_fallback=self._detect_fallback_active,
                        motion_rtsp_url=self._redact_rtsp_url(self._motion_rtsp_url),
                    ),
                )
                self._on_reconnect_attempt_succeeded(attempted_url)
                self.reconnect_count = 0
                self._detect_failure_count = 0
                self._detect_fallback_deferred = False
                return True

            logger.warning("Frame pipeline restarted but still no frames; retrying...")
            triggered_fallback = self._note_detect_failure(self._clock.now())
            try:
                self._stop_frame_pipeline()
            except Exception as exc:
                logger.warning(
                    "Failed to stop frame pipeline after reconnect: %s",
                    exc,
                    exc_info=True,
                )
            if self._reconnect_exhausted(aggressive=aggressive):
                return False
            if not triggered_fallback:
                self._on_reconnect_attempt_failed(attempted_url)
            backoff_s = self._bump_reconnect_backoff(
                backoff_s,
                backoff_cap_s,
                aggressive=aggressive,
            )

        return False

    def _reconnect_sleep_s(
        self,
        *,
        backoff_s: float,
        aggressive: bool,
        first_attempt: bool,
    ) -> float:
        if first_attempt and aggressive:
            return 0.0
        jitter = random.uniform(0.0, min(0.25, backoff_s * 0.25))
        return backoff_s + jitter

    def _bump_reconnect_backoff(
        self,
        backoff_s: float,
        backoff_cap_s: float,
        *,
        aggressive: bool,
    ) -> float:
        if not aggressive:
            return backoff_s
        return _next_backoff(backoff_s, backoff_cap_s)

    def _recording_backoff_ready(self, now: float) -> bool:
        next_retry = self._recording_next_restart_at
        if next_retry is None or now >= next_retry:
            return True
        remaining = next_retry - now
        logger.debug("Recording restart backoff active (%.2fs remaining)", remaining)
        return False

    def _bump_recording_backoff(self, now: float) -> None:
        if self._recording_restart_backoff_s <= 0:
            self._recording_restart_backoff_s = self._recording_restart_base_s
        else:
            self._recording_restart_backoff_s = _next_backoff(
                self._recording_restart_backoff_s,
                self._recording_restart_backoff_max_s,
            )
        self._recording_next_restart_at = now + self._recording_restart_backoff_s

    def _reset_recording_backoff(self) -> None:
        self._recording_restart_backoff_s = 0.0
        self._recording_next_restart_at = None

    def _reconnect_exhausted(self, *, aggressive: bool) -> bool:
        if self.max_reconnect_attempts <= 0:
            return False
        if self.reconnect_count < self.max_reconnect_attempts:
            return False
        logger.error(
            "Max reconnect attempts reached. Camera may be offline.",
            extra=self._event_extra(
                "rtsp_reconnect_failed",
                attempt=self.reconnect_count,
                max_attempts=self.max_reconnect_attempts,
                mode="aggressive" if aggressive else "normal",
                detect_is_fallback=self._detect_fallback_active,
                motion_rtsp_url=self._redact_rtsp_url(self._motion_rtsp_url),
            ),
        )
        return True

    def _note_detect_failure(self, now: float) -> bool:
        if not self._detect_stream_available:
            return False
        if self._motion_rtsp_url != self.detect_rtsp_url:
            return False
        if self._detect_fallback_active:
            return False
        if self.detect_fallback_attempts <= 0:
            return False

        self._detect_failure_count = min(
            self._detect_failure_count + 1,
            self.detect_fallback_attempts,
        )
        if self._detect_failure_count < self.detect_fallback_attempts:
            return False

        if self.recording_process is not None:
            if not self._detect_fallback_deferred:
                logger.warning(
                    "Detect fallback deferred while recording",
                    extra=self._event_extra(
                        "detect_fallback_deferred",
                        detect_stream_source=getattr(self, "_detect_rtsp_url_source", None),
                        detect_stream_is_same=False,
                    ),
                )
                self._detect_fallback_deferred = True
            return False

        self._activate_detect_fallback(now)
        return True

    def _activate_detect_fallback(self, now: float) -> None:
        self._detect_fallback_active = True
        self._detect_fallback_deferred = False
        self._detect_failure_count = 0
        self._motion_rtsp_url = self.rtsp_url
        self._detect_next_probe_at = now + self._detect_probe_interval_s
        self._detect_probe_backoff_s = self._detect_probe_interval_s
        logger.warning(
            "Detect stream failed; falling back to main RTSP stream",
            extra=self._event_extra(
                "detect_fallback_enabled",
                detect_stream_source=getattr(self, "_detect_rtsp_url_source", None),
                detect_stream_is_same=False,
            ),
        )

    def _schedule_detect_probe(self, now: float) -> None:
        self._detect_next_probe_at = now + self._detect_probe_backoff_s
        self._detect_probe_backoff_s = _next_backoff(
            self._detect_probe_backoff_s,
            self._detect_probe_backoff_max_s,
        )

    def _maybe_recover_detect_stream(self, now: float) -> bool:
        if not self._detect_fallback_active:
            return False
        if not self._detect_stream_available:
            return False
        if self._detect_next_probe_at is not None and now < self._detect_next_probe_at:
            return False

        try:
            info = self._probe_stream_info(self.detect_rtsp_url, timeout_s=3.0)
        except InspectionFailure as exc:
            # Recovery is optional. An unconfirmed inspection keeps its claim and
            # its next scheduled attempt retries teardown before reopening.
            logger.warning("Detect stream recovery deferred", extra={"reason": exc.code})
            info = None
        if not info or not info.width or not info.height:
            self._schedule_detect_probe(now)
            return False

        logger.info(
            "Detect stream recovered; attempting switch back",
            extra=self._event_extra(
                "detect_fallback_recovering",
                detect_stream_source=getattr(self, "_detect_rtsp_url_source", None),
                detect_stream_is_same=False,
            ),
        )

        self._motion_rtsp_url = self.detect_rtsp_url
        try:
            self._start_frame_pipeline()
            startup_timeout_s = min(2.0, max(0.5, float(self.frame_timeout_s)))
            if self._wait_for_first_frame(startup_timeout_s):
                self._detect_fallback_active = False
                self._detect_next_probe_at = None
                self._detect_probe_backoff_s = self._detect_probe_interval_s
                logger.info(
                    "Detect stream restored; using detect stream again",
                    extra=self._event_extra(
                        "detect_fallback_recovered",
                        detect_stream_source=getattr(self, "_detect_rtsp_url_source", None),
                        detect_stream_is_same=False,
                    ),
                )
                return True
        except Exception as exc:
            logger.warning("Detect stream switch failed: %s", exc, exc_info=True)

        self._motion_rtsp_url = self.rtsp_url
        self._detect_fallback_active = True
        self._schedule_detect_probe(now)
        try:
            self._start_frame_pipeline()
        except Exception as exc:
            logger.warning(
                "Failed to restart fallback pipeline after detect switch: %s",
                exc,
                exc_info=True,
            )
        return False

    def _recording_threshold(self) -> float:
        if self.recording_sensitivity_factor <= 0:
            return self.min_changed_pct
        return max(0.0, self.min_changed_pct / self.recording_sensitivity_factor)

    def _set_run_state(self, state: RTSPRunState) -> None:
        if self._run_state == state:
            return
        logger.debug("RTSP state change: %s -> %s", self._run_state, state)
        self._run_state = state

    def _ensure_recording(self, now: float) -> None:
        proc = self.recording_process
        if proc:
            if not self.check_recording_health():
                if proc.returncode != 0 or not isinstance(self._recorder, NativeRecorder):
                    logger.warning(
                        "Recording died, attempting restart",
                        extra=self._event_extra(
                            "recording_restart_attempt",
                            reason="health_check",
                        ),
                    )
                if self.last_motion_time is not None and (
                    (now - self.last_motion_time) <= self.motion_stop_delay
                ):
                    self.start_recording()
                    if self.recording_process:
                        logger.info(
                            "Recording restarted",
                            extra=self._event_extra(
                                "recording_restart",
                                reason="health_check",
                            ),
                        )
                else:
                    self.last_motion_time = None
            return

        if (
            self.last_motion_time is not None
            and (now - self.last_motion_time) <= self.motion_stop_delay
        ):
            logger.warning(
                "Recording missing while motion is recent; restarting",
                extra=self._event_extra(
                    "recording_restart_attempt",
                    reason="missing",
                ),
            )
            self.start_recording()
            if self.recording_process:
                logger.info(
                    "Recording restarted",
                    extra=self._event_extra(
                        "recording_restart",
                        reason="missing",
                    ),
                )
        elif (
            self.last_motion_time is not None
            and (now - self.last_motion_time) > self.motion_stop_delay
        ):
            self.last_motion_time = None
            self._pre_roll_pending = False

    def cleanup(self) -> None:
        """Clean up resources."""
        logger.info("Cleaning up...")
        try:
            self._cancel_recovery_inspection()
        except InspectionFailure as exc:
            logger.warning("Detect stream inspection cleanup pending", extra={"reason": exc.code})
        try:
            self.stop_recording()
        except Exception:
            logger.exception("Error stopping recording")
        try:
            self._stop_frame_pipeline()
        except Exception:
            logger.exception("Error stopping frame pipeline")
        self._shutdown_live_publisher_once()
        self._shutdown_talk_manager_once()
        if self._owns_recorder and isinstance(self._recorder, NativeRecorder):
            try:
                self._recorder.shutdown()
            except HelperError:
                logger.exception("Error stopping recording worker")
        if self._shared_media is not None:
            try:
                self._shared_media.shutdown()
            except Exception:
                logger.exception("Error stopping shared media worker")

    async def _shutdown_talk_manager_async(self) -> None:
        if self._talk_manager_shutdown:
            return
        manager = self._talk_manager
        if manager is None:
            self._talk_manager_shutdown = True
            return
        try:
            await manager.shutdown()
        except Exception:
            logger.exception("Error stopping talk manager")
        finally:
            self._talk_manager_shutdown = True

    def _shutdown_talk_manager_once(self) -> None:
        if self._talk_manager_shutdown:
            return
        manager = self._talk_manager
        if manager is None:
            self._talk_manager_shutdown = True
            return
        try:
            manager.shutdown_sync(timeout_s=self._stop_timeout())
        except Exception:
            logger.exception("Error stopping talk manager")
        finally:
            self._talk_manager_shutdown = True

    def _shutdown_live_publisher_once(self) -> None:
        if self._live_publisher_shutdown:
            return
        try:
            self._live_publisher.shutdown()
        except Exception:
            logger.exception("Error stopping live publisher")
        finally:
            self._live_publisher_shutdown = True

    def _finalize_clip(
        self,
        proc: RecordingHandle,
        output_file: Path | None,
        started_wall: datetime | None,
        started_mono: float | None,
    ) -> None:
        if output_file is None:
            return
        try:
            if (
                output_file.is_symlink()
                or not output_file.is_file()
                or output_file.stat().st_size == 0
            ):
                return
        except Exception as exc:
            logger.warning(
                "Failed to stat output clip %s: %s",
                output_file,
                exc,
                exc_info=True,
            )
            return

        if isinstance(self._recorder, NativeRecorder):
            clip = self._recorder.completed_clip(proc)
            if clip is not None:
                self._emit_clip(clip)
            return

        end_ts = datetime.now()
        if started_wall is None:
            if started_mono is not None:
                duration_s = time.monotonic() - started_mono
                start_ts = end_ts - timedelta(seconds=duration_s)
            else:
                start_ts = end_ts
                duration_s = 0.0
        else:
            start_ts = started_wall
            duration_s = (end_ts - start_ts).total_seconds()

        clip = Clip(
            clip_id=output_file.stem,
            camera_name=self.camera_name,
            local_path=output_file,
            start_ts=start_ts,
            end_ts=end_ts,
            duration_s=duration_s,
            source_backend="rtsp",
        )

        self._emit_clip(clip)

    @staticmethod
    def _normalize_blur_kernel(blur_kernel: int) -> int:
        kernel = int(blur_kernel)
        if kernel < 0:
            return 0
        if kernel % 2 == 0 and kernel != 0:
            return kernel + 1
        return kernel

    def _log_startup_info(self) -> None:
        logger.info("Connecting to camera...")
        logger.info(
            "Motion: pixel_threshold=%s min_changed_pct=%.3f%% blur=%s stop_delay=%.1fs max_recording_s=%.1fs",
            self.pixel_threshold,
            self.min_changed_pct,
            self.blur_kernel,
            self.motion_stop_delay,
            self.max_recording_s,
        )
        logger.info(
            "Motion thresholds: idle=%.3f%% recording=%.3f%% (recording_sensitivity_factor=%.2f)",
            self.min_changed_pct,
            self._recording_threshold(),
            self.recording_sensitivity_factor,
        )
        logger.info("Max reconnect attempts: %s", self.max_reconnect_attempts)
        if self.max_reconnect_attempts == 0:
            logger.info("Reconnect policy: retry forever")
        if self._detect_stream_available:
            logger.info("Detect fallback attempts: %s", self.detect_fallback_attempts)

        if self.hwaccel_config.is_available:
            device_info = (
                f" (device: {self.hwaccel_config.hwaccel_device})"
                if self.hwaccel_config.hwaccel_device
                else ""
            )
            logger.info("Hardware acceleration: %s%s", self.hwaccel_config.hwaccel, device_info)
        else:
            logger.info("Hardware acceleration: disabled (using software decoding)")

        if self._preflight_outcome is not None:
            selected = self._preflight_outcome
            logger.info(
                "Preflight-selected recording profile=%s session_mode=%s",
                selected.recording_profile.profile_id(),
                selected.diagnostics.session_mode,
            )
            logger.info("Motion detection: 320x240@10fps (downscaled for efficiency)")
            return

        logger.warning("Preflight outcome missing at startup; using runtime defaults")

    def _handle_frame_timeout(self) -> bool:
        pipe_status = self._motion_input.exit_code()
        if pipe_status is not None:
            logger.error(
                "Frame pipeline exited (code: %s). Check logs: %s/frame_pipeline.log",
                pipe_status,
                self.output_dir,
            )
        else:
            logger.warning(
                "No frames received for %.1fs (stall). Last frame %.1fs ago.",
                self.frame_timeout_s,
                self._clock.now() - self.last_successful_frame,
            )

        aggressive = self.recording_process is None
        return self._reconnect_frame_pipeline(aggressive=aggressive)

    def _stall_grace_remaining(self, now: float) -> float:
        if not self.recording_process or self.last_motion_time is None:
            return 0.0
        return max(0.0, self.motion_stop_delay - (now - self.last_motion_time))

    def _enter_stalled(self, now: float, remaining: float) -> None:
        self._stall_grace_until = now + remaining
        logger.warning(
            "Frame pipeline stalled; keeping recording alive for %.1fs",
            remaining,
        )

    def _handle_stalled_wait(self, now: float) -> bool:
        if self._stall_grace_until is None or now >= self._stall_grace_until:
            return False
        self._set_run_state(RTSPRunState.STALLED)
        self._clock.sleep(min(0.5, self._stall_grace_until - now))
        return True

    def _handle_reconnect_needed(self, now: float) -> tuple[bool, bool]:
        self._set_run_state(RTSPRunState.RECONNECTING)
        if self._handle_frame_timeout():
            return True, False
        remaining = self._stall_grace_remaining(now)
        if remaining > 0:
            self._enter_stalled(now, remaining)
            self._handle_stalled_wait(now)
            return True, True
        return False, False

    def _handle_heartbeat(
        self,
        now: float,
        frame_count: int,
        last_heartbeat: float,
    ) -> tuple[bool, bool, float]:
        if now - last_heartbeat <= self.heartbeat_s:
            return True, False, last_heartbeat

        logger.debug(
            "[HEARTBEAT] Processed %s frames, recording=%s",
            frame_count,
            self.recording_process is not None,
        )
        if not self._motion_input.is_running():
            logger.error(
                "Frame pipeline died! Exit code: %s",
                self._motion_input.exit_code(),
            )
            ok, stalled = self._handle_reconnect_needed(now)
            if not ok:
                return False, False, last_heartbeat
            return True, stalled, now

        return True, False, now

    def _handle_missing_frame(self, now: float) -> bool:
        if self._handle_stalled_wait(now):
            return True
        ok, _ = self._handle_reconnect_needed(now)
        return ok

    def _handle_motion_detected(self, now: float, frame_count: int) -> None:
        logger.debug(
            "[MOTION DETECTED at frame %s] changed_pct=%.3f%%",
            frame_count,
            self._last_motion_observation.changed_pct,
        )
        if not self.recording_process and (
            self.last_motion_time is None or now - self.last_motion_time > self.motion_stop_delay
        ):
            self._pre_roll_pending = self.pre_roll_s > 0
        self.last_motion_time = now
        if not self.recording_process:
            logger.debug("-> Starting new recording...")
            self.start_recording()
            if not self.recording_process:
                logger.error("-> Recording failed to start!")

    def _update_recording_state(self, now: float) -> None:
        if self.recording_process and self.last_motion_time is not None:
            if now - self.last_motion_time > self.motion_stop_delay:
                logger.info(
                    "No motion for %.1fs > stop_delay=%.1fs (last changed_pct=%.3f%%), stopping",
                    now - self.last_motion_time,
                    self.motion_stop_delay,
                    self._last_motion_observation.changed_pct,
                )
                self.stop_recording()
                self.last_motion_time = None
                self._set_run_state(RTSPRunState.IDLE)
                return

            self._rotate_recording_if_needed()
            self._set_run_state(RTSPRunState.RECORDING)
            return

        self._set_run_state(RTSPRunState.IDLE)

    def _process_frame(
        self,
        frame: npt.NDArray[np.uint8],
        now: float,
        frame_count: int,
    ) -> None:
        motion_detected = self.detect_motion(frame, threshold=self._motion_threshold())
        self._process_motion_observation(
            MotionObservation(
                motion=motion_detected,
                changed_pixels=self._motion_detector.last_changed_pixels,
                changed_pct=self._motion_detector.last_changed_pct,
            ),
            now,
            frame_count,
        )

    def _motion_threshold(self) -> float:
        return (
            self._recording_threshold()
            if self.recording_process is not None
            else self.min_changed_pct
        )

    def _process_motion_observation(
        self, observation: MotionObservation, now: float, frame_count: int
    ) -> None:
        self._last_motion_observation = observation
        if self.debug_motion:
            self._motion_debug_frame_count += 1
            if self._motion_debug_frame_count % 100 == 0:
                logger.debug(
                    "Motion check: changed_pct=%.3f%% changed_px=%s pixel_threshold=%s min_changed_pct=%.3f%% blur=%s",
                    observation.changed_pct,
                    observation.changed_pixels,
                    self.pixel_threshold,
                    self.min_changed_pct,
                    self.blur_kernel,
                )
        if observation.motion:
            self._handle_motion_detected(now, frame_count)

        if self.recording_process or self.last_motion_time is not None:
            self._ensure_recording(now)

        self._update_recording_state(now)

    # State flow (simplified):
    # Idle -> Recording (motion)
    # Recording -> Stalled (frame timeout) -> Reconnecting -> Recording/Idle
    # Recording -> Idle (no motion for stop_delay)
    def _run(self) -> None:
        """Start monitoring camera for motion and recording videos."""
        try:
            if not self._run_startup_preflight_until_ready():
                return

            self._log_startup_info()
            try:
                self._start_frame_pipeline()
            except Exception as exc:
                logger.warning("Initial frame pipeline start failed: %s", exc, exc_info=True)
                if not self._reconnect_frame_pipeline(aggressive=True):
                    return

            logger.info("Connected, monitoring for motion...")
            self.reconnect_count = 0
            self._set_run_state(RTSPRunState.IDLE)

            frame_count = 0
            last_heartbeat = self._clock.now()

            while not self._stop_event.is_set():
                now = self._clock.now()
                if self._handle_stalled_wait(now):
                    continue

                ok, stalled, last_heartbeat = self._handle_heartbeat(
                    now,
                    frame_count,
                    last_heartbeat,
                )
                if not ok:
                    break
                if stalled:
                    continue

                if self._maybe_recover_detect_stream(now):
                    self._set_run_state(RTSPRunState.RECONNECTING)
                    continue

                frame_count += 1

                observation = self._motion_input.read_motion(
                    timeout_s=self.frame_timeout_s, threshold=self._motion_threshold()
                )
                if observation is None:
                    now = self._clock.now()
                    if self._handle_missing_frame(now):
                        continue
                    break

                self._stall_grace_until = None
                now = self._clock.now()
                self._process_motion_observation(observation, now, frame_count)

        except Exception as e:
            logger.exception("Unexpected error: %s", e)
        finally:
            self.cleanup()
