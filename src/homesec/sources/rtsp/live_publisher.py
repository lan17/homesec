from __future__ import annotations

import logging
import shutil
from dataclasses import dataclass
from pathlib import Path
from threading import Event, RLock, Thread, current_thread
from typing import Literal, Protocol

from homesec._compat import StrEnum
from homesec.preview_paths import (
    preview_camera_dir,
    preview_playlist_path,
    sanitize_preview_camera_name,
)
from homesec.sources.rtsp.admission import CameraSessionAdmission
from homesec.sources.rtsp.clock import Clock, SystemClock
from homesec.sources.rtsp.discovery import (
    CameraProbeResult,
    NativeStreamDiscovery,
    ProbeError,
    ProbeStreamInfo,
    build_camera_key,
)
from homesec.sources.rtsp.hardware import (
    HardwareAccelConfig,
    HardwareAccelDetector,
)
from homesec.sources.rtsp.helper_client import HelperError
from homesec.sources.rtsp.hls_client import AudioMode, HlsOptions, HlsWorker
from homesec.sources.rtsp.inspection import InspectionFailure, InspectionGroup

logger = logging.getLogger(__name__)

_READY_POLL_INTERVAL_S = 0.1
_DEFAULT_VIEWER_WINDOW_S = 2.0
_HLS_BROWSER_COPY_AUDIO_CODECS: frozenset[str] = frozenset({"aac"})
CONCURRENT_PREVIEW_RUNTIME_DOWNGRADE_REASON = (
    "concurrent_preview_downgraded_after_repeated_recording_failures"
)
CONCURRENT_PREVIEW_FAILURE_THRESHOLD = 2


class LivePublisherState(StrEnum):
    IDLE = "idle"
    STARTING = "starting"
    READY = "ready"
    DEGRADED = "degraded"
    STOPPING = "stopping"
    ERROR = "error"


class LivePublisherRefusalReason(StrEnum):
    RECORDING_PRIORITY = "recording_priority"
    SESSION_BUDGET_EXHAUSTED = "session_budget_exhausted"
    PREVIEW_TEMPORARILY_UNAVAILABLE = "preview_temporarily_unavailable"


@dataclass(frozen=True, slots=True)
class LivePublisherStatus:
    state: LivePublisherState
    viewer_count: int | None = None
    degraded_reason: str | None = None
    last_error: str | None = None
    idle_shutdown_at: float | None = None


@dataclass(frozen=True, slots=True)
class LivePublisherStartRefusal:
    reason: LivePublisherRefusalReason
    message: str


class LivePublisher(Protocol):
    def status(self) -> LivePublisherStatus: ...

    def ensure_active(self) -> LivePublisherStatus | LivePublisherStartRefusal: ...

    def downgrade_concurrent_preview(self, reason: str) -> None: ...

    def request_stop(self) -> None: ...

    def note_viewer_activity(self, viewer_id: str | None = None) -> None: ...

    def sync_recording_active(self, recording_active: bool) -> None: ...

    def shutdown(self) -> None: ...


class StreamDiscovery(Protocol):
    def probe(
        self,
        *,
        camera_key: str,
        candidate_urls: list[str],
    ) -> CameraProbeResult | ProbeError: ...


@dataclass(frozen=True, slots=True)
class _CodecPlan:
    video_mode: str
    audio_mode: AudioMode
    uses_hardware_encoder: bool = False


def hls_needs_stream_probe(*, video_codec: str, audio_enabled: bool, audio_codec: str) -> bool:
    return video_codec in ("auto", "h264") or (audio_enabled and audio_codec == "auto")


class HLSLivePublisher(LivePublisher):
    """Runtime-owned RTSP preview publisher that writes a live HLS window."""

    def __init__(
        self,
        *,
        camera_name: str,
        rtsp_url: str,
        storage_dir: Path,
        segment_duration_ms: int,
        live_window_segments: int,
        idle_timeout_s: float,
        recording_policy: Literal["stop_on_recording", "allow_during_recording"] = (
            "stop_on_recording"
        ),
        audio_enabled: bool,
        audio_codec: Literal["auto", "copy", "aac"] = "auto",
        video_codec: Literal["auto", "copy", "h264"] = "auto",
        rtsp_connect_timeout_s: float,
        rtsp_io_timeout_s: float,
        hwaccel_config: HardwareAccelConfig | None = None,
        clock: Clock | None = None,
        stream_discovery: StreamDiscovery | None = None,
        inspection_helper_path: str = "homesec-webrtc",
        admission: CameraSessionAdmission | None = None,
        background_maintenance: bool = True,
        maintenance_interval_s: float | None = None,
    ) -> None:
        self._admission = admission
        self._camera_name = camera_name
        self._camera_slug = sanitize_preview_camera_name(camera_name)
        self._camera_key = build_camera_key(camera_name, rtsp_url)
        self._rtsp_url = rtsp_url
        self._storage_dir = Path(storage_dir)
        self._camera_dir = preview_camera_dir(self._storage_dir, camera_name)
        self._playlist_path = preview_playlist_path(self._storage_dir, camera_name)
        self._segment_duration_ms = max(1, segment_duration_ms)
        self._segment_duration_s = self._segment_duration_ms / 1000.0
        self._live_window_segments = int(live_window_segments)
        self._idle_timeout_s = max(0.0, float(idle_timeout_s))
        self._recording_policy = recording_policy
        self._audio_enabled = bool(audio_enabled)
        self._audio_codec = audio_codec
        self._video_codec = video_codec
        self._hwaccel_config = hwaccel_config or HardwareAccelConfig(hwaccel=None)
        self._rtsp_connect_timeout_s = float(rtsp_connect_timeout_s)
        self._rtsp_io_timeout_s = float(rtsp_io_timeout_s)
        self._clock = clock or SystemClock()
        self._owns_stream_discovery = stream_discovery is None
        self._active_inspection: InspectionGroup | None = None
        self._inspection_helper_path = inspection_helper_path
        self._stream_discovery = stream_discovery or NativeStreamDiscovery(
            rtsp_connect_timeout_s=self._rtsp_connect_timeout_s,
            rtsp_io_timeout_s=self._rtsp_io_timeout_s,
            helper_path=inspection_helper_path,
        )
        self._background_maintenance = background_maintenance
        self._maintenance_interval_s = (
            float(maintenance_interval_s)
            if maintenance_interval_s is not None
            else min(max(self._segment_duration_s, 0.25), 1.0)
        )
        self._viewer_window_s = max(_DEFAULT_VIEWER_WINDOW_S, self._segment_duration_s * 2.0)
        self._startup_timeout_s = max(3.0, min(10.0, (self._segment_duration_s * 4.0) + 2.0))
        self._recording_preview_early_exit_window_s = max(
            self._startup_timeout_s,
            self._segment_duration_s * max(1, self._live_window_segments),
        )

        self._lock = RLock()
        self._maintenance_stop = Event()
        self._maintenance_thread: Thread | None = None
        self._status = LivePublisherStatus(state=LivePublisherState.IDLE, viewer_count=0)
        self._last_cancellation_result: LivePublisherStatus | LivePublisherStartRefusal = (
            self._status
        )
        self._completed_start_results: dict[
            int, LivePublisherStatus | LivePublisherStartRefusal
        ] = {}
        self._queued_start_waiters: dict[int, int] = {}
        self._start_in_progress = False
        self._active_start_token = 0
        self._cancelled_start_token = 0
        self._stop_request_token = 0
        self._process: HlsWorker | None = None
        self._preview_ready_at: float | None = None
        self._recording_active = False
        self._recording_active_since: float | None = None
        self._concurrent_preview_downgrade_reason: str | None = None
        self._consecutive_recording_preview_start_failures = 0
        self._consecutive_recording_preview_early_exits = 0
        self._viewer_activity: dict[str, float] = {}
        self._anonymous_viewer_last_seen: float | None = None
        self._last_activity_at: float | None = None

    def status(self) -> LivePublisherStatus:
        with self._lock:
            self._refresh_locked(now=self._clock.now())
            return self._status

    def ensure_active(self) -> LivePublisherStatus | LivePublisherStartRefusal:
        start_token = 0
        queued_start_token = 0
        stop_request_token = self._stop_request_token
        while True:
            with self._lock:
                now = self._clock.now()
                self._refresh_locked(now=now)
                if queued_start_token and self._start_was_cancelled_locked(queued_start_token):
                    self._release_queued_start_waiter_locked(queued_start_token)
                    return self._last_cancellation_result
                if self._stop_requested_since_locked(stop_request_token):
                    self._release_queued_start_waiter_locked(queued_start_token)
                    return self._last_cancellation_result
                if self._recording_blocks_preview_locked():
                    self._release_queued_start_waiter_locked(queued_start_token)
                    logger.info(
                        "Refusing preview activation because recording is active: camera=%s",
                        self._camera_name,
                    )
                    return self._recording_priority_refusal()

                completed_start_result = self._completed_start_results.get(queued_start_token)
                if completed_start_result is not None:
                    # A queued caller may observe a completed READY result even if the
                    # underlying HLS worker has already exited. In that case, drop the
                    # cached READY result and proceed with normal startup logic.
                    if (
                        isinstance(completed_start_result, LivePublisherStatus)
                        and completed_start_result.state
                        in (LivePublisherState.READY, LivePublisherState.DEGRADED)
                        and not self._is_process_running_locked()
                    ):
                        self._completed_start_results.pop(queued_start_token, None)
                    else:
                        self._release_queued_start_waiter_locked(queued_start_token)
                        return completed_start_result

                if self._start_in_progress:
                    next_queued_start_token = self._active_start_token
                    if queued_start_token != next_queued_start_token:
                        self._release_queued_start_waiter_locked(queued_start_token)
                        queued_start_token = next_queued_start_token
                        self._register_queued_start_waiter_locked(queued_start_token)
                    self._sleep_without_lock_locked(_READY_POLL_INTERVAL_S)
                    continue

                if self._is_process_running_locked():
                    self._release_queued_start_waiter_locked(queued_start_token)
                    if self._status.state is LivePublisherState.ERROR:
                        return LivePublisherStartRefusal(
                            reason=LivePublisherRefusalReason.PREVIEW_TEMPORARILY_UNAVAILABLE,
                            message="Previous preview worker has not stopped",
                        )
                    self._mark_activity_locked(now=now)
                    self._status = self._build_running_status_locked(
                        now=now,
                        state=self._running_state_locked(),
                        degraded_reason=self._current_degraded_reason_locked(),
                    )
                    self._ensure_maintenance_thread_started_locked()
                    return self._status

                self._release_queued_start_waiter_locked(queued_start_token)
                queued_start_token = 0
                if self._active_inspection is not None:
                    # A prior failed cleanup still owns its input until reaped.
                    try:
                        self._active_inspection.close()
                    except InspectionFailure as exc:
                        return self._set_error_locked(
                            reason=LivePublisherRefusalReason.PREVIEW_TEMPORARILY_UNAVAILABLE,
                            message="Previous preview inspection has not stopped",
                            last_error=exc.code,
                        )
                    self._active_inspection = None
                if self._admission is not None and not self._admission.acquire(
                    self, role="preview"
                ):
                    return self._set_error_locked(
                        reason=LivePublisherRefusalReason.SESSION_BUDGET_EXHAUSTED,
                        message="Preview could not start because the camera session budget is exhausted",
                        last_error="camera_session_budget_exceeded",
                    )
                self._start_in_progress = True
                self._active_start_token += 1
                start_token = self._active_start_token
                break

        start_result: LivePublisherStatus | LivePublisherStartRefusal | None = None
        try:
            start_result = self._start(start_token=start_token)
            return start_result
        finally:
            with self._lock:
                self._start_in_progress = False
                self._release_idle_input_locked()
                if start_result is not None and self._queued_start_waiters.get(start_token, 0) > 0:
                    self._completed_start_results[start_token] = start_result

    def downgrade_concurrent_preview(self, reason: str) -> None:
        with self._lock:
            self._downgrade_concurrent_preview_locked(reason=reason)

    def request_stop(self) -> None:
        with self._lock:
            inspection = self._active_inspection
            self._stop_request_token += 1
            self._cancel_pending_start_locked()
            self._stop_locked(clear_error=True)
            self._last_cancellation_result = self._status
        if inspection is not None:
            self._cancel_inspection(inspection)

    def _cancel_inspection(self, inspection: InspectionGroup) -> None:
        inspection.cancel()
        with self._lock:
            if self._active_inspection is inspection:
                self._active_inspection = None
                self._release_idle_input_locked()

    def note_viewer_activity(self, viewer_id: str | None = None) -> None:
        with self._lock:
            now = self._clock.now()
            self._refresh_locked(now=now)
            if not self._is_process_running_locked():
                return

            self._mark_activity_locked(now=now)
            if viewer_id is None:
                self._anonymous_viewer_last_seen = now
            else:
                self._viewer_activity[viewer_id] = now
            self._status = self._build_running_status_locked(
                now=now,
                state=self._running_state_locked(),
                degraded_reason=self._current_degraded_reason_locked(),
            )

    def sync_recording_active(self, recording_active: bool) -> None:
        with self._lock:
            was_recording_active = self._recording_active
            had_active_preview = self._is_process_running_locked()
            had_pending_start = self._start_in_progress
            self._recording_active = recording_active
            if not recording_active:
                self._recording_active_since = None
                self._reset_recording_preview_failure_streaks_locked()
                self._refresh_locked(now=self._clock.now())
                return
            if not was_recording_active:
                self._recording_active_since = self._clock.now()

            if (
                self._recording_policy == "allow_during_recording"
                and not self._preview_downgraded_locked()
            ):
                if not was_recording_active:
                    logger.info(
                        "Recording became active; preview remains allowed by configuration: camera=%s",
                        self._camera_name,
                    )
                self._refresh_locked(now=self._clock.now())
                return

            if not was_recording_active:
                if had_active_preview:
                    logger.info(
                        "Stopping preview because recording became active: camera=%s",
                        self._camera_name,
                    )
                elif had_pending_start:
                    logger.info(
                        "Cancelling preview startup because recording became active: camera=%s",
                        self._camera_name,
                    )
                else:
                    logger.info(
                        "Recording became active; preview startup will be refused: camera=%s",
                        self._camera_name,
                    )

            self._cancel_pending_start_locked()
            self._stop_locked(clear_error=True)
            self._last_cancellation_result = self._recording_priority_refusal()
            inspection = self._active_inspection
        if inspection is not None:
            self._cancel_inspection(inspection)

    def shutdown(self) -> None:
        maintenance_thread: Thread | None = None
        with self._lock:
            inspection = self._active_inspection
            self._stop_request_token += 1
            self._cancel_pending_start_locked()
            self._stop_locked(clear_error=True)
            self._last_cancellation_result = self._status
            self._maintenance_stop.set()
            maintenance_thread = self._maintenance_thread
            self._maintenance_thread = None

        if inspection is not None:
            self._cancel_inspection(inspection)
        if maintenance_thread is not None and maintenance_thread is not current_thread():
            maintenance_thread.join(timeout=2.0)

    def _start(
        self,
        *,
        start_token: int,
    ) -> LivePublisherStatus | LivePublisherStartRefusal:
        with self._lock:
            if self._start_was_cancelled_locked(start_token):
                return self._last_cancellation_result
            inspection = InspectionGroup(
                helper_path=self._inspection_helper_path,
                total_timeout_s=13.0,
                connect_timeout_s=self._rtsp_connect_timeout_s,
                io_timeout_s=self._rtsp_io_timeout_s,
            )
            self._active_inspection = inspection
            if self._owns_stream_discovery:
                self._stream_discovery = NativeStreamDiscovery(
                    rtsp_connect_timeout_s=self._rtsp_connect_timeout_s,
                    rtsp_io_timeout_s=self._rtsp_io_timeout_s,
                    inspection=inspection,
                )
        try:
            try:
                plans = self._build_codec_plans()
            finally:
                inspection.close()
                with self._lock:
                    self._active_inspection = None
        except InspectionFailure as exc:
            with self._lock:
                return self._set_error_locked(
                    reason=LivePublisherRefusalReason.PREVIEW_TEMPORARILY_UNAVAILABLE,
                    message="Preview inspection did not complete",
                    last_error=exc.code,
                )
        result = self._start_impl(start_token=start_token, plans=plans)
        if isinstance(result, LivePublisherStartRefusal):
            with self._lock:
                return self._maybe_downgrade_after_recording_preview_failure_locked(
                    result,
                    failure_kind="start",
                )
        return result

    def _start_impl(
        self,
        *,
        start_token: int,
        plans: tuple[_CodecPlan, ...],
    ) -> LivePublisherStatus | LivePublisherStartRefusal:
        for codec_plan in plans:
            with self._lock:
                if self._start_was_cancelled_locked(start_token):
                    self._stop_locked(clear_error=True)
                    return self._last_cancellation_result
                if self._recording_blocks_preview_locked():
                    return self._recording_priority_refusal()
                if not self._prepare_live_dir_locked():
                    return self._set_error_locked(
                        reason=LivePublisherRefusalReason.PREVIEW_TEMPORARILY_UNAVAILABLE,
                        message="Preview storage directory is unavailable",
                        last_error="Preview storage directory could not be prepared",
                    )

                worker: HlsWorker | None = None
                error_code = None
                try:
                    options = HlsOptions.model_validate(
                        {
                            "rtsp_url": self._rtsp_url,
                            "output_dir": str(self._camera_dir.absolute()),
                            "segment_duration_ms": self._segment_duration_ms,
                            "live_window_segments": self._live_window_segments,
                            "video_mode": codec_plan.video_mode,
                            "audio_mode": codec_plan.audio_mode,
                            "hardware_device": (
                                self._hwaccel_config.hwaccel_device
                                if codec_plan.uses_hardware_encoder
                                else None
                            ),
                            "connect_timeout_s": self._rtsp_connect_timeout_s,
                            "io_timeout_s": self._rtsp_io_timeout_s,
                        }
                    )
                    worker = HlsWorker(self._inspection_helper_path)
                    self._process = worker
                    worker.start(options)
                except (OSError, ValueError, HelperError):
                    error_code = "hls_worker_start_failed"

                if error_code is None:
                    self._preview_ready_at = None
                    started_now = self._clock.now()
                    self._mark_activity_locked(now=started_now)
                    self._status = LivePublisherStatus(
                        state=LivePublisherState.STARTING,
                        viewer_count=self._viewer_count_locked(now=started_now),
                        idle_shutdown_at=started_now + self._idle_timeout_s,
                    )
                    if self._wait_until_ready_locked():
                        ready_now = self._clock.now()
                        self._preview_ready_at = ready_now
                        self._consecutive_recording_preview_start_failures = 0
                        self._mark_activity_locked(now=ready_now)
                        self._ensure_maintenance_thread_started_locked()
                        self._status = self._build_running_status_locked(
                            now=ready_now,
                            state=self._running_state_locked(),
                            degraded_reason=self._current_degraded_reason_locked(),
                        )
                        return self._status

                if self._start_was_cancelled_locked(start_token):
                    self._stop_locked(clear_error=True)
                    return self._last_cancellation_result
                if self._recording_blocks_preview_locked():
                    self._stop_locked(clear_error=True)
                    return self._recording_priority_refusal()

                worker_exited = worker is not None and worker.poll() is not None
                stop_error = self._stop_locked(clear_error=False)
                if worker is not None:
                    error_code = worker.error_code or error_code
                    if error_code is None and worker_exited:
                        error_code = "hls_worker_exited"
                reason = _classify_start_refusal(error_code)
                message = (
                    "Preview could not start because the camera session budget is exhausted"
                    if reason is LivePublisherRefusalReason.SESSION_BUDGET_EXHAUSTED
                    else "Preview publisher failed to become ready"
                )
                refusal = self._set_error_locked(
                    reason=reason,
                    message=message,
                    last_error=stop_error or error_code or "hls_startup_timeout",
                )

            if (
                worker is not None
                and stop_error is None
                and _should_retry_with_software_codec(codec_plan, refusal)
            ):
                logger.warning(
                    "Preview hardware encoder failed, retrying with software: camera=%s encoder=%s error=%s",
                    self._camera_name,
                    codec_plan.video_mode,
                    error_code,
                )
                continue
            return refusal

        with self._lock:
            return self._set_error_locked(
                reason=LivePublisherRefusalReason.PREVIEW_TEMPORARILY_UNAVAILABLE,
                message="Preview publisher failed to start",
                last_error="hls_no_codec_plan",
            )

    def _wait_until_ready_locked(self) -> bool:
        deadline = self._clock.now() + self._startup_timeout_s
        while self._clock.now() < deadline:
            if not self._is_process_running_locked():
                return False
            if self._output_ready_locked():
                return self._is_process_running_locked()
            self._sleep_without_lock_locked(_READY_POLL_INTERVAL_S)
        if not self._output_ready_locked():
            return False
        return self._is_process_running_locked()

    def _refresh_locked(self, *, now: float) -> None:
        self._expire_viewers_locked(now=now)

        if self._process is not None and not self._is_process_running_locked():
            worker = self._process
            exit_code = worker.poll()
            self._terminate_process(worker)
            error_code = worker.error_code
            self._process = None
            self._release_idle_input_locked()
            self._cleanup_live_dir_locked()
            self._viewer_activity.clear()
            self._anonymous_viewer_last_seen = None
            self._last_activity_at = None
            last_error = error_code or f"Preview HLS worker exited unexpectedly ({exit_code})"
            early_exit_while_recording = self._is_recording_preview_early_exit_locked(now=now)
            self._preview_ready_at = None
            was_downgraded = self._preview_downgraded_locked()
            if early_exit_while_recording:
                self._maybe_downgrade_after_recording_preview_failure_locked(
                    LivePublisherStartRefusal(
                        reason=_classify_start_refusal(error_code),
                        message="Preview publisher exited early while recording was active",
                    ),
                    failure_kind="early_exit",
                )
            else:
                self._reset_recording_preview_failure_streaks_locked()
            if not was_downgraded and self._preview_downgraded_locked():
                self._status = self._idle_status_locked(last_error=last_error)
                return
            self._status = LivePublisherStatus(
                state=LivePublisherState.ERROR,
                viewer_count=0,
                degraded_reason=self._current_degraded_reason_locked(),
                last_error=last_error,
            )
            return

        if not self._is_process_running_locked():
            if self._status.state not in (LivePublisherState.ERROR,):
                self._status = self._idle_status_locked()
            return

        if self._status.state is LivePublisherState.ERROR:
            return

        self._reset_recording_preview_early_exit_streak_after_healthy_run_locked(now=now)
        viewer_count = self._viewer_count_locked(now=now)
        if viewer_count == 0 and self._last_activity_at is not None:
            idle_shutdown_at = self._last_activity_at + self._idle_timeout_s
            if now >= idle_shutdown_at:
                logger.info(
                    "Stopping preview publisher after idle timeout: camera=%s",
                    self._camera_name,
                )
                self._stop_locked(clear_error=True)
                return

        self._status = self._build_running_status_locked(
            now=now,
            state=self._running_state_locked(),
            degraded_reason=self._current_degraded_reason_locked(),
        )

    def _build_codec_plans(self) -> tuple[_CodecPlan, ...]:
        stream_info = self._probe_stream_info()
        audio_mode = _select_audio_mode(
            audio_enabled=self._audio_enabled,
            audio_codec=self._audio_codec,
            stream_info=stream_info,
        )
        source_video_codec = (
            (stream_info.video_codec or "").strip().lower() if stream_info is not None else None
        )
        if self._video_codec == "copy" or source_video_codec == "h264":
            return (_CodecPlan(video_mode="copy", audio_mode=audio_mode),)

        software_plan = _CodecPlan(video_mode="libx264", audio_mode=audio_mode)
        hardware_encoder = HardwareAccelDetector.select_h264_encoder(
            self._hwaccel_config,
            helper_path=self._inspection_helper_path,
            inspection=self._active_inspection,
        )
        if hardware_encoder is None:
            return (software_plan,)

        logger.info(
            "Preview will try hardware H.264 encoder: camera=%s encoder=%s",
            self._camera_name,
            hardware_encoder.ffmpeg_encoder,
        )
        return (
            _CodecPlan(
                video_mode=hardware_encoder.ffmpeg_encoder,
                audio_mode=audio_mode,
                uses_hardware_encoder=True,
            ),
            software_plan,
        )

    def _probe_stream_info(self) -> ProbeStreamInfo | None:
        if not hls_needs_stream_probe(
            video_codec=self._video_codec,
            audio_enabled=self._audio_enabled,
            audio_codec=self._audio_codec,
        ):
            return None

        result = self._stream_discovery.probe(
            camera_key=self._camera_key,
            candidate_urls=[self._rtsp_url],
        )
        match result:
            case ProbeError() as err:
                logger.warning(
                    "Preview stream probe failed for %s: %s",
                    self._camera_name,
                    err.message,
                )
                return None
            case CameraProbeResult() as probe_result:
                for stream in probe_result.streams:
                    if stream.probe_ok:
                        return stream
                return None
            case _:
                logger.warning(
                    "Preview stream probe returned unexpected type for %s: %s",
                    self._camera_name,
                    type(result).__name__,
                )
                return None

    def _recording_blocks_preview_locked(self) -> bool:
        return self._recording_active and (
            self._recording_policy == "stop_on_recording" or self._preview_downgraded_locked()
        )

    def _build_running_status_locked(
        self,
        *,
        now: float,
        state: LivePublisherState,
        degraded_reason: str | None,
    ) -> LivePublisherStatus:
        viewer_count = self._viewer_count_locked(now=now)
        idle_shutdown_at: float | None = None
        if viewer_count == 0 and self._last_activity_at is not None:
            idle_shutdown_at = self._last_activity_at + self._idle_timeout_s
        return LivePublisherStatus(
            state=state,
            viewer_count=viewer_count,
            degraded_reason=degraded_reason,
            last_error=None,
            idle_shutdown_at=idle_shutdown_at,
        )

    def _idle_status_locked(self, *, last_error: str | None = None) -> LivePublisherStatus:
        return LivePublisherStatus(
            state=LivePublisherState.IDLE,
            viewer_count=0,
            degraded_reason=self._current_degraded_reason_locked(),
            last_error=last_error,
        )

    def _running_state_locked(self) -> LivePublisherState:
        if self._preview_downgraded_locked():
            return LivePublisherState.DEGRADED
        return LivePublisherState.READY

    def _preview_downgraded_locked(self) -> bool:
        return self._concurrent_preview_downgrade_reason is not None

    def _current_degraded_reason_locked(self) -> str | None:
        return self._concurrent_preview_downgrade_reason

    def _downgrade_concurrent_preview_locked(self, *, reason: str) -> None:
        if self._concurrent_preview_downgrade_reason == reason:
            return

        self._concurrent_preview_downgrade_reason = reason
        logger.warning(
            "Downgrading concurrent preview while recording for camera=%s reason=%s",
            self._camera_name,
            reason,
        )
        if self._recording_active:
            self._cancel_pending_start_locked()
            self._stop_locked(clear_error=True)
            self._last_cancellation_result = self._recording_priority_refusal()
        elif not self._is_process_running_locked():
            self._status = self._idle_status_locked()

    def _maybe_downgrade_after_recording_preview_failure_locked(
        self,
        refusal: LivePublisherStartRefusal,
        *,
        failure_kind: Literal["start", "early_exit"],
        count_failure: bool | None = None,
    ) -> LivePublisherStartRefusal:
        should_count = (
            refusal.reason is LivePublisherRefusalReason.SESSION_BUDGET_EXHAUSTED
            if count_failure is None
            else count_failure
        )
        if (
            not self._recording_active
            or self._recording_policy != "allow_during_recording"
            or self._preview_downgraded_locked()
        ):
            return refusal
        if refusal.reason is LivePublisherRefusalReason.RECORDING_PRIORITY or not should_count:
            self._reset_recording_preview_failure_streaks_locked()
            return refusal

        match failure_kind:
            case "start":
                self._consecutive_recording_preview_early_exits = 0
                self._consecutive_recording_preview_start_failures += 1
                consecutive_failures = self._consecutive_recording_preview_start_failures
            case "early_exit":
                self._consecutive_recording_preview_start_failures = 0
                self._consecutive_recording_preview_early_exits += 1
                consecutive_failures = self._consecutive_recording_preview_early_exits
        logger.warning(
            "Preview failed while recording is active: "
            "camera=%s failure_kind=%s consecutive_failures=%s threshold=%s reason=%s",
            self._camera_name,
            failure_kind,
            consecutive_failures,
            CONCURRENT_PREVIEW_FAILURE_THRESHOLD,
            refusal.reason.value,
        )
        if consecutive_failures < CONCURRENT_PREVIEW_FAILURE_THRESHOLD:
            return refusal

        self._downgrade_concurrent_preview_locked(
            reason=CONCURRENT_PREVIEW_RUNTIME_DOWNGRADE_REASON
        )
        return self._recording_priority_refusal()

    def _reset_recording_preview_failure_streaks_locked(self) -> None:
        self._consecutive_recording_preview_start_failures = 0
        self._consecutive_recording_preview_early_exits = 0

    def _reset_recording_preview_early_exit_streak_after_healthy_run_locked(
        self,
        *,
        now: float,
    ) -> None:
        if (
            not self._recording_active
            or self._recording_policy != "allow_during_recording"
            or self._preview_downgraded_locked()
        ):
            return
        reference_at = self._recording_preview_early_exit_reference_at_locked()
        if reference_at is None:
            return
        if (now - reference_at) > self._recording_preview_early_exit_window_s:
            self._consecutive_recording_preview_early_exits = 0

    def _is_recording_preview_early_exit_locked(self, *, now: float) -> bool:
        if (
            not self._recording_active
            or self._recording_policy != "allow_during_recording"
            or self._preview_downgraded_locked()
        ):
            return False
        reference_at = self._recording_preview_early_exit_reference_at_locked()
        if reference_at is None:
            return True
        return (now - reference_at) <= self._recording_preview_early_exit_window_s

    def _recording_preview_early_exit_reference_at_locked(self) -> float | None:
        reference_at = self._preview_ready_at
        if self._recording_active_since is not None and (
            reference_at is None or self._recording_active_since > reference_at
        ):
            reference_at = self._recording_active_since
        return reference_at

    def _output_ready_locked(self) -> bool:
        if not self._playlist_path.exists():
            return False
        try:
            playlist_text = self._playlist_path.read_text(encoding="utf-8")
        except Exception as exc:
            logger.warning("Failed to read preview playlist: %s", exc, exc_info=True)
            return False

        if not playlist_text.strip():
            return False

        for line in playlist_text.splitlines():
            stripped = line.strip()
            if stripped and not stripped.startswith("#"):
                return True

        return any(self._camera_dir.glob("segment_*.ts"))

    def _release_idle_input_locked(self) -> None:
        if (
            self._admission is not None
            and (
                not self._start_in_progress
                or self._start_was_cancelled_locked(self._active_start_token)
            )
            and self._process is None
            and self._active_inspection is None
        ):
            self._admission.release(self)

    def _stop_locked(self, *, clear_error: bool) -> str | None:
        has_live_window = self._camera_dir.exists()
        if self._process is None and not has_live_window:
            self._release_idle_input_locked()
            if clear_error:
                self._status = self._idle_status_locked()
            return None

        self._status = LivePublisherStatus(state=LivePublisherState.STOPPING, viewer_count=0)
        teardown_errors: list[str] = []
        process = self._process
        self._preview_ready_at = None
        if process is not None:
            stop_error = self._terminate_process(process)
            if stop_error is not None:
                teardown_errors.append(stop_error)
            if process.poll() is not None:
                self._process = None
        self._release_idle_input_locked()
        if self._process is None and not self._cleanup_live_dir_locked():
            teardown_errors.append("Preview live output could not be removed")
        self._viewer_activity.clear()
        self._anonymous_viewer_last_seen = None
        self._last_activity_at = None

        if clear_error:
            if teardown_errors:
                self._status = LivePublisherStatus(
                    state=LivePublisherState.ERROR,
                    viewer_count=0,
                    last_error="; ".join(teardown_errors),
                )
            else:
                self._reset_recording_preview_failure_streaks_locked()
                self._status = self._idle_status_locked()

        if teardown_errors:
            return "; ".join(teardown_errors)
        return None

    def _terminate_process(self, process: HlsWorker) -> str | None:
        try:
            process.stop()
        except (OSError, HelperError):
            logger.warning("Preview HLS worker could not be stopped: camera=%s", self._camera_name)
            return "Preview HLS worker could not be stopped cleanly"
        return None

    def _prepare_live_dir_locked(self) -> bool:
        try:
            if not self._cleanup_live_dir_locked():
                return False
            self._camera_dir.mkdir(parents=True, exist_ok=True)
            return True
        except Exception:
            logger.exception(
                "Failed to prepare preview directory: camera=%s dir=%s",
                self._camera_name,
                self._camera_dir,
            )
            return False

    def _cleanup_live_dir_locked(self) -> bool:
        if not self._camera_dir.exists():
            return True
        try:
            shutil.rmtree(self._camera_dir)
            return True
        except Exception:
            logger.exception(
                "Failed to clean preview directory: camera=%s dir=%s",
                self._camera_name,
                self._camera_dir,
            )
            return False

    def _cancel_pending_start_locked(self) -> None:
        if self._start_in_progress:
            self._cancelled_start_token = self._active_start_token

    def _register_queued_start_waiter_locked(self, start_token: int) -> None:
        if start_token <= 0:
            return
        self._queued_start_waiters[start_token] = self._queued_start_waiters.get(start_token, 0) + 1

    def _release_queued_start_waiter_locked(self, start_token: int) -> None:
        if start_token <= 0:
            return
        current_waiters = self._queued_start_waiters.get(start_token)
        if current_waiters is None:
            return
        if current_waiters <= 1:
            self._queued_start_waiters.pop(start_token, None)
            self._completed_start_results.pop(start_token, None)
            return
        self._queued_start_waiters[start_token] = current_waiters - 1

    def _start_was_cancelled_locked(self, start_token: int) -> bool:
        return self._cancelled_start_token >= start_token

    def _stop_requested_since_locked(self, stop_request_token: int) -> bool:
        return self._stop_request_token != stop_request_token

    def _sleep_without_lock_locked(self, seconds: float) -> None:
        self._lock.release()
        try:
            self._clock.sleep(seconds)
        finally:
            self._lock.acquire()

    def _mark_activity_locked(self, *, now: float) -> None:
        self._last_activity_at = now

    def _expire_viewers_locked(self, *, now: float) -> None:
        expired_viewers = [
            viewer_id
            for viewer_id, last_seen in self._viewer_activity.items()
            if (now - last_seen) > self._viewer_window_s
        ]
        for viewer_id in expired_viewers:
            self._viewer_activity.pop(viewer_id, None)

        if (
            self._anonymous_viewer_last_seen is not None
            and (now - self._anonymous_viewer_last_seen) > self._viewer_window_s
        ):
            self._anonymous_viewer_last_seen = None

    def _viewer_count_locked(self, *, now: float) -> int:
        self._expire_viewers_locked(now=now)
        count = len(self._viewer_activity)
        if self._anonymous_viewer_last_seen is not None:
            count += 1
        return count

    def _is_process_running_locked(self) -> bool:
        return self._process is not None and self._process.poll() is None

    def _set_error_locked(
        self,
        *,
        reason: LivePublisherRefusalReason,
        message: str,
        last_error: str,
    ) -> LivePublisherStartRefusal:
        self._status = LivePublisherStatus(
            state=LivePublisherState.ERROR,
            viewer_count=0,
            degraded_reason=self._current_degraded_reason_locked(),
            last_error=last_error,
        )
        return LivePublisherStartRefusal(reason=reason, message=message)

    def _recording_priority_refusal(self) -> LivePublisherStartRefusal:
        if self._preview_downgraded_locked():
            return LivePublisherStartRefusal(
                reason=LivePublisherRefusalReason.RECORDING_PRIORITY,
                message=(
                    "Preview is unavailable while recording is active because concurrent "
                    "preview was downgraded for this camera"
                ),
            )
        return LivePublisherStartRefusal(
            reason=LivePublisherRefusalReason.RECORDING_PRIORITY,
            message="Preview is unavailable while recording is active for this camera",
        )

    def _ensure_maintenance_thread_started_locked(self) -> None:
        if not self._background_maintenance:
            return
        thread = self._maintenance_thread
        if thread is not None and thread.is_alive():
            return
        self._maintenance_stop.clear()
        self._maintenance_thread = Thread(
            target=self._maintenance_loop,
            name=f"preview-{self._camera_slug}",
            daemon=True,
        )
        self._maintenance_thread.start()

    def _maintenance_loop(self) -> None:
        while not self._maintenance_stop.wait(self._maintenance_interval_s):
            with self._lock:
                self._refresh_locked(now=self._clock.now())
                if not self._is_process_running_locked():
                    self._maintenance_thread = None
                    return


class NoopLivePublisher(LivePublisher):
    """Default preview seam used until a real publisher backend is wired in."""

    def __init__(self) -> None:
        self._status = LivePublisherStatus(state=LivePublisherState.IDLE)

    def status(self) -> LivePublisherStatus:
        return self._status

    def ensure_active(self) -> LivePublisherStatus | LivePublisherStartRefusal:
        return LivePublisherStartRefusal(
            reason=LivePublisherRefusalReason.PREVIEW_TEMPORARILY_UNAVAILABLE,
            message="Preview publisher is not configured for this RTSP source",
        )

    def downgrade_concurrent_preview(self, reason: str) -> None:
        _ = reason

    def request_stop(self) -> None:
        self._status = LivePublisherStatus(state=LivePublisherState.IDLE)

    def note_viewer_activity(self, viewer_id: str | None = None) -> None:
        _ = viewer_id

    def sync_recording_active(self, recording_active: bool) -> None:
        _ = recording_active

    def shutdown(self) -> None:
        self._status = LivePublisherStatus(state=LivePublisherState.IDLE)


def _classify_start_refusal(error_code: str | None) -> LivePublisherRefusalReason:
    if error_code == "session_limit":
        return LivePublisherRefusalReason.SESSION_BUDGET_EXHAUSTED
    return LivePublisherRefusalReason.PREVIEW_TEMPORARILY_UNAVAILABLE


def _select_audio_mode(
    *,
    audio_enabled: bool,
    audio_codec: Literal["auto", "copy", "aac"],
    stream_info: ProbeStreamInfo | None,
) -> AudioMode:
    if not audio_enabled:
        return "none"
    if audio_codec != "auto":
        return audio_codec
    if stream_info is not None and stream_info.audio_codec is not None:
        if stream_info.audio_codec.strip().lower() in _HLS_BROWSER_COPY_AUDIO_CODECS:
            return "copy"
    return "aac"


def _should_retry_with_software_codec(
    codec_plan: _CodecPlan,
    refusal: LivePublisherStartRefusal,
) -> bool:
    if not codec_plan.uses_hardware_encoder:
        return False
    return refusal.reason is not LivePublisherRefusalReason.SESSION_BUDGET_EXHAUSTED
