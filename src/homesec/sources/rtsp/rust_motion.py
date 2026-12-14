"""Source-owned Rust decoding and motion detection."""

from __future__ import annotations

import logging
import math
import shutil
import subprocess
import time
from collections.abc import Callable
from threading import Event, RLock
from typing import Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, model_validator

from homesec.sources.rtsp.admission import CameraSessionAdmission
from homesec.sources.rtsp.hardware import HardwareAccelConfig
from homesec.sources.rtsp.helper_client import (
    CaptureProtocolMismatch,
    HelperCancelledError,
    HelperClient,
    HelperError,
    HelperMessage,
)
from homesec.sources.rtsp.motion_input import MotionInput, MotionObservation
from homesec.sources.rtsp.recording_profile import MotionProfile

logger = logging.getLogger(__name__)

_MAX_NATIVE_WAIT_S = 120.0
_HardwareBackend = Literal["vaapi", "cuda", "qsv", "videotoolbox"]
_MotionBackend = _HardwareBackend | Literal["software"]


class _MotionSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    pixel_threshold: int = Field(ge=0, le=2**64 - 1)
    min_changed_pct: float = Field(ge=0)
    blur_kernel: int = Field(ge=0, le=2**31 - 1)
    recording_sensitivity_factor: float = Field(ge=1)


class _MotionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    request_id: str = Field(max_length=128)
    command: Literal["start", "read_motion", "discard_frame", "status", "stop"]
    rtsp_url: str | None = Field(default=None, min_length=1, max_length=16 * 1024)
    motion_config: _MotionSettings | None = None
    backend: _HardwareBackend | None = None
    device: str | None = Field(default=None, min_length=1, max_length=4096)
    frame_queue_size: int | None = Field(default=None, ge=1)
    connect_timeout_s: float | None = Field(default=None, gt=0, le=120)
    io_timeout_s: float | None = Field(default=None, gt=0, le=120)
    wait_timeout_s: float | None = Field(default=None, ge=0, le=_MAX_NATIVE_WAIT_S)
    threshold: float | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def require_fields(self) -> _MotionRequest:
        if self.command == "start" and any(
            value is None
            for value in (
                self.rtsp_url,
                self.motion_config,
                self.frame_queue_size,
                self.connect_timeout_s,
                self.io_timeout_s,
            )
        ):
            raise ValueError("Motion startup requires input and validated settings")
        if self.command in ("read_motion", "discard_frame") and self.wait_timeout_s is None:
            raise ValueError("Frame consumption requires a deadline")
        if self.command == "read_motion" and self.threshold is None:
            raise ValueError("Motion consumption requires a threshold")
        return self


class _MotionReply(HelperMessage):
    observation: MotionObservation | None = None
    motion_hardware_decode: bool = False
    motion_backend: _MotionBackend | None = None
    frame_available: bool = False
    # Set locally by the shared adapter when motion opens the recording input.
    recording_startup_timeout_s: float = Field(default=0.0, ge=0, le=_MAX_NATIVE_WAIT_S)


class _MotionHelper(Protocol):
    @property
    def process(self) -> subprocess.Popen[bytes]: ...

    def wait_ready(self, timeout_s: float) -> _MotionReply: ...

    def request(
        self, command: str, *, timeout_s: float = 2.0, **fields: object
    ) -> _MotionReply: ...

    def request_cancellable(
        self,
        command: str,
        *,
        timeout_s: float,
        cancel_event: Event | None,
        **fields: object,
    ) -> _MotionReply: ...

    def stop(self) -> None: ...


class RustMotionInput:
    def __init__(
        self,
        *,
        fallback: MotionInput | None,
        settings: _MotionSettings,
        helper_path: str,
        frame_queue_size: int,
        rtsp_connect_timeout_s: float,
        rtsp_io_timeout_s: float,
        on_frame: Callable[[], None],
        hardware: HardwareAccelConfig | None = None,
        on_hwaccel_failure: Callable[[], None] | None = None,
        helper_factory: Callable[[Callable[[_MotionReply], None]], _MotionHelper] | None = None,
        admission: CameraSessionAdmission | None = None,
        stop_event: Event | None = None,
    ) -> None:
        self._fallback = fallback
        self._settings = settings
        self._helper_path = helper_path
        self._queue_size = frame_queue_size
        self._connect_timeout = rtsp_connect_timeout_s
        self._io_timeout = rtsp_io_timeout_s
        self._on_frame = on_frame
        self._hardware = hardware
        self._on_hwaccel_failure = on_hwaccel_failure
        self._hardware_failed = False
        self._helper_factory = helper_factory
        self._admission = admission
        self._stop_event = stop_event
        self._ready_deadline = 0.0
        self._warming_recorder = False
        self._lock = RLock()
        self._helper: _MotionHelper | None = None
        self._url: str | None = None
        self._fallback_url: str | None = None
        self._fallback_active = False
        self._using_shared = False
        self._backend: str | None = None
        self._stopped = True
        self._generation = 0
        self._callback_generation = 0
        self._has_frame = False

    def _message(self, reply: _MotionReply, generation: int) -> None:
        if reply.event == "frame" and generation == self._callback_generation and not self._stopped:
            if self._backend is not None and reply.motion_backend == "software":
                self._disable_hardware("shared_hardware_decode_failed")
            self._on_frame()

    def _disable_hardware(self, reason: str) -> None:
        self._backend = None
        self._hardware_failed = True
        if self._on_hwaccel_failure is not None:
            self._on_hwaccel_failure()
        logger.info(
            "Using software motion decoding",
            extra={"event_type": "motion_backend_fallback", "reason": reason},
        )

    def set_motion_profile(self, profile: MotionProfile) -> None:
        if self._fallback is not None:
            self._fallback.set_motion_profile(profile)

    def start(self, rtsp_url: str) -> None:
        with self._lock:
            self.stop()
            self._stopped = False
            self._url = rtsp_url
            if self._fallback is not None and self._fallback_url == rtsp_url:
                self._start_fallback("previous_native_failure")
                return
            hardware = self._hardware if not self._hardware_failed else None
            if hardware is not None and not hardware.is_available:
                hardware = None
            use_shared = self._helper_factory is not None and self._fallback_url != rtsp_url
            reason = self._start_helper(
                use_shared=use_shared, hardware=hardware, fallback=self._fallback_url == rtsp_url
            )
            if reason == "camera_session_budget_exceeded" and self._fallback_url == rtsp_url:
                self._fallback_url = None
                if self._helper_factory is not None:
                    reason = self._start_helper(use_shared=True, hardware=hardware)
            if reason is not None and reason != "camera_session_budget_exceeded":
                self._start_fallback(reason)

    def _start_helper(
        self,
        *,
        use_shared: bool,
        hardware: HardwareAccelConfig | None = None,
        fallback: bool = False,
    ) -> str | None:
        self._using_shared = use_shared
        self._backend = hardware.hwaccel if hardware is not None else None
        self._has_frame = False
        generation = self._callback_generation

        def callback(reply: _MotionReply) -> None:
            self._message(reply, generation)

        try:
            if use_shared and self._helper_factory is not None:
                self._helper = self._helper_factory(callback)
            else:
                self._helper = HelperClient(
                    [self._helper_path, "--motion"],
                    request_model=_MotionRequest,
                    reply_model=_MotionReply,
                    on_message=callback,
                    context="Motion",
                )
            ready = self._helper.wait_ready(timeout_s=2.0)
            fields: dict[str, object] = {}
            if hardware is not None:
                if ready.motion_hardware_decode:
                    fields.update(backend=hardware.hwaccel, device=hardware.hwaccel_device)
                elif use_shared:
                    # Older shared helpers can still warm the recording buffer.
                    self._disable_hardware("motion_hardware_decoder_unavailable")
                else:
                    return "motion_hardware_decoder_unavailable"
            if self._admission is not None and not self._admission.acquire(
                self, role="motion", shared_url=self._url if use_shared else None, fallback=fallback
            ):
                self._close_helper()
                return "camera_session_budget_exceeded"
            started_at = time.monotonic()
            reply = self._helper.request(
                "start",
                timeout_s=2.0,
                rtsp_url=self._url,
                motion_config=self._settings,
                frame_queue_size=self._queue_size,
                connect_timeout_s=self._connect_timeout,
                io_timeout_s=self._io_timeout,
                **fields,
            )
            if use_shared:
                self._warming_recorder = reply.recording_startup_timeout_s > 0
                self._ready_deadline = started_at + max(
                    self._connect_timeout + self._io_timeout, reply.recording_startup_timeout_s
                )
            return None if reply.ok else "motion_worker_refused"
        except CaptureProtocolMismatch:
            raise
        except (OSError, HelperError):
            return "motion_worker_unavailable"

    def _close_helper(self) -> None:
        self._callback_generation += 1
        if self._helper is not None:
            # Leave the handle owned until stop confirms that a successor can open input.
            self._helper.stop()
            self._helper = None
            if self._admission is not None:
                self._admission.release(self)

    def _start_fallback(
        self,
        reason: str,
        expected_helper: _MotionHelper | None = None,
    ) -> bool:
        with self._lock:
            if (
                (expected_helper is not None and expected_helper is not self._helper)
                or self._stopped
                or (self._stop_event is not None and self._stop_event.is_set())
                or self._url is None
            ):
                return False
            self._close_helper()
            if self._fallback is not None:
                self._fallback_url = self._url
                self._fallback.start(self._url)
                self._fallback_active = True
                logger.info(
                    "Using configured motion input",
                    extra={"event_type": "motion_backend_fallback", "reason": reason},
                )
                return False
            if self._backend is not None and not self._has_frame:
                # Normal hardware failures recover in the shared worker. If it
                # never produced a frame, retry software with the same admission.
                self._disable_hardware(reason)
                retry_error = self._start_helper(use_shared=self._using_shared)
            elif self._using_shared:
                logger.info(
                    "Using standalone software motion input",
                    extra={"event_type": "motion_backend_fallback", "reason": reason},
                )
                retry_error = self._start_helper(use_shared=False, fallback=True)
                if retry_error is None:
                    self._fallback_url = self._url
            else:
                self._fallback_url = None
                logger.warning(
                    "Native motion input unavailable; source will reconnect",
                    extra={"event_type": "motion_backend_failed", "reason": reason},
                )
                return False
            if retry_error is None:
                return True
            self._close_helper()
            return False

    def _consume(
        self,
        command: Literal["read_motion", "discard_frame"],
        timeout_s: float,
        generation: int,
        threshold: float | None = None,
    ) -> _MotionReply | None:
        for _ in range(2):
            with self._lock:
                helper = self._helper
                if helper is None or self._stopped or generation != self._generation:
                    return None
            reply, retry = self._consume_once(helper, command, timeout_s, threshold)
            if not retry:
                return reply
        return None

    def _consume_once(
        self,
        helper: _MotionHelper,
        command: Literal["read_motion", "discard_frame"],
        timeout_s: float,
        threshold: float | None,
    ) -> tuple[_MotionReply | None, bool]:
        reason = "incompatible_deadline"
        if math.isfinite(timeout_s) and timeout_s >= 0:
            reason = "motion_worker_failed"
            remaining = timeout_s
            now = time.monotonic()
            if (
                timeout_s > 0
                and self._using_shared
                and not self._has_frame
                and (
                    self._warming_recorder
                    or self._backend is not None
                    or (
                        self._admission is not None and not self._admission.can_replace_motion(self)
                    )
                )
            ):
                # A new connection can still be discovering its streams or waiting
                # for the first keyframe. Restarting it at each frame timeout can
                # prevent the camera from ever reaching that keyframe.
                remaining = max(timeout_s, self._ready_deadline - now)
            deadline = now + remaining
            wait_cap = min(timeout_s, _MAX_NATIVE_WAIT_S)
            try:
                while True:
                    wait_s = min(remaining, wait_cap)
                    fields: dict[str, object] = {"wait_timeout_s": wait_s}
                    if threshold is not None:
                        fields["threshold"] = threshold
                    reply = helper.request_cancellable(
                        command, timeout_s=wait_s + 0.5, cancel_event=self._stop_event, **fields
                    )
                    with self._lock:
                        if helper is not self._helper or self._stopped:
                            return None, False
                        if not reply.ok:
                            break
                        frame_received = (
                            reply.observation is not None
                            if command == "read_motion"
                            else reply.frame_available
                        )
                        if frame_received:
                            self._has_frame = True
                            return reply, False
                        if (
                            self._using_shared
                            and self._backend is not None
                            and reply.motion_backend == "software"
                            and timeout_s > 0
                        ):
                            # The decoder switched between keyframes. Give it one
                            # startup window to resync without losing the packet history.
                            self._disable_hardware("shared_hardware_decode_failed")
                            remaining = self._connect_timeout + self._io_timeout
                            deadline = time.monotonic() + remaining
                            continue
                        if wait_s < remaining:
                            remaining = deadline - time.monotonic()
                            if remaining > 0:
                                continue
                        if timeout_s == 0 or self._has_frame:
                            return reply, False
                        reason = "motion_startup_timeout"
                        break
            except HelperCancelledError:
                return None, False
            except HelperError:
                pass
        try:
            return None, self._start_fallback(reason, expected_helper=helper)
        except Exception:
            # Runtime startup failure is missing input, handled by the source's reconnect
            # policy. Diagnostics deliberately omit exception data from the media boundary.
            logger.warning(
                "Compatible motion input failed to start; source will reconnect",
                extra={"event_type": "motion_backend_fallback", "reason": "fallback_start_failed"},
            )
        return None, False

    def read_motion(self, timeout_s: float, threshold: float) -> MotionObservation | None:
        if self._fallback_active and self._fallback is not None:
            return self._fallback.read_motion(timeout_s, threshold)
        generation = self._generation
        reply = self._consume("read_motion", timeout_s, generation, threshold)
        if generation != self._generation or self._stopped:
            return None
        if self._fallback_active and self._fallback is not None:
            return self._fallback.read_motion(timeout_s, threshold)
        return reply.observation if reply is not None else None

    def discard_frame(self, timeout_s: float) -> bool:
        if self._fallback_active and self._fallback is not None:
            return self._fallback.discard_frame(timeout_s)
        generation = self._generation
        reply = self._consume("discard_frame", timeout_s, generation)
        if generation != self._generation or self._stopped:
            return False
        if self._fallback_active and self._fallback is not None:
            return self._fallback.discard_frame(timeout_s)
        return reply is not None and reply.frame_available

    def is_running(self) -> bool:
        if self._fallback_active and self._fallback is not None:
            return self._fallback.is_running()
        helper = self._helper
        return helper is not None and helper.process.poll() is None

    def exit_code(self) -> int | None:
        if self._fallback_active and self._fallback is not None:
            return self._fallback.exit_code()
        helper = self._helper
        return helper.process.poll() if helper is not None else None

    def stop(self) -> None:
        with self._lock:
            self._stopped = True
            self._generation += 1
            self._close_helper()
            if self._fallback is not None:
                self._fallback.stop()
            self._fallback_active = False
            self._using_shared = False
            self._backend = None
            self._has_frame = False


def build_motion_input(
    *,
    fallback: MotionInput | None = None,
    pixel_threshold: int,
    min_changed_pct: float,
    blur_kernel: int,
    recording_sensitivity_factor: float,
    frame_queue_size: int,
    rtsp_connect_timeout_s: float,
    rtsp_io_timeout_s: float,
    hwaccel_active: bool,
    on_frame: Callable[[], None],
    hwaccel_config: HardwareAccelConfig | None = None,
    on_hwaccel_failure: Callable[[], None] | None = None,
    helper_path: str = "homesec-webrtc",
    helper_factory: Callable[[Callable[[_MotionReply], None]], _MotionHelper] | None = None,
    admission: CameraSessionAdmission | None = None,
    stop_event: Event | None = None,
) -> MotionInput:
    """Select a source-owned helper or use an explicitly injected motion input."""
    if hwaccel_active and hwaccel_config is None and fallback is not None:
        return fallback
    resolved = shutil.which(helper_path)
    if resolved is None and fallback is not None:
        return fallback
    if (
        any(
            not math.isfinite(value) or not 0 < value <= 120
            for value in (rtsp_connect_timeout_s, rtsp_io_timeout_s)
        )
        or not 0 < frame_queue_size < 2**63
    ):
        if fallback is not None:
            return fallback
        raise ValueError("Motion timeouts and frame queue are outside native limits")
    try:
        settings = _MotionSettings(
            pixel_threshold=pixel_threshold,
            min_changed_pct=min_changed_pct,
            blur_kernel=blur_kernel,
            recording_sensitivity_factor=recording_sensitivity_factor,
        )
    except ValueError:
        if fallback is not None:
            return fallback
        raise
    return RustMotionInput(
        fallback=fallback,
        settings=settings,
        helper_path=resolved or helper_path,
        frame_queue_size=frame_queue_size,
        rtsp_connect_timeout_s=rtsp_connect_timeout_s,
        rtsp_io_timeout_s=rtsp_io_timeout_s,
        on_frame=on_frame,
        hardware=hwaccel_config if hwaccel_active else None,
        on_hwaccel_failure=on_hwaccel_failure,
        helper_factory=helper_factory,
        admission=admission,
        stop_event=stop_event,
    )
