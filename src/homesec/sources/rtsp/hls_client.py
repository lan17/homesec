"""Typed control of one native, source-owned HLS worker."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from homesec.sources.rtsp.helper_client import HelperClient, HelperError, HelperMessage

AudioMode = Literal["none", "copy", "aac"]


class HlsOptions(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    rtsp_url: str = Field(min_length=1, max_length=16 * 1024)
    output_dir: str = Field(min_length=1, max_length=4096)
    segment_duration_ms: int = Field(gt=0, le=2**32 - 1)
    live_window_segments: int = Field(gt=0, le=2**31 - 1)
    video_mode: Literal[
        "copy", "libx264", "h264_vaapi", "h264_nvenc", "h264_videotoolbox", "h264_qsv"
    ]
    audio_mode: AudioMode
    hardware_device: str | None = Field(default=None, min_length=1, max_length=4096)
    connect_timeout_s: float = Field(ge=0, le=86_400)
    io_timeout_s: float = Field(ge=0, le=86_400)


class _HlsRequest(BaseModel):
    request_id: str
    command: Literal["start", "stop"]
    options: HlsOptions | None = None


class _HlsReply(HelperMessage):
    error_code: str | None = Field(default=None, pattern=r"^[a-z][a-z0-9_]{0,63}$")


class HlsWorker:
    """Own the helper from spawn through confirmed process exit."""

    def __init__(self, helper_path: str) -> None:
        self.error_code: str | None = None
        self._helper = HelperClient(
            [helper_path, "--hls"],
            request_model=_HlsRequest,
            reply_model=_HlsReply,
            on_message=self._on_message,
            context="HLS preview",
        )

    def _on_message(self, reply: _HlsReply) -> None:
        if reply.event == "hls_failed":
            self.error_code = reply.error_code

    def start(self, options: HlsOptions) -> None:
        self._helper.wait_ready(timeout_s=1.0)
        reply = self._helper.request("start", options=options, timeout_s=1.0)
        if not reply.ok:
            self.error_code = reply.error_code
            raise HelperError("HLS preview worker refused startup")

    def poll(self) -> int | None:
        return self._helper.process.poll()

    def stop(self) -> None:
        self._helper.stop()
