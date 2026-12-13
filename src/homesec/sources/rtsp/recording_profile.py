from __future__ import annotations

from typing import Literal

from pydantic import BaseModel

MAX_PRE_ROLL_S = 5.0

MP4_COPY_AUDIO_CODECS: frozenset[str] = frozenset(
    {
        "aac",
        "ac3",
        "alac",
        "eac3",
        "mp2",
        "mp3",
    }
)

RecordingTimestampMode = Literal["stream", "wallclock"]


class MotionProfile(BaseModel):
    """Selected input for motion detection."""

    model_config = {"extra": "forbid"}

    input_url: str


class RecordingProfile(BaseModel):
    """Selected input and output settings for MP4 recording."""

    model_config = {"extra": "forbid"}

    input_url: str
    container: Literal["mp4"] = "mp4"
    video_mode: Literal["copy"] = "copy"
    audio_mode: Literal["copy", "aac", "none"]
    timestamp_mode: RecordingTimestampMode = "stream"
    output_extension: Literal["mp4"] = "mp4"

    @property
    def uses_compatible_input(self) -> bool:
        """Keep the recording clock and drain behavior on matching shared inputs."""
        return self.timestamp_mode == "wallclock" or self.audio_mode == "aac"

    def profile_id(self) -> str:
        base = f"{self.container}:v={self.video_mode}:a={self.audio_mode}"
        if self.timestamp_mode == "wallclock":
            return f"{base}:ts=wallclock"
        return base


def can_share_recording(
    profile: RecordingProfile,
    video_codec: str | None,
    audio_codec: str | None,
    *,
    shared_pre_roll: bool = False,
) -> bool:
    """The shared camera input supports this subset of negotiated recording profiles."""
    if video_codec != "h264" or (profile.uses_compatible_input and not shared_pre_roll):
        return False
    if profile.audio_mode == "aac":
        return audio_codec in ("pcm_alaw", "pcm_mulaw")
    return profile.audio_mode == "none" or audio_codec in ("aac", "ac3")


def is_mp4_audio_copy_compatible(audio_codec: str | None) -> bool:
    if audio_codec is None:
        return False
    return audio_codec.strip().lower() in MP4_COPY_AUDIO_CODECS


def build_recording_profile_candidates(
    *,
    input_url: str,
    audio_codec: str | None,
) -> list[RecordingProfile]:
    """Build startup-only negotiation candidates in deterministic order."""

    candidates: list[RecordingProfile] = []

    if is_mp4_audio_copy_compatible(audio_codec):
        candidates.append(RecordingProfile(input_url=input_url, audio_mode="copy"))

    if audio_codec is not None:
        candidates.append(RecordingProfile(input_url=input_url, audio_mode="aac"))

    candidates.append(RecordingProfile(input_url=input_url, audio_mode="none"))
    return candidates


def build_default_recording_profile(input_url: str) -> RecordingProfile:
    """Default profile for compatibility before startup preflight runs."""

    return RecordingProfile(input_url=input_url, audio_mode="copy")
