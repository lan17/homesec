"""Recovery through the supervised local inspection protocol."""

from __future__ import annotations

import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from pydantic import ValidationError
from tests.homesec.inspection_helpers import inspection_helper, inspection_requests

from homesec.sources.rtsp.inspection import (
    InspectionFailure,
    InspectionGroup,
    RecordingIdentity,
    inspect_completed_clip,
)


@pytest.mark.parametrize("name", ["📷", "!!!", "📷!"])
def test_symbol_only_camera_identity_matches_the_original_recording_prefix(name: str) -> None:
    # Given: A camera whose sanitized name would be empty.
    clip_id = f"{name}_motion_123"

    # When: The native helper returns the unchanged public name and clip stem.
    identity = RecordingIdentity.model_validate(
        {
            "completion_id": "52984162-51d9-4172-943e-4149c58b4762",
            "camera_name": name,
            "clip_id": clip_id,
        }
    )

    # Then: Replay preserves both values without inventing a camera name.
    assert identity.camera_name == name
    assert identity.clip_id == clip_id
    with pytest.raises(ValidationError):
        RecordingIdentity.model_validate({**identity.model_dump(), "clip_id": f"{name}_../copy"})


@pytest.mark.parametrize("name", ["", " ", ".", "..", "/", "\\", "!\0", "!\n", "front!", "📷" * 64])
def test_recording_identity_refuses_invalid_components(name: str) -> None:
    # Given: An unsafe or invalid name and its matching recording prefix.
    payload = {
        "completion_id": "52984162-51d9-4172-943e-4149c58b4762",
        "camera_name": name,
        "clip_id": f"{name}_motion_123",
    }

    # When: A helper presents that identity for recovery.
    # Then: A matching prefix alone cannot authorize it.
    with pytest.raises(ValidationError):
        RecordingIdentity.model_validate(payload)


def test_local_inspection_preserves_the_recorded_identity_and_only_sends_a_basename(
    tmp_path: Path,
) -> None:
    # Given: The helper identifies one recording with a persisted camera and UTC interval.
    helper = inspection_helper(
        tmp_path,
        behavior="""
inspection = dict(kind='completion', completion={
    'version': 1,
    'source_backend': 'rtsp',
    'identity': {
        'completion_id': '52984162-51d9-4172-943e-4149c58b4762',
        'camera_name': 'front_door',
        'clip_id': 'front_door_motion_20261201_124617_513583',
    },
    'start_us': 1700000000123456, 'end_us': 1700000001211111, 'duration_us': 1087655
} if request['filename'] != 'legacy.mp4' else None)
""",
    )
    path = tmp_path / "front_door_motion_20261201_124617_513583.mp4"
    path.write_bytes(b"recorded")

    # When: An independent inspection runs after the original writer has exited.
    clip = inspect_completed_clip(path, root=tmp_path, helper_path=str(helper))
    legacy = inspect_completed_clip(tmp_path / "legacy.mp4", root=tmp_path, helper_path=str(helper))

    # Then: The caller uses the stored clock without reconstructing it from the file name.
    assert legacy is None
    assert clip is not None
    assert clip.local_path == path
    assert clip.clip_id == path.stem
    assert str(clip.completion_id) == "52984162-51d9-4172-943e-4149c58b4762"
    assert clip.camera_name == "front_door"
    assert clip.start_ts.isoformat() == "2023-11-14T22:13:20.123456+00:00"
    assert clip.end_ts.isoformat() == "2023-11-14T22:13:21.211111+00:00"
    assert clip.duration_s == 1.087655
    request = inspection_requests(tmp_path)[0]
    assert request["command"] == "inspect_completion"
    assert request["root"] == str(tmp_path)
    assert request["filename"] == path.name
    assert "rtsp_url" not in request


@pytest.mark.parametrize("name", ["clip.mp4.partial", "../outside.mp4", "storage/copy.mp4"])
def test_inspection_refuses_a_nonfinal_or_out_of_root_candidate(tmp_path: Path, name: str) -> None:
    # Given: A candidate that cannot be a top-level native recording.
    helper = inspection_helper(tmp_path)

    # When: A scan requests local inspection.
    with pytest.raises(InspectionFailure, match="recording_file_invalid"):
        inspect_completed_clip(tmp_path / name, root=tmp_path, helper_path=str(helper))

    # Then: No process receives an ambiguous or escaped path.
    assert inspection_requests(tmp_path, include_handshake=True) == []


@pytest.mark.parametrize("cancel", [False, True])
def test_stalled_local_inspector_is_reaped_on_timeout_or_cancellation(
    tmp_path: Path, cancel: bool
) -> None:
    # Given: A helper which stalls after beginning a local inspection.
    pid_file = tmp_path / "reading.pid"
    helper = inspection_helper(
        tmp_path,
        behavior=f"pathlib.Path({str(pid_file)!r}).write_text(str(os.getpid()))\ntime.sleep(30)",
    )
    group = InspectionGroup(helper_path=str(helper), total_timeout_s=2.0)
    with ThreadPoolExecutor(max_workers=1) as pool, group:
        reading = pool.submit(
            group.request,
            "inspect_completion",
            root=str(tmp_path),
            filename="clip.mp4",
            timeout_s=1.0,
        )
        deadline = time.monotonic() + 1.0
        while not pid_file.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert pid_file.exists()

        # When: The caller cancels the group or its inspection deadline expires.
        if cancel:
            group.cancel()
        with pytest.raises(InspectionFailure):
            reading.result(timeout=3.0)

    # Then: The helper has actually been reaped.
    with pytest.raises(ProcessLookupError):
        os.kill(int(pid_file.read_text()), 0)
