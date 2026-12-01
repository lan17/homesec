"""Camera connection capacity at source attach, fallback, and release boundaries."""

from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest

from homesec.sources.rtsp.admission import CameraSessionAdmission


@pytest.mark.parametrize("known_limit", [2, None], ids=["measured-limit", "unknown-limit"])
def test_writer_reclaims_preview_slot_only_after_confirmed_close(known_limit: int | None) -> None:
    # Given: Motion owns one input and a replaceable separate preview uses the second.
    admission = CameraSessionAdmission()
    motion, preview, writer = object(), object(), object()
    stopping, closed = Event(), Event()

    def stop_preview() -> None:
        stopping.set()
        assert closed.wait(timeout=2)
        admission.release(preview)

    admission.configure(
        limit=known_limit,
        validated_sessions=2,
        motion_shared_url="rtsp://camera/low",
        recording_shared_url=None,
        stop_preview=stop_preview,
    )
    assert admission.acquire(motion, role="motion", shared_url="rtsp://camera/low")
    assert admission.acquire(preview, role="preview")

    # When: Capture needs the slot and another viewer arrives during teardown.
    with ThreadPoolExecutor(max_workers=1) as pool:
        started = pool.submit(admission.acquire, writer, role="recording")
        assert stopping.wait(timeout=2)
        try:
            assert not started.done()
            assert not admission.acquire(object(), role="preview")
        finally:
            closed.set()

        # Then: Only the writer gets the reclaimed slot. It becomes reusable at detach.
        assert started.result(timeout=2)
    assert not admission.acquire(object(), role="preview", fallback=True)
    admission.release(writer)
    assert admission.acquire(object(), role="preview")


@pytest.mark.parametrize(("validated", "accepted"), [(1, False), (2, True)])
def test_motion_fallback_at_unknown_limit_preserves_active_capture(
    validated: int, accepted: bool
) -> None:
    # Given: A camera has a shared writer and no proven upper bound.
    admission = CameraSessionAdmission()
    url = "rtsp://camera/main"
    admission.configure(
        limit=None,
        validated_sessions=validated,
        motion_shared_url=url,
        recording_shared_url=url,
        stop_preview=lambda: None,
    )
    motion, writer = object(), object()
    assert admission.acquire(writer, role="recording", shared_url=url)
    assert admission.acquire(motion, role="motion", shared_url=url)

    # When: A shared decoder detaches and requests its own physical input.
    admission.release(motion)
    result = admission.acquire(motion, role="motion", fallback=True)

    # Then: A measured spare permits the retry. Sharing the writer also remains possible.
    assert result is accepted
    admission.release(motion)
    assert admission.acquire(motion, role="motion", shared_url=url)


@pytest.mark.parametrize("same_input", [False, True])
def test_existing_isolated_preview_yields_only_when_writer_needs_unproven_input(
    same_input: bool,
) -> None:
    # Given: An idle camera has motion and a working isolated preview.
    admission = CameraSessionAdmission()
    url = "rtsp://camera/main"
    preview = object()
    stopped: list[bool] = []

    def stop_preview() -> None:
        stopped.append(True)
        admission.release(preview)

    admission.configure(
        limit=None,
        validated_sessions=1,
        motion_shared_url=url,
        recording_shared_url=url if same_input else None,
        stop_preview=stop_preview,
    )
    assert admission.acquire(object(), role="motion", shared_url=url)
    assert admission.acquire(preview, role="preview", fallback=True)

    # When: Motion triggers a new recording.
    accepted = admission.acquire(object(), role="recording", shared_url=url if same_input else None)

    # Then: Sharing needs no extra capacity. A separate writer takes priority over preview.
    assert accepted
    assert stopped == ([] if same_input else [True])


def test_idle_motion_fallback_reserves_the_shared_writers_only_demonstrated_input() -> None:
    # Given: Discovery proved one physical input can serve both capture roles.
    admission = CameraSessionAdmission()
    url = "rtsp://camera/main"
    motion = object()
    admission.configure(
        limit=None,
        validated_sessions=1,
        motion_shared_url=url,
        recording_shared_url=url,
        stop_preview=lambda: None,
    )
    assert admission.acquire(motion, role="motion", shared_url=url)
    admission.release(motion)

    # When: Startup failed and detection asks for a dedicated connection before a trigger.
    allowed = admission.acquire(motion, role="motion", fallback=True)

    # Then: A later shared retry and trigger still fit on the sole proven connection.
    assert not allowed
    assert admission.acquire(motion, role="motion", shared_url=url)
    assert admission.acquire(object(), role="recording", shared_url=url)


def test_failed_preview_cleanup_does_not_abort_capture_or_release_its_slot(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Given: A two-session camera has low-stream motion plus a separate preview.
    admission = CameraSessionAdmission()
    preview, writer = object(), object()
    attempts: list[object] = []

    def stop_preview() -> None:
        attempts.append(preview)
        if len(attempts) == 1:
            raise OSError("camera-specific-private-detail")
        admission.release(preview)

    admission.configure(
        limit=2,
        validated_sessions=2,
        motion_shared_url="rtsp://camera/low",
        recording_shared_url=None,
        stop_preview=stop_preview,
    )
    assert admission.acquire(object(), role="motion", shared_url="rtsp://camera/low")
    assert admission.acquire(preview, role="preview")

    # When: Recording needs the slot while the first stop attempt raises.
    assert not admission.acquire(writer, role="recording")
    assert not admission.acquire(object(), role="inspection")

    # Then: A subsequent attempt successfully detaches the same preview and starts capture.
    assert admission.acquire(writer, role="recording")
    assert attempts == [preview, preview]
    assert any(
        getattr(record, "reason", None) == "preview_teardown_unconfirmed"
        and getattr(record, "capture_role", None) == "recording"
        for record in caplog.records
    )
    assert "camera-specific-private-detail" not in caplog.text
