//! Actual helper, RTSP and MPEG-TS boundaries. The helper has no media CLI on PATH.

#[path = "support/rtsp_camera.rs"]
mod rtsp_camera;

use ffmpeg_next::{self as ffmpeg, codec, format, frame, media};
use rtsp_camera::RtspCamera;
use serde_json::{Value, json};
use std::io::{BufRead, BufReader, Write};
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::sync::mpsc::{self, Receiver};
use std::time::{Duration, Instant};

struct Worker {
    child: Child,
    replies: Receiver<Value>,
}

impl Worker {
    fn start(path: &Path) -> Self {
        let mut child = Command::new(env!("CARGO_BIN_EXE_homesec-webrtc"))
            .arg("--hls")
            .env("PATH", path)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        let stdout = child.stdout.take().unwrap();
        let (sender, replies) = mpsc::channel();
        std::thread::spawn(move || {
            for line in BufReader::new(stdout).lines() {
                let Ok(line) = line else { break };
                if sender.send(serde_json::from_str(&line).unwrap()).is_err() {
                    break;
                }
            }
        });
        let result = Self { child, replies };
        assert_eq!(result.reply()["event"], "ready");
        result
    }

    fn reply(&self) -> Value {
        self.replies.recv_timeout(Duration::from_secs(3)).unwrap()
    }

    fn request(&mut self, request: Value) -> Value {
        let stdin = self.child.stdin.as_mut().unwrap();
        writeln!(stdin, "{request}").unwrap();
        stdin.flush().unwrap();
        self.reply()
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn await_condition(mut ready: impl FnMut() -> bool) {
    let deadline = Instant::now() + Duration::from_secs(10);
    while !ready() {
        assert!(Instant::now() < deadline, "condition timed out");
        std::thread::sleep(Duration::from_millis(25));
    }
}

#[test]
fn native_hls_copies_and_transcodes_playable_rolling_segments() {
    verify_window("H264_AAC", "copy", "copy", true);
    verify_window("H264_PCMU", "libx264", "aac", true);
    verify_window("H265_CLOCKED", "libx264", "copy", false);
    verify_window("AV1", "libx264", "none", false);
}

#[test]
fn native_hls_keeps_copy_and_transcode_windows_live_after_a_duplicate_video_timestamp() {
    // Given: A 10 fps camera repeats its timestamp at access unit 14,
    // while sending distinct reference frames and then resuming its clock.
    // When/Then: Both HLS modes publish rolling, decodable segments past that packet.
    verify_window("CLOCK_SINGLE_DUPLICATE", "copy", "none", false);
    verify_window("CLOCK_SINGLE_DUPLICATE", "libx264", "none", false);
}

#[cfg(target_os = "macos")]
#[test]
#[ignore = "requires an available VideoToolbox H.264 encoder"]
fn native_hls_transcodes_with_videotoolbox() {
    verify_window("H265_CLOCKED", "h264_videotoolbox", "copy", false);
}

#[test]
fn native_hls_reports_explicit_camera_session_limit() {
    // Given: A camera that explicitly denies additional RTSP sessions.
    let camera = RtspCamera::start("SESSION_LIMIT");
    let output = tempfile::tempdir().unwrap();
    let mut worker = Worker::start(output.path());

    // When: The native publisher opens the input.
    let reply = worker.request(start_request(&camera, output.path(), "copy", "none"));
    assert_eq!(reply["ok"], true, "{reply}");

    // Then: The publisher reports the typed refusal and publishes no files.
    let failed = worker.reply();
    assert_eq!(failed["event"], "hls_failed");
    assert_eq!(failed["error_code"], "session_limit");
    await_condition(|| worker.child.try_wait().unwrap().is_some());
    assert!(std::fs::read_dir(output.path()).unwrap().next().is_none());
}

fn start_request(camera: &RtspCamera, output: &Path, video: &str, audio: &str) -> Value {
    json!({"request_id": "start", "command": "start", "options": {
        "rtsp_url": camera.url, "output_dir": output, "video_mode": video,
        "audio_mode": audio, "segment_duration_ms": 500, "live_window_segments": 2,
        "connect_timeout_s": 5.0, "io_timeout_s": 2.0
    }})
}

fn verify_window(fixture: &'static str, video: &str, audio: &str, has_audio: bool) {
    // Given: Synthetic RTSP media and a helper without FFmpeg on PATH.
    let camera = RtspCamera::start(fixture);
    let output = tempfile::tempdir().unwrap();
    let mut worker = Worker::start(output.path());

    // When: The helper publishes a complete HLS window and lets it roll.
    let reply = worker.request(start_request(&camera, output.path(), video, audio));
    assert_eq!(reply["ok"], true, "{reply}");
    let playlist = output.path().join("playlist.m3u8");
    let mut manifest = String::new();
    let mut captured = Vec::new();
    await_condition(|| {
        if let Some(status) = worker.child.try_wait().unwrap() {
            panic!(
                "{fixture} {video}: {status:?}: {:?}",
                worker.replies.try_recv()
            );
        }
        let Ok(text) = std::fs::read_to_string(&playlist) else {
            return false;
        };
        let rolled = text
            .lines()
            .filter_map(|line| line.strip_prefix("#EXT-X-MEDIA-SEQUENCE:"))
            .any(|value| value.parse::<u32>().unwrap() > 1);
        if !rolled {
            return false;
        }
        let segments = text
            .lines()
            .filter(|line| !line.starts_with('#'))
            .map(|name| {
                assert!(name.starts_with("segment_") && name.ends_with(".ts"));
                std::fs::read(output.path().join(name)).map(|bytes| (name.to_owned(), bytes))
            })
            .collect::<std::io::Result<Vec<_>>>();
        if let Ok(segments) = segments {
            manifest = text;
            captured = segments;
            true
        } else {
            false
        }
    });
    let reply = worker.request(json!({"request_id": "stop", "command": "stop"}));
    assert_eq!(reply["ok"], true, "{reply}");
    await_condition(|| worker.child.try_wait().unwrap().is_some());
    await_condition(|| camera.count("TEARDOWN") == 1);

    // Then: The live window lists playable, complete segments and removes aged files.
    assert!(manifest.contains("#EXT-X-PROGRAM-DATE-TIME:"));
    assert!(!manifest.contains("#EXT-X-ENDLIST"));
    assert_eq!(captured.len(), 2);
    assert!(!output.path().join("segment_000000.ts").exists());
    assert_eq!(camera.count("PLAY"), 1);
    let snapshot = tempfile::tempdir().unwrap();
    for (name, bytes) in captured {
        let path = snapshot.path().join(name);
        std::fs::write(&path, bytes).unwrap();
        verify_decodes(&path, has_audio);
    }
}

fn verify_decodes(path: &Path, has_audio: bool) {
    ffmpeg::init().unwrap();
    let mut input = format::input(path).unwrap_or_else(|error| panic!("{path:?}: {error}"));
    let video = input.streams().best(media::Type::Video).unwrap();
    assert_eq!(video.parameters().id(), codec::Id::H264);
    let video_index = video.index();
    let mut video_decoder = codec::Context::from_parameters(video.parameters())
        .unwrap()
        .decoder()
        .video()
        .unwrap();
    let audio = input.streams().best(media::Type::Audio);
    assert_eq!(audio.is_some(), has_audio);
    let audio_index = audio.as_ref().map(|audio| audio.index());
    let mut audio_decoder = audio.map(|audio| {
        assert_eq!(audio.parameters().id(), codec::Id::AAC);
        codec::Context::from_parameters(audio.parameters())
            .unwrap()
            .decoder()
            .audio()
            .unwrap()
    });
    let mut video_frame = frame::Video::empty();
    let mut audio_frame = frame::Audio::empty();
    let mut decoded_video = false;
    let mut decoded_audio = !has_audio;
    for (stream, packet) in input.packets() {
        if stream.index() == video_index && !decoded_video {
            video_decoder.send_packet(&packet).unwrap();
            decoded_video = video_decoder.receive_frame(&mut video_frame).is_ok();
        }
        if let Some(decoder) = audio_decoder.as_mut()
            && Some(stream.index()) == audio_index
            && !decoded_audio
        {
            decoder.send_packet(&packet).unwrap();
            decoded_audio = decoder.receive_frame(&mut audio_frame).is_ok();
        }
        if decoded_video && decoded_audio {
            break;
        }
    }
    assert!(decoded_video && decoded_audio, "{path:?}");
}
