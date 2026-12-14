//! Exercise source ownership through actual RTSP, control pipes, MP4 and SRTP.

#[path = "support/rtsp_camera.rs"]
mod rtsp_camera;

use rtsp_camera::RtspCamera;
use serde_json::{Value, json};
use std::collections::HashMap;
use std::io::{BufRead, BufReader, Write};
use std::net::UdpSocket;
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{self, Receiver};
use std::thread;
use std::time::{Duration, Instant};
use str0m::change::SdpAnswer;
use str0m::format::Codec;
use str0m::media::{Direction, MediaKind};
use str0m::net::{Protocol, Receive};
use str0m::rtp::rtcp::SenderInfo;
use str0m::{Candidate, Event, Input, Output, Rtc};

const CONTROL_WAIT: Duration = Duration::from_secs(8);

struct Helper {
    child: Child,
    stdin: Option<ChildStdin>,
    replies: Receiver<Value>,
    pending: HashMap<String, Value>,
    ready: Value,
    next_request: usize,
}

impl Helper {
    fn start(preview: bool) -> Self {
        Self::start_with_path(preview, None)
    }

    fn start_with_path(preview: bool, path: Option<&Path>) -> Self {
        let mut command = Command::new(env!("CARGO_BIN_EXE_homesec-webrtc"));
        command.arg("--shared");
        if let Some(path) = path {
            command.env("PATH", path);
        }
        if preview {
            let reservation = UdpSocket::bind("127.0.0.1:0").unwrap();
            let port = reservation.local_addr().unwrap().port();
            drop(reservation);
            command.args([
                "--advertised-ip",
                "127.0.0.1",
                "--udp-port-start",
                &port.to_string(),
                "--udp-port-end",
                &port.saturating_add(15).to_string(),
                "--max-viewers",
                "2",
            ]);
        }
        Self::spawn(command)
    }

    fn inspector() -> Self {
        let mut command = Command::new(env!("CARGO_BIN_EXE_homesec-webrtc"));
        command.arg("--inspect").env("PATH", "");
        Self::spawn(command)
    }

    fn spawn(mut command: Command) -> Self {
        let mut child = command
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .unwrap();
        let stdin = child.stdin.take().unwrap();
        let output = child.stdout.take().unwrap();
        let (sender, replies) = mpsc::channel();
        thread::spawn(move || {
            for line in BufReader::new(output).lines() {
                let line = line.unwrap();
                let reply = serde_json::from_str(&line).expect("invalid helper JSON");
                if sender.send(reply).is_err() {
                    break;
                }
            }
        });
        let ready: Value = replies.recv_timeout(CONTROL_WAIT).unwrap();
        assert_eq!(ready["event"], "ready", "{ready}");
        Self {
            child,
            stdin: Some(stdin),
            replies,
            pending: HashMap::new(),
            ready,
            next_request: 0,
        }
    }

    fn send(&mut self, mut request: Value) -> String {
        self.next_request += 1;
        let id = self.next_request.to_string();
        request["request_id"] = json!(id);
        let stdin = self.stdin.as_mut().unwrap();
        serde_json::to_writer(&mut *stdin, &request).unwrap();
        stdin.write_all(b"\n").unwrap();
        stdin.flush().unwrap();
        id
    }

    fn receive(&mut self, id: &str, wait: Duration) -> Value {
        if let Some(reply) = self.pending.remove(id) {
            return reply;
        }
        let deadline = Instant::now() + wait;
        loop {
            let reply = self
                .replies
                .recv_timeout(deadline.saturating_duration_since(Instant::now()))
                .expect("helper control request timed out");
            let Some(reply_id) = reply["request_id"].as_str().filter(|id| !id.is_empty()) else {
                assert_eq!(
                    reply["event"], "frame",
                    "unexpected unsolicited event: {reply}"
                );
                continue;
            };
            if reply_id == id {
                return reply;
            }
            self.pending.insert(reply_id.to_owned(), reply);
        }
    }

    fn request(&mut self, request: Value) -> Value {
        let id = self.send(request);
        self.receive(&id, CONTROL_WAIT)
    }

    fn success(&mut self, request: Value) -> Value {
        let reply = self.request(request);
        assert_eq!(reply["ok"], true, "{reply}");
        reply
    }

    fn start_motion_request(camera: &RtspCamera, connect: f64) -> Value {
        json!({
            "command": "start_motion", "rtsp_url": camera.url,
            "motion_config": { "pixel_threshold": 25, "min_changed_pct": 0.1,
                "blur_kernel": 5, "recording_sensitivity_factor": 1.5 },
            "frame_queue_size": 8, "connect_timeout_s": connect, "io_timeout_s": 5.0,
        })
    }

    fn start_motion(&mut self, camera: &RtspCamera, connect: f64) {
        self.success(Self::start_motion_request(camera, connect));
    }

    fn buffered_motion_request(
        camera: &RtspCamera,
        audio_mode: &str,
        timestamp_mode: &str,
    ) -> Value {
        let mut motion = Self::start_motion_request(camera, 5.0);
        motion["pre_roll_s"] = json!(5);
        motion["audio_mode"] = json!(audio_mode);
        motion["timestamp_mode"] = json!(timestamp_mode);
        motion["repair_small_stream_dts"] =
            json!(timestamp_mode == "stream" && audio_mode == "aac");
        // Do not count a queue of old frames as live time after a new writer starts.
        motion["frame_queue_size"] = json!(1);
        motion
    }

    fn start_buffered_motion(
        &mut self,
        camera: &RtspCamera,
        audio_mode: &str,
        timestamp_mode: &str,
    ) {
        self.success(Self::buffered_motion_request(
            camera,
            audio_mode,
            timestamp_mode,
        ));
    }

    fn start_recording(&mut self, camera: &RtspCamera, id: &str, path: &Path) -> Value {
        self.request(json!({ "command": "start_recording", "recording_id": id,
            "rtsp_url": camera.url, "output_path": path, "audio_mode": "none",
            "connect_timeout_s": 5.0, "io_timeout_s": 5.0 }))
    }

    fn recording_active(&mut self, id: &str) {
        let status = self.success(json!({"command": "recording_status", "recording_id": id}));
        assert_eq!(status["recording_active"], true, "{status}");
    }

    fn stop_recording(&mut self, id: &str) {
        let reply = self.success(json!({"command": "stop_recording", "recording_id": id}));
        assert_eq!(reply["recording_active"], false, "{reply}");
        assert_eq!(reply["recording_finalized"], true, "{reply}");
    }

    fn wait_exit(&mut self) {
        wait_until(Duration::from_secs(3), || {
            self.child.try_wait().unwrap().is_some()
        });
        assert!(self.child.wait().unwrap().success());
    }
}

impl Drop for Helper {
    fn drop(&mut self) {
        self.stdin.take();
        let deadline = Instant::now() + Duration::from_secs(2);
        while self.child.try_wait().ok().flatten().is_none() {
            if Instant::now() >= deadline {
                let _ = self.child.kill();
                let _ = self.child.wait();
                break;
            }
            thread::sleep(Duration::from_millis(5));
        }
    }
}

struct Viewer {
    rtc: Rtc,
    socket: UdpSocket,
    connected: bool,
    frames: usize,
    keyframes: usize,
    sample: Vec<u8>,
    audio_samples: Vec<Vec<u8>>,
    sender_reports: [Option<SenderInfo>; 2],
}

impl Viewer {
    fn attach(helper: &mut Helper, id: &str) -> Self {
        let mut rtc = Rtc::builder()
            .clear_codecs()
            .enable_h264(true)
            .enable_opus(true, false)
            .build(Instant::now());
        let socket = UdpSocket::bind("127.0.0.1:0").unwrap();
        socket.set_nonblocking(true).unwrap();
        rtc.add_local_candidate(Candidate::host(socket.local_addr().unwrap(), "udp").unwrap())
            .unwrap();
        let mut change = rtc.sdp_api();
        change.add_media(MediaKind::Video, Direction::RecvOnly, None, None, None);
        change.add_media(MediaKind::Audio, Direction::RecvOnly, None, None, None);
        let (offer, pending) = change.apply().unwrap();
        let reply = helper.success(json!({"command": "offer", "session_id": id,
            "sdp": offer.to_sdp_string(), "lease_seconds": 30.0}));
        let answer = SdpAnswer::from_sdp_string(reply["sdp"].as_str().unwrap()).unwrap();
        rtc.sdp_api().accept_answer(pending, answer).unwrap();
        Self {
            rtc,
            socket,
            connected: false,
            frames: 0,
            keyframes: 0,
            sample: Vec::new(),
            audio_samples: Vec::new(),
            sender_reports: [None, None],
        }
    }

    fn progress(&mut self) {
        self.drain_output();
        self.rtc
            .handle_input(Input::Timeout(Instant::now()))
            .unwrap();
        self.drain_output();
        let mut packet = [0; 65_536];
        loop {
            match self.socket.recv_from(&mut packet) {
                Ok((length, source)) => {
                    let input = Receive::new(
                        Protocol::Udp,
                        source,
                        self.socket.local_addr().unwrap(),
                        &packet[..length],
                    )
                    .unwrap();
                    self.rtc
                        .handle_input(Input::Receive(Instant::now(), input))
                        .unwrap();
                    self.drain_output();
                }
                Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => break,
                Err(error) => panic!("viewer UDP failed: {error}"),
            }
        }
    }

    // str0m installs SRTP keys while polling: drain each input before feeding
    // another datagram, including media queued behind the final DTLS flight.
    fn drain_output(&mut self) {
        loop {
            match self.rtc.poll_output().unwrap() {
                Output::Transmit(packet) => {
                    self.socket
                        .send_to(&packet.contents, packet.destination)
                        .unwrap();
                }
                Output::Event(Event::Connected) => self.connected = true,
                Output::Event(Event::MediaData(data)) => {
                    let video = data.params.spec().codec == Codec::H264;
                    assert!(video || data.params.spec().codec == Codec::Opus);
                    // str0m can emit a startup report before this track has sent
                    // media. Its placeholder RTP zero is not a clock mapping.
                    if let Some(info) = data
                        .last_sender_info
                        .filter(|info| info.sender_packet_count > 0)
                    {
                        self.sender_reports[usize::from(!video)] = Some(info);
                    }
                    if video {
                        self.frames += 1;
                        self.keyframes += usize::from(data.is_keyframe());
                        if self.frames <= 3 {
                            self.sample.extend_from_slice(&data.data);
                        }
                    } else if self.audio_samples.len() < 8 {
                        self.audio_samples.push(data.data.to_vec());
                    }
                }
                Output::Timeout(_) => break,
                Output::Event(_) => {}
            }
        }
    }

    fn ready(&self) -> bool {
        self.connected && self.frames >= 3 && self.keyframes >= 1
    }

    fn assert_decodes(&self) {
        let mut sample = tempfile::NamedTempFile::new().unwrap();
        sample.write_all(&self.sample).unwrap();
        assert_decode(sample.path(), true);
    }
}

fn assert_opus_decodes(viewer: &Viewer) {
    use ffmpeg_next::{codec, ffi, frame};
    let mut parameters = codec::Parameters::new();
    // SAFETY: Own this fresh parameter object; set the negotiated browser codec.
    unsafe {
        let raw = &mut *parameters.as_mut_ptr();
        raw.codec_type = ffi::AVMediaType::AVMEDIA_TYPE_AUDIO;
        raw.codec_id = ffi::AVCodecID::AV_CODEC_ID_OPUS;
        raw.sample_rate = 48_000;
        ffi::av_channel_layout_default(&mut raw.ch_layout, 2);
    }
    let mut decoder = codec::Context::from_parameters(parameters)
        .unwrap()
        .decoder()
        .audio()
        .unwrap();
    let mut count = 0;
    for bytes in &viewer.audio_samples {
        decoder
            .send_packet(&ffmpeg_next::Packet::copy(bytes))
            .unwrap();
        let mut audio = frame::Audio::empty();
        while decoder.receive_frame(&mut audio).is_ok() {
            assert_eq!(audio.rate(), 48_000);
            assert_eq!(audio.channels(), 2);
            assert!(audio.samples() > 0);
            count += 1;
        }
    }
    assert!(count >= 3, "received Opus must actually decode");
}

fn progress_until(viewers: &mut [&mut Viewer], complete: impl Fn(&[&mut Viewer]) -> bool) {
    let deadline = Instant::now() + Duration::from_secs(8);
    loop {
        for viewer in viewers.iter_mut() {
            viewer.progress();
        }
        if complete(viewers) {
            return;
        }
        assert!(Instant::now() < deadline, "shared preview media timed out");
        thread::sleep(Duration::from_millis(2));
    }
}

fn wait_until(wait: Duration, mut ready: impl FnMut() -> bool) {
    let deadline = Instant::now() + wait;
    while !ready() {
        assert!(
            Instant::now() < deadline,
            "shared lifecycle operation timed out"
        );
        thread::sleep(Duration::from_millis(5));
    }
}

fn partial(path: &Path) -> PathBuf {
    PathBuf::from(format!("{}.partial", path.display()))
}

fn assert_decode(path: &Path, elementary: bool) {
    let mut command = Command::new("ffmpeg");
    command.args([
        "-hide_banner",
        "-loglevel",
        "error",
        "-xerror",
        "-filter_threads",
        "1",
        "-threads",
        "1",
    ]);
    if elementary {
        command.args(["-f", "h264"]);
    }
    let decoded = command
        .arg("-i")
        .arg(path)
        .args([
            "-map",
            "0:v:0",
            "-threads",
            "1",
            "-pix_fmt",
            "rgb24",
            "-fps_mode",
            "passthrough",
            "-f",
            "rawvideo",
            "pipe:1",
        ])
        .output()
        .unwrap();
    assert!(
        decoded.status.success(),
        "synthetic output did not decode: {}",
        String::from_utf8_lossy(&decoded.stderr)
    );
    assert!(!decoded.stdout.is_empty());
    assert_eq!(decoded.stdout.len() % (160 * 120 * 3), 0);
}

#[test]
fn busy_preview_port_allows_capture_and_retries_on_the_configured_port() {
    // Given: The only configured WebRTC port is busy when motion opens the camera.
    let reservation = UdpSocket::bind("127.0.0.1:0").unwrap();
    let address = reservation.local_addr().unwrap();
    let port = address.port().to_string();
    let mut command = Command::new(env!("CARGO_BIN_EXE_homesec-webrtc"));
    command.args([
        "--shared",
        "--advertised-ip",
        "127.0.0.1",
        "--udp-port-start",
        &port,
        "--udp-port-end",
        &port,
    ]);
    let mut helper = Helper::spawn(command);
    assert!(helper.ready["media_port"].is_null());
    let camera = RtspCamera::start("H264_PCMU");
    helper.start_buffered_motion(&camera, "aac", "wallclock");
    let frame = helper.success(json!({"command":"discard_frame","wait_timeout_s":5.0}));
    assert_eq!(frame["frame_available"], true);

    // When: Preview is refused, then retried while recording stays on the same input.
    let directory = tempfile::tempdir().unwrap();
    let clip = directory.path().join("busy.mp4");
    helper.success(json!({"command":"start_recording", "recording_id":"clip",
        "rtsp_url":camera.url, "output_path":clip, "audio_mode":"aac",
        "timestamp_mode":"wallclock", "use_pre_roll":true,
        "connect_timeout_s":5.0,"io_timeout_s":5.0}));
    let start = json!({"command":"start","rtsp_url":camera.url,"timestamp_mode":"wallclock"});
    assert_eq!(
        helper.request(start.clone())["error_code"],
        "media_port_unavailable"
    );
    helper.recording_active("clip");
    drop(reservation);
    helper.success(start);
    let mut viewer = Viewer::attach(&mut helper, "retry");
    progress_until(&mut [&mut viewer], |viewers| viewers[0].ready());

    // Then: The recovered viewer and the clip decode using one camera connection.
    assert!(UdpSocket::bind(address).is_err());
    viewer.assert_decodes();
    helper.stop_recording("clip");
    assert_decode(&clip, false);
    assert_eq!(camera.count("PLAY"), 1);
    helper.success(json!({"command":"stop"}));
    helper.wait_exit();
    assert!(UdpSocket::bind(address).is_ok());
}

#[test]
fn motion_recording_rotation_and_two_preview_viewers_share_one_camera_play() {
    // Given: One real RTSP camera feeds the shared helper's motion consumer.
    let camera = RtspCamera::start("H264");
    let directory = tempfile::tempdir().unwrap();
    let old = directory.path().join("old.mp4");
    let next = directory.path().join("next.mp4");
    let mut helper = Helper::start(true);
    helper.start_motion(&camera, 5.0);
    let observed =
        helper.success(json!({"command": "read_motion", "threshold": 0.1, "wait_timeout_s": 5.0}));
    assert_eq!(observed["frame_available"], true);
    assert_eq!(observed["observation"]["changed_pixels"], 0);
    let started = helper.start_recording(&camera, "old", &old);
    assert_eq!(started["ok"], true, "{started}");
    assert!(partial(&old).exists());
    assert!(!old.exists());

    // When: Two encrypted viewers join, then recording rotates with overlap.
    helper.success(json!({"command": "start", "rtsp_url": camera.url}));
    let mut first = Viewer::attach(&mut helper, "first");
    let mut second = Viewer::attach(&mut helper, "second");
    progress_until(&mut [&mut first, &mut second], |viewers| {
        viewers.iter().all(|v| v.ready())
    });
    first.assert_decodes();
    second.assert_decodes();
    let started = helper.start_recording(&camera, "next", &next);
    assert_eq!(started["ok"], true, "{started}");
    let refused = helper.start_recording(&camera, "third", &directory.path().join("third.mp4"));
    assert_eq!(refused["error_code"], "recording_budget_exceeded");
    assert!(!partial(&directory.path().join("third.mp4")).exists());

    // Then: Motion, preview, and both clip owners use one selected camera input.
    assert_eq!(camera.count("PLAY"), 1);
    helper.recording_active("old");
    helper.recording_active("next");

    // When: Motion stops independently, then preview releases both viewers.
    helper.success(json!({"command": "stop_motion"}));
    let frames = second.frames;
    progress_until(&mut [&mut first, &mut second], |v| {
        v[1].frames >= frames + 12
    });
    helper.success(json!({"command": "stop_preview"}));

    // Then: Both recording owners remain healthy and no camera teardown occurs.
    assert_eq!(
        helper.success(json!({"command": "status"}))["viewer_count"],
        0
    );
    helper.recording_active("old");
    helper.recording_active("next");
    assert_eq!(camera.count("DISCONNECTED"), 0);
    helper.stop_recording("old");
    assert_decode(&old, false);
    assert!(!partial(&old).exists());
    helper.recording_active("next");

    // When: The last recording consumer releases the selected stream.
    helper.stop_recording("next");

    // Then: Both clips are complete and the camera closes exactly once.
    assert_decode(&next, false);
    assert!(!partial(&next).exists());
    wait_until(Duration::from_secs(3), || camera.count("DISCONNECTED") == 1);
    assert_eq!(camera.count("PLAY"), 1);
    assert_eq!(camera.count("TEARDOWN"), 1);
    let stopped = helper.success(json!({"command": "stop_recording", "recording_id": "next"}));
    assert_eq!(stopped["recording_finalized"], true);
    helper.success(json!({"command": "stop"}));
    helper.wait_exit();
}

#[test]
fn pending_motion_read_does_not_delay_recording_stop_or_motion_cancellation() {
    // Given: A healthy recording and a second motion input stalled in DESCRIBE.
    let camera = RtspCamera::start("H264");
    let stalled = RtspCamera::start("STALL");
    let directory = tempfile::tempdir().unwrap();
    let clip = directory.path().join("clip.mp4");
    let mut helper = Helper::start(false);
    let started = helper.start_recording(&camera, "clip", &clip);
    assert_eq!(started["ok"], true, "{started}");
    helper.start_motion(&stalled, 30.0);
    let read =
        helper.send(json!({"command": "read_motion", "threshold": 0.1, "wait_timeout_s": 20.0}));
    thread::sleep(Duration::from_millis(1200));

    // When: Recording finalizes and motion stops while that read remains pending.
    let started = Instant::now();
    let stop = helper.send(json!({"command": "stop_recording", "recording_id": "clip"}));
    let reply = helper.receive(&stop, Duration::from_secs(2));
    assert_eq!(reply["ok"], true, "{reply}");
    assert_eq!(reply["recording_finalized"], true, "{reply}");
    helper.success(json!({"command": "stop_motion"}));

    // Then: Neither operation waits for the read deadline and cancellation replies.
    assert!(started.elapsed() < Duration::from_secs(3));
    assert_eq!(
        helper.receive(&read, Duration::from_secs(1))["error_code"],
        "motion_stopped"
    );
    assert_decode(&clip, false);
    wait_until(Duration::from_secs(3), || {
        stalled.count("DISCONNECTED") == 1
    });
    helper.success(json!({"command": "stop"}));
    helper.wait_exit();
}

#[test]
fn recording_start_acknowledges_an_idr_before_rotation_can_stop_the_old_clip() {
    // Given: A native recorder owns the selected input, whose GOP is one second.
    let camera = RtspCamera::start("H264");
    let directory = tempfile::tempdir().unwrap();
    let old = directory.path().join("old.mp4");
    let next = directory.path().join("next.mp4");
    let mut helper = Helper::start(false);
    assert_eq!(helper.start_recording(&camera, "old", &old)["ok"], true);
    thread::sleep(Duration::from_millis(250));

    // When: Rotation joins midway through the GOP, then immediately stops both clips.
    assert_eq!(helper.start_recording(&camera, "next", &next)["ok"], true);
    helper.stop_recording("old");
    helper.stop_recording("next");

    // Then: Startup success already guarantees a decodable IDR in the new clip.
    assert_decode(&old, false);
    assert_decode(&next, false);
    let packets = |path: &Path| {
        let mut input = ffmpeg_next::format::input(path).unwrap();
        input
            .packets()
            .map(|(_, packet)| (packet.is_key(), packet.data().unwrap().to_vec()))
            .collect::<Vec<_>>()
    };
    let old_packets = packets(&old);
    let new_packets = packets(&next);
    assert!(new_packets[0].0);
    assert!(old_packets.iter().any(|packet| packet == &new_packets[0]));
    assert_eq!(camera.count("PLAY"), 1);
    helper.success(json!({"command": "stop"}));
    helper.wait_exit();
}

#[test]
fn shared_preview_allows_a_first_keyframe_after_connection_deadline() {
    // Given: A responsive camera sends media before its first complete keyframe.
    let camera = RtspCamera::start("DELAYED_IDR");
    let mut helper = Helper::start(true);

    // When: Preview opens the shared input with the default RTSP timeouts.
    let start = Instant::now();
    helper.success(json!({"command":"start", "rtsp_url":camera.url,
        "connect_timeout_s":2.0,"io_timeout_s":2.0,
        "preview_settings":{"video_codec":"h264","audio_enabled":false}}));

    // Then: Preview waits for the keyframe on the original RTSP connection.
    assert!(start.elapsed() > Duration::from_secs(2));
    assert_eq!(camera.count("PLAY"), 1);
}

#[test]
fn shared_preview_waits_for_a_keyframe_on_an_active_recording_input() {
    // Given: Recording has just consumed a keyframe on its shared RTSP input.
    let camera = RtspCamera::start("H264");
    let temp = tempfile::tempdir().unwrap();
    let clip = temp.path().join("shared.mp4");
    let mut helper = Helper::start(true);
    let recording = helper.start_recording(&camera, "recording", &clip);
    assert_eq!(recording["ok"], true, "{recording}");

    // When: Preview joins with a connection timeout shorter than the camera GOP.
    helper.success(json!({"command":"start", "rtsp_url":camera.url,
        "connect_timeout_s":0.10,"io_timeout_s":2.0,
        "preview_settings":{"video_codec":"h264","audio_enabled":false}}));

    // Then: Preview shares the recording's one connection and recording still finalizes.
    assert_eq!(camera.count("PLAY"), 1);
    helper.stop_recording("recording");
    assert_decode(&clip, false);
}

#[test]
fn wallclock_motion_waits_for_a_keyframe_after_the_handshake_deadline() {
    // Given: Media arrives promptly but the first complete IDR takes over two seconds.
    let camera = RtspCamera::start("DELAYED_IDR");
    let mut helper = Helper::start(false);
    let mut motion = Helper::start_motion_request(&camera, 1.0);
    motion["io_timeout_s"] = json!(1.0);
    motion["timestamp_mode"] = json!("wallclock");
    motion["pre_roll_s"] = json!(5.0);

    // When: Motion opens the negotiated input with one-second connect and I/O deadlines.
    helper.success(motion);
    let observation = helper.success(json!({"command":"discard_frame","wait_timeout_s":5.0}));

    // Then: It gets a frame on the original connection within the startup budget.
    assert_eq!(observation["frame_available"], true);
    assert_eq!(camera.count("PLAY"), 1);
    helper.success(json!({"command":"stop"}));
    helper.wait_exit();
}

#[test]
fn independent_recording_allows_a_keyframe_after_the_connection_deadline() {
    // Given: An RTSP camera responds promptly and sends video continuously, but
    // its first complete IDR comes after the default transport timeout.
    let camera = RtspCamera::start("DELAYED_IDR");
    let directory = tempfile::tempdir().unwrap();
    let clip = directory.path().join("delayed.mp4");
    let mut helper = Helper::start_with_path(false, Some(directory.path()));

    // When: A separate recorder opens the stream with two-second transport deadlines.
    let started = Instant::now();
    helper.success(json!({
        "command": "start_recording",
        "recording_id": "delayed",
        "rtsp_url": camera.url,
        "output_path": clip,
        "audio_mode": "none",
        "repair_small_stream_dts": true,
        "connect_timeout_s": 2.0,
        "io_timeout_s": 2.0
    }));
    assert!(started.elapsed() > Duration::from_secs(2));
    helper.stop_recording("delayed");

    // Then: The late keyframe still starts a playable clip on this one connection.
    assert_decode(&clip, false);
    assert_eq!(camera.count("PLAY"), 1);
    helper.success(json!({"command": "stop"}));
    helper.wait_exit();
}

#[test]
fn native_completion_survives_lost_stop_reply_and_uses_the_original_capture_clock() {
    // Given: Two native writers sharing a synthetic camera, with distinct stable identities.
    let camera = RtspCamera::start("H264");
    let directory = tempfile::tempdir().unwrap();
    let names = [
        "front_motion_20261201_124617_513583.mp4",
        "front_motion_20261201_124618_513583.mp4",
    ];
    let ids = [
        "08446150-8ed7-4509-82c8-d941741cdab2",
        "5712c1c3-7d16-4b0c-b8a6-2497206d92e6",
    ];
    let mut helper = Helper::start(false);
    assert_eq!(helper.ready["recording_completion_version"], 1);
    for (id, filename) in ids.iter().zip(names) {
        helper.success(json!({
            "command": "start_recording", "recording_id": id, "completion_camera":"front",
            "rtsp_url": camera.url, "output_path": directory.path().join(filename), "audio_mode": "none",
            "connect_timeout_s": 5.0, "io_timeout_s": 5.0
        }));
    }
    thread::sleep(Duration::from_millis(300));

    // When: The first receipt arrives but we lose the second after publication.
    let receipt = helper.success(
        json!({"command":"stop_recording", "recording_id":ids[0], "report_finalized":true}),
    );
    let status = helper.success(json!({"command":"recording_status", "recording_id":ids[0]}));
    assert_eq!(
        receipt["recording_completion"],
        status["recording_completion"]
    );
    helper
        .send(json!({"command":"stop_recording", "recording_id":ids[1], "report_finalized":true}));
    wait_until(CONTROL_WAIT, || directory.path().join(names[1]).exists());
    helper.child.kill().unwrap();
    helper.child.wait().unwrap();

    // Then: A new camera-free native inspector recovers both typed documents from playable MP4s.
    let mut inspector = Helper::inspector();
    let inspect = |filename: &str| {
        json!({
            "command":"inspect_completion", "root":directory.path(), "filename":filename, "operation_timeout_s":2.0
        })
    };
    for (index, name) in names.into_iter().enumerate() {
        assert_decode(&directory.path().join(name), false);
        let reply = inspector.success(inspect(name));
        let completion = &reply["inspection"]["completion"];
        assert_eq!(completion["version"], 1, "{reply}");
        assert_eq!(completion["source_backend"], "rtsp");
        assert_eq!(
            completion["identity"],
            json!({
                "completion_id": ids[index], "camera_name":"front", "clip_id": name.trim_end_matches(".mp4"),
            })
        );
        let duration = completion["duration_us"].as_u64().unwrap();
        assert!(duration >= 250_000);
        assert_eq!(
            completion["end_us"],
            completion["start_us"].as_u64().unwrap() + duration
        );
        if index == 0 {
            assert_eq!(completion, &receipt["recording_completion"]);
        }
    }
    assert_eq!(camera.count("PLAY"), 1);
    inspector.success(json!({"command":"stop"}));
    inspector.wait_exit();
}

#[test]
fn forced_helper_abort_leaves_only_an_unpublished_partial_clip() {
    // Given: An active recording writes only its private temporary filename.
    let camera = RtspCamera::start("H264");
    let directory = tempfile::tempdir().unwrap();
    let clip = directory.path().join("aborted.mp4");
    let mut helper = Helper::start(false);
    let started = helper.start_recording(&camera, "abort", &clip);
    assert_eq!(started["ok"], true, "{started}");
    assert!(partial(&clip).exists());

    // When: The owned helper process dies without a finalization handshake.
    helper.child.kill().unwrap();
    helper.child.wait().unwrap();

    // Then: A replay scanner cannot ingest a truncated file under the final name.
    assert!(!clip.exists());
    assert!(partial(&clip).exists());
    wait_until(Duration::from_secs(3), || camera.count("DISCONNECTED") == 1);
}

#[test]
fn failed_clip_publication_preserves_an_existing_file_and_the_other_recording() {
    // Given: Two recording owners share a camera while a final path is claimed.
    let camera = RtspCamera::start("H264");
    let directory = tempfile::tempdir().unwrap();
    let occupied = directory.path().join("occupied.mp4");
    let good = directory.path().join("good.mp4");
    let mut helper = Helper::start(false);
    for (id, path) in [("occupied", &occupied), ("good", &good)] {
        let reply = helper.start_recording(&camera, id, path);
        assert_eq!(reply["ok"], true, "{reply}");
    }
    thread::sleep(Duration::from_millis(1200));
    std::fs::write(&occupied, b"already owned by another writer").unwrap();

    // When: Finalization cannot atomically publish over that existing file.
    let reply = helper.request(json!({"command": "stop_recording", "recording_id": "occupied"}));

    // Then: Failure remains visible and the unrelated clip/source stay healthy.
    assert_eq!(reply["ok"], false, "{reply}");
    assert_eq!(reply["error_code"], "recording_publish_failed");
    assert_eq!(reply["recording_active"], false, "{reply}");
    assert_eq!(reply["recording_finalized"], false);
    assert_eq!(
        std::fs::read(&occupied).unwrap(),
        b"already owned by another writer"
    );
    assert!(partial(&occupied).exists());
    helper.recording_active("good");
    helper.stop_recording("good");
    assert_decode(&good, false);
    assert_eq!(camera.count("PLAY"), 1);
    wait_until(Duration::from_secs(3), || camera.count("DISCONNECTED") == 1);
    helper.success(json!({"command": "stop"}));
    helper.wait_exit();
}

#[test]
fn configured_preview_start_deadline_preserves_an_independent_recording() {
    // Given: A healthy clip owner and a second camera that stalls during DESCRIBE.
    let camera = RtspCamera::start("H264");
    let stalled = RtspCamera::start("STALL");
    let directory = tempfile::tempdir().unwrap();
    let clip = directory.path().join("surviving.mp4");
    let mut helper = Helper::start(true);
    let recording = helper.start_recording(&camera, "surviving", &clip);
    assert_eq!(recording["ok"], true, "{recording}");

    // When: Preview uses its configured 200 ms startup budget.
    let started = Instant::now();
    let request = helper.send(json!({"command": "start", "rtsp_url": stalled.url,
        "connect_timeout_s": 0.2, "io_timeout_s": 5.0}));
    let reply = helper.receive(&request, Duration::from_secs(2));

    // Then: That local timeout closes only the preview input within its budget.
    assert_eq!(reply["ok"], false, "{reply}");
    assert!(
        matches!(
            reply["error_code"].as_str(),
            Some("rtsp_timeout" | "source_timeout")
        ),
        "{reply}"
    );
    assert!(started.elapsed() < Duration::from_secs(1));
    assert_eq!(stalled.count("DESCRIBE"), 1);
    wait_until(Duration::from_secs(1), || {
        stalled.count("DISCONNECTED") == 1
    });
    helper.recording_active("surviving");
    assert_eq!(camera.count("DISCONNECTED"), 0);
    thread::sleep(Duration::from_millis(1200));
    helper.stop_recording("surviving");
    assert_decode(&clip, false);
    helper.success(json!({"command": "stop"}));
    helper.wait_exit();
}

#[test]
fn changing_codec_or_backwards_camera_clock_fails_only_preview() {
    // Given: A shared helper with healthy recording on an independent selected input.
    for (mode, reason) in [
        ("LEVEL_CHANGE", "unsupported_codec"),
        ("CLOCK_BACKWARDS", "unsupported_frame_reordering"),
    ] {
        let camera = RtspCamera::start(mode);
        let recording_camera = RtspCamera::start("H264");
        let directory = tempfile::tempdir().unwrap();
        let clip = directory.path().join("surviving.mp4");
        let mut helper = Helper::start(true);
        let reply = helper.start_recording(&recording_camera, "clip", &clip);
        assert_eq!(reply["ok"], true, "{reply}");
        helper.success(json!({"command": "start", "rtsp_url": camera.url}));
        wait_until(Duration::from_secs(2), || {
            helper.success(json!({"command": "status"}))["state"] == "ready"
        });

        // When: The camera changes its H.264 level or regresses its frame clock.
        wait_until(Duration::from_secs(5), || {
            helper.success(json!({"command": "status"}))["state"] == "error"
        });

        // Then: Preview fails closed while recording control and finalization remain healthy.
        let failed = helper.success(json!({"command": "status"}));
        assert_eq!(failed["media_active"], false, "{mode}");
        assert_eq!(failed["error_code"], reason, "{mode}");
        helper.success(json!({"command": "stop_preview"}));
        let stopped = helper.success(json!({"command": "status"}));
        assert!(stopped.get("error_code").is_none());
        helper.recording_active("clip");
        helper.stop_recording("clip");
        assert_decode(&clip, false);
        helper.success(json!({"command": "stop"}));
        helper.wait_exit();
    }
}

#[cfg(target_os = "linux")]
#[test]
fn shared_motion_and_audio_conversion_do_not_spawn_per_cpu_pools() {
    // Given: An idle helper and a camera requiring both video filtering and audio conversion.
    let camera = RtspCamera::start("H264_PCMU");
    let directory = tempfile::tempdir().unwrap();
    let mut helper = Helper::start(false);
    let tasks = format!("/proc/{}/task", helper.child.id());
    let threads = || std::fs::read_dir(&tasks).unwrap().count();
    let idle = threads();

    // When: Motion has processed a frame and the AAC recorder is active on that input.
    helper.success(json!({"command": "start_recording", "recording_id": "clip",
        "rtsp_url": camera.url, "output_path": directory.path().join("clip.mp4"),
        "audio_mode": "aac", "connect_timeout_s": 5.0, "io_timeout_s": 5.0 }));
    helper.start_motion(&camera, 5.0);
    let read =
        helper.success(json!({"command": "read_motion", "threshold": 0.1, "wait_timeout_s": 5.0}));
    assert_eq!(read["frame_available"], true);
    let active = threads();
    helper.stop_recording("clip");
    helper.success(json!({"command": "stop_motion"}));
    helper.success(json!({"command": "stop"}));
    helper.wait_exit();

    // Then: Only the input, motion and recording workers are needed, regardless of CPU count.
    assert_eq!(camera.count("PLAY"), 1);
    assert!(active <= idle + 3, "{idle} idle threads, {active} active");
}

#[test]
fn shared_recording_replays_five_seconds_of_motion_history_then_continues_live() {
    // Given: Both audio formats supported by the shared copy recorder.
    // When: Motion starts a recording with buffered video and audio.
    // Then: Each profile preserves its packet cadence through live capture and rotation.
    assert_motion_pre_roll("H264_AAC", ffmpeg_next::codec::Id::AAC, 1024);
    assert_motion_pre_roll("H264_AC3", ffmpeg_next::codec::Id::AC3, 1536);
}

struct HardwareMotion {
    backend: &'static str,
    device: Option<&'static str>,
    expected_backend: &'static str,
}

fn record_motion_pre_roll(
    directory: &Path,
    camera_mode: &'static str,
    audio_mode: &str,
    timestamp_mode: &str,
    hardware: Option<HardwareMotion>,
) -> (PathBuf, PathBuf) {
    use ffmpeg_next::format;
    use std::time::{SystemTime, UNIX_EPOCH};

    // Given: A 10 fps main stream with one-second GOPs has more than five seconds of history.
    let camera = RtspCamera::start(camera_mode);
    let clip = directory.join("front_motion.mp4");
    let next = directory.join("rotation.mp4");
    let id = "08446150-8ed7-4509-82c8-d941741cdab2";
    let mut helper = Helper::start(false);
    let mut motion = Helper::buffered_motion_request(&camera, audio_mode, timestamp_mode);
    if let Some(config) = &hardware {
        assert_eq!(helper.ready["motion_hardware_decode"], true);
        motion["backend"] = json!(config.backend);
        motion["device"] = json!(config.device);
    }
    helper.success(motion);
    let advance = |helper: &mut Helper, frames| {
        for _ in 0..frames {
            let reply = helper.success(json!({"command": "discard_frame", "wait_timeout_s": 5.0}));
            assert_eq!(reply["frame_available"], true);
        }
    };
    advance(&mut helper, 75);
    if let Some(config) = hardware {
        // No command is pending. Check actual decoded frames rather than the requested backend.
        let frame = helper.replies.recv_timeout(CONTROL_WAIT).unwrap();
        assert_eq!(frame["event"], "frame");
        assert_eq!(frame["motion_backend"], config.expected_backend, "{frame}");
    }

    // When: A trigger requests history, records two more live seconds, then rotates normally.
    let recording = |id: &str, path: &Path| {
        json!({
            "command": "start_recording", "recording_id": id,
            "rtsp_url": camera.url, "output_path": path,
            "audio_mode": audio_mode, "timestamp_mode": timestamp_mode,
            "repair_small_stream_dts": timestamp_mode == "stream" && audio_mode == "aac",
            "connect_timeout_s": 5.0, "io_timeout_s": 5.0
        })
    };
    let mut initial = recording(id, &clip);
    initial["completion_camera"] = json!("front");
    initial["use_pre_roll"] = json!(true);
    let trigger_us = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_micros() as u64;
    helper.success(initial);
    advance(&mut helper, 20);
    helper.success(recording("next", &next));
    helper.stop_recording(id);
    if audio_mode == "aac" {
        // The fresh encoder must receive audio before the rotation can finalize.
        advance(&mut helper, 5);
    }
    helper.stop_recording("next");
    helper.success(json!({"command": "stop"}));
    helper.wait_exit();

    // Then: The embedded capture interval starts at the preceding IDR and extends past the trigger.
    wait_until(Duration::from_secs(3), || camera.count("TEARDOWN") == 1);
    assert_eq!(camera.count("PLAY"), 1);
    assert_decode(&clip, false);
    let output = format::input(&clip).unwrap();
    let completion: Value =
        serde_json::from_str(output.metadata().get("org.homesec.completion").unwrap()).unwrap();
    let start_us = completion["start_us"].as_u64().unwrap();
    let end_us = completion["end_us"].as_u64().unwrap();
    assert!(
        (start_us + 4_800_000..=start_us + 6_400_000).contains(&trigger_us),
        "{completion}, trigger {trigger_us}"
    );
    assert!(
        end_us >= trigger_us + 1_500_000,
        "{completion}, trigger {trigger_us}"
    );

    // The short rotation gets a fresh IDR without replaying the same history.
    assert_decode(&next, false);
    let rotation = format::input(&next).unwrap();
    let video = rotation
        .streams()
        .best(ffmpeg_next::media::Type::Video)
        .unwrap();
    assert!(video.frames() < 10, "{} rotation frames", video.frames());
    (clip, next)
}

fn assert_motion_pre_roll(
    camera_mode: &'static str,
    audio_codec: ffmpeg_next::codec::Id,
    samples: i64,
) {
    use ffmpeg_next::{Rational, Rescale, codec, format};

    let directory = tempfile::tempdir().unwrap();
    let (clip, _) = record_motion_pre_roll(directory.path(), camera_mode, "copy", "stream", None);
    let mut output = format::input(&clip).unwrap();
    // Both tracks keep their original cadence across the history-to-live boundary.
    let mut video_frames = 0;
    let mut audio = Vec::new();
    for (stream, packet) in output.packets() {
        let dts = packet.dts().unwrap();
        assert_eq!(packet.pts(), Some(dts));
        match stream.parameters().id() {
            codec::Id::H264 => {
                if video_frames == 0 {
                    assert!(packet.is_key());
                }
                assert_eq!(
                    dts.rescale(stream.time_base(), Rational(1, 90_000)),
                    video_frames * 9_000
                );
                video_frames += 1;
            }
            id if id == audio_codec => {
                audio.push(dts.rescale(stream.time_base(), Rational(1, 48_000)))
            }
            other => panic!("unexpected codec {other:?}"),
        }
    }
    assert!(video_frames >= 65, "{video_frames} video frames");
    assert!(
        audio.len() as i64 >= 6 * 48_000 / samples,
        "{} audio packets",
        audio.len()
    );
    for pair in audio.windows(2) {
        assert_eq!(
            pair[1] - pair[0],
            samples,
            "{audio_codec:?} sample times {pair:?}"
        );
    }
}

#[test]
fn converted_audio_on_shared_stream_keeps_pre_roll_across_isolated_video_ties() {
    // Given: A G.711 camera repeats one video timestamp in each one-second GOP.
    let directory = tempfile::tempdir().unwrap();

    // When: Preflight keeps the camera clock and the live writer can repair each tie.
    let (clip, _) =
        record_motion_pre_roll(directory.path(), "H264_PCMU_TIES", "aac", "stream", None);

    // Then: The converted audio spans the five-second lead-in and continues into live video.
    assert!(decoded_aac_samples(&clip, 8_000) >= 6 * 8_000);
}

#[test]
fn wallclock_pre_roll_converts_rewinding_pcma_and_rotates_on_one_play() {
    // Given: A synthetic H.264 and G.711 A-law camera rewinds both RTP clocks every second.
    // When: Software motion and both writers share the same wall-clock input.
    // Then: Both clips decode with the buffered audio and video in sync.
    assert_wallclock_pre_roll(None);
}

#[test]
fn missing_motion_device_preserves_pre_roll() {
    // Given: A device selected at startup is no longer available to the shared reader.
    // When: Software takes over motion decoding.
    // Then: The same input still delivers the lead-in, live media and a fresh rotation.
    assert_wallclock_pre_roll(Some(HardwareMotion {
        backend: "vaapi",
        device: Some("/dev/homesec-missing-render-device"),
        expected_backend: "software",
    }));
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[test]
#[ignore = "requires a VideoToolbox or VAAPI H.264 decoder"]
fn shared_hardware_motion_preserves_pre_roll() {
    // Given: A hardware decoder and a camera requiring wall-clock timestamps and AAC conversion.
    #[cfg(target_os = "macos")]
    let (backend, device) = ("videotoolbox", None);
    #[cfg(target_os = "linux")]
    let (backend, device) = ("vaapi", Some("/dev/dri/renderD128"));

    // When: The hardware trial joins a live stream between keyframes.
    let camera = RtspCamera::start("H264_MID_GOP");
    let mut inspector = Helper::inspector();
    let trial = inspector.success(json!({
        "command":"inspect_decode", "rtsp_url":camera.url, "backend":backend,
        "device":device, "sample_frames":5, "connect_timeout_s":4.0,
        "io_timeout_s":2.0, "operation_timeout_s":7.0
    }));

    // Then: Startup accepts actual hardware frames and the same backend supports pre-roll.
    assert_eq!(trial["inspection"]["backend"], backend);
    assert!(trial["inspection"]["frames_decoded"].as_u64().unwrap() >= 5);
    drop(inspector);
    drop(camera);
    assert_wallclock_pre_roll(Some(HardwareMotion {
        backend,
        device,
        expected_backend: backend,
    }));
}

fn assert_wallclock_pre_roll(hardware: Option<HardwareMotion>) {
    use ffmpeg_next::{Rescale, codec, format};

    // Given: A synthetic H.264 and G.711 A-law camera rewinds both RTP clocks every second.
    let directory = tempfile::tempdir().unwrap();

    // When: Motion and both writers share the same wall-clock input.
    let (clip, next) = record_motion_pre_roll(
        directory.path(),
        "H264_PCMA_REWINDS",
        "aac",
        "wallclock",
        hardware,
    );

    // Then: Both clips decode AAC, with audio spanning the buffered and live portions.
    assert!(decoded_aac_samples(&clip, 8_000) >= 6 * 8_000);
    assert!(decoded_aac_samples(&next, 8_000) >= 1024);
    let mut output = format::input(&clip).unwrap();
    let mut last_video = None;
    let mut last_audio = None;
    let mut video_frames = 0;
    for (stream, packet) in output.packets() {
        let dts = packet.dts().unwrap();
        assert_eq!(packet.pts(), Some(dts));
        let us = dts.rescale(stream.time_base(), (1, 1_000_000));
        let last = match stream.parameters().id() {
            codec::Id::H264 => {
                if video_frames == 0 {
                    assert!(packet.is_key());
                    assert_eq!(us, 0);
                }
                video_frames += 1;
                &mut last_video
            }
            codec::Id::AAC => &mut last_audio,
            other => panic!("unexpected codec {other:?}"),
        };
        // Bound both clock steps and initial AAC priming, including the join.
        if let Some(previous) = last.replace(us) {
            assert!(
                (1..500_000).contains(&(us - previous)),
                "{previous} -> {us}"
            );
        } else {
            assert!(us.abs() < 500_000, "first packet at {us}");
        }
    }
    assert!(video_frames >= 65, "{video_frames} video frames");
    assert!(last_video.unwrap().abs_diff(last_audio.unwrap()) < 500_000);
}

#[test]
fn wallclock_motion_and_recording_keep_the_input_opened_by_preview() {
    // Given: Preview opens the negotiated camera clock before motion subscribes.
    let camera = RtspCamera::start("H264_PCMA_REWINDS");
    let directory = tempfile::tempdir().unwrap();
    let clip = directory.path().join("after-preview.mp4");
    let mut helper = Helper::start(true);
    helper.success(json!({"command":"start", "rtsp_url":camera.url,
        "timestamp_mode":"wallclock",
        "preview_settings":{"video_codec":"h264","audio_enabled":true}}));
    helper.start_buffered_motion(&camera, "aac", "wallclock");
    let read = json!({"command":"read_motion","threshold":0.1,"wait_timeout_s":5.0});
    assert_eq!(helper.success(read.clone())["frame_available"], true);
    assert_eq!(
        helper.success(json!({"command":"status"}))["state"],
        "ready"
    );

    // When: The viewer leaves and a recorder starts on that input.
    helper.success(json!({"command":"stop_preview"}));
    helper.success(json!({"command":"start_recording","recording_id":"clip",
        "rtsp_url":camera.url, "output_path":clip, "use_pre_roll":true,
        "timestamp_mode":"wallclock","audio_mode":"aac",
        "connect_timeout_s":5.0,"io_timeout_s":5.0}));

    // Then: More observations arrive than the queue could have retained at detach.
    for _ in 0..5 {
        assert_eq!(helper.success(read.clone())["frame_available"], true);
    }
    helper.stop_recording("clip");
    assert_decode(&clip, false);
    assert!(decoded_aac_samples(&clip, 8_000) >= 1024);
    assert_eq!(camera.count("TEARDOWN"), 0);
    helper.success(json!({"command":"stop_motion"}));
    wait_until(Duration::from_secs(3), || camera.count("TEARDOWN") == 1);
    assert_eq!(camera.count("PLAY"), 1);
    helper.success(json!({"command":"stop"}));
    helper.wait_exit();
}

#[test]
fn history_alone_cannot_acknowledge_a_stalled_recording() {
    // Given: Motion owns a camera that stops sending video after three GOPs.
    let camera = RtspCamera::start("H264_PCMU_LATE_STALL");
    let directory = tempfile::tempdir().unwrap();
    let clip = directory.path().join("stalled.mp4");
    let mut helper = Helper::start(false);
    let mut motion = Helper::start_motion_request(&camera, 5.0);
    motion["pre_roll_s"] = json!(5);
    motion["io_timeout_s"] = json!(10.0);
    helper.success(motion);
    let discard = |helper: &mut Helper, seconds| {
        helper.success(json!({"command":"discard_frame","wait_timeout_s":seconds}))["frame_available"]
            == true
    };
    assert!(discard(&mut helper, 5.0));
    assert!((0..40).any(|_| !discard(&mut helper, 0.6)));

    // When: An event requests history during the stall, before the camera I/O timeout.
    let reply = helper.request(json!({"command":"start_recording","recording_id":"event",
        "rtsp_url":camera.url, "output_path":clip, "audio_mode":"none",
        "connect_timeout_s":0.25, "io_timeout_s":0.25, "use_pre_roll":true}));

    // Then: There is no successful startup or published clip of only old footage.
    assert_eq!(reply["ok"], false);
    assert!(
        matches!(
            reply["error_code"].as_str(),
            Some("recording_keyframe_timeout" | "recording_start_timeout")
        ),
        "{reply}"
    );
    helper.success(json!({"command":"stop"}));
    helper.wait_exit();
    assert_eq!(camera.count("PLAY"), 1);
    assert!(!clip.exists());
    assert!(!partial(&clip).exists());
}

#[test]
fn shared_recording_copies_aac_from_the_same_motion_camera_input() {
    // Given: One synthetic H.264/AAC camera already serves native motion.
    let camera = RtspCamera::start("H264_AAC");
    let directory = tempfile::tempdir().unwrap();
    let clip = directory.path().join("video-audio.mp4");
    let mut helper = Helper::start(false);
    helper.start_motion(&camera, 5.0);
    helper.success(json!({"command": "read_motion", "threshold": 0.1, "wait_timeout_s": 5.0}));

    // When: Compressed recording joins, then motion detaches independently.
    helper.success(json!({"command": "start_recording", "recording_id": "clip",
        "rtsp_url": camera.url, "output_path": clip, "audio_mode": "copy",
        "connect_timeout_s": 5.0, "io_timeout_s": 5.0 }));
    thread::sleep(Duration::from_millis(1500));
    helper.success(json!({"command": "stop_motion"}));
    helper.recording_active("clip");
    thread::sleep(Duration::from_millis(300));
    helper.stop_recording("clip");

    // Then: Both tracks decode, AAC access units retain their original bytes, and only one PLAY occurred.
    assert_decode(&clip, false);
    let mut input = ffmpeg_next::format::input(&clip).unwrap();
    let audio = input
        .streams()
        .find(|stream| stream.parameters().medium() == ffmpeg_next::media::Type::Audio)
        .unwrap();
    assert_eq!(audio.parameters().id(), ffmpeg_next::codec::Id::AAC);
    let audio_index = audio.index();
    let source = rtsp_camera::aac_access_units();
    let packets: Vec<_> = input
        .packets()
        .filter(|(stream, _)| stream.index() == audio_index)
        .map(|(_, packet)| packet.data().unwrap().to_vec())
        .collect();
    assert!(!packets.is_empty());
    assert!(packets.iter().all(|packet| source.contains(packet)));
    let audio = Command::new("ffmpeg")
        .args(["-v", "error", "-xerror", "-i"])
        .arg(&clip)
        .args(["-map", "0:a:0", "-f", "s16le", "pipe:1"])
        .output()
        .unwrap();
    assert!(
        audio.status.success(),
        "{}",
        String::from_utf8_lossy(&audio.stderr)
    );
    assert!(!audio.stdout.is_empty());
    assert_eq!(camera.count("PLAY"), 1);
    assert_eq!(camera.count("TEARDOWN"), 1);
    helper.success(json!({"command": "stop"}));
    helper.wait_exit();
}

#[test]
fn shared_recording_copies_ac3_across_rotation_without_ffmpeg() {
    use ffmpeg_next::{Rational, Rescale, codec, format, frame, media};

    // Given: A real H.264/AC-3 camera and a recorder child without media tools on PATH.
    let camera = RtspCamera::start("H264_AC3");
    let directory = tempfile::tempdir().unwrap();
    let first = directory.path().join("first.mp4");
    let next = directory.path().join("next.mp4");
    let mut helper = Helper::start_with_path(false, Some(directory.path()));

    // When: The recorder rotates through two overlapping consumers of the same input.
    for (id, path) in [("first", &first), ("next", &next)] {
        let started = helper.success(json!({ "command": "start_recording", "recording_id": id,
            "rtsp_url": camera.url, "output_path": path, "audio_mode": "copy",
            "connect_timeout_s": 5.0, "io_timeout_s": 5.0 }));
        assert_eq!(started["recording_active"], true);
        assert!(partial(path).exists());
        assert!(!path.exists());
    }
    helper.stop_recording("first");
    helper.recording_active("next");
    assert_eq!(camera.count("DISCONNECTED"), 0);
    // Allow several 32 ms AC-3 packets to follow the new clip's starting IDR.
    thread::sleep(Duration::from_millis(400));
    helper.stop_recording("next");

    // Then: Both clips decode and retain the camera's compressed audio and its cadence.
    ffmpeg_next::init().unwrap();
    let mut source = format::input(
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/inspection/h264-ac3.mov"),
    )
    .unwrap();
    let source_audio: Vec<_> = source
        .packets()
        .filter(|(stream, _)| stream.parameters().id() == codec::Id::AC3)
        .map(|(_, packet)| packet.data().unwrap().to_vec())
        .collect();

    for path in [&first, &next] {
        assert!(!partial(path).exists());
        // This decoding oracle runs in the test process with its normal PATH.
        assert_decode(path, false);
        let mut output = format::input(path).unwrap();
        assert_eq!(output.nb_streams(), 2);
        assert_eq!(
            output
                .streams()
                .best(media::Type::Video)
                .unwrap()
                .parameters()
                .id(),
            codec::Id::H264
        );
        let audio = output.streams().best(media::Type::Audio).unwrap();
        assert_eq!(audio.parameters().id(), codec::Id::AC3);
        let audio_index = audio.index();
        let mut decoder = codec::Context::from_parameters(audio.parameters())
            .unwrap()
            .decoder()
            .audio()
            .unwrap();
        let mut last_dts = None;
        let mut decoded_packets = 0;
        for (stream, packet) in output
            .packets()
            .filter(|(stream, _)| stream.index() == audio_index)
        {
            let dts = packet.dts().unwrap();
            assert_eq!(packet.pts(), Some(dts));
            assert!(last_dts.is_none_or(|previous| dts > previous));
            last_dts = Some(dts);
            assert_eq!(
                packet
                    .duration()
                    .rescale(stream.time_base(), Rational(1, 48_000)),
                1536
            );
            assert!(
                source_audio
                    .iter()
                    .any(|unit| unit.as_slice() == packet.data().unwrap())
            );
            decoder.send_packet(&packet).unwrap();
            let mut samples = frame::Audio::empty();
            decoder.receive_frame(&mut samples).unwrap();
            assert_eq!(samples.samples(), 1536);
            decoded_packets += 1;
        }
        assert!(decoded_packets >= 3);
    }
    wait_until(Duration::from_secs(3), || camera.count("DISCONNECTED") == 1);
    assert_eq!(camera.count("PLAY"), 1);
    assert_eq!(camera.count("TEARDOWN"), 1);
    helper.success(json!({"command": "stop"}));
    helper.wait_exit();
}

#[test]
fn shared_recording_copies_remaining_rtp_audio_and_hevc() {
    use ffmpeg_next::{codec, format, media};

    // Given: Real RTSP fixtures exercising MPEG audio over RTP, E-AC-3 over
    // MPEG-TS, and independently decodable H.265 video access units.
    ffmpeg_next::init().unwrap();
    let directory = tempfile::tempdir().unwrap();
    let mut helper = Helper::start_with_path(false, Some(directory.path()));
    for (mode, fixture, video_id, audio_id) in [
        (
            "H264_MP2",
            "h264-mp2.mov",
            codec::Id::H264,
            Some(codec::Id::MP2),
        ),
        (
            "H264_MP3",
            "h264-mp3.mov",
            codec::Id::H264,
            Some(codec::Id::MP3),
        ),
        (
            "MP2T_EAC3",
            "h264-eac3.ts",
            codec::Id::H264,
            Some(codec::Id::EAC3),
        ),
        (
            "H264_HE_AAC",
            "he-aac.m4a",
            codec::Id::H264,
            Some(codec::Id::AAC),
        ),
        (
            "H264_ALAC",
            "h264-alac.mov",
            codec::Id::H264,
            Some(codec::Id::ALAC),
        ),
        ("H265_VALID", "hevc.h265", codec::Id::HEVC, None),
    ] {
        let camera = RtspCamera::start(mode);
        let target = directory.path().join(format!("{mode}.mp4"));
        // When: The recording helper copies the negotiated profile and stops.
        helper.success(json!({"command": "start_recording", "recording_id": mode,
            "rtsp_url": camera.url, "output_path": target,
            "audio_mode": if audio_id.is_some() { "copy" } else { "none" },
            "connect_timeout_s": 5.0, "io_timeout_s": 5.0 }));
        assert!(!target.exists());
        thread::sleep(Duration::from_millis(500));
        helper.stop_recording(mode);
        // Then: The final MP4 decodes from its first keyframe. Copying preserves
        // compressed audio even when MP4 reports layer II audio as MP3.
        assert!(!partial(&target).exists());
        assert_decode(&target, false);
        let mut output = format::input(&target).unwrap();
        assert_eq!(
            output
                .streams()
                .best(media::Type::Video)
                .unwrap()
                .parameters()
                .id(),
            video_id
        );
        if let Some(expected) = audio_id {
            let audio = output
                .streams()
                .best(media::Type::Audio)
                .unwrap()
                .parameters();
            let actual = audio.id();
            assert!(actual == expected || (expected == codec::Id::MP2 && actual == codec::Id::MP3));
            if mode == "H264_HE_AAC" {
                // SAFETY: The demuxer owns this stream's descriptor.
                assert_eq!(
                    unsafe { (*audio.as_ptr()).profile },
                    ffmpeg_next::ffi::AV_PROFILE_AAC_HE
                );
            }
            let mut source = format::input(
                &Path::new(env!("CARGO_MANIFEST_DIR"))
                    .join("tests/fixtures/inspection")
                    .join(fixture),
            )
            .unwrap();
            let originals = source
                .packets()
                .filter(|(stream, _)| stream.parameters().medium() == media::Type::Audio)
                .map(|(_, packet)| packet.data().unwrap().to_vec())
                .collect::<Vec<_>>();
            let copied = output
                .packets()
                .filter(|(stream, _)| stream.parameters().medium() == media::Type::Audio)
                .map(|(_, packet)| packet.data().unwrap().to_vec())
                .collect::<Vec<_>>();
            assert!(!copied.is_empty(), "{mode}");
            assert!(
                copied.iter().all(|packet| originals.contains(packet)),
                "{mode}"
            );
        }
        wait_until(Duration::from_secs(3), || camera.count("TEARDOWN") == 1);
    }
    helper.success(json!({"command": "stop"}));
    helper.wait_exit();
}

#[test]
fn standalone_av1_recording_starts_at_an_independently_decodable_frame() {
    use ffmpeg_next::{codec, format, frame, media};

    // Given: A software AV1 camera and a recording-only helper with no executable on PATH.
    ffmpeg_next::init().unwrap();
    let directory = tempfile::tempdir().unwrap();
    let clip = directory.path().join("av1.mp4");
    let camera = RtspCamera::start("AV1");
    let mut helper = Helper::start_with_path(false, Some(directory.path()));

    // When: The runtime validates the opening picture and records compressed video.
    helper.success(json!({"command":"start_recording","recording_id":"av1",
        "rtsp_url":camera.url,"output_path":clip,"audio_mode":"none",
        "connect_timeout_s":5.0,"io_timeout_s":5.0}));
    wait_until(Duration::from_secs(2), || {
        partial(&clip).metadata().unwrap().len() > 128
    });
    helper.stop_recording("av1");

    // Then: The published MP4 independently decodes from its first copied keyframe.
    let mut output = format::input(&clip).unwrap();
    let video = output.streams().best(media::Type::Video).unwrap();
    assert_eq!(video.parameters().id(), codec::Id::AV1);
    let implementation = codec::decoder::find_by_name("libdav1d").unwrap();
    let mut decoder = codec::Context::from_parameters(video.parameters())
        .unwrap()
        .decoder()
        .open_as(implementation)
        .unwrap()
        .video()
        .unwrap();
    let (_, first) = output.packets().next().unwrap();
    assert!(first.is_key());
    assert!(first.duration() > 0);
    decoder.send_packet(&first).unwrap();
    decoder.send_eof().unwrap();
    let mut decoded = frame::Video::empty();
    decoder.receive_frame(&mut decoded).unwrap();
    assert_eq!((decoded.width(), decoded.height()), (160, 120));
    helper.success(json!({"command": "stop"}));
    helper.wait_exit();
}

#[test]
fn shared_recording_converts_g711_and_opus_to_aac_across_rotation() {
    // Given: An RTSP camera whose audio is negotiated for AAC conversion.
    ffmpeg_next::init().unwrap();
    let directory = tempfile::tempdir().unwrap();
    let mut helper = Helper::start_with_path(false, Some(directory.path()));
    for (mode, sample_rate) in [("H264_PCMU", 8_000), ("H264_OPUS", 48_000)] {
        let camera = RtspCamera::start(mode);
        let clips = [
            directory.path().join(format!("{mode}-first.mp4")),
            directory.path().join(format!("{mode}-next.mp4")),
        ];
        let ids = [format!("{mode}-first"), format!("{mode}-next")];
        // When: Two independently encoded clips rotate over the same input.
        for (id, path) in ids.iter().zip(&clips) {
            helper.success(json!({"command": "start_recording", "recording_id": id,
                "rtsp_url": camera.url, "output_path": path, "audio_mode": "aac",
                "connect_timeout_s": 5.0, "io_timeout_s": 5.0 }));
        }
        helper.stop_recording(&ids[0]);
        helper.recording_active(&ids[1]);
        thread::sleep(Duration::from_millis(700));
        helper.stop_recording(&ids[1]);
        // Then: Each finished clip has a playable independent video and audio
        // stream. Encoder priming never pushes presentation ahead of clip zero.
        for path in &clips {
            assert_decode(path, false);
            assert!(decoded_aac_samples(path, sample_rate) >= 1024, "{mode}");
        }
        wait_until(Duration::from_secs(3), || camera.count("TEARDOWN") == 1);
        assert_eq!(camera.count("PLAY"), 1);
    }
    helper.success(json!({"command": "stop"}));
    helper.wait_exit();
}

fn decoded_aac_samples(path: &Path, sample_rate: u32) -> usize {
    use ffmpeg_next::{codec, format, frame, media};

    let mut output = format::input(path).unwrap();
    let audio = output.streams().best(media::Type::Audio).unwrap();
    assert_eq!(audio.parameters().id(), codec::Id::AAC);
    assert!(audio.start_time() >= 0);
    let audio_index = audio.index();
    let mut decoder = codec::Context::from_parameters(audio.parameters())
        .unwrap()
        .decoder()
        .audio()
        .unwrap();
    assert_eq!(decoder.rate(), sample_rate);
    let mut samples = 0;
    for (_, packet) in output
        .packets()
        .filter(|(stream, _)| stream.index() == audio_index)
    {
        decoder.send_packet(&packet).unwrap();
        let mut decoded = frame::Audio::empty();
        while decoder.receive_frame(&mut decoded).is_ok() {
            samples += decoded.samples();
        }
    }
    samples
}

#[test]
fn wallclock_recording_keeps_an_independent_rtsp_input() {
    // Given: A stream-clock clip is already running from the selected camera.
    let camera = RtspCamera::start("H264");
    let directory = tempfile::tempdir().unwrap();
    let stream = directory.path().join("stream.mp4");
    let wallclock = directory.path().join("wallclock.mp4");
    let mut helper = Helper::start_with_path(false, Some(directory.path()));
    assert_eq!(
        helper.start_recording(&camera, "stream", &stream)["ok"],
        true
    );
    // When: A second recording uses the same URL but asks for wallclock input.
    helper.success(
        json!({"command": "start_recording", "recording_id": "wallclock",
        "rtsp_url": camera.url, "output_path": wallclock, "audio_mode": "none",
        "timestamp_mode": "wallclock", "connect_timeout_s": 5.0, "io_timeout_s": 5.0 }),
    );
    helper.stop_recording("wallclock");
    helper.recording_active("stream");
    // Then: Clock selection is isolated at input open and both clips finalize.
    assert_eq!(camera.count("PLAY"), 2);
    assert_decode(&wallclock, false);
    helper.stop_recording("stream");
    assert_decode(&stream, false);
    wait_until(Duration::from_secs(3), || camera.count("TEARDOWN") == 2);
    helper.success(json!({"command": "stop"}));
    helper.wait_exit();
}

#[test]
fn separate_stream_recording_repairs_one_small_camera_clock_regression() {
    // Given: The camera emits a single 44 ms backward RTP video timestamp.
    let camera = RtspCamera::start("CLOCK_SINGLE_BACKWARDS");
    let directory = tempfile::tempdir().unwrap();
    let strict = directory.path().join("strict.mp4");
    let compatible = directory.path().join("compatible.mp4");
    let mut helper = Helper::start_with_path(false, Some(directory.path()));
    assert_eq!(
        helper.start_recording(&camera, "strict", &strict)["ok"],
        true
    );

    // When: A second recorder requests the compatible stream clock explicitly.
    helper.success(
        json!({ "command": "start_recording", "recording_id": "compatible",
        "rtsp_url": camera.url, "output_path": compatible, "audio_mode": "none",
        "timestamp_mode": "stream", "repair_small_stream_dts": true,
        "connect_timeout_s": 5.0, "io_timeout_s": 5.0 }),
    );
    let started = Instant::now();
    wait_until(Duration::from_secs(5), || {
        let status =
            helper.request(json!({"command": "recording_status", "recording_id": "strict"}));
        status["error_code"] == "recording_timestamp_invalid" && status["recording_active"] == false
    });
    thread::sleep(Duration::from_millis(1800).saturating_sub(started.elapsed()));
    helper.stop_recording("compatible");

    // Then: Only the independent repair-enabled input publishes a decodable clip.
    assert_eq!(camera.count("PLAY"), 2);
    assert!(!strict.exists());
    assert!(!partial(&compatible).exists());
    assert_decode(&compatible, false);
    let mut output = ffmpeg_next::format::input(&compatible).unwrap();
    let dts: Vec<_> = output
        .packets()
        .map(|(_, packet)| packet.dts().unwrap())
        .collect();
    let deltas: Vec<_> = dts.windows(2).map(|pair| pair[1] - pair[0]).collect();
    assert!(deltas.iter().all(|delta| *delta > 0));
    assert_eq!(deltas.iter().filter(|delta| **delta == 1).count(), 1);
    helper.success(json!({"command": "stop"}));
    helper.wait_exit();
}

#[test]
fn independent_recordings_finalize_after_camera_eof_or_read_timeout() {
    use ffmpeg_next::{codec, format, media};

    for (mode, clock) in [
        ("H264_PCMU_LATE_CLOSE", "stream"),
        ("H264_PCMU_LATE_STALL", "wallclock"),
    ] {
        // Given: The camera sends valid H.264 and G.711 media before ending or going silent.
        let camera = RtspCamera::start(mode);
        let directory = tempfile::tempdir().unwrap();
        let clip = directory.path().join("ended.mp4");
        let mut helper = Helper::start_with_path(false, Some(directory.path()));
        helper.success(json!({ "command":"start_recording", "recording_id":"ended",
            "rtsp_url":camera.url, "output_path":clip, "audio_mode":"aac",
            "timestamp_mode":clock, "repair_small_stream_dts":clock == "stream",
            "connect_timeout_s":5.0, "io_timeout_s":1.0 }));

        // When: The video and audio stop arriving without a control stop from the owner.
        wait_until(Duration::from_secs(6), || {
            let status =
                helper.request(json!({"command":"recording_status", "recording_id":"ended"}));
            status["recording_active"] == false
        });

        // Then: The helper can acknowledge the finalized clip, and it contains both tracks.
        helper.stop_recording("ended");
        assert!(!partial(&clip).exists());
        assert_decode(&clip, false);
        let mut output = format::input(&clip).unwrap();
        let audio = output.streams().best(media::Type::Audio).unwrap();
        assert_eq!(audio.parameters().id(), codec::Id::AAC);
        assert!(
            output
                .packets()
                .any(|(stream, _)| stream.parameters().id() == codec::Id::AAC)
        );
        wait_until(Duration::from_secs(3), || camera.count("DISCONNECTED") == 1);
        helper.success(json!({"command":"stop"}));
        helper.wait_exit();
    }
}

#[test]
fn converted_audio_on_shared_stream_time_preserves_a_clip_when_the_camera_closes() {
    // Given: A motion-owned H.264 and G.711 input with a validated stream clock.
    let camera = RtspCamera::start("H264_PCMU_LATE_CLOSE");
    let directory = tempfile::tempdir().unwrap();
    let clip = directory.path().join("early-end.mp4");
    let mut helper = Helper::start(true);
    let mut motion = Helper::start_motion_request(&camera, 5.0);
    motion["repair_small_stream_dts"] = json!(true);
    motion["pre_roll_s"] = json!(5.0);
    motion["audio_mode"] = json!("aac");
    helper.success(motion);
    helper.success(json!({"command":"discard_frame","wait_timeout_s":5.0}));

    helper.success(json!({"command":"start", "rtsp_url":camera.url,
        "repair_small_stream_dts":true,
        "preview_settings":{"video_codec":"h264","audio_enabled":true},
        "connect_timeout_s":5.0,"io_timeout_s":5.0}));

    // When: The input ends while the writer is converting audio.
    helper.success(json!({"command":"start_recording","recording_id":"clip",
        "rtsp_url":camera.url, "output_path":clip, "use_pre_roll":true,
        "repair_small_stream_dts":true, "audio_mode":"aac",
        "connect_timeout_s":5.0,"io_timeout_s":5.0}));
    wait_until(Duration::from_secs(6), || {
        helper.request(json!({"command":"recording_status", "recording_id":"clip"}))["recording_active"]
            == false
    });

    // Then: Preview reports the camera failure while recording preserves both tracks.
    let status = helper.success(json!({"command":"status"}));
    assert_eq!(status["error_code"], "rtsp_source_failed");
    helper.stop_recording("clip");
    assert_eq!(camera.count("PLAY"), 1);
    assert_decode(&clip, false);
    assert!(decoded_aac_samples(&clip, 8_000) >= 1024);
    helper.success(json!({"command":"stop"}));
    helper.wait_exit();
}

#[test]
fn finalized_disconnect_keeps_its_receipt_and_releases_the_rotation_slot() {
    // Given: A shared recording closes on camera disconnect. The supervisor
    // learns about the completed clip through status alone, without a stop.
    let camera = RtspCamera::start("H264_PCMU");
    let directory = tempfile::tempdir().unwrap();
    let mut helper = Helper::start(false);
    let id = "08446150-8ed7-4509-82c8-d941741cdab2";
    let recording = |id: &str, name: &str, buffered: bool| {
        json!({
            "command":"start_recording", "recording_id":id, "rtsp_url":camera.url,
            "output_path":directory.path().join(name), "audio_mode":"aac",
            "timestamp_mode":"wallclock", "use_pre_roll":buffered,
            "connect_timeout_s":5.0, "io_timeout_s":5.0
        })
    };
    let mut first = recording(id, "front_motion.mp4", true);
    first["completion_camera"] = json!("front");
    let status = json!({"command":"recording_status","recording_id":id});
    let advance = |helper: &mut Helper| {
        for _ in 0..5 {
            helper.success(json!({"command":"discard_frame","wait_timeout_s":5.0}));
        }
    };
    helper.start_buffered_motion(&camera, "aac", "wallclock");
    advance(&mut helper);
    helper.success(first);
    advance(&mut helper);
    camera.set_offline(true);
    wait_until(CONTROL_WAIT, || {
        helper.success(status.clone())["recording_active"] == false
    });
    let receipt = helper.success(status.clone());
    assert_eq!(receipt["recording_finalized"], true);
    assert!(receipt["recording_completion"].is_object());
    helper.success(json!({"command":"stop_motion"}));

    // When: Motion and recording reconnect on the same helper and rotate.
    camera.set_offline(false);
    helper.start_buffered_motion(&camera, "aac", "wallclock");
    advance(&mut helper);
    helper.success(recording("next", "next.mp4", true));
    helper.success(recording("rotation", "rotation.mp4", false));

    // Then: Both writer slots are usable and the old receipt can still be read.
    helper.recording_active("next");
    helper.recording_active("rotation");
    assert_eq!(
        helper.success(status)["recording_completion"],
        receipt["recording_completion"]
    );
    assert_eq!(camera.count("PLAY"), 2);
    advance(&mut helper);
    helper.stop_recording("next");
    helper.stop_recording("rotation");
    helper.success(json!({"command":"stop"}));
    helper.wait_exit();
}

#[test]
fn shared_recording_keeps_camera_eof_as_a_failure() {
    // Given: A strict shared recorder receives decodable media from a camera that will close.
    let camera = RtspCamera::start("LATE_CLOSE");
    let directory = tempfile::tempdir().unwrap();
    let clip = directory.path().join("shared.mp4");
    let mut helper = Helper::start(false);
    assert_eq!(helper.start_recording(&camera, "shared", &clip)["ok"], true);

    // When: The camera closes the shared stream before the owner has stopped recording.
    wait_until(Duration::from_secs(6), || {
        let status = helper.request(json!({"command":"recording_status", "recording_id":"shared"}));
        status["recording_active"] == false
    });

    // Then: The shared writer continues to refuse publication after input failure.
    let stopped = helper.request(json!({"command":"stop_recording", "recording_id":"shared"}));
    assert_eq!(stopped["ok"], false);
    assert_eq!(stopped["error_code"], "rtsp_source_failed");
    assert_eq!(stopped["recording_finalized"], false);
    assert!(!clip.exists());
    assert!(partial(&clip).exists());
    helper.success(json!({"command":"stop"}));
    helper.wait_exit();
}

#[test]
fn damaged_idr_or_reset_camera_clock_cannot_publish_a_successful_clip() {
    // Given: A selected input records valid media before the camera damages a keyframe or resets its clock.
    for mode in ["DAMAGED_IDR", "CLOCK_RESET"] {
        let camera = RtspCamera::start(mode);
        let directory = tempfile::tempdir().unwrap();
        let mut helper = Helper::start(false);
        let cases = [
            ("strict", false, directory.path().join("strict.mp4")),
            ("compatible", true, directory.path().join("compatible.mp4")),
        ];
        for (id, repair, clip) in &cases {
            helper.success(json!({ "command": "start_recording", "recording_id": id,
                "rtsp_url": camera.url, "output_path": clip, "audio_mode": "none",
                "repair_small_stream_dts": repair, "connect_timeout_s": 5.0, "io_timeout_s": 5.0 }));
        }

        // When: The damaged stream reaches each recorder after its initial IDR.
        for (id, _, clip) in cases {
            wait_until(Duration::from_secs(5), || {
                let status =
                    helper.request(json!({"command": "recording_status", "recording_id": id}));
                status["ok"] == false && status["recording_active"] == false
            });
            let stopped = helper.request(json!({"command": "stop_recording", "recording_id": id}));

            // Then: Failure is explicit and only the unpublished partial remains.
            assert_eq!(stopped["ok"], false, "{mode} {id}: {stopped}");
            assert_eq!(stopped["recording_active"], false, "{mode} {id}: {stopped}");
            assert_eq!(
                stopped["recording_finalized"], false,
                "{mode} {id}: {stopped}"
            );
            assert!(!clip.exists(), "{mode} {id}");
            assert!(partial(&clip).exists(), "{mode} {id}");
        }
        helper.success(json!({"command": "stop"}));
        helper.wait_exit();
    }
}

#[test]
fn parent_eof_finalizes_owned_recording_and_releases_every_source_and_socket() {
    // Given: Shared motion and recording own one camera and a temporary clip.
    let camera = RtspCamera::start("H264");
    let directory = tempfile::tempdir().unwrap();
    let clip = directory.path().join("eof.mp4");
    let mut helper = Helper::start(false);
    helper.start_motion(&camera, 5.0);
    helper.success(json!({"command": "discard_frame", "wait_timeout_s": 5.0}));
    let started = helper.start_recording(&camera, "eof", &clip);
    assert_eq!(started["ok"], true, "{started}");
    thread::sleep(Duration::from_millis(1200));

    // When: The Python owner's actual control pipe closes.
    helper.stdin.take();
    helper.wait_exit();

    // Then: The complete owned clip publishes and all camera/socket leases close.
    assert!(clip.exists());
    assert!(!partial(&clip).exists());
    assert_decode(&clip, false);
    wait_until(Duration::from_secs(3), || camera.count("DISCONNECTED") == 1);
    assert_eq!(camera.count("PLAY"), 1);
    assert_eq!(camera.count("TEARDOWN"), 1);
    let port = helper.ready["media_port"].as_u64().unwrap();
    assert!(UdpSocket::bind(format!("127.0.0.1:{port}")).is_ok());
}

#[test]
fn isolated_native_preview_detaches_without_disrupting_shared_recording() {
    // Given: One camera connection is recording a clip through the shared helper.
    let camera = RtspCamera::start("H264");
    let directory = tempfile::tempdir().unwrap();
    let clip = directory.path().join("recording.mp4");
    let mut helper = Helper::start(true);
    helper.success(
        json!({"command":"start_recording", "recording_id":"recording", "rtsp_url":camera.url,
        "output_path":clip, "audio_mode":"none", "connect_timeout_s":5.0,"io_timeout_s":5.0}),
    );

    // When: A replacement preview opens an independent connection and then detaches.
    helper.success(json!({"command":"start", "rtsp_url":camera.url,
        "preview_settings":{"video_codec":"h264","audio_enabled":false,"isolated_input":true},
        "connect_timeout_s":5.0,"io_timeout_s":5.0}));
    assert_eq!(camera.count("PLAY"), 2);
    helper.success(json!({"command":"stop_preview"}));
    wait_until(Duration::from_secs(3), || camera.count("DISCONNECTED") == 1);

    // Then: Only preview stopped. The original writer remains active and can publish its clip.
    helper.recording_active("recording");
    helper.stop_recording("recording");
    assert_decode(&clip, false);
    helper.success(json!({"command":"stop"}));
    helper.wait_exit();
}

#[test]
fn native_preview_audio_and_transcoding_share_input_with_recording_and_two_viewers() {
    for video_codec in ["h264", "copy"] {
        // Given: One H.264/AAC camera serves native motion and copied recording.
        let camera = RtspCamera::start("H264_AAC");
        let directory = tempfile::tempdir().unwrap();
        let first_clip = directory.path().join("first.mp4");
        let next_clip = directory.path().join("next.mp4");
        let mut helper = Helper::start(true);
        assert_eq!(helper.ready["native_preview"], true);
        helper.start_motion(&camera, 5.0);
        helper.success(json!({"command": "read_motion", "threshold": 0.1, "wait_timeout_s": 5.0}));
        helper.success(json!({"command":"start_recording", "recording_id":"first", "rtsp_url":camera.url,
            "output_path":first_clip, "audio_mode":"copy", "connect_timeout_s":5.0,"io_timeout_s":5.0}));

        // When: Configured native preview converts audio, with shared two-viewer output.
        helper.success(json!({"command":"start", "rtsp_url":camera.url,
            "preview_settings":{"video_codec":video_codec,"audio_enabled":true},
            "connect_timeout_s":5.0,"io_timeout_s":5.0}));
        let mut first = Viewer::attach(&mut helper, "first-viewer");
        let mut second = Viewer::attach(&mut helper, "second-viewer");
        progress_until(&mut [&mut first, &mut second], |viewers| {
            viewers.iter().all(|v| {
                v.ready()
                    && v.audio_samples.len() >= 3
                    && v.sender_reports.iter().all(Option::is_some)
            })
        });

        // Then: Video and Opus decode, source media clocks align, and no extra PLAY occurs.
        for viewer in [&first, &second] {
            viewer.assert_decodes();
            assert_opus_decodes(viewer);
            let [video_report, audio_report] = viewer.sender_reports.map(Option::unwrap);
            let origin = |report: SenderInfo| {
                report
                    .ntp_time
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_secs_f64()
                    - report.rtp_time.as_seconds()
            };
            let clock_delta = origin(video_report) - origin(audio_report);
            assert!(
                clock_delta.abs() < 0.010,
                "source A/V timeline drifted by {clock_delta}s in {video_codec}; \
                 video SR={video_report:?}; audio SR={audio_report:?}"
            );
        }
        assert_eq!(camera.count("PLAY"), 1);
        helper.success(json!({"command":"start_recording", "recording_id":"next", "rtsp_url":camera.url,
            "output_path":next_clip, "audio_mode":"copy", "connect_timeout_s":5.0,"io_timeout_s":5.0}));
        helper.stop_recording("first");
        helper.recording_active("next");

        // When: Preview and motion stop, then preview restarts on the still-active input.
        helper.success(json!({"command":"stop_preview"}));
        helper.success(json!({"command":"stop_motion"}));
        helper.recording_active("next");
        helper.success(json!({"command":"start", "rtsp_url":camera.url,
            "preview_settings":{"video_codec":video_codec,"audio_enabled":true},
            "connect_timeout_s":5.0,"io_timeout_s":5.0}));
        let mut late = Viewer::attach(&mut helper, "late-viewer");
        progress_until(&mut [&mut late], |viewers| {
            viewers[0].ready() && viewers[0].audio_samples.len() >= 3
        });
        late.assert_decodes();
        assert_opus_decodes(&late);
        helper.success(json!({"command":"stop_preview"}));
        helper.stop_recording("next");

        // Then: Both finalized AAC clips decode and retain original compressed audio.
        for clip in [&first_clip, &next_clip] {
            assert_decode(clip, false);
            let mut input = ffmpeg_next::format::input(clip).unwrap();
            let index = input
                .streams()
                .find(|s| s.parameters().medium() == ffmpeg_next::media::Type::Audio)
                .unwrap()
                .index();
            let source = rtsp_camera::aac_access_units();
            let packets: Vec<_> = input
                .packets()
                .filter(|(s, _)| s.index() == index)
                .map(|(_, p)| p.data().unwrap().to_vec())
                .collect();
            assert!(!packets.is_empty());
            assert!(packets.iter().all(|packet| source.contains(packet)));
        }
        assert_eq!(camera.count("PLAY"), 1);
        helper.success(json!({"command":"stop"}));
        helper.wait_exit();
        assert_eq!(camera.count("TEARDOWN"), 1);
    }
}

#[test]
fn native_audio_enabled_preview_without_camera_audio_still_delivers_video() {
    // Given: The default audio-enabled preview configuration and a video-only camera.
    let camera = RtspCamera::start("H264");
    let mut helper = Helper::start(true);
    // When: The native path discovers no audio stream.
    helper.success(json!({"command":"start", "rtsp_url":camera.url,
        "preview_settings":{"video_codec":"h264","audio_enabled":true},
        "connect_timeout_s":5.0,"io_timeout_s":5.0}));
    let mut viewer = Viewer::attach(&mut helper, "video-only-source");
    progress_until(&mut [&mut viewer], |viewers| viewers[0].ready());
    // Then: Video decodes and no invented/silent audio packets appear.
    viewer.assert_decodes();
    assert!(viewer.audio_samples.is_empty());
    helper.success(json!({"command":"stop_preview"}));
    helper.success(json!({"command":"stop"}));
    helper.wait_exit();
    assert_eq!(camera.count("PLAY"), 1);
    assert_eq!(camera.count("TEARDOWN"), 1);
}
