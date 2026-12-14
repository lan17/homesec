//! Source-owned compressed packet fanout. Decode, disk I/O and WebRTC each
//! consume independent bounded queues; none runs on the camera input thread.
mod pre_roll;

use self::pre_roll::{History, Replay};
use crate::camera_input::{
    CameraInput, Event as CameraEvent, MAX_PROBE_PACKETS, MediaReadEnd, Metadata,
    PREVIEW_STARTUP_TIMEOUT, TrackInfo,
};
use crate::completion::{Completion, Identity};
use crate::decode::{GrayDecoder, GrayFrame};
use crate::inspection_hardware;
use crate::motion::MotionDetector;
use crate::packet::{MAX_PACKET_BYTES, take_length_prefixed, trimmed_annex_b_nals};
use crate::preview::{
    AUDIO_CLOCK, AudioTranscoder, MAX_AUDIO_PACKET_BYTES, VIDEO_CLOCK, VideoTranscoder,
};
use crate::protocol::{
    CaptureTiming, MotionBackend, Operation, PreviewSettings, PreviewVideoCodec,
    RecordingAudioMode, RecordingTimestampMode, Reply, Request,
};
use crate::recording::{
    DtsPolicy, EncodedPacket, Mp4Recorder, StreamConfig, Track, copy_packet_duration,
};
use crate::recording_audio::AudioConverter;
use crate::rtp::{EncodedFrame, Event};
use ffmpeg::Rescale;
use ffmpeg_next as ffmpeg;
use mio::Waker;
use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, SystemTime};

// Allow frame reordering and the 10 fps preparation filter to fill. Start
// counting only at a keyframe and only check while video packets keep arriving.
const HARDWARE_FRAME_TIMEOUT: Duration = Duration::from_secs(1);
const PACKETS: usize = 16;
const MAX_STREAMS: usize = 2;
pub(crate) const RETIREMENT_TIMEOUT: Duration = Duration::from_millis(500);
const MAX_RECORDINGS: usize = 2; // Old and new clip overlap at policy-controlled rotation.
const RECORDING_STARTUP_TIMEOUT: Duration = Duration::from_secs(10);
type Failure = Arc<Mutex<Option<&'static str>>>;
type Result<T> = std::result::Result<T, &'static str>;

fn recording_startup_timeout(connect: Duration, io: Duration) -> Duration {
    (connect + io).max(RECORDING_STARTUP_TIMEOUT)
}

struct Consumer {
    sender: mpsc::SyncSender<Packet>,
    failure: Failure,
    audio: bool,
}

#[derive(Clone)]
struct Packet {
    track: Track,
    packet: Arc<ffmpeg::Packet>,
}

enum Subscription {
    Motion(Option<History>),
    Recording {
        audio: RecordingAudioMode,
        use_pre_roll: bool,
    },
    Preview {
        audio: bool,
    },
}

struct Feed {
    packets: mpsc::Receiver<Packet>,
    hub: Arc<Mutex<Hub>>,
    failure: Failure,
    replay: Replay,
}

impl Consumer {
    fn enqueue(&self, track: Track, packet: Arc<ffmpeg::Packet>) {
        if self.sender.try_send(Packet { track, packet }).is_err() {
            fail(&self.failure, "media_queue_overflow");
        }
    }
}

#[derive(Default)]
struct Hub {
    metadata: Option<Metadata>,
    history: Option<History>,
    recording_input_end: Option<MediaReadEnd>,
    consumers: HashMap<String, Consumer>,
}
impl Hub {
    fn deliver(&mut self, event: CameraEvent) {
        match event {
            CameraEvent::Ready(metadata) => self.metadata = Some(metadata),
            CameraEvent::ReadEnded(end) => {
                self.recording_input_end = Some(end);
                self.history = None;
                // Only recorders drain on disconnect. Tell live consumers why the
                // camera stopped before dropping their senders.
                for id in ["motion", "preview"] {
                    if let Some(consumer) = self.consumers.get(id) {
                        fail(&consumer.failure, end.code());
                    }
                }
                self.consumers.clear();
            }
            CameraEvent::Packet { track, packet } => {
                let history = self
                    .history
                    .as_mut()
                    .filter(|history| history.accepts(track));
                let mut recipients = self
                    .consumers
                    .values()
                    .filter(|consumer| track == Track::Video || consumer.audio);
                let last = recipients.next();
                if last.is_none() && history.is_none() {
                    return;
                }
                // ffmpeg::Packet::clone copies the bytes. Give the final
                // recipient the original Arc so a lone decoder owns it on receipt.
                let packet = Arc::new(packet);
                if let Some(history) = history {
                    history.push(track, &packet, Instant::now());
                }
                for consumer in recipients {
                    consumer.enqueue(track, Arc::clone(&packet));
                }
                if let Some(last) = last {
                    last.enqueue(track, packet);
                }
            }
        }
    }
}
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum InputMode {
    Capture(DtsPolicy),
    Preview,
}

// The first consumer selects the demux clock, even for preview-first startup.
// Key by the writer policy so a later recorder joins the validated input.
impl From<CaptureTiming> for DtsPolicy {
    fn from(timing: CaptureTiming) -> Self {
        match (timing.timestamp_mode, timing.repair_small_stream_dts) {
            (RecordingTimestampMode::Wallclock, _) => Self::Wallclock,
            (RecordingTimestampMode::Stream, true) => Self::CompatibleStream,
            (RecordingTimestampMode::Stream, false) => Self::Strict,
        }
    }
}

#[derive(Clone, PartialEq, Eq, Hash)]
struct InputKey {
    url: String,
    mode: InputMode,
}

// Libavformat can assign one wall-clock tick to several packets in a burst.
// Separate ties before preview and history see them. Preserve actual rewinds
// so the recorder can discard history from the previous timeline.
fn separate_wallclock_ticks(
    packet: &mut ffmpeg::Packet,
    previous: &mut Option<(i64, i64)>,
) -> Result<()> {
    let (Some(dts), Some(pts)) = (packet.dts(), packet.pts()) else {
        return Ok(());
    };
    let mut adjusted = dts;
    if let Some((raw, last)) = *previous
        && raw <= dts
        && dts <= last
    {
        adjusted = last.checked_add(1).ok_or("recording_timestamp_invalid")?;
        packet.set_dts(Some(adjusted));
        packet.set_pts(Some(pts.max(adjusted)));
    }
    *previous = Some((dts, adjusted));
    Ok(())
}

struct Input {
    source: CameraInput,
    hub: Arc<Mutex<Hub>>,
}
struct RetiringInput {
    worker: JoinHandle<()>,
    pending_recording_stop: Option<Reply>,
}
#[derive(Default)]
struct Frames {
    ready: VecDeque<GrayFrame>,
    received: u64,
    backend: MotionBackend,
    waiting_for_software: bool,
}
struct Motion {
    motion_id: Option<String>,
    input: InputKey,
    frames: Arc<Mutex<Frames>>,
    detection: mpsc::SyncSender<DetectionRequest>,
    observations: mpsc::Receiver<DetectionResult>,
    next_read: u64,
    failure: Failure,
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
    notified: u64,
}
struct PendingMotion {
    id: String,
    token: u64,
    deadline: Instant,
    threshold: Option<f64>,
    submitted: bool,
}
struct DetectionRequest {
    id: String,
    token: u64,
    frame: GrayFrame,
    threshold: f64,
}
struct DetectionResult {
    token: u64,
    reply: Reply,
}
#[derive(Clone, Default)]
struct RecordingState {
    started: bool,
    finished: bool,
    finalized: bool,
    completion: Option<Completion>,
}
struct Recording {
    input: InputKey,
    state: Arc<Mutex<RecordingState>>,
    failure: Failure,
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
    start_request: Option<String>,
    stop_request: Option<(String, bool)>,
    deadline: Instant,
}
struct Preview {
    input: InputKey,
    video: mpsc::Receiver<PreviewEvent>,
    audio: mpsc::Receiver<PreviewEvent>,
    pending_video: Option<PreviewEvent>,
    pending_audio: Option<PreviewEvent>,
    audio_turn: bool,
    failure: Failure,
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

/// Native output retains source presentation time across independent encoders.
/// Legacy input paths keep their established arrival-time mapping in the engine.
pub struct PreviewEvent {
    pub event: Event,
    pub wallclock: Option<Instant>,
}

struct PreviewClock {
    source_us: i64,
    wallclock: Instant,
    max_delay: Duration,
}

impl PreviewClock {
    fn new(timestamp: i64, time_base: ffmpeg::Rational, max_delay: Duration) -> Self {
        Self {
            source_us: timestamp.rescale(time_base, ffmpeg::Rational(1, 1_000_000)),
            wallclock: Instant::now(),
            max_delay,
        }
    }

    fn at(&self, timestamp: i64, time_base: ffmpeg::Rational) -> Result<Instant> {
        let source_us = timestamp.rescale(time_base, ffmpeg::Rational(1, 1_000_000));
        let delta = source_us
            .checked_sub(self.source_us)
            .ok_or("media_timestamp_invalid")?;
        let distance = Duration::from_micros(delta.unsigned_abs());
        let wallclock = if delta >= 0 {
            self.wallclock.checked_add(distance)
        } else {
            self.wallclock.checked_sub(distance)
        }
        .ok_or("media_timestamp_invalid")?;
        let now = Instant::now();
        if now
            .duration_since(wallclock)
            .max(wallclock.duration_since(now))
            > self.max_delay
        {
            return Err("media_timestamp_invalid");
        }
        Ok(wallclock)
    }
}

pub struct SharedRuntime {
    inputs: HashMap<InputKey, Input>,
    retiring_inputs: HashMap<String, RetiringInput>,
    motion: Option<Motion>,
    read: Option<PendingMotion>,
    pending_motion_start: Option<(Request, Instant)>,
    recordings: HashMap<String, Recording>,
    completed: VecDeque<(String, RecordingState)>,
    preview: Option<Preview>,
    retired_motion: Option<JoinHandle<()>>,
    retired_preview: Option<JoinHandle<()>>,
    replies: Vec<Reply>,
    waker: Arc<Waker>,
}
impl SharedRuntime {
    pub fn new(waker: Arc<Waker>) -> Self {
        Self {
            inputs: HashMap::new(),
            retiring_inputs: HashMap::new(),
            motion: None,
            read: None,
            pending_motion_start: None,
            recordings: HashMap::new(),
            completed: VecDeque::new(),
            preview: None,
            retired_motion: None,
            retired_preview: None,
            replies: Vec::new(),
            waker,
        }
    }
    fn subscribe(
        &mut self,
        input: &InputKey,
        id: &str,
        connect: Duration,
        io: Duration,
        subscription: Subscription,
    ) -> Result<Feed> {
        let audio = match subscription {
            Subscription::Motion(_) => false,
            Subscription::Recording { audio, .. } => audio != RecordingAudioMode::None,
            Subscription::Preview { audio } => audio,
        };
        if self.retiring_inputs.contains_key(id) {
            return Err("camera_session_budget_exceeded");
        }
        if !self.inputs.contains_key(input) {
            if !self.retiring_inputs.is_empty() {
                return Err("camera_session_budget_exceeded");
            }
            // Only the main recording URL uses a compatibility policy.
            // The default policy can serve distinct main and substream URLs.
            let limit = if input.mode == InputMode::Capture(DtsPolicy::Strict) {
                MAX_STREAMS
            } else {
                1
            };
            if self
                .inputs
                .keys()
                .filter(|key| key.mode == input.mode)
                .count()
                >= limit
            {
                return Err("camera_session_budget_exceeded");
            }
            let hub = Arc::new(Mutex::new(Hub::default()));
            let sink = Arc::clone(&hub);
            let waker = Arc::clone(&self.waker);
            let drain_on_end = matches!(
                input.mode,
                InputMode::Capture(DtsPolicy::CompatibleStream | DtsPolicy::Wallclock)
            );
            let wallclock = input.mode == InputMode::Capture(DtsPolicy::Wallclock);
            let mut last_ticks = [None; 2];
            let deliver = move |mut event| {
                if wallclock && let CameraEvent::Packet { track, packet } = &mut event {
                    separate_wallclock_ticks(packet, &mut last_ticks[*track as usize])?;
                }
                if drain_on_end || !matches!(event, CameraEvent::ReadEnded(_)) {
                    sink.lock()
                        .map_err(|_| "camera_input_failed")?
                        .deliver(event);
                }
                let _ = waker.wake();
                Ok(())
            };
            let source = match input.mode {
                InputMode::Capture(DtsPolicy::CompatibleStream | DtsPolicy::Wallclock) => {
                    CameraInput::start_capture_with_readiness_timeout(
                        input.url.clone(),
                        connect,
                        io,
                        wallclock,
                        recording_startup_timeout(connect, io),
                        deliver,
                    )?
                }
                InputMode::Preview => {
                    CameraInput::start_preview(input.url.clone(), audio, connect, io, deliver)?
                }
                InputMode::Capture(DtsPolicy::Strict) if id == "preview" => {
                    // Capture all tracks with the original clock so later consumers can join.
                    CameraInput::start_capture_with_readiness_timeout(
                        input.url.clone(),
                        connect,
                        io,
                        false,
                        PREVIEW_STARTUP_TIMEOUT,
                        deliver,
                    )?
                }
                InputMode::Capture(DtsPolicy::Strict) => {
                    CameraInput::start(input.url.clone(), false, connect, io, deliver)?
                }
            };
            self.inputs.insert(input.clone(), Input { source, hub });
        }
        let input = self.inputs.get(input).ok_or("camera_input_failed")?;
        if let Some(code) = input.source.failure() {
            return Err(code);
        }
        let mut hub = input.hub.lock().map_err(|_| "camera_input_failed")?;
        if let Some(end) = hub.recording_input_end {
            // The dispatcher can observe the end before CameraInput::failure.
            return Err(end.code());
        }
        // A cold input releases libavformat's discovery packets as a burst.
        // Already-running inputs keep the normal subscriber queue limit.
        let queue_depth =
            if hub.metadata.is_none() || matches!(subscription, Subscription::Recording { .. }) {
                MAX_PROBE_PACKETS + PACKETS
            } else {
                PACKETS
            };
        // Snapshot history and attach the live queue under one lock. No packet can
        // land between the last buffered packet and the first live one.
        let mut replay = Replay::default();
        match subscription {
            Subscription::Motion(history) => hub.history = history,
            Subscription::Recording {
                use_pre_roll: true, ..
            } if let Some(history) = &mut hub.history => {
                replay = history.snapshot(Instant::now());
            }
            _ => {}
        }
        let (sender, receiver) = mpsc::sync_channel(queue_depth);
        let failure = Arc::new(Mutex::new(None));
        hub.consumers.insert(
            id.to_owned(),
            Consumer {
                sender,
                failure: Arc::clone(&failure),
                audio,
            },
        );
        Ok(Feed {
            packets: receiver,
            hub: Arc::clone(&input.hub),
            failure,
            replay,
        })
    }
    fn unsubscribe(&mut self, key: &InputKey, id: &str) {
        let empty = self.inputs.get(key).is_some_and(|input| {
            input.hub.lock().is_ok_and(|mut hub| {
                hub.consumers.remove(id);
                if id == "motion" {
                    hub.history = None;
                }
                hub.consumers.is_empty()
            })
        });
        if empty
            && let Some(mut input) = self.inputs.remove(key)
            && let Some(worker) = input.source.retire()
        {
            // Keep ownership until the RTSP input thread really exits. A consumer
            // may detach from a still-shared input without waiting on other roles.
            self.retiring_inputs.insert(
                id.to_owned(),
                RetiringInput {
                    worker,
                    pending_recording_stop: None,
                },
            );
        }
    }

    fn completed_recording_status(&self, recording_id: &str, reply: &mut Reply) {
        let completed = self.completed.iter().find(|(id, _)| id == recording_id);
        reply.recording_id = Some(recording_id.to_owned());
        let retiring = self.retiring_inputs.contains_key(recording_id);
        // This branch has no live writer, including when spawning one failed after subscription.
        reply.recording_finished = Some(retiring || completed.is_some());
        reply.recording_finalized = Some(completed.is_some_and(|(_, state)| state.finalized));
        reply.recording_completion = completed.and_then(|(_, state)| state.completion.clone());
        reply.recording_active = Some(retiring);
    }

    pub fn handle(&mut self, request: Request) -> Option<Reply> {
        if operation_motion_id(&request.operation).is_some_and(|id| id.is_empty() || id.len() > 128)
        {
            return Some(Reply::error(request.request_id, "invalid_motion_id"));
        }
        if matches!(request.operation, Operation::StartMotion { .. }) {
            reap_worker(&mut self.retired_motion);
            if self.pending_motion_start.is_some() {
                return Some(Reply::error(request.request_id, "motion_already_started"));
            }
            if self.motion.is_none() && self.retired_motion.is_some() {
                // A normal stop needs one receive-loop turn to retire. Queue
                // one bounded successor instead of pinning compatibility on
                // this transient overlap; unrelated control never waits here.
                self.pending_motion_start = Some((request, Instant::now() + RETIREMENT_TIMEOUT));
                return None;
            }
        }
        let id = request.request_id;
        let mut reply = Reply::success(id.clone());
        let result = match request.operation {
            Operation::StartMotion {
                motion_id,
                rtsp_url,
                backend,
                device,
                pre_roll_s,
                audio_mode,
                timing,
                motion_config,
                frame_queue_size,
                connect_timeout_s,
                io_timeout_s,
            } => (|| {
                reap_worker(&mut self.retired_motion);
                if self.motion.is_some() || self.retired_motion.is_some() {
                    return Err("motion_already_started");
                }
                if !(1..=1024).contains(&frame_queue_size) {
                    return Err("invalid_motion_config");
                }
                let connect = timeout(connect_timeout_s)?;
                let io = timeout(io_timeout_s)?;
                let mut detector = motion_config.into_detector()?;
                let input = InputKey {
                    url: rtsp_url,
                    mode: InputMode::Capture(timing.into()),
                };
                // A timely RTSP handshake can precede the first keyframe by a full GOP.
                let readiness = if input.mode == InputMode::Capture(DtsPolicy::Strict) {
                    connect
                } else {
                    recording_startup_timeout(connect, io)
                };
                let history = History::new(pre_roll_s, audio_mode)?;
                let Feed {
                    packets,
                    hub,
                    failure,
                    ..
                } = self.subscribe(&input, "motion", connect, io, Subscription::Motion(history))?;
                let frames = Arc::new(Mutex::new(Frames::default()));
                let (detection, requests) = mpsc::sync_channel(1);
                let (results, observations) = mpsc::sync_channel(1);
                let stop = Arc::new(AtomicBool::new(false));
                let thread_frames = Arc::clone(&frames);
                let thread_stop = Arc::clone(&stop);
                let thread_failure = Arc::clone(&failure);
                let waker = Arc::clone(&self.waker);
                let thread = thread::Builder::new()
                    .name("shared-motion".into())
                    .spawn(move || {
                        let outcome = (|| {
                            let metadata =
                                wait_metadata(&hub, &thread_stop, &thread_failure, readiness)?;
                            let mut decoder = SharedMotionDecoder::new(
                                metadata.video,
                                backend,
                                device.as_deref(),
                            )?;
                            while !thread_stop.load(Ordering::Acquire) {
                                // Gaussian blur and motion comparisons can be
                                // expensive for accepted operator settings. Run
                                // them only here, without a frame-queue lock or
                                // any control/WebRTC event-loop work on this thread.
                                if let Ok(request) = requests.try_recv() {
                                    let result = detect_selected_frame(&mut detector, request);
                                    if thread_stop.load(Ordering::Acquire) {
                                        break;
                                    }
                                    results
                                        .try_send(result)
                                        .map_err(|_| "motion_worker_failed")?;
                                    let _ = waker.wake();
                                }
                                if let Some(code) = failure_code(&thread_failure) {
                                    return Err(code);
                                }
                                let Some(packet) = receive(&packets, &thread_stop)? else {
                                    continue;
                                };
                                if packet.track != Track::Video {
                                    continue;
                                }
                                let previous = decoder.backend;
                                decoder.push(packet.packet, |backend, frame| {
                                    if publish_prepared_frame(
                                        &thread_frames,
                                        frame_queue_size,
                                        backend,
                                        frame,
                                    )
                                    .is_err()
                                    {
                                        fail(&thread_failure, "motion_worker_failed");
                                    }
                                    let _ = waker.wake();
                                })?;
                                if previous != decoder.backend {
                                    // A failure between keyframes may leave the queue empty
                                    // for longer than a normal frame read. Report the switch
                                    // without publishing a synthetic frame or heartbeat.
                                    let mut frames =
                                        thread_frames.lock().map_err(|_| "motion_worker_failed")?;
                                    frames.waiting_for_software =
                                        frames.backend != MotionBackend::Software;
                                }
                            }
                            Ok(())
                        })();
                        if let Err(code) = outcome {
                            fail(&thread_failure, code);
                        }
                        let _ = waker.wake();
                    })
                    .map_err(|_| {
                        self.unsubscribe(&input, "motion");
                        "motion_worker_failed"
                    })?;
                self.motion = Some(Motion {
                    motion_id,
                    input,
                    frames,
                    detection,
                    observations,
                    next_read: 0,
                    failure,
                    stop,
                    thread: Some(thread),
                    notified: 0,
                });
                Ok(())
            })(),
            Operation::ReadMotion {
                motion_id,
                threshold,
                wait_timeout_s,
            } => {
                return self.queue_read(id, motion_id.as_deref(), wait_timeout_s, Some(threshold));
            }
            Operation::DiscardFrame {
                motion_id,
                wait_timeout_s,
            } => {
                return self.queue_read(id, motion_id.as_deref(), wait_timeout_s, None);
            }
            Operation::StopMotion { motion_id } => {
                let owner = self
                    .motion
                    .as_ref()
                    .map(|motion| motion.motion_id.as_deref())
                    .or_else(|| {
                        self.pending_motion_start
                            .as_ref()
                            .map(|(request, _)| operation_motion_id(&request.operation))
                    });
                if motion_id
                    .as_deref()
                    .is_some_and(|id| owner.is_some_and(|owner| owner != Some(id)))
                {
                    Err("motion_generation_mismatch")
                } else {
                    self.stop_motion();
                    if self.retiring_inputs.contains_key("motion") {
                        Err("motion_detach_timeout")
                    } else {
                        Ok(())
                    }
                }
            }
            Operation::StartRecording {
                recording_id,
                completion_camera,
                use_pre_roll,
                rtsp_url,
                output_path,
                audio_mode,
                timing,
                connect_timeout_s,
                io_timeout_s,
            } => {
                let result = self.start_recording(
                    id.clone(),
                    &recording_id,
                    completion_camera,
                    use_pre_roll,
                    rtsp_url,
                    output_path,
                    audio_mode,
                    timing,
                    connect_timeout_s,
                    io_timeout_s,
                );
                if result.is_ok() {
                    return None;
                }
                result
            }
            Operation::StopRecording {
                recording_id,
                report_finalized,
            } => {
                if let Some(recording) = self.recordings.get_mut(&recording_id) {
                    if recording.stop_request.is_some() {
                        Err("recording_stop_pending")
                    } else {
                        recording.stop_request = Some((id, report_finalized));
                        recording.stop.store(true, Ordering::Release);
                        let input = recording.input.clone();
                        self.unsubscribe(&input, &recording_id);
                        return None;
                    }
                } else {
                    self.completed_recording_status(&recording_id, &mut reply);
                    // Legacy callers treat a stop receipt as release of the physical reader,
                    // even when the writer has already left the recordings map.
                    if !report_finalized
                        && let Some(input) = self.retiring_inputs.get_mut(&recording_id)
                    {
                        if input.pending_recording_stop.is_some() {
                            return Some(Reply::error(id, "recording_stop_pending"));
                        }
                        input.pending_recording_stop = Some(reply);
                        return None;
                    }
                    Ok(())
                }
            }
            Operation::RecordingStatus { recording_id } => {
                if let Some(recording) = self.recordings.get(&recording_id) {
                    reply.recording_id = Some(recording_id.clone());
                    let state = recording.state.lock().ok();
                    // A failed/pending writer still owns its output until its
                    // worker finishes. Failure alone never proves it closed.
                    reply.recording_active = state.as_ref().map(|state| {
                        !state.finished || self.retiring_inputs.contains_key(&recording_id)
                    });
                    reply.recording_finished = state.as_ref().map(|s| s.finished);
                    reply.recording_finalized = Some(state.as_ref().is_some_and(|s| s.finalized));
                    reply.recording_completion = state.and_then(|s| s.completion.clone());
                    if let Some(code) = failure_code(&recording.failure) {
                        Err(code)
                    } else {
                        Ok(())
                    }
                } else {
                    self.completed_recording_status(&recording_id, &mut reply);
                    Ok(())
                }
            }
            _ => return Some(Reply::error(id, "invalid_shared_command")),
        };
        if let Err(code) = result {
            reply.ok = false;
            reply.error_code = Some(code);
        }
        Some(reply)
    }
    fn queue_read(
        &mut self,
        id: String,
        motion_id: Option<&str>,
        seconds: f64,
        threshold: Option<f64>,
    ) -> Option<Reply> {
        let code = if !crate::protocol::valid_motion_read(seconds, threshold) {
            Some("invalid_motion_request")
        } else if self.motion.is_none() {
            Some("motion_not_started")
        } else if motion_id.is_some_and(|id| {
            self.motion
                .as_ref()
                .is_some_and(|motion| motion.motion_id.as_deref() != Some(id))
        }) {
            Some("motion_generation_mismatch")
        } else if self.read.is_some() {
            Some("motion_read_busy")
        } else {
            None
        };
        if let Some(code) = code {
            return Some(Reply::error(id, code));
        }
        let motion = self.motion.as_mut().unwrap();
        let Some(token) = motion.next_read.checked_add(1) else {
            return Some(Reply::error(id, "motion_worker_failed"));
        };
        motion.next_read = token;
        self.read = Some(PendingMotion {
            id,
            token,
            deadline: Instant::now() + Duration::from_secs_f64(seconds),
            threshold,
            submitted: false,
        });
        None
    }
    fn poll_motion(&mut self) {
        let Some(motion) = self.motion.as_mut() else {
            return;
        };
        if let Ok(frames) = motion.frames.lock()
            && frames.received != motion.notified
        {
            // One heartbeat covers any prepared-frame burst, without raw media.
            motion.notified = frames.received;
            self.replies.push(Reply {
                event: Some("frame"),
                motion_id: motion.motion_id.clone(),
                motion_backend: Some(frames.backend.name()),
                ..Reply::default()
            });
        }
        let result = motion.observations.try_recv().ok();
        let Some(mut read) = self.read.take() else {
            return;
        };
        if let Some(code) = failure_code(&motion.failure) {
            let mut reply = Reply::error(read.id, code);
            reply.frame_available = Some(false);
            self.replies.push(reply);
            return;
        }
        if let Some(result) = result
            && result.token == read.token
        {
            self.replies.push(result.reply);
            return;
        }
        if !read.submitted {
            let frame = motion
                .frames
                .lock()
                .ok()
                .and_then(|mut frames| frames.ready.pop_front());
            if let Some(frame) = frame {
                if let Some(threshold) = read.threshold {
                    let request = DetectionRequest {
                        id: read.id.clone(),
                        token: read.token,
                        frame,
                        threshold,
                    };
                    if motion.detection.try_send(request).is_err() {
                        self.replies
                            .push(Reply::error(read.id, "motion_worker_failed"));
                        return;
                    }
                    read.submitted = true;
                } else {
                    let mut reply = Reply::success(read.id);
                    reply.frame_available = Some(true);
                    self.replies.push(reply);
                    return;
                }
            } else if Instant::now() >= read.deadline {
                let mut reply = Reply::success(read.id);
                reply.frame_available = Some(false);
                if motion
                    .frames
                    .lock()
                    .is_ok_and(|frames| frames.waiting_for_software)
                {
                    reply.motion_backend = Some(MotionBackend::Software.name());
                }
                self.replies.push(reply);
                return;
            }
        }
        // wait_timeout is the existing prepared-frame wait, not a new OpenCV
        // deadline. Stop and source failure still cancel an in-flight reply.
        self.read = Some(read);
    }
    fn stop_motion(&mut self) {
        if let Some((request, _)) = self.pending_motion_start.take() {
            self.replies
                .push(Reply::error(request.request_id, "motion_stopped"));
        }
        if let Some(read) = self.read.take() {
            self.replies.push(Reply::error(read.id, "motion_stopped"));
        }
        if let Some(mut motion) = self.motion.take() {
            motion.stop.store(true, Ordering::Release);
            self.unsubscribe(&motion.input, "motion");
            self.retired_motion = motion.thread.take();
            reap_worker(&mut self.retired_motion);
        }
    }
    #[allow(clippy::too_many_arguments)]
    fn start_recording(
        &mut self,
        request: String,
        id: &str,
        completion_camera: Option<String>,
        use_pre_roll: bool,
        url: String,
        output: String,
        audio: RecordingAudioMode,
        timing: CaptureTiming,
        connect_s: f64,
        io_s: f64,
    ) -> Result<()> {
        if id.is_empty()
            || id.len() > 128
            || id == "motion"
            || id == "preview"
            || self.recordings.contains_key(id)
            || self.completed.iter().any(|(completed, _)| completed == id)
        {
            return Err("invalid_recording_id");
        }
        if self.recordings.len() >= MAX_RECORDINGS {
            return Err("recording_budget_exceeded");
        }
        let connect = timeout(connect_s)?;
        let io = timeout(io_s)?;
        let path = PathBuf::from(output);
        if !path.is_absolute()
            || path.extension().is_none_or(|e| e != "mp4")
            || path.as_os_str().len() > 4096
        {
            return Err("recording_path_invalid");
        }
        let identity = completion_camera
            .map(|camera| Identity::new(id, &path, camera))
            .transpose()?;
        let dts_policy = DtsPolicy::from(timing);
        let mode = InputMode::Capture(dts_policy);
        let startup_timeout = if mode == InputMode::Capture(DtsPolicy::Strict) {
            connect + io
        } else {
            recording_startup_timeout(connect, io)
        };
        let startup_deadline = Instant::now() + startup_timeout;
        let input = InputKey { url, mode };
        // Libavformat releases its buffered discovery packets as a burst.
        // A recorder preserves those packets without stalling the shared input.
        let Feed {
            packets,
            hub,
            failure,
            replay,
        } = self.subscribe(
            &input,
            id,
            connect,
            io,
            Subscription::Recording {
                audio,
                use_pre_roll,
            },
        )?;
        let state = Arc::new(Mutex::new(RecordingState::default()));
        let stop = Arc::new(AtomicBool::new(false));
        let thread_state = Arc::clone(&state);
        let thread_failure = Arc::clone(&failure);
        let thread_stop = Arc::clone(&stop);
        let waker = Arc::clone(&self.waker);
        let worker = thread::Builder::new()
            .name("shared-recording".into())
            .spawn(move || {
                let outcome = record(
                    packets,
                    replay,
                    hub,
                    &path,
                    identity,
                    audio,
                    dts_policy,
                    startup_deadline,
                    &thread_state,
                    &thread_failure,
                    &thread_stop,
                    &waker,
                );
                if let Err(code) = outcome {
                    fail(&thread_failure, code);
                }
                if let Ok(mut state) = thread_state.lock() {
                    state.finished = true;
                    state.finalized = outcome.is_ok();
                    state.completion = outcome.ok().flatten();
                }
                let _ = waker.wake();
            })
            .map_err(|_| {
                self.unsubscribe(&input, id);
                "recording_worker_failed"
            })?;
        self.recordings.insert(
            id.to_owned(),
            Recording {
                input,
                state,
                failure,
                stop,
                thread: Some(worker),
                start_request: Some(request),
                stop_request: None,
                deadline: startup_deadline,
            },
        );
        Ok(())
    }
    pub fn poll(&mut self) -> Vec<Reply> {
        self.retiring_inputs.retain(|_, input| {
            if !input.worker.is_finished() {
                return true;
            }
            if let Some(mut reply) = input.pending_recording_stop.take() {
                reply.recording_active = Some(false);
                self.replies.push(reply);
            }
            false
        });
        reap_worker(&mut self.retired_motion);
        reap_worker(&mut self.retired_preview);
        if let Some((request, deadline)) = self.pending_motion_start.take() {
            if self.retired_motion.is_none() {
                if let Some(reply) = self.handle(request) {
                    self.replies.push(reply);
                }
            } else if Instant::now() >= deadline {
                self.replies
                    .push(Reply::error(request.request_id, "motion_restart_timeout"));
            } else {
                self.pending_motion_start = Some((request, deadline));
            }
        }
        for input in self.inputs.values() {
            if let Some(code) = input.source.failure()
                && let Ok(mut hub) = input.hub.lock()
            {
                hub.history = None;
                for consumer in hub.consumers.values() {
                    fail(&consumer.failure, code);
                }
            }
        }
        self.poll_motion();
        let mut remove = Vec::new();
        let mut detach = Vec::new();
        for (id, recording) in &mut self.recordings {
            let Ok(state) = recording.state.lock() else {
                continue;
            };
            let failure = failure_code(&recording.failure);
            if recording.start_request.is_some()
                && (state.started || failure.is_some() || Instant::now() >= recording.deadline)
            {
                let request = recording.start_request.take().unwrap();
                let mut reply = match failure
                    .or_else(|| (!state.started).then_some("recording_start_timeout"))
                {
                    Some(code) => {
                        recording.stop.store(true, Ordering::Release);
                        fail(&recording.failure, code);
                        Reply::error(request, code)
                    }
                    None => Reply::success(request),
                };
                reply.recording_id = Some(id.clone());
                reply.recording_active = Some(!state.finished);
                self.replies.push(reply);
                if !state.started || failure.is_some() {
                    detach.push((id.clone(), recording.input.clone()));
                }
            }
            let input_retiring = self.retiring_inputs.contains_key(id);
            let report_finalized = state.finalized
                && recording
                    .stop_request
                    .as_ref()
                    .is_some_and(|(_, early)| *early);
            // Older supervisors expect the stop receipt to confirm both file and input closure.
            if input_retiring && !report_finalized {
                continue;
            }
            if state.finished && recording.stop_request.is_some() {
                let (request, _) = recording.stop_request.take().unwrap();
                let mut reply = if let Some(code) = failure {
                    Reply::error(request, code)
                } else {
                    Reply::success(request)
                };
                reply.recording_id = Some(id.clone());
                reply.recording_active = Some(input_retiring);
                reply.recording_finished = Some(true);
                reply.recording_finalized = Some(state.finalized);
                reply.recording_completion = state.completion.clone();
                self.replies.push(reply);
                remove.push(id.clone());
            } else if state.finished
                && recording.start_request.is_none()
                && (state.finalized || recording.stop.load(Ordering::Acquire))
            {
                // A disconnect can finalize a clip without a stop request.
                // The supervisor reads its receipt via status alone.
                remove.push(id.clone());
            }
        }
        for (id, input) in detach {
            self.unsubscribe(&input, &id);
        }
        for id in remove {
            if let Some(mut recording) = self.recordings.remove(&id) {
                let state = recording
                    .state
                    .lock()
                    .map(|state| state.clone())
                    .unwrap_or_default();
                self.unsubscribe(&recording.input, &id);
                self.completed.push_back((id.clone(), state));
                // A retiring reader still needs its publication receipt. Expire the
                // oldest detached writer when trimming the bounded replay history.
                if self.completed.len() > 32
                    && let Some(expired) = self
                        .completed
                        .iter()
                        .position(|(id, _)| !self.retiring_inputs.contains_key(id))
                {
                    self.completed.remove(expired);
                }
                if let Some(thread) = recording.thread.take()
                    && thread.is_finished()
                {
                    let _ = thread.join();
                }
            }
        }
        std::mem::take(&mut self.replies)
    }
    pub fn start_preview(
        &mut self,
        url: String,
        connect: Duration,
        io: Duration,
        settings: PreviewSettings,
        timing: CaptureTiming,
    ) -> Result<()> {
        reap_worker(&mut self.retired_preview);
        if self.preview.is_some() || self.retired_preview.is_some() {
            return Err("preview_already_started");
        }
        let mode = if settings.isolated_input {
            InputMode::Preview
        } else {
            InputMode::Capture(timing.into())
        };
        let input = InputKey { url, mode };
        let Feed {
            packets,
            hub,
            failure,
            ..
        } = self.subscribe(
            &input,
            "preview",
            connect,
            io,
            Subscription::Preview {
                audio: settings.audio_enabled,
            },
        )?;
        // Preserve independent track queues. Transcoding can produce a
        // discovery burst before the transport paces frames for viewers.
        let (video_sender, video) = mpsc::sync_channel(MAX_PROBE_PACKETS + 8);
        let (audio_sender, audio) = mpsc::sync_channel(MAX_PROBE_PACKETS + 64);
        let stop = Arc::new(AtomicBool::new(false));
        let thread_stop = Arc::clone(&stop);
        let thread_failure = Arc::clone(&failure);
        let waker = Arc::clone(&self.waker);
        let thread = thread::Builder::new()
            .name("shared-preview".into())
            .spawn(move || {
                let outcome = preview(
                    packets,
                    hub,
                    settings,
                    PREVIEW_STARTUP_TIMEOUT,
                    io,
                    &thread_stop,
                    &thread_failure,
                    &video_sender,
                    &audio_sender,
                    &waker,
                );
                if let Err(code) = outcome {
                    fail(&thread_failure, code);
                }
                let _ = waker.wake();
            })
            .map_err(|_| {
                self.unsubscribe(&input, "preview");
                "preview_worker_failed"
            })?;
        self.preview = Some(Preview {
            input,
            video,
            audio,
            pending_video: None,
            pending_audio: None,
            audio_turn: false,
            failure,
            stop,
            thread: Some(thread),
        });
        Ok(())
    }
    pub fn try_recv_preview(&mut self, now: Instant) -> Result<Option<PreviewEvent>> {
        let preview = self.preview.as_mut().ok_or("preview_not_started")?;
        if let Some(code) = failure_code(&preview.failure) {
            return Err(code);
        }
        let tracks = if preview.audio_turn {
            [
                (&preview.audio, &mut preview.pending_audio),
                (&preview.video, &mut preview.pending_video),
            ]
        } else {
            [
                (&preview.video, &mut preview.pending_video),
                (&preview.audio, &mut preview.pending_audio),
            ]
        };
        let mut disconnected = false;
        for (channel, pending) in tracks {
            if pending.is_none() {
                match channel.try_recv() {
                    Ok(event) => *pending = Some(event),
                    Err(mpsc::TryRecvError::Empty) => {}
                    Err(mpsc::TryRecvError::Disconnected) => disconnected = true,
                }
            }
            // str0m derives sender reports from the last submitted RTP/wallclock
            // pair. A future wallclock cannot produce a valid report. Hold one
            // event per track until due, without blocking the other track.
            if pending
                .as_ref()
                .is_some_and(|event| event.wallclock.is_none_or(|deadline| deadline <= now))
            {
                let event = pending.take().unwrap();
                preview.audio_turn = matches!(event.event, Event::Frame(_) | Event::Info { .. });
                return Ok(Some(event));
            }
        }
        if disconnected {
            Err("preview_worker_failed")
        } else {
            Ok(None)
        }
    }
    pub fn preview_deadline(&self) -> Option<Instant> {
        let preview = self.preview.as_ref()?;
        [
            preview.pending_video.as_ref(),
            preview.pending_audio.as_ref(),
        ]
        .into_iter()
        .flatten()
        .filter_map(|event| event.wallclock)
        .min()
    }
    pub fn stop_preview(&mut self) {
        if let Some(mut preview) = self.preview.take() {
            preview.stop.store(true, Ordering::Release);
            self.unsubscribe(&preview.input, "preview");
            self.retired_preview = preview.thread.take();
            reap_worker(&mut self.retired_preview);
        }
    }

    pub fn preview_detached(&self) -> bool {
        self.preview.is_none()
            && self.retired_preview.is_none()
            && !self.retiring_inputs.contains_key("preview")
    }
}
impl Drop for SharedRuntime {
    fn drop(&mut self) {
        self.stop_preview();
        self.stop_motion();
        // EOF/normal shutdown can complete owned clips. A forced process death
        // leaves only .partial files, which the replay scanner cannot ingest.
        for recording in self.recordings.values() {
            recording.stop.store(true, Ordering::Release);
        }
        self.inputs.clear();
        let deadline = Instant::now() + RETIREMENT_TIMEOUT;
        for worker in [&mut self.retired_motion, &mut self.retired_preview] {
            while worker.as_ref().is_some_and(|thread| !thread.is_finished())
                && Instant::now() < deadline
            {
                thread::sleep(Duration::from_millis(5));
            }
            reap_worker(worker);
        }
        for recording in self.recordings.values_mut() {
            if let Some(thread) = recording.thread.take() {
                while !thread.is_finished() && Instant::now() < deadline {
                    thread::sleep(Duration::from_millis(5));
                }
                if thread.is_finished() {
                    let _ = thread.join();
                }
            }
        }
    }
}
fn operation_motion_id(operation: &Operation) -> Option<&str> {
    match operation {
        Operation::StartMotion { motion_id, .. }
        | Operation::ReadMotion { motion_id, .. }
        | Operation::DiscardFrame { motion_id, .. }
        | Operation::StopMotion { motion_id } => motion_id.as_deref(),
        _ => None,
    }
}

/// Own only the motion decoder. Replacing it never detaches the motion
/// subscription, resets compressed history or touches a live recording.
struct SharedMotionDecoder {
    video: TrackInfo,
    decoder: GrayDecoder,
    backend: MotionBackend,
    // None until a keyframe, then the time of that packet or the last output.
    progress: Option<Instant>,
}

impl SharedMotionDecoder {
    fn new(video: TrackInfo, backend: MotionBackend, device: Option<&str>) -> Result<Self> {
        if backend != MotionBackend::Software
            && let Ok(decoder) =
                inspection_hardware::open_motion_decoder(&video.parameters, backend, device)
        {
            return Ok(Self {
                video,
                decoder,
                backend,
                progress: None,
            });
        }
        Ok(Self {
            decoder: GrayDecoder::from_parameters(video.parameters.clone())?,
            video,
            backend: MotionBackend::Software,
            progress: None,
        })
    }

    fn push(
        &mut self,
        packet: Arc<ffmpeg::Packet>,
        mut emit: impl FnMut(MotionBackend, GrayFrame),
    ) -> Result<()> {
        if self.progress.is_none() && !packet.is_key() {
            return Ok(());
        }
        let progress = self.progress.get_or_insert_with(Instant::now);
        let backend = self.backend;
        let retry =
            (backend != MotionBackend::Software && packet.is_key()).then(|| Arc::clone(&packet));
        let mut emitted = false;
        let result = self
            .decoder
            .push_shared_packet(packet, self.video.time_base, |frame| {
                emitted = true;
                emit(backend, frame);
            });
        if backend == MotionBackend::Software {
            return result;
        }
        if emitted {
            *progress = Instant::now();
        }
        if result.is_ok() && progress.elapsed() < HARDWARE_FRAME_TIMEOUT {
            return Ok(());
        }

        // Hardware can accept the device but fail on the camera's actual
        // stream. Retry a failed IDR once if it produced no frames. Otherwise
        // wait for the next IDR rather than decoding dependent pictures.
        self.decoder = GrayDecoder::from_parameters(self.video.parameters.clone())?;
        self.backend = MotionBackend::Software;
        self.progress = None;
        if let Some(keyframe) = retry.filter(|_| !emitted) {
            self.progress = Some(Instant::now());
            self.decoder
                .push_shared_packet(keyframe, self.video.time_base, |frame| {
                    emit(MotionBackend::Software, frame);
                })?;
        }
        Ok(())
    }
}

fn publish_prepared_frame(
    frames: &Mutex<Frames>,
    capacity: usize,
    backend: MotionBackend,
    frame: GrayFrame,
) -> Result<()> {
    let mut frames = frames.lock().map_err(|_| "motion_worker_failed")?;
    if frames.ready.len() == capacity {
        frames.ready.pop_front();
    }
    frames.backend = backend;
    frames.waiting_for_software = false;
    frames.ready.push_back(frame);
    frames.received = frames.received.saturating_add(1);
    Ok(())
}
fn detect_selected_frame(
    detector: &mut MotionDetector,
    request: DetectionRequest,
) -> DetectionResult {
    let mut reply = Reply::success(request.id);
    reply.frame_available = Some(true);
    match detector.detect(
        &request.frame.data,
        request.frame.width,
        request.frame.height,
        Some(request.threshold),
    ) {
        Ok(observation) => reply.observation = Some(observation.into()),
        Err(_) => {
            reply.ok = false;
            reply.error_code = Some("motion_frame_invalid");
        }
    }
    DetectionResult {
        token: request.token,
        reply,
    }
}
// Keep at most one retiring generation of each consumer. Its private frame
// state cannot reach a successor, and a stuck decode cannot block control I/O.
fn reap_worker(worker: &mut Option<JoinHandle<()>>) {
    if worker.as_ref().is_some_and(JoinHandle::is_finished)
        && let Some(thread) = worker.take()
    {
        let _ = thread.join();
    }
}
pub(crate) fn timeout(seconds: f64) -> Result<Duration> {
    if !seconds.is_finite() || seconds <= 0.0 || seconds > 120.0 {
        return Err("invalid_rtsp_timeout");
    }
    let duration = Duration::from_secs_f64(seconds);
    if duration.is_zero() {
        return Err("invalid_rtsp_timeout");
    }
    Ok(duration)
}
fn fail(failure: &Failure, code: &'static str) {
    if let Ok(mut failure) = failure.lock() {
        failure.get_or_insert(code);
    }
}
fn failure_code(failure: &Failure) -> Option<&'static str> {
    failure
        .lock()
        .map_or(Some("media_worker_failed"), |value| *value)
}
fn wait_metadata(
    hub: &Mutex<Hub>,
    stop: &AtomicBool,
    failure: &Failure,
    timeout: Duration,
) -> Result<Metadata> {
    let deadline = Instant::now() + timeout;
    loop {
        if stop.load(Ordering::Acquire) {
            return Err("media_stopped");
        }
        if let Some(code) = failure_code(failure) {
            return Err(code);
        }
        if let Some(metadata) = hub
            .lock()
            .map_err(|_| "camera_input_failed")?
            .metadata
            .as_ref()
        {
            return Ok(metadata.clone());
        }
        if Instant::now() >= deadline {
            return Err("rtsp_timeout");
        }
        thread::sleep(Duration::from_millis(5));
    }
}
fn receive(packets: &mpsc::Receiver<Packet>, stop: &AtomicBool) -> Result<Option<Packet>> {
    match packets.recv_timeout(Duration::from_millis(20)) {
        Ok(packet) => Ok(Some(packet)),
        Err(mpsc::RecvTimeoutError::Timeout) => Ok(None),
        Err(mpsc::RecvTimeoutError::Disconnected) if stop.load(Ordering::Acquire) => Ok(None),
        Err(_) => Err("camera_input_failed"),
    }
}
#[allow(clippy::too_many_arguments)]
fn record(
    packets: mpsc::Receiver<Packet>,
    mut replay: Replay,
    hub: Arc<Mutex<Hub>>,
    path: &Path,
    identity: Option<Identity>,
    audio: RecordingAudioMode,
    dts_policy: DtsPolicy,
    startup_deadline: Instant,
    state: &Mutex<RecordingState>,
    failure: &Failure,
    stop: &AtomicBool,
    waker: &Waker,
) -> Result<Option<Completion>> {
    if path.symlink_metadata().is_ok() {
        return Err("recording_path_invalid");
    }
    let metadata = wait_metadata(
        &hub,
        stop,
        failure,
        startup_deadline.saturating_duration_since(Instant::now()),
    )?;
    let video = StreamConfig::copy(metadata.video.parameters.clone(), metadata.video.time_base)?;
    let mut pending = replay.join(
        &video,
        &metadata,
        &packets,
        startup_deadline,
        failure,
        stop,
        dts_policy,
    )?;
    let historical_start = replay.start();
    let mut history = replay.into_packets();
    let mut converter = None;
    let audio_config = match audio {
        RecordingAudioMode::None => None,
        RecordingAudioMode::Copy => metadata
            .audio
            .as_ref()
            .map(|stream| StreamConfig::copy(stream.parameters.clone(), stream.time_base))
            .transpose()?,
        RecordingAudioMode::Aac => {
            let source = metadata
                .audio
                .as_ref()
                .ok_or("recording_audio_unavailable")?;
            let transcoder = AudioConverter::new(source.parameters.clone(), source.time_base)?;
            let config = StreamConfig::copy(transcoder.parameters(), transcoder.time_base())?;
            converter = Some(transcoder);
            Some(config)
        }
    };
    let partial = PathBuf::from(format!("{}.partial", path.display()));
    let mut writer = Mp4Recorder::create(&partial, video, audio_config)?;
    writer.set_dts_policy(dts_policy);
    let mut converted_audio = false;
    let mut write_audio = |writer: &mut Mp4Recorder, packet| {
        let result = writer.push_packet(Track::Audio, packet)?;
        converted_audio |= result == crate::recording::WriteOutcome::Written;
        Ok(())
    };
    let mut epoch = None;
    let mut audio_started = false;
    let mut count = 0_u64;
    let mut capture_start = None;
    loop {
        if let Some(code) = failure_code(failure) {
            return Err(code);
        }
        if capture_start.is_none() && Instant::now() >= startup_deadline {
            return Err("recording_keyframe_timeout");
        }
        let buffered = history.next();
        let live = buffered.is_none();
        let packet = if let Some(buffered) = buffered {
            buffered
        } else if let Some(packet) = pending.pop_front() {
            packet
        } else if stop.load(Ordering::Acquire) {
            match packets.try_recv() {
                Ok(packet) => packet,
                Err(_) => break,
            }
        } else {
            match receive(&packets, stop) {
                Ok(Some(packet)) => packet,
                Ok(None) => continue,
                Err(_)
                    if hub
                        .lock()
                        .is_ok_and(|hub| hub.recording_input_end.is_some()) =>
                {
                    break;
                }
                Err(code) => return Err(code),
            }
        };
        if packet.track == Track::Audio && audio == RecordingAudioMode::None {
            continue;
        }
        let stream = match packet.track {
            Track::Video => &metadata.video,
            Track::Audio => metadata
                .audio
                .as_ref()
                .ok_or("recording_parameters_invalid")?,
        };
        let pts = packet.packet.pts().ok_or("recording_timestamp_invalid")?;
        let dts = packet.packet.dts().ok_or("recording_timestamp_invalid")?;
        if epoch.is_none() {
            if packet.track != Track::Video || !packet.packet.is_key() {
                continue;
            }
            // One epoch across both track clocks preserves the demuxer's A/V offset.
            epoch = Some((dts, stream.time_base));
        }
        let (epoch_ticks, epoch_time_base) = epoch.unwrap();
        let offset = epoch_ticks.rescale(epoch_time_base, stream.time_base);
        if dts < offset {
            if packet.track == Track::Audio && !audio_started {
                continue; // Initial audio cannot precede the clip's IDR epoch.
            }
            return Err("recording_timestamp_invalid");
        }
        let pts = pts
            .checked_sub(offset)
            .ok_or("recording_timestamp_invalid")?;
        let dts = dts
            .checked_sub(offset)
            .ok_or("recording_timestamp_invalid")?;
        if packet.track == Track::Audio
            && let Some(converter) = &mut converter
        {
            let mut audio = Arc::unwrap_or_clone(packet.packet);
            audio.set_pts(Some(pts));
            audio.set_dts(Some(dts));
            converter.push(&audio, &mut |packet| write_audio(&mut writer, packet))?;
        } else {
            writer.push(EncodedPacket {
                track: packet.track,
                data: packet.packet.data().ok_or("recording_packet_invalid")?,
                pts,
                dts,
                duration: copy_packet_duration(
                    &packet.packet,
                    &stream.parameters,
                    stream.time_base,
                )?,
                keyframe: packet.packet.is_key(),
            })?;
        }
        audio_started |= packet.track == Track::Audio;
        if live && capture_start.is_none() && packet.track == Track::Video {
            // History cannot prove the camera is still delivering video.
            // A live-only rotation still waits for its first validated IDR.
            capture_start =
                Some(historical_start.unwrap_or_else(|| (SystemTime::now(), Instant::now())));
            state.lock().map_err(|_| "recording_worker_failed")?.started = true;
            let _ = waker.wake();
        }
        count += 1;
        if count >= 1_000_000 {
            return Err("recording_packet_budget_exceeded");
        }
    }
    let (start, clock) = capture_start.ok_or("recording_no_keyframe")?;
    let completion = identity
        .map(|id| id.finish(start, clock.elapsed()))
        .transpose()?;
    if let Some(converter) = &mut converter {
        converter.finish(&mut |packet| write_audio(&mut writer, packet))?;
        if !converted_audio {
            return Err("recording_audio_unavailable");
        }
    }
    if let Some(completion) = &completion {
        writer.set_completion(&completion.encode()?)?;
    }
    writer.finish()?;
    if let Some(code) = failure_code(failure) {
        return Err(code);
    }
    publish_recording(&partial, path)?;
    if completion.is_some() {
        sync_publication(path)?;
    }
    Ok(completion)
}

// A sync failure cannot roll back a visible final MP4. A scanner can
// recover it, but the live owner cannot confirm durable publication.
fn sync_publication(path: &Path) -> Result<()> {
    let parent = path.parent().ok_or("recording_path_invalid")?;
    std::fs::File::open(parent)
        .and_then(|directory| directory.sync_all())
        .map_err(|_| "recording_publish_uncertain")
}

fn publish_recording(partial: &Path, path: &Path) -> Result<()> {
    // The temporary and final paths share one directory. Both operations
    // publish atomically and refuse to replace an existing destination.
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    {
        use rustix::fs::{CWD, RenameFlags, renameat_with};
        use rustix::io::Errno;

        match renameat_with(CWD, partial, CWD, path, RenameFlags::NOREPLACE) {
            Ok(()) => return Ok(()),
            // Some kernels and filesystems do not support no-replace rename.
            Err(error)
                if matches!(error, Errno::NOSYS | Errno::INVAL | Errno::NOTSUP)
                    || error == Errno::OPNOTSUPP => {}
            Err(_) => return Err("recording_publish_failed"),
        }
    }

    std::fs::hard_link(partial, path).map_err(|_| "recording_publish_failed")?;
    let _ = std::fs::remove_file(partial);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn preview(
    packets: mpsc::Receiver<Packet>,
    hub: Arc<Mutex<Hub>>,
    settings: PreviewSettings,
    readiness_timeout: Duration,
    io: Duration,
    stop: &AtomicBool,
    failure: &Failure,
    video: &mpsc::SyncSender<PreviewEvent>,
    audio: &mpsc::SyncSender<PreviewEvent>,
    waker: &Waker,
) -> Result<()> {
    let metadata = wait_metadata(&hub, stop, failure, readiness_timeout)?;
    let mut framing = (settings.video_codec == PreviewVideoCodec::Copy)
        .then(|| VideoFraming::new(&metadata.video.parameters))
        .transpose()?;
    let mut encoder = (settings.video_codec == PreviewVideoCodec::H264)
        .then(|| VideoTranscoder::new(metadata.video.parameters.clone(), metadata.video.time_base))
        .transpose()?;
    let mut audio_encoder = if settings.audio_enabled {
        metadata
            .audio
            .as_ref()
            .map(|track| AudioTranscoder::new(track.parameters.clone(), track.time_base))
            .transpose()?
    } else {
        None
    };
    let mut clock = None;
    let mut wait_keyframe = true;
    let mut profile = None;
    let mut previous_video = None;
    let mut previous_audio = None;
    while !stop.load(Ordering::Acquire) {
        if let Some(code) = failure_code(failure) {
            return Err(code);
        }
        let Some(packet) = receive(&packets, stop)? else {
            continue;
        };
        match packet.track {
            Track::Video => {
                let pts = packet.packet.pts().ok_or("media_timestamp_invalid")?;
                let copied = if let Some(framing) = &mut framing {
                    // Even while waiting for an IDR, non-IDR packets may update
                    // cached SPS/PPS used to initialize the next complete frame.
                    let (data, changed) = framing.annex_b(
                        packet.packet.data().ok_or("media_frame_invalid")?,
                        packet.packet.is_key(),
                    )?;
                    wait_keyframe |= changed;
                    if !crate::rtsp::validate_access_unit(&data)? {
                        continue;
                    }
                    Some(data)
                } else {
                    None
                };
                if wait_keyframe && !packet.packet.is_key() {
                    continue;
                }
                wait_keyframe = false;
                let clock = clock
                    .get_or_insert_with(|| PreviewClock::new(pts, metadata.video.time_base, io));
                let frames = if let Some(data) = copied {
                    vec![crate::preview::EncodedVideo {
                        timestamp: pts.rescale(metadata.video.time_base, VIDEO_CLOCK),
                        keyframe: packet.packet.is_key(),
                        data,
                    }]
                } else {
                    encoder
                        .as_mut()
                        .ok_or("preview_encoder_unavailable")?
                        .push(Arc::unwrap_or_clone(packet.packet))?
                };
                // A frozen source can keep sending pictures with the same PTS
                // without producing output. Apply the same playback deadline.
                if frames.is_empty() {
                    clock.at(pts, metadata.video.time_base)?;
                }
                for frame in frames {
                    if previous_video.is_some_and(|previous| frame.timestamp <= previous) {
                        return Err("unsupported_frame_reordering");
                    }
                    previous_video = Some(frame.timestamp);
                    if frame.keyframe {
                        let (sps, pps) = parameter_sets(trimmed_annex_b_nals(&frame.data))
                            .ok_or("media_frame_invalid")?;
                        let parameters = retina::codec::h264::parameters_from_sps_and_pps(
                            sps,
                            pps,
                            retina::codec::h26x::Framing::AnnexB,
                        )
                        .map_err(|_| "unsupported_codec")?;
                        let next = crate::rtsp::profile_level_id(&parameters)?;
                        if profile.is_some_and(|old| old != next) {
                            return Err("unsupported_codec_change");
                        }
                        if profile.is_none() {
                            video
                                .try_send(PreviewEvent {
                                    event: Event::Info {
                                        profile_level_id: next,
                                    },
                                    wallclock: None,
                                })
                                .map_err(|_| "media_queue_overflow")?;
                            profile = Some(next);
                        }
                    }
                    if profile.is_none() {
                        return Err("media_frame_invalid");
                    }
                    let wallclock = clock.at(frame.timestamp, VIDEO_CLOCK)?;
                    video
                        .try_send(PreviewEvent {
                            event: Event::Frame(EncodedFrame {
                                timestamp: frame.timestamp as u32,
                                keyframe: frame.keyframe,
                                data: frame.data,
                            }),
                            wallclock: Some(wallclock),
                        })
                        .map_err(|_| "media_queue_overflow")?;
                    let _ = waker.wake();
                }
            }
            Track::Audio => {
                let (Some(encoder), Some(clock), Some(track)) =
                    (&mut audio_encoder, &clock, &metadata.audio)
                else {
                    continue;
                };
                let pts = packet.packet.pts();
                let encoded = encoder.push(Arc::unwrap_or_clone(packet.packet))?;
                if encoded.is_empty() {
                    let pts = pts.ok_or("preview_timestamp_invalid")?;
                    clock.at(pts, track.time_base)?;
                }
                for packet in encoded {
                    if packet.data.is_empty()
                        || packet.data.len() > MAX_AUDIO_PACKET_BYTES
                        || previous_audio.is_some_and(|previous| packet.timestamp <= previous)
                    {
                        return Err("media_audio_invalid");
                    }
                    previous_audio = Some(packet.timestamp);
                    let wallclock = clock.at(packet.timestamp, AUDIO_CLOCK)?;
                    audio
                        .try_send(PreviewEvent {
                            event: Event::Audio {
                                timestamp: packet.timestamp as u32,
                                data: packet.data,
                            },
                            wallclock: Some(wallclock),
                        })
                        .map_err(|_| "media_queue_overflow")?;
                    let _ = waker.wake();
                }
            }
        }
    }
    Ok(())
}

struct VideoFraming {
    prefix: Vec<u8>,
    sps: Vec<u8>,
    pps: Vec<u8>,
    length_size: Option<usize>,
    profile: u32,
}
impl VideoFraming {
    fn new(parameters: &ffmpeg::codec::Parameters) -> Result<Self> {
        if parameters.id() != ffmpeg::codec::Id::H264 {
            return Err("unsupported_codec");
        }
        // SAFETY: Parameters owns bounded extradata for this borrow. The demux
        // boundary and recording validator check its allocation and codec.
        let raw = unsafe { &*parameters.as_ptr() };
        if raw.extradata.is_null() || !(1..=65536).contains(&raw.extradata_size) {
            return Err("unsupported_codec");
        }
        let extra =
            unsafe { std::slice::from_raw_parts(raw.extradata, raw.extradata_size as usize) };
        let (sets, length_size) = if extra.first() == Some(&1) {
            if extra.len() < 7 {
                return Err("unsupported_codec");
            }
            let length = usize::from((extra[4] & 3) + 1);
            let mut rest = &extra[6..];
            let mut nals = Vec::new();
            for _ in 0..(extra[5] & 31) {
                nals.push(avcc_parameter(&mut rest)?);
            }
            let (&pps, mut rest) = rest.split_first().ok_or("unsupported_codec")?;
            for _ in 0..pps {
                nals.push(avcc_parameter(&mut rest)?);
            }
            (parameter_sets(nals), Some(length))
        } else {
            (parameter_sets(trimmed_annex_b_nals(extra)), None)
        };
        let (sps, pps) = sets.ok_or("unsupported_codec")?;
        let parameters = retina::codec::h264::parameters_from_sps_and_pps(
            sps,
            pps,
            retina::codec::h26x::Framing::AnnexB,
        )
        .map_err(|_| "unsupported_codec")?;
        let profile = crate::rtsp::profile_level_id(&parameters)?;
        let mut prefix = Vec::with_capacity(sps.len() + pps.len() + 8);
        crate::rtp::append_parameter_sets(&mut prefix, sps, pps);
        Ok(Self {
            prefix,
            sps: sps.to_vec(),
            pps: pps.to_vec(),
            length_size,
            profile,
        })
    }
    fn annex_b(&mut self, bytes: &[u8], keyframe: bool) -> Result<(Arc<[u8]>, bool)> {
        if bytes.len() > MAX_PACKET_BYTES {
            return Err("media_frame_invalid");
        }
        // Interframes from an Annex B source can go directly to the shared
        // output buffer. AVCC needs start codes in place of its lengths.
        let mut converted;
        let data = if let Some(length) = self.length_size {
            converted = Vec::with_capacity(bytes.len());
            let mut rest = bytes;
            while !rest.is_empty() {
                let nal = take_length_prefixed(&mut rest, length).ok_or("media_frame_invalid")?;
                if nal.len() > MAX_PACKET_BYTES.saturating_sub(converted.len() + 4) {
                    return Err("media_frame_invalid");
                }
                converted.extend_from_slice(&[0, 0, 0, 1]);
                converted.extend_from_slice(nal);
            }
            converted.as_slice()
        } else {
            bytes
        };
        // Match the standalone source's eligibility checks before forwarding
        // any in-band parameters under the previously negotiated profile.
        let mut sps = self.sps.as_slice();
        let mut pps = self.pps.as_slice();
        for nal in trimmed_annex_b_nals(data) {
            match nal.first().map(|byte| byte & 31) {
                Some(7) => sps = nal,
                Some(8) => pps = nal,
                _ => {}
            }
        }
        let changed = sps != self.sps || pps != self.pps;
        if changed {
            let parameters = retina::codec::h264::parameters_from_sps_and_pps(
                sps,
                pps,
                retina::codec::h26x::Framing::AnnexB,
            )
            .map_err(|_| "unsupported_codec")?;
            if crate::rtsp::profile_level_id(&parameters)? != self.profile {
                return Err("codec_parameters_changed");
            }
            self.sps = sps.to_vec();
            self.pps = pps.to_vec();
            self.prefix.clear();
            crate::rtp::append_parameter_sets(&mut self.prefix, &self.sps, &self.pps);
        }
        let output = if keyframe {
            if data.len() + self.prefix.len() > MAX_PACKET_BYTES {
                return Err("media_frame_invalid");
            }
            [self.prefix.as_slice(), data].concat().into()
        } else {
            Arc::from(data)
        };
        Ok((output, changed))
    }
}
fn avcc_parameter<'a>(data: &mut &'a [u8]) -> Result<&'a [u8]> {
    take_length_prefixed(data, 2)
        .filter(|nal| nal.len() <= crate::rtp::MAX_PARAMETER_BYTES)
        .ok_or("unsupported_codec")
}

/// Pick the first SPS and PPS for decoder initialization. During playback
/// VideoFraming instead applies all in-band changes in packet order.
fn parameter_sets<'a>(nals: impl IntoIterator<Item = &'a [u8]>) -> Option<(&'a [u8], &'a [u8])> {
    let mut sps = None;
    let mut pps = None;
    for nal in nals {
        match nal.first().map(|byte| byte & 31) {
            Some(7) if sps.is_none() => sps = Some(nal),
            Some(8) if pps.is_none() => pps = Some(nal),
            _ => continue,
        }
        if sps.is_some() && pps.is_some() {
            break;
        }
    }
    sps.zip(pps)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::motion::MotionConfig;

    #[test]
    fn wallclock_bursts_keep_decode_order_without_masking_a_clock_reset() {
        // Given: Several packets in one tick, then a clock reset.
        let mut previous = None;
        let mut times = Vec::new();

        // When: Shared input timestamps are prepared for all consumers.
        for tick in [100, 100, 100, 101, 150, 90, 90] {
            let mut packet = ffmpeg::Packet::empty();
            packet.set_dts(Some(tick));
            packet.set_pts(Some(tick));
            separate_wallclock_ticks(&mut packet, &mut previous).unwrap();
            assert_eq!(packet.pts(), packet.dts());
            times.push(packet.dts().unwrap());
        }

        // Then: Only ties and their immediate overlap move forward.
        assert_eq!(times, [100, 101, 102, 103, 150, 90, 91]);
    }

    #[test]
    fn publishing_moves_the_completed_recording_to_its_final_name() {
        // Given: The writer has closed a complete clip under its partial name.
        let directory = tempfile::tempdir().unwrap();
        let partial = directory.path().join("clip.mp4.partial");
        let output = directory.path().join("clip.mp4");
        std::fs::write(&partial, b"complete clip").unwrap();

        // When: The worker publishes the clip.
        publish_recording(&partial, &output).unwrap();

        // Then: The completed bytes exist under the final name only.
        assert_eq!(std::fs::read(output).unwrap(), b"complete clip");
        assert!(!partial.exists());
    }

    #[cfg(unix)]
    #[test]
    fn publication_preserves_a_dangling_symlink_at_the_final_name() {
        // Given: The final name has been claimed by a dangling symlink.
        let directory = tempfile::tempdir().unwrap();
        let partial = directory.path().join("clip.mp4.partial");
        let output = directory.path().join("clip.mp4");
        let other = directory.path().join("other.mp4");
        std::fs::write(&partial, b"complete clip").unwrap();
        std::os::unix::fs::symlink(&other, &output).unwrap();

        // When: The worker tries to publish the clip.
        let result = publish_recording(&partial, &output);

        // Then: Neither the symlink nor the unpublished recording was replaced.
        assert_eq!(result, Err("recording_publish_failed"));
        assert_eq!(std::fs::read_link(output).unwrap(), other);
        assert_eq!(std::fs::read(partial).unwrap(), b"complete clip");
        assert!(!other.exists());
    }

    #[test]
    fn unavailable_directory_after_publication_leaves_visible_file_for_recovery() {
        // Given: The MP4 was atomically published, then the directory became inaccessible.
        let directory = tempfile::tempdir().unwrap();
        let parent = directory.path().join("recordings");
        let moved = directory.path().join("moved");
        std::fs::create_dir(&parent).unwrap();
        let partial = parent.join("clip.mp4.partial");
        let output = parent.join("clip.mp4");
        std::fs::write(&partial, b"complete clip").unwrap();
        publish_recording(&partial, &output).unwrap();
        std::fs::rename(&parent, &moved).unwrap();

        // When: The native worker attempts to confirm publication durability.
        let result = sync_publication(&output);

        // Then: It cannot acknowledge success or remove the surviving final file.
        assert_eq!(result, Err("recording_publish_uncertain"));
        assert_eq!(
            std::fs::read(moved.join("clip.mp4")).unwrap(),
            b"complete clip"
        );
    }

    fn attach(hub: &mut Hub, id: &str, audio: bool) -> (mpsc::Receiver<Packet>, Failure) {
        let (sender, receiver) = mpsc::sync_channel(1);
        let failure = Arc::new(Mutex::new(None));
        hub.consumers.insert(
            id.into(),
            Consumer {
                sender,
                failure: Arc::clone(&failure),
                audio,
            },
        );
        (receiver, failure)
    }

    #[test]
    fn subscribers_share_compressed_video_but_can_adjust_clocks_independently() {
        // Given: Two consumers with different destination clocks.
        let mut hub = Hub::default();
        let (motion, _) = attach(&mut hub, "motion", false);
        let (preview, _) = attach(&mut hub, "preview", false);
        let mut packet = ffmpeg::Packet::copy(&[1, 2, 3]);
        let payload = packet.data().unwrap().as_ptr();
        packet.set_pts(Some(90_000));

        // When: The camera delivers a packet and one subscriber retimes it.
        hub.deliver(CameraEvent::Packet {
            track: Track::Video,
            packet,
        });
        let motion = motion.try_recv().unwrap().packet;
        let preview = preview.try_recv().unwrap().packet;
        assert_eq!(motion.data().unwrap().as_ptr(), payload);
        assert_eq!(preview.data().unwrap().as_ptr(), payload);
        let mut motion = Arc::unwrap_or_clone(motion);
        motion.set_pts(Some(1_000));

        // Then: The last consumer retains the original bytes and source timestamp.
        let preview = Arc::unwrap_or_clone(preview);
        assert_eq!(preview.data().unwrap().as_ptr(), payload);
        assert_eq!(motion.data(), preview.data());
        assert_eq!(motion.pts(), Some(1_000));
        assert_eq!(preview.pts(), Some(90_000));
    }

    #[test]
    fn undrained_preview_and_motion_cannot_interrupt_recording_delivery() {
        // Given: One camera dispatcher with idle preview/motion and an active recorder.
        let mut hub = Hub::default();
        let (_preview, preview_failure) = attach(&mut hub, "preview", false);
        let (_motion, motion_failure) = attach(&mut hub, "motion", false);
        let (recording, recording_failure) = attach(&mut hub, "clip", true);
        // When: The camera continues while only recording consumes its queue.
        for index in 0..10_u8 {
            hub.deliver(CameraEvent::Packet {
                track: Track::Video,
                packet: ffmpeg::Packet::copy(&[index]),
            });
            assert_eq!(
                recording.try_recv().unwrap().packet.data(),
                Some([index].as_slice())
            );
        }
        // Then: Compressed recording packets remain intact; each slow consumer fails independently.
        assert_eq!(failure_code(&preview_failure), Some("media_queue_overflow"));
        assert_eq!(failure_code(&motion_failure), Some("media_queue_overflow"));
        assert_eq!(failure_code(&recording_failure), None);
    }

    #[test]
    fn audio_packets_only_use_the_selected_recording_budget() {
        // Given: Only motion is listening when the first audio packet arrives.
        let mut hub = Hub::default();
        let (video, video_failure) = attach(&mut hub, "motion", false);
        hub.deliver(CameraEvent::Packet {
            track: Track::Audio,
            packet: ffmpeg::Packet::copy(&[0]),
        });
        // When: A recorder joins before an audio burst and the next video packet.
        let (recording, recording_failure) = attach(&mut hub, "clip", true);
        for _ in 0..10 {
            hub.deliver(CameraEvent::Packet {
                track: Track::Audio,
                packet: ffmpeg::Packet::copy(&[1]),
            });
            assert_eq!(recording.try_recv().unwrap().track, Track::Audio);
        }
        hub.deliver(CameraEvent::Packet {
            track: Track::Video,
            packet: ffmpeg::Packet::copy(&[2]),
        });
        // Then: Irrelevant audio cannot fill the video consumer or stop recording.
        assert_eq!(video.try_recv().unwrap().track, Track::Video);
        assert_eq!(failure_code(&video_failure), None);
        assert_eq!(failure_code(&recording_failure), None);
    }

    fn runtime() -> (mio::Poll, SharedRuntime) {
        let poll = mio::Poll::new().unwrap();
        let waker = Arc::new(Waker::new(poll.registry(), mio::Token(0)).unwrap());
        let runtime = SharedRuntime::new(waker);
        (poll, runtime)
    }

    #[test]
    fn live_keyframe_after_a_clock_jump_starts_without_incompatible_history() {
        // Given: A clock goes backwards, repeats a timestamp or jumps forward two minutes.
        // When: The live IDR arrives first, followed by audio.
        // Then: Either clock discontinuity allows a fresh start on the same input.
        assert_fresh_recording(2, None, 1);
        assert_fresh_recording(0, Some(1), 1);
        assert_fresh_recording(0, None, 120);
        assert_fresh_recording(119, Some(0), 120);
    }

    fn assert_fresh_recording(old_video_s: i64, old_audio_s: Option<i64>, live_s: i64) {
        let fixture = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/recording/h264-aac-bframes.mp4");
        let mut input = ffmpeg::format::input(&fixture).unwrap();
        let (stream, mut key) = input
            .packets()
            .find(|(s, p)| s.parameters().id() == ffmpeg::codec::Id::H264 && p.is_key())
            .unwrap();
        let video = crate::camera_input::TrackInfo {
            parameters: stream.parameters().clone(),
            time_base: stream.time_base(),
        };
        let (stream, mut audio) = input
            .packets()
            .find(|(s, _)| s.parameters().id() == ffmpeg::codec::Id::AAC)
            .unwrap();
        let one_second = ffmpeg::Rational(1, 1);
        let old_video = old_video_s.rescale(one_second, video.time_base);
        let video_start = live_s.rescale(one_second, video.time_base);
        let audio_start = live_s.rescale(one_second, stream.time_base());
        let mut hub = Hub::default();
        hub.deliver(CameraEvent::Ready(Metadata {
            video,
            audio: Some(crate::camera_input::TrackInfo {
                parameters: stream.parameters().clone(),
                time_base: stream.time_base(),
            }),
        }));
        hub.history = History::new(5.0, Some(RecordingAudioMode::Copy)).unwrap();
        key.set_dts(Some(old_video));
        key.set_pts(Some(old_video));
        hub.deliver(CameraEvent::Packet {
            track: Track::Video,
            packet: key.clone(),
        });
        if let Some(seconds) = old_audio_s {
            let old_audio = seconds.rescale(one_second, stream.time_base());
            audio.set_pts(Some(old_audio));
            audio.set_dts(Some(old_audio));
            hub.deliver(CameraEvent::Packet {
                track: Track::Audio,
                packet: audio.clone(),
            });
        }
        audio.set_pts(Some(audio_start));
        audio.set_dts(Some(audio_start));
        let replay = hub.history.as_mut().unwrap().snapshot(Instant::now());
        assert!(replay.start().is_some());
        let (sender, packets) = mpsc::sync_channel(2);
        let failure = Failure::default();
        hub.consumers.insert(
            "clip".to_owned(),
            Consumer {
                sender,
                failure: Arc::clone(&failure),
                audio: true,
            },
        );
        let (_poll, runtime) = runtime();
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("clip.mp4");

        key.set_dts(Some(video_start));
        key.set_pts(Some(video_start));
        hub.deliver(CameraEvent::Packet {
            track: Track::Video,
            packet: key,
        });
        hub.deliver(CameraEvent::Packet {
            track: Track::Audio,
            packet: audio,
        });
        hub.deliver(CameraEvent::ReadEnded(MediaReadEnd::Eof));
        let outcome = record(
            packets,
            replay,
            Arc::new(Mutex::new(hub)),
            &path,
            None,
            RecordingAudioMode::Copy,
            DtsPolicy::Strict,
            Instant::now() + Duration::from_secs(2),
            &Mutex::new(RecordingState::default()),
            &failure,
            &AtomicBool::new(false),
            &runtime.waker,
        );

        outcome.unwrap();
        let mut clip = ffmpeg::format::input(&path).unwrap();
        assert!(
            (1..1_000_000).contains(&clip.duration()),
            "MP4 duration {} us",
            clip.duration()
        );
        assert_eq!(clip.packets().count(), 2);
    }

    fn hold_retiring_input(runtime: &mut SharedRuntime, id: &str) -> mpsc::Sender<()> {
        let (release, wait) = mpsc::channel();
        runtime.retiring_inputs.insert(
            id.to_owned(),
            RetiringInput {
                worker: thread::spawn(move || {
                    let _ = wait.recv();
                }),
                pending_recording_stop: None,
            },
        );
        release
    }

    #[test]
    fn last_input_must_close_before_preview_detaches_and_a_successor_connects() {
        // Given: The preview's decoder has exited, but its last RTSP reader is still closing.
        let (_poll, mut runtime) = runtime();
        let release = hold_retiring_input(&mut runtime, "preview");

        // When: A successor asks for a new camera connection before the old reader is gone.
        let start = start_motion_request("motion", "next", "rtsp://camera/main");
        let reply = runtime.handle(start).unwrap();

        // Then: Capacity and the stop acknowledgment are withheld until the reader exits.
        assert_eq!(reply.error_code, Some("camera_session_budget_exceeded"));
        assert!(!runtime.preview_detached());
        release.send(()).unwrap();
        let deadline = Instant::now() + Duration::from_secs(2);
        while !runtime.preview_detached() {
            assert!(Instant::now() < deadline);
            runtime.poll();
            thread::yield_now();
        }
    }

    #[test]
    fn preview_initialization_uses_first_parameter_sets_without_padding() {
        // Given: PPS before SPS, a duplicate PPS, and both kinds of start code.
        let bytes = [
            0, 0, 1, 0x68, 2, 0, 0, 0, 0, 1, 0x68, 3, 0, 0, 1, 0x67, 1, 0,
        ];
        // When: Preview initializes from the packet's parameter sets.
        let (sps, pps) = parameter_sets(trimmed_annex_b_nals(&bytes)).unwrap();
        // Then: Startup uses the first set of each type, with trailing zeroes removed.
        assert_eq!(sps, [0x67, 1]);
        assert_eq!(pps, [0x68, 2]);
    }

    #[test]
    fn preview_caps_the_converted_frame_including_start_codes_and_keyframe_prefix() {
        // Given: Each four-byte AVCC length will become a four-byte Annex B start code.
        let mut framing = VideoFraming {
            prefix: vec![0, 0, 0, 1, 0x67, 0, 0, 0, 1, 0x68],
            sps: vec![0x67],
            pps: vec![0x68],
            length_size: Some(4),
            profile: 0,
        };
        let mut bytes = vec![0x61; MAX_PACKET_BYTES];
        let size = (bytes.len() - 4) as u32;
        bytes[..4].copy_from_slice(&size.to_be_bytes());
        // When: Either keyframe parameters or a wider start code would exceed the cap.
        let (frame, _) = framing.annex_b(&bytes, false).unwrap();
        let oversized = framing.annex_b(&bytes, true);
        framing.length_size = Some(3);
        bytes[..3].copy_from_slice(&(size + 1).to_be_bytes()[1..]);
        let expanded = framing.annex_b(&bytes, false);
        // Then: Only the budgeted frame can leave the converter.
        assert_eq!(frame.len(), MAX_PACKET_BYTES);
        assert_eq!(&frame[..5], &[0, 0, 0, 1, 0x61]);
        assert_eq!(oversized, Err("media_frame_invalid"));
        assert_eq!(expanded, Err("media_frame_invalid"));
    }

    #[test]
    fn copy_preview_retains_parameter_updates_before_startup_and_recovery_idr() {
        // Given: A real H.264 camera advertises an old PPS or updates it before a new IDR.
        ffmpeg::init().unwrap();
        let fixture =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/baseline-160x120.h264");
        let mut input = ffmpeg::format::input(&fixture).unwrap();
        let parameters = input.streams().next().unwrap().parameters();
        let keyframe = input
            .packets()
            .find(|(_, packet)| packet.is_key())
            .unwrap()
            .1;
        let nals = trimmed_annex_b_nals(keyframe.data().unwrap()).collect::<Vec<_>>();
        let pps = nals.iter().find(|nal| nal[0] & 31 == 8).unwrap();
        assert_eq!(*pps, &[0x68, 0xce, 0x0f, 0xc8]);
        let stale_pps = [0x68, 0xce, 0x0b, 0xc8];
        let mut idr = Vec::new();
        for nal in nals.iter().filter(|nal| nal[0] & 31 == 5) {
            idr.extend_from_slice(&[0, 0, 0, 1]);
            idr.extend_from_slice(nal);
        }
        assert!(!idr.is_empty());

        for recovering in [false, true] {
            let (_poll, runtime) = runtime();
            let mut parameters = parameters.clone();
            if !recovering {
                // SAFETY: This cloned parameter object owns its extradata. Only
                // replace the same-length PPS bytes; no pointer escapes the borrow.
                unsafe {
                    let raw = &mut *parameters.as_mut_ptr();
                    let extra =
                        std::slice::from_raw_parts_mut(raw.extradata, raw.extradata_size as usize);
                    let offset = extra
                        .windows(pps.len())
                        .position(|bytes| bytes == *pps)
                        .unwrap();
                    extra[offset..offset + pps.len()].copy_from_slice(&stale_pps);
                }
            }
            let hub = Arc::new(Mutex::new(Hub {
                metadata: Some(Metadata {
                    video: crate::camera_input::TrackInfo {
                        parameters,
                        time_base: ffmpeg::Rational(1, 90_000),
                    },
                    audio: None,
                }),
                ..Hub::default()
            }));
            let (sender, packets) = mpsc::sync_channel(PACKETS);
            let send = |bytes: &[u8], timestamp, keyframe| {
                let mut packet = ffmpeg::Packet::copy(bytes);
                packet.set_pts(Some(timestamp));
                packet.set_dts(Some(timestamp));
                if keyframe {
                    packet.set_flags(ffmpeg::codec::packet::Flags::KEY);
                }
                sender
                    .send(Packet {
                        track: Track::Video,
                        packet: Arc::new(packet),
                    })
                    .unwrap();
            };
            if recovering {
                send(&idr, 90_000, true);
                let mut changed = vec![0, 0, 0, 1];
                changed.extend_from_slice(&stale_pps);
                send(&changed, 93_000, false);
                // A parameter-only update must enter recovery before the next
                // dependent picture, even when preview was already running.
                send(&[0, 0, 0, 1, 0x61, 0xe0], 94_500, false);
            }
            let mut updated = vec![0, 0, 0, 1];
            updated.extend_from_slice(pps);
            send(&updated, 96_000, false);
            send(&idr, 99_000, true);
            let (video_sender, video) = mpsc::sync_channel(8);
            let (audio_sender, _audio) = mpsc::sync_channel(64);
            let stop = Arc::new(AtomicBool::new(false));
            let worker_stop = Arc::clone(&stop);
            let failure = Arc::new(Mutex::new(None));
            let worker = thread::spawn(move || {
                preview(
                    packets,
                    hub,
                    PreviewSettings::default(),
                    Duration::from_secs(1),
                    Duration::from_secs(5),
                    &worker_stop,
                    &failure,
                    &video_sender,
                    &audio_sender,
                    &runtime.waker,
                )
            });

            // When: Copy preview waits for a complete IDR while parameter-only packets arrive.
            let expected_frames = if recovering { 2 } else { 1 };
            let mut frames = Vec::new();
            while frames.len() < expected_frames {
                let event = video.recv_timeout(Duration::from_secs(2)).unwrap();
                if let Event::Frame(frame) = event.event {
                    frames.push(frame);
                }
            }
            stop.store(true, Ordering::Release);
            worker.join().unwrap().unwrap();

            // Then: Dependent pictures stay suppressed until the accepted IDR
            // initializes browsers with the most recent in-band PPS.
            let last = frames.last().unwrap();
            let delivered_pps = trimmed_annex_b_nals(&last.data)
                .find(|nal| nal[0] & 31 == 8)
                .unwrap();
            assert_eq!(last.timestamp, 99_000);
            assert!(last.keyframe);
            assert_eq!(delivered_pps, *pps);
        }
    }

    fn test_motion(
        runtime: &mut SharedRuntime,
        motion_id: Option<&str>,
        block: Option<(mpsc::SyncSender<()>, mpsc::Receiver<()>)>,
    ) -> (Arc<Mutex<Frames>>, mpsc::Receiver<()>) {
        let frames = Arc::new(Mutex::new(Frames::default()));
        let (detection, requests) = mpsc::sync_channel(1);
        let (results, observations) = mpsc::sync_channel(1);
        let (finished, completion) = mpsc::sync_channel(1);
        let stop = Arc::new(AtomicBool::new(false));
        let worker_stop = Arc::clone(&stop);
        let waker = Arc::clone(&runtime.waker);
        let thread = thread::spawn(move || {
            let mut block = block;
            let mut detector = MotionDetector::new(MotionConfig {
                pixel_threshold: 20,
                min_changed_pct: 10.0,
                blur_kernel: 1,
                recording_sensitivity_factor: 2.0,
            })
            .unwrap();
            while !worker_stop.load(Ordering::Acquire) {
                let Ok(request) = requests.recv_timeout(Duration::from_millis(20)) else {
                    continue;
                };
                // This is the controlled CPU boundary: the real detector and
                // production reply conversion run after the test releases it.
                if let Some((entered, release)) = block.take() {
                    entered.send(()).unwrap();
                    release.recv_timeout(Duration::from_secs(3)).unwrap();
                }
                let result = detect_selected_frame(&mut detector, request);
                if !worker_stop.load(Ordering::Acquire) {
                    results.try_send(result).unwrap();
                    let _ = waker.wake();
                }
            }
            let _ = finished.send(());
        });
        runtime.motion = Some(Motion {
            motion_id: motion_id.map(str::to_owned),
            input: InputKey {
                url: "test-motion".into(),
                mode: InputMode::Capture(DtsPolicy::Strict),
            },
            frames: Arc::clone(&frames),
            detection,
            observations,
            next_read: 0,
            failure: Arc::new(Mutex::new(None)),
            stop,
            thread: Some(thread),
            notified: 0,
        });
        (frames, completion)
    }

    fn gray(value: u8) -> GrayFrame {
        GrayFrame {
            data: vec![value; 64],
            width: 8,
            height: 8,
        }
    }

    fn read_motion(runtime: &mut SharedRuntime, id: &str, threshold: f64) -> Reply {
        assert!(
            runtime
                .handle(Request {
                    request_id: id.into(),
                    operation: Operation::ReadMotion {
                        motion_id: None,
                        threshold,
                        wait_timeout_s: 0.0,
                    }
                })
                .is_none()
        );
        let deadline = Instant::now() + Duration::from_secs(2);
        loop {
            if let Some(reply) = runtime
                .poll()
                .into_iter()
                .find(|reply| reply.request_id == id)
            {
                assert!(reply.ok, "motion read failed: {:?}", reply.error_code);
                return reply;
            }
            assert!(
                Instant::now() < deadline,
                "selected-frame detection must finish"
            );
            thread::sleep(Duration::from_millis(2));
        }
    }

    fn motion_with_failed_transfer() -> (SharedMotionDecoder, Vec<Arc<ffmpeg::Packet>>) {
        // Feed a real software frame into the hardware download boundary. Its
        // missing hardware context deterministically fails on the first output,
        // even on hosts with working acceleration.
        ffmpeg::init().unwrap();
        let fixture = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/recording/h264-aac-bframes.mp4");
        let mut input = ffmpeg::format::input(&fixture).unwrap();
        let stream = input.streams().best(ffmpeg::media::Type::Video).unwrap();
        let video = TrackInfo {
            parameters: stream.parameters().clone(),
            time_base: stream.time_base(),
        };
        let decoder =
            inspection_hardware::open_video_decoder(&video.parameters, "software", None).unwrap();
        let index = stream.index();
        let packets = input
            .packets()
            .filter(|(stream, _)| stream.index() == index)
            .map(|(_, packet)| Arc::new(packet))
            .collect();
        (
            SharedMotionDecoder {
                video,
                decoder: GrayDecoder::from_decoder(decoder, true),
                backend: MotionBackend::Vaapi,
                progress: None,
            },
            packets,
        )
    }

    #[test]
    fn hardware_transfer_failure_resumes_at_the_next_keyframe_on_the_same_input() {
        // Given: Frame reordering delays the first failed download until after the IDR.
        let (mut decoder, packets) = motion_with_failed_transfer();
        let mut keyframes = 0;
        let mut outputs = Vec::new();

        // When: The motion consumer processes both groups from the recorder's packets.
        for packet in packets {
            keyframes += usize::from(packet.is_key());
            let clock = (packet.dts(), packet.pts());
            decoder
                .push(Arc::clone(&packet), |backend, _| {
                    outputs.push((keyframes, backend.name()));
                })
                .unwrap();
            assert_eq!(clock, (packet.dts(), packet.pts()));
        }

        // Then: Only the second group yields frames and every frame reports software.
        assert!(!outputs.is_empty());
        assert!(outputs.iter().all(|output| *output == (2, "software")));
    }

    #[test]
    fn silent_hardware_retries_the_arriving_keyframe_before_waiting_for_another() {
        // Given: Hardware accepts packets but has produced no frame within its budget.
        let (mut decoder, packets) = motion_with_failed_transfer();
        decoder.progress = Some(Instant::now() - HARDWARE_FRAME_TIMEOUT);
        let mut outputs = Vec::new();

        // When: One keyframe arrives and the delayed decoder accepts it without output.
        for (index, packet) in packets.into_iter().enumerate() {
            if index > 0 && packet.is_key() {
                break;
            }
            decoder
                .push(packet, |backend, _| outputs.push(backend.name()))
                .unwrap();
        }

        // Then: Software reuses that keyframe without waiting for the next group.
        assert!(!outputs.is_empty());
        assert!(outputs.iter().all(|backend| *backend == "software"));
    }

    #[test]
    fn software_resync_reports_a_pending_keyframe_without_inventing_a_frame() {
        // Given: A running consumer has drained its last hardware frame.
        let (_poll, mut runtime) = runtime();
        let (frames, _) = test_motion(&mut runtime, None, None);
        publish_prepared_frame(&frames, 2, MotionBackend::Vaapi, gray(0)).unwrap();
        assert!(
            read_motion(&mut runtime, "initial", 0.1)
                .frame_available
                .unwrap()
        );

        // When: A read expires while the replacement decoder waits for a keyframe.
        frames.lock().unwrap().waiting_for_software = true;
        let pending = read_motion(&mut runtime, "pending", 0.1);

        // Then: The source can wait for software without advancing the detector baseline.
        assert_eq!(pending.motion_backend, Some("software"));
        assert_eq!(pending.frame_available, Some(false));
        publish_prepared_frame(&frames, 2, MotionBackend::Software, gray(255)).unwrap();
        let resumed = read_motion(&mut runtime, "resumed", 0.1);
        assert!(resumed.observation.unwrap().motion);
        assert!(
            read_motion(&mut runtime, "empty", 0.1)
                .motion_backend
                .is_none()
        );
    }

    #[test]
    fn shared_frame_heartbeat_reports_the_latest_decoder_and_motion_owner() {
        // Given: A single motion owner supplies frames across a backend change.
        let (_poll, mut runtime) = runtime();
        let (frames, _) = test_motion(&mut runtime, Some("current"), None);

        for backend in [MotionBackend::Vaapi, MotionBackend::Software] {
            // When: A new prepared frame is available.
            publish_prepared_frame(&frames, 2, backend, gray(0)).unwrap();
            let event = runtime
                .poll()
                .into_iter()
                .find(|reply| reply.event == Some("frame"))
                .unwrap();

            // Then: Its heartbeat identifies the actual producer for this generation.
            assert_eq!(event.motion_id.as_deref(), Some("current"));
            assert_eq!(event.motion_backend, Some(backend.name()));
        }
    }

    #[test]
    fn blocked_detection_keeps_control_responsive_and_stop_cancels_its_reply() {
        // Given: The selected-frame CPU boundary is blocked after one read is submitted.
        let (_poll, mut runtime) = runtime();
        let (entered, executing) = mpsc::sync_channel(1);
        let (release, blocked) = mpsc::sync_channel(1);
        let (frames, finished) = test_motion(&mut runtime, None, Some((entered, blocked)));
        publish_prepared_frame(&frames, 2, MotionBackend::Software, gray(0)).unwrap();
        assert!(
            runtime
                .handle(Request {
                    request_id: "reused-id".into(),
                    operation: Operation::ReadMotion {
                        motion_id: None,
                        threshold: 10.0,
                        wait_timeout_s: 0.0,
                    }
                })
                .is_none()
        );
        runtime.poll();
        executing.recv_timeout(Duration::from_secs(1)).unwrap();
        // When: Unrelated control and stop arrive while the worker cannot finish detection.
        let start = Instant::now();
        let status = runtime
            .handle(Request {
                request_id: "status".into(),
                operation: Operation::RecordingStatus {
                    recording_id: "unrelated".into(),
                },
            })
            .unwrap();
        let stopped = runtime
            .handle(Request {
                request_id: "stop".into(),
                operation: Operation::StopMotion { motion_id: None },
            })
            .unwrap();
        let replies = runtime.poll();
        // Then: Control returns promptly, the pending read is canceled, and late work has no reply.
        assert!(start.elapsed() < Duration::from_millis(200));
        assert!(status.ok);
        assert_eq!(status.recording_active, Some(false));
        assert!(stopped.ok);
        let canceled = replies
            .into_iter()
            .find(|reply| reply.request_id == "reused-id")
            .unwrap();
        assert_eq!(canceled.error_code, Some("motion_stopped"));
        release.send(()).unwrap();
        finished.recv_timeout(Duration::from_secs(2)).unwrap();
        assert!(
            runtime
                .poll()
                .iter()
                .all(|reply| reply.request_id != "reused-id")
        );

        // A successor owns fresh channels and baseline even if the public ID is reused.
        let (frames, _) = test_motion(&mut runtime, None, None);
        publish_prepared_frame(&frames, 2, MotionBackend::Software, gray(0)).unwrap();
        read_motion(&mut runtime, "baseline", 10.0);
        publish_prepared_frame(&frames, 2, MotionBackend::Software, gray(255)).unwrap();
        let reply = read_motion(&mut runtime, "reused-id", 10.0);
        let observation = reply.observation.unwrap();
        assert_eq!(observation.changed_pixels, 64);
        assert!(observation.motion);
    }

    #[test]
    fn selected_frames_preserve_drop_oldest_discard_baseline_and_per_read_thresholds() {
        // Given: Prepared frames have a two-frame queue and the real detector starts from darkness.
        let (_poll, mut runtime) = runtime();
        let (frames, _) = test_motion(&mut runtime, None, None);
        publish_prepared_frame(&frames, 2, MotionBackend::Software, gray(0)).unwrap();
        read_motion(&mut runtime, "baseline", 10.0);
        // When: A dropped bright frame precedes retained darkness and a changed frame.
        for value in [255, 0, 40] {
            publish_prepared_frame(&frames, 2, MotionBackend::Software, gray(value)).unwrap();
        }
        let unchanged = read_motion(&mut runtime, "unchanged", 10.0)
            .observation
            .unwrap();
        let high_threshold = read_motion(&mut runtime, "high-threshold", 101.0)
            .observation
            .unwrap();
        publish_prepared_frame(&frames, 2, MotionBackend::Software, gray(0)).unwrap();
        assert!(
            runtime
                .handle(Request {
                    request_id: "discard".into(),
                    operation: Operation::DiscardFrame {
                        motion_id: None,
                        wait_timeout_s: 0.0
                    }
                })
                .is_none()
        );
        assert!(
            runtime
                .poll()
                .iter()
                .any(|reply| reply.request_id == "discard" && reply.frame_available == Some(true))
        );
        publish_prepared_frame(&frames, 2, MotionBackend::Software, gray(40)).unwrap();
        let after_discard = read_motion(&mut runtime, "after-discard", 50.0)
            .observation
            .unwrap();
        publish_prepared_frame(&frames, 2, MotionBackend::Software, gray(0)).unwrap();
        let low_threshold = read_motion(&mut runtime, "low-threshold", 50.0)
            .observation
            .unwrap();
        // Then: Only consumed detection frames advance baseline, and each read uses its own threshold.
        assert_eq!(unchanged.changed_pixels, 0);
        assert_eq!(high_threshold.changed_pct, 100.0);
        assert!(!high_threshold.motion);
        assert_eq!(after_discard.changed_pixels, 0);
        assert_eq!(low_threshold.changed_pct, 100.0);
        assert!(low_threshold.motion);
    }

    #[test]
    fn failed_or_timed_out_start_retains_recording_ownership_until_the_writer_exits() {
        // Given: A recording worker holds its actual output file while startup failure unwinds.
        for (id, failure_code) in [
            ("failed", Some("recording_write_failed")),
            ("timed-out", None),
        ] {
            let (_poll, mut runtime) = runtime();
            let directory = tempfile::tempdir().unwrap();
            let path = directory.path().join("owned.partial");
            let state = Arc::new(Mutex::new(RecordingState::default()));
            let worker_state = Arc::clone(&state);
            let (opened, ready) = mpsc::sync_channel(1);
            let (release, blocked) = mpsc::sync_channel(1);
            let (finished, completion) = mpsc::sync_channel(1);
            let thread = thread::spawn(move || {
                let file = std::fs::File::create(path).unwrap();
                opened.send(()).unwrap();
                blocked.recv_timeout(Duration::from_secs(3)).unwrap();
                drop(file);
                worker_state.lock().unwrap().finished = true;
                finished.send(()).unwrap();
            });
            ready.recv_timeout(Duration::from_secs(1)).unwrap();
            runtime.recordings.insert(
                id.into(),
                Recording {
                    input: InputKey {
                        url: "test-recording".into(),
                        mode: InputMode::Capture(DtsPolicy::Strict),
                    },
                    state,
                    failure: Arc::new(Mutex::new(failure_code)),
                    stop: Arc::new(AtomicBool::new(false)),
                    thread: Some(thread),
                    start_request: Some(format!("start-{id}")),
                    stop_request: None,
                    deadline: Instant::now(),
                },
            );
            // When: The native wire reports startup failure before the blocked writer has closed.
            let reply = runtime
                .poll()
                .into_iter()
                .find(|reply| reply.request_id == format!("start-{id}"))
                .unwrap();
            let status = runtime
                .handle(Request {
                    request_id: format!("status-{id}"),
                    operation: Operation::RecordingStatus {
                        recording_id: id.into(),
                    },
                })
                .unwrap();
            // Then: Failure never claims that output ownership has ended; only worker completion does.
            assert!(!reply.ok);
            assert_eq!(reply.recording_active, Some(true));
            assert_eq!(status.recording_active, Some(true));
            release.send(()).unwrap();
            completion.recv_timeout(Duration::from_secs(1)).unwrap();
            runtime.poll();
            let status = runtime
                .handle(Request {
                    request_id: format!("closed-{id}"),
                    operation: Operation::RecordingStatus {
                        recording_id: id.into(),
                    },
                })
                .unwrap();
            assert_eq!(status.recording_active, Some(false));
            assert_eq!(status.recording_finalized, Some(false));
        }
    }

    fn start_motion_request(id: &str, motion_id: &str, url: &str) -> Request {
        Request {
            request_id: id.into(),
            operation: Operation::StartMotion {
                motion_id: Some(motion_id.into()),
                rtsp_url: url.into(),
                backend: MotionBackend::Software,
                device: None,
                pre_roll_s: 0.0,
                audio_mode: None,
                timing: CaptureTiming::default(),
                motion_config: crate::protocol::NativeOperationSettings {
                    pixel_threshold: 20,
                    min_changed_pct: 10.0,
                    blur_kernel: 1,
                    recording_sensitivity_factor: 2.0,
                },
                frame_queue_size: 2,
                connect_timeout_s: 2.0,
                io_timeout_s: 2.0,
            },
        }
    }

    #[test]
    fn stale_generation_read_discard_and_stop_cannot_consume_a_successor_frame() {
        // Given: The successor's detector has consumed darkness and retains a bright next frame.
        let (_poll, mut runtime) = runtime();
        let (frames, _) = test_motion(&mut runtime, Some("successor"), None);
        publish_prepared_frame(&frames, 2, MotionBackend::Software, gray(0)).unwrap();
        read_motion(&mut runtime, "baseline", 10.0);
        publish_prepared_frame(&frames, 2, MotionBackend::Software, gray(255)).unwrap();
        // When: Delayed read/discard/stop commands arrive with the previous generation's ID.
        for operation in [
            Operation::ReadMotion {
                motion_id: Some("previous".into()),
                threshold: 10.0,
                wait_timeout_s: 0.0,
            },
            Operation::DiscardFrame {
                motion_id: Some("previous".into()),
                wait_timeout_s: 0.0,
            },
            Operation::StopMotion {
                motion_id: Some("previous".into()),
            },
        ] {
            let reply = runtime
                .handle(Request {
                    request_id: "stale".into(),
                    operation,
                })
                .unwrap();
            assert_eq!(reply.error_code, Some("motion_generation_mismatch"));
        }
        assert!(
            runtime
                .handle(Request {
                    request_id: "current".into(),
                    operation: Operation::ReadMotion {
                        motion_id: Some("successor".into()),
                        threshold: 10.0,
                        wait_timeout_s: 0.0,
                    }
                })
                .is_none()
        );
        let deadline = Instant::now() + Duration::from_secs(2);
        let current = loop {
            if let Some(reply) = runtime
                .poll()
                .into_iter()
                .find(|reply| reply.request_id == "current")
            {
                break reply;
            }
            assert!(Instant::now() < deadline);
            thread::sleep(Duration::from_millis(2));
        };
        // Then: The retained frame still compares against the successor's original baseline.
        assert!(current.ok);
        let observation = current.observation.unwrap();
        assert_eq!(observation.changed_pixels, 64);
        assert!(observation.motion);
    }

    fn active_test_recording(runtime: &mut SharedRuntime, id: &str) {
        runtime.recordings.insert(
            id.into(),
            Recording {
                input: InputKey {
                    url: "test-recording".into(),
                    mode: InputMode::Capture(DtsPolicy::Strict),
                },
                state: Arc::new(Mutex::new(RecordingState {
                    started: true,
                    ..RecordingState::default()
                })),
                failure: Arc::new(Mutex::new(None)),
                stop: Arc::new(AtomicBool::new(false)),
                thread: None,
                start_request: None,
                stop_request: None,
                deadline: Instant::now(),
            },
        );
    }

    #[test]
    fn recording_receipt_distinguishes_published_output_from_reader_retirement() {
        for (early, published) in [(false, true), (true, true), (false, false), (true, false)] {
            // Given: The writer has finished, but its last camera reader is still closing.
            let (_poll, mut runtime) = runtime();
            active_test_recording(&mut runtime, "active");
            {
                let mut state = runtime.recordings["active"].state.lock().unwrap();
                state.finished = true;
                state.finalized = published;
                if !published {
                    fail(
                        &runtime.recordings["active"].failure,
                        "recording_finalize_failed",
                    );
                }
            }
            let release = hold_retiring_input(&mut runtime, "active");
            let status = |runtime: &mut SharedRuntime| {
                runtime
                    .handle(Request {
                        request_id: "status".into(),
                        operation: Operation::RecordingStatus {
                            recording_id: "active".into(),
                        },
                    })
                    .unwrap()
            };

            // When: Legacy callers omit the opt-in and updated callers request the file receipt.
            let mut request = serde_json::json!({
                "request_id": "stop", "command": "stop_recording", "recording_id": "active"
            });
            if early {
                request["report_finalized"] = true.into();
            }
            assert!(
                runtime
                    .handle(serde_json::from_value(request).unwrap())
                    .is_none()
            );
            let mut stop = runtime
                .poll()
                .into_iter()
                .find(|reply| reply.request_id == "stop");
            assert_eq!(stop.is_some(), early && published);
            if let Some(ref reply) = stop {
                assert_eq!(reply.ok, published);
                assert_eq!(reply.recording_active, Some(true));
            }
            let pending = status(&mut runtime);
            assert_eq!(pending.recording_id.as_deref(), Some("active"));
            assert_eq!(pending.recording_active, Some(true));
            assert_eq!(pending.recording_finished, Some(true));
            assert_eq!(pending.recording_finalized, Some(published));

            // Then: Both callers receive the same finalization and status confirms eventual closure.
            release.send(()).unwrap();
            let deadline = Instant::now() + Duration::from_secs(2);
            loop {
                let next = runtime
                    .poll()
                    .into_iter()
                    .find(|reply| reply.request_id == "stop");
                if next.is_some() {
                    assert!(stop.is_none());
                    stop = next;
                }
                let closed = status(&mut runtime);
                if closed.recording_active == Some(false) {
                    assert!(closed.ok);
                    assert_eq!(closed.recording_finished, Some(true));
                    assert_eq!(closed.recording_finalized, Some(published));
                    break;
                }
                assert!(Instant::now() < deadline);
                thread::yield_now();
            }
            let stop = stop.unwrap();
            assert_eq!(stop.ok, published);
            assert_eq!(stop.recording_id.as_deref(), Some("active"));
            assert_eq!(stop.recording_finished, Some(true));
            assert_eq!(stop.recording_finalized, Some(published));
            assert_eq!(stop.recording_active, Some(early && published));
        }
    }

    #[test]
    fn legacy_stop_of_retiring_input_waits_after_writer_removal() {
        for published in [Some(true), Some(false), None] {
            // Given: No writer remains. A failed spawn can leave a reader with no completion record.
            let (_poll, mut runtime) = runtime();
            if let Some(finalized) = published {
                runtime.completed.push_back((
                    "clip".into(),
                    RecordingState {
                        finished: true,
                        finalized,
                        ..RecordingState::default()
                    },
                ));
            }
            let release = hold_retiring_input(&mut runtime, "clip");
            // Other completed clips fill and rotate the normal receipt history.
            for n in 0..40 {
                let id = format!("rotation-{n}");
                active_test_recording(&mut runtime, &id);
                let writer = &runtime.recordings[&id];
                writer.state.lock().unwrap().finished = true;
                writer.stop.store(true, Ordering::Release);
                runtime.poll();
            }
            assert_eq!(runtime.completed.len(), 32);
            let stop = |request: &str, report_finalized| Request {
                request_id: request.into(),
                operation: Operation::StopRecording {
                    recording_id: "clip".into(),
                    report_finalized,
                },
            };

            // When: A legacy caller stops the clip again while the clip's reader is still retiring.
            assert!(runtime.handle(stop("legacy", false)).is_none());
            let duplicate = runtime.handle(stop("duplicate", false)).unwrap();
            assert_eq!(duplicate.error_code, Some("recording_stop_pending"));
            let modern = runtime.handle(stop("modern", true)).unwrap();
            assert!(modern.ok);
            assert_eq!(modern.recording_active, Some(true));
            assert_eq!(modern.recording_finished, Some(true));
            assert_eq!(modern.recording_finalized, Some(published.unwrap_or(false)));
            assert!(runtime.poll().is_empty());

            // Then: Only physical closure releases the pending receipt with its original evidence.
            release.send(()).unwrap();
            let deadline = Instant::now() + Duration::from_secs(2);
            let receipt = loop {
                if let Some(reply) = runtime.poll().pop() {
                    break reply;
                }
                assert!(Instant::now() < deadline);
                thread::yield_now();
            };
            assert!(receipt.ok);
            assert_eq!(receipt.request_id, "legacy");
            assert_eq!(receipt.recording_id.as_deref(), Some("clip"));
            assert_eq!(receipt.recording_active, Some(false));
            assert_eq!(receipt.recording_finished, Some(true));
            assert_eq!(
                receipt.recording_finalized,
                Some(published.unwrap_or(false))
            );
            assert!(runtime.poll().is_empty());
        }
    }

    #[test]
    fn pending_motion_restart_waits_for_retirement_without_blocking_recording_status() {
        // Given: A stopped worker needs one final receive turn while recording stays active.
        let camera = crate::rtsp_camera::RtspCamera::start("H264");
        let (_poll, mut runtime) = runtime();
        active_test_recording(&mut runtime, "active");
        let (release, retired) = mpsc::sync_channel(1);
        runtime.retired_motion = Some(thread::spawn(move || retired.recv().unwrap()));
        // When: The immediate successor queues its start instead of interpreting retirement as refusal.
        assert!(
            runtime
                .handle(start_motion_request("restart", "next", &camera.url))
                .is_none()
        );
        let extra = runtime
            .handle(start_motion_request("extra", "extra", &camera.url))
            .unwrap();
        assert_eq!(extra.error_code, Some("motion_already_started"));
        let start = Instant::now();
        let status = runtime
            .handle(Request {
                request_id: "status".into(),
                operation: Operation::RecordingStatus {
                    recording_id: "active".into(),
                },
            })
            .unwrap();
        assert!(
            runtime
                .poll()
                .iter()
                .all(|reply| reply.request_id != "restart")
        );
        assert!(start.elapsed() < Duration::from_millis(200));
        release.send(()).unwrap();
        let deadline = Instant::now() + Duration::from_secs(1);
        let restarted = loop {
            if let Some(reply) = runtime
                .poll()
                .into_iter()
                .find(|reply| reply.request_id == "restart")
            {
                break reply;
            }
            assert!(Instant::now() < deadline);
            thread::sleep(Duration::from_millis(2));
        };
        // Then: Startup resumes after reaping, and unrelated recording ownership never changes.
        assert!(status.ok);
        assert_eq!(status.recording_active, Some(true));
        assert!(restarted.ok, "restart failed: {:?}", restarted.error_code);
    }

    #[test]
    fn pending_motion_start_has_generation_scoped_cancel_and_a_bounded_retirement_wait() {
        // Given: A stopped CPU worker remains stuck beyond the retirement budget.
        let (_poll, mut runtime) = runtime();
        let (release, retired) = mpsc::sync_channel(1);
        runtime.retired_motion = Some(thread::spawn(move || retired.recv().unwrap()));
        assert!(
            runtime
                .handle(start_motion_request(
                    "queued",
                    "next",
                    "rtsp://127.0.0.1:9/camera"
                ))
                .is_none()
        );
        // When: An old stop arrives, followed by the pending generation's explicit stop.
        let stale = runtime
            .handle(Request {
                request_id: "old-stop".into(),
                operation: Operation::StopMotion {
                    motion_id: Some("old".into()),
                },
            })
            .unwrap();
        let stopped = runtime
            .handle(Request {
                request_id: "matching-stop".into(),
                operation: Operation::StopMotion {
                    motion_id: Some("next".into()),
                },
            })
            .unwrap();
        let canceled = runtime
            .poll()
            .into_iter()
            .find(|reply| reply.request_id == "queued")
            .unwrap();
        assert!(
            runtime
                .handle(start_motion_request(
                    "bounded",
                    "later",
                    "rtsp://127.0.0.1:9/camera"
                ))
                .is_none()
        );
        let deadline = Instant::now() + Duration::from_secs(1);
        let timed_out = loop {
            if let Some(reply) = runtime
                .poll()
                .into_iter()
                .find(|reply| reply.request_id == "bounded")
            {
                break reply;
            }
            assert!(Instant::now() < deadline);
            thread::sleep(Duration::from_millis(2));
        };
        // Then: Stale cancellation cannot affect startup; a genuine stuck worker has finite refusal.
        assert_eq!(stale.error_code, Some("motion_generation_mismatch"));
        assert!(stopped.ok);
        assert_eq!(canceled.error_code, Some("motion_stopped"));
        assert_eq!(timed_out.error_code, Some("motion_restart_timeout"));
        release.send(()).unwrap();
    }

    #[test]
    fn preview_clock_retains_source_offsets_and_encoder_lookahead_after_processing_delay() {
        // Given: One source anchor at one second, shared by independent preview codecs.
        let clock = PreviewClock::new(90_000, ffmpeg::Rational(1, 90_000), Duration::from_secs(5));
        let video = clock.at(90_000, ffmpeg::Rational(1, 90_000)).unwrap();
        // When: Audio output arrives later but retains its source offset and Opus delay.
        thread::sleep(Duration::from_millis(20));
        let audio = clock.at(60_000, ffmpeg::Rational(1, 48_000)).unwrap();
        let lookahead = clock.at(47_880, ffmpeg::Rational(1, 48_000)).unwrap();
        // Then: Codec completion time never changes presentation time or signed offsets.
        assert_eq!(audio.duration_since(video), Duration::from_millis(250));
        assert_eq!(video.duration_since(lookahead), Duration::from_micros(2500));
        assert_eq!(
            clock.at(900_000, ffmpeg::Rational(1, 90_000)),
            Err("media_timestamp_invalid")
        );
    }

    #[test]
    fn queued_audio_does_not_starve_complete_preview_video() {
        // Given: An audio-filled queue and independent queued video startup/frame events.
        let (_poll, mut runtime) = runtime();
        let (video_tx, video) = mpsc::sync_channel(8);
        let (audio_tx, audio) = mpsc::sync_channel(64);
        video_tx
            .send(PreviewEvent {
                event: Event::Info {
                    profile_level_id: 0x42e01f,
                },
                wallclock: None,
            })
            .unwrap();
        video_tx
            .send(PreviewEvent {
                event: Event::Frame(EncodedFrame {
                    timestamp: 90_000,
                    keyframe: true,
                    data: Arc::from([1_u8]),
                }),
                wallclock: Some(Instant::now()),
            })
            .unwrap();
        for timestamp in 0..64 {
            audio_tx
                .send(PreviewEvent {
                    event: Event::Audio {
                        timestamp,
                        data: Arc::from([2_u8]),
                    },
                    wallclock: Some(Instant::now()),
                })
                .unwrap();
        }
        runtime.preview = Some(Preview {
            input: InputKey {
                url: "queued-output".into(),
                mode: InputMode::Capture(DtsPolicy::Strict),
            },
            video,
            audio,
            pending_video: None,
            pending_audio: None,
            audio_turn: false,
            failure: Arc::new(Mutex::new(None)),
            stop: Arc::new(AtomicBool::new(false)),
            thread: None,
        });
        // When: Draining through the runtime's media boundary.
        let now = Instant::now();
        let info = runtime.try_recv_preview(now).unwrap().unwrap();
        let audio = runtime.try_recv_preview(now).unwrap().unwrap();
        let frame = runtime.try_recv_preview(now).unwrap().unwrap();
        // Then: Video delivery stays fair while audio retains its own bounded budget.
        assert!(matches!(info.event, Event::Info { .. }));
        assert!(matches!(audio.event, Event::Audio { timestamp: 0, .. }));
        assert!(matches!(frame.event, Event::Frame(_)));
        assert!(
            audio_tx
                .try_send(PreviewEvent {
                    event: Event::Audio {
                        timestamp: 64,
                        data: Arc::from([2_u8])
                    },
                    wallclock: Some(Instant::now())
                })
                .is_ok()
        );
        assert!(
            audio_tx
                .try_send(PreviewEvent {
                    event: Event::Audio {
                        timestamp: 65,
                        data: Arc::from([2_u8])
                    },
                    wallclock: Some(Instant::now())
                })
                .is_err()
        );
    }

    #[test]
    fn early_preview_tracks_wait_independently_and_preserve_presentation_offsets() {
        // Given: Audio arrives first, ahead of both its presentation time and queued video.
        let (_poll, mut runtime) = runtime();
        let (video_tx, video) = mpsc::sync_channel(8);
        let (audio_tx, audio) = mpsc::sync_channel(64);
        let now = Instant::now();
        let video_due = now + Duration::from_millis(100);
        let audio_due = now + Duration::from_millis(350);
        video_tx
            .send(PreviewEvent {
                event: Event::Frame(EncodedFrame {
                    timestamp: 9_000,
                    keyframe: true,
                    data: Arc::from([1_u8]),
                }),
                wallclock: Some(video_due),
            })
            .unwrap();
        audio_tx
            .send(PreviewEvent {
                event: Event::Audio {
                    timestamp: 16_800,
                    data: Arc::from([2_u8]),
                },
                wallclock: Some(audio_due),
            })
            .unwrap();
        runtime.preview = Some(Preview {
            input: InputKey {
                url: "early-output".into(),
                mode: InputMode::Capture(DtsPolicy::Strict),
            },
            video,
            audio,
            pending_video: None,
            pending_audio: None,
            audio_turn: true,
            failure: Arc::new(Mutex::new(None)),
            stop: Arc::new(AtomicBool::new(false)),
            thread: None,
        });
        // When: Polling before and at the video deadline, with early audio still queued.
        assert!(runtime.try_recv_preview(now).unwrap().is_none());
        assert_eq!(runtime.preview_deadline(), Some(video_due));
        assert!(
            runtime
                .try_recv_preview(video_due - Duration::from_nanos(1))
                .unwrap()
                .is_none()
        );
        let video = runtime.try_recv_preview(video_due).unwrap().unwrap();
        // Then: Video is delivered on time without waiting for audio or rewriting its clock.
        assert!(matches!(video.event, Event::Frame(_)));
        assert_eq!(video.wallclock, Some(video_due));
        assert_eq!(runtime.preview_deadline(), Some(audio_due));
        assert!(
            runtime
                .try_recv_preview(audio_due - Duration::from_nanos(1))
                .unwrap()
                .is_none()
        );
        let audio = runtime.try_recv_preview(audio_due).unwrap().unwrap();
        assert!(matches!(
            audio.event,
            Event::Audio {
                timestamp: 16_800,
                ..
            }
        ));
        assert_eq!(audio.wallclock, Some(audio_due));
        assert_eq!(
            audio
                .wallclock
                .unwrap()
                .duration_since(video.wallclock.unwrap()),
            Duration::from_millis(250)
        );
        assert_eq!(runtime.preview_deadline(), None);
    }

    #[test]
    fn stopping_preview_discards_early_media_without_waiting_for_its_deadline() {
        // Given: A full audio queue with source timestamps ahead of the engine clock.
        let (_poll, mut runtime) = runtime();
        let (_video_tx, video) = mpsc::sync_channel(8);
        let (audio_tx, audio) = mpsc::sync_channel(64);
        let now = Instant::now();
        let stop = Arc::new(AtomicBool::new(false));
        for timestamp in 0..64 {
            audio_tx
                .send(PreviewEvent {
                    event: Event::Audio {
                        timestamp,
                        data: Arc::from([2_u8]),
                    },
                    wallclock: Some(now + Duration::from_secs(5)),
                })
                .unwrap();
        }
        runtime.preview = Some(Preview {
            input: InputKey {
                url: "early-output".into(),
                mode: InputMode::Capture(DtsPolicy::Strict),
            },
            video,
            audio,
            pending_video: None,
            pending_audio: None,
            audio_turn: false,
            failure: Arc::new(Mutex::new(None)),
            stop: Arc::clone(&stop),
            thread: None,
        });
        // When: Polling parks only one early packet, then an explicit stop cancels preview.
        assert!(runtime.try_recv_preview(now).unwrap().is_none());
        let event = |timestamp| PreviewEvent {
            event: Event::Audio {
                timestamp,
                data: Arc::from([2_u8]),
            },
            wallclock: Some(now + Duration::from_secs(5)),
        };
        assert!(audio_tx.try_send(event(64)).is_ok());
        assert!(matches!(
            audio_tx.try_send(event(65)),
            Err(mpsc::TrySendError::Full(_))
        ));
        runtime.stop_preview();
        // Then: Media remains bounded and cancellation drops the pending packet and wakeup.
        assert!(stop.load(Ordering::Acquire));
        assert_eq!(runtime.preview_deadline(), None);
        assert!(matches!(
            audio_tx.try_send(event(66)),
            Err(mpsc::TrySendError::Disconnected(_))
        ));
        assert!(matches!(
            runtime.try_recv_preview(now),
            Err("preview_not_started")
        ));
    }

    #[test]
    fn overlong_motion_generation_is_refused_before_any_worker_starts() {
        // Given: The private generation identifier exceeds its bounded control field.
        let (_poll, mut runtime) = runtime();
        let request =
            start_motion_request("oversized", &"x".repeat(129), "rtsp://127.0.0.1:9/camera");
        // When: Handling startup before camera or CPU worker allocation.
        let reply = runtime.handle(request).unwrap();
        // Then: The native boundary refuses the identifier with a stable reason.
        assert_eq!(reply.error_code, Some("invalid_motion_id"));
    }
}
