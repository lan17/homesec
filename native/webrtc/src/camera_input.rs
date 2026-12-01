//! One cancellable compressed camera input for independent native consumers.
//!
//! libavformat owns RTSP negotiation, authentication, RTP depacketization and
//! codec timestamp discovery. The dispatcher callback must only perform bounded
//! nonblocking publication: decoding, muxing and socket writes belong to its
//! consumers, never this network thread. Errors contain no camera diagnostics.

use crate::recording::{StreamConfig, Track, initial_video_parameters};
use ffmpeg::{Rational, Rescale, codec, ffi, format, media};
use ffmpeg_next as ffmpeg;
use std::ffi::CString;
use std::ptr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};
use url::Url;

const MAX_PACKET_BYTES: usize = 2 * 1024 * 1024;
pub(crate) const MAX_PROBE_PACKETS: usize = 64;
pub(crate) const PREVIEW_STARTUP_TIMEOUT: Duration = Duration::from_secs(10);
const DROP_TIMEOUT: Duration = Duration::from_millis(300);
const CLOSE_TIMEOUT: Duration = Duration::from_millis(200);
// The bundled libav RTSP status patch reserves this FFERRTAG for response 453.
const RTSP_SESSION_LIMIT: i32 = -i32::from_le_bytes(*b"HS45");
type Result<T> = std::result::Result<T, &'static str>;

#[derive(Clone)]
pub struct TrackInfo {
    pub parameters: codec::Parameters,
    pub time_base: Rational,
}

#[derive(Clone)]
pub struct Metadata {
    pub video: TrackInfo,
    pub audio: Option<TrackInfo>,
}

pub enum Event {
    Ready(Metadata),
    Packet {
        track: Track,
        packet: ffmpeg::Packet,
    },
    ReadEnded(MediaReadEnd),
}

#[derive(Clone, Copy)]
pub enum MediaReadEnd {
    Eof,
    Timeout,
}

impl MediaReadEnd {
    pub fn code(self) -> &'static str {
        match self {
            Self::Eof => "rtsp_source_failed",
            Self::Timeout => "rtsp_timeout",
        }
    }

    fn report(
        self,
        media_started: bool,
        publish: &mut impl FnMut(Event) -> Result<()>,
    ) -> Result<()> {
        if media_started {
            publish(Event::ReadEnded(self))?;
        }
        Err(self.code())
    }
}

pub(crate) struct VideoStart {
    can_recover_clock: bool,
    keyframe: Option<ffmpeg::Packet>,
    ready: bool,
}

impl VideoStart {
    pub(crate) fn new(parameters: &codec::Parameters) -> Self {
        // SAFETY: The owned stream parameters outlive this read.
        let can_recover_clock = unsafe { (*parameters.as_ptr()).video_delay == 0 };
        Self {
            can_recover_clock,
            keyframe: None,
            ready: false,
        }
    }

    pub(crate) fn accept(&mut self, packet: ffmpeg::Packet) -> [Option<ffmpeg::Packet>; 2] {
        if self.ready {
            return [Some(packet), None];
        }
        // The demuxer can leave the first RTP access unit untimed. Retain at
        // most one complete keyframe until its immediate successor establishes
        // the clock. Never guess presentation order for streams with B-frames.
        if let Some(mut keyframe) = self.keyframe.take()
            && Self::recover_clock(&mut keyframe, &packet)
        {
            self.ready = true;
            return [Some(keyframe), Some(packet)];
        }
        if packet.is_key() {
            if packet.pts().is_some() && packet.dts().is_some() {
                self.ready = true;
                return [Some(packet), None];
            }
            if self.can_recover_clock {
                self.keyframe = Some(packet);
            }
        }
        [None, None]
    }

    fn recover_clock(keyframe: &mut ffmpeg::Packet, next: &ffmpeg::Packet) -> bool {
        let duration = if keyframe.duration() > 0 {
            keyframe.duration()
        } else {
            next.duration()
        };
        let Some(next_pts) = next.pts().filter(|pts| Some(*pts) == next.dts()) else {
            return false;
        };
        let Some(first_pts) = next_pts.checked_sub(duration).filter(|_| duration > 0) else {
            return false;
        };
        if keyframe.pts().is_some_and(|pts| pts != first_pts)
            || keyframe.dts().is_some_and(|dts| dts != first_pts)
        {
            return false;
        }
        keyframe.set_pts(Some(first_pts));
        keyframe.set_dts(Some(first_pts));
        keyframe.set_duration(duration);
        true
    }
}

#[derive(Default)]
struct StartupOptions {
    readiness_deadline: Option<Instant>,
    recover_initial_video_clock: bool,
    video_only: bool,
}

struct Interruption {
    cancel: AtomicBool,
    closing: AtomicBool,
    deadline: Mutex<Instant>,
    overall_deadline: Option<Instant>,
    readiness_deadline: Option<Instant>,
    recover_initial_video_clock: bool,
    external_cancel: Option<Arc<AtomicBool>>,
}

impl Interruption {
    fn interrupted(&self) -> bool {
        (self.cancel.load(Ordering::Acquire) && !self.closing.load(Ordering::Acquire))
            || self.external_cancel.as_ref().is_some_and(|cancel| {
                cancel.load(Ordering::Acquire) && !self.closing.load(Ordering::Acquire)
            })
            || self.overall_deadline.is_some_and(|deadline| {
                Instant::now() >= deadline && !self.closing.load(Ordering::Acquire)
            })
            || self
                .deadline
                .lock()
                .map_or(true, |deadline| Instant::now() >= *deadline)
    }

    fn media_deadline_elapsed(&self) -> bool {
        !self.cancel.load(Ordering::Acquire)
            && self
                .deadline
                .lock()
                .is_ok_and(|deadline| Instant::now() >= *deadline)
    }

    fn refresh(&self, timeout: Duration) -> Result<()> {
        self.set_deadline(Instant::now() + timeout)
    }

    fn set_deadline(&self, deadline: Instant) -> Result<()> {
        *self.deadline.lock().map_err(|_| "rtsp_source_failed")? = deadline;
        Ok(())
    }
}

pub struct CameraInput {
    interruption: Arc<Interruption>,
    failure: Arc<Mutex<Option<&'static str>>>,
    finished: mpsc::Receiver<()>,
    worker: Option<JoinHandle<()>>,
}

impl CameraInput {
    pub fn start(
        url: String,
        audio_enabled: bool,
        connect_timeout: Duration,
        io_timeout: Duration,
        publish: impl FnMut(Event) -> Result<()> + Send + 'static,
    ) -> Result<Self> {
        validate_rtsp_url(&url)?;
        Self::spawn(
            url,
            audio_enabled,
            connect_timeout,
            io_timeout,
            false,
            StartupOptions::default(),
            publish,
        )
    }

    pub fn start_capture_with_readiness_timeout(
        url: String,
        connect_timeout: Duration,
        io_timeout: Duration,
        wallclock_timestamps: bool,
        readiness_timeout: Duration,
        publish: impl FnMut(Event) -> Result<()> + Send + 'static,
    ) -> Result<Self> {
        validate_rtsp_url(&url)?;
        Self::spawn(
            url,
            false,
            connect_timeout,
            io_timeout,
            wallclock_timestamps,
            StartupOptions {
                readiness_deadline: Some(Instant::now() + readiness_timeout),
                ..StartupOptions::default()
            },
            publish,
        )
    }

    pub fn start_preview(
        url: String,
        audio: bool,
        connect_timeout: Duration,
        io_timeout: Duration,
        publish: impl FnMut(Event) -> Result<()> + Send + 'static,
    ) -> Result<Self> {
        validate_rtsp_url(&url)?;
        Self::spawn(
            url,
            false,
            connect_timeout,
            io_timeout,
            false,
            StartupOptions {
                readiness_deadline: Some(Instant::now() + PREVIEW_STARTUP_TIMEOUT),
                recover_initial_video_clock: true,
                video_only: !audio,
            },
            publish,
        )
    }

    fn spawn(
        url: String,
        audio_enabled: bool,
        connect_timeout: Duration,
        io_timeout: Duration,
        wallclock_timestamps: bool,
        startup: StartupOptions,
        mut publish: impl FnMut(Event) -> Result<()> + Send + 'static,
    ) -> Result<Self> {
        if [connect_timeout, io_timeout]
            .iter()
            .any(|timeout| timeout.is_zero() || *timeout > Duration::from_secs(120))
        {
            return Err("invalid_rtsp_timeout");
        }
        let connect_deadline = Instant::now() + connect_timeout;
        let interruption = Arc::new(Interruption {
            cancel: AtomicBool::new(false),
            closing: AtomicBool::new(false),
            deadline: Mutex::new(
                startup
                    .readiness_deadline
                    .map_or(connect_deadline, |end| end.min(connect_deadline)),
            ),
            overall_deadline: None,
            readiness_deadline: startup.readiness_deadline,
            recover_initial_video_clock: startup.recover_initial_video_clock,
            external_cancel: None,
        });
        let failure = Arc::new(Mutex::new(None));
        let worker_interruption = Arc::clone(&interruption);
        let worker_failure = Arc::clone(&failure);
        let (finished_tx, finished) = mpsc::sync_channel(1);
        let worker = thread::Builder::new()
            .name("camera-input".into())
            .spawn(move || {
                let result = ingest(
                    &url,
                    audio_enabled,
                    wallclock_timestamps,
                    io_timeout,
                    startup.video_only,
                    &worker_interruption,
                    &mut publish,
                );
                if let Err(error) = result
                    && !worker_interruption.cancel.load(Ordering::Acquire)
                    && let Ok(mut slot) = worker_failure.lock()
                {
                    *slot = Some(error);
                }
                let _ = finished_tx.send(());
            })
            .map_err(|_| "rtsp_source_failed")?;
        Ok(Self {
            interruption,
            failure,
            finished,
            worker: Some(worker),
        })
    }

    /// Terminal state is independent of the dispatcher's bounded packet queues.
    pub fn failure(&self) -> Option<&'static str> {
        self.failure
            .lock()
            .map_or(Some("rtsp_source_failed"), |failure| *failure)
    }

    /// Return the handle if libav's input is still closing at the bounded deadline.
    pub fn retire(&mut self) -> Option<JoinHandle<()>> {
        let worker = self.worker.take()?;
        self.interruption.cancel.store(true, Ordering::Release);
        if matches!(
            self.finished.recv_timeout(DROP_TIMEOUT),
            Err(mpsc::RecvTimeoutError::Timeout)
        ) {
            Some(worker)
        } else {
            let _ = worker.join();
            None
        }
    }
}

impl Drop for CameraInput {
    fn drop(&mut self) {
        // Process shutdown is the outer deadline for an uninterruptible OS resolver.
        let _ = self.retire();
    }
}

fn ingest(
    url: &str,
    audio_enabled: bool,
    wallclock_timestamps: bool,
    io_timeout: Duration,
    video_only: bool,
    interruption: &Arc<Interruption>,
    publish: &mut impl FnMut(Event) -> Result<()>,
) -> Result<()> {
    let mut input = open_input(
        url,
        io_timeout,
        interruption,
        wallclock_timestamps,
        video_only,
    )
    .map_err(|reason| match reason {
        "authentication_failed" | "session_limit" => "rtsp_connection_failed",
        other => other,
    })?;
    let result = consume_input(&mut input, audio_enabled, io_timeout, interruption, publish);
    close_input(input, interruption);
    result
}

fn validate_rtsp_url(url: &str) -> Result<()> {
    if url.len() > 16 * 1024 || url.chars().any(char::is_control) {
        return Err("invalid_rtsp_url");
    }
    let parsed = Url::parse(url).map_err(|_| "invalid_rtsp_url")?;
    if parsed.scheme() != "rtsp" || parsed.host_str().is_none() || parsed.fragment().is_some() {
        return Err("invalid_rtsp_url");
    }
    Ok(())
}

fn open_input(
    url: &str,
    io_timeout: Duration,
    interruption: &Arc<Interruption>,
    wallclock_timestamps: bool,
    video_only: bool,
) -> Result<format::context::Input> {
    ffmpeg::util::log::set_level(ffmpeg::util::log::Level::Quiet);
    ffmpeg::init().map_err(|_| "rtsp_source_failed")?;
    let mut options = ffmpeg::Dictionary::new();
    options.set("rtsp_transport", "tcp");
    if video_only {
        // Independent silent preview has no consumer for the camera's audio track.
        options.set("allowed_media_types", "video");
    }
    options.set("probesize", "262144");
    options.set("analyzeduration", "1000000");
    options.set("max_probe_packets", &MAX_PROBE_PACKETS.to_string());
    options.set("reorder_queue_size", "0");
    options.set("rw_timeout", &io_timeout.as_micros().to_string());
    options.set("max_streams", "16");
    if wallclock_timestamps {
        options.set("use_wallclock_as_timestamps", "1");
    }
    if url.starts_with("rtsp:") {
        options.set("format_whitelist", "rtsp");
        options.set("protocol_whitelist", "tcp,udp,rtp");
    }
    let input = if let Some(deadline) = interruption.readiness_deadline {
        // Probing needs the first media frames. Keep the transport handshake
        // deadline, then allow active RTSP traffic to reach the next keyframe.
        let handshake_timeout = interruption
            .deadline
            .lock()
            .map_err(|_| "rtsp_source_failed")?
            .saturating_duration_since(Instant::now());
        options.set("timeout", &handshake_timeout.as_micros().max(1).to_string());
        // The pinned RTSP demuxer switches the established TCP socket's
        // timeout after PLAY so probing can enforce idle media I/O separately.
        options.set(
            "homesec_media_timeout",
            &io_timeout.as_micros().max(1).to_string(),
        );
        open_and_probe_media(url, options, interruption, deadline)
    } else {
        let interrupt = Arc::clone(interruption);
        format::input_with_interrupt_and_dictionary(&url, move || interrupt.interrupted(), options)
    };
    input.map_err(|error| {
        if interruption.interrupted() {
            "rtsp_timeout"
        } else if error == ffmpeg::Error::from(RTSP_SESSION_LIMIT) {
            "session_limit"
        } else if matches!(
            error,
            ffmpeg::Error::HttpUnauthorized | ffmpeg::Error::HttpForbidden
        ) {
            "authentication_failed"
        } else {
            "rtsp_connection_failed"
        }
    })
}

fn open_and_probe_media(
    url: &str,
    options: ffmpeg::Dictionary<'_>,
    interruption: &Arc<Interruption>,
    readiness_deadline: Instant,
) -> std::result::Result<format::context::Input, ffmpeg::Error> {
    let url = CString::new(url).map_err(|_| ffmpeg::Error::InvalidData)?;
    let callback = Arc::clone(interruption);
    let interrupt = ffmpeg::util::interrupt::new(Box::new(move || callback.interrupted()));
    // SAFETY: libav owns a successfully allocated context and frees it on an
    // open error. On success the wrapper owns the context and interrupt guard.
    // The remaining dictionary entries are reclaimed after the open call.
    let mut input = unsafe {
        let mut context = ffi::avformat_alloc_context();
        if context.is_null() {
            return Err(ffmpeg::Error::Bug);
        }
        (*context).interrupt_callback = interrupt.interrupt;
        let mut options = options.disown();
        let opened = ffi::avformat_open_input(
            &raw mut context,
            url.as_ptr(),
            ptr::null_mut(),
            &raw mut options,
        );
        drop(ffmpeg::Dictionary::own(options));
        if opened < 0 {
            return Err(ffmpeg::Error::from(opened));
        }
        format::context::Input::wrap_with_interrupt(context, interrupt.guard)
    };
    if interruption.interrupted() {
        return Err(ffmpeg::Error::Exit);
    }
    interruption
        .set_deadline(readiness_deadline)
        .map_err(|_| ffmpeg::Error::Bug)?;
    // SAFETY: the wrapper keeps both the format context and its callback alive.
    let probed = unsafe { ffi::avformat_find_stream_info(input.as_mut_ptr(), ptr::null_mut()) };
    if probed < 0 {
        return Err(ffmpeg::Error::from(probed));
    }
    Ok(input)
}

fn close_input(input: format::context::Input, interruption: &Arc<Interruption>) {
    // Cancellation must still allow a bounded TEARDOWN on the established
    // connection. The original cancel flag remains set for terminal reporting;
    // no new input is opened, and the interrupt deadline bounds close I/O.
    if interruption.refresh(CLOSE_TIMEOUT).is_ok() {
        interruption.closing.store(true, Ordering::Release);
    }
    drop(input);
}

/// Bounded demuxer without recorder codec eligibility or a first-IDR wait.
#[cfg_attr(test, allow(dead_code))] // Also compiled by recorder-only boundary targets.
pub(crate) struct InspectionInput {
    pub input: Option<format::context::Input>,
    interruption: Arc<Interruption>,
    io_timeout: Duration,
}

#[cfg_attr(test, allow(dead_code))]
impl InspectionInput {
    pub fn open(
        url: &str,
        connect_timeout: Duration,
        io_timeout: Duration,
        deadline: Instant,
        cancel: Arc<AtomicBool>,
        wallclock_timestamps: bool,
    ) -> Result<Self> {
        validate_rtsp_url(url)?;
        Self::open_inner(
            url,
            connect_timeout,
            io_timeout,
            deadline,
            cancel,
            wallclock_timestamps,
        )
    }

    pub(crate) fn open_inner(
        url: &str,
        connect_timeout: Duration,
        io_timeout: Duration,
        deadline: Instant,
        cancel: Arc<AtomicBool>,
        wallclock_timestamps: bool,
    ) -> Result<Self> {
        Self::open_bounded(
            url,
            connect_timeout,
            io_timeout,
            Some(deadline),
            cancel,
            wallclock_timestamps,
        )
    }

    pub fn open_runtime(
        url: &str,
        connect_timeout: Duration,
        io_timeout: Duration,
        cancel: Arc<AtomicBool>,
        wallclock_timestamps: bool,
    ) -> Result<Self> {
        validate_rtsp_url(url)?;
        Self::open_bounded(
            url,
            connect_timeout,
            io_timeout,
            None,
            cancel,
            wallclock_timestamps,
        )
    }

    fn open_bounded(
        url: &str,
        connect_timeout: Duration,
        io_timeout: Duration,
        overall_deadline: Option<Instant>,
        cancel: Arc<AtomicBool>,
        wallclock_timestamps: bool,
    ) -> Result<Self> {
        let connect_deadline = Instant::now() + connect_timeout;
        let interruption = Arc::new(Interruption {
            cancel: AtomicBool::new(false),
            closing: AtomicBool::new(false),
            deadline: Mutex::new(
                overall_deadline.map_or(connect_deadline, |end| end.min(connect_deadline)),
            ),
            overall_deadline,
            readiness_deadline: None,
            recover_initial_video_clock: false,
            external_cancel: Some(cancel),
        });
        if interruption.interrupted() {
            return Err("rtsp_timeout");
        }
        let input = open_input(url, io_timeout, &interruption, wallclock_timestamps, false)?;
        // find_stream_info may return a partially described input when its
        // interrupt callback fired. Never turn that deadline into invalid
        // camera metadata or refresh it into another successful operation.
        if interruption.interrupted() {
            close_input(input, &interruption);
            return Err("rtsp_timeout");
        }
        interruption.refresh(io_timeout)?;
        Ok(Self {
            input: Some(input),
            interruption,
            io_timeout,
        })
    }

    pub fn read(&mut self) -> Result<Option<ffmpeg::Packet>> {
        if self.interruption.interrupted() {
            return Err("rtsp_timeout");
        }
        let mut packet = ffmpeg::Packet::empty();
        match packet.read(self.input.as_mut().ok_or("rtsp_source_failed")?) {
            Ok(()) => {
                if packet.size() == 0 || packet.size() > MAX_PACKET_BYTES {
                    return Err("rtsp_packet_invalid");
                }
                validate_packet_integrity(&packet)?;
                self.interruption.refresh(self.io_timeout)?;
                Ok(Some(packet))
            }
            Err(ffmpeg::Error::Eof) => Ok(None),
            Err(_) if self.interruption.interrupted() => Err("rtsp_timeout"),
            Err(error) if error == ffmpeg::Error::from(RTSP_SESSION_LIMIT) => Err("session_limit"),
            Err(_) => Err("rtsp_source_failed"),
        }
    }
}

impl Drop for InspectionInput {
    fn drop(&mut self) {
        if let Some(input) = self.input.take() {
            close_input(input, &self.interruption);
        }
    }
}

fn consume_input(
    input: &mut format::context::Input,
    audio_enabled: bool,
    io_timeout: Duration,
    interruption: &Arc<Interruption>,
    publish: &mut impl FnMut(Event) -> Result<()>,
) -> Result<()> {
    let video = input
        .streams()
        .find(|stream| stream.parameters().medium() == media::Type::Video)
        .ok_or("unsupported_codec")?;
    let video_index = video.index();
    // AV1 depacketization can leave packet duration unset even when stream
    // discovery knows the rate. Keep camera PTS/DTS and supply the nominal
    // frame duration for MP4's final sample, which has no next DTS.
    let av1_duration = if video.parameters().id() == codec::Id::AV1 {
        [video.avg_frame_rate(), video.rate()]
            .into_iter()
            .find(|rate| rate.numerator() > 0 && rate.denominator() > 0)
            .map(|rate| 1_i64.rescale(rate.invert(), video.time_base()))
            .filter(|duration| *duration > 0)
    } else {
        None
    };
    let video = TrackInfo {
        parameters: video.parameters().clone(),
        time_base: video.time_base(),
    };
    if video.parameters.id() == codec::Id::H264 {
        // Preserve H.264 validation for existing native consumers.
        StreamConfig::copy(video.parameters.clone(), video.time_base)?;
    } else {
        // SAFETY: video.parameters owns the descriptor and this borrow is local.
        let raw = unsafe { &*video.parameters.as_ptr() };
        if !(1..=8192).contains(&raw.width)
            || !(1..=8192).contains(&raw.height)
            || codec::decoder::find(video.parameters.id()).is_none()
        {
            return Err("unsupported_codec");
        }
    }
    let audio = input
        .streams()
        .find(|stream| stream.parameters().medium() == media::Type::Audio);
    let audio_index = audio.as_ref().map(|stream| stream.index());
    let audio = audio.map(|stream| TrackInfo {
        parameters: stream.parameters().clone(),
        time_base: stream.time_base(),
    });
    if audio_enabled {
        let audio = audio.as_ref().ok_or("unsupported_recording_codec")?;
        StreamConfig::copy(audio.parameters.clone(), audio.time_base)?;
    }
    // Discover audio even for a motion-only owner. A later recording consumer
    // can join the same selected stream without opening another RTSP PLAY.
    let mut preview_start = interruption
        .recover_initial_video_clock
        .then(|| VideoStart::new(&video.parameters));
    let mut metadata = Some(Metadata { video, audio });
    let startup_deadline = interruption
        .readiness_deadline
        .unwrap_or_else(|| Instant::now() + io_timeout);
    interruption.refresh(io_timeout)?;
    let mut video_clock_started = false;
    loop {
        let media_started = metadata.is_none();
        if interruption.interrupted() {
            if interruption.media_deadline_elapsed() {
                return MediaReadEnd::Timeout.report(media_started, publish);
            }
            return Err("rtsp_timeout");
        }
        if !media_started && Instant::now() >= startup_deadline {
            return Err("rtsp_keyframe_timeout");
        }
        let mut packet = ffmpeg::Packet::empty();
        match packet.read(input) {
            Ok(()) => {}
            Err(ffmpeg::Error::Eof) => return MediaReadEnd::Eof.report(media_started, publish),
            Err(ffmpeg::Error::Other {
                errno: ffmpeg::error::ETIMEDOUT,
            }) => {
                return MediaReadEnd::Timeout.report(media_started, publish);
            }
            Err(ffmpeg::Error::Exit) if interruption.media_deadline_elapsed() => {
                return MediaReadEnd::Timeout.report(media_started, publish);
            }
            Err(_) if interruption.interrupted() => return Err("rtsp_timeout"),
            Err(_) => return Err("rtsp_source_failed"),
        }
        let track = if packet.stream() == video_index {
            Track::Video
        } else if Some(packet.stream()) == audio_index {
            Track::Audio
        } else {
            continue;
        };
        if packet.size() == 0 || packet.size() > MAX_PACKET_BYTES {
            return Err("rtsp_packet_invalid");
        }
        if track == Track::Video {
            // A later clock loss is terminal. Only independent preview may
            // recover an untimed initial keyframe from its next access unit.
            if packet.pts().is_none() || packet.dts().is_none() {
                if video_clock_started {
                    return Err("rtsp_timestamp_invalid");
                }
                let Some(start) = &mut preview_start else {
                    continue;
                };
                if validate_packet_integrity(&packet).is_err() {
                    start.keyframe = None;
                    continue;
                }
            } else {
                video_clock_started = true;
                interruption.refresh(io_timeout)?;
            }
            if packet.duration() == 0
                && let Some(duration) = av1_duration
            {
                packet.set_duration(duration);
            }
        }
        validate_packet_integrity(&packet)?;
        let packets = match (track, &mut preview_start) {
            (Track::Video, Some(start)) => start.accept(packet),
            _ => [Some(packet), None],
        };
        for packet in packets.into_iter().flatten() {
            if metadata.is_some() {
                if track != Track::Video || !packet.is_key() {
                    continue;
                }
                let mut initial = metadata.take().ok_or("rtsp_source_failed")?;
                initial.video.parameters = initial_video_parameters(
                    initial.video.parameters,
                    initial.video.time_base,
                    &packet,
                )?;
                publish(Event::Ready(initial))?;
            }
            publish(Event::Packet { track, packet })?;
        }
    }
}

fn validate_packet_integrity(packet: &ffmpeg::Packet) -> Result<()> {
    if packet.flags().contains(codec::packet::Flags::CORRUPT) {
        return Err("rtsp_packet_corrupt");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rtsp_camera::RtspCamera;
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::path::Path;

    #[test]
    fn demuxer_corruption_flag_refuses_packet_fanout() {
        // Given: The demuxer labels a compressed packet corrupt, regardless of its key flag.
        let mut packet = ffmpeg::Packet::copy(&[0x65, 0x80]);
        packet.set_flags(codec::packet::Flags::KEY | codec::packet::Flags::CORRUPT);
        // When: Applying the source-boundary integrity check before publication.
        let outcome = validate_packet_integrity(&packet);
        // Then: Every consumer receives a stable source failure rather than corrupt media.
        assert_eq!(outcome, Err("rtsp_packet_corrupt"));
    }

    #[test]
    fn camera_worker_keeps_its_existing_connection_refusal_code() {
        // Given: A camera rejects authentication on the existing media worker path.
        let camera = RtspCamera::start("AUTH_FAILURE");
        // When: That worker uses the same extracted libav opening primitive.
        let input = CameraInput::start(
            camera.url.clone(),
            false,
            Duration::from_secs(2),
            Duration::from_secs(1),
            |_| Ok(()),
        )
        .unwrap();
        // Then: Rich inspection classifications do not change runtime refusal codes.
        assert_eq!(wait_for_failure(&input), "rtsp_connection_failed");
    }

    fn wait_for_failure(input: &CameraInput) -> &'static str {
        let deadline = Instant::now() + Duration::from_secs(4);
        loop {
            if let Some(error) = input.failure() {
                return error;
            }
            assert!(
                Instant::now() < deadline,
                "input failure must meet its deadline"
            );
            thread::sleep(Duration::from_millis(5));
        }
    }

    fn assert_session_closed(camera: &RtspCamera) {
        // libavformat sends TEARDOWN without awaiting its response. Observe
        // completion at the remote boundary instead of racing the server's
        // request reader immediately after the local input has been dropped.
        let deadline = Instant::now() + Duration::from_millis(500);
        while camera.count("DISCONNECTED") == 0 && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(camera.count("DISCONNECTED"), 1);
        assert_eq!(camera.count("TEARDOWN"), 1);
    }

    #[test]
    fn audio_metadata_and_distinct_packet_timestamps_survive_a_motion_first_input() {
        // Given: One selected source contains H.264 B-frames and AAC, initially used for motion.
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/recording/h264-aac-bframes.mp4");
        let events = Arc::new(Mutex::new(Vec::new()));
        let capture = Arc::clone(&events);
        let input = CameraInput::spawn(
            path.to_string_lossy().into_owned(),
            false,
            Duration::from_secs(3),
            Duration::from_secs(1),
            false,
            StartupOptions::default(),
            move |event| {
                capture
                    .lock()
                    .map_err(|_| "test_capture_failed")?
                    .push(event);
                Ok(())
            },
        )
        .unwrap();
        // When: The input reaches EOF without opening another source for recording audio.
        assert_eq!(wait_for_failure(&input), "rtsp_source_failed");
        let events = events.lock().unwrap();
        let Some(Event::ReadEnded(end)) = events.last() else {
            panic!("the established input reports why the packet stream ended");
        };
        assert!(matches!(end, MediaReadEnd::Eof));
        let Some(Event::Ready(metadata)) = events.first() else {
            panic!("metadata precedes packets");
        };
        // Then: Audio eligibility and original video decode/presentation timing remain available.
        assert_eq!(metadata.video.parameters.id(), codec::Id::H264);
        let audio = metadata.audio.as_ref().unwrap();
        assert_eq!(audio.parameters.id(), codec::Id::AAC);
        StreamConfig::copy(audio.parameters.clone(), audio.time_base).unwrap();
        let video = events
            .iter()
            .filter_map(|event| match event {
                Event::Packet {
                    track: Track::Video,
                    packet,
                } => Some(packet),
                _ => None,
            })
            .collect::<Vec<_>>();
        assert_eq!(video.len(), 24);
        assert!(video.iter().any(|packet| packet.pts() != packet.dts()));
        assert!(events.iter().any(|event| matches!(
            event,
            Event::Packet {
                track: Track::Audio,
                ..
            }
        )));
        let directory = tempfile::tempdir().unwrap();
        let mut recorder = crate::recording::Mp4Recorder::create(
            &directory.path().join("copied.mp4"),
            StreamConfig::copy(metadata.video.parameters.clone(), metadata.video.time_base)
                .unwrap(),
            Some(StreamConfig::copy(audio.parameters.clone(), audio.time_base).unwrap()),
        )
        .unwrap();
        for event in events.iter() {
            if let Event::Packet { track, packet } = event {
                recorder
                    .push(crate::recording::EncodedPacket {
                        track: *track,
                        data: packet.data().unwrap(),
                        pts: packet.pts().unwrap(),
                        dts: packet.dts().unwrap(),
                        duration: packet.duration(),
                        keyframe: packet.is_key(),
                    })
                    .unwrap();
            }
        }
        recorder.finish().unwrap();
    }

    #[test]
    fn one_camera_input_publishes_complete_video_through_one_play_session() {
        // Given: A fake RTSP camera sends actual H.264 over TCP with SDP-only parameter sets.
        let camera = RtspCamera::start("H264");
        let (sender, events) = mpsc::sync_channel(16);
        let input = CameraInput::start(
            camera.url.clone(),
            false,
            Duration::from_secs(3),
            Duration::from_secs(1),
            move |event| sender.try_send(event).map_err(|_| "test_consumer_full"),
        )
        .unwrap();
        // When: Native libavformat prepares stream metadata and multiple complete packets.
        let metadata = events.recv_timeout(Duration::from_secs(4)).unwrap();
        let Event::Ready(metadata) = metadata else {
            panic!("metadata precedes packets");
        };
        assert_eq!(metadata.video.parameters.id(), codec::Id::H264);
        let mut video = 0;
        while video < 3 {
            if let Event::Packet {
                track: Track::Video,
                packet,
            } = events.recv_timeout(Duration::from_secs(2)).unwrap()
            {
                assert!(packet.size() > 0);
                assert!(packet.size() <= MAX_PACKET_BYTES);
                assert!(packet.pts().is_some());
                assert!(packet.dts().is_some());
                video += 1;
            }
        }
        // Then: Consumers receive packets from one input and cancellation closes its camera session.
        assert_eq!(camera.count("PLAY"), 1);
        let start = Instant::now();
        drop(input);
        assert!(start.elapsed() < Duration::from_millis(700));
        assert_session_closed(&camera);
    }

    #[test]
    fn stale_sdp_parameters_are_replaced_before_source_metadata_is_published() {
        // Given: A real RTSP boundary advertises valid but stale PPS encoder settings.
        let camera = RtspCamera::start("STALE_PPS");
        let (sender, events) = mpsc::sync_channel(32);
        let input = CameraInput::start(
            camera.url.clone(),
            false,
            Duration::from_secs(4),
            Duration::from_secs(2),
            move |event| sender.try_send(event).map_err(|_| "test_consumer_full"),
        )
        .unwrap();
        // When: The input waits for the actual timestamped keyframe and its in-band parameters.
        let Event::Ready(metadata) = events.recv_timeout(Duration::from_secs(5)).unwrap() else {
            panic!("metadata precedes packets");
        };
        let Event::Packet {
            track: Track::Video,
            packet,
        } = events.recv_timeout(Duration::from_secs(2)).unwrap()
        else {
            panic!("complete keyframe follows metadata");
        };
        let directory = tempfile::tempdir().unwrap();
        let mut recorder = crate::recording::Mp4Recorder::create(
            &directory.path().join("clip.mp4"),
            StreamConfig::copy(metadata.video.parameters, metadata.video.time_base).unwrap(),
            None,
        )
        .unwrap();
        let outcome = recorder.push(crate::recording::EncodedPacket {
            track: Track::Video,
            data: packet.data().unwrap(),
            pts: packet.pts().unwrap(),
            dts: packet.dts().unwrap(),
            duration: packet.duration(),
            keyframe: packet.is_key(),
        });
        // Then: The actual initial PPS is the immutable mux header; no stale-parameter refusal occurs.
        assert_eq!(outcome, Ok(crate::recording::WriteOutcome::Written));
        recorder.finish().unwrap();
        drop(input);
        assert_eq!(camera.count("PLAY"), 1);
    }

    fn decoded(path: &Path, audio: bool) -> Vec<u8> {
        let mut command = std::process::Command::new("ffmpeg");
        command.args([
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-xerror",
            "-threads",
            "1",
            "-i",
        ]);
        command.arg(path);
        if audio {
            command.args(["-map", "0:a:0", "-c:a", "pcm_s16le", "-f", "s16le"]);
        } else {
            command.args([
                "-map",
                "0:v:0",
                "-fps_mode",
                "passthrough",
                "-pix_fmt",
                "rgb24",
                "-f",
                "rawvideo",
            ]);
        }
        let output = command.arg("pipe:1").output().unwrap();
        assert!(
            output.status.success(),
            "synthetic decode failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        output.stdout
    }

    #[test]
    fn rtsp_aac_access_units_preserve_the_shared_clock_and_decode_with_copied_video() {
        // Given: One RTSP/TCP source sends H.264 and AAC-LC with common RTCP sender reports.
        // AAC's RTP presentation clock deliberately starts 250ms after video's clock.
        let camera = RtspCamera::start("H264_AAC");
        let (sender, events) = mpsc::sync_channel(128);
        let input = CameraInput::start(
            camera.url.clone(),
            true,
            Duration::from_secs(5),
            Duration::from_secs(2),
            move |event| sender.try_send(event).map_err(|_| "test_consumer_full"),
        )
        .unwrap();
        let Event::Ready(metadata) = events.recv_timeout(Duration::from_secs(6)).unwrap() else {
            panic!("metadata");
        };
        let audio = metadata.audio.as_ref().unwrap();
        assert_eq!(metadata.video.time_base, Rational(1, 90_000));
        assert_eq!(audio.time_base, Rational(1, 48_000));
        assert_eq!(audio.parameters.id(), codec::Id::AAC);
        let mut packets = Vec::new();
        let mut video_count = 0;
        // When: The demuxer delivers complete compressed packets and the native muxer copies them.
        while video_count < 15 {
            let Event::Packet { track, packet } =
                events.recv_timeout(Duration::from_secs(3)).unwrap()
            else {
                panic!("packet");
            };
            if track == Track::Video {
                video_count += 1;
            }
            packets.push((track, packet));
        }
        assert_eq!(input.failure(), None);
        drop(input);
        let (_, first) = packets.first().unwrap();
        assert!(first.is_key());
        assert_eq!(first.pts(), Some(90_000));
        assert_eq!(first.dts(), Some(90_000));
        let epoch = first.dts().unwrap();
        let audio_epoch = epoch * 48_000 / 90_000;
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("copied.mp4");
        let mut recorder = crate::recording::Mp4Recorder::create(
            &path,
            StreamConfig::copy(metadata.video.parameters, metadata.video.time_base).unwrap(),
            Some(StreamConfig::copy(audio.parameters.clone(), audio.time_base).unwrap()),
        )
        .unwrap();
        let fixture_audio = crate::rtsp_camera::aac_access_units();
        let mut expected_audio = Vec::new();
        let mut copied_audio = 0;
        for (track, packet) in &packets {
            let offset = if *track == Track::Video {
                epoch
            } else {
                audio_epoch
            };
            let pts = packet.pts().unwrap();
            let dts = packet.dts().unwrap();
            assert_eq!(pts, dts);
            if *track == Track::Audio {
                assert!(pts >= 12_000);
                assert_eq!((pts - 12_000) % 1024, 0);
                assert_eq!(packet.duration(), 1024);
                let bytes = packet.data().unwrap();
                assert!(fixture_audio.iter().any(|original| original == bytes));
                let length = bytes.len() + 7;
                expected_audio.extend_from_slice(&[
                    0xff,
                    0xf1,
                    0x4c,
                    0x80 | ((length >> 11) as u8 & 3),
                    (length >> 3) as u8,
                    ((length as u8 & 7) << 5) | 0x1f,
                    0xfc,
                ]);
                expected_audio.extend_from_slice(bytes);
                copied_audio += 1;
            } else {
                assert_eq!(packet.duration(), 9000);
            }
            recorder
                .push(crate::recording::EncodedPacket {
                    track: *track,
                    data: packet.data().unwrap(),
                    pts: pts - offset,
                    dts: dts - offset,
                    duration: packet.duration(),
                    keyframe: packet.is_key(),
                })
                .unwrap();
        }
        assert!(copied_audio >= 30);
        recorder.finish().unwrap();
        let expected_path = directory.path().join("audio.aac");
        std::fs::write(&expected_path, expected_audio).unwrap();
        // Then: Payloads, independent track timebases and the shared epoch offset survive MP4.
        let mut copied = format::input(&path).unwrap();
        let copied_packets = copied
            .packets()
            .map(|(stream, packet)| {
                let track = if stream.parameters().medium() == media::Type::Video {
                    Track::Video
                } else {
                    Track::Audio
                };
                (track, packet)
            })
            .collect::<Vec<_>>();
        assert_eq!(copied_packets.len(), packets.len());
        for track in [Track::Video, Track::Audio] {
            let originals = packets
                .iter()
                .filter(|(kind, _)| *kind == track)
                .map(|(_, packet)| packet)
                .collect::<Vec<_>>();
            let copied = copied_packets
                .iter()
                .filter(|(kind, _)| *kind == track)
                .map(|(_, packet)| packet)
                .collect::<Vec<_>>();
            assert_eq!(originals.len(), copied.len());
            for (original, packet) in originals.iter().zip(copied) {
                let offset = if track == Track::Video {
                    epoch
                } else {
                    audio_epoch
                };
                assert_eq!(packet.pts(), Some(original.pts().unwrap() - offset));
                assert_eq!(packet.dts(), Some(original.dts().unwrap() - offset));
                assert_eq!(packet.duration(), original.duration());
                if track == Track::Audio {
                    assert!(packet.data() == original.data(), "AAC access unit changed");
                }
            }
        }
        let actual_video = decoded(&path, false);
        assert_eq!(actual_video.len(), 15 * 160 * 120 * 3);
        let expected_video = decoded(
            &Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/baseline-160x120.h264"),
            false,
        );
        let expected_video = expected_video
            .iter()
            .copied()
            .cycle()
            .take(actual_video.len())
            .collect::<Vec<_>>();
        assert!(
            actual_video == expected_video,
            "decoded video frames changed"
        );
        let actual = decoded(&path, true);
        let expected = decoded(&expected_path, true);
        assert_eq!(actual.len(), expected.len());
        assert!(actual == expected, "decoded AAC samples changed");
        assert_eq!(camera.count("PLAY"), 1);
        assert_eq!(camera.count("SETUP"), 2);
        assert_session_closed(&camera);
    }

    #[test]
    fn media_read_timeout_does_not_shorten_the_rtsp_handshake() {
        // Given: DESCRIBE takes longer than I/O, then the camera sends video continuously.
        let camera = RtspCamera::start("SLOW_DESCRIBE");
        let (sender, ready) = mpsc::sync_channel(1);

        // When: Recording uses a long enough handshake timeout and a short I/O timeout.
        let _input = CameraInput::start_capture_with_readiness_timeout(
            camera.url.clone(),
            Duration::from_secs(2),
            Duration::from_millis(250),
            false,
            Duration::from_secs(8),
            move |event| {
                if matches!(event, Event::Ready(_)) {
                    let _ = sender.try_send(());
                }
                Ok(())
            },
        )
        .unwrap();

        // Then: The configured handshake budget allows media to start.
        ready.recv_timeout(Duration::from_secs(4)).unwrap();
    }

    #[test]
    fn stream_probe_uses_media_read_timeout_after_play() {
        // Given: The camera responds to PLAY but sends no media packets.
        let camera = RtspCamera::start("STALL_PLAY");

        // When: Standalone preview configures a short media I/O timeout.
        let input = CameraInput::start_preview(
            camera.url.clone(),
            false,
            Duration::from_secs(5),
            Duration::from_millis(250),
            |_| panic!("stalled camera cannot publish"),
        )
        .unwrap();

        // Then: Failure is reported before the longer connect or readiness budgets.
        wait_for_failure(&input);
        assert_eq!(camera.count("PLAY"), 1);
    }

    #[test]
    fn standalone_preview_keeps_the_rtsp_handshake_deadline() {
        // Given: A camera blocks DESCRIBE and sends no media.
        let camera = RtspCamera::start("STALL");

        // When: Standalone preview offers a longer time to find a first frame.
        let input = CameraInput::start_preview(
            camera.url.clone(),
            false,
            Duration::from_millis(250),
            Duration::from_secs(5),
            |_| panic!("stalled camera cannot publish"),
        )
        .unwrap();

        // Then: The connection still times out before the separate first-frame deadline.
        assert_eq!(wait_for_failure(&input), "rtsp_timeout");
    }

    #[test]
    fn cancellation_interrupts_stalled_rtsp_negotiation() {
        // Given: A camera accepts the connection and stalls its DESCRIBE response.
        let camera = RtspCamera::start("STALL");
        let input = CameraInput::start(
            camera.url.clone(),
            false,
            Duration::from_secs(10),
            Duration::from_secs(10),
            |_| Ok(()),
        )
        .unwrap();
        let deadline = Instant::now() + Duration::from_secs(2);
        while camera.count("DESCRIBE") == 0 {
            assert!(Instant::now() < deadline);
            thread::sleep(Duration::from_millis(5));
        }
        // When: The last consumer closes during connection setup.
        let start = Instant::now();
        drop(input);
        // Then: Parent shutdown is bounded rather than waiting for the server timeout.
        assert!(start.elapsed() < Duration::from_millis(700));
    }

    fn rejects_response(response: Vec<u8>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("rtsp://{}/camera", listener.local_addr().unwrap());
        let server = thread::spawn(move || {
            let (mut socket, _) = listener.accept().unwrap();
            socket
                .set_read_timeout(Some(Duration::from_secs(3)))
                .unwrap();
            socket
                .set_write_timeout(Some(Duration::from_secs(3)))
                .unwrap();
            let mut request = [0; 4096];
            assert!(socket.read(&mut request).unwrap() > 0);
            let _ = socket.write_all(&response);
            let _ = socket.read(&mut request);
        });
        let input = CameraInput::start(
            url,
            false,
            Duration::from_secs(3),
            Duration::from_secs(3),
            |_| Ok(()),
        )
        .unwrap();
        let start = Instant::now();
        assert_eq!(wait_for_failure(&input), "rtsp_connection_failed");
        assert!(start.elapsed() < Duration::from_secs(2));
        drop(input);
        server.join().unwrap();
    }

    #[test]
    fn oversized_announced_rtsp_body_is_refused_before_receiving_it() {
        // Given: A server announces an oversized body but supplies no body bytes.
        let response = b"RTSP/1.0 200 OK\r\nCSeq: 1\r\nContent-Length: 268435456\r\n\r\n".to_vec();
        // When: The pinned library parses the header before allocating the response body.
        rejects_response(response);
        // Then: The stable failure arrives before the deadline without waiting for body data.
    }

    #[test]
    fn unterminated_rtsp_header_is_refused_at_the_aggregate_byte_budget() {
        // Given: A response contains an unterminated header beyond the fixed control budget.
        let mut response = b"RTSP/1.0 200 OK\r\nX-Long: ".to_vec();
        response.resize(300 * 1024, b'x');
        // When: The pinned parser reads it incrementally with a three-second I/O deadline.
        rejects_response(response);
        // Then: Byte accounting refuses promptly even though a header terminator never arrives.
    }
}
