//! One native HLS publisher. Python owns authorization and the output directory.

use crate::camera_input::InspectionInput;
use crate::preview::{HlsVideoMode, HlsVideoOptions, VIDEO_CLOCK, VideoTranscoder};
use crate::protocol::{self, Control, Reply};
use crate::recording_audio::AudioConverter;
use ffmpeg_next::{self as ffmpeg, Rational, codec, ffi, format, media};
use serde::Deserialize;
use std::ffi::CString;
use std::path::PathBuf;
use std::ptr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, mpsc};
use std::thread;
use std::time::Duration;

type Result<T> = std::result::Result<T, &'static str>;
const MAX_WAITING_AUDIO_PACKETS: usize = 64;
const MAX_WAITING_AUDIO_BYTES: usize = 2 * 1024 * 1024;

#[derive(Clone, Copy, Deserialize)]
#[serde(rename_all = "snake_case")]
enum AudioMode {
    None,
    Copy,
    Aac,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Start {
    rtsp_url: String,
    output_dir: PathBuf,
    segment_duration_ms: u32,
    live_window_segments: u32,
    video_mode: HlsVideoMode,
    audio_mode: AudioMode,
    hardware_device: Option<String>,
    connect_timeout_s: f64,
    io_timeout_s: f64,
}

#[derive(Deserialize)]
#[serde(tag = "command", rename_all = "snake_case")]
enum Operation {
    Start { options: Start },
    Stop,
}

#[derive(Deserialize)]
struct Request {
    request_id: String,
    #[serde(flatten)]
    operation: Operation,
}

pub(crate) fn run() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let mut poll = mio::Poll::new()?;
    let wake = Arc::new(mio::Waker::new(poll.registry(), mio::Token(0))?);
    let controls = protocol::controls(Arc::clone(&wake), |bytes| {
        serde_json::from_slice(bytes).ok()
    });
    let mut events = mio::Events::with_capacity(1);
    let cancel = Arc::new(AtomicBool::new(false));
    let (completed, outcome) = mpsc::sync_channel(1);
    let mut publisher = None;
    protocol::output(&Reply {
        ok: true,
        event: Some("ready"),
        ..Reply::default()
    })?;
    let result = (|| -> std::result::Result<(), Box<dyn std::error::Error>> {
        loop {
            while let Ok(control) = controls.try_recv() {
                let Control::Request(Request {
                    request_id,
                    operation,
                }) = control
                else {
                    return Ok(());
                };
                match operation {
                    Operation::Stop => {
                        cancel.store(true, Ordering::Release);
                        protocol::output(&Reply::success(request_id))?;
                        return Ok(());
                    }
                    Operation::Start { options } => {
                        if publisher.is_some() {
                            protocol::output(&Reply::error(request_id, "hls_already_started"))?;
                            continue;
                        }
                        if let Err(reason) = options.validate() {
                            protocol::output(&Reply::error(request_id, reason))?;
                            continue;
                        }
                        let completion = completed.clone();
                        let worker_wake = Arc::clone(&wake);
                        let stop = Arc::clone(&cancel);
                        publisher = Some(thread::Builder::new().name("hls-media".into()).spawn(
                            move || {
                                let result = publish(options, stop);
                                let _ = completion.send(result);
                                let _ = worker_wake.wake();
                            },
                        )?);
                        protocol::output(&Reply::success(request_id))?;
                    }
                }
            }
            if let Ok(result) = outcome.try_recv() {
                let reason = result.err().unwrap_or("hls_source_closed");
                protocol::output(&Reply {
                    event: Some("hls_failed"),
                    error_code: Some(reason),
                    ..Reply::default()
                })?;
                if let Some(worker) = publisher.take() {
                    let _ = worker.join();
                }
                return Err(reason.into());
            }
            poll.poll(&mut events, None)?;
        }
    })();
    cancel.store(true, Ordering::Release);
    // A system resolver may ignore libav's interrupt callback. Process exit is
    // the outer bound when the native thread cannot return promptly.
    if let Some(worker) = publisher
        && outcome.recv_timeout(Duration::from_millis(750)).is_ok()
    {
        let _ = worker.join();
    }
    result
}

impl Start {
    fn validate(&self) -> Result<()> {
        if !self.output_dir.is_absolute()
            || !self.output_dir.is_dir()
            || self.output_dir.as_os_str().len() > 4096
            || self.segment_duration_ms == 0
            || self.live_window_segments == 0
            || self.live_window_segments > i32::MAX as u32
            || self
                .hardware_device
                .as_ref()
                .is_some_and(|device| device.is_empty() || device.len() > 4096)
        {
            return Err("invalid_hls_options");
        }
        timeout(self.connect_timeout_s)?;
        timeout(self.io_timeout_s)?;
        Ok(())
    }
}

fn timeout(seconds: f64) -> Result<Duration> {
    if !seconds.is_finite() || !(0.0..=86_400.0).contains(&seconds) {
        return Err("invalid_hls_options");
    }
    // Legacy zero disabled the executable's timeout options. The helper's
    // common bounded runtime input requires a finite per-read ceiling.
    Ok(Duration::from_secs_f64(if seconds == 0.0 {
        120.0
    } else {
        seconds
    }))
}

struct Track {
    index: usize,
    parameters: codec::Parameters,
    clock: Rational,
}

impl Track {
    fn from_stream(stream: format::stream::Stream<'_>) -> Self {
        Self {
            index: stream.index(),
            parameters: stream.parameters().clone(),
            clock: stream.time_base(),
        }
    }
}

struct VideoStart {
    can_recover_clock: bool,
    keyframe: Option<ffmpeg::Packet>,
    ready: bool,
}

impl VideoStart {
    fn new(parameters: &codec::Parameters) -> Self {
        // SAFETY: The owned stream parameters outlive this read.
        let can_recover_clock = unsafe { (*parameters.as_ptr()).video_delay == 0 };
        Self {
            can_recover_clock,
            keyframe: None,
            ready: false,
        }
    }

    fn accept(&mut self, packet: ffmpeg::Packet) -> [Option<ffmpeg::Packet>; 2] {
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

fn publish(options: Start, stop: Arc<AtomicBool>) -> Result<()> {
    let mut input = InspectionInput::open_runtime(
        &options.rtsp_url,
        timeout(options.connect_timeout_s)?,
        timeout(options.io_timeout_s)?,
        Arc::clone(&stop),
        false,
    )?;
    let context = input.input.as_ref().ok_or("hls_input_failed")?;
    let video = context
        .streams()
        .find(|s| s.parameters().medium() == media::Type::Video)
        .map(Track::from_stream)
        .ok_or("hls_video_unavailable")?;
    let audio = match options.audio_mode {
        AudioMode::None => None,
        _ => context
            .streams()
            .find(|s| s.parameters().medium() == media::Type::Audio)
            .map(Track::from_stream),
    };
    let mut audio_encoder = match (options.audio_mode, &audio) {
        (AudioMode::Aac, Some(source)) => Some(AudioConverter::new(
            source.parameters.clone(),
            source.clock,
        )?),
        _ => None,
    };
    let mut video_encoder = if options.video_mode == HlsVideoMode::Copy {
        None
    } else {
        Some(VideoTranscoder::for_hls(
            video.parameters.clone(),
            video.clock,
            HlsVideoOptions {
                mode: options.video_mode,
                device: options.hardware_device.clone(),
                keyframe_interval: i64::from(options.segment_duration_ms) * 90,
            },
        )?)
    };
    let mut output = None;
    let mut waiting_audio = Vec::new();
    let mut waiting_size = 0;
    let mut video_start = VideoStart::new(&video.parameters);
    while !stop.load(Ordering::Acquire) {
        let packet = match input.read() {
            Ok(Some(packet)) => packet,
            _ if stop.load(Ordering::Acquire) => break,
            Ok(None) => return Err("hls_source_closed"),
            Err(error) => return Err(error),
        };
        if packet.stream() == video.index {
            for packet in video_start.accept(packet).into_iter().flatten() {
                if let Some(encoder) = video_encoder.as_mut() {
                    let encoded = encoder.push(&packet)?;
                    if !encoded.is_empty() && output.is_none() {
                        let parameters = encoder.parameters().ok_or("hls_video_unavailable")?;
                        output = Some(HlsMuxer::open(
                            &options,
                            parameters,
                            VIDEO_CLOCK,
                            audio.as_ref(),
                            audio_encoder.as_ref(),
                        )?);
                    }
                    for frame in encoded {
                        let mut encoded = ffmpeg::Packet::copy(&frame.data);
                        encoded.set_pts(Some(frame.timestamp));
                        encoded.set_dts(Some(frame.timestamp));
                        if frame.keyframe {
                            encoded.set_flags(codec::packet::Flags::KEY);
                        }
                        output.as_mut().ok_or("hls_output_failed")?.write(
                            encoded,
                            0,
                            VIDEO_CLOCK,
                        )?;
                    }
                } else {
                    if output.is_none() {
                        output = Some(HlsMuxer::open(
                            &options,
                            video.parameters.clone(),
                            video.clock,
                            audio.as_ref(),
                            audio_encoder.as_ref(),
                        )?);
                    }
                    output
                        .as_mut()
                        .ok_or("hls_output_failed")?
                        .write(packet, 0, video.clock)?;
                }
            }
            if let (Some(output), Some(audio)) = (output.as_mut(), &audio) {
                for packet in waiting_audio.drain(..) {
                    write_audio(output, audio, audio_encoder.as_mut(), packet)?;
                }
            }
        } else if let Some(source) = &audio
            && packet.stream() == source.index
        {
            if let Some(output) = output.as_mut() {
                write_audio(output, source, audio_encoder.as_mut(), packet)?;
            } else if waiting_audio.len() < MAX_WAITING_AUDIO_PACKETS
                && waiting_size + packet.size() <= MAX_WAITING_AUDIO_BYTES
            {
                waiting_size += packet.size();
                waiting_audio.push(packet);
            }
        }
    }
    if let Some(mut output) = output {
        if let Some(encoder) = audio_encoder.as_mut() {
            let clock = encoder.time_base();
            encoder.finish(&mut |packet| output.write(packet, 1, clock))?;
        }
        output
            .context
            .write_trailer()
            .map_err(|_| "hls_finalize_failed")?;
    }
    Ok(())
}

fn write_audio(
    output: &mut HlsMuxer,
    audio: &Track,
    encoder: Option<&mut AudioConverter>,
    packet: ffmpeg::Packet,
) -> Result<()> {
    if let Some(encoder) = encoder {
        let clock = encoder.time_base();
        encoder.push(&packet, &mut |packet| output.write(packet, 1, clock))
    } else {
        output.write(packet, 1, audio.clock)
    }
}

struct HlsMuxer {
    context: format::context::Output,
    clocks: [Option<Rational>; 2],
}

impl HlsMuxer {
    fn open(
        options: &Start,
        video: codec::Parameters,
        video_clock: Rational,
        audio: Option<&Track>,
        audio_encoder: Option<&AudioConverter>,
    ) -> Result<Self> {
        let directory = options.output_dir.to_str().ok_or("invalid_hls_options")?;
        let playlist = CString::new(format!("{directory}/playlist.m3u8"))
            .map_err(|_| "invalid_hls_options")?;
        let mut context = ptr::null_mut();
        // SAFETY: The C string is valid during allocation. AVFMT_NOFILE HLS
        // manages its own playlist/segment handles. Output owns the context.
        let mut output = unsafe {
            if ffi::avformat_alloc_output_context2(
                &mut context,
                ptr::null_mut(),
                c"hls".as_ptr(),
                playlist.as_ptr(),
            ) < 0
                || context.is_null()
            {
                return Err("hls_muxer_unavailable");
            }
            (*context).max_interleave_delta = 1_000_000;
            format::context::Output::wrap(context)
        };
        add_stream(&mut output, video, video_clock)?;
        if let Some(encoder) = audio_encoder {
            add_stream(&mut output, encoder.parameters(), encoder.time_base())?;
        } else if let Some(track) = audio {
            add_stream(&mut output, track.parameters.clone(), track.clock)?;
        }
        let mut params = ffmpeg::Dictionary::new();
        params.set(
            "hls_time",
            &format!(
                "{}.{:03}",
                options.segment_duration_ms / 1000,
                options.segment_duration_ms % 1000
            ),
        );
        params.set("hls_list_size", &options.live_window_segments.to_string());
        params.set("hls_delete_threshold", "1");
        params.set("hls_allow_cache", "0");
        params.set(
            "hls_flags",
            "delete_segments+append_list+omit_endlist+program_date_time+temp_file",
        );
        params.set("start_number", "0");
        params.set(
            "hls_segment_filename",
            &format!("{}/segment_%06d.ts", directory.replace('%', "%%")),
        );
        output
            .write_header_with(params)
            .map_err(|_| "hls_header_failed")?;
        let clocks = [
            output.stream(0).map(|stream| stream.time_base()),
            output.stream(1).map(|stream| stream.time_base()),
        ];
        Ok(Self {
            context: output,
            clocks,
        })
    }

    fn write(
        &mut self,
        mut packet: ffmpeg::Packet,
        track: usize,
        source_clock: Rational,
    ) -> Result<()> {
        let clock = self.clocks[track].ok_or("hls_output_failed")?;
        packet.set_stream(track);
        packet.set_position(-1);
        packet.rescale_ts(source_clock, clock);
        packet
            .write_interleaved(&mut self.context)
            .map_err(|_| "hls_write_failed")
    }
}

fn add_stream(
    output: &mut format::context::Output,
    parameters: codec::Parameters,
    clock: Rational,
) -> Result<()> {
    if clock.numerator() <= 0 || clock.denominator() <= 0 {
        return Err("hls_timestamp_invalid");
    }
    let mut stream = output
        .add_stream(ffmpeg::encoder::find(codec::Id::None))
        .map_err(|_| "hls_header_failed")?;
    stream.set_parameters(parameters);
    stream.set_time_base(clock);
    // SAFETY: The new stream owns its codec parameters. The output muxer
    // chooses its own codec tag for the source's actual codec.
    unsafe { (*stream.parameters().as_mut_ptr()).codec_tag = 0 };
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn video_start(delay: i32) -> VideoStart {
        let mut parameters = codec::Parameters::new();
        // SAFETY: This test owns an unopened parameters object.
        unsafe { (*parameters.as_mut_ptr()).video_delay = delay };
        VideoStart::new(&parameters)
    }

    fn packet(pts: Option<i64>, dts: Option<i64>, keyframe: bool) -> ffmpeg::Packet {
        let mut packet = ffmpeg::Packet::copy(&[1, 2, 3]);
        packet.set_pts(pts);
        packet.set_dts(dts);
        packet.set_duration(9000);
        if keyframe {
            packet.set_flags(codec::packet::Flags::KEY);
        }
        packet
    }

    #[test]
    fn retains_complete_untimed_initial_keyframe_until_its_clock_is_known() {
        // Given: An independently decodable keyframe starts a stream without B-frames.
        let mut startup = video_start(0);
        assert!(
            startup
                .accept(packet(None, None, true))
                .iter()
                .all(Option::is_none)
        );

        // When: The immediate next access unit establishes a media clock.
        let [first, second] = startup.accept(packet(Some(9000), Some(9000), false));

        // Then: The worker starts from that same keyframe at the recovered timestamp.
        let first = first.unwrap();
        assert!(first.is_key());
        assert_eq!(first.pts(), Some(0));
        assert_eq!(first.dts(), Some(0));
        assert_eq!(second.unwrap().pts(), Some(9000));
    }

    #[test]
    fn does_not_guess_the_clock_for_reordered_or_conflicting_access_units() {
        // Given: An untimed keyframe with reordering signaled or observed.
        for (delay, next_pts, next_dts, first_dts) in [
            (2, 9000, 9000, None),
            (0, 18000, 9000, None),
            (0, 9000, 9000, Some(3000)),
        ] {
            let mut startup = video_start(delay);
            startup.accept(packet(None, first_dts, true));

            // When: The following access unit cannot establish a consistent keyframe clock.
            let prefix = startup.accept(packet(Some(next_pts), Some(next_dts), false));

            // Then: No incomplete guess starts the window, and the next timed keyframe is accepted.
            assert!(prefix.iter().all(Option::is_none));
            let [frame, following] = startup.accept(packet(Some(27000), Some(18000), true));
            assert_eq!(frame.unwrap().dts(), Some(18000));
            assert!(following.is_none());
        }
    }
}
