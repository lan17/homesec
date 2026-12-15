//! Compressed camera video/audio recording to MP4 through pinned libavformat.
//!
//! The source owns codec discovery, RTP clock mapping, reconnects, and rotation.
//! All packet timestamps supplied here refer to one clip epoch. In particular,
//! callers must preserve distinct presentation/decode timestamps for B-frames.
//! Codec parameters are immutable for a clip; source parameter changes require
//! finalizing it before opening another. Decode is used only to validate
//! that unfamiliar video formats start with an independently playable picture.

use crate::packet::{MAX_PACKET_BYTES, is_annex_b, take_length_prefixed, trimmed_annex_b_nals};
use crate::video_decoder::software_video_decoder;
use ffmpeg::{Rational, Rescale, codec, format, media};
use ffmpeg_next as ffmpeg;
use h264_reader::nal::{
    Nal, RefNal, UnitType,
    pps::PicParameterSet,
    slice::{SliceHeader, SliceHeaderError},
    sps::SeqParameterSet,
};
use h264_reader::rbsp::BitRead;
use std::ffi::{CStr, CString};
use std::fs::{File, OpenOptions};
use std::io::{self, Seek, SeekFrom, Write};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

pub(crate) const COMPLETION_KEY: &CStr = c"org.homesec.completion";
const MAX_EXTRA_BYTES: i32 = 64 * 1024;
const IO_BUFFER_BYTES: usize = 32 * 1024;
const MAX_STREAM_DTS_REGRESSION_MS: i64 = 50;
type Result<T> = std::result::Result<T, &'static str>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Track {
    Video,
    Audio,
}

/// Metadata and packet framing must come from the same source. H.264 AVCC
/// metadata describes length-prefixed packets; Annex B metadata describes
/// Annex B packets. The muxer converts the latter without decoding the video.
pub struct StreamConfig {
    parameters: codec::Parameters,
    time_base: Rational,
    track: Track,
    video: Option<VideoConfig>,
}

impl StreamConfig {
    /// Check optional history before committing anything to the MP4. A damaged
    /// earlier picture must not prevent a clean live start at the next IDR.
    #[cfg_attr(test, allow(dead_code))]
    pub(crate) fn accepts_buffered_video(
        &self,
        packet: &ffmpeg::Packet,
        require_picture: bool,
    ) -> bool {
        let (Some(VideoConfig::H264(config)), Some(data)) = (&self.video, packet.data()) else {
            return false;
        };
        config
            .validate_packet(data, packet.is_key(), require_picture || packet.is_key())
            .is_ok()
    }

    pub fn copy(parameters: codec::Parameters, time_base: Rational) -> Result<Self> {
        if time_base.numerator() <= 0 || time_base.denominator() <= 0 {
            return Err("recording_parameters_invalid");
        }
        // SAFETY: Parameters owns its allocated AVCodecParameters. This borrow
        // cannot outlive it and no pointer is retained or mutated here.
        let raw = unsafe { &*parameters.as_ptr() };
        let codec_id = parameters.id();
        let extra = match raw.extradata_size {
            0 if parameters.medium() == media::Type::Video
                && !matches!(codec_id, codec::Id::H264 | codec::Id::HEVC) =>
            {
                &[]
            }
            // These codecs carry the MP4 configuration in their frame headers.
            0 if matches!(
                codec_id,
                codec::Id::AC3 | codec::Id::EAC3 | codec::Id::MP2 | codec::Id::MP3
            ) =>
            {
                &[]
            }
            size if (1..=MAX_EXTRA_BYTES).contains(&size) && !raw.extradata.is_null() => {
                // SAFETY: The size is positive and bounded, and Parameters owns
                // the non-null allocation for the lifetime of the slice.
                unsafe { std::slice::from_raw_parts(raw.extradata, size as usize) }
            }
            _ => return Err("recording_parameters_invalid"),
        };
        let (track, video) = match (parameters.medium(), codec_id) {
            (media::Type::Video, _) if valid_video_dimensions(raw.width, raw.height) => {
                let validator = match codec_id {
                    codec::Id::H264 => VideoConfig::H264(validate_h264(
                        extra,
                        raw.width as u32,
                        raw.height as u32,
                    )?),
                    codec::Id::HEVC => {
                        VideoConfig::Hevc(HevcConfig::new(parameters.clone(), extra)?)
                    }
                    _ => VideoConfig::DecodeKeyframe(parameters.clone()),
                };
                (Track::Video, Some(validator))
            }
            (
                media::Type::Audio,
                codec::Id::AAC
                | codec::Id::AC3
                | codec::Id::EAC3
                | codec::Id::ALAC
                | codec::Id::MP2
                | codec::Id::MP3,
            ) if raw.sample_rate > 0
                && raw.sample_rate <= 192_000
                && raw.ch_layout.nb_channels > 0
                && raw.ch_layout.nb_channels <= 8 =>
            {
                if codec_id == codec::Id::AAC {
                    match validate_aac(extra, raw.sample_rate, raw.ch_layout.nb_channels) {
                        Err(_) if extra.len() > 2 => {
                            // HE-AAC can describe a different core and output
                            // rate. The pinned decoder validates the full ASC.
                            validate_audio_config(&parameters)?;
                        }
                        result => result?,
                    }
                } else if codec_id == codec::Id::ALAC {
                    validate_audio_config(&parameters)?;
                }
                (Track::Audio, None)
            }
            _ => return Err("unsupported_recording_codec"),
        };
        Ok(Self {
            parameters,
            time_base,
            track,
            video,
        })
    }
}

fn validate_audio_config(parameters: &codec::Parameters) -> Result<()> {
    codec::Context::from_parameters(parameters.clone())
        .and_then(|context| context.decoder().audio())
        .map(|_| ())
        .map_err(|_| "recording_parameters_invalid")
}

/// RTSP SDP parameter sets can be stale even when the negotiated codec is
/// correct. Before publishing source metadata, prefer the complete first IDR's
/// in-band Annex B SPS/PPS. This changes only initial discovery; the recorder
/// still refuses every parameter change after its immutable header is written.
#[cfg_attr(test, allow(dead_code))]
pub fn initial_video_parameters(
    mut parameters: codec::Parameters,
    time_base: Rational,
    packet: &ffmpeg::Packet,
) -> Result<codec::Parameters> {
    let data = packet.data().ok_or("recording_packet_invalid")?;
    if data.is_empty() || data.len() > MAX_PACKET_BYTES || !packet.is_key() {
        return Err("recording_packet_invalid");
    }
    if parameters.id() == codec::Id::HEVC {
        // RTP supplies Annex B. An in-band complete VPS/SPS/PPS trio supersedes
        // stale SDP. Container-demuxed length-prefixed hvcC stays intact.
        if is_annex_b(data) {
            let sets = annex_b_nals(data)?
                .into_iter()
                .filter(|nal| matches!(hevc_type(nal), Ok(32..=34)))
                .collect::<Vec<_>>();
            if [32, 33, 34]
                .iter()
                .all(|kind| sets.iter().any(|nal| hevc_type(nal) == Ok(*kind)))
            {
                replace_annex_b_parameters(&mut parameters, &sets)?;
            }
        }
        return Ok(parameters);
    }
    if parameters.id() != codec::Id::H264 {
        return Ok(parameters);
    }
    let config = StreamConfig::copy(parameters.clone(), time_base)?;
    let Some(VideoConfig::H264(h264)) = config.video else {
        return Err("recording_parameters_invalid");
    };
    // Container-demuxed AVCC packets retain their existing framing/header.
    // The startup correction applies to RTSP's Annex B access units only.
    if h264.length_bytes.is_some() {
        h264.validate_packet(data, true, false)?;
        return Ok(parameters);
    }
    let nals = annex_b_nals(data)?;
    validate_idr_slices(&nals, true)?;
    let sets = nals
        .into_iter()
        .filter(|nal| matches!(nal[0] & 31, 7 | 8))
        .collect::<Vec<_>>();
    if sets.is_empty() {
        return Ok(parameters);
    }
    if !sets.iter().any(|nal| nal[0] & 31 == 7) || !sets.iter().any(|nal| nal[0] & 31 == 8) {
        return Err("recording_parameters_invalid");
    }
    replace_annex_b_parameters(&mut parameters, &sets)?;
    StreamConfig::copy(parameters.clone(), time_base)?;
    Ok(parameters)
}

fn replace_annex_b_parameters(parameters: &mut codec::Parameters, sets: &[&[u8]]) -> Result<()> {
    let length = sets.iter().try_fold(0_usize, |length, nal| {
        length
            .checked_add(4 + nal.len())
            .ok_or("recording_parameters_invalid")
    })?;
    if length > MAX_EXTRA_BYTES as usize {
        return Err("recording_parameters_invalid");
    }
    let mut extra = Vec::with_capacity(length);
    for nal in sets {
        extra.extend_from_slice(&[0, 0, 0, 1]);
        extra.extend_from_slice(nal);
    }
    // SAFETY: Parameters owns its AVCodecParameters; FFmpeg owns both the old
    // allocation and the zero-padded replacement. No borrowed pointer escapes.
    unsafe {
        let raw = &mut *parameters.as_mut_ptr();
        let allocation =
            ffmpeg::ffi::av_mallocz(length + ffmpeg::ffi::AV_INPUT_BUFFER_PADDING_SIZE as usize)
                .cast::<u8>();
        if allocation.is_null() {
            return Err("recording_parameters_invalid");
        }
        std::ptr::copy_nonoverlapping(extra.as_ptr(), allocation, length);
        ffmpeg::ffi::av_free(raw.extradata.cast());
        raw.extradata = allocation;
        raw.extradata_size = length as i32;
    }
    Ok(())
}

/// QuickTime RTP gives ALAC packets a timestamp but no duration. ALAC carries
/// an optional explicit sample count, with a maximum frame length in its atom.
/// Read the same header as the pinned decoder, including shorter final frames.
#[cfg_attr(test, allow(dead_code))] // Also included by the camera-input boundary test.
pub(crate) fn copy_packet_duration(
    packet: &ffmpeg::Packet,
    parameters: &codec::Parameters,
    time_base: Rational,
) -> Result<i64> {
    if packet.duration() != 0 || parameters.id() != codec::Id::ALAC {
        return Ok(packet.duration());
    }
    // SAFETY: Parameters owns this descriptor and its extradata allocation.
    let raw = unsafe { &*parameters.as_ptr() };
    if raw.extradata_size < 16 || raw.extradata.is_null() || raw.sample_rate <= 0 {
        return Err("recording_parameters_invalid");
    }
    // SAFETY: The pointer is non-null and allocation size covers this prefix.
    let extra = unsafe { std::slice::from_raw_parts(raw.extradata, 16) };
    let max_samples = u32::from_be_bytes([extra[12], extra[13], extra[14], extra[15]]);
    let data = packet.data().ok_or("recording_packet_invalid")?;
    let &[a, b, c, ..] = data else {
        return Err("recording_packet_invalid");
    };
    if !matches!(a >> 5, 0 | 1 | 3) {
        return Err("recording_packet_invalid");
    }
    let samples = if c & 0x10 != 0 {
        let &[_, _, _, d, e, f, g, ..] = data else {
            return Err("recording_packet_invalid");
        };
        // Sample count occupies bits 23 through 54 of the compressed frame.
        ((u64::from_be_bytes([0, a, b, c, d, e, f, g]) >> 1) & u64::from(u32::MAX)) as u32
    } else {
        max_samples
    };
    if samples == 0 || samples > max_samples || max_samples > 4096 * 4096 {
        return Err("recording_packet_invalid");
    }
    Ok(i64::from(samples).rescale(Rational(1, raw.sample_rate), time_base))
}

pub struct EncodedPacket<'a> {
    pub track: Track,
    pub data: &'a [u8],
    pub pts: i64,
    pub dts: i64,
    pub duration: i64,
    pub keyframe: bool,
}

#[derive(Debug, PartialEq, Eq)]
pub enum WriteOutcome {
    WaitingForKeyframe,
    Written,
}

struct Stream {
    source_time_base: Rational,
    output_time_base: Rational,
    previous_dts: Option<i64>,
    repaired_dts: bool,
    video: Option<VideoConfig>,
    discard_leading: bool,
}

#[cfg_attr(test, allow(dead_code))]
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub enum DtsPolicy {
    Strict,
    Wallclock,
    CompatibleStream,
}

pub struct Mp4Recorder {
    output: format::context::Output,
    write_failed: Arc<AtomicBool>,
    streams: Vec<Stream>,
    file: Option<File>,
    started: bool,
    dts_policy: DtsPolicy,
    failure: Option<&'static str>,
}

impl Mp4Recorder {
    pub fn create(path: &Path, video: StreamConfig, audio: Option<StreamConfig>) -> Result<Self> {
        validate_tracks(&video, audio.as_ref())?;
        // Existing recordings must never be truncated. FFmpeg writes through
        // this already-open file rather than reopening an operator path.
        let file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(path)
            .map_err(|_| "recording_open_failed")?;
        let sync_file = file.try_clone().map_err(|_| "recording_open_failed")?;
        let mut recorder = Self::from_writer(file, video, audio)?;
        recorder.file = Some(sync_file);
        Ok(recorder)
    }

    fn from_writer(
        writer: impl Write + Seek + Send + 'static,
        video: StreamConfig,
        audio: Option<StreamConfig>,
    ) -> Result<Self> {
        let movie_timescale = validate_tracks(&video, audio.as_ref())?;
        ffmpeg::util::log::set_level(ffmpeg::util::log::Level::Quiet);
        ffmpeg::init().map_err(|_| "recording_muxer_unavailable")?;
        let (io, write_failed) = mp4_stream_io(writer).map_err(|_| "recording_open_failed")?;
        let mut output = format::output_to_stream(io, None, Some("mp4"))
            .map_err(|_| "recording_muxer_unavailable")?;
        let configs = std::iter::once(video).chain(audio);
        let mut streams = Vec::with_capacity(2);
        for config in configs {
            add_mp4_copy_stream(&mut output, config.parameters, config.time_base)
                .map_err(|_| "recording_header_failed")?;
            streams.push(Stream {
                source_time_base: config.time_base,
                output_time_base: config.time_base,
                previous_dts: None,
                repaired_dts: false,
                video: config.video,
                discard_leading: false,
            });
        }
        // MP4 edit-list offsets use the movie clock, whose default 1000Hz
        // rounds AAC offsets by whole milliseconds. A common exact denominator
        // preserves both track clocks, including nonzero camera A/V offsets.
        let mut options = ffmpeg::Dictionary::new();
        options.set("movie_timescale", &movie_timescale.to_string());
        options.set("movflags", "use_metadata_tags");
        output
            .write_header_with(options)
            .map_err(|_| "recording_header_failed")?;
        // The muxer may replace each requested time base while writing headers.
        for (index, stream) in streams.iter_mut().enumerate() {
            stream.output_time_base = output
                .stream(index)
                .ok_or("recording_header_failed")?
                .time_base();
        }
        Ok(Self {
            output,
            write_failed,
            streams,
            file: None,
            started: false,
            dts_policy: DtsPolicy::Strict,
            failure: None,
        })
    }

    #[cfg_attr(test, allow(dead_code))]
    pub fn set_dts_policy(&mut self, policy: DtsPolicy) {
        self.dts_policy = policy;
    }

    pub fn push(&mut self, input: EncodedPacket<'_>) -> Result<WriteOutcome> {
        if input.data.len() > MAX_PACKET_BYTES {
            return Err(*self.failure.get_or_insert("recording_packet_invalid"));
        }
        let mut packet = ffmpeg::Packet::copy(input.data);
        packet.set_pts(Some(input.pts));
        packet.set_dts(Some(input.dts));
        packet.set_duration(input.duration);
        if input.keyframe {
            packet.set_flags(codec::packet::Flags::KEY);
        }
        self.push_packet(input.track, packet)
    }

    /// Encoded AAC packets retain the encoder's priming information.
    pub fn push_packet(&mut self, track: Track, packet: ffmpeg::Packet) -> Result<WriteOutcome> {
        if let Some(error) = self.failure {
            return Err(error);
        }
        let result = self.write_packet(track, packet);
        if let Err(error) = result {
            self.failure = Some(error);
        }
        result
    }

    fn write_packet(&mut self, track: Track, mut packet: ffmpeg::Packet) -> Result<WriteOutcome> {
        let index = match track {
            Track::Video => 0,
            Track::Audio => 1,
        };
        let stream = self
            .streams
            .get_mut(index)
            .ok_or("recording_packet_invalid")?;
        let data = packet.data().ok_or("recording_packet_invalid")?;
        let pts = packet.pts().ok_or("recording_packet_invalid")?;
        let dts = packet.dts().ok_or("recording_packet_invalid")?;
        if data.is_empty() || data.len() > MAX_PACKET_BYTES || packet.duration() <= 0 || pts < dts {
            return Err("recording_packet_invalid");
        }
        let keyframe = packet.is_key();
        if let Some(video) = &stream.video {
            match video {
                VideoConfig::H264(config) => {
                    config.validate_packet(data, keyframe, false)?;
                }
                VideoConfig::Hevc(config) => {
                    let picture = config.validate_packet(data, keyframe)?;
                    if !self.started && keyframe {
                        stream.discard_leading = picture == Some(21);
                        validate_keyframe(&config.parameters, &packet)?;
                    } else if stream.discard_leading {
                        if matches!(picture, Some(8 | 9)) {
                            // RASL pictures may depend on the GOP before the first CRA.
                            return Ok(WriteOutcome::WaitingForKeyframe);
                        }
                        if !matches!(picture, None | Some(6 | 7)) {
                            stream.discard_leading = false;
                        }
                    }
                }
                VideoConfig::DecodeKeyframe(parameters) if !self.started && keyframe => {
                    validate_keyframe(parameters, &packet)?;
                }
                VideoConfig::DecodeKeyframe(_) => {}
            }
        }
        if !self.started {
            if track != Track::Video || !keyframe {
                return Ok(WriteOutcome::WaitingForKeyframe);
            }
            self.started = true;
        }
        packet.rescale_ts(stream.source_time_base, stream.output_time_base);
        let pts = packet.pts().ok_or("recording_timestamp_invalid")?;
        let mut dts = packet.dts().ok_or("recording_timestamp_invalid")?;
        if pts < dts || packet.duration() <= 0 {
            return Err("recording_timestamp_invalid");
        }
        let regression = stream.previous_dts.filter(|previous| dts <= *previous);
        if let Some(previous) = regression {
            let corrected_dts = previous
                .checked_add(1)
                .ok_or("recording_timestamp_invalid")?;
            let pts = match self.dts_policy {
                // Wallclock discovery can produce equal DTS ticks. Match preflight.
                DtsPolicy::Wallclock => pts.max(corrected_dts),
                // A second consecutive regression fails even if it is small.
                DtsPolicy::CompatibleStream if !stream.repaired_dts => {
                    let limit = MAX_STREAM_DTS_REGRESSION_MS.rescale_with(
                        (1, 1_000),
                        stream.output_time_base,
                        ffmpeg::Rounding::Down,
                    );
                    let shift = corrected_dts
                        .checked_sub(dts)
                        .filter(|shift| shift - 1 <= limit)
                        .ok_or("recording_timestamp_invalid")?;
                    // Move only this packet and preserve its composition offset.
                    pts.checked_add(shift)
                        .ok_or("recording_timestamp_invalid")?
                }
                DtsPolicy::Strict | DtsPolicy::CompatibleStream => {
                    return Err("recording_timestamp_invalid");
                }
            };
            dts = corrected_dts;
            packet.set_dts(Some(dts));
            packet.set_pts(Some(pts));
        }
        packet.set_position(-1);
        packet.set_stream(index);
        // MP4 accepts packets in the source's decode order. av_write_frame
        // avoids libavformat's additional interleaving queue: consumers cannot
        // accumulate waiting packets when the other track stalls.
        packet
            .write(&mut self.output)
            .map_err(|_| "recording_write_failed")?;
        stream.previous_dts = Some(dts);
        stream.repaired_dts = regression.is_some();
        flush_output(&mut self.output)?;
        if self.write_failed.load(Ordering::Acquire) {
            return Err("recording_write_failed");
        }
        Ok(WriteOutcome::Written)
    }

    /// The non-fragmented muxer emits these tags in moov during write_trailer.
    #[cfg_attr(test, allow(dead_code))]
    pub(crate) fn set_completion(&mut self, value: &str) -> Result<()> {
        let value = CString::new(value).map_err(|_| "recording_completion_invalid")?;
        // SAFETY: The writer exclusively owns this dictionary. av_dict_set
        // copies the key and value and updates the muxer's own dictionary slot.
        let result = unsafe {
            ffmpeg::ffi::av_dict_set(
                &raw mut (*self.output.as_mut_ptr()).metadata,
                COMPLETION_KEY.as_ptr(),
                value.as_ptr(),
                0,
            )
        };
        if result < 0 {
            return Err("recording_finalize_failed");
        }
        Ok(())
    }

    /// Consume the writer to make finalization explicit and impossible twice.
    /// An owner must only deliver a clip after this returns success. Drop closes
    /// resources but cannot report errors or promise a finalized/playable file.
    pub fn finish(self) -> Result<()> {
        let finalized = finish_mp4(self.output, &self.write_failed);
        let sync = self
            .file
            .as_ref()
            .map_or(Ok(()), |file| file.sync_all())
            .map_err(|_| "recording_finalize_failed");
        if let Some(error) = self.failure {
            return Err(error);
        }
        finalized?;
        sync?;
        if !self.started {
            return Err("recording_no_keyframe");
        }
        Ok(())
    }
}

pub(crate) fn add_mp4_copy_stream(
    output: &mut format::context::Output,
    parameters: codec::Parameters,
    time_base: Rational,
) -> std::result::Result<(), ffmpeg::Error> {
    let mut stream = output.add_stream(codec::encoder::find(codec::Id::None))?;
    stream.set_parameters(parameters);
    stream.set_time_base(time_base);
    // SAFETY: The new output stream owns these mutable parameters. Clear
    // container-specific input tags so the MP4 muxer can select its own.
    unsafe { (*stream.parameters().as_mut_ptr()).codec_tag = 0 };
    Ok(())
}

// libav does not consistently retain failed seeks in AVIOContext.error.
// Retain callback failures until after the output has closed its Rust writer.
struct Mp4Writer<T> {
    inner: T,
    failed: Arc<AtomicBool>,
}

impl<T: Write> Write for Mp4Writer<T> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        let result = self.inner.write(bytes);
        if matches!(&result, Err(error) if error.kind() != io::ErrorKind::Interrupted) {
            self.failed.store(true, Ordering::Release);
        }
        result
    }

    fn flush(&mut self) -> io::Result<()> {
        let result = self.inner.flush();
        if result.is_err() {
            self.failed.store(true, Ordering::Release);
        }
        result
    }
}

impl<T: Seek> Seek for Mp4Writer<T> {
    fn seek(&mut self, position: SeekFrom) -> io::Result<u64> {
        let result = self.inner.seek(position);
        if matches!(&result, Err(error) if error.kind() != io::ErrorKind::Interrupted) {
            self.failed.store(true, Ordering::Release);
        }
        result
    }
}

pub(crate) fn mp4_stream_io(
    writer: impl Write + Seek + Send + 'static,
) -> std::result::Result<(format::context::StreamIo, Arc<AtomicBool>), ffmpeg::Error> {
    let failed = Arc::new(AtomicBool::new(false));
    let writer = Mp4Writer {
        inner: writer,
        failed: Arc::clone(&failed),
    };
    let io = format::context::StreamIo::from_write_seek_with_capacity(writer, IO_BUFFER_BYTES)?;
    Ok((io, failed))
}

pub(crate) fn finish_mp4(
    mut output: format::context::Output,
    write_failed: &AtomicBool,
) -> Result<()> {
    let trailer = output
        .write_trailer()
        .map_err(|_| "recording_finalize_failed");
    let flushed = flush_output(&mut output);
    // StreamIo drops here and flushes the underlying Rust writer.
    drop(output);
    trailer?;
    flushed?;
    if write_failed.load(Ordering::Acquire) {
        return Err("recording_finalize_failed");
    }
    Ok(())
}

/// Explicit flushing exposes errors otherwise lost by AVIO destructor cleanup.
fn flush_output(output: &mut format::context::Output) -> Result<()> {
    // SAFETY: the output owns a live custom AVIOContext for this entire borrow.
    unsafe {
        let io = (*output.as_mut_ptr()).pb;
        if io.is_null() {
            return Err("recording_write_failed");
        }
        ffmpeg::ffi::avio_flush(io);
        if (*io).error < 0 {
            return Err("recording_write_failed");
        }
    }
    Ok(())
}

fn validate_tracks(video: &StreamConfig, audio: Option<&StreamConfig>) -> Result<i32> {
    if video.track != Track::Video || audio.is_some_and(|audio| audio.track != Track::Audio) {
        return Err("recording_parameters_invalid");
    }
    let video_clock = i64::from(video.time_base.denominator());
    let Some(audio) = audio else {
        return Ok(video.time_base.denominator());
    };
    let audio_clock = i64::from(audio.time_base.denominator());
    let (mut left, mut right) = (video_clock, audio_clock);
    while right != 0 {
        (left, right) = (right, left % right);
    }
    let common = (video_clock / left)
        .checked_mul(audio_clock)
        .ok_or("recording_parameters_invalid")?;
    i32::try_from(common).map_err(|_| "recording_parameters_invalid")
}

fn valid_video_dimensions(width: i32, height: i32) -> bool {
    (1..=8192).contains(&width) && (1..=8192).contains(&height)
}

enum VideoConfig {
    H264(H264Config),
    Hevc(HevcConfig),
    DecodeKeyframe(codec::Parameters),
}

fn validate_keyframe(parameters: &codec::Parameters, packet: &ffmpeg::Packet) -> Result<()> {
    let decoder = software_video_decoder(parameters.id()).ok_or("unsupported_recording_codec")?;
    let mut context = codec::Context::from_parameters(parameters.clone())
        .map_err(|_| "recording_parameters_invalid")?
        .decoder();
    context.check(codec::decoder::Check::EXPLODE);
    context.set_threading(codec::threading::Config::count(1));
    let mut decoder = context
        .open_as(decoder)
        .and_then(|opened| opened.video())
        .map_err(|_| "unsupported_recording_codec")?;
    decoder
        .send_packet(packet)
        .map_err(|_| "recording_packet_invalid")?;
    let mut frame = ffmpeg::frame::Video::empty();
    match decoder.receive_frame(&mut frame) {
        Ok(()) => {}
        Err(ffmpeg::Error::Other { errno }) if errno == ffmpeg::error::EAGAIN => {
            decoder.send_eof().map_err(|_| "recording_packet_invalid")?;
            decoder
                .receive_frame(&mut frame)
                .map_err(|_| "recording_packet_invalid")?;
        }
        Err(_) => return Err("recording_packet_invalid"),
    }
    if !valid_video_dimensions(frame.width() as i32, frame.height() as i32) {
        return Err("recording_packet_invalid");
    }
    Ok(())
}

struct HevcConfig {
    parameters: codec::Parameters,
    length_bytes: Option<usize>,
    parameter_sets: Vec<Vec<u8>>,
}

impl HevcConfig {
    fn new(parameters: codec::Parameters, extra: &[u8]) -> Result<Self> {
        let length_bytes = if extra.first() == Some(&1) {
            Some(usize::from(*extra.get(21).ok_or("recording_parameters_invalid")? & 3) + 1)
        } else {
            None
        };
        let nals = if length_bytes.is_some() {
            hvcc_nals(extra)?
        } else {
            annex_b_nals(extra)?
        };
        let mut parameter_sets = Vec::new();
        let mut found = [false; 3];
        for nal in nals {
            if let kind @ 32..=34 = hevc_type(nal)? {
                found[usize::from(kind - 32)] = true;
                parameter_sets.push(nal.to_vec());
            }
        }
        if !found.into_iter().all(|present| present) {
            return Err("recording_parameters_invalid");
        }
        Ok(Self {
            parameters,
            length_bytes,
            parameter_sets,
        })
    }

    fn validate_packet(&self, data: &[u8], keyframe: bool) -> Result<Option<u8>> {
        let nals = match self.length_bytes {
            Some(length_bytes) => length_prefixed_nals(data, length_bytes)?,
            None => annex_b_nals(data)?,
        };
        let mut first_picture = None;
        for nal in nals {
            let kind = hevc_type(nal)?;
            match kind {
                0..=31 if nal[2] & 0x80 != 0 => first_picture = Some(kind),
                32..=34 if !self.parameter_sets.iter().any(|set| set == nal) => {
                    return Err("recording_parameters_changed");
                }
                _ => {}
            }
        }
        if keyframe && !matches!(first_picture, Some(16..=21)) {
            return Err("recording_packet_invalid");
        }
        Ok(first_picture)
    }
}

fn hvcc_nals(extra: &[u8]) -> Result<Vec<&[u8]>> {
    let header = extra.get(..23).ok_or("recording_parameters_invalid")?;
    let mut data = &extra[23..];
    let mut nals = Vec::new();
    for _ in 0..header[22] {
        let array = data.get(..3).ok_or("recording_parameters_invalid")?;
        let count = u16::from_be_bytes([array[1], array[2]]);
        if usize::from(count) + nals.len() > 1024 {
            return Err("recording_parameters_invalid");
        }
        data = &data[3..];
        for _ in 0..count {
            let size = data.get(..2).ok_or("recording_parameters_invalid")?;
            let size = usize::from(u16::from_be_bytes([size[0], size[1]]));
            let nal = data
                .get(2..2 + size)
                .ok_or("recording_parameters_invalid")?;
            nals.push(nal);
            data = &data[2 + size..];
        }
    }
    Ok(nals)
}

fn hevc_type(nal: &[u8]) -> Result<u8> {
    if nal.len() < 3 || nal[0] & 0x80 != 0 || nal[1] & 7 == 0 {
        return Err("recording_packet_invalid");
    }
    Ok((nal[0] >> 1) & 63)
}

struct H264Config {
    length_bytes: Option<usize>,
    parameter_sets: Vec<Vec<u8>>,
    context: h264_reader::Context,
}

impl H264Config {
    /// Valid parameter sets or access unit delimiters alone do not prove a new picture.
    fn validate_packet(&self, data: &[u8], keyframe: bool, require_picture: bool) -> Result<()> {
        let nals = match self.length_bytes {
            Some(length_bytes) => length_prefixed_nals(data, length_bytes)?,
            None => annex_b_nals(data)?,
        };
        validate_idr_slices(&nals, keyframe)?;
        let mut picture = false;
        for nal in nals {
            match nal[0] & 31 {
                1 | 2 | 5 if require_picture => {
                    let unit = RefNal::new(nal, &[], true);
                    let header = unit.header().map_err(|_| "recording_packet_invalid")?;
                    let mut bits = unit.rbsp_bits();
                    picture |= match SliceHeader::from_bits(&self.context, &mut bits, header) {
                        Ok((slice, ..)) => slice.first_mb_in_slice == 0,
                        // h264-reader 0.8 stops at list 1 of an explicit B weight
                        // table. The preceding fields are valid. Stream copy only
                        // needs the primary slice and remaining picture data.
                        Err(SliceHeaderError::UnsupportedSyntax("B frame"))
                            if matches!(bits.has_more_rbsp_data("slice_header"), Ok(true)) =>
                        {
                            starts_picture(&unit)?
                        }
                        Err(_) => return Err("recording_packet_invalid"),
                    };
                }
                7 | 8 if !self.parameter_sets.iter().any(|original| original == nal) => {
                    return Err("recording_parameters_changed");
                }
                _ => {}
            }
        }
        if require_picture && !picture {
            return Err("recording_packet_invalid");
        }
        Ok(())
    }
}

fn starts_picture(nal: &RefNal<'_>) -> Result<bool> {
    nal.rbsp_bits()
        .read_ue("first_mb_in_slice")
        .map(|first_mb| first_mb == 0)
        .map_err(|_| "recording_packet_invalid")
}

fn validate_idr_slices(nals: &[&[u8]], keyframe: bool) -> Result<()> {
    let mut idr = false;
    let mut primary_slice = false;
    for bytes in nals {
        if bytes[0] & 31 != 5 {
            continue;
        }
        idr = true;
        let nal = RefNal::new(bytes, &[], true);
        nal.header().map_err(|_| "recording_packet_invalid")?;
        // Search every slice: valid arbitrary slice order can place the
        // primary slice later. An RTP marker/key flag alone cannot prove it
        // arrived, even when packet sequence numbers remain contiguous.
        primary_slice |= starts_picture(&nal)?;
    }
    if (keyframe || idr) && !primary_slice {
        return Err("recording_packet_invalid");
    }
    Ok(())
}

fn length_prefixed_nals(mut data: &[u8], length_bytes: usize) -> Result<Vec<&[u8]>> {
    let mut nals = Vec::new();
    while !data.is_empty() {
        if nals.len() >= 1024 {
            return Err("recording_packet_invalid");
        }
        nals.push(take_length_prefixed(&mut data, length_bytes).ok_or("recording_packet_invalid")?);
    }
    Ok(nals)
}

fn validate_h264(extra: &[u8], width: u32, height: u32) -> Result<H264Config> {
    let mut length_bytes = None;
    let nals = if extra.first() == Some(&1) {
        // Reuse the existing AVC parser for its fixed-field/length validation.
        h264_reader::avcc::AvcDecoderConfigurationRecord::try_from(extra)
            .map_err(|_| "recording_parameters_invalid")?;
        length_bytes = Some(usize::from(extra[4] & 3) + 1);
        let mut rest = extra.get(6..).ok_or("recording_parameters_invalid")?;
        let mut nals = Vec::new();
        for group in 0..2 {
            let count = if group == 0 {
                extra[5] & 31
            } else {
                let (&count, tail) = rest.split_first().ok_or("recording_parameters_invalid")?;
                rest = tail;
                count
            };
            if count == 0 {
                return Err("recording_parameters_invalid");
            }
            for _ in 0..count {
                nals.push(
                    take_length_prefixed(&mut rest, 2).ok_or("recording_parameters_invalid")?,
                );
            }
        }
        nals
    } else {
        annex_b_nals(extra)?
    };
    let mut context = h264_reader::Context::new();
    for bytes in &nals {
        let nal = RefNal::new(bytes, &[], true);
        if nal
            .header()
            .map_err(|_| "recording_parameters_invalid")?
            .nal_unit_type()
            == UnitType::SeqParameterSet
        {
            let sps = SeqParameterSet::from_bits(nal.rbsp_bits())
                .map_err(|_| "recording_parameters_invalid")?;
            if sps
                .pixel_dimensions()
                .map_err(|_| "recording_parameters_invalid")?
                != (width, height)
            {
                return Err("recording_parameters_invalid");
            }
            context.put_seq_param_set(sps);
        }
    }
    for bytes in &nals {
        let nal = RefNal::new(bytes, &[], true);
        match nal
            .header()
            .map_err(|_| "recording_parameters_invalid")?
            .nal_unit_type()
        {
            UnitType::SeqParameterSet => {}
            UnitType::PicParameterSet => {
                let pps = PicParameterSet::from_bits(&context, nal.rbsp_bits())
                    .map_err(|_| "recording_parameters_invalid")?;
                context.put_pic_param_set(pps);
            }
            _ => return Err("recording_parameters_invalid"),
        }
    }
    if context.sps().next().is_none() || context.pps().next().is_none() {
        return Err("recording_parameters_invalid");
    }
    Ok(H264Config {
        length_bytes,
        context,
        parameter_sets: nals.into_iter().map(<[u8]>::to_vec).collect(),
    })
}

fn annex_b_nals(data: &[u8]) -> Result<Vec<&[u8]>> {
    if !data.is_empty() && !is_annex_b(data) {
        return Err("recording_parameters_invalid");
    }
    let mut nals = Vec::new();
    for nal in trimmed_annex_b_nals(data) {
        if nal.is_empty() || nals.len() >= 1024 {
            return Err("recording_parameters_invalid");
        }
        nals.push(nal);
    }
    Ok(nals)
}

fn validate_aac(extra: &[u8], sample_rate: i32, channels: i32) -> Result<()> {
    if extra.len() < 2 {
        return Err("recording_parameters_invalid");
    }
    // Native eligibility currently covers ordinary AAC-LC raw access units.
    // Extended/object-specific configurations retain compatibility recording.
    let object_type = extra[0] >> 3;
    let frequency = ((extra[0] & 7) << 1) | (extra[1] >> 7);
    let channel_config = (extra[1] >> 3) & 15;
    let rates = [
        96_000, 88_200, 64_000, 48_000, 44_100, 32_000, 24_000, 22_050, 16_000, 12_000, 11_025,
        8_000, 7_350,
    ];
    let counts = [0, 1, 2, 3, 4, 5, 6, 8];
    if object_type != 2 || extra[1] & 7 != 0 {
        return Err("unsupported_recording_codec");
    }
    if rates.get(frequency as usize) != Some(&sample_rate)
        || counts.get(channel_config as usize) != Some(&channels)
    {
        return Err("recording_parameters_invalid");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    struct FailedDisk(Cursor<Vec<u8>>);

    impl Write for FailedDisk {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            if self.0.position().saturating_add(bytes.len() as u64) > 128 {
                return Err(io::Error::from(io::ErrorKind::StorageFull));
            }
            self.0.write(bytes)
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    impl Seek for FailedDisk {
        fn seek(&mut self, position: SeekFrom) -> io::Result<u64> {
            self.0.seek(position)
        }
    }

    #[derive(Clone, Copy)]
    enum FinalizationFault {
        Seek,
        Flush,
        #[cfg(unix)]
        Sync,
    }

    struct FailedFinalization {
        bytes: Cursor<Vec<u8>>,
        fault: FinalizationFault,
    }

    impl Write for FailedFinalization {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            self.bytes.write(bytes)
        }

        fn flush(&mut self) -> io::Result<()> {
            if matches!(self.fault, FinalizationFault::Flush) {
                return Err(io::Error::other("failed to flush the writer"));
            }
            Ok(())
        }
    }

    impl Seek for FailedFinalization {
        fn seek(&mut self, position: SeekFrom) -> io::Result<u64> {
            if matches!(self.fault, FinalizationFault::Seek)
                && matches!(position, SeekFrom::Start(offset) if offset < self.bytes.position())
            {
                return Err(io::Error::other("failed to seek back during finalization"));
            }
            self.bytes.seek(position)
        }
    }

    #[test]
    fn explicit_weighted_b_picture_can_continue_buffered_video() {
        // Given: The 160x120 H.264 fixture's SPS and a PPS selecting explicit B weights.
        let extra = [
            0, 0, 0, 1, 0x67, 0x64, 0, 0x0a, 0xac, 0xd9, 0x42, 0x84, 0x7e, 0x5c, 0x04, 0x40, 0, 0,
            3, 0, 0x40, 0, 0, 6, 3, 0xc4, 0x89, 0x65, 0x80, 0, 0, 0, 1, 0x68, 0xef, 0x4f, 0xcb,
        ];
        let config = validate_h264(&extra, 160, 120).unwrap();
        // When: The first B slice uses default weights for both reference lists.
        let picture = [0, 0, 1, 0x41, 0x9e, 0x41, 0x46, 0x08, 0xef, 0xfc, 0x89];
        // Then: Explicit weighting is valid for stream copy. A cut-off header still fails.
        assert_eq!(config.validate_packet(&picture, false, true), Ok(()));
        assert!(config.validate_packet(&picture[..7], false, true).is_err());
    }

    #[test]
    fn primary_idr_slice_can_follow_other_idr_slices() {
        // Given: Complete slice-header prefixes with first macroblocks 1 then 0.
        let slices = [&[0x65, 0x40][..], &[0x65, 0x80][..]];
        // When: Validating the IDR packet's primary slice across arbitrary slice order.
        let outcome = validate_idr_slices(&slices, true);
        // Then: The primary slice need not be the first NAL in the access unit.
        assert_eq!(outcome, Ok(()));
    }

    #[test]
    fn buffered_io_failure_cannot_report_a_completed_clip() {
        // Given: A disk fails at the output I/O boundary after buffered header creation.
        ffmpeg::init().unwrap();
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/recording/h264-aac-bframes.mp4");
        let mut input = format::input(&path).unwrap();
        let stream = input.stream(0).unwrap();
        let config = StreamConfig::copy(stream.parameters(), stream.time_base()).unwrap();
        let mut recorder =
            Mp4Recorder::from_writer(FailedDisk(Cursor::new(Vec::new())), config, None).unwrap();
        let (_, first) = input.packets().next().unwrap();
        // When: Writing the first keyframe explicitly flushes the native I/O buffer.
        let result = recorder.push(EncodedPacket {
            track: Track::Video,
            data: first.data().unwrap(),
            pts: first.pts().unwrap(),
            dts: first.dts().unwrap(),
            duration: first.duration(),
            keyframe: true,
        });
        // Then: The stable storage failure survives finalization instead of silently losing data.
        assert_eq!(result, Err("recording_write_failed"));
        assert_eq!(recorder.finish(), Err("recording_write_failed"));
    }

    #[test]
    fn failed_trailer_seek_writer_flush_or_file_sync_cannot_report_a_completed_clip() {
        // Given: Real H.264 and a writer which refuses a trailer seek, flush or file sync.
        ffmpeg::init().unwrap();
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/recording/h264-aac-bframes.mp4");
        for fault in [
            FinalizationFault::Seek,
            FinalizationFault::Flush,
            #[cfg(unix)]
            FinalizationFault::Sync,
        ] {
            let mut input = format::input(&path).unwrap();
            let stream = input.stream(0).unwrap();
            let video = StreamConfig::copy(stream.parameters(), stream.time_base()).unwrap();
            let writer = FailedFinalization {
                bytes: Cursor::new(Vec::new()),
                fault,
            };
            let mut recorder = Mp4Recorder::from_writer(writer, video, None).unwrap();
            #[cfg(unix)]
            if matches!(fault, FinalizationFault::Sync) {
                // A socket is a real descriptor on which fsync always fails.
                let (socket, _) = std::os::unix::net::UnixStream::pair().unwrap();
                recorder.file = Some(File::from(std::os::fd::OwnedFd::from(socket)));
            }
            let (_, first) = input.packets().next().unwrap();
            // When: A keyframe reaches the writer and the actual MP4 muxer finalizes it.
            assert_eq!(
                recorder.push(EncodedPacket {
                    track: Track::Video,
                    data: first.data().unwrap(),
                    pts: first.pts().unwrap(),
                    dts: first.dts().unwrap(),
                    duration: first.duration(),
                    keyframe: true,
                }),
                Ok(WriteOutcome::Written)
            );
            recorder.set_completion("test trailer metadata").unwrap();
            // Then: A metadata-bearing trailer still cannot authorize publication after a failure.
            assert_eq!(recorder.finish(), Err("recording_finalize_failed"));
        }
    }
}
