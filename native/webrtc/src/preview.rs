//! Worker-local preview codecs. Source packet clocks stay intact across codecs;
//! transport, packet queues and consumer ownership belong to the shared runtime.
//!
//! Encoder choices are private adapters below. Changing an encoder does not
//! change the source, control protocol, or recording/motion consumers.

use crate::video_decoder::software_video_decoder;
use ffmpeg::{
    ChannelLayout, Error, Rational, Rescale, codec, color, filter, format, frame, picture,
};
use ffmpeg_next as ffmpeg;
use serde::Deserialize;
use std::ops::Range;
use std::sync::Arc;

pub(crate) const VIDEO_CLOCK: Rational = Rational(1, 90_000);
const AUDIO_CLOCK: Rational = Rational(1, 48_000);
const MAX_PACKET_BYTES: usize = 2 * 1024 * 1024;
const MAX_AUDIO_PACKET_BYTES: usize = 4000;
const MAX_DECODED_FRAMES: usize = 16;
const MAX_OUTPUT_PACKETS: usize = 64;
const MAX_PIXELS: i64 = 8192 * 8192;
const MAX_AUDIO_SAMPLES: i64 = 8192;
const OPUS_SAMPLES: usize = 960;
// Larger source gaps start a new resampling interval instead of allocating silence.
const MAX_AUDIO_GAP_SAMPLES: i64 = 4800; // 100ms at 48kHz
type Result<T> = std::result::Result<T, &'static str>;

pub struct EncodedVideo {
    /// Presentation time in 90 kHz ticks, including the original source offset.
    pub timestamp: i64,
    pub keyframe: bool,
    /// Annex B, with SPS/PPS repeated before each IDR.
    pub data: Arc<[u8]>,
}

pub struct EncodedAudio {
    /// Presentation time in 48 kHz ticks, including encoder lookahead.
    pub timestamp: i64,
    pub data: Arc<[u8]>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct VideoShape {
    width: u32,
    height: u32,
    format: format::Pixel,
    aspect: Rational,
    color_space: color::Space,
    color_range: color::Range,
    color_primaries: color::Primaries,
    color_transfer: color::TransferCharacteristic,
}

struct VideoEncoding {
    shape: VideoShape,
    graph: filter::Graph,
    encoder: H264Encoder,
}

#[derive(Clone, Copy, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub(crate) enum HlsVideoMode {
    Copy,
    Libx264,
    H264Vaapi,
    H264Nvenc,
    H264Videotoolbox,
    H264Qsv,
}

impl HlsVideoMode {
    fn encoder_name(self) -> &'static str {
        match self {
            Self::Copy => unreachable!("copy is not an encoder"),
            Self::Libx264 => "libx264",
            Self::H264Vaapi => "h264_vaapi",
            Self::H264Nvenc => "h264_nvenc",
            Self::H264Videotoolbox => "h264_videotoolbox",
            Self::H264Qsv => "h264_qsv",
        }
    }

    fn pixel_format(self) -> format::Pixel {
        match self {
            Self::H264Vaapi | Self::H264Qsv => format::Pixel::NV12,
            _ => format::Pixel::YUV420P,
        }
    }
}

pub(crate) struct HlsVideoOptions {
    pub mode: HlsVideoMode,
    pub device: Option<String>,
    pub keyframe_interval: i64,
}

pub struct VideoTranscoder {
    decoder: codec::decoder::Video,
    source_clock: Rational,
    encoding: Option<VideoEncoding>,
    hls: Option<HlsVideoOptions>,
    previous_dts: Option<i64>,
    previous_frame: Option<i64>,
}

impl VideoTranscoder {
    pub fn new(parameters: codec::Parameters, time_base: Rational) -> Result<Self> {
        Self::open(parameters, time_base, None)
    }

    pub(crate) fn for_hls(
        parameters: codec::Parameters,
        time_base: Rational,
        options: HlsVideoOptions,
    ) -> Result<Self> {
        if options.mode == HlsVideoMode::Copy || options.keyframe_interval <= 0 {
            return Err("invalid_hls_options");
        }
        Self::open(parameters, time_base, Some(options))
    }

    fn open(
        parameters: codec::Parameters,
        time_base: Rational,
        hls: Option<HlsVideoOptions>,
    ) -> Result<Self> {
        valid_clock(time_base)?;
        if parameters.medium() != ffmpeg::media::Type::Video {
            return Err("unsupported_preview_codec");
        }
        initialize()?;
        let decoder = software_video_decoder(parameters.id()).ok_or("unsupported_preview_codec")?;
        let mut context = codec::Context::from_parameters(parameters)
            .map_err(|_| "preview_decoder_unavailable")?
            .decoder();
        context.set_packet_time_base(VIDEO_CLOCK);
        context.set_threading(codec::threading::Config {
            kind: codec::threading::Type::Slice,
            count: 1,
        });
        // SAFETY: This owned decoder context is not open or shared yet. Bound
        // allocations inside libavcodec before decoding untrusted dimensions.
        unsafe { (*context.as_mut_ptr()).max_pixels = MAX_PIXELS };
        let decoder = context
            .open_as(decoder)
            .and_then(|opened| opened.video())
            .map_err(|_| "preview_decoder_unavailable")?;
        Ok(Self {
            decoder,
            source_clock: time_base,
            encoding: None,
            hls,
            previous_dts: None,
            previous_frame: None,
        })
    }

    pub(crate) fn parameters(&self) -> Option<codec::Parameters> {
        self.encoding
            .as_ref()
            .map(|encoding| codec::Parameters::from(&encoding.encoder.encoder))
    }

    pub fn push(&mut self, input: &ffmpeg::Packet) -> Result<Vec<EncodedVideo>> {
        let packet = packet_on_clock(input, self.source_clock, VIDEO_CLOCK)?;
        let dts = packet.dts().ok_or("preview_timestamp_invalid")?;
        if self.hls.is_some() && self.previous_dts.is_some_and(|previous| dts < previous) {
            return Err("preview_timestamp_invalid");
        }
        self.previous_dts = Some(dts);
        self.decoder
            .send_packet(&packet)
            .map_err(|_| "preview_decode_failed")?;
        let mut output = Vec::new();
        self.receive(&mut output)?;
        Ok(output)
    }

    fn receive(&mut self, output: &mut Vec<EncodedVideo>) -> Result<()> {
        let mut decoded = frame::Video::empty();
        for _ in 0..MAX_DECODED_FRAMES {
            match self.decoder.receive_frame(&mut decoded) {
                Ok(()) => {
                    let pts = decoded
                        .timestamp()
                        .or(decoded.pts())
                        .ok_or("preview_timestamp_invalid")?;
                    // Decode even late pictures so future reference frames remain valid.
                    // WebRTC resumes when the source passes the last presented picture.
                    if let Some(previous) = self.previous_frame
                        && pts <= previous
                    {
                        if self.hls.is_some() && pts < previous {
                            return Err("preview_timestamp_invalid");
                        }
                        continue;
                    }
                    self.previous_frame = Some(pts);
                    decoded.set_pts(Some(pts));
                    self.process(&decoded, output)?;
                }
                Err(error) if drained(error) => return Ok(()),
                Err(_) => return Err("preview_decode_failed"),
            }
        }
        Err("preview_decode_overflow")
    }

    fn process(&mut self, decoded: &frame::Video, output: &mut Vec<EncodedVideo>) -> Result<()> {
        let shape = VideoShape {
            width: decoded.width(),
            height: decoded.height(),
            format: decoded.format(),
            aspect: ratio_or(decoded.aspect_ratio(), Rational(1, 1)),
            color_space: decoded.color_space(),
            color_range: decoded.color_range(),
            color_primaries: decoded.color_primaries(),
            color_transfer: decoded.color_transfer_characteristic(),
        };
        if shape.width == 0
            || shape.height == 0
            || shape.width > 8192
            || shape.height > 8192
            || !shape.width.is_multiple_of(2)
            || !shape.height.is_multiple_of(2)
            || shape.format == format::Pixel::None
        {
            return Err("preview_shape_invalid");
        }
        match &self.encoding {
            Some(encoding) if encoding.shape != shape => {
                return Err("preview_parameters_changed");
            }
            None => {
                // A camera may omit timing information from its SPS. Use a
                // nominal encoder rate while preserving the actual packet PTS.
                let frame_rate = self
                    .decoder
                    .frame_rate()
                    .filter(|rate| rate.numerator() > 0 && rate.denominator() > 0)
                    .unwrap_or(Rational(25, 1));
                self.encoding = Some(VideoEncoding::new(shape, frame_rate, self.hls.as_ref())?);
            }
            _ => {}
        }
        let encoding = self.encoding.as_mut().ok_or("preview_encode_failed")?;
        encoding
            .graph
            .get("in")
            .ok_or("preview_prepare_failed")?
            .source()
            .add(decoded)
            .map_err(|_| "preview_prepare_failed")?;
        let mut prepared = frame::Video::empty();
        for _ in 0..MAX_DECODED_FRAMES {
            match encoding
                .graph
                .get("out")
                .ok_or("preview_prepare_failed")?
                .sink()
                .frame(&mut prepared)
            {
                Ok(()) => encoding.encoder.push(&mut prepared, output)?,
                Err(error) if drained(error) => return Ok(()),
                Err(_) => return Err("preview_prepare_failed"),
            }
        }
        Err("preview_prepare_overflow")
    }

    #[cfg(test)]
    fn finish(&mut self) -> Result<Vec<EncodedVideo>> {
        let mut output = Vec::new();
        self.decoder
            .send_eof()
            .map_err(|_| "preview_decode_failed")?;
        self.receive(&mut output)?;
        if let Some(encoding) = &mut self.encoding {
            encoding
                .encoder
                .encoder
                .send_eof()
                .map_err(|_| "preview_encode_failed")?;
            encoding.encoder.drain(&mut output)?;
        }
        Ok(output)
    }
}

impl VideoEncoding {
    fn new(shape: VideoShape, rate: Rational, hls: Option<&HlsVideoOptions>) -> Result<Self> {
        let mut graph = filter::Graph::new();
        // SAFETY: This private graph is not configured or shared yet.
        unsafe { (*graph.as_mut_ptr()).nb_threads = 1 };
        let mut arguments = format!(
            "video_size={}x{}:pix_fmt={}:time_base=1/90000:pixel_aspect={}",
            shape.width,
            shape.height,
            ffmpeg::ffi::AVPixelFormat::from(shape.format) as i32,
            shape.aspect,
        );
        if shape.color_space != color::Space::Unspecified {
            arguments.push_str(&format!(
                ":colorspace={}",
                ffmpeg::ffi::AVColorSpace::from(shape.color_space) as i32
            ));
        }
        if shape.color_range != color::Range::Unspecified {
            arguments.push_str(&format!(
                ":range={}",
                ffmpeg::ffi::AVColorRange::from(shape.color_range) as i32
            ));
        }
        add_filter(&mut graph, "buffer", "in", &arguments)?;
        add_filter(&mut graph, "buffersink", "out", "")?;
        let pixel_format = hls.map_or(format::Pixel::YUV420P, |options| {
            options.mode.pixel_format()
        });
        let name = pixel_format
            .descriptor()
            .ok_or("preview_prepare_failed")?
            .name();
        let mut output = shape;
        let mut filters = format!("format=pix_fmts={name}");
        if hls.is_none() {
            (output.width, output.height) = preview_dimensions(shape.width, shape.height, rate)?;
            if (output.width, output.height) != (shape.width, shape.height) {
                filters = format!("scale={}:{},{filters}", output.width, output.height);
                // Match the scale filter's pixel aspect ratio after even-pixel rounding.
                output.aspect = shape.aspect
                    * Rational(
                        (shape.width * output.height) as i32,
                        (shape.height * output.width) as i32,
                    );
            }
        }
        graph
            .output("in", 0)
            .and_then(|parser| parser.input("out", 0))
            .and_then(|parser| parser.parse(&filters))
            .map_err(|_| "preview_prepare_failed")?;
        graph.validate().map_err(|_| "preview_prepare_failed")?;
        let encoder = H264Encoder::new(output, rate, pixel_format, hls)?;
        Ok(Self {
            shape,
            graph,
            encoder,
        })
    }
}

/// Keep every camera timestamp. Fit the spatial resolution to the WebRTC
/// receiver's level-3.1 frame size and macroblocks-per-second limits instead.
fn preview_dimensions(width: u32, height: u32, frame_rate: Rational) -> Result<(u32, u32)> {
    let rate = Some((
        frame_rate.denominator() as u32,
        frame_rate.numerator() as u32,
    ));
    let fits = |size| crate::rtsp::validate_level(0x42e01f, size, rate).is_ok();
    if fits((width, height)) {
        return Ok((width, height));
    }

    // Find the largest even size with the source proportions that fits the profile.
    let long_side = width.max(height);
    let dimensions = |pairs: u32| {
        let scale = |side: u32| 2 * (side * pairs / long_side).max(1);
        (scale(width), scale(height))
    };
    let mut lower = 0;
    let mut upper = long_side / 2;
    while lower + 1 < upper {
        let mid = (lower + upper) / 2;
        if fits(dimensions(mid)) {
            lower = mid;
        } else {
            upper = mid;
        }
    }
    if lower == 0 {
        return Err("unsupported_codec");
    }
    Ok(dimensions(lower))
}

/// Keep encoder selection and keyframe policy in this private adapter.
struct H264Encoder {
    encoder: codec::encoder::video::Encoder,
    vaapi_frames: Option<crate::hls_hardware::VaapiFrames>,
    keyframe_interval: i64,
    next_idr: Option<i64>,
    previous_output: Option<i64>,
}

impl H264Encoder {
    fn new(
        shape: VideoShape,
        rate: Rational,
        pixel_format: format::Pixel,
        hls: Option<&HlsVideoOptions>,
    ) -> Result<Self> {
        let mode = hls.map_or(HlsVideoMode::Libx264, |options| options.mode);
        let implementation = ffmpeg::encoder::find_by_name(mode.encoder_name())
            .ok_or("preview_encoder_unavailable")?;
        let mut encoder = codec::Context::new_with_codec(implementation)
            .encoder()
            .video()
            .map_err(|_| "preview_encoder_unavailable")?;
        encoder.set_width(shape.width);
        encoder.set_height(shape.height);
        encoder.set_format(pixel_format);
        encoder.set_aspect_ratio(shape.aspect);
        encoder.set_colorspace(shape.color_space);
        encoder.set_color_range(shape.color_range);
        encoder.set_color_primaries(shape.color_primaries);
        encoder.set_color_transfer_characteristic(shape.color_transfer);
        encoder.set_time_base(VIDEO_CLOCK);
        encoder.set_frame_rate(Some(rate));
        encoder.set_max_b_frames(0);
        encoder.set_threading(codec::threading::Config::count(1));
        let mut options = ffmpeg::Dictionary::new();
        if mode == HlsVideoMode::Libx264 {
            options.set("preset", "veryfast");
            options.set("tune", "zerolatency");
            if hls.is_none() {
                options.set("profile", "baseline");
            }
            options.set("sc_threshold", "0");
            options.set("forced-idr", "1");
            options.set("x264-params", "repeat-headers=1:annexb=1");
        }
        if mode == HlsVideoMode::H264Nvenc {
            options.set("forced-idr", "1");
        }
        let vaapi_frames = if mode == HlsVideoMode::H264Vaapi {
            Some(crate::hls_hardware::VaapiFrames::attach(
                &mut encoder,
                hls.and_then(|options| options.device.as_deref()),
            )?)
        } else {
            None
        };
        let encoder = encoder
            .open_as_with(implementation, options)
            .map_err(|_| "preview_encoder_unavailable")?;
        Ok(Self {
            encoder,
            vaapi_frames,
            keyframe_interval: hls.map_or(90_000, |options| options.keyframe_interval),
            next_idr: None,
            previous_output: None,
        })
    }

    fn push(&mut self, prepared: &mut frame::Video, output: &mut Vec<EncodedVideo>) -> Result<()> {
        let pts = prepared.pts().ok_or("preview_timestamp_invalid")?;
        if self.next_idr.is_none_or(|deadline| pts >= deadline) {
            prepared.set_kind(picture::Type::I);
            self.next_idr = Some(
                pts.checked_add(self.keyframe_interval)
                    .ok_or("preview_timestamp_invalid")?,
            );
        } else {
            prepared.set_kind(picture::Type::None);
        }
        let frame = self
            .vaapi_frames
            .as_ref()
            .map(|frames| frames.upload(prepared))
            .transpose()?;
        self.encoder
            .send_frame(frame.as_ref().unwrap_or(prepared))
            .map_err(|_| "preview_encode_failed")?;
        self.drain(output)
    }

    fn drain(&mut self, output: &mut Vec<EncodedVideo>) -> Result<()> {
        let mut packet = ffmpeg::Packet::empty();
        loop {
            match self.encoder.receive_packet(&mut packet) {
                Ok(()) => {
                    if output.len() >= MAX_OUTPUT_PACKETS || packet.size() > MAX_PACKET_BYTES {
                        return Err("preview_encode_overflow");
                    }
                    let timestamp = packet.pts().ok_or("preview_timestamp_invalid")?;
                    if self
                        .previous_output
                        .is_some_and(|previous| timestamp <= previous)
                    {
                        return Err("preview_timestamp_invalid");
                    }
                    self.previous_output = Some(timestamp);
                    let data = packet
                        .data()
                        .filter(|data| !data.is_empty())
                        .ok_or("preview_encode_failed")?;
                    output.push(EncodedVideo {
                        timestamp,
                        keyframe: packet.is_key(),
                        data: Arc::from(data),
                    });
                }
                Err(error) if drained(error) => return Ok(()),
                Err(_) => return Err("preview_encode_failed"),
            }
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct AudioShape {
    rate: u32,
    format: format::Sample,
    layout: ChannelLayout,
}

struct AudioPreparation {
    shape: AudioShape,
    graph: filter::Graph,
}

pub struct AudioTranscoder {
    decoder: codec::decoder::Audio,
    source_clock: Rational,
    preparation: Option<AudioPreparation>,
    encoder: OpusEncoder,
    previous_frame: Option<Range<i64>>,
}

impl AudioTranscoder {
    pub fn new(parameters: codec::Parameters, time_base: Rational) -> Result<Self> {
        valid_clock(time_base)?;
        if parameters.medium() != ffmpeg::media::Type::Audio
            || codec::decoder::find(parameters.id()).is_none()
        {
            return Err("unsupported_preview_audio_codec");
        }
        // SAFETY: Read scalar metadata from the owned parameters before opening
        // a codec. Channel count and rate limit decoder/filter allocation.
        let raw = unsafe { &*parameters.as_ptr() };
        if !(8000..=192000).contains(&raw.sample_rate)
            || !(1..=8).contains(&raw.ch_layout.nb_channels)
        {
            return Err("preview_audio_shape_invalid");
        }
        initialize()?;
        let mut context = codec::Context::from_parameters(parameters)
            .map_err(|_| "preview_audio_decoder_unavailable")?
            .decoder();
        context.set_packet_time_base(AUDIO_CLOCK);
        context.set_threading(codec::threading::Config::count(1));
        // SAFETY: Own the unopened context; libavcodec checks this before
        // allocating a decoded frame from an untrusted compressed packet.
        unsafe { (*context.as_mut_ptr()).max_samples = MAX_AUDIO_SAMPLES };
        let decoder = context
            .audio()
            .map_err(|_| "preview_audio_decoder_unavailable")?;
        let encoder = OpusEncoder::new()?;
        Ok(Self {
            decoder,
            source_clock: time_base,
            preparation: None,
            encoder,
            previous_frame: None,
        })
    }

    pub fn push(&mut self, input: &ffmpeg::Packet) -> Result<Vec<EncodedAudio>> {
        let packet = packet_on_clock(input, self.source_clock, AUDIO_CLOCK)?;
        self.decoder
            .send_packet(&packet)
            .map_err(|_| "preview_audio_decode_failed")?;
        let mut output = Vec::new();
        let mut decoded = frame::Audio::empty();
        for _ in 0..MAX_DECODED_FRAMES {
            match self.decoder.receive_frame(&mut decoded) {
                Ok(()) => self.process(&mut decoded, &mut output)?,
                Err(error) if drained(error) => return Ok(output),
                Err(_) => return Err("preview_audio_decode_failed"),
            }
        }
        Err("preview_audio_decode_overflow")
    }

    fn process(
        &mut self,
        decoded: &mut frame::Audio,
        output: &mut Vec<EncodedAudio>,
    ) -> Result<()> {
        let timestamp = decoded
            .timestamp()
            .or(decoded.pts())
            .ok_or("preview_timestamp_invalid")?;
        decoded.set_pts(Some(timestamp));
        if decoded.samples() == 0
            || decoded.samples() > MAX_AUDIO_SAMPLES as usize
            || !(8000..=192000).contains(&decoded.rate())
            || !(1..=8).contains(&decoded.channels())
            || decoded.format() == format::Sample::None
        {
            return Err("preview_audio_shape_invalid");
        }
        if decoded.channel_layout().is_empty() {
            decoded.set_channel_layout(ChannelLayout::default(i32::from(decoded.channels())));
        }
        let shape = AudioShape {
            rate: decoded.rate(),
            format: decoded.format(),
            layout: decoded.channel_layout(),
        };
        let previous = self.previous_frame.as_ref();
        let gap = previous
            .is_some_and(|previous| timestamp.saturating_sub(previous.end) > MAX_AUDIO_GAP_SAMPLES);
        match &self.preparation {
            Some(preparation) if preparation.shape != shape => {
                return Err("preview_parameters_changed");
            }
            // This interval already has audio. Keep the last accepted timestamp
            // so later samples rejoin the same timeline as video.
            Some(_) if previous.is_some_and(|previous| timestamp <= previous.start) => {
                return Ok(());
            }
            Some(_) if !gap => {}
            _ => self.preparation = Some(AudioPreparation::new(shape)?),
        }
        let duration =
            (decoded.samples() as i64).rescale(Rational(1, shape.rate as i32), AUDIO_CLOCK);
        self.previous_frame = Some(
            timestamp
                ..timestamp
                    .checked_add(duration)
                    .ok_or("preview_timestamp_invalid")?,
        );
        let preparation = self
            .preparation
            .as_mut()
            .ok_or("preview_audio_prepare_failed")?;
        preparation
            .graph
            .get("in")
            .ok_or("preview_audio_prepare_failed")?
            .source()
            .add(decoded)
            .map_err(|_| "preview_audio_prepare_failed")?;
        let mut prepared = frame::Audio::empty();
        for _ in 0..MAX_OUTPUT_PACKETS {
            match preparation
                .graph
                .get("out")
                .ok_or("preview_audio_prepare_failed")?
                .sink()
                .frame(&mut prepared)
            {
                Ok(()) => {
                    if output.len() >= MAX_OUTPUT_PACKETS {
                        return Err("preview_audio_encode_overflow");
                    }
                    self.encoder.push(&prepared, output)?;
                }
                Err(error) if drained(error) => return Ok(()),
                Err(_) => return Err("preview_audio_prepare_failed"),
            }
        }
        Err("preview_audio_prepare_overflow")
    }
}

impl AudioPreparation {
    fn new(shape: AudioShape) -> Result<Self> {
        let mut graph = filter::Graph::new();
        // SAFETY: This private graph is not configured or shared yet.
        unsafe { (*graph.as_mut_ptr()).nb_threads = 1 };
        let arguments = format!(
            "time_base=1/48000:sample_rate={}:sample_fmt={}:channel_layout=0x{:x}",
            shape.rate,
            shape.format.name(),
            shape.layout.bits()
        );
        add_filter(&mut graph, "abuffer", "in", &arguments)?;
        add_filter(&mut graph, "abuffersink", "out", "")?;
        graph
            .output("in", 0)
            .and_then(|parser| parser.input("out", 0))
            .and_then(|parser| {
                // Anchor the first output sample to the camera PTS, then pace complete
                // Opus frames by sample count as the resampler compensates source jitter.
                parser
                    .parse("aresample=48000:async=1,aformat=sample_fmts=flt:channel_layouts=stereo")
            })
            .map_err(|_| "preview_audio_prepare_failed")?;
        graph
            .validate()
            .map_err(|_| "preview_audio_prepare_failed")?;
        graph
            .get("out")
            .ok_or("preview_audio_prepare_failed")?
            .sink()
            .set_frame_size(OPUS_SAMPLES as u32);
        Ok(Self { shape, graph })
    }
}

/// Opus-specific settings remain private, like the H.264 adapter above.
struct OpusEncoder {
    encoder: codec::encoder::audio::Encoder,
    previous_output: Option<i64>,
}

impl OpusEncoder {
    fn new() -> Result<Self> {
        let implementation =
            ffmpeg::encoder::find_by_name("libopus").ok_or("preview_audio_encoder_unavailable")?;
        let mut encoder = codec::Context::new_with_codec(implementation)
            .encoder()
            .audio()
            .map_err(|_| "preview_audio_encoder_unavailable")?;
        encoder.set_rate(48_000);
        encoder.set_channel_layout(ChannelLayout::STEREO);
        encoder.set_format(format::Sample::F32(format::sample::Type::Packed));
        encoder.set_bit_rate(64_000);
        encoder.set_time_base(AUDIO_CLOCK);
        let mut options = ffmpeg::Dictionary::new();
        options.set("application", "lowdelay");
        options.set("frame_duration", "20");
        let encoder = encoder
            .open_as_with(implementation, options)
            .map_err(|_| "preview_audio_encoder_unavailable")?;
        if encoder.frame_size() != OPUS_SAMPLES as u32 {
            return Err("preview_audio_encoder_unavailable");
        }
        Ok(Self {
            encoder,
            previous_output: None,
        })
    }

    fn push(&mut self, frame: &frame::Audio, output: &mut Vec<EncodedAudio>) -> Result<()> {
        if frame.samples() != OPUS_SAMPLES || frame.pts().is_none() {
            return Err("preview_audio_frame_invalid");
        }
        self.encoder
            .send_frame(frame)
            .map_err(|_| "preview_audio_encode_failed")?;
        let mut packet = ffmpeg::Packet::empty();
        loop {
            match self.encoder.receive_packet(&mut packet) {
                Ok(()) => {
                    if output.len() >= MAX_OUTPUT_PACKETS || packet.size() > MAX_AUDIO_PACKET_BYTES
                    {
                        return Err("preview_audio_encode_overflow");
                    }
                    let timestamp = packet.pts().ok_or("preview_timestamp_invalid")?;
                    if self
                        .previous_output
                        .is_some_and(|previous| timestamp <= previous)
                    {
                        return Err("preview_timestamp_invalid");
                    }
                    self.previous_output = Some(timestamp);
                    let data = packet
                        .data()
                        .filter(|data| !data.is_empty())
                        .ok_or("preview_audio_encode_failed")?;
                    output.push(EncodedAudio {
                        timestamp,
                        data: Arc::from(data),
                    });
                }
                Err(error) if drained(error) => return Ok(()),
                Err(_) => return Err("preview_audio_encode_failed"),
            }
        }
    }
}

fn initialize() -> Result<()> {
    ffmpeg::util::log::set_level(ffmpeg::util::log::Level::Quiet);
    ffmpeg::init().map_err(|_| "preview_decoder_unavailable")
}

fn valid_clock(clock: Rational) -> Result<()> {
    if clock.numerator() <= 0 || clock.denominator() <= 0 {
        return Err("preview_timestamp_invalid");
    }
    Ok(())
}

fn packet_on_clock(
    input: &ffmpeg::Packet,
    source: Rational,
    destination: Rational,
) -> Result<ffmpeg::Packet> {
    if input.size() == 0 || input.size() > MAX_PACKET_BYTES {
        return Err("preview_packet_invalid");
    }
    if input.pts().is_none() || input.dts().is_none() {
        return Err("preview_timestamp_invalid");
    }
    let mut packet = input.clone();
    packet.rescale_ts(source, destination);
    Ok(packet)
}

fn ratio_or(value: Rational, fallback: Rational) -> Rational {
    if value.numerator() > 0 && value.denominator() > 0 {
        value
    } else {
        fallback
    }
}

fn add_filter(
    graph: &mut filter::Graph,
    name: &str,
    instance: &str,
    arguments: &str,
) -> Result<()> {
    graph
        .add(
            &filter::find(name).ok_or("preview_prepare_unavailable")?,
            instance,
            arguments,
        )
        .map_err(|_| "preview_prepare_failed")?;
    Ok(())
}

fn drained(error: Error) -> bool {
    matches!(
        error,
        Error::Eof
            | Error::Other {
                errno: ffmpeg::error::EAGAIN
            }
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn fixture() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/recording/h264-aac-bframes.mp4")
    }

    fn packets(kind: ffmpeg::media::Type) -> (codec::Parameters, Rational, Vec<ffmpeg::Packet>) {
        let mut input = ffmpeg::format::input(&fixture()).unwrap();
        let stream = input
            .streams()
            .find(|stream| stream.parameters().medium() == kind)
            .unwrap();
        let index = stream.index();
        let parameters = stream.parameters();
        let clock = stream.time_base();
        let packets = input
            .packets()
            .filter(|(stream, _)| stream.index() == index)
            .map(|(_, packet)| packet)
            .collect();
        (parameters, clock, packets)
    }

    fn offset(packet: &mut ffmpeg::Packet, clock: Rational, seconds: i64) {
        let ticks = seconds.rescale(Rational(1, 1), clock);
        packet.set_pts(packet.pts().map(|pts| pts + ticks));
        packet.set_dts(packet.dts().map(|dts| dts + ticks));
    }

    fn assert_video_decodes(encoded: &[EncodedVideo]) {
        let implementation = ffmpeg::decoder::find(codec::Id::H264).unwrap();
        let mut decoder = codec::Context::new_with_codec(implementation)
            .decoder()
            .video()
            .unwrap();
        let mut count = 0;
        for encoded in encoded {
            let mut packet = ffmpeg::Packet::copy(&encoded.data);
            packet.set_pts(Some(encoded.timestamp));
            packet.set_dts(Some(encoded.timestamp));
            decoder.send_packet(&packet).unwrap();
            let mut decoded = frame::Video::empty();
            while decoder.receive_frame(&mut decoded).is_ok() {
                assert_eq!((decoded.width(), decoded.height()), (160, 120));
                count += 1;
            }
        }
        decoder.send_eof().unwrap();
        let mut decoded = frame::Video::empty();
        while decoder.receive_frame(&mut decoded).is_ok() {
            count += 1;
        }
        assert_eq!(count, encoded.len());
    }

    fn assert_audio_decodes(parameters: codec::Parameters, encoded: &[EncodedAudio]) {
        let mut decoder = codec::Context::from_parameters(parameters)
            .unwrap()
            .decoder()
            .audio()
            .unwrap();
        let mut samples = 0;
        for encoded in encoded {
            let mut packet = ffmpeg::Packet::copy(&encoded.data);
            packet.set_pts(Some(encoded.timestamp));
            packet.set_dts(Some(encoded.timestamp));
            decoder.send_packet(&packet).unwrap();
            let mut decoded = frame::Audio::empty();
            while decoder.receive_frame(&mut decoded).is_ok() {
                assert_eq!(decoded.channels(), 2);
                assert_eq!(decoded.rate(), 48_000);
                assert!(decoded.samples() <= OPUS_SAMPLES);
                samples += decoded.samples();
            }
        }
        assert!(samples > OPUS_SAMPLES * 3);
    }

    fn g711_parameters(id: codec::Id) -> codec::Parameters {
        let mut parameters = codec::Parameters::new();
        // SAFETY: The fresh owned parameters have no extradata or allocated
        // layout. These scalar fields describe the synthetic protocol fixture.
        unsafe {
            let raw = &mut *parameters.as_mut_ptr();
            raw.codec_type = ffmpeg::ffi::AVMediaType::AVMEDIA_TYPE_AUDIO;
            raw.codec_id = id.into();
            raw.sample_rate = 8000;
            raw.ch_layout = ChannelLayout::MONO.into();
        }
        parameters
    }

    fn g711_packet(timestamp: i64) -> ffmpeg::Packet {
        let bytes: Vec<u8> = (0..160)
            .map(|index| if index % 16 < 8 { 0x80 } else { 0x00 })
            .collect();
        let mut packet = ffmpeg::Packet::copy(&bytes);
        packet.set_pts(Some(timestamp));
        packet.set_dts(Some(timestamp));
        packet.set_duration(160);
        packet
    }

    #[test]
    fn hd_preview_scales_to_a_decodable_profile_while_preserving_frame_timestamps() {
        for (width, height, rate, expected_size) in [
            (1920, 1080, 30, (1280, 720)),
            (2560, 1920, 15, (1104, 828)),
            (1080, 1920, 30, (720, 1280)),
            (1920, 1088, 30, (1274, 720)),
            (1280, 720, 60, (896, 504)),
            (1280, 720, 30, (1280, 720)),
        ] {
            // Given: Decoded camera frames at the indicated size and rate.
            let (parameters, clock, _) = packets(ffmpeg::media::Type::Video);
            let mut transcoder = VideoTranscoder::new(parameters, clock).unwrap();
            transcoder.decoder.set_frame_rate(Some(Rational(rate, 1)));

            // When: The WebRTC filter graph and encoder prepare these frames.
            let mut encoded = Vec::new();
            let pts = [450_000, 450_000 + 90_000 / i64::from(rate)];
            for timestamp in pts {
                let mut source = frame::Video::new(format::Pixel::YUV420P, width, height);
                for plane in 0..source.planes() {
                    source.data_mut(plane).fill(128);
                }
                source.set_pts(Some(timestamp));
                transcoder.process(&source, &mut encoded).unwrap();
            }

            // Then: The SDP profile check accepts the real SPS, and decoded
            // pixels preserve the display aspect and original camera timestamps.
            let nals = annex_nals(&encoded[0].data);
            let sps = nals.iter().find(|nal| nal[0] & 31 == 7).unwrap();
            let pps = nals.iter().find(|nal| nal[0] & 31 == 8).unwrap();
            let parameters = retina::codec::h264::parameters_from_sps_and_pps(
                sps,
                pps,
                retina::codec::h26x::Framing::AnnexB,
            )
            .unwrap();
            assert!(crate::rtsp::profile_level_id(&parameters).is_ok());
            let decoder = ffmpeg::decoder::find(codec::Id::H264).unwrap();
            let mut decoder = codec::Context::new_with_codec(decoder)
                .decoder()
                .video()
                .unwrap();
            assert_eq!(encoded.len(), pts.len());
            for (frame, timestamp) in encoded.iter().zip(pts) {
                assert_eq!(frame.timestamp, timestamp);
                decoder
                    .send_packet(&ffmpeg::Packet::copy(&frame.data))
                    .unwrap();
                let mut decoded = frame::Video::empty();
                decoder.receive_frame(&mut decoded).unwrap();
                assert_eq!((decoded.width(), decoded.height()), expected_size);
                assert_eq!(
                    ratio_or(decoded.aspect_ratio(), Rational(1, 1))
                        * Rational(decoded.width() as i32, decoded.height() as i32),
                    Rational(width as i32, height as i32),
                );
            }
        }
    }

    #[test]
    fn reordered_h264_becomes_decodable_baseline_with_source_pts_and_periodic_idr() {
        // Given: A real two-second B-frame stream starts five seconds into the camera clock.
        let (parameters, clock, mut input) = packets(ffmpeg::media::Type::Video);
        let mut transcoder = VideoTranscoder::new(parameters, clock).unwrap();
        let mut output = Vec::new();

        // When: Native preview decodes and re-encodes every source packet.
        for packet in &mut input {
            offset(packet, clock, 5);
            output.extend(transcoder.push(packet).unwrap());
        }
        output.extend(transcoder.finish().unwrap());

        // Then: All pictures survive on their original clock, without B slices;
        // each one-second IDR carries baseline SPS/PPS for independent late join.
        assert_eq!(output.len(), 24);
        assert_eq!(output[0].timestamp, 450_000);
        assert!(
            output
                .windows(2)
                .all(|pair| pair[1].timestamp - pair[0].timestamp == 7500)
        );
        let keys: Vec<_> = output.iter().filter(|frame| frame.keyframe).collect();
        assert_eq!(
            keys.iter().map(|frame| frame.timestamp).collect::<Vec<_>>(),
            [450_000, 540_000]
        );
        for key in keys {
            let nals = annex_nals(&key.data);
            let sps = nals
                .iter()
                .find(|nal| nal.first().is_some_and(|byte| byte & 31 == 7))
                .unwrap();
            assert_eq!(sps[1], 66);
            assert!(
                nals.iter()
                    .any(|nal| nal.first().is_some_and(|byte| byte & 31 == 8))
            );
            assert!(
                nals.iter()
                    .any(|nal| nal.first().is_some_and(|byte| byte & 31 == 5))
            );
        }
        assert!(output.iter().all(|frame| {
            crate::rtsp::validate_access_unit(&normalize_annex_b(&frame.data)).unwrap()
        }));
        assert_video_decodes(&output);
    }

    #[test]
    fn aac_becomes_stereo_opus_without_resetting_offset_or_encoder_lookahead() {
        // Given: AAC packets and video share a camera clock five seconds from zero.
        let (parameters, clock, mut input) = packets(ffmpeg::media::Type::Audio);
        let mut transcoder = AudioTranscoder::new(parameters, clock).unwrap();
        let mut output = Vec::new();
        let parameters = codec::Parameters::from(&transcoder.encoder.encoder);
        // SAFETY: Borrow this private opened encoder for its scalar timing field.
        let padding = unsafe { (*transcoder.encoder.encoder.as_ptr()).initial_padding };

        // When: Native preview uses decoded sample clocks and actual Opus packet PTS.
        for packet in &mut input {
            offset(packet, clock, 5);
            output.extend(transcoder.push(packet).unwrap());
        }

        // Then: Each packet is 20ms, including the initial codec lookahead;
        // no independent audio normalization erases the source/video offset.
        assert!(output.len() >= 95);
        assert!(padding > 0);
        assert_eq!(output[0].timestamp, 240_000 - i64::from(padding));
        assert!(
            output
                .windows(2)
                .all(|pair| pair[1].timestamp - pair[0].timestamp == 960)
        );
        assert_audio_decodes(parameters, &output);
    }

    #[test]
    fn both_g711_codecs_resample_mono_8khz_to_decodable_stereo_48khz_opus() {
        // Given: Camera PCM A-law and mu-law packet clocks start at five seconds.
        for id in [codec::Id::PCM_ALAW, codec::Id::PCM_MULAW] {
            let mut transcoder =
                AudioTranscoder::new(g711_parameters(id), Rational(1, 8000)).unwrap();
            let parameters = codec::Parameters::from(&transcoder.encoder.encoder);
            let mut output = Vec::new();

            // When: One second of twenty-millisecond camera packets is transcoded.
            for index in 0..50 {
                output.extend(transcoder.push(&g711_packet(40_000 + index * 160)).unwrap());
            }

            // Then: Rate/channel conversion stays bounded and retains the source clock.
            assert!(output.len() >= 48, "{} packets", output.len());
            assert!((239_040..240_000).contains(&output[0].timestamp));
            assert!(
                output
                    .windows(2)
                    .all(|pair| pair[1].timestamp - pair[0].timestamp == 960)
            );
            assert_audio_decodes(parameters, &output);
        }
    }

    #[test]
    fn monotonic_camera_audio_with_packet_jitter_keeps_its_opus_sample_clock() {
        // Given: 40ms camera packets start five seconds into the shared timeline.
        let mut preview =
            AudioTranscoder::new(g711_parameters(codec::Id::PCM_MULAW), Rational(1, 8000)).unwrap();
        let parameters = codec::Parameters::from(&preview.encoder.encoder);
        // SAFETY: The private encoder is open and its timing metadata is immutable.
        let lookahead = unsafe { (*preview.encoder.encoder.as_ptr()).initial_padding };
        let mut output = Vec::new();
        let mut timestamp = 40_000;
        for index in 0..50 {
            let mut packet = ffmpeg::Packet::copy(&[0x80; 320]);
            packet.set_pts(Some(timestamp));
            packet.set_dts(Some(timestamp));
            packet.set_duration(320);

            // When: Successive RTP timestamps advance by only 12ms once, despite 40ms of PCM.
            output.extend(preview.push(&packet).unwrap());
            timestamp += if index == 20 { 96 } else { 320 };
        }

        // Then: Opus retains the absolute audio offset and lookahead and advances by
        // 960 samples throughout the glitch, including the unaffected packets after it.
        assert_eq!(output[0].timestamp, 240_000 - i64::from(lookahead));
        assert!((98..=100).contains(&output.len()));
        assert!(
            output
                .windows(2)
                .all(|pair| pair[1].timestamp - pair[0].timestamp == 960)
        );
        assert_audio_decodes(parameters, &output);
    }

    #[test]
    fn repeated_camera_audio_clock_reversals_resume_opus_on_the_source_timeline() {
        // Given: The camera sends 64 ms of mono G.711 per packet at 8 kHz.
        let source_clock = Rational(1, 8000);
        let mut preview =
            AudioTranscoder::new(g711_parameters(codec::Id::PCM_MULAW), source_clock).unwrap();
        let mut timestamp = 40_000_i64;
        let mut output = Vec::new();

        // When: Its clock jumps forward, advances normally for seven packets, then
        // steps back 328.875 ms. Repeat to expose any accumulating audio/video drift.
        for _ in 0..3 {
            for index in 0..40 {
                timestamp += match index {
                    10 => 3086,
                    18 => -2631,
                    _ => 512,
                };
                let mut packet = ffmpeg::Packet::copy(&[0x80; 512]);
                packet.set_pts(Some(timestamp));
                packet.set_dts(Some(timestamp));
                packet.set_duration(512);
                output.extend(preview.push(&packet).unwrap());
            }

            // Then: After each recovery the newest Opus packet falls within
            // the final source packet's presentation interval.
            let source_start = timestamp.rescale(source_clock, AUDIO_CLOCK);
            let source_end = (timestamp + 512).rescale(source_clock, AUDIO_CLOCK);
            assert!((source_start..source_end).contains(&output.last().unwrap().timestamp));
        }
        assert!(
            output
                .windows(2)
                .all(|pair| pair[1].timestamp - pair[0].timestamp >= OPUS_SAMPLES as i64)
        );
    }

    #[test]
    fn a_gap_in_camera_audio_reanchors_opus_without_filling_the_outage() {
        // Given: A live camera has delivered 200ms of audio, starting at five seconds.
        let mut preview =
            AudioTranscoder::new(g711_parameters(codec::Id::PCM_MULAW), Rational(1, 8000)).unwrap();
        let mut before = Vec::new();
        for index in 0..10 {
            before.extend(preview.push(&g711_packet(40_000 + index * 160)).unwrap());
        }

        // When: The audio resumes five seconds later on the original camera clock.
        let mut after = Vec::new();
        for index in 0..10 {
            after.extend(preview.push(&g711_packet(80_000 + index * 160)).unwrap());
        }

        // Then: Opus drains one packet of encoder delay from the old interval.
        // Each remaining packet uses the resumed camera time without filling the gap.
        assert_eq!(after.len(), before.len());
        assert!(after.len() > 2);
        assert_eq!(after[0].timestamp, before.last().unwrap().timestamp + 960);
        for (first, resumed) in before.iter().zip(&after).skip(1) {
            assert_eq!(resumed.timestamp - first.timestamp, 5 * 48_000);
        }
    }

    #[test]
    fn existing_opus_camera_packets_can_feed_the_same_preview_audio_adapter() {
        // Given: One native encoder supplies actual Opus camera packets with codec metadata.
        let mut source =
            AudioTranscoder::new(g711_parameters(codec::Id::PCM_MULAW), Rational(1, 8000)).unwrap();
        let parameters = codec::Parameters::from(&source.encoder.encoder);
        let mut source_packets = Vec::new();
        for index in 0..50 {
            source_packets.extend(source.push(&g711_packet(40_000 + index * 160)).unwrap());
        }
        let mut preview = AudioTranscoder::new(parameters, AUDIO_CLOCK).unwrap();
        let parameters = codec::Parameters::from(&preview.encoder.encoder);
        let mut output = Vec::new();

        // When: Opus is decoded and converted through the same 48kHz stereo pipeline.
        for source in source_packets {
            let mut packet = ffmpeg::Packet::copy(&source.data);
            packet.set_pts(Some(source.timestamp));
            packet.set_dts(Some(source.timestamp));
            output.extend(preview.push(&packet).unwrap());
        }

        // Then: The source offset remains and its output is actual decodable Opus.
        assert!(output.len() >= 46);
        assert!((238_080..240_000).contains(&output[0].timestamp));
        assert_audio_decodes(parameters, &output);
    }

    #[test]
    fn repeated_audio_is_skipped_and_malformed_packets_are_refused() {
        // Given: A valid mono camera has started a native preview audio decoder.
        let mut preview =
            AudioTranscoder::new(g711_parameters(codec::Id::PCM_MULAW), Rational(1, 8000)).unwrap();
        let first = g711_packet(40_000);
        preview.push(&first).unwrap();

        // When: A camera repeats the last packet, omits PTS, or exceeds the packet bound.
        let repeated = preview.push(&first).unwrap();
        let mut missing = g711_packet(40_160);
        missing.set_pts(None);
        let missing = preview.push(&missing).err();
        let mut oversized = ffmpeg::Packet::copy(&vec![0; MAX_PACKET_BYTES + 1]);
        oversized.set_pts(Some(40_160));
        oversized.set_dts(Some(40_160));
        let oversized = preview.push(&oversized).err();

        // Then: A repeated timestamp emits no audio and malformed inputs retain their errors.
        assert!(repeated.is_empty());
        assert_eq!(missing, Some("preview_timestamp_invalid"));
        assert_eq!(oversized, Some("preview_packet_invalid"));
    }

    #[test]
    fn midstream_audio_shape_changes_fail_before_reconfiguring_or_queuing_samples() {
        // Given: A preview has a configured eight-kilohertz mono PCM source.
        let mut preview =
            AudioTranscoder::new(g711_parameters(codec::Id::PCM_MULAW), Rational(1, 8000)).unwrap();
        preview.push(&g711_packet(40_000)).unwrap();
        let mut changed = frame::Audio::new(
            format::Sample::I16(format::sample::Type::Packed),
            160,
            ChannelLayout::MONO,
        );
        changed.set_rate(16_000);
        changed.set_pts(Some(240_000));

        // When: A frame with a repeated timestamp has a different source sample rate.
        let result = preview.process(&mut changed, &mut Vec::new());

        // Then: The existing resampler lifetime cannot silently reinterpret it.
        assert_eq!(result, Err("preview_parameters_changed"));
    }

    fn annex_nals(bytes: &[u8]) -> Vec<&[u8]> {
        let mut starts = Vec::new();
        let mut index = 0;
        while index + 3 <= bytes.len() {
            let prefix = if bytes[index..].starts_with(&[0, 0, 0, 1]) {
                4
            } else if bytes[index..].starts_with(&[0, 0, 1]) {
                3
            } else {
                index += 1;
                continue;
            };
            starts.push((index, index + prefix));
            index += prefix;
        }
        starts
            .iter()
            .enumerate()
            .map(|(i, &(_, start))| {
                &bytes[start..starts.get(i + 1).map_or(bytes.len(), |next| next.0)]
            })
            .collect()
    }

    fn normalize_annex_b(bytes: &[u8]) -> Vec<u8> {
        let mut output = Vec::new();
        for nal in annex_nals(bytes) {
            output.extend_from_slice(&[0, 0, 0, 1]);
            output.extend_from_slice(nal);
        }
        output
    }
}
