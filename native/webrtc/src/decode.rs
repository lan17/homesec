//! Decode compressed video into the existing motion input format.
//!
//! FFmpeg's filter graph preserves timestamp sampling, bicubic scaling, color
//! conversion and gray8 rounding. No codec error text or media bytes are logged.

use crate::packet::MAX_PACKET_BYTES;
#[cfg(test)]
use crate::rtp::EncodedFrame;
use crate::video_decoder::software_video_decoder;
use ffmpeg::{Error, Rational, codec, color, ffi, filter, format::Pixel, frame::Video};
use ffmpeg_next as ffmpeg;
use std::sync::Arc;

const WIDTH: usize = 320;
const HEIGHT: usize = 240;
const MAX_OUTPUTS_PER_PUSH: usize = 32;
const MAX_DECODED_FRAMES_PER_PUSH: usize = 16;

pub struct GrayFrame {
    pub data: Vec<u8>,
    pub width: usize,
    pub height: usize,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Parameters {
    width: u32,
    height: u32,
    pixel_format: Pixel,
    aspect_ratio: Rational,
    frame_rate: Rational,
    color_space: color::Space,
    color_range: color::Range,
}

struct Preparation {
    graph: filter::Graph,
    parameters: Parameters,
}

pub struct GrayDecoder {
    decoder: codec::decoder::Video,
    hardware_frames: bool,
    preparation: Option<Preparation>,
    #[cfg(test)]
    previous_timestamp: Option<u32>,
    #[cfg(test)]
    elapsed_ticks: i64,
    packet_epoch: Option<i64>,
}

impl GrayDecoder {
    #[cfg(test)]
    #[allow(dead_code)] // Used by the standalone decoder parity test target.
    pub fn new() -> Result<Self, &'static str> {
        // FFmpeg diagnostics can contain camera URLs and codec payload details.
        // This worker reports only the stable errors returned below.
        ffmpeg::util::log::set_level(ffmpeg::util::log::Level::Quiet);
        ffmpeg::init().map_err(|_| "motion_decoder_unavailable")?;
        let codec = codec::decoder::find(codec::Id::H264).ok_or("motion_decoder_unavailable")?;
        let mut decoder = codec::Context::new_with_codec(codec).decoder();
        decoder.set_packet_time_base((1, 90_000));
        decoder.set_threading(codec::threading::Config::count(1));
        let decoder = decoder
            .open_as(codec)
            .and_then(|opened| opened.video())
            .map_err(|_| "motion_decoder_unavailable")?;
        Ok(Self::from_decoder(decoder, false))
    }

    /// Shared demuxing retains the camera's codec metadata and decode timestamps.
    /// Compressed packets never travel through the prepared grayscale queue.
    pub fn from_parameters(parameters: codec::Parameters) -> Result<Self, &'static str> {
        ffmpeg::init().map_err(|_| "motion_decoder_unavailable")?;
        let decoder =
            software_video_decoder(parameters.id()).ok_or("motion_decoder_unavailable")?;
        let mut context = codec::Context::from_parameters(parameters)
            .map_err(|_| "motion_decoder_unavailable")?
            .decoder();
        context.set_packet_time_base((1, 90_000));
        context.set_threading(codec::threading::Config::count(1));
        let decoder = context
            .open_as(decoder)
            .and_then(|opened| opened.video())
            .map_err(|_| "motion_decoder_unavailable")?;
        Ok(Self::from_decoder(decoder, false))
    }

    pub fn from_decoder(mut decoder: codec::decoder::Video, hardware_frames: bool) -> Self {
        decoder.set_packet_time_base((1, 90_000));
        Self {
            decoder,
            hardware_frames,
            preparation: None,
            #[cfg(test)]
            previous_timestamp: None,
            #[cfg(test)]
            elapsed_ticks: 0,
            packet_epoch: None,
        }
    }

    /// Retained history owns the original timestamps. Only the header needs
    /// to be private for rescaling; Packet::clone also copies the payload.
    pub fn push_shared_packet(
        &mut self,
        packet: Arc<ffmpeg::Packet>,
        time_base: Rational,
        emit: impl FnMut(GrayFrame),
    ) -> Result<(), &'static str> {
        use ffmpeg::codec::packet::{Mut, Ref};
        let packet = match Arc::try_unwrap(packet) {
            Ok(packet) => packet,
            Err(shared) => {
                let mut header = ffmpeg::Packet::empty();
                // SAFETY: The destination is empty and uniquely owned. The source
                // remains alive during av_packet_ref. We only mutate timestamp
                // fields on the new header and submit the payload read-only.
                if unsafe { ffi::av_packet_ref(header.as_mut_ptr(), shared.as_ptr()) } < 0 {
                    return Err("motion_decode_failed");
                }
                header
            }
        };
        self.push_packet(packet, time_base, emit)
    }

    pub fn push_packet(
        &mut self,
        mut packet: ffmpeg::Packet,
        time_base: Rational,
        mut emit: impl FnMut(GrayFrame),
    ) -> Result<(), &'static str> {
        if packet.size() == 0 || packet.size() > MAX_PACKET_BYTES {
            return Err("motion_frame_invalid");
        }
        packet.rescale_ts(time_base, Rational(1, 90_000));
        let dts = packet.dts();
        let pts = packet.pts().or(dts).ok_or("motion_timestamp_invalid")?;
        let epoch = *self.packet_epoch.get_or_insert(dts.unwrap_or(pts));
        packet.set_pts(Some(
            pts.checked_sub(epoch).ok_or("motion_timestamp_invalid")?,
        ));
        if let Some(dts) = dts {
            packet.set_dts(Some(
                dts.checked_sub(epoch).ok_or("motion_timestamp_invalid")?,
            ));
        }
        self.decoder
            .send_packet(&packet)
            .map_err(|_| "motion_decode_failed")?;
        self.receive(&mut emit, &mut 0)
    }

    #[cfg(test)]
    #[allow(dead_code)] // Used by the standalone decoder parity test target.
    pub fn push(
        &mut self,
        frame: &EncodedFrame,
        mut emit: impl FnMut(GrayFrame),
    ) -> Result<(), &'static str> {
        if frame.data.is_empty() || frame.data.len() > MAX_PACKET_BYTES {
            return Err("motion_frame_invalid");
        }
        if let Some(previous) = self.previous_timestamp {
            let delta = frame.timestamp.wrapping_sub(previous);
            if delta == 0 || delta >= (1 << 31) {
                return Err("motion_timestamp_invalid");
            }
            self.elapsed_ticks = self
                .elapsed_ticks
                .checked_add(i64::from(delta))
                .ok_or("motion_timestamp_invalid")?;
        }
        self.previous_timestamp = Some(frame.timestamp);
        // Packet::copy supplies the padding required by FFmpeg's bit readers.
        let mut packet = ffmpeg::Packet::copy(&frame.data);
        packet.set_pts(Some(self.elapsed_ticks));
        packet.set_dts(Some(self.elapsed_ticks));
        self.decoder
            .send_packet(&packet)
            .map_err(|_| "motion_decode_failed")?;
        self.receive(&mut emit, &mut 0)
    }

    fn receive(
        &mut self,
        emit: &mut impl FnMut(GrayFrame),
        outputs: &mut usize,
    ) -> Result<(), &'static str> {
        let mut decoded = Video::empty();
        for _ in 0..MAX_DECODED_FRAMES_PER_PUSH {
            match self.decoder.receive_frame(&mut decoded) {
                Ok(()) => {
                    let mut downloaded;
                    let decoded = if self.hardware_frames {
                        downloaded = download_frame(&decoded)?;
                        &mut downloaded
                    } else {
                        &mut decoded
                    };
                    let timestamp = decoded.timestamp().or(decoded.pts());
                    if timestamp.is_none() {
                        return Err("motion_timestamp_invalid");
                    }
                    decoded.set_pts(timestamp);
                    let parameters = Parameters {
                        width: decoded.width(),
                        height: decoded.height(),
                        pixel_format: decoded.format(),
                        aspect_ratio: nonzero_ratio(decoded.aspect_ratio(), Rational(1, 1)),
                        frame_rate: nonzero_ratio(
                            self.decoder.frame_rate().unwrap_or(Rational(0, 1)),
                            Rational(0, 1),
                        ),
                        color_space: decoded.color_space(),
                        color_range: decoded.color_range(),
                    };
                    match &self.preparation {
                        Some(preparation) if preparation.parameters != parameters => {
                            return Err("motion_parameters_changed");
                        }
                        None => self.preparation = Some(Preparation::new(parameters)?),
                        _ => {}
                    }
                    let preparation = self.preparation.as_mut().ok_or("motion_prepare_failed")?;
                    preparation
                        .graph
                        .get("in")
                        .ok_or("motion_prepare_failed")?
                        .source()
                        .add(decoded)
                        .map_err(|_| "motion_prepare_failed")?;
                    preparation.drain(emit, outputs)?;
                }
                Err(error) if drained(error) => return Ok(()),
                Err(_) => return Err("motion_decode_failed"),
            }
        }
        Err("motion_decode_overflow")
    }

    #[cfg(test)]
    // The executable test target compiles this fixture-only EOF helper too.
    #[allow(dead_code)]
    pub(crate) fn finish(
        &mut self,
        end_ticks: i64,
        mut emit: impl FnMut(GrayFrame),
    ) -> Result<(), &'static str> {
        let mut outputs = 0;
        self.decoder
            .send_eof()
            .map_err(|_| "motion_decode_failed")?;
        self.receive(&mut emit, &mut outputs)?;
        if let Some(preparation) = &mut self.preparation {
            preparation
                .graph
                .get("in")
                .ok_or("motion_prepare_failed")?
                .source()
                .close(end_ticks)
                .map_err(|_| "motion_prepare_failed")?;
            preparation.drain(&mut emit, &mut outputs)?;
        }
        Ok(())
    }
}

fn download_frame(input: &Video) -> Result<Video, &'static str> {
    let mut output = Video::empty();
    // SAFETY: Both frames own live AVFrame allocations. Transfer requires an
    // initialized hardware frames context and initializes the output buffers.
    // Copy the metadata used by the grayscale filter, including timestamps.
    unsafe {
        if (*input.as_ptr()).hw_frames_ctx.is_null()
            || ffi::av_hwframe_transfer_data(output.as_mut_ptr(), input.as_ptr(), 0) < 0
            || ffi::av_frame_copy_props(output.as_mut_ptr(), input.as_ptr()) < 0
        {
            return Err("motion_hardware_transfer_failed");
        }
    }
    Ok(output)
}

impl Preparation {
    fn new(parameters: Parameters) -> Result<Self, &'static str> {
        if parameters.width == 0 || parameters.height == 0 || parameters.pixel_format == Pixel::None
        {
            return Err("motion_frame_invalid");
        }
        let mut graph = crate::filter_graph::single_threaded();
        let mut args = format!(
            "video_size={}x{}:pix_fmt={}:time_base=1/90000:pixel_aspect={}/{}:frame_rate={}/{}",
            parameters.width,
            parameters.height,
            ffmpeg::ffi::AVPixelFormat::from(parameters.pixel_format) as i32,
            parameters.aspect_ratio.numerator(),
            parameters.aspect_ratio.denominator(),
            parameters.frame_rate.numerator(),
            parameters.frame_rate.denominator(),
        );
        // FFmpeg 7 added buffer-source color options. Earlier versions consume
        // the corresponding decoded AVFrame metadata directly.
        if filter::version() >> 16 >= 10 {
            args.push_str(&format!(
                ":colorspace={}:range={}",
                ffmpeg::ffi::AVColorSpace::from(parameters.color_space) as i32,
                ffmpeg::ffi::AVColorRange::from(parameters.color_range) as i32,
            ));
        }
        graph
            .add(
                &filter::find("buffer").ok_or("motion_prepare_unavailable")?,
                "in",
                &args,
            )
            .map_err(|_| "motion_prepare_failed")?;
        graph
            .add(
                &filter::find("buffersink").ok_or("motion_prepare_unavailable")?,
                "out",
                "",
            )
            .map_err(|_| "motion_prepare_failed")?;
        // The explicit format filter also works with FFmpeg versions that
        // refuse changing buffersink pixel options after initialization.
        graph
            .output("in", 0)
            .and_then(|parser| parser.input("out", 0))
            .and_then(|parser| parser.parse("fps=10,scale=320:240,format=pix_fmts=gray"))
            .map_err(|_| "motion_prepare_failed")?;
        graph.validate().map_err(|_| "motion_prepare_failed")?;
        Ok(Self { graph, parameters })
    }

    fn drain(
        &mut self,
        emit: &mut impl FnMut(GrayFrame),
        outputs: &mut usize,
    ) -> Result<(), &'static str> {
        let mut filtered = Video::empty();
        loop {
            match self
                .graph
                .get("out")
                .ok_or("motion_prepare_failed")?
                .sink()
                .frame(&mut filtered)
            {
                Ok(()) => {
                    if *outputs >= MAX_OUTPUTS_PER_PUSH {
                        return Err("motion_prepare_overflow");
                    }
                    let data = gray_pixels(&filtered)?;
                    *outputs += 1;
                    emit(GrayFrame {
                        data,
                        width: WIDTH,
                        height: HEIGHT,
                    });
                }
                Err(error) if drained(error) => return Ok(()),
                Err(_) => return Err("motion_prepare_failed"),
            }
        }
    }
}

fn gray_pixels(filtered: &Video) -> Result<Vec<u8>, &'static str> {
    if filtered.format() != Pixel::GRAY8
        || filtered.width() as usize != WIDTH
        || filtered.height() as usize != HEIGHT
    {
        return Err("motion_frame_invalid");
    }
    // SAFETY: The filter sink returned a live software frame with one gray plane.
    let plane = unsafe { &*filtered.as_ptr() };
    if plane.data[0].is_null() || plane.linesize[0] < WIDTH as i32 {
        return Err("motion_frame_invalid");
    }
    let stride = plane.linesize[0] as usize;
    if stride == WIDTH {
        return Ok(filtered.data(0).to_vec());
    }
    let mut data = Vec::with_capacity(WIDTH * HEIGHT);
    for y in 0..HEIGHT {
        // SAFETY: Each validated GRAY8 row has WIDTH initialized pixels.
        // Padding between rows may be uninitialized, so never slice over it.
        let row = unsafe { std::slice::from_raw_parts(plane.data[0].add(y * stride), WIDTH) };
        data.extend_from_slice(row);
    }
    Ok(data)
}

fn nonzero_ratio(value: Rational, fallback: Rational) -> Rational {
    if value.numerator() == 0 || value.denominator() == 0 {
        fallback
    } else {
        value
    }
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

    #[test]
    fn gray_pixels_skip_padding_and_keep_row_order() {
        // Given: A full-sized gray image with a wider backing allocation.
        let mut frame = Video::new(Pixel::GRAY8, WIDTH as u32 + 1, HEIGHT as u32);
        frame.set_width(WIDTH as u32);
        let stride = frame.stride(0);
        assert!(stride > WIDTH);
        for y in 0..HEIGHT {
            // SAFETY: The owned plane has at least WIDTH writable bytes per row.
            unsafe {
                (*frame.as_mut_ptr()).data[0]
                    .add(y * stride)
                    .write_bytes(y as u8, WIDTH)
            };
        }

        // When: Motion consumes the filter output.
        let pixels = gray_pixels(&frame).unwrap();

        // Then: There are no extra bytes between successive rows.
        assert_eq!(pixels.len(), WIDTH * HEIGHT);
        for (y, row) in pixels.as_chunks::<WIDTH>().0.iter().enumerate() {
            assert_eq!(row, &[y as u8; WIDTH]);
        }
    }
}
