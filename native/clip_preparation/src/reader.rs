//! Bounded local input and indexed sample preparation.

use std::{
    ffi::{CStr, CString, c_char, c_int},
    fs::OpenOptions,
    mem::size_of,
    os::unix::fs::OpenOptionsExt,
    path::Path,
    ptr,
    sync::Once,
};

use ffmpeg_next::{self as ffmpeg, codec, ffi, format, frame, media, software};
use jpeg_encoder::{ChromaSubsamplingMethod, ColorType, Encoder, SamplingFactor};

static QUIET_LIBAV: Once = Once::new();

#[derive(Copy, Clone, Debug)]
pub(crate) struct Metadata {
    pub(crate) frame_count: i64,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) fps: f64,
}

pub(crate) struct Sample<T> {
    pub(crate) data: T,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) timestamp_ms: f64,
}

// Own the FFmpeg allocation until the Python bytes copy or JPEG encode finishes.
// Compaction invalidates the original stride, so expose only the packed slice.
pub(crate) struct PackedBgr {
    frame: frame::Video,
    length: usize,
}

impl PackedBgr {
    fn new(mut frame: frame::Video) -> Result<Self, &'static str> {
        let length = checked_image_size(frame.width(), frame.height())
            .ok_or("Invalid sample buffer size")?;
        let row_size = frame.width() as usize * 3;
        let stride = frame.stride(0);
        if stride != row_size {
            let height = frame.height() as usize;
            let rows = frame.data_mut(0);
            for y in 1..height {
                let start = y * stride;
                rows.copy_within(start..start + row_size, y * row_size);
            }
        }
        Ok(Self { frame, length })
    }
}

impl AsRef<[u8]> for PackedBgr {
    fn as_ref(&self) -> &[u8] {
        &self.frame.data(0)[..self.length]
    }
}

pub(crate) enum JpegError {
    InvalidDimensions,
    SizeOverflow,
    QualityOverflow,
    Preparation(&'static str),
}

impl From<&'static str> for JpegError {
    fn from(error: &'static str) -> Self {
        Self::Preparation(error)
    }
}

#[derive(Copy, Clone, Default)]
enum Rotation {
    #[default]
    None,
    Clockwise,
    Half,
    Counterclockwise,
}

impl Rotation {
    fn dimensions(self, width: u32, height: u32) -> (u32, u32) {
        match self {
            Self::Clockwise | Self::Counterclockwise => (height, width),
            Self::None | Self::Half => (width, height),
        }
    }

    fn apply(self, bgr: frame::Video) -> Result<frame::Video, &'static str> {
        if matches!(self, Self::None) {
            return Ok(bgr);
        }
        let (width, height) = self.dimensions(bgr.width(), bgr.height());
        let mut oriented = allocate_bgr(width, height)?;
        let stride = oriented.stride(0);
        let source = bgr.data(0);
        let source_stride = bgr.stride(0);
        let source_width = bgr.width() as usize;
        let source_height = bgr.height() as usize;
        for (y, row) in oriented.data_mut(0).chunks_exact_mut(stride).enumerate() {
            let (pixels, _) = row[..width as usize * 3].as_chunks_mut::<3>();
            for (x, pixel) in pixels.iter_mut().enumerate() {
                let (sx, sy) = self.source_xy(x, y, source_width, source_height);
                let offset = sy * source_stride + sx * 3;
                pixel.copy_from_slice(&source[offset..offset + 3]);
            }
        }
        Ok(oriented)
    }

    fn source_xy(self, x: usize, y: usize, width: usize, height: usize) -> (usize, usize) {
        match self {
            Self::None => (x, y),
            Self::Clockwise => (y, height - 1 - x),
            Self::Half => (width - 1 - x, height - 1 - y),
            Self::Counterclockwise => (width - 1 - y, x),
        }
    }
}

pub(crate) struct Reader {
    input: format::context::Input,
    decoder: codec::decoder::Video,
    stream_index: usize,
    metadata: Metadata,
    stream_start: i64,
    time_base: f64,
    first_clock_frame: Option<i64>,
    rotation: Rotation,
    draining: bool,
}

impl Reader {
    pub(crate) fn open(path: &Path) -> Result<Self, &'static str> {
        let input = open_local(path)?;
        let stream = input
            .streams()
            .find(|stream| stream.parameters().medium() == media::Type::Video)
            .ok_or("Local clip has no video stream")?;
        let stream_index = stream.index();
        let time_base = rational_value(stream.time_base());
        let stream_start = stream.start_time();
        let duration = stream.duration();
        let frame_count = stream.frames();
        let rotation = display_rotation(&stream);
        let declared_fps = rational_value(stream.avg_frame_rate());
        let decoder = codec::context::Context::from_parameters(stream.parameters())
            .and_then(|context| context.decoder().video())
            .map_err(|_| "Local clip video decoder could not be opened")?;
        let fallback_fps = if declared_fps < f64::EPSILON {
            // SAFETY: The stream and input both belong to this open format context.
            let guessed = unsafe {
                ffi::av_guess_frame_rate(
                    input.as_ptr().cast_mut(),
                    stream.as_ptr().cast_mut(),
                    ptr::null_mut(),
                )
            };
            rational_value(guessed.into())
        } else {
            declared_fps
        };
        let fps = if fallback_fps < f64::EPSILON && time_base > 0.0 {
            1.0 / time_base
        } else {
            fallback_fps
        };
        let frame_count = match frame_count {
            0 => {
                let container_seconds = input.duration() as f64 / f64::from(ffi::AV_TIME_BASE);
                let seconds = if container_seconds > f64::EPSILON {
                    container_seconds
                } else {
                    duration as f64 * time_base
                };
                (seconds * fps + 0.5).floor() as i64
            }
            count => count,
        };
        let (width, height) = rotation.dimensions(decoder.width(), decoder.height());
        if checked_image_size(width, height).is_none() {
            return Err("Invalid local video dimensions");
        }
        Ok(Self {
            input,
            decoder,
            stream_index,
            metadata: Metadata {
                frame_count,
                width,
                height,
                fps,
            },
            stream_start,
            time_base,
            first_clock_frame: None,
            rotation,
            draining: false,
        })
    }

    pub(crate) fn metadata(&self) -> Metadata {
        self.metadata
    }

    fn oriented_bgr(&mut self, index: i64) -> Result<Option<(frame::Video, f64)>, &'static str> {
        let Some(video) = self.read_video(index) else {
            return Ok(None);
        };
        let timestamp_ms =
            frame_timestamp(&video).map_or(0.0, |pts| self.relative_seconds(pts) * 1_000.0);
        let bgr = scale(
            &video,
            video.width(),
            video.height(),
            software::scaling::flag::Flags::BICUBIC,
        )?;
        Ok(Some((self.rotation.apply(bgr)?, timestamp_ms)))
    }

    pub(crate) fn read_bgr(
        &mut self,
        index: i64,
    ) -> Result<Option<Sample<PackedBgr>>, &'static str> {
        let Some((frame, timestamp_ms)) = self.oriented_bgr(index)? else {
            return Ok(None);
        };
        Ok(Some(Sample {
            width: frame.width(),
            height: frame.height(),
            data: PackedBgr::new(frame)?,
            timestamp_ms,
        }))
    }

    pub(crate) fn read_jpeg(
        &mut self,
        index: i64,
        max_size: i64,
        quality: Option<i64>,
    ) -> Result<Option<Sample<Vec<u8>>>, JpegError> {
        let Some((mut frame, timestamp_ms)) = self.oriented_bgr(index)? else {
            return Ok(None);
        };
        if max_size < i64::from(i32::MIN) {
            return Err(JpegError::SizeOverflow);
        }
        let (width, height) = resized_dimensions(frame.width(), frame.height(), max_size)
            .ok_or(JpegError::InvalidDimensions)?;
        if (width, height) != (frame.width(), frame.height()) {
            // Keep aligned BGR rows for Lanczos. The encoder handles subsampling.
            frame = scale(
                &frame,
                width,
                height,
                software::scaling::flag::Flags::LANCZOS
                    | software::scaling::flag::Flags::FULL_CHR_H_INP,
            )?;
        }
        let data = PackedBgr::new(frame)?;
        let width_jpeg = u16::try_from(width).map_err(|_| "JPEG width is out of range")?;
        let height_jpeg = u16::try_from(height).map_err(|_| "JPEG height is out of range")?;
        let mut output = Vec::new();
        let quality = effective_quality(quality.ok_or(JpegError::QualityOverflow)?);
        let mut encoder = Encoder::new(&mut output, quality);
        encoder.set_sampling_factor(SamplingFactor::F_2_2);
        // Average the whole 2x2 chroma block as libjpeg does.
        encoder.set_chroma_subsampling_method(ChromaSubsamplingMethod::Average);
        encoder
            .encode(data.as_ref(), width_jpeg, height_jpeg, ColorType::Bgr)
            .map_err(|_| "Local video frame could not be JPEG encoded")?;
        Ok(Some(Sample {
            data: output,
            width,
            height,
            timestamp_ms,
        }))
    }

    fn read_video(&mut self, index: i64) -> Option<frame::Video> {
        if !(0..self.metadata.frame_count).contains(&index) {
            return None;
        }
        if self.metadata.frame_count == 1 {
            return self.decode_next();
        }
        if self.first_clock_frame.is_none() {
            self.first_clock_frame = self
                .decode_next()
                .and_then(|video| self.clock_frame(&video));
        }
        // A request is an FPS-based seek followed by a short ordinal scan from
        // the landing frame, even for an irregularly timed video. It isn't a
        // global ordinal into the decoded clip. Recreate the indexed reader's
        // preroll and widen it only when the preceding keyframe lands too late.
        let mut preroll = 16i64;
        loop {
            let seek_index = index.saturating_sub(preroll).max(0);
            self.seek_before(seek_index);
            if index == 0 {
                break;
            }
            let Some(start) = self.decode_next() else {
                break;
            };
            if index == 1 {
                break;
            }
            let clock = self
                .clock_frame(&start)
                .zip(self.first_clock_frame)
                .map_or(0, |(landed, first)| landed.saturating_sub(first));
            if (0..index).contains(&clock) {
                for _ in clock + 1..index {
                    if self.decode_next().is_none() {
                        break;
                    }
                }
                break;
            }
            if seek_index == 0 {
                break;
            }
            preroll = preroll.saturating_add(preroll / 2);
        }
        self.decode_next()
    }

    fn seek_before(&mut self, index: i64) {
        // FFmpeg 8.1.3's HEVC decoder can leave output queued across a flush,
        // especially after end of stream. Discard it without feeding packets.
        let mut stale = frame::Video::empty();
        if !unsafe { stale.as_ptr() }.is_null() {
            while self.decoder.receive_frame(&mut stale).is_ok() {}
        }
        let start = if self.stream_start == ffi::AV_NOPTS_VALUE {
            0
        } else {
            self.stream_start
        };
        let offset = if self.metadata.fps > 0.0 && self.time_base > 0.0 {
            (index as f64 / self.metadata.fps / self.time_base + 0.5) as i64
        } else {
            0
        };
        // SAFETY: The stream index belongs to this live demuxer. A failed seek
        // still leaves the clip read to determine whether a sample is available.
        unsafe {
            ffi::av_seek_frame(
                self.input.as_mut_ptr(),
                self.stream_index as c_int,
                start.saturating_add(offset),
                ffi::AVSEEK_FLAG_BACKWARD,
            );
        }
        self.decoder.flush();
        self.draining = false;
    }

    fn decode_next(&mut self) -> Option<frame::Video> {
        let mut video = frame::Video::empty();
        if unsafe { video.as_ptr() }.is_null() {
            return None;
        }
        loop {
            match self.decoder.receive_frame(&mut video) {
                Ok(()) => return Some(video),
                Err(ffmpeg::Error::Other { errno }) if errno == libc::EAGAIN => {}
                Err(_) => return None,
            }
            if self.draining {
                return None;
            }
            let mut packet = ffmpeg::Packet::empty();
            match packet.read(&mut self.input) {
                Ok(()) if packet.stream() == self.stream_index => {
                    self.decoder.send_packet(&packet).ok()?;
                }
                Ok(()) => {}
                Err(ffmpeg::Error::Eof) => {
                    self.decoder.send_eof().ok()?;
                    self.draining = true;
                }
                Err(_) => return None,
            }
        }
    }

    fn relative_seconds(&self, pts: i64) -> f64 {
        let start = if self.stream_start == ffi::AV_NOPTS_VALUE {
            0
        } else {
            self.stream_start
        };
        pts.saturating_sub(start) as f64 * self.time_base
    }

    fn clock_frame(&self, video: &frame::Video) -> Option<i64> {
        frame_timestamp(video)
            .map(|pts| (self.relative_seconds(pts) * self.metadata.fps + 0.5) as i64)
    }
}

unsafe extern "C" fn deny_secondary_open(
    _context: *mut ffi::AVFormatContext,
    _out: *mut *mut ffi::AVIOContext,
    _url: *const c_char,
    _flags: c_int,
    _options: *mut *mut ffi::AVDictionary,
) -> c_int {
    -libc::EACCES
}

fn open_local(path: &Path) -> Result<format::context::Input, &'static str> {
    QUIET_LIBAV.call_once(|| ffmpeg::log::set_level(ffmpeg::log::Level::Quiet));
    let file = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NONBLOCK)
        .open(path)
        .map_err(|_| "Local clip could not be opened")?;
    if !file
        .metadata()
        .map_err(|_| "Local clip metadata could not be read")?
        .is_file()
    {
        return Err("Clip preparation requires a regular local file");
    }
    let mut io = format::context::StreamIo::from_read_seek(file)
        .map_err(|_| "Could not allocate local clip input")?;
    // The original path is intentionally never passed to a libav URL handler.
    // A synthetic suffix helps sniff ambiguous elementary streams.
    let hint = path
        .extension()
        .and_then(|extension| extension.to_str())
        .filter(|suffix| !suffix.is_empty() && suffix.bytes().all(|b| b.is_ascii_alphanumeric()))
        .and_then(|suffix| CString::new(format!("clip.{suffix}")).ok());
    // SAFETY: We own the format/AVIO objects while opening. Custom I/O keeps
    // AVFormatContext from freeing AVIO; success transfers both to the wrapper.
    // The callback denies every attempt to open a secondary resource, including
    // local files referenced by a container or playlist.
    unsafe {
        let mut context = ffi::avformat_alloc_context();
        if context.is_null() {
            return Err("Could not allocate local clip input");
        }
        (*context).pb = io.as_mut_ptr();
        (*context).flags |= ffi::AVFMT_FLAG_CUSTOM_IO;
        (*context).io_open = Some(deny_secondary_open);
        // Unlike the primary descriptor's custom AVIO, a nested URL open
        // has to match this allowlist. There is deliberately no such protocol.
        (*context).protocol_whitelist = ffi::av_strdup(c"none".as_ptr());
        if (*context).protocol_whitelist.is_null() {
            ffi::avformat_free_context(context);
            return Err("Could not allocate clip protocol guard");
        }
        let filename = hint.as_ref().map_or(ptr::null(), |hint| hint.as_ptr());
        if ffi::avformat_open_input(&raw mut context, filename, ptr::null_mut(), ptr::null_mut())
            < 0
        {
            return Err("Local clip format could not be read");
        }
        if ffi::avformat_find_stream_info(context, ptr::null_mut()) < 0 {
            ffi::avformat_close_input(&raw mut context);
            return Err("Local clip streams could not be read");
        }
        Ok(format::context::Input::wrap_with_custom_io(context, io))
    }
}

fn rational_value(value: ffmpeg::Rational) -> f64 {
    if value.denominator() == 0 {
        0.0
    } else {
        f64::from(value)
    }
}

fn frame_timestamp(video: &frame::Video) -> Option<i64> {
    video.pts().filter(|pts| *pts != 0).or_else(|| {
        let dts = video.packet().dts;
        (dts != ffi::AV_NOPTS_VALUE).then_some(dts)
    })
}

fn display_rotation(stream: &format::stream::Stream<'_>) -> Rotation {
    let Some(matrix) = stream
        .side_data()
        .find(|data| data.kind() == ffmpeg::codec::packet::side_data::Type::DisplayMatrix)
    else {
        return Rotation::None;
    };
    let bytes = matrix.data();
    if bytes.len() < 9 * size_of::<i32>() {
        return Rotation::None;
    }
    let mut aligned = [0_i32; 9];
    let (words, _) = bytes.as_chunks::<{ size_of::<i32>() }>();
    for (value, bytes) in aligned.iter_mut().zip(words) {
        *value = i32::from_ne_bytes(*bytes);
    }
    // SAFETY: This is an aligned nine-word display matrix, validated above.
    let angle = unsafe { ffi::av_display_rotation_get(aligned.as_ptr()) };
    match (-angle.round() as i32).rem_euclid(360) {
        90 => Rotation::Clockwise,
        180 => Rotation::Half,
        270 => Rotation::Counterclockwise,
        _ => Rotation::None,
    }
}

fn checked_image_size(width: u32, height: u32) -> Option<usize> {
    let row_size = width.checked_mul(3)?;
    if width == 0 || height == 0 || row_size > i32::MAX as u32 || height > i32::MAX as u32 {
        return None;
    }
    (row_size as usize)
        .checked_mul(height as usize)
        .filter(|size| *size <= isize::MAX as usize)
}

fn allocate_bgr(width: u32, height: u32) -> Result<frame::Video, &'static str> {
    checked_image_size(width, height).ok_or("Invalid sample dimensions")?;
    let mut output = frame::Video::empty();
    if unsafe { output.as_ptr() }.is_null() {
        return Err("Could not allocate sample frame");
    }
    output.set_format(format::Pixel::BGR24);
    output.set_width(width);
    output.set_height(height);
    // SAFETY: `output` is owned, with valid nonempty dimensions and BGR format.
    if unsafe { ffi::av_frame_get_buffer(output.as_mut_ptr(), 32) } < 0 {
        return Err("Could not allocate sample buffer");
    }
    let stride = output.stride(0);
    let plane_len = stride
        .checked_mul(height as usize)
        .filter(|&size| stride >= width as usize * 3 && size <= isize::MAX as usize)
        .ok_or("Invalid sample row stride")?;
    // SAFETY: av_frame_get_buffer returned a uniquely owned BGR24 plane with
    // height rows of this stride. FFmpeg leaves it uninitialized. The Rust
    // data() and data_mut() slices cover every byte, including row padding.
    unsafe { ptr::write_bytes((*output.as_mut_ptr()).data[0], 0, plane_len) };
    Ok(output)
}

fn scale(
    input: &frame::Video,
    width: u32,
    height: u32,
    flags: software::scaling::flag::Flags,
) -> Result<frame::Video, &'static str> {
    checked_image_size(input.width(), input.height()).ok_or("Invalid decoded dimensions")?;
    let mut output = allocate_bgr(width, height)?;
    let mut scaler = software::scaling::Context::get(
        input.format(),
        input.width(),
        input.height(),
        format::Pixel::BGR24,
        width,
        height,
        flags,
    )
    .map_err(|_| "Local video pixel format is not supported")?;
    // SAFETY: Both frames have valid layouts for this live scaling context. The
    // call reads all source rows and writes into a separate FFmpeg allocation.
    let rows_written = unsafe {
        let source = &*input.as_ptr();
        let destination = &mut *output.as_mut_ptr();
        ffi::sws_scale(
            scaler.as_mut_ptr(),
            source.data.as_ptr().cast(),
            source.linesize.as_ptr(),
            0,
            input.height() as c_int,
            destination.data.as_mut_ptr(),
            destination.linesize.as_ptr(),
        )
    };
    if rows_written != height as c_int {
        return Err("Local video sample could not be converted");
    }
    Ok(output)
}

fn resized_dimensions(width: u32, height: u32, max_size: i64) -> Option<(u32, u32)> {
    if max_size <= 0 {
        return None;
    }
    if max_size >= i64::from(width.max(height)) {
        return Some((width, height));
    }
    let (width, height) = if width > height {
        (
            max_size as u32,
            (f64::from(height) * (max_size as f64 / f64::from(width))) as u32,
        )
    } else {
        (
            (f64::from(width) * (max_size as f64 / f64::from(height))) as u32,
            max_size as u32,
        )
    };
    (width > 0 && height > 0).then_some((width, height))
}

fn effective_quality(raw: i64) -> u8 {
    // Pillow first narrows the signed Python integer to C int before libjpeg.
    match raw as i32 {
        -1 => 75,
        quality => quality.clamp(1, 100) as u8,
    }
}

pub(crate) fn format_names() -> Vec<String> {
    // SAFETY: The iterator yields static demuxer definitions owned by libav.
    unsafe {
        let mut state = ptr::null_mut();
        let mut names = Vec::new();
        loop {
            let format = ffi::av_demuxer_iterate(&raw mut state);
            if format.is_null() {
                break;
            }
            names.push(
                CStr::from_ptr((*format).name)
                    .to_string_lossy()
                    .into_owned(),
            );
        }
        names
    }
}

#[cfg(test)]
mod tests {
    use super::{PackedBgr, Rotation, allocate_bgr};

    #[test]
    fn packed_samples_exclude_row_padding_before_and_after_rotation() {
        // Given: A 3x2 frame with distinct BGR pixels and alignment padding on every row.
        for (rotation, order) in [
            (Rotation::None, [0, 1, 2, 3, 4, 5]),
            (Rotation::Clockwise, [3, 0, 4, 1, 5, 2]),
            (Rotation::Half, [5, 4, 3, 2, 1, 0]),
            (Rotation::Counterclockwise, [2, 5, 1, 4, 0, 3]),
        ] {
            let mut frame = allocate_bgr(3, 2).unwrap();
            let stride = frame.stride(0);
            assert!(stride > 9);
            assert!(frame.data(0).iter().all(|&byte| byte == 0));
            let pixel = |i: u8| [i, i + 10, i + 20];
            for (y, row) in frame.data_mut(0).chunks_exact_mut(stride).enumerate() {
                row.fill(0xff);
                let (pixels, _) = row[..9].as_chunks_mut::<3>();
                for (x, bytes) in pixels.iter_mut().enumerate() {
                    *bytes = pixel((y * 3 + x) as u8);
                }
            }

            // When: Preparing the owned sample for the JPEG encoder or Python.
            let sample = PackedBgr::new(rotation.apply(frame).unwrap()).unwrap();

            // Then: Each logical pixel occupies exactly three bytes in display order.
            assert_eq!(sample.as_ref(), order.map(pixel).as_flattened());
        }
    }
}
