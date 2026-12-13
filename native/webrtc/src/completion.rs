//! Private metadata bound to the same MP4 publication as the captured media.

use ffmpeg::{ffi, format, media};
use ffmpeg_next as ffmpeg;
use rustix::fs::{Mode, OFlags, open, openat};
use serde::{Deserialize, Serialize};
use std::ffi::{CStr, c_char, c_int};
use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::path::Path;
use std::ptr;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

pub(crate) const VERSION: u32 = 1;
const MAX_METADATA: usize = 4096;
// Last UTC microsecond representable by Python's datetime.
const MAX_TIMESTAMP_US: u64 = 253_402_300_799_999_999;
const INVALID: &str = "recording_completion_invalid";
const UNREADABLE: &str = "recording_file_invalid";
type Result<T> = std::result::Result<T, &'static str>;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Identity {
    completion_id: String,
    clip_id: String,
    camera_name: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Completion {
    version: u32,
    source_backend: String,
    identity: Identity,
    start_us: u64,
    end_us: u64,
    duration_us: u64,
}

impl Identity {
    pub(crate) fn new(id: &str, path: &Path, camera_name: String) -> Result<Self> {
        let identity = Self {
            completion_id: id.into(),
            clip_id: path
                .file_stem()
                .and_then(|s| s.to_str())
                .ok_or(INVALID)?
                .into(),
            camera_name,
        };
        identity.validate()?;
        Ok(identity)
    }

    fn validate(&self) -> Result<()> {
        let id = self.completion_id.as_bytes();
        if id.len() != 36
            || id[14] != b'4'
            || !matches!(id[19], b'8' | b'9' | b'a' | b'b')
            || !id.iter().enumerate().all(|(index, byte)| match index {
                8 | 13 | 18 | 23 => *byte == b'-',
                _ => byte.is_ascii_hexdigit(),
            })
        {
            return Err(INVALID);
        }
        let camera = self.camera_name.as_str();
        let clip = self.clip_id.as_str();
        if camera.len() > 255 || clip.len() > 255 {
            return Err(INVALID);
        }
        let slug = |name: &str| {
            !name.is_empty()
                && name
                    .chars()
                    .all(|c| c.is_alphanumeric() || matches!(c, '-' | '_'))
        };
        if slug(camera) && slug(clip) {
            return Ok(());
        }
        // RTSPSource keeps the original name when sanitization removes every
        // symbol. Allow that exact prefix only, and keep the suffix a slug.
        if camera.trim().is_empty()
            || matches!(camera, "." | "..")
            || camera
                .chars()
                .any(|c| c.is_alphanumeric() || c.is_control() || matches!(c, '-' | '/' | '\\'))
            || !clip
                .strip_prefix(camera)
                .and_then(|s| s.strip_prefix('_'))
                .is_some_and(slug)
        {
            return Err(INVALID);
        }
        Ok(())
    }

    pub(crate) fn finish(self, start: SystemTime, elapsed: Duration) -> Result<Completion> {
        let start_us = u64::try_from(
            start
                .duration_since(UNIX_EPOCH)
                .map_err(|_| INVALID)?
                .as_micros(),
        )
        .map_err(|_| INVALID)?;
        let duration_us = u64::try_from(elapsed.as_micros()).map_err(|_| INVALID)?;
        let completion = Completion {
            version: VERSION,
            source_backend: "rtsp".into(),
            identity: self,
            start_us,
            end_us: start_us.checked_add(duration_us).ok_or(INVALID)?,
            duration_us,
        };
        completion.validate()?;
        Ok(completion)
    }
}

impl Completion {
    fn validate(&self) -> Result<()> {
        self.identity.validate()?;
        if self.version != VERSION
            || self.source_backend != "rtsp"
            || self.start_us.checked_add(self.duration_us) != Some(self.end_us)
            || self.end_us > MAX_TIMESTAMP_US
        {
            return Err(INVALID);
        }
        Ok(())
    }

    pub(crate) fn encode(&self) -> Result<String> {
        let value = serde_json::to_string(self).map_err(|_| INVALID)?;
        if value.len() > MAX_METADATA {
            return Err(INVALID);
        }
        Ok(value)
    }
}

// The MOV demuxer seeks over media. Bound aggregate reads even when a bad index
// loops, leaving room for tables describing the writer's million-packet limit.
struct LocalInput {
    file: File,
    remaining: usize,
    deadline: Instant,
    cancelled: Arc<AtomicBool>,
}

impl LocalInput {
    fn check(&self) -> io::Result<()> {
        if self.remaining == 0
            || self.cancelled.load(Ordering::Relaxed)
            || Instant::now() >= self.deadline
        {
            return Err(io::ErrorKind::TimedOut.into());
        }
        Ok(())
    }
}

impl Read for LocalInput {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        self.check()?;
        let count = buf.len().min(self.remaining);
        let read = self.file.read(&mut buf[..count])?;
        self.remaining -= read;
        Ok(read)
    }
}

impl Seek for LocalInput {
    fn seek(&mut self, from: SeekFrom) -> io::Result<u64> {
        self.check()?;
        self.file.seek(from)
    }
}

unsafe extern "C" fn deny_secondary_open(
    _context: *mut ffi::AVFormatContext,
    _out: *mut *mut ffi::AVIOContext,
    _url: *const c_char,
    _flags: c_int,
    _options: *mut *mut ffi::AVDictionary,
) -> c_int {
    -ffi::EACCES
}

pub(crate) fn inspect(
    root: &Path,
    name: &str,
    deadline: Instant,
    cancelled: Arc<AtomicBool>,
) -> Result<Option<Completion>> {
    let path = Path::new(name);
    if !root.is_absolute()
        || root.as_os_str().len() > 4096
        || name.len() > 255
        || path.file_name().is_none_or(|file| file != name)
        || path.extension().is_none_or(|ext| ext != "mp4")
    {
        return Err(UNREADABLE);
    }
    let flags = OFlags::RDONLY | OFlags::CLOEXEC | OFlags::NOFOLLOW | OFlags::NONBLOCK;
    let directory = open(root, flags | OFlags::DIRECTORY, Mode::empty()).map_err(|_| UNREADABLE)?;
    let file = File::from(openat(directory, name, flags, Mode::empty()).map_err(|_| UNREADABLE)?);
    let stat = file.metadata().map_err(|_| UNREADABLE)?;
    if !stat.is_file() || stat.len() == 0 {
        return Err(UNREADABLE);
    }
    let source = LocalInput {
        file,
        remaining: 64 * 1024 * 1024,
        deadline,
        cancelled,
    };
    let mut io = format::context::StreamIo::from_read_seek(source).map_err(|_| UNREADABLE)?;
    // SAFETY: Only the bounded descriptor is readable. No filename is given to
    // libavformat, and nested references cannot open files or network protocols.
    // On failure avformat_open_input frees the context but not the custom AVIO.
    let input = unsafe {
        let mov = ffi::av_find_input_format(c"mov".as_ptr());
        if mov.is_null() {
            return Err("local_capability_unavailable");
        }
        let mut context = ffi::avformat_alloc_context();
        if context.is_null() {
            return Err(UNREADABLE);
        }
        (*context).pb = io.as_mut_ptr();
        (*context).flags |= ffi::AVFMT_FLAG_CUSTOM_IO;
        (*context).io_open = Some(deny_secondary_open);
        (*context).max_streams = 2;
        if ffi::avformat_open_input(&raw mut context, ptr::null(), mov, ptr::null_mut()) < 0 {
            return Err(UNREADABLE);
        }
        format::context::Input::wrap_with_custom_io(context, io)
    };
    // SAFETY: The format context owns this unmodified dictionary for the whole
    // borrow. Parse bytes directly since a file can contain non-UTF8 metadata.
    let bytes = unsafe {
        let entry = ffi::av_dict_get(
            (*input.as_ptr()).metadata,
            crate::recording::COMPLETION_KEY.as_ptr(),
            ptr::null(),
            ffi::AV_DICT_MATCH_CASE,
        );
        if entry.is_null() {
            return Ok(None);
        }
        CStr::from_ptr((*entry).value).to_bytes()
    };
    if bytes.len() > MAX_METADATA
        || !input
            .streams()
            .any(|s| s.parameters().medium() == media::Type::Video && s.frames() > 0)
    {
        return Err(INVALID);
    }
    let completion: Completion = serde_json::from_slice(bytes).map_err(|_| INVALID)?;
    completion.validate()?;
    Ok(Some(completion))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::recording::{Mp4Recorder, StreamConfig, Track};
    use std::fs;

    const ID: &str = "219841a4-51a8-45a7-a060-432f4c22a5c5";
    const FIXTURE: &str = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/recording/h264-aac-bframes.mp4"
    );

    fn inspect_file(root: &Path, name: &str) -> Result<Option<Completion>> {
        inspect(
            root,
            name,
            Instant::now() + Duration::from_secs(2),
            Arc::default(),
        )
    }

    fn with_metadata(path: &Path, data: &str) {
        ffmpeg::init().unwrap();
        let mut input = format::input(&Path::new(FIXTURE)).unwrap();
        let stream = input.stream(0).unwrap();
        let video = StreamConfig::copy(stream.parameters(), stream.time_base()).unwrap();
        let mut writer = Mp4Recorder::create(path, video, None).unwrap();
        let (_, first) = input.packets().next().unwrap();
        writer.push_packet(Track::Video, first).unwrap();
        writer.set_completion(data).unwrap();
        writer.finish().unwrap();
    }

    #[test]
    fn elapsed_capture_time_is_independent_of_subsequent_wall_clock_changes() {
        // Given: A simulated first-keyframe wall clock, years from the current time.
        let start = UNIX_EPOCH + Duration::from_micros(1_700_000_000_123_456);
        let id = Identity::new(ID, Path::new("front_motion.mp4"), "front".into()).unwrap();

        // When: The monotonic clock advances by a precise interval before finalization.
        let result = id.finish(start, Duration::from_micros(1_000_777)).unwrap();

        // Then: End time derives exclusively from the first timestamp and elapsed time.
        assert_eq!(result.start_us, 1_700_000_000_123_456);
        assert_eq!(result.end_us, 1_700_000_001_124_233);
        assert_eq!(result.duration_us, 1_000_777);
        assert_eq!(result.identity.completion_id, ID);
        assert_eq!(result.identity.clip_id, "front_motion");
    }

    #[test]
    fn symbol_only_camera_names_round_trip_without_allowing_path_components() {
        // Given: A camera whose original name is used verbatim in the filename.
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("📷!_motion_123.mp4");
        let data = Identity::new(ID, &path, "📷!".into())
            .unwrap()
            .finish(UNIX_EPOCH, Duration::from_secs(1))
            .unwrap()
            .encode()
            .unwrap();

        // When: The MP4 is published and independently inspected.
        with_metadata(&path, &data);
        let clip = inspect_file(temp.path(), "📷!_motion_123.mp4")
            .unwrap()
            .unwrap();

        // Then: The original identity survives while unsafe components remain refused.
        assert_eq!(clip.identity.camera_name, "📷!");
        assert_eq!(clip.identity.clip_id, "📷!_motion_123");
        for invalid in ["", " ", ".", "..", "/", "\\", "!\0", "!\n", "front!"] {
            let name = format!("{invalid}_motion_123.mp4");
            assert!(Identity::new(ID, Path::new(&name), invalid.into()).is_err());
        }
    }

    #[test]
    fn local_mp4s_preserve_more_completions_than_the_live_receipt_cache() {
        // Given: More independently muxed clips than the worker's 32 live receipts.
        let temp = tempfile::tempdir().unwrap();
        let mut expected = Vec::new();
        for index in 0..40 {
            let name = format!("front_motion_{index}.mp4");
            let id = format!("219841a4-51a8-45a7-a060-{index:012x}");
            let path = temp.path().join(&name);
            let data = Identity::new(&id, &path, "front".into())
                .unwrap()
                .finish(UNIX_EPOCH, Duration::from_micros(index))
                .unwrap()
                .encode()
                .unwrap();
            with_metadata(&path, &data);
            expected.push((name, data));
        }

        // When: Recovery reads every MP4 with no writer or receipt history available.
        for (name, data) in expected {
            let clip = inspect_file(temp.path(), &name).unwrap().unwrap();
            // Then: Even the oldest file retains the complete, original document.
            assert_eq!(clip.encode().unwrap(), data);
        }
    }

    #[test]
    fn invalid_or_oversized_markers_cannot_masquerade_as_unmarked_legacy_media() {
        // Given: Real MP4s with valid video but malformed or unsupported private tags.
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path();
        let good = Identity::new(ID, Path::new("clip.mp4"), "front".into())
            .unwrap()
            .finish(UNIX_EPOCH, Duration::from_micros(42))
            .unwrap()
            .encode()
            .unwrap();
        let cases = [
            "malformed".into(),
            good.replace("\"version\":1", "\"version\":2"),
            good.replace(ID, "not-a-uuid"),
            good.replace("front", "../other"),
            good.replace("rtsp", "ftp"),
            good.replace("\"end_us\":42", "\"end_us\":1"),
            format!("{good}{}", " ".repeat(MAX_METADATA)),
        ];
        for (index, data) in cases.iter().enumerate() {
            let name = format!("bad-{index}.mp4");
            with_metadata(&root.join(&name), data);

            // When: The local-only reader attempts recovery.
            let result = inspect_file(root, &name);

            // Then: A malformed marker is a stable refusal. A legacy file is simply unmarked.
            assert_eq!(result.unwrap_err(), INVALID, "case {index}");
        }
        fs::copy(FIXTURE, root.join("legacy.mp4")).unwrap();
        assert!(inspect_file(root, "legacy.mp4").unwrap().is_none());
    }

    #[test]
    fn local_reader_rejects_escapes_partial_files_and_unreadable_input() {
        // Given: A temporary recording directory with nonfinal, corrupt, and escaped paths.
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path().join("recordings");
        fs::create_dir(&root).unwrap();
        fs::copy(FIXTURE, temp.path().join("outside.mp4")).unwrap();
        fs::copy(FIXTURE, root.join("clip.mp4.partial")).unwrap();
        fs::write(root.join("empty.mp4"), []).unwrap();
        fs::write(root.join("corrupt.mp4"), b"not an MP4").unwrap();
        fs::create_dir(root.join("directory.mp4")).unwrap();
        std::os::unix::fs::symlink("../outside.mp4", root.join("link.mp4")).unwrap();
        std::os::unix::fs::symlink(&root, temp.path().join("alias")).unwrap();

        // When: A scanner presents values including a symlink and a parent reference.
        for name in [
            "clip.mp4.partial",
            "missing.mp4",
            "empty.mp4",
            "corrupt.mp4",
            "directory.mp4",
            "link.mp4",
            "../outside.mp4",
        ] {
            // Then: The reader refuses each candidate before it can supply a completion.
            assert_eq!(inspect_file(&root, name).unwrap_err(), UNREADABLE, "{name}");
        }
        fs::copy(FIXTURE, root.join("clip.mp4")).unwrap();
        assert_eq!(
            inspect_file(&temp.path().join("alias"), "clip.mp4").unwrap_err(),
            UNREADABLE
        );
    }
}
