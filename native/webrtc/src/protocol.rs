use crate::motion::{MotionConfig, MotionDetector, MotionObservation};
use serde::{Deserialize, Serialize};

pub const MAX_CONTROL_BYTES: usize = 256 * 1024;
pub const MAX_SDP_BYTES: usize = 128 * 1024;

/// Camera reader ownership and recording receipt protocol.
pub(crate) const CAPTURE_PROTOCOL_VERSION: u32 = 1;

#[derive(Deserialize)]
pub struct Request {
    pub request_id: String,
    #[serde(flatten)]
    pub operation: Operation,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NativeOperationSettings {
    pub pixel_threshold: u64,
    pub min_changed_pct: f64,
    pub blur_kernel: usize,
    pub recording_sensitivity_factor: f64,
}

impl NativeOperationSettings {
    pub(crate) fn into_detector(self) -> Result<MotionDetector, &'static str> {
        let config = MotionConfig {
            pixel_threshold: self.pixel_threshold,
            min_changed_pct: self.min_changed_pct,
            blur_kernel: self.blur_kernel,
            recording_sensitivity_factor: self.recording_sensitivity_factor,
        };
        // The detector preserves Python's infinity comparisons. Only finite
        // settings and thresholds are valid on the worker protocol.
        if !config.min_changed_pct.is_finite()
            || !config.recording_sensitivity_factor.is_finite()
            || !config.recording_threshold().is_finite()
        {
            return Err("invalid_motion_config");
        }
        MotionDetector::new(config).map_err(|_| "invalid_motion_config")
    }
}

pub(crate) fn valid_motion_read(timeout: f64, threshold: Option<f64>) -> bool {
    (0.0..=120.0).contains(&timeout)
        && threshold.is_none_or(|value| value.is_finite() && value >= 0.0)
}

#[derive(Serialize)]
pub struct Observation {
    pub changed_pixels: usize,
    pub changed_pct: f64,
    pub motion: bool,
}

impl From<MotionObservation> for Observation {
    fn from(value: MotionObservation) -> Self {
        Self {
            changed_pixels: value.changed_pixels,
            changed_pct: value.changed_pct,
            motion: value.motion,
        }
    }
}

#[derive(Clone, Copy, Default, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum MotionBackend {
    #[default]
    Software,
    Vaapi,
    Cuda,
    Qsv,
    Videotoolbox,
}

impl MotionBackend {
    pub fn name(self) -> &'static str {
        match self {
            Self::Software => "software",
            Self::Vaapi => "vaapi",
            Self::Cuda => "cuda",
            Self::Qsv => "qsv",
            Self::Videotoolbox => "videotoolbox",
        }
    }
}

/// The same negotiated timing fields travel with each shared consumer.
/// Missing fields preserve the original camera-clock protocol.
#[derive(Clone, Copy, Default, Deserialize)]
pub struct CaptureTiming {
    #[serde(default)]
    pub timestamp_mode: RecordingTimestampMode,
    #[serde(default)]
    pub repair_small_stream_dts: bool,
}

#[derive(Deserialize)]
#[serde(tag = "command", rename_all = "snake_case")]
pub enum Operation {
    Start {
        rtsp_url: Option<String>,
        connect_timeout_s: Option<f64>,
        io_timeout_s: Option<f64>,
        preview_settings: Option<PreviewSettings>,
        #[serde(flatten)]
        timing: CaptureTiming,
    },
    StartMotion {
        motion_id: Option<String>,
        rtsp_url: String,
        #[serde(default)]
        backend: MotionBackend,
        device: Option<String>,
        #[serde(default)]
        pre_roll_s: f64,
        audio_mode: Option<RecordingAudioMode>,
        #[serde(flatten)]
        timing: CaptureTiming,
        motion_config: NativeOperationSettings,
        frame_queue_size: usize,
        connect_timeout_s: f64,
        io_timeout_s: f64,
    },
    ReadMotion {
        motion_id: Option<String>,
        threshold: f64,
        wait_timeout_s: f64,
    },
    DiscardFrame {
        motion_id: Option<String>,
        wait_timeout_s: f64,
    },
    StopMotion {
        motion_id: Option<String>,
    },
    StartRecording {
        recording_id: String,
        completion_camera: Option<String>,
        #[serde(default)]
        use_pre_roll: bool,
        rtsp_url: String,
        output_path: String,
        audio_mode: RecordingAudioMode,
        #[serde(flatten)]
        timing: CaptureTiming,
        connect_timeout_s: f64,
        io_timeout_s: f64,
    },
    StopRecording {
        recording_id: String,
        #[serde(default)]
        report_finalized: bool,
    },
    RecordingStatus {
        recording_id: String,
    },
    StopPreview,
    Offer {
        session_id: String,
        sdp: String,
        lease_seconds: f64,
        lease_expires_at: Option<f64>,
    },
    Renew {
        session_id: String,
        lease_seconds: f64,
        lease_expires_at: Option<f64>,
    },
    Close {
        session_id: String,
    },
    Status,
    Stop,
}

#[derive(Clone, Copy, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum RecordingAudioMode {
    Copy,
    Aac,
    None,
}

#[derive(Clone, Copy, Default, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum RecordingTimestampMode {
    #[default]
    Stream,
    Wallclock,
}

/// Existing preview choices, kept independent of the concrete encoder library.
#[derive(Clone, Copy, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PreviewSettings {
    pub video_codec: PreviewVideoCodec,
    pub audio_enabled: bool,
    #[serde(default)]
    pub isolated_input: bool,
}

#[derive(Clone, Copy, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum PreviewVideoCodec {
    Copy,
    H264,
}

impl Default for PreviewSettings {
    fn default() -> Self {
        Self {
            video_codec: PreviewVideoCodec::Copy,
            audio_enabled: false,
            isolated_input: false,
        }
    }
}

#[derive(Default, Serialize)]
pub struct Reply {
    pub request_id: String,
    pub ok: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub event: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub motion_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub motion_backend: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub observation: Option<Observation>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub frame_available: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub recording_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub recording_active: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub recording_finished: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub recording_finalized: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub recording_completion: Option<crate::completion::Completion>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error_code: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sdp: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub state: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub viewer_count: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub active_session_count: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub media_active: Option<bool>,
}

impl Reply {
    pub fn success(request_id: String) -> Self {
        Self {
            request_id,
            ok: true,
            ..Self::default()
        }
    }
    pub fn error(request_id: String, error_code: &'static str) -> Self {
        Self {
            request_id,
            error_code: Some(error_code),
            ..Self::default()
        }
    }
}

pub enum Control<T> {
    Request(T),
    End,
}

/// Shared bounded stdin transport. A malformed or unfinished message ends the worker.
pub fn controls<T: Send + 'static>(
    waker: std::sync::Arc<mio::Waker>,
    decode: fn(&[u8]) -> Option<T>,
) -> std::sync::mpsc::Receiver<Control<T>> {
    use std::io::{self, BufRead, Read};
    let (sender, receiver) = std::sync::mpsc::sync_channel(16);
    std::thread::spawn(move || {
        let mut input = io::stdin().lock();
        loop {
            let mut bytes = Vec::new();
            let read = (&mut input)
                .take((MAX_CONTROL_BYTES + 1) as u64)
                .read_until(b'\n', &mut bytes);
            let Ok(size) = read else { break };
            if size == 0 || size > MAX_CONTROL_BYTES || bytes.last() != Some(&b'\n') {
                break;
            }
            let Some(request) = decode(&bytes) else { break };
            if sender.send(Control::Request(request)).is_err() {
                return;
            }
            let _ = waker.wake();
        }
        let _ = sender.send(Control::End);
        let _ = waker.wake();
    });
    receiver
}

struct Output {
    bytes: Vec<u8>,
    completed: std::sync::mpsc::SyncSender<bool>,
}

/// An abandoned parent cannot block the camera lifecycle on a full stdout pipe.
/// A single writer preserves reply order; both queueing and completion are bounded.
pub fn output(value: &impl Serialize) -> Result<(), Box<dyn std::error::Error>> {
    use std::io::{self, Write};
    use std::sync::{OnceLock, mpsc};
    use std::time::Duration;
    static WRITER: OnceLock<mpsc::SyncSender<Output>> = OnceLock::new();
    let writer = WRITER.get_or_init(|| {
        let (sender, receiver) = mpsc::sync_channel::<Output>(1);
        std::thread::spawn(move || {
            let mut stdout = io::stdout().lock();
            while let Ok(message) = receiver.recv() {
                let written = stdout
                    .write_all(&message.bytes)
                    .and_then(|_| stdout.flush())
                    .is_ok();
                let _ = message.completed.try_send(written);
                if !written {
                    return;
                }
            }
        });
        sender
    });
    let mut bytes = serde_json::to_vec(value)?;
    // SDP escaping can expand otherwise bounded signaling strings.
    if bytes.len() > MAX_CONTROL_BYTES * 4 {
        return Err("control_output_overflow".into());
    }
    bytes.push(b'\n');
    let (completed, acknowledgement) = mpsc::sync_channel(1);
    writer
        .try_send(Output { bytes, completed })
        .map_err(|_| "control_output_failed")?;
    match acknowledgement.recv_timeout(Duration::from_millis(500)) {
        Ok(true) => Ok(()),
        _ => Err("control_output_failed".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn motion_settings_refuse_nonfinite_values_at_the_worker_boundary() {
        // Given: The detector itself allows infinity for Python parity.
        for (minimum, sensitivity) in [(f64::INFINITY, 1.0), (1.0, f64::INFINITY)] {
            let settings = NativeOperationSettings {
                pixel_threshold: 10,
                min_changed_pct: minimum,
                blur_kernel: 0,
                recording_sensitivity_factor: sensitivity,
            };
            // When: Either worker constructs the detector from protocol settings.
            let result = settings.into_detector();
            // Then: The same refusal is returned before opening the camera.
            assert!(matches!(result, Err("invalid_motion_config")));
        }
    }

    #[test]
    fn motion_reads_and_discards_accept_only_bounded_waits_and_finite_thresholds() {
        // Given: Both queue operations use the same wait limit, but only reads have thresholds.
        // When: A wait or threshold is outside its allowed range.
        for value in [-1.0, f64::NAN, f64::INFINITY] {
            assert!(!valid_motion_read(value, None));
            assert!(!valid_motion_read(0.0, Some(value)));
        }
        // Then: Both wait endpoints are inclusive and thresholds can exceed 100 percent.
        assert!(!valid_motion_read(121.0, None));
        assert!(valid_motion_read(120.0, None));
        assert!(valid_motion_read(0.0, Some(0.0)));
        assert!(valid_motion_read(120.0, Some(101.0)));
    }
}
