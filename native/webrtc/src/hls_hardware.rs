//! VAAPI's encoder accepts hardware surfaces. Other retained H.264 encoders
//! accept software frames and allocate their devices inside libavcodec.

use ffmpeg_next::{codec, ffi, format, frame};
use std::{ffi::CString, ptr};

type Result<T> = std::result::Result<T, &'static str>;

struct Buffer(*mut ffi::AVBufferRef);

impl Drop for Buffer {
    fn drop(&mut self) {
        // SAFETY: Each Buffer owns one reference, even if allocation failed.
        unsafe { ffi::av_buffer_unref(&mut self.0) };
    }
}

pub(crate) struct VaapiFrames {
    frames: Buffer,
}

impl VaapiFrames {
    pub fn attach(
        encoder: &mut codec::encoder::video::Video,
        device: Option<&str>,
    ) -> Result<Self> {
        let name = device
            .map(CString::new)
            .transpose()
            .map_err(|_| "hls_hardware_unavailable")?;
        let argument = name.as_ref().map_or(ptr::null(), |value| value.as_ptr());
        let mut device = Buffer(ptr::null_mut());
        // SAFETY: The configuration and C string remain live through allocation.
        // The device, frames pool, and encoder each own their libav reference.
        unsafe {
            if ffi::av_hwdevice_ctx_create(
                &mut device.0,
                ffi::AVHWDeviceType::AV_HWDEVICE_TYPE_VAAPI,
                argument,
                ptr::null_mut(),
                0,
            ) < 0
            {
                return Err("hls_hardware_unavailable");
            }
            let frames = Buffer(ffi::av_hwframe_ctx_alloc(device.0));
            if frames.0.is_null() {
                return Err("hls_hardware_unavailable");
            }
            let context = &mut *(*frames.0).data.cast::<ffi::AVHWFramesContext>();
            context.format = ffi::AVPixelFormat::AV_PIX_FMT_VAAPI;
            context.sw_format = ffi::AVPixelFormat::AV_PIX_FMT_NV12;
            context.width = (*encoder.as_ptr()).width;
            context.height = (*encoder.as_ptr()).height;
            if ffi::av_hwframe_ctx_init(frames.0) < 0 {
                return Err("hls_hardware_unavailable");
            }
            let owned = ffi::av_buffer_ref(frames.0);
            if owned.is_null() {
                return Err("hls_hardware_unavailable");
            }
            (*encoder.as_mut_ptr()).hw_frames_ctx = owned;
            encoder.set_format(format::Pixel::VAAPI);
            Ok(Self { frames })
        }
    }

    pub fn upload(&self, source: &frame::Video) -> Result<frame::Video> {
        let mut target = frame::Video::empty();
        // SAFETY: attach initialized this pool for frames of the encoder's
        // dimensions. The source has that shape and format from the filter.
        unsafe {
            if ffi::av_hwframe_get_buffer(self.frames.0, target.as_mut_ptr(), 0) < 0
                || ffi::av_hwframe_transfer_data(target.as_mut_ptr(), source.as_ptr(), 0) < 0
                || ffi::av_frame_copy_props(target.as_mut_ptr(), source.as_ptr()) < 0
            {
                return Err("hls_upload_failed");
            }
        }
        target.set_kind(source.kind());
        Ok(target)
    }
}
