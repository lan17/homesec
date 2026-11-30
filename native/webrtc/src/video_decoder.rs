//! Select the software implementation independently of hardware probing.

use ffmpeg_next::{Codec, codec};

pub(crate) fn software_video_decoder(id: codec::Id) -> Option<Codec> {
    match id {
        // FFmpeg's native AV1 decoder requires a hardware accelerator.
        codec::Id::AV1 => codec::decoder::find_by_name("libdav1d"),
        _ => codec::decoder::find(id),
    }
}
