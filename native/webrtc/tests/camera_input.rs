//! Exercise the native source at its offline and localhost RTSP boundaries.

#[path = "../src/camera_input.rs"]
mod camera_input;
#[path = "../src/packet.rs"]
mod packet;
#[path = "../src/recording.rs"]
mod recording;
#[path = "support/rtsp_camera.rs"]
mod rtsp_camera;
#[path = "../src/video_decoder.rs"]
mod video_decoder;
