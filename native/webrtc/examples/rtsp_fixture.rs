//! Loopback cameras for the packaged Python runtime check. Never installed.
#[path = "../tests/support/rtsp_camera.rs"]
mod rtsp_camera;

use rtsp_camera::RtspCamera;
use std::io::Write;

fn main() {
    let main = RtspCamera::start("H264_AAC");
    let detect = RtspCamera::start("SUBSTREAM");
    let invalid = RtspCamera::start("AUDIO_ONLY");
    println!("{} {} {}", main.url, detect.url, invalid.url);
    std::io::stdout().flush().unwrap();
    for line in std::io::stdin().lines() {
        match line.unwrap().as_str() {
            "offline" => detect.set_offline(true),
            "online" => detect.set_offline(false),
            _ => panic!("unexpected fixture command"),
        }
    }
    assert!(main.count("PLAY") > 0 && detect.count("PLAY") > 0);
}
