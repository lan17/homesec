//! Keep the preparation extension linked to the private static media build.

use std::{env, path::PathBuf};

const BUILD_HINT: &str = "Build through HomeSec's package backend or native/webrtc/build_native.py --profile preparation";

fn required_environment(key: &str) -> String {
    println!("cargo:rerun-if-env-changed={key}");
    env::var(key).unwrap_or_else(|_| panic!("Missing {key}. {BUILD_HINT}"))
}

fn main() {
    println!("cargo:rerun-if-env-changed=FFMPEG_DIR");
    assert!(
        env::var_os("FFMPEG_DIR").is_none(),
        "FFMPEG_DIR bypasses the private pkg-config paths. {BUILD_HINT}"
    );
    let prefix = PathBuf::from(required_environment("HOMESEC_FFMPEG_PREFIX"));
    let dav1d = PathBuf::from(required_environment("HOMESEC_DAV1D_PREFIX"));
    let identity = required_environment("HOMESEC_NATIVE_BUILD_ID");
    assert!(
        prefix.is_absolute(),
        "Private FFmpeg path must be absolute. {BUILD_HINT}"
    );
    assert_eq!(
        prefix.file_name().and_then(|name| name.to_str()),
        Some(identity.as_str()),
        "Private FFmpeg build identity differs from its installation. {BUILD_HINT}"
    );
    assert_eq!(
        required_environment("HOMESEC_FFMPEG_PROFILE"),
        "preparation",
        "The preparation extension requires its own FFmpeg profile. {BUILD_HINT}"
    );
    for key in ["PKG_CONFIG_LIBDIR", "PKG_CONFIG_PATH"] {
        let value = required_environment(key);
        let paths: Vec<_> = env::split_paths(&value).collect();
        assert_eq!(
            paths,
            [prefix.join("lib/pkgconfig"), dav1d.join("lib/pkgconfig")],
            "{key} must contain only the private FFmpeg and dav1d directories. {BUILD_HINT}"
        );
    }
    for library in ["avcodec", "avformat", "avutil", "swscale"] {
        for path in [
            prefix.join(format!("lib/lib{library}.a")),
            prefix.join(format!("lib/pkgconfig/lib{library}.pc")),
        ] {
            println!("cargo:rerun-if-changed={}", path.display());
            assert!(
                path.is_file(),
                "Missing private static FFmpeg artifact. {BUILD_HINT}"
            );
        }
    }
    for path in [
        dav1d.join("lib/libdav1d.a"),
        dav1d.join("lib/pkgconfig/dav1d.pc"),
    ] {
        println!("cargo:rerun-if-changed={}", path.display());
        assert!(
            path.is_file(),
            "Missing private static dav1d artifact. {BUILD_HINT}"
        );
    }
    assert!(
        prefix.join(".complete").is_file() && dav1d.join(".complete").is_file(),
        "Incomplete private FFmpeg build. {BUILD_HINT}"
    );
    println!("cargo:rustc-env=HOMESEC_NATIVE_BUILD_ID={identity}");
    if env::var_os("CARGO_FEATURE_EXTENSION_MODULE").is_some() {
        pyo3_build_config::add_extension_module_link_args();
    }
}
