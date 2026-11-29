# Tasks

- [x] Verify H.264/AC-3 copy using the existing recorder with rotation, original audio packets, and no executable available to the helper.
- [x] Verify remaining negotiated native recording profiles and fallback ownership, including copy, AAC conversion, HEVC, wall-clock timing, and publication on rotation and stop.
- [x] Verify standalone and shared native motion, hardware selection and one software retry, grayscale parity, bounded stop, and reconnect behavior.
- [x] Verify native WebRTC copy and conversion, viewer delivery, shared-input failure recovery, and recording isolation.
- [x] Verify real native HLS segments and audio, rolling playlist, software fallback, recording priority, and cleanup.
- [x] Audit production launch paths and verify the application on macOS and native helper on Linux ARM64 with media executables absent.
- [x] Run the no-CLI software checks in emulated Linux x86-64.
- [ ] Validate physical Linux hardware and representative real camera configurations in the coverage matrix.
- [ ] Run strict OpenSpec and full repository validation, then repeat independent review rounds until clean.
