# Clip preparation reference corpus

These fixtures freeze the OpenCV/Pillow behavior used by HomeSec before the native
reader cutover. All clips are synthetic RGB patterns generated here except the
NASA portrait described below. The corpus contains no private camera footage.

| Fixture | Coverage |
| --- | --- |
| `h264-bframes.mp4` | Fixed-rate H.264 with B-frames and an explicit sample count |
| `mpeg4-part2.avi` | MPEG-4 Part 2 in an alternate container supported by configured FTP imports |
| `hevc-uncounted.mkv` | HEVC in Matroska, where the count is estimated from duration and FPS |
| `variable-rate.mov` | Variable timestamps and enough samples to exercise time-based seek beyond the initial keyframe |
| `nonzero-start.mp4` | First packet at 2.5 seconds, with labels relative to the clip start |
| `untimed.h264` | No packet PTS or container duration; the observed frame-count value is nonpositive and neither consumer reads a sample |
| `two-video-streams.mp4` | Different-sized video streams; OpenCV opens the first even though the second is marked default |
| `truncated.mp4` | A valid header and missing tail payload; YOLO stops at the first selected read failure while VLM continues |
| `rotate-{90,180,270}.mp4` | A non-square source and display matrices with asymmetric corners to distinguish all three orientations |
| `astronaut-person.mp4` | A positive fixed-model YOLO input for confidence-repeatability measurements |

Each synthetic frame includes a six-bit frame number and four differently colored
corners. The manifest records the **requested index** and the **decoded frame
identity** separately. They differ for some VFR seeks. For example, VLM requests
index 28 in `variable-rate.mov` and receives authored frame 41. In the truncated
clip, read 6 fails and the later VLM seeks to 9 and 12 both return authored frame
6 with its original label. The reference records these observations without
normalizing them.

`manifest.json` records source file hashes, observed container/packet properties,
OpenCV metadata, the selected reads for both consumers, sample labels and sizes,
representative BGR probes, BGR/JPEG hashes and encoded sizes. The accompanying
tests replay the reader behavior and check the YOLO model and VLM HTTP boundaries.
Hashes record the particular reference environment shown in the manifest.
Fixture identity and structural expectations remain useful across builds; pixel
or JPEG byte differences across builds need separate image-parity evidence.
The Linux arm64 OpenCV 4.12 headless wheel replayed the same selected identities,
labels and read outcomes. Its FFmpeg 59 backend reports a different nominal FPS
and nonpositive frame-count sentinel for `untimed.h264` than the macOS FFmpeg
61 backend. Both report no usable count and read zero samples.

## Local reproduction

```sh
uv run --locked python -m tests.homesec.fixtures.clip_preparation.generate
uv run --locked pytest -q tests/homesec/test_clip_preparation_baseline.py
```

Generation uses FFmpeg and ffprobe as development tools, with the libx264 and
libx265 encoders available. The checked-in corpus was generated with FFmpeg 9.1;
running the generator with a different FFmpeg/encoder build can change the
encoded bytes. Test replay needs the locked Python reference packages and the
checked-in clips. It makes no network/provider/model requests. The baseline
module belongs to tests and benchmarks only. Use `--manifest-only` to capture
the results of the installed decoder against the existing assets. Review any
reference changes against the authored fixture properties before replacing the
tracked manifest.

`astronaut-person.mp4` is derived from the public-domain NASA photograph of
astronaut Eileen Collins distributed in [scikit-image 0.25.2](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.astronaut).
The input is [`astronaut.png` from that tag](https://raw.githubusercontent.com/scikit-image/scikit-image/v0.25.2/skimage/data/astronaut.png),
SHA-256 `88431cd9653ccd539741b555fb0a46b61558b301d4110412b5bc28b5e3ea6cb5`.
Only the derived MP4 is checked in. The generator preserves it. To rederive it,
use the verified input image with FFmpeg 9.1.

```sh
ffmpeg -hide_banner -loglevel error -n -loop 1 -framerate 8 -i astronaut.png \
  -vf scale=320:320:flags=lanczos -frames:v 8 -an -map_metadata -1 \
  -c:v libx264 -g 8 -bf 2 -threads 1 -pix_fmt yuv420p astronaut-person.mp4
```


`av1-software.mp4` is an additional software decoder regression fixture outside
the frozen performance corpus. It was generated with
`ffmpeg -f lavfi -i testsrc2=size=96x64:rate=15 -t 1 -an -c:v libsvtav1 -crf 30 -preset 10 -pix_fmt yuv420p av1-software.mp4`.
