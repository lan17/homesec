# Pre-cutover clip preparation baseline

The baseline benchmark uses the pre-cutover Python YOLO worker and the
test-only OpenCV/Pillow VLM reference. Use the same Python environment, host,
and local YOLO weights for both runs. These commands run without a database,
camera, or provider connection. Point `BASELINE_SRC` at the `src` directory of
a pre-cutover checkout. The report below used the merged preflight revision.

```bash
PYTHONPATH="$BASELINE_SRC" uv run --no-sync python -m tests.homesec.bench_clip_preparation \
  --weights /path/to/yolo11n.pt \
  --output /tmp/homesec-clip-baseline.json
uv run --locked python -m tests.homesec.bench_clip_preparation \
  --native-worker --weights /path/to/yolo11n.pt \
  --output /tmp/homesec-clip-native.json
uv run --locked python -m tests.homesec.bench_clip_preparation \
  --native-images --output /tmp/homesec-native-images.json
```

For the fixed model corpus, add `--fixed-model-corpus` to each worker command.
Compare the resulting classes, confidence, and successful samples by clip name.

The [Mac arm64 report](performance-macos-arm64.json) retains three cold and nine
warm measurements per case, medians and p95 values, platform and library versions,
and the weight and clip digests. It measures the existing VLM thread boundary,
raw preparation inside a spawned worker, the complete process round trip, and
YOLO inference with the normal model cache. Spawned VLM times are a separate
measurement of the proposed process boundary. Peak RSS is the worker's
high-water mark, and OS thread counts are sampled every 5 ms. Use paired,
interleaved runs on the same host for any regression or speedup claim.

## Frozen comparison limits

Compare only matching frame identities, dimensions, orientations, and timestamp
labels. Each fixture's raw BGR limit is derived from clipping a one-level shift
in either direction. Its JPEG limit comes from the largest measured difference
from the existing Lanczos result using Pillow Lanczos or bicubic and quality
84, 85, or 86. All variants use the same resize dimensions. The upper MAE/p95
limits and lower SSIM limit are rounded outward at the precision shown in the
report. The outlying unfiltered OpenCV Lanczos4 comparison was rejected in
baseline review because it introduced visible aliasing on the portrait.

On the portrait, the fixed model detected `person` on the first sampled frame
with confidence `0.8803457618`. Repeated input produced the same result, and
both one-level color shifts retained the decision. The observed worst confidence
change rounded up to `0.0008`. Compare that run only with the same weights,
device, and settings. Exact classes, sample count, and early-exit behavior are
separate requirements. The untimed raw stream emits no images, so there is no
pixel threshold for that fixture.

These scripts and their OpenCV observations are test-only baselines. Installed
HomeSec uses the packaged native implementation for clip preparation. The image
comparison writes a JSON report and amplified per-sample difference images for
visual inspection, and fails on a frozen limit violation.

## Paired Mac ARM64 implementation measurements

The editable Mac ARM64 profile and the isolated, audited Linux ARM64 and
x86-64 installs each met every frozen comparison on 43 samples. The x86-64
check ran under emulation with CPython 3.13. On the Mac, the fixed model
produced identical classes, confidence, and sampled-frame counts for all
twelve clips. The portrait still triggered on its first sample.

Three alternating batches on the same Mac used the existing Python YOLO
model, the 320×320 portrait, and MPS. The warm measurements include dispatch
and IPC. Peak RSS is the worker high-water mark. Running other build work on
the host adds noise to the wall times, and the corpus is too small for a
general throughput claim.

| YOLO worker metric | OpenCV median / p95 | Native median / p95 |
| --- | ---: | ---: |
| Cold round trip (ms) | 1,245 / 1,277 | 1,386 / 1,437 |
| Warm round trip (ms) | 24.26 / 30.52 | 32.98 / 37.52 |
| Warm worker CPU (ms) | 17.40 / 19.26 | 16.85 / 19.57 |
| Warm peak worker RSS (MiB) | 535.53 / 547.05 | 520.08 / 526.00 |
| Warm observed worker threads | 20 / 20 | 5 / 5 |

Four additional alternating batches exercised the actual Python filter's
`detect()` entry point on the same portrait. The cold median/p95 were
1,351/1,371 ms for OpenCV and 1,320/1,340 ms for native. The warm median/p95
were 31.68/33.95 ms and 24.41/31.29 ms. The direction of the wall-time shift
varied between runners. The model decisions matched in both measurements.

Two actual OpenAI plugin comparisons used an intercepted provider boundary,
three clips, three alternating batches per clip, and five jobs per batch.
After isolating the preparation module, medians across runs were 6.5–7.3 ms
for the first legacy thread job and 111–115 ms for the first native process
job. The respective warm medians were 5.4–5.8 ms and 6.0–6.6 ms. Each five-job
batch, including cleanup, used 71–75 ms of CPU for the thread and 149–156 ms
for the process. Sample identity, count, and provider labels matched. The
process starts on the first eligible analysis, and the measured startup cost
requires acceptance before publication.

The review build, after moving Base64 message construction off the event loop,
measured a first-job median of 104.4 ms for native and 6.2 ms for the legacy
thread in the same three-clip provider-stub comparison. Warm medians were
5.6 and 5.1 ms. The successful samples and labels matched again.

In a separate comparison with both preparation paths running in spawned workers,
the portrait's warm median worker CPU was 18.55 ms for the reference and
12.70 ms for native. Peak worker RSS medians were 97.61 and 72.28 MiB, and
observed worker threads were 18 and 2. JPEG output was 10,278 and 10,307 bytes
respectively before Base64. This comparison isolates preparation and process
serialization. The intercepted provider comparison above captures the change
from the actual legacy thread boundary.
