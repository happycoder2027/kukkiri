# Detection stage and RAM experiments — 2026-12-04

Measured on the RTX 5090 using only `generated-detection-stress-1080p60.mp4`,
the repository-generated geometric fixture. No user media was opened or decoded.
These are measurement scripts and process-local prototypes; production detection,
checkpoint formats, model weights and GUI behavior are unchanged.

## Method

- Lada v4 Fast, CUDA FP16, threshold 0.05, batch 16, 240 frames at 1920×1080.
- Three warmed runs per case; report the run with median elapsed time.
- OpenCV and Torch each use one CPU thread. The threaded prototype explicitly
  adds three preprocessing worker threads. No multiprocessing model copies.
- The sparse set has 19 detected objects across 240 frames. The dense set repeats
  the 19 positive generated frames until all 240 frames contain a detection.
  Dense timings are a stress experiment, not a representative personal video.
- `ram_*` and `prototype_*` measure `detect_frames`, excluding scene cuts,
  tracking, checkpoint writes and initial decoding. Comparisons within these
  groups use identical frames. `full_scan_*` retains those scan stages (writes
  only where explicitly named), including source metadata inspection.
- Every detector variant checks object counts, classes, boxes and full-resolution
  mask pixels against its reference. All checks passed exactly: box delta 0 px,
  minimum mask IoU 1.0. No approximate mask upsampling was introduced.
- Validation/packing for the comparison happens outside timed detection. NVML
  sampling is approximate and its utilization averaging can span adjacent cases;
  short-run GPU percentages are not the speed measurement.

## Where the detector's time goes

Normal synchronized Ultralytics stage timers, RAM input, dense generated set:

| Work for 240 frames | Seconds | Share of detector wall time |
| --- | ---: | ---: |
| Preprocessing: resize, layout/color conversion, upload, FP16 normalization | 0.193 | 25.1% |
| Network forward | 0.099 | 12.8% |
| NMS and source-resolution native mask construction | 0.205 | 26.7% |
| Adapter: D2H, CPU thresholding, bounds and Detection objects | 0.271 | 35.1% |
| Other predictor bookkeeping | ~0.003 | ~0.4% |
| Total | 0.770 | 100% |

Letterboxing alone took about 0.102 s, already included in preprocessing.
The old production log's `inference_s ≈ 480` times the complete detector wrapper,
not just neural-network forward. This experiment proves that distinction; it
does not establish the exact substage split of that historical run, whose media
was deliberately not processed. Sparse inputs have substantially less native
mask and adapter work, illustrating why object density matters.

Removing the framework's six profiling synchronizations per batch did not
produce a repeatable speedup. They are not six independent full-duration waits;
some work needs completion anyway. Increasing batch size or simply deleting
these calls does not address the measured CPU and mask-processing costs.

## RAM comparison with scan stages retained

Sparse generated set, no checkpoint unless specified:

| Full scan mode | Frames/s | Seconds |
| --- | ---: | ---: |
| OpenCV decode with existing prefetch | 314 | 0.763 |
| Strict FFmpeg rawvideo pipe decode | 208 | 1.152 |
| Frames already decoded in RAM | 431 | 0.557 |
| Decoded RAM + current durable disk checkpoint | 332 | 0.723 |
| Decoded RAM + SQLite in-memory checkpoint payloads | 404 | 0.594 |

Decoded-frame RAM storage measured 1.390 GiB for just four seconds of footage.
Loading those frames once cost 0.416 s in the final invocation (not included in
steady-state RAM numbers). Thus preloading is useful for reuse experiments but
is not free for a first scan. The decoded-RAM vs OpenCV comparison is 1.37×;
it removes decoding and its resource contention, not just physical disk reads.
It is **not** an experiment with the compressed MP4 on a RAM disk. Repeated file
reads can already be served by the OS page cache, while decoding still costs CPU.

The FFmpeg pipe control is slower on this short, full-HD fixture; it includes
decoder startup and approximately 1.49 GB of raw pixel transfer through a pipe.
It does not prove the decoder cost on the prior long video. That log reported
only 0.37 s of exposed decode waiting during a 770 s scan, so there is no evidence
that physical source-file reads explain its 480 s detector subtotal.

Moving the checkpoint payloads to memory saves about 0.129 s for this sparse
fixture (1.22× full scan), while retaining the same mask compression. It is an
experimental ceiling without crash durability, **not** a proposed production
checkpoint policy. The RAM control still creates an empty disk container during
initialization, then redirects batch storage to SQLite memory. The production
115 s checkpoint subtotal also includes serialization/compression: its disk vs
CPU split depends on mask density and cannot be inferred from this sparse case.

At 1080p60, raw BGR frames occupy about 22.4 GB per minute or 1.34 TB per hour.
A 64 GB machine should use bounded RAM queues and reusable prepared batches,
rather than preload an entire long source as decoded frames.

## Prototypes with identical output

All rows below are detector-only, already decoded RAM input. The prototype
reference also disables the profiling synchronizations, which showed no material
gain. Integer thresholding and downloads are grouped in the first prototype.

| Variant | Sparse frames/s | Dense frames/s |
| --- | ---: | ---: |
| Reference | 710 | 312 |
| Batch D2H + integer mask threshold | 750 | 391 |
| Also batch native mask upsampling/cropping | 758 | 423 |
| Also prepare CPU batches with three threads, preparation time included | **1315** | **563** |
| All preprocessed GPU input tensors already cached (ceiling only) | 1876 | 652 |

The integer comparison matters: native masks are already uint8 0/1, but the
adapter compares every full-resolution pixel against the floating-point value
0.5. Comparing against integer zero yields the same boolean mask with less CPU
work. The first prototype reduces dense adapter time from about 0.27 to 0.11 s.
Batching only the downloads, with the old floating comparison retained, reached
326 frames/s, a small improvement over 312; D2H alone is not the whole adapter.

The native-mask prototype retains each image's prototype/coefficients product,
then groups source-resolution interpolation and cropping across masks and checks
validity in one small CPU transfer. It does not lower mask resolution or change
boxes, model inputs, confidence, interpolation policy or NMS decisions.

The threaded prototype includes submitting CPU work, waiting for it, conversion
and GPU upload in elapsed time; it is **not** the cached-tensor ceiling. It uses
the same generated frames with three resize/layout workers. Its measured gain
is 1.85× sparse and 1.80× dense detector throughput. Production would need a
bounded two-to-four-batch queue; this small experiment submits all fifteen
fixture batches and does not implement arbitrary-source/OOM recovery.

## Implementation priorities supported by these results

1. Pipeline CPU resize/layout preparation with inference using a bounded RAM
   queue. Keep inputs and outputs ordered, preserving source-frame identity.
2. Remove unnecessary floating mask comparisons; batch native mask work and
   result transfers with a memory limit and fallback. Validate mixed source
   sizes, empty masks, multiple objects and OOM retry before shipping.
3. Remove the separate full-resolution GPU upload used for scene histograms by
   sharing prepared data or computing the required small histogram while frames
   are being prepared. Preserve scene-cut semantics with targeted validation.
4. Overlap ordered tracking/checkpoint work with inference. Reduce duplicate mask
   encoding and durable-commit overhead while retaining recoverable progress.

No full-scan 3× gain has been demonstrated. Conversely, treating the historical
480 s wrapper subtotal as irreducible GPU work is unsupported. Stage optimizations
and pipeline overlap must be measured together; their separate speedups cannot
be multiplied into an overall claim.

## Reproduce

The script has no arbitrary media-input argument. Default input is fixed to the
generated fixture, and the decoded-frame allocation is bounded to 240 frames.
On Windows, use the same FFmpeg PATH as the local app launcher:

```powershell
$env:PATH = "$env:LOCALAPPDATA\Programs\kukkiri\ffmpeg;" + $env:PATH
.local-runtime/python.exe scripts/benchmark_detection_stages_gpu.py
.local-runtime/python.exe scripts/benchmark_detection_stages_gpu.py --prototypes-only
```

The second invocation appends/replaces prototype rows without rerunning the
unchanged full-scan controls. Raw run timings, native stage totals, validation
metrics and telemetry are in `2026-12-04-detection-stages-gpu.json` alongside this
report. These two commands explicitly use CUDA and should be run while it is idle.
