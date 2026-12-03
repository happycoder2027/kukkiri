# Square-frame restoration cost

Investigation used application logs and source code only. No personal source, output video, image or
mask sidecar was opened, decoded or processed.

The latest square run requested a 20-second section at source time 530 seconds. The log records a
1080×1080, 60 fps source of 1,761 seconds, then exactly **1,200 processed frames**. It ran the cropped
reviewed-mask pipeline, not whole-picture restoration. Source length can affect opening/seeking/cutting,
but the recorded restoration pass did not schedule the entire source.

The run reports 22 LTX clips (43.444 s host timing), 11 primary clips (0.9159 s), and 88.1801 s in the
blend/smoothing stage across 1,200 frames. Its final loop progress was 13 fps; total elapsed time including
preparation was 118 seconds. The most recent widescreen run available in the logs was a **5-second**
section, not 20 seconds: 300 frames, 11 LTX clips, 19.6252 s in blending, and 49 seconds total including
preparation. These have different regions, clip routing and durations, so they are not controlled
resolution comparisons. GPU work overlaps host stages, so these timings must not be added as independent
wall-clock components. The logs support investigating smoothing/compositing, not blaming source duration.

The source-motion guide was capped only on its longest edge (640 pixels). For 1920×1080 it therefore
used 640×360; a 1080×1080 source used **640×640**, 1.78 times as many guide pixels despite fewer source
pixels. Dense forward/backward optical flow operates on that guide each active frame.

The guide now also has a **230,400-pixel area budget**, keeping aspect ratio and the 640-pixel edge cap.
Square guides become 480×480, while 1080p widescreen remains 640×360. This does not resize the output or
the model restoration crop. It lowers motion-estimation resolution on square/tall footage. Very small
motion details can have less precise flow; existing confidence gates remain active. Generated moving
texture tests verify useful smoothing at both guide sizes.

## Controlled stage benchmark

`scripts/benchmark_temporal_blend.py` uses generated tensors, the real crop blend, local-mean correction
and 60% temporal smoothing. It does not load a restoration model or read any video. It measures 40 frames
per repeat after six warmup frames, with three repeats on the RTX 5090. Identical 640×640 crops are used.

| Generated frame | Previous guide | New guide | Previous stage fps | New stage fps |
|---|---|---|---:|---:|
| 1080×1080 | 640×640 | 480×480 | 38.39 | 72.30 |
| 1920×1080 | 640×360 | 640×360 | 71.71 | 71.30 |

That is approximately **1.88× faster for the square blend/smoothing stage**. Widescreen variation is under
1%. These are warmed, simulated-restoration stage measurements, not an end-to-end guarantee for personal
footage or a statement about real restoration quality. The application also records `guide_hw`, `guide_s`
and `flow_s` in temporal performance statistics so a subsequent user-run log can identify this cost.

Raw benchmark settings/results: [`benchmarks/2026-12-03-square-temporal.json`](benchmarks/2026-12-03-square-temporal.json).
