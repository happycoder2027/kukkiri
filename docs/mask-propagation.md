# Confidence controls and motion-aware correction tracking

The detector's custom confidence cutoff is now available in the main GUI, mask review and the `detect`
CLI. It accepts `0 < threshold <= 1`, overrides the sensitivity preset, and is saved in the detected
project's detector metadata. Presets and their existing cutoffs remain unchanged when custom confidence
is off. The main GUI remembers the checkbox and numeric value. Lowering this value changes which
candidate regions are accepted; it does not change the detector's pixel-mask threshold or model weights.

Tracking is a separate operation on the selected region's **manual corrections**. The interval has its
own start-inclusive/end-exclusive original-source timestamps. It supports paint, erase, drawn polygons
and edited automatic outlines; it never copies the source frame's whole automatic segmentation.
Multiple manual anchors partition a shot by proximity. Current-frame-only mode protects other manual
anchors and stops before crossing them. Saved generated masks do not become anchors unless edited.

The implementation uses OpenCV DIS optical flow in both directions at a maximum long edge of 960 px.
It composes continuous motion coordinates back to each anchor before sampling the original correction
mask, avoiding the accumulated shape damage caused by repeated binary-mask resampling. Forward/backward
consistency, area changes and local appearance differences reject unreliable steps. Stored scene cuts
and a histogram/pixel-change check stop tracking across shot changes. These are conservative heuristics,
not a guarantee of correctness under arbitrary motion or occlusion.

Processing runs in a cancellable background thread. Reverse decoding caches up to 24 downscaled gray
frames rather than seeking separately for every reverse frame. The input project is untouched until
the operation succeeds; the editor then commits the reached frames as one undoable change. Masks
outside the interval, other regions and explicit manual anchors remain unchanged. A successful run
updates reached frames only, preserving existing masks beyond a tracking stop. Save/reopen and reset
use the same mask-project format, with optional provenance flags on generated brush records.

## Generated-video validation

No personal input or output media was opened or processed during development or testing.

`scripts/generate_propagation_sample.py` creates a 96-frame, 320×192, 12 fps geometric video with two
shots, textured mosaic blocks, rotation, zoom, subpixel translation and four manual correction anchors.
The simulated automatic masks deliberately omit a known patch. Its ground-truth correction masks are
computed from the generating transforms, independently of optical flow.

Measured on this machine:

| Measurement | Result |
|---|---:|
| Manual anchors | 4 |
| Additional frames tracked | 92 |
| Tracking time, single OpenCV CPU thread | 0.808 s |
| Mean correction-mask intersection over union | 0.9475 |
| Minimum correction-mask intersection over union | 0.9061 |

These numbers describe this generated example, not expected accuracy or speed on arbitrary videos.
The script writes its own video, editable sidecar, separate tracked project and JSON metrics under
`test-videos/generated-propagation/`. It does not accept an input-media path or load restoration models.

Regression tests additionally cover forward/backward translation, erasure, protected anchors, known and
new scene cuts, local occlusion, cancellation, decode failures, interval boundaries, repeated runs,
polygon ghost prevention, undo/redo, confidence routing/validation and save/reopen. A generated-mask
integration test exercises the normal crop/restoration/blending path using a deterministic stand-in
restorer, so mask scheduling is checked without downloading or running another model.

Full regression run: **430 passed, 7 skipped**. GPU-specific and unavailable-platform tests were skipped;
this feature adds no GPU execution path. All new video tests decode generated media only.
