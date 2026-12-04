# Mask-project opening and saving

The mask editor used to load and validate the whole project in its constructor on the GUI thread.
Save validated it again on that thread. Every automatic sample and original-baseline sample called
`unpack_mask`: decompress, expand packed bits into a full pixel array, then allocate another bool array.
Lada's source-resolution masks made this much more expensive than the smaller RF-DETR mask grids.
Processing did not need to be running for the UI to freeze.

The fix validates the same bounded compressed stream and dimensions without allocating pixel grids.
A cache local to each validation call reuses checks for identical masks in the original baseline.
The cache is discarded afterward, so modifications or corruption are rechecked on the next operation.
Animation key masks still receive their nonempty-mask check. Compressed-format and project-format
compatibility, source identity, original-mask reset data and backups are retained.

Loading, saving, legacy-original snapshot creation and the saved fingerprint now run outside Qt's GUI
thread. A modal progress indicator prevents edits during I/O while Qt keeps handling repaint and timer
events. Worker errors return to the existing error UI; a failed Save leaves unsaved changes available.
Save as and switching mask-project variants use the same worker path. Saves retain validation before
writing, a backup of the previous project and atomic replacement.

## Generated benchmark

Run from the checkout:

```powershell
.\.local-runtime\python.exe scripts/benchmark_mask_project_io.py --tag result
```

The script generates two regions across 2,000 frames with distinct 1080×1920 masks, plus their original
baseline: 4,000 current samples and 4,000 baseline samples in a 6.42 MB JSON project. Its source is a
generated identity placeholder; no video is opened or decoded. Each measurement includes cProfile
instrumentation. Baseline code: `025d934`.

| Project operation | Before | After | Improvement |
|---|---:|---:|---:|
| Validate | 9.461 s | 0.705 s | 13.4× |
| Save, including validation and backup | 9.365 s | 0.733 s | 12.8× |
| Load and validate | 9.439 s | 0.725 s | 13.0× |

A separate Qt worker run on that generated project measured load/save at 0.684/0.684 seconds.
A 10 ms GUI timer ticked 136 times during the two operations; its largest observed gap was 26.6 ms.
This measures event-loop responsiveness during project I/O, not a general frame-rendering benchmark.
Frame seeking, canvas rendering and model inference are excluded. Larger or more complex projects can
still take longer, with progress displayed while they load or save.

Tests cover timer responsiveness, execution outside the GUI thread, errors, noninterruptible worker
lifetime, corrupted/truncated/trailing compressed data, original-baseline validation, source identity,
preserving the previous file and unsaved edits on failure, and the existing mask editing workflows.
Final full suite: 586 passed, 9 skipped. All inputs were generated; personal media was not accessed.
