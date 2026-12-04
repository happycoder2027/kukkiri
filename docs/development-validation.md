# Shorter development iterations

This is the developer feedback loop, not application inference optimization.
Application behavior is unchanged by the test launcher. All its runs use CPU,
generated fixtures, offscreen Qt and one Torch/OpenCV thread per worker.

## Choose validation by the change

Start with the relevant cases or files. A successful focused run is normally
enough for a local change; do not automatically repeat it in several larger
groups and then again in the full suite. For cross-cutting rendering/cache/CLI
changes, run the full suite once at the end. A new relevant failure or change
justifies more testing. Keep the last result tied to the code that was checked.

Examples from the repository root on the local Windows runtime:

```powershell
# One affected feature; avoid spawning extra interpreters for a small selection.
.local-runtime\python.exe scripts/run_tests.py --workers 0 -q tests/test_brush_ownership.py

# Narrow UI regression selection (pytest also accepts an exact ::test_name).
.local-runtime\python.exe scripts/run_tests.py --workers 0 -q tests/test_mask_editor.py -k 'rename or layer'

# Two related files can run in separate processes.
.local-runtime\python.exe scripts/run_tests.py --workers 2 -q tests/test_cache_preflight.py tests/test_cache_timeline.py

# Full release/cross-cutting check, with per-test timings.
.local-runtime\python.exe scripts/run_tests.py --workers 2 --profile -q tests
```

In a normal development environment install `python -m pip install -e ".[test]"`
first. The bundled local runtime also finds tools installed in `.devdeps` and
the installed application's FFmpeg. The launcher never silently skips parallel
execution if pytest-xdist is absent: use `--workers 0` or install the dependencies.
Direct pytest remains available for separately authorized CUDA checks.

## Parallel execution and isolation

Two processes are a conservative default on the shared desktop. More workers
consume more RAM and compete with games; each must collect tests and import
Torch/Qt. File-based scheduling retains same-file fixtures in the same worker.
Worker crashes fail the run instead of being hidden by automatic replacement.
pytest-xdist documents these modes in its [distribution guide](https://pytest-xdist.readthedocs.io/en/stable/distribution.html).

The initial parallel trial exposed a pre-existing ordering dependency: Windows
update rollback tests purged `kukkiri.*` from the real interpreter module table.
Collected tests then retained different exception classes and monkeypatch targets
from subsequently re-imported modules. The test launcher now gets a private module
registry, preserving the rollback assertion without modifying other tests.

## Profiling evidence, 2026-12-04

The serial baseline on this machine ran 848 passing / 15 skipped tests in
118.36 seconds inside pytest, about 120.27 seconds including startup. Timings
include generated-video decoding/encoding and deliberate real-time waits.
After fixing isolation, the same suite passed with two workers in 56.38 seconds
inside pytest / 58.00 seconds including startup, about 2.07× faster (52% less
waiting). This is a measured result on this machine, not a linear-scaling claim
for additional workers or GPU tests.

| Area | Sum of test time |
| --- | ---: |
| Mask editor tests | 30.52 s |
| Live mux / encoded output tests | 17.11 s |
| Remaster component tests | 12.31 s |
| Render-cache pipeline | 9.62 s |
| Growing-file playlist playback | 6.86 s |

The single stall-watchdog integration test took 12.11 seconds. A one-second stall
threshold does not avoid its watchdog's five-second polling intervals. These
integration waits validate behavior; they should not run after an unrelated UI
label or object-control edit. Parallel execution overlaps independent waits.

Raw timing reports/logs are local ignored artifacts under `.devdeps/dev-profile-*`.
`--profile` overwrites `.devdeps/latest-test-profile.xml` with the next result.
CPU suite skips are not evidence that CUDA behavior was verified. Test timings
also do not measure model reasoning, context recovery or time spent implementing
a change, so they cannot explain every minute of a past development iteration.
