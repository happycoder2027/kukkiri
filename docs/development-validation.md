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

## Agent development profiles

Each new feature/fix now starts a local profile. The exporter reads only the
current thread selected by `CODEX_THREAD_ID` / `CODEX_SESSION_ID`; it does not
change Codex, intercept model calls, run a background service or read other chats.

```powershell
.local-runtime\python.exe scripts/profile_agent.py start --label "feature name"
# Normal development and focused validation.
.local-runtime\python.exe scripts/profile_agent.py report --finish
```

Reports stay in ignored `.devdeps/agent-profile/`:

- `features.csv`: one row per feature for comparing time, rounds and token growth.
- Per-feature `summary.md`: each Codex turn's duration, recorded reasoning-item
  time, command totals, model-request count and token use.
- `commands.csv`: every recorded shell command, full command text, working
  directory, start/end timestamps, process duration, status and exit code.
- `requests.csv`: each individual model request's token counts and attributed
  reasoning-item elapsed time. Request attribution uses preceding completed
  same-turn reasoning items in log order; it is not an independent provider
  compute timer. The underlying item IDs/timestamps remain in JSON for inspection.
- `profile.json`: per-model-request token records and timing metadata for
  reasoning, commands, file edits and other tools. It contains no reasoning text,
  messages, command output or patch bodies. Known credential patterns are redacted.

A turn means one prompt-processing run; it can contain many model requests and
tool calls. Thinking-time reporting uses the union of the client's recorded
`Reasoning` item intervals. This is measured client telemetry, not pure model
compute time: queueing, prefill and other overhead cannot be fully isolated here.
Parallel command durations can overlap each other and model work, so their sums
must not be added to turn wall time. Missing fields remain unavailable.

Input tokens include cached input; output tokens include reasoning output. The
report preserves those separate fields instead of double counting. Usage fields
are also documented in the [official Codex event types](https://github.com/openai/codex/blob/main/sdk/typescript/src/events.ts).

The final assistant reply has not yet finished when its pre-final report is
written; that report is clearly marked in progress. Starting the next feature
refreshes the preceding profile, including final usage. To refresh immediately
after a turn finishes, run `profile_agent.py report` again. No watcher is needed.
Outside Codex, supply `--session <thread UUID>` to refresh that thread's active
profile. Active manifests are separate per thread, so another chat cannot
accidentally refresh this chat's raw telemetry.
For a read-only sample of recent turns, use `report --last 3 --output .devdeps/agent-profile/recent-example`.

## Detection pipeline validation (2026-12-04)

The pipeline change was validated once with the complete CPU suite: 956 passed,
18 skipped, 57.79 seconds including runner startup. Focused cases live in
`tests/test_detection_pipeline.py`, `tests/test_detection_checkpoint.py`,
`tests/test_detection_scan.py` and the detector/tracking tests. Reuse this full
result for unchanged code rather than rerunning the suite for benchmark reports.

CUDA parity is a separate opt-in operation using generated arrays only:

```powershell
$env:KUKKIRI_TEST_CUDA = '1'
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = '1'
.local-runtime/python.exe -c "import sys;sys.path[:0]=['.','.devdeps'];import pytest;raise SystemExit(pytest.main(['-q','tests/test_detection_pipeline_cuda.py']))"
```

The three CUDA parity cases passed in 2.06 seconds. The independent complete
pipeline benchmark includes fresh durable checkpoints, decoding, final JSON save,
exact output comparisons, a CPU-worker sweep and a real-model interruption:

```powershell
.local-runtime/python.exe scripts/benchmark_detection_pipeline_gpu.py
```

It uses only fixed generated inputs and requires an idle GPU. Do not run CPU
tests concurrently with throughput measurements. See the
[full measurements](benchmarks/2026-12-04-detection-pipeline-gpu.md) for timing
boundaries, selected defaults, warmup costs and results.
