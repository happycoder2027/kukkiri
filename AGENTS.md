# Development feedback loop

- Keep work focused: inspect the current diff and relevant symbols first. Reuse
  the latest validation result for unchanged code instead of repeating checks.
- For a local change, run the relevant test file(s) or cases first. Do not follow
  every successful focused run with the entire suite. Run a full suite once for
  cross-cutting changes or a release; repeat only after a relevant change/failure.
- CPU test entry point: `.local-runtime/python.exe scripts/run_tests.py`.
  It defaults to two isolated worker processes, one Torch/OpenCV thread each,
  offscreen Qt and no GPU. Use `--workers 0` for a small selection or debugging.
  Keep files together in a worker; avoid `-n auto` on this shared desktop.
- Append pytest paths/selectors for focused validation. `--profile` saves JUnit
  timings to `.devdeps/latest-test-profile.xml` and prints the slowest cases.
  See `docs/development-validation.md` for commands and measured costs.
- Use generated media only. Never open/decode the user's media to validate a
  change. GPU tests remain a separate explicit operation.
- Prefer small, reviewable changes. Batch independent reads/checks, keep required
  dependent work sequential, and stop verification once the relevant checks pass.
