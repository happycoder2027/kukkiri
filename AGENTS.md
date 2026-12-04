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

# Profile the agent's development process

- For every feature/fix task, include in its first work call:
  `.local-runtime/python.exe scripts/profile_agent.py start --label "short task name"`.
  User steering within the same active task continues its existing profile.
- This reads only the current thread's local telemetry, selected by
  `CODEX_THREAD_ID`/`CODEX_SESSION_ID`. Do not inspect other chats. Never export
  reasoning text, chat content, tool output, credentials or patch bodies.
- Before the final response run
  `.local-runtime/python.exe scripts/profile_agent.py report --finish`.
  Include a compact time/token summary and the local report link. Reports live
  under ignored `.devdeps/agent-profile/`; do not commit session data.
- Record all command items with actual duration, status and exit code; report
  user-facing turns separately from individual model requests. Include input,
  cached input, output and reasoning token counts when recorded. Missing
  telemetry is unavailable, never an invented estimate.
- Label reasoning-item wall time accurately: it is not pure model compute time.
  Command durations may overlap each other and reasoning. Never add overlapping
  totals or double-count cached input / reasoning tokens.
- The final response's tokens are not yet recorded in a pre-final snapshot.
  Starting the next task refreshes the previous profile automatically; the user
  can also rerun `report` after a turn completes. Mark unfinished reports clearly.
