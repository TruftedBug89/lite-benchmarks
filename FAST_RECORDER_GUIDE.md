# Fast Benchmark Recorder (dashboard app)

High-speed questioning and recording, built into the main web dashboard at
`/recorder` (`py web_app.py`, then open http://127.0.0.1:8000/recorder).

## Overview
- **Zero-wait questioning**: runs benchmark questions against any configured
  model (local LM Studio, cloud APIs) with 1–4 concurrent
  workers, without waiting for judges or touching the main leaderboard.
- **Live view**: per-worker thinking/answer streams, live tok/s per worker +
  combined total, overall % with ETA, and an All-workers card view.
- **Progressive persistence**: records append atomically to
  `results/recordings/{session_id}.json` as questions complete.
- **Judge & Confirm**: scores a recorded session through the official
  programmatic verifiers and commits it into `results/latest.json`.

## Structure
- `web/recorder.html`: dashboard app (single-file frontend).
- `lite_bench/web/recorder.py`, `lite_bench/web/recorder_state.py`, `lite_bench/web/routes_recorder.py`: web backend service (run state, live tails,
  progress/ETA, judge job, HTTP routes).
- `lite_bench/fast_recorder/session_store.py`: session persistence.
- `lite_bench/fast_recorder/recorder_engine.py`: generation engine & callbacks.
- `lite_bench/fast_recorder/feeder.py`: judge & confirm pipeline.
- `tests/test_fast_recorder.py`, `tests/test_recorder_web.py`: test suites.
