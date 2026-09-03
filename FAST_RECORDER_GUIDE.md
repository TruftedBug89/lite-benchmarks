# Fast Benchmark Recorder & Live Visualizer

A separate, lightweight, high-speed questioning and recording system inside `lite-benchmarks`.

## Overview
- **Zero-Wait Questioning**: Quickly runs benchmark questions against any selected AI (local LM Studio, Ollama, Endpoint 57, cloud APIs) without waiting for judge evaluation or immediately polluting the main leaderboard.
- **Cross-Platform GUI**: Built with standard library `tkinter` to run smoothly on both Windows and Raspberry Pi (`python3-tk`), consuming $< 25\text{ MB}$ RAM.
- **Live Visualizer Streams**: Dual-stream visualizer with a violet pane for reasoning/thinking (extracts `<think>` tags or provider reasoning tokens) and cyan pane for generated answers, accompanied by live tok/s, token counts, and progress tracking.
- **Progressive Persistence**: Automatically saves all records to `results/recordings/{session_id}.json` as questions complete.
- **Judge & Confirm**: A dedicated button (and CLI command) that evaluates recorded sessions through the official benchmark verifiers, creates summaries, updates `results/latest.json` atomically, and updates history.

## Launching

### 1-Click Launch Options (Windows)
You have multiple easy 1-click ways to start the application:
- **Desktop Shortcut**: Double-click **`Lite-Bench Fast Recorder`** directly on your Windows Desktop!
- **Folder Shortcut**: Double-click **`Lite-Bench Fast Recorder.lnk`** inside `lite-benchmarks`.
- **Direct App**: Double-click **`fast_recorder.pyw`** (opens windowless native GUI directly).
- **Batch Launcher**: Double-click **`fast_recorder.bat`** (launches GUI in background and exits terminal).
- **Silent VBS**: Double-click **`Fast_Recorder.vbs`** (completely silent launch).

### On Raspberry Pi / Linux
Execute `./fast_recorder.sh` or run:
```bash
python3 fast_recorder.py
```
*(If tkinter is not installed on Raspberry Pi: `sudo apt-get install python3-tk`)*

### Headless CLI Usage
```cmd
# Run 5 questions on math_500
py fast_recorder.py --cli --bench math_500 --limit 5

# List all saved sessions
py fast_recorder.py --cli --list-sessions

# Judge and commit a recorded session into latest.json
py fast_recorder.py --judge <session_id>
```

## Structure
- `fast_recorder.py`: CLI & GUI entry point.
- `fast_recorder.bat`: Windows 1-click launcher.
- `fast_recorder.sh`: Linux/Raspberry Pi 1-click launcher.
- `lite_bench/fast_recorder/session_store.py`: Session persistence & atomic writing.
- `lite_bench/fast_recorder/recorder_engine.py`: High-speed generation engine & streaming callbacks.
- `lite_bench/fast_recorder/feeder.py`: Judge & Confirm pipeline into `latest.json`.
- `lite_bench/fast_recorder/gui.py`: Tkinter GUI implementation.
- `tests/test_fast_recorder.py`: Unit test suite.
