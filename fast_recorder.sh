#!/usr/bin/env bash
# Lite-Benchmarks Fast Recorder & Live Visualizer Launcher for Linux / Raspberry Pi
set -e

DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" >/dev/null 2>&1 && pwd )"
cd "$DIR"

# Ensure python3 has tkinter available on Raspberry Pi
if ! python3 -c "import tkinter" &> /dev/null; then
    echo "⚠️  tkinter not found. Please install with:"
    echo "    sudo apt-get update && sudo apt-get install -y python3-tk"
    echo ""
fi

python3 fast_recorder.py "$@"
