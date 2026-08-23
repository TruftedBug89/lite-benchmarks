#!/usr/bin/env bash
# Fast access: benchmark deduplicated 192.168.50.57:8787 rig
py bench_192.py --list
echo ""
echo "Examples:"
echo "  py bench_192.py --bench all"
echo "  py bench_192.py --bench deepseek-v4-flash,hy3 --samples 2"
echo "  py web_app.py   # dashboard - models already deduplicated"
