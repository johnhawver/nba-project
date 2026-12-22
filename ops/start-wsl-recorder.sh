#!/usr/bin/env bash
set -euo pipefail
APP="$HOME/crowd-vs-stats"
LOG=/tmp/kalshi.log
cd "$APP"
# stop prior instance if any
if pgrep -f 'python -m recorder.kalshi' >/dev/null 2>&1; then
  pkill -f 'python -m recorder.kalshi' || true
  sleep 1
fi
nohup "$APP/.venv/bin/python" -m recorder.kalshi >"$LOG" 2>&1 &
echo "started pid=$! log=$LOG"
sleep 3
tail -n 40 "$LOG"
