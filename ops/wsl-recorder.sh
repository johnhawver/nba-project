#!/usr/bin/env bash
# Run the Kalshi recorder under WSL. The machine must stay awake.
set -euo pipefail
APP="${HOME}/crowd-vs-stats"
cd "$APP"
export PYTHONUNBUFFERED=1
exec "$APP/.venv/bin/python" -m recorder.kalshi "$@"
