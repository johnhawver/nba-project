#!/usr/bin/env bash
# Copy this repo into WSL and install the recorder.
# Run from the repo: bash ops/setup-wsl.sh
# Optional: WIN=/mnt/c/path/to/repo bash ops/setup-wsl.sh
set -euo pipefail
APP="$HOME/crowd-vs-stats"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WIN="${WIN:-$(cd "$SCRIPT_DIR/.." && pwd)}"

if [ ! -f "$WIN/.env" ] || [ ! -f "$WIN/secrets/kalshi_private.pem" ]; then
  echo "Need $WIN/.env and $WIN/secrets/kalshi_private.pem" >&2
  exit 1
fi

mkdir -p "$APP/secrets" "$APP/data/raw/kalshi"
rsync -a \
  --exclude .venv \
  --exclude data/raw \
  --exclude data/parsed \
  --exclude __pycache__ \
  --exclude .git \
  "$WIN"/ "$APP"/
cp -f "$WIN/.env" "$APP/.env"
cp -f "$WIN/secrets/kalshi_private.pem" "$APP/secrets/kalshi_private.pem"
chmod 600 "$APP/.env" "$APP/secrets/kalshi_private.pem"
# Prefer home install paths in helper scripts
sed -i 's|/opt/crowd-vs-stats|'"$HOME"'/crowd-vs-stats|g' "$APP/ops/wsl-recorder.sh" || true
chmod +x "$APP/ops/wsl-recorder.sh" "$APP/ops/vm-setup.sh" || true
cd "$APP"
python3 -m venv .venv
.venv/bin/pip install -U pip
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m recorder.discover | head -30
echo "SETUP_OK APP=$APP"
