#!/usr/bin/env bash
# Run on a fresh Ubuntu 22.04/24.04 VM as root (or with sudo).
# Usage: sudo bash ops/vm-setup.sh
set -euo pipefail

APP_DIR=/opt/crowd-vs-stats
APP_USER=recorder

apt-get update
apt-get install -y git python3 python3-venv python3-pip chrony curl

# NTP — SPEC requires synced clocks for recv_ts
systemctl enable --now chrony
chronyc tracking || true

id -u "$APP_USER" &>/dev/null || useradd --system --create-home --shell /bin/bash "$APP_USER"

mkdir -p "$APP_DIR"
chown "$APP_USER:$APP_USER" "$APP_DIR"

echo
echo "Next (as you, with SSH):"
echo "  1. Copy or git-clone the repo into $APP_DIR"
echo "  2. Put .env and secrets/kalshi_private.pem on the VM (scp)"
echo "  3. sudo -u $APP_USER bash -lc 'cd $APP_DIR && python3 -m venv .venv && .venv/bin/pip install -r requirements.txt'"
echo "  4. sudo cp $APP_DIR/ops/kalshi-recorder.service /etc/systemd/system/"
echo "  5. sudo systemctl daemon-reload && sudo systemctl enable --now kalshi-recorder"
echo "  6. sudo journalctl -u kalshi-recorder -f"
