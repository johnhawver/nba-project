# Ops

Scripts for running the Kalshi recorder.

- `kalshi-recorder.service` — systemd unit.
- `vm-setup.sh` — install the recorder on an Ubuntu VM.
- `setup-wsl.sh`, `wsl-recorder.sh`, `start-wsl-recorder.sh` — run the same recorder under WSL. `setup-wsl.sh` copies from the repo that contains the script.

Credentials stay in `.env` and `secrets/`. Those files are not committed.
