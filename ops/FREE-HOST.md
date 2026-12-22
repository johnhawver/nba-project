# Recorder host

The recorder can run on a small Linux VM or under WSL.

## WSL

The process runs on the local machine, so the machine has to stay awake while games are in progress.

```powershell
wsl -d Ubuntu -- bash ~/crowd-vs-stats/ops/wsl-recorder.sh
```

## Ubuntu VM

`vm-setup.sh` installs the Python environment and the systemd unit. Copy `.env` and the Kalshi private key onto the VM separately. Do not put either file in git.

A free-tier VM is enough: on the order of 2 vCPU, 4 GB of memory, and enough disk for the raw logs.
