"""Append-only raw storage: jsonl.zst under data/raw/{source}/{date}/{HH}.jsonl.zst."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import zstandard as zstd

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = REPO_ROOT / "data" / "raw"


def recv_ts_ns() -> int:
    """UTC receive time in nanoseconds (wall clock; use chrony on the VM)."""
    return time.time_ns()


def read_jsonl_zst(path: Path) -> list[dict[str, Any]]:
    """Read concatenated single-frame zstd JSONL."""
    dctx = zstd.ZstdDecompressor()
    rows: list[dict[str, Any]] = []
    with open(path, "rb") as fh, dctx.stream_reader(fh) as reader:
        buf = b""
        while True:
            chunk = reader.read(65536)
            if not chunk:
                break
            buf += chunk
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                if line.strip():
                    rows.append(json.loads(line))
        if buf.strip():
            rows.append(json.loads(buf))
    return rows


class RawWriter:
    """Hourly-rotated zstd JSONL. One zstd frame per record so crashes stay recoverable."""

    def __init__(self, source: str, base_dir: Path | None = None) -> None:
        self.source = source
        self.base_dir = base_dir or DATA_RAW
        self._path: Path | None = None
        self._fh = None
        self._cctx = zstd.ZstdCompressor(level=3)
        self._hour_key: str | None = None

    def _hour_key_now(self) -> tuple[str, str]:
        gm = time.gmtime()
        date = time.strftime("%Y-%m-%d", gm)
        hour = time.strftime("%H", gm)
        return date, hour

    def _rotate_if_needed(self) -> None:
        date, hour = self._hour_key_now()
        key = f"{date}/{hour}"
        if key == self._hour_key and self._fh is not None:
            return
        self.close()
        out_dir = self.base_dir / self.source / date
        out_dir.mkdir(parents=True, exist_ok=True)
        self._path = out_dir / f"{hour}.jsonl.zst"
        self._fh = open(self._path, "ab")
        self._hour_key = key

    def write(self, record: dict[str, Any]) -> None:
        if "recv_ts" not in record:
            record = {**record, "recv_ts": recv_ts_ns()}
        self._rotate_if_needed()
        assert self._fh is not None
        line = (json.dumps(record, separators=(",", ":")) + "\n").encode("utf-8")
        self._fh.write(self._cctx.compress(line))
        self._fh.flush()

    def close(self) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None
        self._hour_key = None

    def __enter__(self) -> RawWriter:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
