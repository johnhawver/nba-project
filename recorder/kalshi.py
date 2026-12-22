"""Kalshi WebSocket recorder: books, trades, ticker -> data/raw/kalshi/...

On each connect: REST order-book snapshot per market, then WS deltas.
Reconnect with exponential backoff. Raw-first: every message hits disk before parse.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from typing import Any

import websockets
from websockets.exceptions import ConnectionClosed

from recorder.discover import discover_nba_game_markets
from recorder.kalshi_client import KalshiClient
from recorder.storage import RawWriter, recv_ts_ns

CHANNELS = ["orderbook_delta", "trade", "ticker"]
SUBSCRIBE_CHUNK = 20  # markets per subscribe message


def write_raw(writer: RawWriter, channel: str, payload: dict[str, Any], **extra: Any) -> None:
    writer.write(
        {
            "channel": channel,
            "payload": payload,
            "recv_ts": recv_ts_ns(),
            **extra,
        }
    )


def rest_snapshots(client: KalshiClient, writer: RawWriter, tickers: list[str]) -> None:
    """SPEC: REST book snapshot to raw before resuming deltas."""
    for ticker in tickers:
        try:
            book = client.get_orderbook(ticker, depth=50)
            write_raw(
                writer,
                "rest_orderbook_snapshot",
                book,
                market_ticker=ticker,
                source_ts=None,
            )
            print(f"  snapshot {ticker}", flush=True)
        except Exception as e:
            write_raw(
                writer,
                "rest_orderbook_snapshot_error",
                {"error": str(e), "market_ticker": ticker},
                market_ticker=ticker,
            )
            print(f"  snapshot FAIL {ticker}: {e}", flush=True)


async def subscribe_all(ws, tickers: list[str], msg_id_start: int = 1) -> int:
    msg_id = msg_id_start
    for i in range(0, len(tickers), SUBSCRIBE_CHUNK):
        chunk = tickers[i : i + SUBSCRIBE_CHUNK]
        await ws.send(
            json.dumps(
                {
                    "id": msg_id,
                    "cmd": "subscribe",
                    "params": {
                        "channels": CHANNELS,
                        "market_tickers": chunk,
                    },
                }
            )
        )
        msg_id += 1
    return msg_id


async def run_session(
    client: KalshiClient,
    writer: RawWriter,
    tickers: list[str],
    stop_at: float | None,
) -> None:
    headers = client.ws_headers()
    print(f"Connecting {client.ws_url} ...", flush=True)
    async with websockets.connect(
        client.ws_url,
        additional_headers=headers,
        ping_interval=20,
        ping_timeout=20,
        max_size=8 * 1024 * 1024,
    ) as ws:
        print("WS connected. Writing REST snapshots...", flush=True)
        await asyncio.to_thread(rest_snapshots, client, writer, tickers)
        await subscribe_all(ws, tickers)
        print(
            f"Subscribed {len(tickers)} markets x {CHANNELS}. Recording...",
            flush=True,
        )
        n = 0
        async for raw in ws:
            if stop_at is not None and time.time() >= stop_at:
                print(f"Duration reached after {n} WS messages.", flush=True)
                return
            try:
                data = json.loads(raw)
            except json.JSONDecodeError:
                write_raw(writer, "ws_malformed", {"raw": raw if isinstance(raw, str) else str(raw)})
                continue
            msg_type = data.get("type") or "ws_unknown"
            write_raw(writer, f"ws_{msg_type}", data)
            n += 1
            if n == 1 or n % 50 == 0:
                print(f"  ws msgs={n} last_type={msg_type}", flush=True)
            if msg_type == "error":
                print(f"  WS error: {data}", flush=True)


async def record_loop(
    duration_sec: float | None,
    *,
    max_backoff: float = 60.0,
) -> int:
    client = KalshiClient()
    markets = discover_nba_game_markets(client)
    tickers = sorted({m["ticker"] for m in markets if m.get("ticker")})
    if not tickers:
        print("No open KXNBAGAME markets to record.", file=sys.stderr)
        return 1

    print(f"Recording {len(tickers)} tickers", flush=True)
    stop_at = time.time() + duration_sec if duration_sec else None
    backoff = 1.0

    with RawWriter("kalshi") as writer:
        write_raw(
            writer,
            "recorder_start",
            {
                "tickers": tickers,
                "channels": CHANNELS,
                "duration_sec": duration_sec,
            },
        )
        while True:
            if stop_at is not None and time.time() >= stop_at:
                break
            try:
                await run_session(client, writer, tickers, stop_at)
                if stop_at is not None and time.time() >= stop_at:
                    break
                # Clean close without duration → reconnect
                backoff = 1.0
            except ConnectionClosed as e:
                write_raw(writer, "ws_disconnect", {"code": e.code, "reason": e.reason})
                print(f"Disconnected ({e}). Reconnecting in {backoff:.0f}s...", flush=True)
            except Exception as e:
                write_raw(writer, "ws_error", {"error": str(e)})
                print(f"Session error: {e}. Reconnecting in {backoff:.0f}s...", flush=True)
            if stop_at is not None and time.time() >= stop_at:
                break
            await asyncio.sleep(backoff)
            backoff = min(max_backoff, backoff * 2)

    print("Recorder stopped.", flush=True)
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description="Kalshi NBA game market recorder")
    p.add_argument(
        "--duration",
        type=float,
        default=None,
        help="Seconds to run then exit (default: forever)",
    )
    args = p.parse_args()
    try:
        return asyncio.run(record_loop(args.duration))
    except KeyboardInterrupt:
        print("\nInterrupted.", flush=True)
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
