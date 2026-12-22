"""Find today's NBA game markets on Kalshi and print REST order-book snapshots.

Path A deliverable: prints tonight's NBA markets + one order book snapshot per market.
"""

from __future__ import annotations

import sys
from collections import defaultdict
from datetime import datetime, timezone
from typing import Any

from recorder.kalshi_client import KalshiClient

# Single-game NBA winner series (not season futures).
NBA_GAME_SERIES = "KXNBAGAME"


def _close_ts(market: dict[str, Any]) -> int | None:
    for key in ("expected_expiration_time", "close_time", "expiration_time"):
        raw = market.get(key)
        if raw is None:
            continue
        if isinstance(raw, (int, float)):
            return int(raw)
        try:
            # ISO strings from API
            return int(datetime.fromisoformat(str(raw).replace("Z", "+00:00")).timestamp())
        except ValueError:
            continue
    return None


def _fmt_ts(ts: int | None) -> str:
    if ts is None:
        return "?"
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def _top_levels(side: list | None, n: int = 3) -> str:
    """Orderbook side: [[price, qty], ...] — price may be dollars (0-1) or cents."""
    if not side:
        return "(empty)"
    parts: list[str] = []
    for level in side[:n]:
        if isinstance(level, (list, tuple)) and len(level) >= 2:
            px, qty = level[0], level[1]
            try:
                px_f = float(px)
                label = f"{px_f:.0f}¢" if px_f > 1 else f"${px_f:.2f}"
            except (TypeError, ValueError):
                label = str(px)
            parts.append(f"{label} x {qty}")
        elif isinstance(level, dict):
            px = level.get("price", level.get("yes_price", "?"))
            qty = level.get("quantity", level.get("count", "?"))
            parts.append(f"{px} x {qty}")
        else:
            parts.append(str(level))
    return ", ".join(parts) if parts else "(empty)"


def discover_nba_game_markets(client: KalshiClient) -> list[dict[str, Any]]:
    markets = list(
        client.iter_markets(
            series_ticker=NBA_GAME_SERIES,
            status="open",
            limit=200,
        )
    )
    # Prefer markets closing today/tomorrow UTC (live slate); keep all open if filter empty.
    now = datetime.now(tz=timezone.utc).timestamp()
    horizon = now + 48 * 3600
    near = []
    for m in markets:
        cts = _close_ts(m)
        if cts is None or now - 6 * 3600 <= cts <= horizon:
            near.append(m)
    return near or markets


def main() -> int:
    try:
        client = KalshiClient()
    except ValueError as e:
        print(str(e), file=sys.stderr)
        print("Copy .env.example -> .env and set key id + PEM path.", file=sys.stderr)
        return 1

    # Auth smoke test
    try:
        bal = client.get_balance()
    except Exception as e:
        print(f"Auth failed: {e}", file=sys.stderr)
        print(
            "Check API key id, PEM file, and that the account is verified.",
            file=sys.stderr,
        )
        return 1

    balance_cents = bal.get("balance", bal.get("portfolio_value", "?"))
    print(f"Kalshi auth OK. balance_cents={balance_cents}")
    print(f"Series: {NBA_GAME_SERIES}")
    print()

    markets = discover_nba_game_markets(client)
    if not markets:
        print("No open KXNBAGAME markets found.")
        return 0

    by_event: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for m in markets:
        by_event[m.get("event_ticker") or m.get("ticker", "?")].append(m)

    print(f"Open NBA game markets: {len(markets)} across {len(by_event)} events\n")

    for event_ticker, event_markets in sorted(by_event.items()):
        title = event_markets[0].get("title") or event_markets[0].get("subtitle") or ""
        print(f"=== {event_ticker}  {title}")
        for m in sorted(event_markets, key=lambda x: x.get("ticker", "")):
            ticker = m.get("ticker", "?")
            yes_sub = m.get("yes_sub_title") or m.get("subtitle") or ""
            close = _fmt_ts(_close_ts(m))
            print(f"  market={ticker}")
            print(f"    side={yes_sub!r}  status={m.get('status')}  close={close}")
            try:
                book = client.get_orderbook(ticker, depth=5)
                ob = book.get("orderbook_fp") or book.get("orderbook") or book
                yes = ob.get("yes_dollars") or ob.get("yes")
                no = ob.get("no_dollars") or ob.get("no")
                print(f"    yes bids: {_top_levels(yes)}")
                print(f"    no  bids: {_top_levels(no)}")
            except Exception as e:
                print(f"    orderbook error: {e}")
        print()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
