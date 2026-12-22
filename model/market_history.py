"""Pregame Kalshi prices for 2026-27 NBA games, scored against frozen model v1.

Price rule: home-team contract midpoint (bid/ask close) on the hourly candle
ending at 15:00 UTC on the game date. That is 11:00 a.m. Eastern before the
November 1, 2026 clock change and 10:00 a.m. Eastern after it, before a normal
tip, so the quote is pregame. Settlement prices are not used.

Writes results/ tables. NBA tables and morning quotes live in data/parsed/.
"""

from __future__ import annotations

import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from model.eval import brier, calibration_table, log_loss, summarize
from model.features import build_feature_frame
from model.train import predict_v0, predict_v1
from recorder.kalshi_client import KalshiClient

REPO_ROOT = Path(__file__).resolve().parents[1]
PARSED = REPO_ROOT / "data" / "parsed"
RESULTS = REPO_ROOT / "results"
MODELS = REPO_ROOT / "models" / "v1"

MONTHS = {
    "JAN": 1,
    "FEB": 2,
    "MAR": 3,
    "APR": 4,
    "MAY": 5,
    "JUN": 6,
    "JUL": 7,
    "AUG": 8,
    "SEP": 9,
    "OCT": 10,
    "NOV": 11,
    "DEC": 12,
}
EVENT_RE = re.compile(r"^KXNBAGAME-(\d{2})([A-Z]{3})(\d{2})([A-Z]{3})([A-Z]{3})$")
SNAPSHOT_HOUR_UTC = 15  # 10:00 a.m. ET in December (EST)
MAX_STALE_HOURS = 8
WIDE_SPREAD = 0.04


def parse_event(event_ticker: str) -> dict | None:
    m = EVENT_RE.match(event_ticker or "")
    if not m:
        return None
    yy, mon, dd, away, home = m.groups()
    month = MONTHS.get(mon)
    if month is None:
        return None
    year = 2000 + int(yy)
    try:
        game_date = datetime(year, month, int(dd), tzinfo=timezone.utc)
    except ValueError:
        return None
    return {
        "event_ticker": event_ticker,
        "game_date": game_date.date().isoformat(),
        "away_team": away,
        "home_team": home,
        "home_ticker": f"{event_ticker}-{home}",
    }


def list_events(client: KalshiClient) -> list[dict]:
    """Finalized single-game markets whose ticker date is in the holdout window."""
    found: dict[str, dict] = {}
    cursor = None
    pages = 0
    while True:
        params = {
            "series_ticker": "KXNBAGAME",
            "status": "settled",
            "limit": 200,
        }
        if cursor:
            params["cursor"] = cursor
        data = client.get("/markets", **params)
        pages += 1
        batch = data.get("markets") or []
        page_dates = []
        for market in batch:
            parsed = parse_event(market.get("event_ticker") or "")
            if parsed is None:
                continue
            page_dates.append(parsed["game_date"])
            if not ("2026-10-20" <= parsed["game_date"] <= "2026-12-20"):
                continue
            # Prefer the contract that is exactly the home-team ticker.
            if market.get("ticker") == parsed["home_ticker"]:
                found[parsed["event_ticker"]] = parsed
            else:
                found.setdefault(parsed["event_ticker"], parsed)
        print(f"page {pages}: {len(batch)} markets, events so far {len(found)}", flush=True)
        cursor = data.get("cursor") or None
        if not cursor or not batch:
            break
        # Newest-first pagination: stop once a page is entirely before the window.
        if page_dates and max(page_dates) < "2026-10-20":
            break
        if pages >= 40:
            break
    return list(found.values())


def _f(value) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def quote_from_candles(candles: list[dict], target_ts: int) -> dict | None:
    usable = [c for c in candles if int(c.get("end_period_ts") or 0) <= target_ts]
    if not usable:
        return None
    candle = max(usable, key=lambda c: int(c["end_period_ts"]))
    end_ts = int(candle["end_period_ts"])
    bid = _f((candle.get("yes_bid") or {}).get("close_dollars"))
    ask = _f((candle.get("yes_ask") or {}).get("close_dollars"))
    last = _f((candle.get("price") or {}).get("close_dollars"))
    if bid is not None and ask is not None and ask >= bid:
        mid = (bid + ask) / 2
        spread = ask - bid
    elif last is not None:
        mid, spread = last, None
    else:
        return None
    age_h = (target_ts - end_ts) / 3600
    return {
        "market_p_home": mid,
        "market_spread": spread,
        "quote_ts": end_ts,
        "stale_hours": age_h,
    }


def fetch_quotes(client: KalshiClient, events: list[dict]) -> pd.DataFrame:
    rows = []
    for i, ev in enumerate(events, start=1):
        game_date = datetime.fromisoformat(ev["game_date"]).replace(tzinfo=timezone.utc)
        target = game_date.replace(hour=SNAPSHOT_HOUR_UTC)
        target_ts = int(target.timestamp())
        start_ts = target_ts - 20 * 3600
        try:
            data = client.get(
                f"/series/KXNBAGAME/markets/{ev['home_ticker']}/candlesticks",
                start_ts=start_ts,
                end_ts=target_ts,
                period_interval=60,
            )
        except RuntimeError as exc:
            print(f"  skip {ev['home_ticker']}: {exc}", flush=True)
            time.sleep(0.4)
            continue
        quote = quote_from_candles(data.get("candlesticks") or [], target_ts)
        if quote is None:
            continue
        if quote["stale_hours"] > MAX_STALE_HOURS:
            quote["market_flag"] = "stale"
        elif quote["market_spread"] is not None and quote["market_spread"] > WIDE_SPREAD:
            quote["market_flag"] = "wide_spread"
        else:
            quote["market_flag"] = None
        rows.append({**ev, **quote})
        if i % 25 == 0:
            print(f"quotes {i}/{len(events)} kept {len(rows)}", flush=True)
        time.sleep(0.08)
    return pd.DataFrame(rows)


def holdout_tables(feat: pd.DataFrame, cfg: dict) -> None:
    test = feat[feat["season"] == "2026-27"].dropna(subset=["strength_diff"]).copy()
    y = test["home_win"].to_numpy()
    p0 = predict_v0(cfg["v0"], len(test))
    p1 = predict_v1(cfg["v1"], test)
    test = test.copy()
    test["p0"] = p0
    test["p1"] = p1
    s0 = summarize(y, p0, "v0")
    s1 = summarize(y, p1, "v1")
    payload = {
        "scored_on": "2026-12-21",
        "weights": "frozen model-v1 coefficients; not refit",
        "train_seasons": cfg["train_seasons"],
        "test_season": "2026-27",
        "n": int(len(test)),
        "date_min": str(pd.to_datetime(test["date"]).min().date()),
        "date_max": str(pd.to_datetime(test["date"]).max().date()),
        "v0": s0,
        "v1": s1,
        "freeze_snapshot_n218": cfg["metrics"],
    }

    def conv(obj):
        if isinstance(obj, dict):
            return {k: conv(v) for k, v in obj.items()}
        if isinstance(obj, tuple):
            return list(obj)
        if isinstance(obj, (np.floating, np.integer)):
            return obj.item()
        return obj

    (RESULTS / "holdout_2026-12-21.json").write_text(json.dumps(conv(payload), indent=2))
    calibration_table(y, p1).to_csv(RESULTS / "holdout_calibration.csv", index=False)

    test["month"] = pd.to_datetime(test["date"]).dt.to_period("M").astype(str)
    month_rows = []
    for month, part in test.groupby("month"):
        yy = part["home_win"].to_numpy()
        month_rows.append(
            {
                "month": month,
                "n": int(len(part)),
                "v0_log_loss": log_loss(yy, part["p0"].to_numpy()),
                "v1_log_loss": log_loss(yy, part["p1"].to_numpy()),
                "v0_brier": float(np.mean((part["p0"] - yy) ** 2)),
                "v1_brier": float(np.mean((part["p1"] - yy) ** 2)),
            }
        )
    pd.DataFrame(month_rows).to_csv(RESULTS / "holdout_by_month.csv", index=False)


def score_market(feat: pd.DataFrame, quotes: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    test = feat[feat["season"] == "2026-27"].dropna(subset=["strength_diff"]).copy()
    test["game_date"] = pd.to_datetime(test["date"]).dt.date.astype(str)
    test["p_home"] = predict_v1(cfg["v1"], test)
    test["p0"] = predict_v0(cfg["v0"], len(test))
    merged = quotes.merge(
        test[
            [
                "game_date",
                "home_team",
                "away_team",
                "game_id",
                "home_win",
                "home_pts",
                "away_pts",
                "p_home",
                "p0",
                "strength_diff",
                "b2b_home",
                "b2b_away",
            ]
        ],
        on=["game_date", "home_team", "away_team"],
        how="inner",
    )
    return merged


def paired_difference(df: pd.DataFrame, n_boot: int = 1000, seed: int = 0) -> dict:
    """Market minus model. Negative means the market scored better on the same games."""
    y = df["home_win"].to_numpy()
    p_model = df["p_home"].to_numpy()
    p_mkt = df["market_p_home"].to_numpy()
    rng = np.random.default_rng(seed)
    n = len(df)
    d_ll = np.empty(n_boot)
    d_br = np.empty(n_boot)
    for i in range(n_boot):
        ix = rng.integers(0, n, n)
        d_ll[i] = log_loss(y[ix], p_mkt[ix]) - log_loss(y[ix], p_model[ix])
        d_br[i] = brier(y[ix], p_mkt[ix]) - brier(y[ix], p_model[ix])
    return {
        "n_boot": n_boot,
        "log_loss_market_minus_model": float(log_loss(y, p_mkt) - log_loss(y, p_model)),
        "log_loss_diff_ci": [float(x) for x in np.quantile(d_ll, [0.025, 0.975])],
        "brier_market_minus_model": float(brier(y, p_mkt) - brier(y, p_model)),
        "brier_diff_ci": [float(x) for x in np.quantile(d_br, [0.025, 0.975])],
    }


def _metrics_block(df: pd.DataFrame) -> dict:
    y = df["home_win"].to_numpy()
    return {
        "n": int(len(df)),
        "model_v1": summarize(y, df["p_home"].to_numpy(), "v1"),
        "kalshi_10am": summarize(y, df["market_p_home"].to_numpy(), "kalshi"),
        "home_court": summarize(y, df["p0"].to_numpy(), "v0"),
        "corr_model_market": float(np.corrcoef(df["p_home"], df["market_p_home"])[0, 1]),
        "mean_abs_gap": float((df["p_home"] - df["market_p_home"]).abs().mean()),
        "market_closer": int(
            ((df["market_p_home"] - df["home_win"]).abs() < (df["p_home"] - df["home_win"]).abs()).sum()
        ),
    }


def gap_table(df: pd.DataFrame) -> pd.DataFrame:
    gap = (df["p_home"] - df["market_p_home"]).abs()
    bins = [0.0, 0.05, 0.10, 0.20, 1.01]
    labels = ["0-5c", "5-10c", "10-20c", "20c+"]
    band = pd.cut(gap, bins=bins, labels=labels, right=False)
    rows = []
    for label in labels:
        part = df[band == label]
        if part.empty:
            continue
        y = part["home_win"].to_numpy()
        rows.append(
            {
                "abs_gap": label,
                "n": int(len(part)),
                "model_log_loss": log_loss(y, part["p_home"].to_numpy()),
                "market_log_loss": log_loss(y, part["market_p_home"].to_numpy()),
                "market_closer": int(
                    (
                        (part["market_p_home"] - part["home_win"]).abs()
                        < (part["p_home"] - part["home_win"]).abs()
                    ).sum()
                ),
            }
        )
    return pd.DataFrame(rows)


def main() -> int:
    RESULTS.mkdir(parents=True, exist_ok=True)
    PARSED.mkdir(parents=True, exist_ok=True)
    missing = [name for name in ("games.parquet", "ratings.parquet") if not (PARSED / name).exists()]
    if missing:
        print("Missing " + ", ".join(str(PARSED / name) for name in missing))
        print("Run: python -m model.data")
        return 1

    cfg = json.loads((MODELS / "config.json").read_text(encoding="utf-8"))
    games = pd.read_parquet(PARSED / "games.parquet")
    ratings = pd.read_parquet(PARSED / "ratings.parquet")
    feat = build_feature_frame(games, ratings)
    holdout_tables(feat, cfg)

    cache = PARSED / "kalshi_morning.parquet"
    if cache.exists():
        quotes = pd.read_parquet(cache)
        print(f"using cached quotes n={len(quotes)}", flush=True)
    else:
        try:
            client = KalshiClient()
        except (ValueError, FileNotFoundError) as exc:
            print(f"No cached quotes at {cache}.")
            print("A fresh Kalshi pull needs .env and secrets/kalshi_private.pem.")
            print(exc)
            return 1
        events = list_events(client)
        print(f"events in window: {len(events)}", flush=True)
        quotes = fetch_quotes(client, events)
        quotes.to_parquet(cache, index=False)
        print(f"cached {len(quotes)} quotes", flush=True)

    scored = score_market(feat, quotes, cfg)
    usable = scored[scored["market_flag"].isna()].copy()
    usable = usable[(usable["market_p_home"] > 0.01) & (usable["market_p_home"] < 0.99)]
    print(f"matched {len(scored)} usable {len(usable)}", flush=True)

    keep_cols = [
        "game_date",
        "away_team",
        "home_team",
        "away_pts",
        "home_pts",
        "home_win",
        "p0",
        "p_home",
        "market_p_home",
        "market_spread",
        "market_flag",
        "stale_hours",
    ]
    scored[keep_cols].sort_values(["game_date", "away_team"]).to_csv(
        RESULTS / "market_morning.csv", index=False
    )
    summary = _metrics_block(usable)
    summary["paired"] = paired_difference(usable)
    summary["matched_including_flags"] = int(len(scored))
    summary["dropped_flags"] = (
        scored["market_flag"].value_counts(dropna=False).astype(int).to_dict()
        if len(scored)
        else {}
    )
    # JSON-friendly tuples
    def conv(obj):
        if isinstance(obj, dict):
            return {str(k): conv(v) for k, v in obj.items()}
        if isinstance(obj, tuple):
            return list(obj)
        if isinstance(obj, (np.floating, np.integer)):
            return obj.item()
        return obj

    (RESULTS / "market_summary.json").write_text(json.dumps(conv(summary), indent=2))
    gap_table(usable).to_csv(RESULTS / "market_by_gap.csv", index=False)
    print(json.dumps(conv(summary), indent=2)[:2000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
