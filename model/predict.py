"""Live slate predictions from frozen v1 weights."""

from __future__ import annotations

import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from scipy.stats import norm

from model.features import build_feature_frame
from recorder.discover import discover_nba_game_markets
from recorder.kalshi_client import KalshiClient

REPO_ROOT = Path(__file__).resolve().parents[1]
PARSED = REPO_ROOT / "data" / "parsed"
MODELS = REPO_ROOT / "models" / "v1"
PRED_PATH = PARSED / "predictions.parquet"

# Kalshi ticker team codes -> NBA abbreviations used in our tables
KALSHI_TO_NBA = {
    "ATL": "ATL",
    "BOS": "BOS",
    "BKN": "BKN",
    "CHA": "CHA",
    "CHI": "CHI",
    "CLE": "CLE",
    "DAL": "DAL",
    "DEN": "DEN",
    "DET": "DET",
    "GSW": "GSW",
    "HOU": "HOU",
    "IND": "IND",
    "LAC": "LAC",
    "LAL": "LAL",
    "MEM": "MEM",
    "MIA": "MIA",
    "MIL": "MIL",
    "MIN": "MIN",
    "NOP": "NOP",
    "NYK": "NYK",
    "OKC": "OKC",
    "ORL": "ORL",
    "PHI": "PHI",
    "PHX": "PHX",
    "POR": "POR",
    "SAC": "SAC",
    "SAS": "SAS",
    "TOR": "TOR",
    "UTA": "UTA",
    "WAS": "WAS",
}


def load_v1() -> dict:
    return json.loads((MODELS / "config.json").read_text(encoding="utf-8"))["v1"]


def phi_prob(margin_hat: float, sigma: float) -> float:
    return float(norm.cdf(margin_hat / max(sigma, 1e-6)))


def predict_row(model: dict, strength_diff: float, b2b_home: int, b2b_away: int) -> float:
    margin_hat = (
        model["b0"]
        + model["coef"]["strength_diff"] * strength_diff
        + model["coef"]["b2b_home"] * b2b_home
        + model["coef"]["b2b_away"] * b2b_away
    )
    return phi_prob(margin_hat, model["sigma"])


def parse_event_teams(event_ticker: str) -> tuple[str, str] | None:
    # KXNBAGAME-26NOV18UTALAL -> away UTA, home LAL (Kalshi: AWAYHOME)
    if not event_ticker or "-" not in event_ticker:
        return None
    tail = event_ticker.split("-", 1)[1]  # 26NOV18UTALAL
    if len(tail) < 12:
        return None
    codes = tail[7:]  # UTALAL
    if len(codes) != 6:
        return None
    away, home = codes[:3], codes[3:]
    return KALSHI_TO_NBA.get(away, away), KALSHI_TO_NBA.get(home, home)


def tonight_events(client: KalshiClient) -> list[dict]:
    markets = discover_nba_game_markets(client)
    by_event: dict[str, list] = {}
    for m in markets:
        et = m.get("event_ticker") or ""
        by_event.setdefault(et, []).append(m)
    events = []
    for et, ms in sorted(by_event.items()):
        teams = parse_event_teams(et)
        if not teams:
            continue
        away, home = teams
        events.append(
            {
                "event_ticker": et,
                "away_team": away,
                "home_team": home,
                "tickers": [m["ticker"] for m in ms],
            }
        )
    return events


def mid_from_book(client: KalshiClient, ticker: str) -> tuple[float | None, float | None]:
    """Return (yes_mid, spread) in probability units, or (None, None)."""
    try:
        book = client.get_orderbook(ticker, depth=1)
    except Exception:
        return None, None
    ob = book.get("orderbook_fp") or book.get("orderbook") or book
    yes = ob.get("yes_dollars") or ob.get("yes") or []
    no = ob.get("no_dollars") or ob.get("no") or []
    if not yes or not no:
        return None, None
    yes_bid = float(yes[-1][0]) if isinstance(yes[-1], (list, tuple)) else float(yes[-1])
    no_bid = float(no[-1][0]) if isinstance(no[-1], (list, tuple)) else float(no[-1])
    # yes ask ≈ 1 - no_bid
    yes_ask = 1.0 - no_bid
    mid = (yes_bid + yes_ask) / 2.0
    spread = yes_ask - yes_bid
    return mid, spread


def main() -> int:
    model = load_v1()
    ratings = pd.read_parquet(PARSED / "ratings.parquet")
    games = pd.read_parquet(PARSED / "games.parquet")
    season = "2026-27"
    r = ratings[(ratings["season"] == season) & ratings["rating"].notna()][
        ["team", "rating"]
    ].set_index("team")["rating"]

    # rough B2B: last game date per team from games table
    g = games[games["season"] == season].copy()
    g["date"] = pd.to_datetime(g["date"])
    today = pd.Timestamp(datetime.now(timezone.utc).date())

    def b2b(team: str, is_home: bool) -> int:
        col = "home_team" if is_home else "away_team"
        past = g[g[col] == team]
        if past.empty:
            # also check other side
            other = "away_team" if is_home else "home_team"
            past = g[g[other] == team]
        if past.empty:
            return 0
        last = past["date"].max()
        return int((today - last).days == 1)

    client = KalshiClient()
    events = tonight_events(client)
    pred_ts = time.time_ns()
    rows = []
    print(f"pred_ts={pred_ts}  events={len(events)}")
    for ev in events:
        home, away = ev["home_team"], ev["away_team"]
        if home not in r.index or away not in r.index:
            print(f"  skip {ev['event_ticker']}: missing rating {home}/{away}")
            continue
        strength_diff = float(r.loc[home] - r.loc[away])
        bh, ba = b2b(home, True), b2b(away, False)
        p_home = predict_row(model, strength_diff, bh, ba)
        inputs = {
            "home_team": home,
            "away_team": away,
            "rating_home": float(r.loc[home]),
            "rating_away": float(r.loc[away]),
            "strength_diff": strength_diff,
            "b2b_home": bh,
            "b2b_away": ba,
        }
        inputs_hash = hashlib.sha256(
            json.dumps(inputs, sort_keys=True).encode()
        ).hexdigest()[:16]

        # market mid for the HOME team contract if present
        home_ticker = next((t for t in ev["tickers"] if t.endswith(f"-{home}")), None)
        mkt_p, spread = (None, None)
        if home_ticker:
            mkt_p, spread = mid_from_book(client, home_ticker)
        flag = None
        if spread is not None and spread > 0.04:
            flag = "wide_spread"

        row = {
            "pred_ts": pred_ts,
            "event_ticker": ev["event_ticker"],
            "game_id": None,  # joined to the NBA box score after the game
            "model_version": "v1",
            "home_team": home,
            "away_team": away,
            "p_home": p_home,
            "market_p_home": mkt_p,
            "market_spread": spread,
            "market_flag": flag,
            "inputs_hash": inputs_hash,
            **{f"in_{k}": v for k, v in inputs.items()},
        }
        rows.append(row)
        mkt_s = f"{mkt_p:.3f}" if mkt_p is not None else "NA"
        print(
            f"  {away}@{home}: model={p_home:.3f}  kalshi={mkt_s}  "
            f"edge={(p_home - mkt_p) if mkt_p is not None else float('nan'):+.3f}  {flag or ''}"
        )

    if not rows:
        print("No predictions produced.")
        return 1
    out = pd.DataFrame(rows)
    if PRED_PATH.exists():
        prev = pd.read_parquet(PRED_PATH)
        out = pd.concat([prev, out], ignore_index=True)
    out.to_parquet(PRED_PATH, index=False)
    print(f"appended {len(rows)} rows -> {PRED_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
