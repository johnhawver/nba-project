"""Score model + Kalshi market after games finish.

Joins predictions -> final results, appends log loss / Brier to a running table.
Run after the slate (or next morning): python -m model.score
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from model.data import build_games_table, pull_team_game_logs
from model.eval import brier, log_loss, summarize

REPO_ROOT = Path(__file__).resolve().parents[1]
PARSED = REPO_ROOT / "data" / "parsed"
PRED_PATH = PARSED / "predictions.parquet"
SCORE_PATH = PARSED / "scoreboard.parquet"
GAMES_PATH = PARSED / "games.parquet"
SEASON = "2026-27"


def refresh_current_season_games() -> pd.DataFrame:
    """Pull latest 2026-27 results and merge into games.parquet."""
    print(f"refreshing {SEASON} games from nba_api ...", flush=True)
    logs = pull_team_game_logs([SEASON], sleep_s=0.5)
    new_games = build_games_table(logs)
    if GAMES_PATH.exists():
        old = pd.read_parquet(GAMES_PATH)
        keep = old[old["season"] != SEASON]
        games = pd.concat([keep, new_games], ignore_index=True)
    else:
        games = new_games
    games = games.drop_duplicates(subset=["game_id"], keep="last")
    games.to_parquet(GAMES_PATH, index=False)
    print(f"games.parquet rows={len(games)} ({SEASON}={len(new_games)})")
    return games


def _pred_date(pred_ts_ns: int) -> pd.Timestamp:
    # pred_ts is UTC ns; map to US/Eastern calendar date for NBA slate matching
    ts = pd.to_datetime(pred_ts_ns, unit="ns", utc=True).tz_convert("America/New_York")
    return ts.normalize().tz_localize(None)


def match_results(preds: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    g = games[games["season"] == SEASON].copy()
    g["date"] = pd.to_datetime(g["date"]).dt.normalize()

    rows = []
    for _, p in preds.iterrows():
        pdate = _pred_date(int(p["pred_ts"]))
        # allow same ET date or +1 day (late West Coast tips)
        candidates = g[
            (g["home_team"] == p["home_team"])
            & (g["away_team"] == p["away_team"])
            & (g["date"] >= pdate)
            & (g["date"] <= pdate + pd.Timedelta(days=1))
        ]
        if candidates.empty:
            continue
        game = candidates.sort_values("date").iloc[0]
        rows.append(
            {
                "pred_ts": int(p["pred_ts"]),
                "pred_date_et": str(pdate.date()),
                "game_id": game["game_id"],
                "game_date": str(pd.Timestamp(game["date"]).date()),
                "home_team": p["home_team"],
                "away_team": p["away_team"],
                "home_win": int(game["home_win"]),
                "home_pts": int(game["home_pts"]),
                "away_pts": int(game["away_pts"]),
                "model_version": p.get("model_version", "v1"),
                "p_home": float(p["p_home"]) if pd.notna(p["p_home"]) else np.nan,
                "market_p_home": (
                    float(p["market_p_home"]) if pd.notna(p.get("market_p_home")) else np.nan
                ),
                "market_spread": (
                    float(p["market_spread"]) if pd.notna(p.get("market_spread")) else np.nan
                ),
                "market_flag": p.get("market_flag"),
                "inputs_hash": p.get("inputs_hash"),
            }
        )
    return pd.DataFrame(rows)


def score_frame(matched: pd.DataFrame) -> pd.DataFrame:
    """One row per source (model / market) with metrics on the matched set."""
    y = matched["home_win"].to_numpy()
    out = []
    if matched["p_home"].notna().any():
        m = matched.dropna(subset=["p_home"])
        s = summarize(m["home_win"].to_numpy(), m["p_home"].to_numpy(), "model_v1")
        out.append(s)
    if matched["market_p_home"].notna().any():
        m = matched.dropna(subset=["market_p_home"])
        # skip absurd quotes (live/wrong book parse)
        m = m[(m["market_p_home"] > 0.02) & (m["market_p_home"] < 0.98)]
        if len(m):
            s = summarize(
                m["home_win"].to_numpy(), m["market_p_home"].to_numpy(), "kalshi_mid"
            )
            out.append(s)
    return pd.DataFrame(out)


def main() -> int:
    if not PRED_PATH.exists():
        print(f"No predictions at {PRED_PATH}. Run: python -m model.predict")
        return 1

    preds = pd.read_parquet(PRED_PATH)
    # latest pred_ts only (one slate snapshot); still keep history in score detail
    latest_ts = int(preds["pred_ts"].max())
    slate = preds[preds["pred_ts"] == latest_ts].copy()
    print(f"scoring latest slate pred_ts={latest_ts} n={len(slate)}")

    games = refresh_current_season_games()
    matched = match_results(slate, games)
    if matched.empty:
        print("No finished games matched yet. Wait until games complete, then re-run.")
        return 0

    print(f"matched {len(matched)} / {len(slate)} predictions to final scores:")
    show = matched[
        [
            "home_team",
            "away_team",
            "home_pts",
            "away_pts",
            "home_win",
            "p_home",
            "market_p_home",
        ]
    ]
    print(show.to_string(index=False))

    # per-game scored rows
    detail = matched.copy()
    detail["model_log_loss"] = [
        log_loss(np.array([y]), np.array([p])) if pd.notna(p) else np.nan
        for y, p in zip(detail["home_win"], detail["p_home"])
    ]
    detail["model_brier"] = [
        brier(np.array([y]), np.array([p])) if pd.notna(p) else np.nan
        for y, p in zip(detail["home_win"], detail["p_home"])
    ]
    detail["market_log_loss"] = [
        log_loss(np.array([y]), np.array([p])) if pd.notna(p) else np.nan
        for y, p in zip(detail["home_win"], detail["market_p_home"])
    ]
    detail["market_brier"] = [
        brier(np.array([y]), np.array([p])) if pd.notna(p) else np.nan
        for y, p in zip(detail["home_win"], detail["market_p_home"])
    ]
    detail["scored_at"] = pd.Timestamp.now("UTC").isoformat()

    if SCORE_PATH.exists():
        prev = pd.read_parquet(SCORE_PATH)
        # replace same pred_ts rows
        prev = prev[prev["pred_ts"] != latest_ts]
        all_rows = pd.concat([prev, detail], ignore_index=True)
    else:
        all_rows = detail
    all_rows.to_parquet(SCORE_PATH, index=False)

    summary = score_frame(matched)
    print("\nslate summary:")
    print(json.dumps(summary.to_dict(orient="records"), indent=2, default=float))
    print(f"\nwrote {SCORE_PATH} (total scored rows={len(all_rows)})")

    if len(summary) >= 2:
        model = summary[summary["model"] == "model_v1"].iloc[0]
        mkt = summary[summary["model"] == "kalshi_mid"].iloc[0]
        better = "MODEL" if model["log_loss"] < mkt["log_loss"] else "KALSHI"
        print(
            f"\n{better} wins this slate on log loss "
            f"(model={model['log_loss']:.4f} vs market={mkt['log_loss']:.4f})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
