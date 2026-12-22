"""Pull historical NBA games + prior-season team ratings.

Seasons: 2021-22 through 2026-27. Rating: prior-season team average
plus-minus from box scores.
"""

from __future__ import annotations

import time
from pathlib import Path

import pandas as pd
from nba_api.stats.endpoints import leaguegamelog

REPO_ROOT = Path(__file__).resolve().parents[1]
PARSED = REPO_ROOT / "data" / "parsed"
PARSED.mkdir(parents=True, exist_ok=True)

# Through current season (2026-27). Exclude bubble 2019-20 and 2020-21.
SEASONS = [
    "2021-22",
    "2022-23",
    "2023-24",
    "2024-25",
    "2025-26",
    "2026-27",
]


def _season_games(season: str) -> pd.DataFrame:
    log = leaguegamelog.LeagueGameLog(
        player_or_team_abbreviation="T",
        season=season,
        season_type_all_star="Regular Season",
        timeout=60,
    )
    df = log.get_data_frames()[0]
    df["season"] = season
    return df


def pull_team_game_logs(seasons: list[str] | None = None, sleep_s: float = 0.7) -> pd.DataFrame:
    seasons = seasons or SEASONS
    frames: list[pd.DataFrame] = []
    for season in seasons:
        print(f"pulling team logs {season} ...", flush=True)
        frames.append(_season_games(season))
        time.sleep(sleep_s)
    return pd.concat(frames, ignore_index=True)


def build_games_table(team_logs: pd.DataFrame) -> pd.DataFrame:
    """One row per game: home/away teams, scores, rest days, b2b flags."""
    df = team_logs.copy()
    df["GAME_DATE"] = pd.to_datetime(df["GAME_DATE"])
    df["is_home"] = ~df["MATCHUP"].str.contains("@", regex=False)

    home = df[df["is_home"]].rename(
        columns={
            "TEAM_ABBREVIATION": "home_team",
            "TEAM_ID": "home_team_id",
            "PTS": "home_pts",
            "WL": "home_wl",
        }
    )
    away = df[~df["is_home"]].rename(
        columns={
            "TEAM_ABBREVIATION": "away_team",
            "TEAM_ID": "away_team_id",
            "PTS": "away_pts",
            "WL": "away_wl",
        }
    )
    games = home.merge(
        away[
            [
                "GAME_ID",
                "away_team",
                "away_team_id",
                "away_pts",
                "away_wl",
            ]
        ],
        on="GAME_ID",
        how="inner",
    )
    games = games.rename(columns={"GAME_ID": "game_id", "GAME_DATE": "date", "season": "season"})
    games["margin"] = games["home_pts"] - games["away_pts"]
    games["home_win"] = (games["margin"] > 0).astype(int)

    # Rest / B2B from each team's schedule
    def rest_days(team_df: pd.DataFrame) -> pd.DataFrame:
        t = team_df.sort_values("GAME_DATE").copy()
        t["prev_date"] = t.groupby("TEAM_ABBREVIATION")["GAME_DATE"].shift(1)
        t["rest_days"] = (t["GAME_DATE"] - t["prev_date"]).dt.days
        return t[["GAME_ID", "TEAM_ABBREVIATION", "rest_days"]]

    rest = rest_days(df)
    games = games.merge(
        rest.rename(
            columns={
                "GAME_ID": "game_id",
                "TEAM_ABBREVIATION": "home_team",
                "rest_days": "home_rest",
            }
        ),
        on=["game_id", "home_team"],
        how="left",
    )
    games = games.merge(
        rest.rename(
            columns={
                "GAME_ID": "game_id",
                "TEAM_ABBREVIATION": "away_team",
                "rest_days": "away_rest",
            }
        ),
        on=["game_id", "away_team"],
        how="left",
    )
    games["b2b_home"] = (games["home_rest"] == 1).astype(int)
    games["b2b_away"] = (games["away_rest"] == 1).astype(int)

    cols = [
        "game_id",
        "date",
        "season",
        "home_team",
        "away_team",
        "home_team_id",
        "away_team_id",
        "home_pts",
        "away_pts",
        "margin",
        "home_win",
        "home_rest",
        "away_rest",
        "b2b_home",
        "b2b_away",
    ]
    return games[cols].sort_values(["date", "game_id"]).reset_index(drop=True)


def build_team_ratings(team_logs: pd.DataFrame) -> pd.DataFrame:
    """Prior-season team net rating proxy: mean PLUS_MINUS per game (box-score based)."""
    df = team_logs.copy()
    df["GAME_DATE"] = pd.to_datetime(df["GAME_DATE"])
    season_team = (
        df.groupby(["season", "TEAM_ABBREVIATION"], as_index=False)
        .agg(
            games=("GAME_ID", "nunique"),
            avg_plus_minus=("PLUS_MINUS", "mean"),
            avg_pts=("PTS", "mean"),
        )
        .rename(columns={"TEAM_ABBREVIATION": "team"})
    )
    # rating used for season S is prior season's avg_plus_minus
    season_team = season_team.sort_values(["team", "season"])
    season_team["rating"] = season_team.groupby("team")["avg_plus_minus"].shift(1)
    season_team["rating_season"] = season_team.groupby("team")["season"].shift(1)
    return season_team


def save_tables(games: pd.DataFrame, ratings: pd.DataFrame) -> None:
    games_path = PARSED / "games.parquet"
    ratings_path = PARSED / "ratings.parquet"
    games.to_parquet(games_path, index=False)
    ratings.to_parquet(ratings_path, index=False)
    print(f"wrote {games_path} rows={len(games)}")
    print(f"wrote {ratings_path} rows={len(ratings)}")
    print("games by season:")
    print(games.groupby("season").size().to_string())
    rated = ratings.dropna(subset=["rating"])
    print(f"ratings with prior-season value: {len(rated)}")


def main() -> int:
    logs = pull_team_game_logs()
    games = build_games_table(logs)
    ratings = build_team_ratings(logs)
    save_tables(games, ratings)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
