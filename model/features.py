"""Feature construction (no leakage past game date / prior-season ratings only)."""

from __future__ import annotations

import pandas as pd


def build_feature_frame(games: pd.DataFrame, ratings: pd.DataFrame) -> pd.DataFrame:
    """Attach prior-season team ratings + B2B flags.

    strength_diff = rating_home - rating_away, from prior-season team ratings.
    """
    r = ratings.dropna(subset=["rating"])[["season", "team", "rating", "rating_season"]]
    home_r = r.rename(
        columns={
            "team": "home_team",
            "rating": "rating_home",
            "rating_season": "rating_season_home",
        }
    )
    away_r = r.rename(
        columns={
            "team": "away_team",
            "rating": "rating_away",
            "rating_season": "rating_season_away",
        }
    )
    feat = games.merge(home_r, on=["season", "home_team"], how="left")
    feat = feat.merge(away_r, on=["season", "away_team"], how="left")
    feat["strength_diff"] = feat["rating_home"] - feat["rating_away"]
    feat["b2b_home"] = feat["b2b_home"].fillna(0).astype(int)
    feat["b2b_away"] = feat["b2b_away"].fillna(0).astype(int)
    return feat


def model_matrix(feat: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    cols = ["strength_diff", "b2b_home", "b2b_away"]
    usable = feat.dropna(subset=cols + ["margin"]).copy()
    X = usable[cols]
    y = usable["margin"]
    return X, y
