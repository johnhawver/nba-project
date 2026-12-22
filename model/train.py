"""Train margin model -> P(home win).

v0: home court only  (P = Phi(b0 / sigma))
v1: margin_hat = b0 + b1*strength_diff + b2*b2b_H + b3*b2b_A
    P(home) = Phi(margin_hat / sigma)

The submitted weights are frozen in models/v1/config.json. This script
refuses to overwrite that file unless --refit is passed.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.linear_model import LinearRegression

from model.eval import calibration_table, summarize
from model.features import build_feature_frame, model_matrix

REPO_ROOT = Path(__file__).resolve().parents[1]
PARSED = REPO_ROOT / "data" / "parsed"
MODELS = REPO_ROOT / "models"


def phi_prob(margin_hat: np.ndarray, sigma: float) -> np.ndarray:
    sigma = max(float(sigma), 1e-6)
    return norm.cdf(margin_hat / sigma)


def train_v0(train: pd.DataFrame) -> dict:
    # intercept-only margin model
    y = train["margin"].to_numpy(dtype=float)
    b0 = float(np.mean(y))
    resid = y - b0
    sigma = float(np.std(resid, ddof=1))
    return {"version": "v0", "b0": b0, "sigma": sigma, "coef": {}}


def predict_v0(model: dict, n: int) -> np.ndarray:
    margin_hat = np.full(n, model["b0"], dtype=float)
    return phi_prob(margin_hat, model["sigma"])


def train_v1(train: pd.DataFrame) -> dict:
    X, y = model_matrix(train)
    reg = LinearRegression()
    reg.fit(X, y)
    pred = reg.predict(X)
    sigma = float(np.std(y.to_numpy() - pred, ddof=1))
    coef = {c: float(v) for c, v in zip(X.columns, reg.coef_)}
    return {
        "version": "v1",
        "b0": float(reg.intercept_),
        "sigma": sigma,
        "coef": coef,
        "features": list(X.columns),
    }


def predict_v1(model: dict, feat: pd.DataFrame) -> np.ndarray:
    cols = model["features"]
    X = feat[cols].to_numpy(dtype=float)
    margin_hat = model["b0"] + X @ np.array([model["coef"][c] for c in cols])
    return phi_prob(margin_hat, model["sigma"])


def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    games = pd.read_parquet(PARSED / "games.parquet")
    ratings = pd.read_parquet(PARSED / "ratings.parquet")
    return games, ratings


def main() -> int:
    parser = argparse.ArgumentParser(description="Fit v0/v1 margin models.")
    parser.add_argument(
        "--refit",
        action="store_true",
        help="overwrite the frozen weights in models/v1/config.json",
    )
    args = parser.parse_args()
    frozen = MODELS / "v1" / "config.json"
    if frozen.exists() and not args.refit:
        print(f"Frozen weights already exist at {frozen}.")
        print("Scoring uses those weights. Pass --refit only to replace the freeze.")
        return 1

    games, ratings = load_data()
    feat = build_feature_frame(games, ratings)

    # Train on completed seasons; hold out current 2026-27 for live grading.
    train_seasons = ["2021-22", "2022-23", "2023-24", "2024-25", "2025-26"]
    test_season = "2026-27"
    train = feat[feat["season"].isin(train_seasons)].copy()
    test = feat[feat["season"] == test_season].copy()

    # v0 uses all train games; v1 needs ratings (drop first season without prior)
    v0 = train_v0(train)
    train_v1_df = train.dropna(subset=["strength_diff"])
    test_v1 = test.dropna(subset=["strength_diff"])
    v1 = train_v1(train_v1_df)

    # Score on the 2026-27 holdout (games with known results so far)
    y_test = test["home_win"].to_numpy()
    p0 = predict_v0(v0, len(test))
    # align v1 rows
    y1 = test_v1["home_win"].to_numpy()
    p1 = predict_v1(v1, test_v1)

    s0 = summarize(y_test, p0, "v0")
    s1 = summarize(y1, p1, "v1")
    print(json.dumps(s0, indent=2))
    print(json.dumps(s1, indent=2))
    print("calibration v1:")
    print(calibration_table(y1, p1).to_string(index=False))

    beats = (s1["log_loss"] < s0["log_loss"]) and (s1["brier"] < s0["brier"])
    print(f"v1 beats v0 on log_loss AND brier: {beats}")

    out = MODELS / "v1"
    out.mkdir(parents=True, exist_ok=True)
    payload = {
        "v0": v0,
        "v1": v1,
        "metrics": {"v0": s0, "v1": s1},
        "beats_v0": beats,
        "train_seasons": train_seasons,
        "test_season": test_season,
        "notes": (
            "v1 rating is prior-season team average PLUS_MINUS. "
            "Back-to-back flags come from the schedule."
        ),
    }
    (out / "config.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"wrote {out / 'config.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
