"""Log loss, Brier, calibration, bootstrap CIs."""

from __future__ import annotations

import numpy as np
import pandas as pd


def log_loss(y_true: np.ndarray, p: np.ndarray, eps: float = 1e-6) -> float:
    p = np.clip(p, eps, 1 - eps)
    y = y_true.astype(float)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def brier(y_true: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean((p - y_true.astype(float)) ** 2))


def calibration_table(
    y_true: np.ndarray, p: np.ndarray, n_bins: int = 10
) -> pd.DataFrame:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.digitize(p, bins) - 1
    idx = np.clip(idx, 0, n_bins - 1)
    rows = []
    for b in range(n_bins):
        mask = idx == b
        if not mask.any():
            rows.append(
                {
                    "bin": b,
                    "p_lo": bins[b],
                    "p_hi": bins[b + 1],
                    "n": 0,
                    "pred_mean": np.nan,
                    "actual_rate": np.nan,
                }
            )
            continue
        rows.append(
            {
                "bin": b,
                "p_lo": bins[b],
                "p_hi": bins[b + 1],
                "n": int(mask.sum()),
                "pred_mean": float(p[mask].mean()),
                "actual_rate": float(y_true[mask].mean()),
            }
        )
    return pd.DataFrame(rows)


def bootstrap_ci(
    y_true: np.ndarray,
    p: np.ndarray,
    metric,
    n_boot: int = 500,
    seed: int = 0,
) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    point = metric(y_true, p)
    stats = []
    for _ in range(n_boot):
        ix = rng.integers(0, n, n)
        stats.append(metric(y_true[ix], p[ix]))
    lo, hi = np.quantile(stats, [0.025, 0.975])
    return float(point), float(lo), float(hi)


def summarize(y_true: np.ndarray, p: np.ndarray, label: str) -> dict:
    ll, ll_lo, ll_hi = bootstrap_ci(y_true, p, log_loss)
    br, br_lo, br_hi = bootstrap_ci(y_true, p, brier)
    return {
        "model": label,
        "n": int(len(y_true)),
        "log_loss": ll,
        "log_loss_ci": (ll_lo, ll_hi),
        "brier": br,
        "brier_ci": (br_lo, br_hi),
        "home_win_rate": float(y_true.mean()),
        "pred_mean": float(p.mean()),
    }
