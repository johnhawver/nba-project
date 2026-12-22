# External information in NBA win markets

**Project title:** Last season's standings versus the Kalshi crowd

Does last season's point differential still predict NBA games, and does the Kalshi price already contain what that number has lost?

The model sees only two things known before tipoff: each team's prior-season average plus-minus, and whether either team played yesterday. It does not see injuries, recent form, or news. The market price is the home-team contract on Kalshi at 15:00 UTC on game day (10:00 or 11:00 a.m. Eastern, before tipoff). Weights were fit on 2022–23 through 2025–26 and frozen on November 18, 2026. They were not changed after the prices were scored. The test set is the 2026–27 season through December 20.

## Result

On 423 games, the prior-season model beats a home-court baseline. The edge fades as the season moves away from last year.

| Month | Games | Home court log loss | Model log loss |
|---|---:|---:|---:|
| October | 88 | 0.694 | 0.630 |
| November | 214 | 0.695 | 0.651 |
| December | 121 | 0.701 | 0.684 |
| All | 423 | 0.697 | 0.656 |

On the 422 games with a morning Kalshi price, the price beats the model. Log loss is 0.605 for Kalshi and 0.656 for the model. The paired difference is −0.051 (95% bootstrap interval −0.073 to −0.028). The market was closer to the outcome in 289 of 422 games.

The two mostly agree (correlation 0.80, average gap 10 cents). The market's advantage is in the disagreements:

| Absolute gap | Games | Model log loss | Market log loss | Market closer |
|---|---:|---:|---:|---:|
| Under 5 cents | 127 | 0.684 | 0.672 | 79 |
| 5 – 10 cents | 108 | 0.654 | 0.628 | 72 |
| 10 – 20 cents | 146 | 0.635 | 0.567 | 105 |
| 20 cents or more | 41 | 0.651 | 0.475 | 33 |

Lower log loss is better. A coin flip scores 0.693.

## Method, short

Home-court baseline: every game is a 55.1% home win, from the average home margin in training.

The model predicts home margin, then turns it into a win probability with a normal cdf:

```text
margin_hat = 1.90
           + 0.559 * (rating_home - rating_away)
           - 2.39 * b2b_home
           + 2.70 * b2b_away
P(home) = Phi(margin_hat / 14.82)
```

Rating is last season's average box-score plus-minus. Outcomes are NBA box scores, not the contract settlement. Boston at Detroit on October 20 had no morning Kalshi candle, so the market tables use 422 games. Two Kalshi listings, Denver at Indiana on November 7 and San Antonio at Boston on December 11, had no matching NBA game and were dropped. Spreads at the snapshot were 1 or 2 cents.

A separate file, `results/slate_2026-11-18.csv`, is an 8:37 p.m. pull from November 18, with games already in progress. It is not in the tables above.

## Assumptions

- Leaving injuries and minutes out is the point. That is the information the market can have and the model cannot.
- 15:00 UTC misses afternoon news. That makes the test harder for the market, and the market still wins.
- Games on the same night are not independent, so the bootstrap interval is a bit tight. The month pattern and the gap table do not depend on it.
- Mean predicted home-win probability is 0.548; the actual home-win rate on these 423 games is 0.508. The model is a bit high on home teams.
- This scores probabilities. It is not a trading rule.

## Reproduce

```text
python -m pip install -r requirements.txt
python -m model.market_history
```

That rescores the frozen weights in `models/v1/config.json` and writes `results/`. The NBA tables and the morning Kalshi quotes used for those scores are in `data/parsed/`.

A fresh NBA pull is `python -m model.data`. A fresh Kalshi pull needs a local `.env` and Kalshi key; delete `data/parsed/kalshi_morning.parquet` first. Do not commit `.env` or the key. `python -m model.train` refuses to overwrite the freeze unless `--refit` is passed.

Tables behind the numbers: `results/holdout_by_month.csv`, `results/market_summary.json`, `results/market_by_gap.csv`, `results/market_morning.csv`.

Code and this note were written with AI assistance. The weights and the numbers come from the NBA logs and the Kalshi candles.
