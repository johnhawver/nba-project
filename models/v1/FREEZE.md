# Model v1

Frozen November 18, 2026. The coefficients in `config.json` are the model used for every score in this repository. They are not refit when new games are added. `python -m model.train` refuses to overwrite this freeze unless `--refit` is passed.

## Specification

- Margin model: ordinary least squares on home margin.
- Win probability: `P(home) = Phi(margin_hat / sigma)`.
- Features: prior-season team average plus-minus, home minus away, and a back-to-back flag for each team.
- The rating is a team box-score number. It is known before opening night. No game from the test season enters the feature.
- Training: regular-season games, 2022–23 through 2025–26, for the margin fit (4,910 games with a prior-season rating). The home-court baseline uses 2021–22 through 2025–26.
- Test season: 2026–27. A prediction uses only information dated before the game.

## Validation at freeze

Scored on the 218 games of 2026–27 played by November 18.

| Model | Log loss | Brier |
|---|---:|---:|
| Home court only | 0.694 | 0.250 |
| Model v1 | 0.619 | 0.215 |

## Score through December 20

The same coefficients, on 423 games, give log loss 0.656 for v1 and 0.697 for home court. The comparison with Kalshi morning prices is in the README.
