# Forward test scorecard

*Up to the close of 2026-11-30; latest outcome: 2026-11-30. Predictions are written before the day they predict; see `predictions.csv` and its git history.*

Predictions made from 2026-11-06 to 2026-11-30: 64 in all, 4 still waiting for their day to close.

## Direction: logistic regression vs "always up"

| Stock | Days | Model | Always up | Edge (points, 95% range) | p-value |
|---|---|---|---|---|---|
| AAPL | 15 | 53.3% | 53.3% | +0.0 ± 0.0 | 1.000 |
| GOOGL | 15 | 60.0% | 46.7% | +13.3 ± 36.3 | 0.363 |
| NVDA | 15 | 26.7% | 26.7% | +0.0 ± 18.5 | 0.750 |
| SPY | 15 | 40.0% | 33.3% | +6.7 ± 12.6 | 0.500 |
| All four | 60 | 45.0% | 40.0% | +5.0 ± 10.8 | 0.274 |

## Move size: logistic regression vs the Recent swing rule

| Stock | Days | Model | Recent swing | Same as today | Edge over Recent swing (points, 95% range) | p-value |
|---|---|---|---|---|---|---|
| AAPL | 15 | 60.0% | 60.0% | 40.0% | +0.0 ± 0.0 | 1.000 |
| GOOGL | 15 | 60.0% | 40.0% | 33.3% | +20.0 ± 27.4 | 0.188 |
| NVDA | 15 | 80.0% | 80.0% | 80.0% | +0.0 ± 0.0 | 1.000 |
| SPY | 15 | 60.0% | 60.0% | 40.0% | +0.0 ± 0.0 | 1.000 |
| All four | 60 | 65.0% | 60.0% | 48.3% | +5.0 ± 7.2 | 0.188 |

## How much to read into this

Each stock has at most 15 scored days. An accuracy over n days is uncertain by about ±26 points, so early numbers swing a lot. In the backtests, logistic regression beat the Recent swing rule by 1.5 to 2.5 points on single stocks. The two agree on about 4 days in 5, so only the other days carry evidence, and telling an edge that size from luck takes about 1,400 to 3,800 scored days: roughly 1.5 to 4 years with all four stocks together (the "All four" row), though the stocks move together, so their days aren't fully independent. A year is enough to catch a large edge, or to rule one out. The p-values are paired tests, as in the reports, and are not corrected for the four stocks and two tasks. They are one-sided (is the model better?), while the 95% ranges are two-sided, so a range can just touch zero while the p-value is below 0.05.
