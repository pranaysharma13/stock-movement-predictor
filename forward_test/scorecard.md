# Forward test scorecard

*Up to the close of 2026-12-23; latest outcome: 2026-12-22. Predictions are written before the day they predict; see `predictions.csv` and its git history.*

Predictions made from 2026-11-06 to 2026-12-23: 104 in all, 4 still waiting for their day to close.

## Direction: logistic regression vs "always up"

| Stock | Days | Model | Always up | Edge (points, 95% range) | p-value |
|---|---|---|---|---|---|
| AAPL | 25 | 44.0% | 44.0% | +0.0 ± 0.0 | 1.000 |
| GOOGL | 25 | 48.0% | 40.0% | +8.0 ± 27.0 | 0.387 |
| NVDA | 25 | 36.0% | 32.0% | +4.0 ± 23.5 | 0.500 |
| SPY | 25 | 44.0% | 40.0% | +4.0 ± 7.7 | 0.500 |
| All four | 100 | 43.0% | 39.0% | +4.0 ± 9.2 | 0.262 |

## Move size: logistic regression vs the Recent swing rule

| Stock | Days | Model | Recent swing | Same as today | Edge over Recent swing (points, 95% range) | p-value |
|---|---|---|---|---|---|---|
| AAPL | 25 | 52.0% | 56.0% | 32.0% | -4.0 ± 7.7 | 1.000 |
| GOOGL | 25 | 60.0% | 40.0% | 32.0% | +20.0 ± 19.2 | 0.062 |
| NVDA | 25 | 80.0% | 80.0% | 60.0% | +0.0 ± 0.0 | 1.000 |
| SPY | 25 | 60.0% | 64.0% | 40.0% | -4.0 ± 7.7 | 1.000 |
| All four | 100 | 63.0% | 60.0% | 41.0% | +3.0 ± 5.9 | 0.254 |

## How much to read into this

Each stock has at most 25 scored days. An accuracy over n days is uncertain by about ±20 points, so early numbers swing a lot. In the backtests, logistic regression beat the Recent swing rule by 1.5 to 2.5 points on single stocks. The two agree on about 4 days in 5, so only the other days carry evidence, and telling an edge that size from luck takes about 1,400 to 3,800 scored days: roughly 1.5 to 4 years with all four stocks together (the "All four" row), though the stocks move together, so their days aren't fully independent. A year is enough to catch a large edge, or to rule one out. The p-values are paired tests, as in the reports, and are not corrected for the four stocks and two tasks. They are one-sided (is the model better?), while the 95% ranges are two-sided, so a range can just touch zero while the p-value is below 0.05.
