# Forward test scorecard

*Up to the close of 2026-12-11; latest outcome: 2026-12-11. Predictions are written before the day they predict; see `predictions.csv` and its git history.*

Predictions made from 2026-11-06 to 2026-12-11: 92 in all, 4 still waiting for their day to close.

## Direction: logistic regression vs "always up"

| Stock | Days | Model | Always up | Edge (points, 95% range) | p-value |
|---|---|---|---|---|---|
| AAPL | 22 | 45.5% | 45.5% | +0.0 ± 0.0 | 1.000 |
| GOOGL | 22 | 45.5% | 40.9% | +4.5 ± 29.5 | 0.500 |
| NVDA | 22 | 31.8% | 31.8% | +0.0 ± 21.8 | 0.656 |
| SPY | 22 | 45.5% | 40.9% | +4.5 ± 8.7 | 0.500 |
| All four | 88 | 42.0% | 39.8% | +2.3 ± 9.4 | 0.407 |

## Move size: logistic regression vs the Recent swing rule

| Stock | Days | Model | Recent swing | Same as today | Edge over Recent swing (points, 95% range) | p-value |
|---|---|---|---|---|---|---|
| AAPL | 22 | 50.0% | 54.5% | 31.8% | -4.5 ± 8.7 | 1.000 |
| GOOGL | 22 | 63.6% | 40.9% | 31.8% | +22.7 ± 21.6 | 0.062 |
| NVDA | 22 | 77.3% | 77.3% | 63.6% | +0.0 ± 0.0 | 1.000 |
| SPY | 22 | 59.1% | 59.1% | 40.9% | +0.0 ± 0.0 | 1.000 |
| All four | 88 | 62.5% | 58.0% | 42.0% | +4.5 ± 6.2 | 0.145 |

## How much to read into this

Each stock has at most 22 scored days. An accuracy over n days is uncertain by about ±21 points, so early numbers swing a lot. In the backtests, logistic regression beat the Recent swing rule by 1.5 to 2.5 points on single stocks. The two agree on about 4 days in 5, so only the other days carry evidence, and telling an edge that size from luck takes about 1,400 to 3,800 scored days: roughly 1.5 to 4 years with all four stocks together (the "All four" row), though the stocks move together, so their days aren't fully independent. A year is enough to catch a large edge, or to rule one out. The p-values are paired tests, as in the reports, and are not corrected for the four stocks and two tasks. They are one-sided (is the model better?), while the 95% ranges are two-sided, so a range can just touch zero while the p-value is below 0.05.
