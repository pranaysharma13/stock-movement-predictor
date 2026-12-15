# Forward test scorecard

*Up to the close of 2026-12-11; latest outcome: 2026-12-14. Predictions are written before the day they predict; see `predictions.csv` and its git history.*

Predictions made from 2026-11-06 to 2026-12-11: 92 in all, 0 still waiting for their day to close.

## Direction: logistic regression vs "always up"

| Stock | Days | Model | Always up | Edge (points, 95% range) | p-value |
|---|---|---|---|---|---|
| AAPL | 23 | 43.5% | 43.5% | +0.0 ± 0.0 | 1.000 |
| GOOGL | 23 | 43.5% | 39.1% | +4.3 ± 28.2 | 0.500 |
| NVDA | 23 | 34.8% | 30.4% | +4.3 ± 22.5 | 0.500 |
| SPY | 23 | 43.5% | 39.1% | +4.3 ± 8.3 | 0.500 |
| All four | 92 | 41.3% | 38.0% | +3.3 ± 9.3 | 0.324 |

## Move size: logistic regression vs the Recent swing rule

| Stock | Days | Model | Recent swing | Same as today | Edge over Recent swing (points, 95% range) | p-value |
|---|---|---|---|---|---|---|
| AAPL | 23 | 47.8% | 52.2% | 30.4% | -4.3 ± 8.3 | 1.000 |
| GOOGL | 23 | 60.9% | 39.1% | 30.4% | +21.7 ± 20.7 | 0.062 |
| NVDA | 23 | 78.3% | 78.3% | 60.9% | +0.0 ± 0.0 | 1.000 |
| SPY | 23 | 60.9% | 60.9% | 39.1% | +0.0 ± 0.0 | 1.000 |
| All four | 92 | 62.0% | 57.6% | 40.2% | +4.3 ± 6.0 | 0.145 |

## How much to read into this

Each stock has at most 23 scored days. An accuracy over n days is uncertain by about ±21 points, so early numbers swing a lot. In the backtests, logistic regression beat the Recent swing rule by 1.5 to 2.5 points on single stocks. The two agree on about 4 days in 5, so only the other days carry evidence, and telling an edge that size from luck takes about 1,400 to 3,800 scored days: roughly 1.5 to 4 years with all four stocks together (the "All four" row), though the stocks move together, so their days aren't fully independent. A year is enough to catch a large edge, or to rule one out. The p-values are paired tests, as in the reports, and are not corrected for the four stocks and two tasks. They are one-sided (is the model better?), while the 95% ranges are two-sided, so a range can just touch zero while the p-value is below 0.05.
