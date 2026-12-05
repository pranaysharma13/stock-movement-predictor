# Forward test scorecard

*Up to the close of 2026-12-04; latest outcome: 2026-12-04. Predictions are written before the day they predict; see `predictions.csv` and its git history.*

Predictions made from 2026-11-06 to 2026-12-04: 72 in all, 4 still waiting for their day to close.

## Direction: logistic regression vs "always up"

| Stock | Days | Model | Always up | Edge (points, 95% range) | p-value |
|---|---|---|---|---|---|
| AAPL | 17 | 47.1% | 47.1% | +0.0 ± 0.0 | 1.000 |
| GOOGL | 17 | 58.8% | 47.1% | +11.8 ± 36.0 | 0.377 |
| NVDA | 17 | 29.4% | 29.4% | +0.0 ± 23.1 | 0.688 |
| SPY | 17 | 41.2% | 35.3% | +5.9 ± 11.2 | 0.500 |
| All four | 68 | 44.1% | 39.7% | +4.4 ± 11.1 | 0.304 |

## Move size: logistic regression vs the Recent swing rule

| Stock | Days | Model | Recent swing | Same as today | Edge over Recent swing (points, 95% range) | p-value |
|---|---|---|---|---|---|---|
| AAPL | 17 | 58.8% | 58.8% | 35.3% | +0.0 ± 0.0 | 1.000 |
| GOOGL | 17 | 64.7% | 41.2% | 35.3% | +23.5 ± 25.9 | 0.109 |
| NVDA | 17 | 82.4% | 82.4% | 70.6% | +0.0 ± 0.0 | 1.000 |
| SPY | 17 | 64.7% | 64.7% | 41.2% | +0.0 ± 0.0 | 1.000 |
| All four | 68 | 67.6% | 61.8% | 45.6% | +5.9 ± 6.9 | 0.109 |

## How much to read into this

Each stock has at most 17 scored days. An accuracy over n days is uncertain by about ±24 points, so early numbers swing a lot. In the backtests, logistic regression beat the Recent swing rule by 1.5 to 2.5 points on single stocks. The two agree on about 4 days in 5, so only the other days carry evidence, and telling an edge that size from luck takes about 1,400 to 3,800 scored days: roughly 1.5 to 4 years with all four stocks together (the "All four" row), though the stocks move together, so their days aren't fully independent. A year is enough to catch a large edge, or to rule one out. The p-values are paired tests, as in the reports, and are not corrected for the four stocks and two tasks. They are one-sided (is the model better?), while the 95% ranges are two-sided, so a range can just touch zero while the p-value is below 0.05.
