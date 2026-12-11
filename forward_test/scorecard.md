# Forward test scorecard

*Up to the close of 2026-12-10; latest outcome: 2026-12-10. Predictions are written before the day they predict; see `predictions.csv` and its git history.*

Predictions made from 2026-11-06 to 2026-12-10: 88 in all, 4 still waiting for their day to close.

## Direction: logistic regression vs "always up"

| Stock | Days | Model | Always up | Edge (points, 95% range) | p-value |
|---|---|---|---|---|---|
| AAPL | 21 | 47.6% | 47.6% | +0.0 ± 0.0 | 1.000 |
| GOOGL | 21 | 47.6% | 42.9% | +4.8 ± 30.9 | 0.500 |
| NVDA | 21 | 28.6% | 28.6% | +0.0 ± 22.9 | 0.656 |
| SPY | 21 | 42.9% | 38.1% | +4.8 ± 9.1 | 0.500 |
| All four | 84 | 41.7% | 39.3% | +2.4 ± 9.9 | 0.407 |

## Move size: logistic regression vs the Recent swing rule

| Stock | Days | Model | Recent swing | Same as today | Edge over Recent swing (points, 95% range) | p-value |
|---|---|---|---|---|---|---|
| AAPL | 21 | 52.4% | 57.1% | 33.3% | -4.8 ± 9.1 | 1.000 |
| GOOGL | 21 | 61.9% | 38.1% | 28.6% | +23.8 ± 22.5 | 0.062 |
| NVDA | 21 | 81.0% | 81.0% | 66.7% | +0.0 ± 0.0 | 1.000 |
| SPY | 21 | 61.9% | 61.9% | 42.9% | +0.0 ± 0.0 | 1.000 |
| All four | 84 | 64.3% | 59.5% | 42.9% | +4.8 ± 6.5 | 0.145 |

## How much to read into this

Each stock has at most 21 scored days. An accuracy over n days is uncertain by about ±22 points, so early numbers swing a lot. In the backtests, logistic regression beat the Recent swing rule by 1.5 to 2.5 points on single stocks. The two agree on about 4 days in 5, so only the other days carry evidence, and telling an edge that size from luck takes about 1,400 to 3,800 scored days: roughly 1.5 to 4 years with all four stocks together (the "All four" row), though the stocks move together, so their days aren't fully independent. A year is enough to catch a large edge, or to rule one out. The p-values are paired tests, as in the reports, and are not corrected for the four stocks and two tasks. They are one-sided (is the model better?), while the 95% ranges are two-sided, so a range can just touch zero while the p-value is below 0.05.
