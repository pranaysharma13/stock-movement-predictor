# Forward test scorecard

*Up to the close of 2026-12-08; latest outcome: 2026-12-08. Predictions are written before the day they predict; see `predictions.csv` and its git history.*

Predictions made from 2026-11-06 to 2026-12-08: 80 in all, 4 still waiting for their day to close.

## Direction: logistic regression vs "always up"

| Stock | Days | Model | Always up | Edge (points, 95% range) | p-value |
|---|---|---|---|---|---|
| AAPL | 19 | 52.6% | 52.6% | +0.0 ± 0.0 | 1.000 |
| GOOGL | 19 | 52.6% | 47.4% | +5.3 ± 34.1 | 0.500 |
| NVDA | 19 | 26.3% | 26.3% | +0.0 ± 20.6 | 0.688 |
| SPY | 19 | 42.1% | 36.8% | +5.3 ± 10.0 | 0.500 |
| All four | 76 | 43.4% | 40.8% | +2.6 ± 10.3 | 0.402 |

## Move size: logistic regression vs the Recent swing rule

| Stock | Days | Model | Recent swing | Same as today | Edge over Recent swing (points, 95% range) | p-value |
|---|---|---|---|---|---|---|
| AAPL | 19 | 52.6% | 57.9% | 36.8% | -5.3 ± 10.0 | 1.000 |
| GOOGL | 19 | 63.2% | 36.8% | 31.6% | +26.3 ± 24.6 | 0.062 |
| NVDA | 19 | 78.9% | 78.9% | 68.4% | +0.0 ± 0.0 | 1.000 |
| SPY | 19 | 63.2% | 63.2% | 42.1% | +0.0 ± 0.0 | 1.000 |
| All four | 76 | 64.5% | 59.2% | 44.7% | +5.3 ± 7.2 | 0.145 |

## How much to read into this

Each stock has at most 19 scored days. An accuracy over n days is uncertain by about ±23 points, so early numbers swing a lot. In the backtests, logistic regression beat the Recent swing rule by 1.5 to 2.5 points on single stocks. The two agree on about 4 days in 5, so only the other days carry evidence, and telling an edge that size from luck takes about 1,400 to 3,800 scored days: roughly 1.5 to 4 years with all four stocks together (the "All four" row), though the stocks move together, so their days aren't fully independent. A year is enough to catch a large edge, or to rule one out. The p-values are paired tests, as in the reports, and are not corrected for the four stocks and two tasks. They are one-sided (is the model better?), while the 95% ranges are two-sided, so a range can just touch zero while the p-value is below 0.05.
