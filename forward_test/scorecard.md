# Forward test scorecard

*Up to the close of 2026-11-30; latest outcome: 2026-12-01. Predictions are written before the day they predict; see `predictions.csv` and its git history.*

Predictions made from 2026-11-06 to 2026-11-30: 64 in all, 0 still waiting for their day to close.

## Direction: logistic regression vs "always up"

| Stock | Days | Model | Always up | Edge (points, 95% range) | p-value |
|---|---|---|---|---|---|
| AAPL | 16 | 50.0% | 50.0% | +0.0 ± 0.0 | 1.000 |
| GOOGL | 16 | 56.2% | 50.0% | +6.2 ± 36.6 | 0.500 |
| NVDA | 16 | 25.0% | 31.2% | -6.2 ± 21.0 | 0.875 |
| SPY | 16 | 43.8% | 37.5% | +6.2 ± 11.9 | 0.500 |
| All four | 64 | 43.8% | 42.2% | +1.6 ± 11.0 | 0.500 |

## Move size: logistic regression vs the Recent swing rule

| Stock | Days | Model | Recent swing | Same as today | Edge over Recent swing (points, 95% range) | p-value |
|---|---|---|---|---|---|---|
| AAPL | 16 | 56.2% | 56.2% | 37.5% | +0.0 ± 0.0 | 1.000 |
| GOOGL | 16 | 62.5% | 43.8% | 37.5% | +18.8 ± 25.8 | 0.188 |
| NVDA | 16 | 81.2% | 81.2% | 75.0% | +0.0 ± 0.0 | 1.000 |
| SPY | 16 | 62.5% | 62.5% | 43.8% | +0.0 ± 0.0 | 1.000 |
| All four | 64 | 65.6% | 60.9% | 48.4% | +4.7 ± 6.8 | 0.188 |

## How much to read into this

Each stock has at most 16 scored days. An accuracy over n days is uncertain by about ±25 points, so early numbers swing a lot. In the backtests, logistic regression beat the Recent swing rule by 1.5 to 2.5 points on single stocks. The two agree on about 4 days in 5, so only the other days carry evidence, and telling an edge that size from luck takes about 1,400 to 3,800 scored days: roughly 1.5 to 4 years with all four stocks together (the "All four" row), though the stocks move together, so their days aren't fully independent. A year is enough to catch a large edge, or to rule one out. The p-values are paired tests, as in the reports, and are not corrected for the four stocks and two tasks. They are one-sided (is the model better?), while the 95% ranges are two-sided, so a range can just touch zero while the p-value is below 0.05.
