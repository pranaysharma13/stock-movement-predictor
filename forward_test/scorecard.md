# Forward test scorecard

*Up to the close of 2026-12-24; latest outcome: 2026-12-24. Predictions are written before the day they predict; see `predictions.csv` and its git history.*

Predictions made from 2026-11-06 to 2026-12-24: 108 in all, 4 still waiting for their day to close.

## Direction: logistic regression vs "always up"

| Stock | Days | Model | Always up | Edge (points, 95% range) | p-value |
|---|---|---|---|---|---|
| AAPL | 26 | 46.2% | 46.2% | +0.0 ± 0.0 | 1.000 |
| GOOGL | 26 | 46.2% | 42.3% | +3.8 ± 27.1 | 0.500 |
| NVDA | 26 | 34.6% | 34.6% | +0.0 ± 23.8 | 0.623 |
| SPY | 26 | 46.2% | 42.3% | +3.8 ± 7.4 | 0.500 |
| All four | 104 | 43.3% | 41.3% | +1.9 ± 9.2 | 0.419 |

## Move size: logistic regression vs the Recent swing rule

| Stock | Days | Model | Recent swing | Same as today | Edge over Recent swing (points, 95% range) | p-value |
|---|---|---|---|---|---|---|
| AAPL | 26 | 50.0% | 53.8% | 30.8% | -3.8 ± 7.4 | 1.000 |
| GOOGL | 26 | 57.7% | 38.5% | 30.8% | +19.2 ± 18.5 | 0.062 |
| NVDA | 26 | 76.9% | 76.9% | 57.7% | +0.0 ± 0.0 | 1.000 |
| SPY | 26 | 61.5% | 65.4% | 42.3% | -3.8 ± 7.4 | 1.000 |
| All four | 104 | 61.5% | 58.7% | 40.4% | +2.9 ± 5.6 | 0.254 |

## How much to read into this

Each stock has at most 26 scored days. An accuracy over n days is uncertain by about ±20 points, so early numbers swing a lot. In the backtests, logistic regression beat the Recent swing rule by 1.5 to 2.5 points on single stocks. The two agree on about 4 days in 5, so only the other days carry evidence, and telling an edge that size from luck takes about 1,400 to 3,800 scored days: roughly 1.5 to 4 years with all four stocks together (the "All four" row), though the stocks move together, so their days aren't fully independent. A year is enough to catch a large edge, or to rule one out. The p-values are paired tests, as in the reports, and are not corrected for the four stocks and two tasks. They are one-sided (is the model better?), while the 95% ranges are two-sided, so a range can just touch zero while the p-value is below 0.05.
