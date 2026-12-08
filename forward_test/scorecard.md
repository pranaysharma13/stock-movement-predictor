# Forward test scorecard

*Up to the close of 2026-12-07; latest outcome: 2026-12-07. Predictions are written before the day they predict; see `predictions.csv` and its git history.*

Predictions made from 2026-11-06 to 2026-12-07: 76 in all, 4 still waiting for their day to close.

## Direction: logistic regression vs "always up"

| Stock | Days | Model | Always up | Edge (points, 95% range) | p-value |
|---|---|---|---|---|---|
| AAPL | 18 | 50.0% | 50.0% | +0.0 ± 0.0 | 1.000 |
| GOOGL | 18 | 55.6% | 50.0% | +5.6 ± 36.0 | 0.500 |
| NVDA | 18 | 27.8% | 27.8% | +0.0 ± 21.8 | 0.688 |
| SPY | 18 | 38.9% | 33.3% | +5.6 ± 10.6 | 0.500 |
| All four | 72 | 43.1% | 40.3% | +2.8 ± 10.9 | 0.402 |

## Move size: logistic regression vs the Recent swing rule

| Stock | Days | Model | Recent swing | Same as today | Edge over Recent swing (points, 95% range) | p-value |
|---|---|---|---|---|---|---|
| AAPL | 18 | 55.6% | 55.6% | 33.3% | +0.0 ± 0.0 | 1.000 |
| GOOGL | 18 | 61.1% | 38.9% | 33.3% | +22.2 ± 24.6 | 0.109 |
| NVDA | 18 | 83.3% | 83.3% | 72.2% | +0.0 ± 0.0 | 1.000 |
| SPY | 18 | 66.7% | 66.7% | 44.4% | +0.0 ± 0.0 | 1.000 |
| All four | 72 | 66.7% | 61.1% | 45.8% | +5.6 ± 6.5 | 0.109 |

## How much to read into this

Each stock has at most 18 scored days. An accuracy over n days is uncertain by about ±24 points, so early numbers swing a lot. In the backtests, logistic regression beat the Recent swing rule by 1.5 to 2.5 points on single stocks. The two agree on about 4 days in 5, so only the other days carry evidence, and telling an edge that size from luck takes about 1,400 to 3,800 scored days: roughly 1.5 to 4 years with all four stocks together (the "All four" row), though the stocks move together, so their days aren't fully independent. A year is enough to catch a large edge, or to rule one out. The p-values are paired tests, as in the reports, and are not corrected for the four stocks and two tasks. They are one-sided (is the model better?), while the 95% ranges are two-sided, so a range can just touch zero while the p-value is below 0.05.
