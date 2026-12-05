# LSTM forward test scorecard (move size)

*Up to the close of 2026-12-04; latest outcome: 2026-12-04. Predictions are written before the day they predict; see `lstm_predictions.csv` and its git history.*

Predictions made from 2026-11-06 to 2026-12-04: 68 scored, 4 still waiting.

| Stock | Model trained in | Trained through | Epochs chosen (each seed) |
| --- | --- | --- | --- |
| SPY | 2026-12 | 2026-12-02 | 1, 10, 1 |
| NVDA | 2026-12 | 2026-12-02 | 4, 2, 2 |
| AAPL | 2026-12 | 2026-12-02 | 10, 2, 4 |
| GOOGL | 2026-12 | 2026-12-02 | 7, 4, 9 |

## Against the Recent swing rule

| Stock | Days scored | LSTM | Recent swing | Edge | p-value |
| --- | --- | --- | --- | --- | --- |
| SPY | 17 | 58.8% | 64.7% | -5.9 ± 11.2 points | 1.000 |
| NVDA | 17 | 82.4% | 82.4% | +0.0 ± 0.0 points | 1.000 |
| AAPL | 17 | 41.2% | 58.8% | -17.6 ± 29.3 points | 0.938 |
| GOOGL | 17 | 70.6% | 41.2% | +29.4 ± 27.1 points | 0.062 |
| All four | 68 | 63.2% | 61.8% | +1.5 ± 11.2 points | 0.500 |

## Against logistic regression, on the same days

| Stock | Days | LSTM | Logistic regression | p-value |
| --- | --- | --- | --- | --- |
| SPY | 17 | 58.8% | 64.7% | 1.000 |
| NVDA | 17 | 82.4% | 82.4% | 1.000 |
| AAPL | 17 | 41.2% | 58.8% | 0.938 |
| GOOGL | 17 | 70.6% | 64.7% | 0.500 |
| All four | 68 | 63.2% | 67.6% | 0.910 |

## How much to read into this

Each stock has at most 17 scored days, so each accuracy is uncertain by about ±24 points. The backtest edge over Recent swing was 1.5 to 3.7 points; confirming an edge that size takes roughly 1,400 to 3,800 scored days per stock. The p-values are paired tests, one-sided and not corrected for the four stocks; the ranges are two-sided.
