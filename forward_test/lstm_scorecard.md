# LSTM forward test scorecard (move size)

*Up to the close of 2026-12-03; latest outcome: 2026-12-01. Predictions are written before the day they predict; see `lstm_predictions.csv` and its git history.*

Predictions made from 2026-11-06 to 2026-12-03: 64 scored, 4 still waiting.

| Stock | Model trained in | Trained through | Epochs chosen (each seed) |
| --- | --- | --- | --- |
| SPY | 2026-12 | 2026-12-02 | 1, 10, 1 |
| NVDA | 2026-12 | 2026-12-02 | 4, 2, 2 |
| AAPL | 2026-12 | 2026-12-02 | 10, 2, 4 |
| GOOGL | 2026-12 | 2026-12-02 | 7, 4, 9 |

## Against the Recent swing rule

| Stock | Days scored | LSTM | Recent swing | Edge | p-value |
| --- | --- | --- | --- | --- | --- |
| SPY | 16 | 62.5% | 62.5% | +0.0 ± 0.0 points | 1.000 |
| NVDA | 16 | 81.2% | 81.2% | +0.0 ± 0.0 points | 1.000 |
| AAPL | 16 | 43.8% | 56.2% | -12.5 ± 29.4 points | 0.891 |
| GOOGL | 16 | 68.8% | 43.8% | +25.0 ± 27.4 points | 0.109 |
| All four | 64 | 64.1% | 60.9% | +3.1 ± 10.6 points | 0.387 |

## Against logistic regression, on the same days

| Stock | Days | LSTM | Logistic regression | p-value |
| --- | --- | --- | --- | --- |
| SPY | 16 | 62.5% | 62.5% | 1.000 |
| NVDA | 16 | 81.2% | 81.2% | 1.000 |
| AAPL | 16 | 43.8% | 56.2% | 0.891 |
| GOOGL | 16 | 68.8% | 62.5% | 0.500 |
| All four | 64 | 64.1% | 65.6% | 0.773 |

## How much to read into this

Each stock has at most 16 scored days, so each accuracy is uncertain by about ±25 points. The backtest edge over Recent swing was 1.5 to 3.7 points; confirming an edge that size takes roughly 1,400 to 3,800 scored days per stock. The p-values are paired tests, one-sided and not corrected for the four stocks; the ranges are two-sided.
