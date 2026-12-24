# LSTM forward test scorecard (move size)

*Up to the close of 2026-12-23; latest outcome: 2026-12-22. Predictions are written before the day they predict; see `lstm_predictions.csv` and its git history.*

Predictions made from 2026-11-06 to 2026-12-23: 100 scored, 4 still waiting.

| Stock | Model trained in | Trained through | Epochs chosen (each seed) |
| --- | --- | --- | --- |
| SPY | 2026-12 | 2026-12-02 | 1, 10, 1 |
| NVDA | 2026-12 | 2026-12-02 | 4, 2, 2 |
| AAPL | 2026-12 | 2026-12-02 | 10, 2, 4 |
| GOOGL | 2026-12 | 2026-12-02 | 7, 4, 9 |

## Against the Recent swing rule

| Stock | Days scored | LSTM | Recent swing | Edge | p-value |
| --- | --- | --- | --- | --- | --- |
| SPY | 25 | 56.0% | 64.0% | -8.0 ± 10.6 points | 1.000 |
| NVDA | 25 | 80.0% | 80.0% | +0.0 ± 0.0 points | 1.000 |
| AAPL | 25 | 40.0% | 56.0% | -16.0 ± 26.4 points | 0.927 |
| GOOGL | 25 | 64.0% | 40.0% | +24.0 ± 20.1 points | 0.035 |
| All four | 100 | 60.0% | 60.0% | +0.0 ± 9.2 points | 0.584 |

## Against logistic regression, on the same days

| Stock | Days | LSTM | Logistic regression | p-value |
| --- | --- | --- | --- | --- |
| SPY | 25 | 56.0% | 60.0% | 1.000 |
| NVDA | 25 | 80.0% | 80.0% | 1.000 |
| AAPL | 25 | 40.0% | 52.0% | 0.887 |
| GOOGL | 25 | 64.0% | 60.0% | 0.500 |
| All four | 100 | 60.0% | 63.0% | 0.867 |

## How much to read into this

Each stock has at most 25 scored days, so each accuracy is uncertain by about ±20 points. The backtest edge over Recent swing was 1.5 to 3.7 points; confirming an edge that size takes roughly 1,400 to 3,800 scored days per stock. The p-values are paired tests, one-sided and not corrected for the four stocks; the ranges are two-sided.
