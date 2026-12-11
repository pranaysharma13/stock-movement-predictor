# LSTM forward test scorecard (move size)

*Up to the close of 2026-12-10; latest outcome: 2026-12-10. Predictions are written before the day they predict; see `lstm_predictions.csv` and its git history.*

Predictions made from 2026-11-06 to 2026-12-10: 84 scored, 4 still waiting.

| Stock | Model trained in | Trained through | Epochs chosen (each seed) |
| --- | --- | --- | --- |
| SPY | 2026-12 | 2026-12-02 | 1, 10, 1 |
| NVDA | 2026-12 | 2026-12-02 | 4, 2, 2 |
| AAPL | 2026-12 | 2026-12-02 | 10, 2, 4 |
| GOOGL | 2026-12 | 2026-12-02 | 7, 4, 9 |

## Against the Recent swing rule

| Stock | Days scored | LSTM | Recent swing | Edge | p-value |
| --- | --- | --- | --- | --- | --- |
| SPY | 21 | 57.1% | 61.9% | -4.8 ± 9.1 points | 1.000 |
| NVDA | 21 | 81.0% | 81.0% | +0.0 ± 0.0 points | 1.000 |
| AAPL | 21 | 42.9% | 57.1% | -14.3 ± 27.3 points | 0.910 |
| GOOGL | 21 | 66.7% | 38.1% | +28.6 ± 23.4 points | 0.035 |
| All four | 84 | 61.9% | 59.5% | +2.4 ± 9.9 points | 0.407 |

## Against logistic regression, on the same days

| Stock | Days | LSTM | Logistic regression | p-value |
| --- | --- | --- | --- | --- |
| SPY | 21 | 57.1% | 61.9% | 1.000 |
| NVDA | 21 | 81.0% | 81.0% | 1.000 |
| AAPL | 21 | 42.9% | 52.4% | 0.855 |
| GOOGL | 21 | 66.7% | 61.9% | 0.500 |
| All four | 84 | 61.9% | 64.3% | 0.828 |

## How much to read into this

Each stock has at most 21 scored days, so each accuracy is uncertain by about ±22 points. The backtest edge over Recent swing was 1.5 to 3.7 points; confirming an edge that size takes roughly 1,400 to 3,800 scored days per stock. The p-values are paired tests, one-sided and not corrected for the four stocks; the ranges are two-sided.
