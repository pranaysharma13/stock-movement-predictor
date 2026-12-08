# LSTM forward test scorecard (move size)

*Up to the close of 2026-12-07; latest outcome: 2026-12-07. Predictions are written before the day they predict; see `lstm_predictions.csv` and its git history.*

Predictions made from 2026-11-06 to 2026-12-07: 72 scored, 4 still waiting.

| Stock | Model trained in | Trained through | Epochs chosen (each seed) |
| --- | --- | --- | --- |
| SPY | 2026-12 | 2026-12-02 | 1, 10, 1 |
| NVDA | 2026-12 | 2026-12-02 | 4, 2, 2 |
| AAPL | 2026-12 | 2026-12-02 | 10, 2, 4 |
| GOOGL | 2026-12 | 2026-12-02 | 7, 4, 9 |

## Against the Recent swing rule

| Stock | Days scored | LSTM | Recent swing | Edge | p-value |
| --- | --- | --- | --- | --- | --- |
| SPY | 18 | 61.1% | 66.7% | -5.6 ± 10.6 points | 1.000 |
| NVDA | 18 | 83.3% | 83.3% | +0.0 ± 0.0 points | 1.000 |
| AAPL | 18 | 44.4% | 55.6% | -11.1 ± 30.4 points | 0.855 |
| GOOGL | 18 | 66.7% | 38.9% | +27.8 ± 25.8 points | 0.062 |
| All four | 72 | 63.9% | 61.1% | +2.8 ± 10.9 points | 0.402 |

## Against logistic regression, on the same days

| Stock | Days | LSTM | Logistic regression | p-value |
| --- | --- | --- | --- | --- |
| SPY | 18 | 61.1% | 66.7% | 1.000 |
| NVDA | 18 | 83.3% | 83.3% | 1.000 |
| AAPL | 18 | 44.4% | 55.6% | 0.855 |
| GOOGL | 18 | 66.7% | 61.1% | 0.500 |
| All four | 72 | 63.9% | 66.7% | 0.828 |

## How much to read into this

Each stock has at most 18 scored days, so each accuracy is uncertain by about ±24 points. The backtest edge over Recent swing was 1.5 to 3.7 points; confirming an edge that size takes roughly 1,400 to 3,800 scored days per stock. The p-values are paired tests, one-sided and not corrected for the four stocks; the ranges are two-sided.
