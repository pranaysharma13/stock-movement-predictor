# LSTM forward test scorecard (move size)

*Up to the close of 2026-12-16; latest outcome: 2026-12-17. Predictions are written before the day they predict; see `lstm_predictions.csv` and its git history.*

Predictions made from 2026-11-06 to 2026-12-16: 96 scored, 0 still waiting.

| Stock | Model trained in | Trained through | Epochs chosen (each seed) |
| --- | --- | --- | --- |
| SPY | 2026-12 | 2026-12-02 | 1, 10, 1 |
| NVDA | 2026-12 | 2026-12-02 | 4, 2, 2 |
| AAPL | 2026-12 | 2026-12-02 | 10, 2, 4 |
| GOOGL | 2026-12 | 2026-12-02 | 7, 4, 9 |

## Against the Recent swing rule

| Stock | Days scored | LSTM | Recent swing | Edge | p-value |
| --- | --- | --- | --- | --- | --- |
| SPY | 24 | 58.3% | 62.5% | -4.2 ± 8.0 points | 1.000 |
| NVDA | 24 | 79.2% | 79.2% | +0.0 ± 0.0 points | 1.000 |
| AAPL | 24 | 41.7% | 54.2% | -12.5 ± 26.6 points | 0.887 |
| GOOGL | 24 | 66.7% | 41.7% | +25.0 ± 20.8 points | 0.035 |
| All four | 96 | 61.5% | 59.4% | +2.1 ± 9.1 points | 0.412 |

## Against logistic regression, on the same days

| Stock | Days | LSTM | Logistic regression | p-value |
| --- | --- | --- | --- | --- |
| SPY | 24 | 58.3% | 62.5% | 1.000 |
| NVDA | 24 | 79.2% | 79.2% | 1.000 |
| AAPL | 24 | 41.7% | 50.0% | 0.828 |
| GOOGL | 24 | 66.7% | 62.5% | 0.500 |
| All four | 96 | 61.5% | 63.5% | 0.806 |

## How much to read into this

Each stock has at most 24 scored days, so each accuracy is uncertain by about ±20 points. The backtest edge over Recent swing was 1.5 to 3.7 points; confirming an edge that size takes roughly 1,400 to 3,800 scored days per stock. The p-values are paired tests, one-sided and not corrected for the four stocks; the ranges are two-sided.
