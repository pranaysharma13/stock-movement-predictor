# LSTM forward test scorecard (move size)

*Up to the close of 2026-11-30; latest outcome: 2026-11-30. Predictions are written before the day they predict; see `lstm_predictions.csv` and its git history.*

Predictions made from 2026-11-06 to 2026-11-30: 60 scored, 4 still waiting.

| Stock | Model trained in | Trained through | Epochs chosen (each seed) |
| --- | --- | --- | --- |
| SPY | 2026-11 | 2026-11-05 | 4, 5, 1 |
| NVDA | 2026-11 | 2026-11-05 | 3, 2, 4 |
| AAPL | 2026-11 | 2026-11-05 | 3, 3, 9 |
| GOOGL | 2026-11 | 2026-11-05 | 1, 4, 13 |

## Against the Recent swing rule

| Stock | Days scored | LSTM | Recent swing | Edge | p-value |
| --- | --- | --- | --- | --- | --- |
| SPY | 15 | 60.0% | 60.0% | +0.0 ± 0.0 points | 1.000 |
| NVDA | 15 | 80.0% | 80.0% | +0.0 ± 0.0 points | 1.000 |
| AAPL | 15 | 46.7% | 60.0% | -13.3 ± 31.3 points | 0.891 |
| GOOGL | 15 | 66.7% | 40.0% | +26.7 ± 29.0 points | 0.109 |
| All four | 60 | 63.3% | 60.0% | +3.3 ± 11.3 points | 0.387 |

## Against logistic regression, on the same days

| Stock | Days | LSTM | Logistic regression | p-value |
| --- | --- | --- | --- | --- |
| SPY | 15 | 60.0% | 60.0% | 1.000 |
| NVDA | 15 | 80.0% | 80.0% | 1.000 |
| AAPL | 15 | 46.7% | 60.0% | 0.891 |
| GOOGL | 15 | 66.7% | 60.0% | 0.500 |
| All four | 60 | 63.3% | 65.0% | 0.773 |

## How much to read into this

Each stock has at most 15 scored days, so each accuracy is uncertain by about ±26 points. The backtest edge over Recent swing was 1.5 to 3.7 points; confirming an edge that size takes roughly 1,400 to 3,800 scored days per stock. The p-values are paired tests, one-sided and not corrected for the four stocks; the ranges are two-sided.
