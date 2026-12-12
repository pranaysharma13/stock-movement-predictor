# LSTM forward test scorecard (move size)

*Up to the close of 2026-12-11; latest outcome: 2026-12-11. Predictions are written before the day they predict; see `lstm_predictions.csv` and its git history.*

Predictions made from 2026-11-06 to 2026-12-11: 88 scored, 4 still waiting.

| Stock | Model trained in | Trained through | Epochs chosen (each seed) |
| --- | --- | --- | --- |
| SPY | 2026-12 | 2026-12-02 | 1, 10, 1 |
| NVDA | 2026-12 | 2026-12-02 | 4, 2, 2 |
| AAPL | 2026-12 | 2026-12-02 | 10, 2, 4 |
| GOOGL | 2026-12 | 2026-12-02 | 7, 4, 9 |

## Against the Recent swing rule

| Stock | Days scored | LSTM | Recent swing | Edge | p-value |
| --- | --- | --- | --- | --- | --- |
| SPY | 22 | 54.5% | 59.1% | -4.5 ± 8.7 points | 1.000 |
| NVDA | 22 | 77.3% | 77.3% | +0.0 ± 0.0 points | 1.000 |
| AAPL | 22 | 40.9% | 54.5% | -13.6 ± 26.1 points | 0.910 |
| GOOGL | 22 | 68.2% | 40.9% | +27.3 ± 22.5 points | 0.035 |
| All four | 88 | 60.2% | 58.0% | +2.3 ± 9.4 points | 0.407 |

## Against logistic regression, on the same days

| Stock | Days | LSTM | Logistic regression | p-value |
| --- | --- | --- | --- | --- |
| SPY | 22 | 54.5% | 59.1% | 1.000 |
| NVDA | 22 | 77.3% | 77.3% | 1.000 |
| AAPL | 22 | 40.9% | 50.0% | 0.855 |
| GOOGL | 22 | 68.2% | 63.6% | 0.500 |
| All four | 88 | 60.2% | 62.5% | 0.828 |

## How much to read into this

Each stock has at most 22 scored days, so each accuracy is uncertain by about ±21 points. The backtest edge over Recent swing was 1.5 to 3.7 points; confirming an edge that size takes roughly 1,400 to 3,800 scored days per stock. The p-values are paired tests, one-sided and not corrected for the four stocks; the ranges are two-sided.
