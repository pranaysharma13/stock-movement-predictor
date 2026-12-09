# LSTM forward test scorecard (move size)

*Up to the close of 2026-12-08; latest outcome: 2026-12-08. Predictions are written before the day they predict; see `lstm_predictions.csv` and its git history.*

Predictions made from 2026-11-06 to 2026-12-08: 76 scored, 4 still waiting.

| Stock | Model trained in | Trained through | Epochs chosen (each seed) |
| --- | --- | --- | --- |
| SPY | 2026-12 | 2026-12-02 | 1, 10, 1 |
| NVDA | 2026-12 | 2026-12-02 | 4, 2, 2 |
| AAPL | 2026-12 | 2026-12-02 | 10, 2, 4 |
| GOOGL | 2026-12 | 2026-12-02 | 7, 4, 9 |

## Against the Recent swing rule

| Stock | Days scored | LSTM | Recent swing | Edge | p-value |
| --- | --- | --- | --- | --- | --- |
| SPY | 19 | 57.9% | 63.2% | -5.3 ± 10.0 points | 1.000 |
| NVDA | 19 | 78.9% | 78.9% | +0.0 ± 0.0 points | 1.000 |
| AAPL | 19 | 42.1% | 57.9% | -15.8 ± 30.1 points | 0.910 |
| GOOGL | 19 | 68.4% | 36.8% | +31.6 ± 25.5 points | 0.035 |
| All four | 76 | 61.8% | 59.2% | +2.6 ± 10.9 points | 0.407 |

## Against logistic regression, on the same days

| Stock | Days | LSTM | Logistic regression | p-value |
| --- | --- | --- | --- | --- |
| SPY | 19 | 57.9% | 63.2% | 1.000 |
| NVDA | 19 | 78.9% | 78.9% | 1.000 |
| AAPL | 19 | 42.1% | 52.6% | 0.855 |
| GOOGL | 19 | 68.4% | 63.2% | 0.500 |
| All four | 76 | 61.8% | 64.5% | 0.828 |

## How much to read into this

Each stock has at most 19 scored days, so each accuracy is uncertain by about ±23 points. The backtest edge over Recent swing was 1.5 to 3.7 points; confirming an edge that size takes roughly 1,400 to 3,800 scored days per stock. The p-values are paired tests, one-sided and not corrected for the four stocks; the ranges are two-sided.
