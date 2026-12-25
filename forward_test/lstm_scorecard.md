# LSTM forward test scorecard (move size)

*Up to the close of 2026-12-24; latest outcome: 2026-12-24. Predictions are written before the day they predict; see `lstm_predictions.csv` and its git history.*

Predictions made from 2026-11-06 to 2026-12-24: 104 scored, 4 still waiting.

| Stock | Model trained in | Trained through | Epochs chosen (each seed) |
| --- | --- | --- | --- |
| SPY | 2026-12 | 2026-12-02 | 1, 10, 1 |
| NVDA | 2026-12 | 2026-12-02 | 4, 2, 2 |
| AAPL | 2026-12 | 2026-12-02 | 10, 2, 4 |
| GOOGL | 2026-12 | 2026-12-02 | 7, 4, 9 |

## Against the Recent swing rule

| Stock | Days scored | LSTM | Recent swing | Edge | p-value |
| --- | --- | --- | --- | --- | --- |
| SPY | 26 | 53.8% | 65.4% | -11.5 ± 12.3 points | 1.000 |
| NVDA | 26 | 76.9% | 76.9% | +0.0 ± 0.0 points | 1.000 |
| AAPL | 26 | 38.5% | 53.8% | -15.4 ± 25.4 points | 0.927 |
| GOOGL | 26 | 61.5% | 38.5% | +23.1 ± 19.4 points | 0.035 |
| All four | 104 | 57.7% | 58.7% | -1.0 ± 9.0 points | 0.661 |

## Against logistic regression, on the same days

| Stock | Days | LSTM | Logistic regression | p-value |
| --- | --- | --- | --- | --- |
| SPY | 26 | 53.8% | 61.5% | 1.000 |
| NVDA | 26 | 76.9% | 76.9% | 1.000 |
| AAPL | 26 | 38.5% | 50.0% | 0.887 |
| GOOGL | 26 | 61.5% | 57.7% | 0.500 |
| All four | 104 | 57.7% | 61.5% | 0.910 |

## How much to read into this

Each stock has at most 26 scored days, so each accuracy is uncertain by about ±20 points. The backtest edge over Recent swing was 1.5 to 3.7 points; confirming an edge that size takes roughly 1,400 to 3,800 scored days per stock. The p-values are paired tests, one-sided and not corrected for the four stocks; the ranges are two-sided.
