# LSTM forward test scorecard (move size)

*Up to the close of 2026-12-11; latest outcome: 2026-12-14. Predictions are written before the day they predict; see `lstm_predictions.csv` and its git history.*

Predictions made from 2026-11-06 to 2026-12-11: 92 scored, 0 still waiting.

| Stock | Model trained in | Trained through | Epochs chosen (each seed) |
| --- | --- | --- | --- |
| SPY | 2026-12 | 2026-12-02 | 1, 10, 1 |
| NVDA | 2026-12 | 2026-12-02 | 4, 2, 2 |
| AAPL | 2026-12 | 2026-12-02 | 10, 2, 4 |
| GOOGL | 2026-12 | 2026-12-02 | 7, 4, 9 |

## Against the Recent swing rule

| Stock | Days scored | LSTM | Recent swing | Edge | p-value |
| --- | --- | --- | --- | --- | --- |
| SPY | 23 | 56.5% | 60.9% | -4.3 ± 8.3 points | 1.000 |
| NVDA | 23 | 78.3% | 78.3% | +0.0 ± 0.0 points | 1.000 |
| AAPL | 23 | 43.5% | 52.2% | -8.7 ± 26.7 points | 0.828 |
| GOOGL | 23 | 65.2% | 39.1% | +26.1 ± 21.6 points | 0.035 |
| All four | 92 | 60.9% | 57.6% | +3.3 ± 9.3 points | 0.324 |

## Against logistic regression, on the same days

| Stock | Days | LSTM | Logistic regression | p-value |
| --- | --- | --- | --- | --- |
| SPY | 23 | 56.5% | 60.9% | 1.000 |
| NVDA | 23 | 78.3% | 78.3% | 1.000 |
| AAPL | 23 | 43.5% | 47.8% | 0.746 |
| GOOGL | 23 | 65.2% | 60.9% | 0.500 |
| All four | 92 | 60.9% | 62.0% | 0.726 |

## How much to read into this

Each stock has at most 23 scored days, so each accuracy is uncertain by about ±21 points. The backtest edge over Recent swing was 1.5 to 3.7 points; confirming an edge that size takes roughly 1,400 to 3,800 scored days per stock. The p-values are paired tests, one-sided and not corrected for the four stocks; the ranges are two-sided.
