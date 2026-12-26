# Lecturer's Gated-Hybrid Example

The lecturer provided a walk-forward mixture-of-experts example using ARIMA
and LSTM experts with a PyTorch gating network. The reply says the LSTM can be
replaced by a GRU or Transformer. This document preserves the method and its
implications for the STAT8003 project without duplicating the long code sample.

## Lecturer's proposed design

- In each rolling window, generate expert forecasts, train a gate from
  historical expert forecasts and regime features, then predict the next
  observation.
- The example uses ARIMA(1,0,1) and an LSTM. It refits every 10 steps, uses a
  200-observation training window, and predicts from 15-step sequences.
- Its three gate features are a short/long volatility ratio (5-step versus
  20-step rolling standard deviations), absolute 5-step momentum, and the
  10-step difference in trailing absolute expert errors.
- It shifts regime features by one observation, fits `StandardScaler` on the
  gate-training slice, and uses a two-output softmax for ARIMA/LSTM weights.
  The forecast is their weighted sum.
- The gate loss is MSE minus `0.01 * entropy`, intended to discourage
  degenerate weights. The sample evaluates a synthetic calm/high-volatility
  series using RMSE and an annualized sign-strategy Sharpe ratio.
- For production, the reply recommends nested expanding-window OOF forecasts
  (or purged folds) for the neural expert before training the gate. It also
  says the recurrent expert is modular and can be replaced by a GRU.

The suggested parameters and synthetic trading metrics are illustrative, not
requirements or performance evidence for Jane Street.

## Important audit before adapting the sample

The prose describes OOF generation for both experts, but the supplied code does
not fully implement that claim:

1. The LSTM is trained on `X_seq, y_seq`, then `lstm_in_preds` are computed on
   those same sequences. Those predictions are in-sample, not OOF, so the gate
   sees an unrealistically favorable LSTM error profile. The reply's later
   production note correctly recommends nested expanding-window OOF forecasts.
2. `build_regime_features` applies `shift(1).bfill()`. Backfilling early
   missing rolling features can use later observations. For a strict backtest,
   discard rows until features are available or use a documented past-only
   initialization.
3. `lstm_oos` starts as zeros. Early gate predictions use placeholder values
   in trailing LSTM-error features before real OOS LSTM forecasts exist.
   Require a genuine forecast/error warm-up before using these features.
4. `arima_oos` is carried forward between periodic ARIMA refits. This is a
   stale forecast in the intervening steps, not a freshly updated one-step
   ARIMA forecast; choose and describe that protocol deliberately.
5. The example is a univariate returns series scored with RMSE and Sharpe.
   Jane Street is a 39-symbol intraday panel with `responder_6`, sample weights,
   and a weighted zero-baseline R2 objective. The sample is not a drop-in
   implementation or a directly comparable evaluation.
6. Entropy regularization discourages concentrated weights, but can also force
   an overly balanced mixture. Select its strength using development-only
   validation, not the final evaluation window.

## Translation to this project

- Use the existing GRU as the neural expert; a new LSTM implementation is not
  needed. The lecturer explicitly says the recurrent expert can be replaced
  with a GRU without changing the gating architecture.
- First finish the GRU-alone and ARIMA-alone results. Then generate
  strictly-past-only OOF forecasts for both experts within each outer training
  window.
- Align expert forecasts, responder labels, weights, and
  `(date_id, time_id, symbol_id)` keys exactly. A gate-training row may use
  trailing expert errors only after the corresponding responder labels would
  have become available.
- Build regime features only from information observable before that row's
  prediction. Fit feature scaling only on gate-training data.
- Compare ARIMA, GRU, a fixed blend, and the gated blend on the same outer
  walk-forward dates and weighted metrics. Keep the gate only if it improves
  leakage-safe out-of-sample results.

## Attribution

Testing a fixed blend before learned gating is our cautious experiment order,
not a quotation or explicit requirement from the lecturer. It is compatible
with the lecturer's example and avoids adding a complex gate before verifying
that the experts provide complementary OOF forecasts.
