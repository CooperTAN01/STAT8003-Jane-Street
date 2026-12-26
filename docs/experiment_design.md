# Shared experiment design

- Target: intraday `responder_6`, modelled separately for all 39 assets.
- Development period: date_id 0–1529.
- Common retrospective test period: date_id 1530–1698.
- Primary metric: official weighted zero-mean R². Secondary metrics: unweighted MAE and RMSE.
- Delayed-label regime: a date's target values are unavailable until the following date.
- Immediate-feedback regime: the value at time t is revealed before forecasting time t+1. This is a diagnostic scenario and must not be pooled with the delayed-label results.
- ARIMA uses rolling-origin validation. GRU records its chronological validation and online-update protocol.
- Pooled metrics combine all valid scored rows. Asset-level results and equal-asset summaries are reported separately.
- Before comparing predictions, verify the `(date_id, time_id, symbol_id)` keys, targets and weights. Never silently drop rows through an inner join.
- Any feature advantage must be discussed separately from an architecture advantage.
