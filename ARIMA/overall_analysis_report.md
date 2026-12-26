# ARIMA plus overall analysis

## Scope

This run evaluates responder_6 for 39 assets. Development dates end at 1529 and the common retrospective test period is 1530–1698. The test contains 6,274,576 scored rows. The delayed-label regime uses targets through the previous date. The immediate-feedback regime is a separate diagnostic in which earlier same-day targets are revealed before the next forecast.

## Main results

| Regime | Method | Weighted R² | MAE | RMSE |
|---|---|---:|---:|---:|
| Delayed labels | Zero forecast | 0.000000 | 0.534063 | 0.814151 |
| Delayed labels | Adjusted ARIMA | -0.001092 | 0.534170 | 0.814574 |
| Immediate feedback | Previous observed value | 0.804847 | 0.241589 | 0.358642 |
| Immediate feedback | Selected ARIMA | 0.837915 | 0.218479 | 0.326800 |

The delayed-label ARIMA is slightly worse than the zero forecast in the pooled score. 11 of 39 assets have positive delayed-label R². Immediate-feedback performance is not competition-equivalent because it uses information unavailable under the delayed rule.

## Course workflow

The analysis follows the Box–Jenkins workflow. It checks stationarity and distribution, uses ACF and PACF to define low- and higher-order candidates, estimates parameters by Gaussian likelihood, applies Ljung–Box tests at K = 30, 40, 60 and 100, checks one-term AR and MA extensions, and selects orders by rolling-origin development error. Residual tests reject white noise, normality and constant variance across the inspected specifications. The models are therefore useful forecasting approximations rather than complete data-generating models.

## Interpretation

Target dependence is strong under immediate feedback, but the delayed rule removes the same-day information that drives short-horizon persistence. Pure univariate ARIMA also excludes the contemporaneous market features used by the GRU. These results show that information timing and feature availability are central to forecastability.

The test dates were inspected in earlier work, so this is a common retrospective re-evaluation rather than a pristine future holdout. The audit status is passed.
