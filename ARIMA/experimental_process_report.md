# ARIMA plus experimental process

## Data and split

The target is intraday responder_6 for 39 assets. Development uses date_id 0–1529 and the common test uses 1530–1698. Missing asset-days retain their 968-position grid and the state is propagated across gaps without inserting artificial targets.

## Selection

Window screening compares 10, 20 and 60 dates with and without a constant. Six rolling origins, each followed by five validation dates, provide 30 development dates for order selection. Candidates are Mean, AR(1), AR(2), MA(1), ARMA(1,1), ARMA(2,1), ARMA(1,2), MA(19), MA(20), MA(25) and MA(26). A model needs at least five successful fits out of six. Within 0.05% of the minimum weighted squared error, the lower-order model is preferred.

## Estimation and state updating

Low-order models use statsmodels Gaussian maximum likelihood. Higher-order models use a profiled Gaussian likelihood checked against a Kalman likelihood. Parameters are re-estimated every five dates. The filtered state is updated whenever released observations become available. The delayed regime never reads current-date targets. The immediate regime updates after each revealed target.

## Diagnostics

The diagnostic tables contain parameter estimates, standard errors, p-values, AIC, AICc, BIC, roots, Ljung–Box results, Jarque–Bera tests, ARCH tests and over-parameterised extensions. The course case withholds the final ten observations of asset 19 at time 957 and forecasts them from a fixed origin.

## Reproducibility

Run src/check_protocol.py for the synthetic causal checks. Run src/run_experiment.py through screen, tune, freeze, diagnostics, final, audit and reports for a full experiment. The complete point-prediction Parquet files are intentionally kept out of this public repository.
