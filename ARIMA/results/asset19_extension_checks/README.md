# Asset-19 extension checks

This folder supplements, and does not replace, the published
`results/diagnostics/asset19_all_candidate_*` tables. It contains three
additional asset-19 fits on the same 60-date development window
(date_id 1470–1529), with 56,144 observed values and 1,936 missing positions.
No date from 1530 onward was used.

## Files

- `asset19_extension_diagnostics.csv`: fit criteria, roots, residual diagnostics and Ljung–Box results for ARMA(2,2), MA(21) and MA(27).
- `asset19_extension_parameters.csv`: all coefficient estimates, standard errors and p-values for the three new fits.
- `asset19_extension_comparisons.csv`: four base-to-extension comparisons.
- `asset19_extension_fits.json`: full fit records, including attempt details.
- `asset19_extension_run_metadata.json`: input hash, environment and baseline checks.

## Result summary

| Base → extended | Added term | Estimate (SE) | p-value | ΔAIC | ΔBIC | Ljung–Box p at K = 30/40/60/100 |
|---|---|---:|---:|---:|---:|---|
| ARMA(2,1) → ARMA(2,2) | ma.L2 | 0.275363 (0.002541) | <0.001 | −235.35 | −226.38 | all <0.001 |
| ARMA(1,2) → ARMA(2,2) | ar.L2 | −0.883517 (0.004957) | <0.001 | −235.30 | −226.33 | all <0.001 |
| MA(20) → MA(21) | ma.L21 | −0.012766 (0.002548) | <0.001 | −6.98 | +1.99 | all <0.001 |
| MA(26) → MA(27) | ma.L27 | −0.016831 (0.002748) | <0.001 | −13.70 | −4.73 | all <0.001 |

All three extended fits converged (`status = ok`). The ARMA(2,2) fit is
stationary and invertible: its smallest AR and MA root moduli are 1.0639 and
1.0878. Because ARMA(2,2) has multiple local optima, the reported solution is
the highest-likelihood converged one found in a deterministic multi-start
search; the final start vector is recorded in the JSON metadata. All extended
fits still reject the Ljung–Box tests at all four lag lengths, so none is an
adequate white-noise model.

The added MA(27) term lowers AIC to 6,735.51, which is below the original
ten-model minimum of 6,747.78; BIC remains lowest for MA(20). Since MA(27)
still rejects all four Ljung–Box tests, neither information-criterion ranking
makes it an adequate model or changes the frozen forecasting choices.
MA(27) is not the lowest-AIC fit overall: the diagnostic ARMA(1,25) extension
reported in main-text Table 5 has AIC 6,726.33.

The two published-fit baseline checks (ARMA(1,1) and MA(20)) reproduce their
stored coefficients, AIC and Ljung–Box Q values to numerical tolerance; see
`asset19_extension_run_metadata.json`.

## Supplementary ARMA(2,2) multi-start audit

`asset19_arma22_multistart_audit.csv` was added after the report review. It
re-runs the Gaussian ARMA(2,2) likelihood on the same sealed asset-19 window
(dates 1470-1529; 56,144 observed values on the 58,080-position grid). No test
data were read. The settings match the extension runner: constant mean, d = 0,
stationarity and invertibility enforced, `concentrate_scale=False`, OPG
covariance and a maximum of 200 iterations.

The audit records 25 starts: the saved winning start, the statsmodels default,
the nested ARMA(1,1), ARMA(2,1) and ARMA(1,2) starts, and 20 starts generated
with Python `random.Random(20261227)` inside the stationary/invertible
coefficient region. All 25 attempts are reported. Twenty-one converged; four
ended with `LinAlgError: Schur decomposition solver error` and are labelled
`status=error` rather than treated as fits.

The saved start reproduces the published selected solution (largest absolute
parameter difference 4.44e-16), with log-likelihood -5800.607908863499. The
next-best converged start has log-likelihood -5919.0360027611405, a gap of
118.4280938976417. This supports the selection among the searched starts; it
is not a proof that the likelihood has no higher local or global optimum.
The primary fit files above remain unchanged.
