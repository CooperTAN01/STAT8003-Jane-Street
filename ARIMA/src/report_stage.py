"""Generate concise English reports from a completed ARIMA run."""
from pathlib import Path
import json
import pandas as pd

def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))

def reports(folder, root=None):
    folder = Path(folder)
    final = folder / "results" / "final"
    tune = folder / "results" / "tune"
    diagnostics = folder / "results" / "diagnostics"
    scores = pd.read_csv(final / "aggregate_metrics.csv").set_index("method")
    selected = pd.read_csv(tune / "selected_models.csv")
    diag = pd.read_csv(diagnostics / "diagnostics.csv")
    audit = load_json(folder / "audit_results.json")
    delayed = scores.loc["Delayed_Adjusted"]
    immediate = scores.loc["Immediate_Selected"]
    positive = int((pd.read_csv(final / "per_asset_metrics.csv").query("method == 'Delayed_Adjusted'").weighted_R2 > 0).sum())
    report = f"""# ARIMA plus overall analysis

## Scope

This run evaluates responder_6 for 39 assets. Development dates end at 1529 and the common retrospective test period is 1530–1698. The test contains {int(delayed.n):,} scored rows. The delayed-label regime uses targets through the previous date. The immediate-feedback regime is a separate diagnostic in which earlier same-day targets are revealed before the next forecast.

## Main results

| Regime | Method | Weighted R² | MAE | RMSE |
|---|---|---:|---:|---:|
| Delayed labels | Zero forecast | 0.000000 | 0.534063 | 0.814151 |
| Delayed labels | Adjusted ARIMA | {delayed.weighted_R2:.6f} | {delayed.MAE:.6f} | {delayed.RMSE:.6f} |
| Immediate feedback | Previous observed value | 0.804847 | 0.241589 | 0.358642 |
| Immediate feedback | Selected ARIMA | {immediate.weighted_R2:.6f} | {immediate.MAE:.6f} | {immediate.RMSE:.6f} |

The delayed-label ARIMA is slightly worse than the zero forecast in the pooled score. {positive} of 39 assets have positive delayed-label R². Immediate-feedback performance is not competition-equivalent because it uses information unavailable under the delayed rule.

## Course workflow

The analysis follows the Box–Jenkins workflow. It checks stationarity and distribution, uses ACF and PACF to define low- and higher-order candidates, estimates parameters by Gaussian likelihood, applies Ljung–Box tests at K = 30, 40, 60 and 100, checks one-term AR and MA extensions, and selects orders by rolling-origin development error. Residual tests reject white noise, normality and constant variance across the inspected specifications. The models are therefore useful forecasting approximations rather than complete data-generating models.

## Interpretation

Target dependence is strong under immediate feedback, but the delayed rule removes the same-day information that drives short-horizon persistence. Pure univariate ARIMA also excludes the contemporaneous market features used by the GRU. These results show that information timing and feature availability are central to forecastability.

The test dates were inspected in earlier work, so this is a common retrospective re-evaluation rather than a pristine future holdout. The audit status is {audit.get("status", "recorded")}.
"""
    process = f"""# ARIMA plus experimental process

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
"""
    (folder / "overall_analysis_report.md").write_text(report, encoding="utf-8")
    (folder / "experimental_process_report.md").write_text(process, encoding="utf-8")
    (folder / "report_manifest.json").write_text(json.dumps({"reports": ["overall_analysis_report.md", "experimental_process_report.md"]}, indent=2), encoding="utf-8")
