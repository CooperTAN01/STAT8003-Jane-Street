# ARIMA experiment

This directory contains the latest ARIMA experiment snapshot, source code, frozen settings, diagnostics, figures and summary tables.

## Reproduce the experiment

Use Python 3.11 and install the root dependencies.

```bash
python -m pip install -r requirements.txt
python ARIMA/src/check_protocol.py
python ARIMA/run.py --workers 4
```

The run wrapper expects the Kaggle data under `raw_data/train.parquet/partition_id=6/part-0.parquet` through `partition_id=9/part-0.parquet`. Pass `--root` with the parent directory when the data are stored elsewhere.

The pipeline screens windows, performs rolling-origin order selection, freezes the protocol, runs diagnostics, produces the common test forecasts, audits the outputs and writes reports. A fresh run creates an ignored directory under `ARIMA/runs/`. A new optimisation can differ slightly from the frozen snapshot because the original run reused equivalent low-order fits.

## Main artifacts

- `results/final/aggregate_metrics.csv` contains pooled test metrics.
- `results/final/per_asset_metrics.csv` contains asset-level metrics.
- `results/tune/selected_models.csv` contains the selected order for each asset and regime.
- `results/diagnostics/parameters.csv` contains parameter estimates and inference.
- `results/diagnostics/diagnostics.csv` contains stationarity and residual checks.
- `figures/` contains representative diagnostic and comparison figures.

- [Asset 19 candidate diagnostics](results/diagnostics/asset19_all_candidate_diagnostics.md) covers all ten dynamic candidates in the course case and links to the full test and parameter tables.
- [All-asset candidate diagnostics](results/diagnostics/all_asset_candidate_diagnostics.md) contains the fitted-model and parameter tables for all ten dynamic candidates for each of the 39 assets.
