# STAT8003 Jane Street Intraday Forecasting

This repository contains the group's reproducible ARIMA and GRU experiments for the Jane Street Real-Time Market Data Forecasting competition. The target is `responder_6` for 39 assets.

## Headline ARIMA results

The common retrospective test window is date_id 1530–1698, with 169 dates and 6,274,576 scored rows.

| Information regime | Method | Official weighted R² | MAE | RMSE |
|---|---|---:|---:|---:|
| Delayed labels | Zero forecast | 0.000000 | 0.534063 | 0.814151 |
| Delayed labels | Adjusted ARIMA | −0.001092 | 0.534170 | 0.814574 |
| Immediate feedback assumption | Previous observed value | 0.804847 | 0.241589 | 0.358642 |
| Immediate feedback assumption | Selected ARIMA | 0.837915 | 0.218479 | 0.326800 |

The delayed-label ARIMA does not beat the zero benchmark in the pooled test. Immediate-feedback results are a separate diagnostic and are not competition-equivalent.

## Repository layout

- `ARIMA/` contains the model source, frozen protocol, diagnostics, figures and summary tables.
- `GRU/` contains the group's GRU implementation, leakage audit and reported results.
- `comparison/` contains the common prediction evaluator.
- `data/` explains how to obtain the Kaggle data locally.
- `docs/` records the shared evaluation protocol.
- `predictions/` documents the local prediction-file format.

[Experiment handoff](docs/experiment_handoff.md) links to the detailed tables, report assets, ARIMA forecast downloads and commands for rerunning the analysis.

For a step-by-step rerun from authorised Kaggle inputs, lecturers and automated
agents should follow the [reproduction guide](REPRODUCING.md).

Raw competition inputs, model weights and full prediction files containing observed labels or weights stay outside Git. Publish project outputs without credentials or restricted competition material.

## Getting started

```bash
python -m pip install -r requirements.txt
python ARIMA/src/check_protocol.py
```

See `ARIMA/README.md` and `GRU/README.md` for model-specific commands. Use a feature branch for experimental changes and open a pull request before merging into `main`.
