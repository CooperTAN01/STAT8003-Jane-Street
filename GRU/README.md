# Kaggle Jane Street Real-Time Market Data Forecasting

Solution for the [Jane Street 2024 Kaggle competition](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/overview).

A detailed description can be found in [`solution.md`](solution.md) and in [Kaggle discussion](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/discussion/556542).

## Requirements

- ~100GB RAM
- 12GB GPU RAM

## Usage

1. Install requirements from [`pyproject.toml`](pyproject.toml).
2. Download the dataset from [Kaggle](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/data).
3. Set paths and other config variables in [`janestreet/config.py`](janestreet/config.py),
   or set `JANESTREET_DATA_ROOT` (the folder containing `train.parquet`) and
   `JANESTREET_MODELS_ROOT` (a writable output folder). For example on the Farm:
   `JANESTREET_DATA_ROOT=$HOME/jane-street/data JANESTREET_MODELS_ROOT=$HOME/jane-street/models`.

### Scripts

- [`run_cv.py`](scripts/python/run_cv.py) - Estimate model on cross-validation.
- `python scripts/python/run_cv.py --preflight` - Check paths, parquet schema,
  CUDA availability, date range and the planned split without loading the
  feature matrix. It reads only `date_id` and parquet metadata.
- `python scripts/python/run_cv.py --smoke --run-tag smoke01` - One seed, one
  fold, one epoch on the latest 40 dates. It loads only a bounded date slice
  with historical lookback, so it is a plumbing test rather than a performance
  result. Smoke defaults to `--checkpoint-every 1`.
- `--validation-only --run-tag candidate_name` - Train one seed on fold 0 and
  report only the 1299-1498 validation result. No 1530-1698 evaluation is
  requested. Use this for iteration decisions.
- `python scripts/python/run_cv.py --part2` - Train one GRU seed on fold 0, update
  on the warm-up dates, then export keyed predictions and aggregate/per-asset
  metrics. With `--start 700`, training covers 700-1298, early-stopping
  validation covers 1299-1498, and the model updates on 1299-1529 labels. The
  defaults `--evaluation-start 1530 --evaluation-end 1698` match the teammate's
  169-date shared comparison. Pass `--evaluation-start`/`--evaluation-end` only
  for a different declared experiment.
- [`run_full_2.py`](scripts/python/run_full_2.py) and [`run_full_3.py`](scripts/python/run_full_3.py) - Train the two final model architectures, with three seeds each. Select epoch counts using chronological cross-validation first.
- [`run_ensemble.py`](scripts/python/run_ensemble.py) - Evaluate ensemble of models on CV.
- [`run_test_gap.py`](scripts/python/run_test_gap.py) - Test model on a sample of the last 200 dates with a gap of 200 dates.

#### Additional scripts

- [`monitor_kaggle.py`](scripts/python/monitor_kaggle.py) - Monitor kaggle submissions and send notifications when completed.
- [`update_kaggle.py`](scripts/python/update_kaggle.py) - Push code and models to Kaggle datasets to be used in submission.

## Resumable CV training and report metrics

The training API supports resumable checkpoints and structured CV metrics through
`PipelineCV.fit(..., resume=..., metrics_logger=..., run_identity=..., seed=...)`.
Create a `TrainingMetricsLogger` with a unique run directory and stable run
identity before calling it. Reuse that same directory and identity only when
resuming. A mismatched configuration or data identity is rejected rather than
silently loading the wrong checkpoint.

```python
from pathlib import Path
from janestreet.training_artifacts import TrainingMetricsLogger

run_identity = {
    "model_name": model_name,
    "seed": seed,
    "configuration": params_nn,
    "data": {"row_count": df.height, "date_start": int(date_start), "date_end": int(date_end)},
}
logger = TrainingMetricsLogger(
    Path(PATH_MODELS) / "training_runs" / model_name,
    {"identity": run_identity},
    resume=resume,
)
scores = cv.fit(
    df,
    verbose=True,
    resume=resume,
    metrics_logger=logger,
    run_identity=run_identity,
    seed=seed,
)
```

Each run directory contains:

- `checkpoints/foldN_latest.pt`: latest resumable training state, saved initially,
  every configured interval (default five completed epochs), and at fold
  completion.
- `bestmodel_foldN.pt`: weights from the best validation epoch for that fold.
- `foldN/model_<run>.joblib` and `foldN/preprocessor_<run>.joblib`: the fitted
  best-state pipeline used when a completed fold is resumed or evaluated.
  These are now run-local so candidates cannot overwrite one another.
- `epochs.csv`: one record per completed epoch, with total and component training
  losses, train R², aggregate validation loss/R², learning rate, elapsed time,
  best epoch/score, and fold date ranges.
- `validation.csv`: a record for each validation date in every epoch and final CV
  evaluation. The `stage` and `protocol` columns distinguish epoch validation
  (predict a date, then adapt on that date) from final CV scoring (adapt on the
  preceding date, then predict).
- `folds.csv`: final fold scores and date ranges.
- `run.json`: run configuration, data identity, and environment metadata.
- `cv_state.json`: completed-fold state used to skip finished folds on resume.

For Part 2 the run directory also contains `predictions.csv`,
`predictions.parquet`, `metrics.csv` (aggregate and per-asset), and
`per_date_metrics.csv` (one row per 1530-1698 date). The per-date file is
written for report diagnostics; selection must still use the development
validation period only.

Before a long run, from the allocated GPU compute node, verify the hostname and
`nvidia-smi`, confirm the configured data/model paths and chronological date
split, and check free space with `df -h`. The CV entry point supports these
stages:

```bash
export JANESTREET_DATA_ROOT="$HOME/jane-street/data"
export JANESTREET_MODELS_ROOT="$HOME/jane-street/models"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

python -u scripts/python/run_cv.py --preflight --part2
python -u scripts/python/run_cv.py --smoke --run-tag smoke01 2>&1 | tee "$HOME/jane-street/logs/smoke01.log"

# Optional development-only iteration; never use the outer test for this choice.
python -u scripts/python/run_cv.py --validation-only --run-tag cand01 2>&1 | tee "$HOME/jane-street/logs/cand01.log"

# Final aligned run. A new candidate needs a fresh tag.
python -u scripts/python/run_cv.py --part2 --run-tag baseline01 2>&1 | tee "$HOME/jane-street/logs/baseline01.log"
python -u scripts/python/run_cv.py --part2 --run-tag baseline01 --resume 2>&1 | tee -a "$HOME/jane-street/logs/baseline01.log"
```

`--epochs` caps the maximum epoch count, `--checkpoint-every` changes the
resumable checkpoint interval, `--seed` selects a seed for a single-seed mode,
and `--run-tag` keeps iterations in separate directories. All of these values
enter the run identity, so resume with the same flags. The smoke run is only
for plumbing: verify its `bestmodel_fold0.pt`, latest checkpoint, epoch rows,
per-date validation rows and fold state. Checkpointing protects only completed
epochs; by default an interruption may require repeating up to four epochs plus
the in-progress epoch. At the observed two minutes per full epoch, that is at
most about ten minutes of repeated work before resuming. Keep the
human-readable terminal log separately (for example, with `tee`) and ensure
the GPU allocation lasts long enough to reach a checkpoint.

The Part 2 route trains seed 0 on fold 0 and updates from each preceding
available date. It writes `predictions.csv` keyed by
`(date_id, time_id, symbol_id)` with `weight`, `y_true`, `y_pred`, and a
validity flag, a six-column `predictions.parquet` suitable for the teammate's
`comparison/evaluation.py`, `metrics.csv`, and `per_date_metrics.csv` under the
run's `training_runs` directory.
Metrics follow the team convention: weighted R² uses `sum(w*y_true^2)` as its
denominator, while MAE and RMSE are unweighted. Weighted MAE/RMSE are included
only as separate diagnostics and are not the values in the ARIMA report. The
helper verifies that every evaluation row was written and that all 39 assets
appear.

Current limitation: the three-seed launcher expects a `run.json` for each seed
when `--resume` is set. If an interruption occurs before a later seed's run
directory is created, the resume command will stop at that seed instead of
starting it fresh. Do not rely on cross-seed resume after a partial initial
launch; run each seed as a separately initialized run or preserve the seed
directories and request a per-seed resume flow before relying on unattended
recovery.
