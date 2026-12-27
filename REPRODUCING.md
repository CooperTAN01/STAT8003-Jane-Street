# Reproduction guide for lecturers and automated agents

This is the entry point for a human or an AI agent asked to inspect or rerun the
STAT8003 Jane Street analysis. The repository contains the analysis code and
compact, auditable result files. It deliberately does **not** contain the raw
Kaggle data, trained checkpoints, or full row-level prediction files.

The expected headline results are in the root [README](README.md). The detailed
protocol and result links are in [the experiment handoff](docs/experiment_handoff.md).
This guide explains how to reproduce them from authorised Kaggle inputs.

## Scope and guardrails

- Run **ARIMA** and **GRU** in separate Python environments. The root
  [requirements.txt](requirements.txt) pins NumPy 2.x, whereas
  [GRU/pyproject.toml](GRU/pyproject.toml) pins NumPy 1.26.4 and PyTorch 2.4.0.
- Use Python 3.11. It is the version specified for ARIMA in
  [ARIMA/README.md](ARIMA/README.md) and satisfies GRU's `>=3.10` requirement.
- Do not modify tracked files under `ARIMA/results/` or `GRU/learning/` when
  rerunning. Fresh ARIMA outputs go under the ignored `ARIMA/runs/` directory;
  GRU outputs go under a writable `JANESTREET_MODELS_ROOT`.
- Never commit Kaggle data, credentials, trained weights, checkpoints, or large
  prediction files. They are excluded by `.gitignore` and/or Kaggle's terms.
- Keep the two information regimes separate. Delayed-label and
  immediate-feedback ARIMA numbers are not interchangeable. GRU is a
  delayed-label comparison.
- The common outer window is `date_id` **1530-1698** (169 dates). It was already
  inspected in earlier work, so this is a retrospective re-evaluation, not a new
  causal holdout. Do not use it for hyperparameter selection.
- The smoke and validation-only GRU modes are plumbing/development gates, not
  reportable final results.

The reference results in the root README were published at commit
`e80017c91a61bf53e3ad6fa87aec3ac25bd12c44` (2026-12-27). Later commits are
documentation updates unless the repository history says otherwise.

## 1. Get the code

```bash
git clone https://github.com/CooperTAN01/STAT8003-Jane-Street.git
cd STAT8003-Jane-Street
git switch main
git pull --ff-only
git status --short
git rev-parse HEAD
```

Start from a clean working tree. Use `git switch -c rerun/<name>` if you will
modify code. The examples below assume a POSIX shell running from the repository
root. In Windows PowerShell, activate a virtual environment with
`.venv-arima\Scripts\Activate.ps1` or `.venv-gru\Scripts\Activate.ps1`, and set
environment variables with `$env:NAME = 'value'` instead of `export`.

## 2. Supply authorised Kaggle data

There is no public data substitute in this repository. Join the
[Jane Street competition](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/data),
accept its rules, and download the data under your own Kaggle account. One
command-line option is:

```bash
python -m pip install kaggle
mkdir -p "$HOME/jane-street-rerun/download"
kaggle competitions download \
  -c jane-street-real-time-market-data-forecasting \
  -p "$HOME/jane-street-rerun/download"
# Unpack the downloaded archive if necessary. Keep the Kaggle token private.
```

Set `KAGGLE_DATA` to the directory you extracted that contains the
`train.parquet` **directory**. The expected layout is:

```text
<KAGGLE_DATA>/train.parquet/partition_id=0/part-0.parquet
...
<KAGGLE_DATA>/train.parquet/partition_id=9/part-0.parquet
```

```bash
export KAGGLE_DATA=/absolute/path/to/authorised/data
export RERUN_ROOT="$HOME/jane-street-rerun"
test -d "$KAGGLE_DATA/train.parquet/partition_id=0"
```

GRU needs the full `train.parquet` tree from `date_id` 700 onward. The core
ARIMA pipeline only reads partitions 6-9. Neither pipeline needs the competition
test data or internet access during training.

## 3. Rerun ARIMA

### 3.1 Install the ARIMA environment

From the repository root:

```bash
python3.11 -m venv .venv-arima
source .venv-arima/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -c "import numpy, pandas, scipy, statsmodels, duckdb, matplotlib; print('ARIMA environment ready')"
```

Do not install [GRU/pyproject.toml](GRU/pyproject.toml) into this environment.

### 3.2 Check the causal protocol first

```bash
python ARIMA/src/check_protocol.py
```

Expected output:

```text
PASS delayed future-label invariance; causal immediate priors; missing whole day; equal first-step predictions; official zero baseline.
```

### 3.3 Prepare the data root and run

The runner expects this tree, where `ARIMA_ROOT` can be inside the clone or
elsewhere:

```text
<ARIMA_ROOT>/raw_data/train.parquet/partition_id=6/part-0.parquet
<ARIMA_ROOT>/raw_data/train.parquet/partition_id=7/part-0.parquet
<ARIMA_ROOT>/raw_data/train.parquet/partition_id=8/part-0.parquet
<ARIMA_ROOT>/raw_data/train.parquet/partition_id=9/part-0.parquet
```

Link the authorised data instead of copying it:

```bash
export ARIMA_ROOT="$RERUN_ROOT/arima-root"
mkdir -p "$ARIMA_ROOT/raw_data"
ln -s "$KAGGLE_DATA/train.parquet" "$ARIMA_ROOT/raw_data/train.parquet"
```

On Windows, a directory junction is a copy-free alternative:

```powershell
$arimaRoot = "$HOME\jane-street-rerun\arima-root"
New-Item -ItemType Directory -Force "$arimaRoot\raw_data" | Out-Null
New-Item -ItemType Junction -Path "$arimaRoot\raw_data\train.parquet" `
  -Target "<absolute-path-to-authorized-train.parquet>"
```

Run the full pipeline from the repository root:

```bash
python ARIMA/run.py --root "$ARIMA_ROOT" --workers 4
```

`--workers` controls parallel CPU fits; reduce it if memory is tight and
increase it on a larger machine. The wrapper prints a timestamped directory
name and copies the source into the ignored `ARIMA/runs/<timestamp>/` tree. It
runs these stages in order: `screen`, `tune`, `freeze`, `diagnostics`, `final`,
`audit`, `reports`. The tracked `ARIMA/results/` snapshot is not overwritten.

For a quick check that only rebuilds reports from the checked-in snapshot
(no raw data and no refitting), use:

```bash
python ARIMA/run.py --reports-only
```

### 3.4 Validate the ARIMA run

Use the timestamp path printed by the wrapper for `RUN`. Confirm that
`$RUN/audit_results.json` reports `"status": "passed"` and
`"final_rows": 6274576`. Inspect `$RUN/results/final/aggregate_metrics.csv`:
it should contain 10 comparator rows. The published reference values are:

| Method | Weighted R2 | MAE | RMSE |
| --- | ---: | ---: | ---: |
| Delayed_Adjusted | -0.001091693 | 0.534169541 | 0.814574028 |
| Immediate_Selected | 0.837915107 | 0.218479067 | 0.326799559 |

A fresh ARIMA run can differ slightly from the frozen snapshot because the
original run reused equivalent low-order fits and optimisation tolerances vary.
[ARIMA/README.md](ARIMA/README.md) documents this. Compare method names, row
counts, and the reported ordering; do not require bit-for-bit reproduction of
the snapshot. Never overwrite the tracked snapshot to force agreement.

### 3.5 Optional supplementary ARIMA checks

The asset-19 added-term checks have a separate runner. It needs `pyarrow` in
addition to the root requirements, reads only symbol 19 on dates 1470-1529 from
the authorised partition 8, and prints its comparison table:

```bash
python -m pip install pyarrow
python ARIMA/src/asset19_extension_checks.py \
  --raw-partition "$KAGGLE_DATA/train.parquet/partition_id=8/part-0.parquet" \
  --output-dir "ARIMA/runs/extension_checks_$(date +%Y%m%d_%H%M%S)"
```

Always pass `--output-dir` under `ARIMA/runs/`. The script's default output
points at the tracked published tables. Its baseline checks should confirm that
the published ARMA(1,1) and MA(20) fits reproduce within tolerance; see the
extension folder's [README](ARIMA/results/asset19_extension_checks/README.md).
The other diagnostic scripts (`course_asset19_diagnostics.py` and
`all_asset_candidate_diagnostics.py`) are supplementary and require an existing
run cache.

**Known limitation:** `asset19_arma22_multistart_audit.csv` is archived evidence
from a 25-start exploration. No dedicated generator for that multi-start table
is present in the published tree; the extension runner above reuses the chosen
starting vector from `asset19_extension_checks.py`. The audit table can be
verified by row count and values, but not regenerated from tracked code alone.
Do not describe it as freshly reproduced.

## 4. Rerun GRU

GRU training is GPU-only in practice. The [GRU README](GRU/README.md) lists
approximately **100 GB RAM and 12 GB GPU VRAM**. An NVIDIA GPU and a compatible
PyTorch/CUDA build are required. A preflight check can run without CUDA, but
smoke and full training stop when CUDA is unavailable.

### 4.1 Install the GRU environment

Use a new environment and install the dependencies from
[GRU/pyproject.toml](GRU/pyproject.toml):

```bash
cd "$(git rev-parse --show-toplevel)/GRU"
python3.11 -m venv .venv-gru
source .venv-gru/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
python -c "import torch; assert torch.cuda.is_available(), 'A CUDA GPU is required for training'; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))"
```

If the CUDA assertion fails on a GPU node, install the PyTorch 2.4.0 build
matching that node's CUDA driver before continuing. Do not fall back to CPU
training or change dependency pins silently.

The code reads these environment variables when they are present:

- `JANESTREET_DATA_ROOT`: directory **containing** `train.parquet`, not the
  `train.parquet` directory itself.
- `JANESTREET_MODELS_ROOT`: existing writable directory for runs, checkpoints,
  and caches. Keep it outside Git.
- `PYTHONPATH`: include the `GRU/` directory so `import janestreet` resolves.

From the `GRU/` directory:

```bash
export JANESTREET_DATA_ROOT="$KAGGLE_DATA"
export JANESTREET_MODELS_ROOT="$RERUN_ROOT/gru-output"
mkdir -p "$JANESTREET_MODELS_ROOT"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
```

### 4.2 Preflight

```bash
python -u scripts/python/run_cv.py --preflight --part2
```

Success ends with `Preflight passed. No feature matrix or training was loaded.`
and reports planned outer evaluation `1530-1698`. It reads only path metadata
and the schema; it does not train. Check that its GPU lines report CUDA
available and enough memory before continuing.

### 4.3 Smoke test

Run one seed, one fold, and one epoch as a plumbing test:

```bash
python -u scripts/python/run_cv.py --smoke --run-tag smoke01 --seed 0
```

The smoke run covers only the latest 40 dates plus historical lookback, saves a
checkpoint every epoch, and can include outer-period dates. Its score is
**not a result**. The expected directory is
`$JANESTREET_MODELS_ROOT/training_runs/gru_3.0_700_cv_smoke_smoke01/`. Confirm
that `bestmodel_fold0.pt`, `checkpoints/`, `fold0/`, `epochs.csv`,
`validation.csv`, `folds.csv`, and `run.json` exist. `run.json` should record
`cuda_available: true`, and `epochs.csv` should have one data row.

### 4.4 Reported GRU runs

The two reported runs used a 60-epoch cap, seed 0 with tag `baseline01`, and
seed 1 with tag `baseline_seed1`. Their early stopping finished at epochs 10 and
11 respectively; the cap is not an instruction to train all 60 epochs.

```bash
# Seed 0 (the primary reported run)
python -u scripts/python/run_cv.py --part2 --run-tag baseline01 --epochs 60 --seed 0

# Seed 1 (reported stability check)
python -u scripts/python/run_cv.py --part2 --run-tag baseline_seed1 --epochs 60 --seed 1
```

The expected run directories are:

```text
$JANESTREET_MODELS_ROOT/training_runs/gru_3.0_700_cv_part2_1530_1698_ep60_baseline01/
$JANESTREET_MODELS_ROOT/training_runs/gru_3.1_700_cv_part2_1530_1698_ep60_baseline_seed1/
```

Each run trains on dates 700-1298, early-stops on the chronological validation
window 1299-1498, performs daily online updates through 1529, and scores
1530-1698. To resume an interrupted run, repeat the **same** command and flags
and append `--resume`; do not change the tag, seed, budget, or delete
`cv_state.json`. The GRU README documents the checkpoint/run-identity checks.

The runbook assumes roughly 2 minutes per full epoch for allocation planning;
allow for data preparation, evaluation, checkpoint I/O, and hardware variation.
Run only one GPU job at a time.

### 4.5 Validate the GRU run

For each run directory, check:

- `metrics.csv` has 41 lines (header plus `all` and 39 assets);
- `per_date_metrics.csv` has 170 lines (header plus 169 dates);
- `predictions.parquet`, `predictions.csv`, `epochs.csv`, `validation.csv`,
  `folds.csv`, and `run.json` exist;
- `run.json` records the expected seed, dates, flags, and CUDA environment.

For the reported runs, the aggregate values in `metrics.csv` should be close to:

| Run | Weighted R2 | MAE | RMSE |
| --- | ---: | ---: | ---: |
| Seed 0 (`baseline01`) | 0.014974 | 0.530377 | 0.808252 |
| Seed 1 (`baseline_seed1`) | 0.014997 | 0.530283 | 0.808235 |

Small numerical variation with hardware and library versions is expected; the
seeds should support the same qualitative conclusion. The checked-in
[GRU results digest](GRU/learning/gru_results/GRU_RESULTS_DIGEST.md) records the
reported run history and per-asset/per-date diagnostics. Raw Farm artifacts and
checkpoints are not published, so those exact files cannot be recovered from
Git.

For an independent metric check, use an environment containing `duckdb` (the
ARIMA environment from section 3 has it) from the repository root:

```bash
deactivate
cd ..
source .venv-arima/bin/activate
RUN="$JANESTREET_MODELS_ROOT/training_runs/gru_3.0_700_cv_part2_1530_1698_ep60_baseline01"
python comparison/evaluation.py "$RUN/predictions.parquet"
```

The evaluator hard-checks **6,274,576 rows, 169 dates, and 39 assets**. For the
GRU standard schema it reports `weighted_R2`, `MAE`, and `RMSE`; for the
one-seed reportable run, `weighted_R2` should be approximately `0.014974`.

## 5. Inspect published evidence without retraining

Install only the root environment from section 3 if needed, then read:

- [Root README](README.md): headline results and repository map.
- [Experiment handoff](docs/experiment_handoff.md): detailed tables, figures,
  and released ARIMA forecast downloads.
- `ARIMA/results/final/aggregate_metrics.csv`: ARIMA pooled metrics;
  `per_asset_metrics.csv`, `per_date_metrics.csv`, and
  `diagnostics/` hold the supporting checks.
- [GRU results digest](GRU/learning/gru_results/GRU_RESULTS_DIGEST.md):
  reported GRU numbers, protocol, and limitations.
- [Shared experiment design](docs/experiment_design.md): what comparisons are
  valid.

The forecast release and local scoring steps are documented in the handoff.
Restored predictions and labels are local-only and ignored by Git.

## 6. What to report back as an agent

Record:

1. repository URL, branch, and `git rev-parse HEAD`;
2. operating system, Python version, package versions, CPU/GPU details, and
   which virtual environments were used;
3. only result-safe details of the authorised data (date coverage, row counts,
   schema) — never credentials or raw rows;
4. the exact commands run, their exit status, the printed run directory, and
   the validation fields above;
5. explicitly whether a run was reports-only, preflight, smoke, validation-only,
   or a full run;
6. any numerical differences from the tracked results, and which documented
   limitation explains them.

Stop and report the concrete blocker if data access is unavailable, CUDA or
memory is insufficient, a dependency cannot be installed, or an audit/check
fails. Do not manufacture results, hide a failed stage, or commit restricted
data or artifacts.
