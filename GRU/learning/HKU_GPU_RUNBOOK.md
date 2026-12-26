# GRU safety, checkpointing and HKU GPU Farm runbook

Prepared: 2026-12-25 (Asia/Shanghai)

Related: [GRU/ARIMA alignment review](GRU_ARIMA_ALIGNMENT_REVIEW.md),
[current working state](WORKING_STATE.md), and the repository's
[`hku-gpu-farm` workflow](../.github/skills/hku-gpu-farm/SKILL.md).

The local `hku-gpu-farm` file is written for the MiniGPT assignment. I used its
HKU account/gateway and terminal-transfer rules only. Do not copy its
MiniGPT project folder, dependency versions, or queue assumptions into this
project. For this run, use the existing Jane Street data/environment if it is
already on the Farm.

## 1. Leakage controls: what is actually enforced

The protocol is **delayed labels**: while predicting date d, labels through
d-1 are available. Both ARIMA and GRU use this definition. The project is an
offline retrospective backtest, not proof of future trading performance.

| Risk | Control in the current GRU path | Remaining limitation |
| --- | --- | --- |
| Current-day label enters prediction | The initial fit uses dates 700-1298. During validation/test the online step uses date d-1 labels before predicting date d. Date d labels are used only after all of its predictions are written. | This relies on the timing assumption documented by the team: date d-1 labels are published before date d prediction. The online-updated protocol is not a static holdout model. |
| Future validation labels enter auxiliary training targets | `responder_9` and `responder_10` use later rows within the training fold, but masks remove labels whose source date reaches the validation boundary. Unavailable tail labels stay null. | These auxiliary targets are training-only; they are never prediction inputs. |
| Future target used by an auxiliary label after online update | Online update uses only primary `responder_6`; it does not use auxiliary targets. | The first validation date is not adapted to its own label before prediction. |
| Future observations enter rolling features | Rolling windows use backward-looking averages/stds per symbol, ordered by date then time. Market averages are cross-sectional at the same date/time only. | Cross-sectional inputs use other assets' contemporaneous features, which are available in the competition feed; this is not the same information set as univariate ARIMA. |
| Row order changes sequence meaning | Batched sequences sort by time and symbol before reshaping. Predictions are restored to input-row order. | The code assumes a complete 968-time grid for each symbol present on a date; the actual data satisfies this. |
| Test statistics contaminate scaling | Feature means/stds are fitted on the training partition only. Transform uses stored statistics. `refit=True` during online update only expands the time-id clip bounds; it does not refit means/stds. | Features are computed from raw columns for the full requested date range; they remain observations known by prediction time, not future labels. |
| Epoch selected using test data | The best epoch is chosen on 1299-1498 validation only. `--validation-only` produces no 1530-1698 evaluation. | The winning-solution hyperparameters came from related competition CV; the shared test was also inspected in earlier work. The eventual result is retrospective. |
| Candidate runs overwrite each other or load the wrong checkpoint | Checkpoints, metrics, and now joblib model/preprocessor files are run-local. Every run has a unique directory when a distinct `--run-tag` is used. Resume checks the full identity. | `--resume` requires the same mode, seed, data, configuration, and tag. Do not rename or reuse the same tag for a different candidate. |

What is **not** leakage-safe is choosing an architecture or epoch cap by
looking at the 1530-1698 score and then trying variants until one wins. That is
test-set selection. Use 1299-1498 for those choices. If an outer score has
already been looked at and you later change the model, report the resulting
result as exploratory, not a clean confirmatory test.

## 2. Overfitting controls and decision rules

The GRU baseline already has several guards:

- recurrent dropout 0.3, linear dropout 0.2 and 0.1;
- AdamW weight decay 0.01 and gradient clipping at norm 1.0;
- early stopping and restoration of the best validation epoch;
- four auxiliary responder losses in training;
- chronological validation that mimics the daily online update;
- a separate outer test window that should not be used for selection.

The best epoch is selected on aggregate weighted R2 over the **online-adapted**
1299-1498 validation sequence. This is deliberately closer to the way the
model will be scored than a static validation prediction. At the default
patience of 1, the code stops after two consecutive non-improving epochs and
uses the saved best epoch, not the last epoch.

How to read the curves for the report:

- `train_r2` and `validation_r2` in `epochs.csv` are both primary-target
  weighted R2. Compare these, not `train_loss_total` with `validation_loss`:
  the total training loss includes four auxiliary losses while validation
  loss is primary-only.
- If validation R2 rises and then broadly falls while train R2 keeps rising,
  the epoch-level evidence is overfitting. The best checkpoint is already the
  appropriate model to use, and early stopping normally terminates the run.
- If `best_epoch` is at the epoch cap and validation R2 is still rising, the
  run is capped/possibly underfit, not proven overfit. Extend the budget only
  if time permits, and do not select a higher cap because of the outer score.
- Small single-epoch differences may be noise in 200 validation dates. Prefer
  the best-checkpoint/early-stopping result and a second seed over post-hoc
  epoch cherry-picking.
- Keep changes controlled: one variable at a time (for example dropout,
  width, seed, or patience), with a new `--run-tag`. Do not combine several
  changes and attribute the result to one of them.

Recommended order:

1. Keep the winning solution's Model 2 GRU configuration as the baseline.
2. If you want a changed model, run `--validation-only` first and compare on
   1299-1498 only.
3. Once a candidate is locked, run `--part2` with the same configuration for
   the one aligned outer comparison.
4. Extra seeds are stability checks after the first result, not a search for
   the best-looking test seed. Report all seeds you run.

## 3. Artifacts saved for training and testing statistics

All are inside
`$JANESTREET_MODELS_ROOT/training_runs/<model_name>/` for the run:

| Artifact | Contents | Main use |
| --- | --- | --- |
| `checkpoints/fold0_latest.pt` | Model and optimizer state, epoch, best epoch/score, early-stopping counter, RNG states, identity | Resume after interruption; default every five completed epochs, initially, and at completion |
| `bestmodel_fold0.pt` | Weights from the best validation epoch | Best-model record; warm-up/evaluation uses the restored best state |
| `epochs.csv` | One row per epoch: total and component train losses, `train_r2`, validation loss/R2, learning rate, seconds, best epoch/score | Learning curves, overfitting discussion, timing table |
| `validation.csv` | Per-date rows for every epoch and the final validation pass, with stage, epoch, weighted loss/R2 and protocol | Validation curves by date; distinguish epoch validation from final CV |
| `folds.csv` | Final fold score, best epoch and date ranges | Report summary |
| `cv_state.json` | Completed-fold state | Safe resume |
| `run.json` | Full identity, configuration, data range/count, package/GPU/host metadata, creation time | Reproducibility section |
| `fold0/model_*.joblib`, `fold0/preprocessor_*.joblib` | Fitted best-state pipeline and scaler, isolated per run | Resume/evaluation; not overwritten by other tags |
| `predictions.csv` | Validation-format keyed rows including `weight`, `y_true`, `y_pred`, valid flag | Local analysis |
| `predictions.parquet` | Six columns accepted by `comparison/evaluation.py` | Independent score verification and merge with ARIMA |
| `metrics.csv` | One aggregate row (`asset=all`) and 39 per-asset rows with weighted R2, MAE, RMSE, and separate weighted diagnostics | Main results table and per-asset table |
| `per_date_metrics.csv` | One row per outer date with the same score fields | Time-series plot of daily score; consistent with ARIMA per-date analysis |

The terminal log is not replaced by these files: redirect it with `tee`.
Checkpointing protects completed epochs only. With the default five-epoch
interval and two minutes per epoch, at most about ten minutes of completed
work plus the in-progress epoch can be repeated after an interruption.

The eventual report can be built directly from `epochs.csv` (epoch curves),
`validation.csv` (per-date validation behavior), `metrics.csv` (outer table),
`per_date_metrics.csv` (outer time plot), and `run.json` (method/environment).
The best checkpoint itself is for reproducibility and further inference, not
needed as a report figure.

## 4. Stage the GPU work

### Gate 0: local static/synthetic checks — already done

- 23 Python files compile.
- 21/21 synthetic regression tests pass on CPU (including the later leakage
  causality checks).
- These tests cover temporal ordering, auxiliary masks, scaler fit on train
  only, prediction row order, checkpoint resume, run-local fold artifacts,
  Part 2 metric formulas, team-contract parquet, and per-date metrics.
- They do **not** prove a real parquet run, CUDA environment, or model quality.

### Gate 1: transfer and cheap preflight

Upload only code/tests/config, not the reference solution, caches, checkpoints
or raw data if the data is already present.

### Actual Farm layout: replace only `~/jane-street/code`

The user's Farm listing on 2026-12-25 showed:

```text
~/jane-street/code     # old code
~/jane-street/data     # ~12 GB train.parquet, keep untouched
~/jane-street/logs     # keep
~/jane-street/models   # keep
```

Do not clear the whole `jane-street` folder. **Do not paste the Bash block
below into Windows PowerShell.** From a local `PS D:\...>` prompt, first run
`ssh u3664728@gpu2gate1.cs.hku.hk`, enter your password in that terminal, and
wait for a Linux prompt. Only then run these commands on the **gateway shell**
to confirm the data and archive the old `code` directory:

```bash
cd "$HOME/jane-street" || exit 1
test -e data/train.parquet

stamp=$(date +%Y%m%d-%H%M%S)
backup="$HOME/jane-street/code_old_$stamp"
mv -- code "$backup"
mkdir -p code logs models

echo "Old code backup: $backup"
test -e data/train.parquet && echo "DATA_STILL_PRESENT"
ls -ld code data logs models "$backup"
```

Type `exit` to leave the gateway shell if needed. From a **local PowerShell**
prompt at the Windows project root (the prompt must show `PS D:\...>`), upload
the current replication into the new empty remote `code/` directory:

```powershell
$Remote = "u3664728@gpu2gate1.cs.hku.hk"

scp -r .\8th_winning_sol_Replication\janestreet `
       .\8th_winning_sol_Replication\scripts `
       .\8th_winning_sol_Replication\tests `
       .\8th_winning_sol_Replication\pyproject.toml `
       .\8th_winning_sol_Replication\README.md `
       "${Remote}:~/jane-street/code/"
```

Check the remote data and new code:

```powershell
ssh $Remote "ls -la ~/jane-street/code; test -e ~/jane-street/data/train.parquet && echo DATA_PRESENT"
```

After the new smoke run passes and you have confirmed the exact archive path,
delete only that old code backup. The timestamp must match the path printed
above:

```bash
rm -rf -- "$HOME/jane-street/code_old_YYYYMMDD-HHMMSS"
```

Never use `rm -rf ~/jane-street`, `rm -rf ~`, or a wildcard against the project
root. Do not delete or replace `data/train.parquet`.

If `DATA_PRESENT` is absent, upload the partitioned training directory once;
this is about 12.3 GB and is much slower than the code copy:

```powershell
scp -r .\train.parquet "${Remote}:~/jane-street/data/"
```

On the **gateway**, request the GPU allocation and verify it is a compute node:

```bash
ssh u3664728@gpu2gate1.cs.hku.hk
# The earlier project notes used the high-memory 3090 queue:
# srun -p q-3090 --gres=gpu:1 --pty --mail-type=ALL bash
# Use the allocation mechanism/queue confirmed by current Farm guidance.
hostname
nvidia-smi
echo "SLURM_JOB_ID=$SLURM_JOB_ID"
scontrol show job "$SLURM_JOB_ID"
```

The original solution estimates about 100 GB system RAM and 12 GB GPU memory.
Check `scontrol` rather than trusting `free -h`, which can show the whole
physical host. Do not start a full run in an allocation with too little
system RAM. Do not run two full jobs concurrently on one GPU.

Activate the **existing Jane Street environment** from the earlier run (or
create one from this project's `pyproject.toml` if none exists). The MiniGPT
skill's environment name and package pins are not this project's environment.
On the compute node:

```bash
cd ~/jane-street/code
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export JANESTREET_DATA_ROOT="$HOME/jane-street/data"
export JANESTREET_MODELS_ROOT="$HOME/jane-street/models"

python -c "import sys, torch, polars; print(sys.version); print('torch', torch.__version__, 'cuda', torch.version.cuda, 'available', torch.cuda.is_available()); print('gpu', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'); print('polars', polars.__version__)"

python -u scripts/python/run_cv.py --preflight --part2
python -u scripts/python/run_cv.py --preflight --smoke --run-tag smoke01
```

`PYTHONPATH` is required because invoking `scripts/python/run_cv.py` directly
places `scripts/python/`—not the project root—on Python's import path. Repeat
the three `export` lines whenever you start a new compute-shell session.

The preflight is deliberately cheap: it reads only date metadata and the raw
parquet schema; it does not build the rolling feature matrix or train. It
checks CUDA availability, but it does **not** make CUDA available. On the
compute node the printed line must say CUDA available True and show the GPU.
A local CPU preflight passed in about seven seconds; that is not a GPU result.

Continue only if preflight shows data dates 700-1698, 39 symbols, the expected
features, the planned split, and CUDA available. Check `nvidia-smi` and memory
first. If not, stop and fix the environment before consuming GPU time.

## 5. Gate 2: GPU smoke, not a score

Run from the compute-node shell:

```bash
python -u scripts/python/run_cv.py --smoke --run-tag smoke01 2>&1 | tee "$HOME/jane-street/logs/smoke01.log"
```

With the current code, smoke:

- reads only dates 1639-1698: the latest 40 dates plus 20 prior dates as
  lookback for rolling features, instead of building features for all 999
  dates;
- trains on the first 20 dates, validates the last 20, uses one seed, one fold,
  one epoch;
- saves a checkpoint every epoch during smoke, so the checkpoint path is
  exercised;
- produces the same run directory layout as a real run.

It can include outer-period dates. Its score is not comparable to ARIMA and
must not appear as a result.

The run prints the directory. Expected name:

`~/jane-street/models/training_runs/gru_3.0_700_cv_smoke_smoke01/`

Check all of these before a real run:

```bash
RUN="$HOME/jane-street/models/training_runs/gru_3.0_700_cv_smoke_smoke01"
ls -lh "$RUN/checkpoints" "$RUN/bestmodel_fold0.pt" "$RUN/epochs.csv" "$RUN/validation.csv" "$RUN/folds.csv" "$RUN/run.json"
ls -lh "$RUN/fold0"
wc -l "$RUN/epochs.csv" "$RUN/validation.csv" "$RUN/folds.csv"
```

Pass criteria: the checkpoint, bestmodel, joblib model/preprocessor, one epoch
row, per-date validation rows, one fold row, and `run.json` with
`cuda_available: true` exist. The stage/protocol columns exist in
`validation.csv`. A smoke score being negative or tiny is not a failure; it is
not a performance experiment. If smoke fails, save the traceback and stop; do
not launch the full job.

## 6. Gate 3: bounded validation-only iteration

Run this only when you want to compare a changed model. It trains on
700-1298, selects/validates on 1299-1498, and deliberately does not invoke
the 1530-1698 outer evaluation:

```bash
python -u scripts/python/run_cv.py --validation-only --run-tag candidate01 --epochs 60 2>&1 | tee "$HOME/jane-street/logs/candidate01.log"
```

`--epochs 60` is only a **time budget** here, not a scientific choice based on
the outer test. At your observed two minutes per full epoch it caps the job at
about two hours. If the run stops earlier because of early stopping, that is
normal. If `best_epoch` is at the cap and validation R2 is still improving, call
it capped/underfit rather than converged.

Use 1299-1498 and the learning curve to decide whether a change is worth
keeping. Do not use `--part2` for routine iteration. If a candidate has an
unexpected validation result, investigate the traceback/data first, not the
test window.

## 7. Gate 4: the aligned final run

Once the configuration is frozen (the unchanged baseline is a valid frozen
choice), run the outer comparison once for this candidate:

```bash
python -u scripts/python/run_cv.py --part2 --run-tag baseline01 --epochs 60 2>&1 | tee "$HOME/jane-street/logs/baseline01.log"
```

The default scoring is 1530-1698. Use `--epochs` only for a predeclared
compute budget; omit it (default cap 1000) if you can let early stopping
decide. If a later candidate is locked, use a fresh meaningful tag and the
same frozen protocol. `--epochs 60` in this example is illustrative; choose
the cap from the validation-only budget, not from the outer score.

Expected outer directory name:

`~/jane-street/models/training_runs/gru_3.0_700_cv_part2_1530_1698_baseline01/`

After success, check:

```bash
RUN="$HOME/jane-street/models/training_runs/gru_3.0_700_cv_part2_1530_1698_baseline01"
ls -lh "$RUN/metrics.csv" "$RUN/per_date_metrics.csv" "$RUN/predictions.parquet" "$RUN/epochs.csv" "$RUN/run.json"
head -3 "$RUN/metrics.csv"
wc -l "$RUN/per_date_metrics.csv"
```

`metrics.csv` should have 40 data rows: `all` plus 39 assets.
`per_date_metrics.csv` should have 169 data rows plus the header. The weighted
R2 from the parquet can be checked with the teammate's evaluator after its
`duckdb` dependency is available:

```bash
python comparison/evaluation.py "$RUN/predictions.parquet"
```

The evaluator must be run from the teammate repository root or with that
project's import path available. Its fixed checks are 6,274,576 rows, 169 dates
and 39 assets. The GRU `metrics.csv` already writes the same aggregate and
per-asset formulas, so it can be used if `duckdb` is unavailable.

## 8. Time budget at the two-minute-per-epoch observation

| Maximum epochs | Rough GPU wall clock at 2 min/epoch |
| ---: | ---: |
| 10 | 20 min |
| 20 | 40 min |
| 30 | 1 h |
| 60 | 2 h |
| 100 | 3 h 20 min |
| 200 | 6 h 40 min |
| 1000 | up to 33 h 20 min, if early stopping never triggers |

This excludes data preparation, evaluation and checkpoint I/O. The default
1000 is a cap, not an instruction to train 1000 epochs: early stopping
normally ends sooner. Checkpoints every five epochs cap lost completed work
at about ten minutes. If an allocation ends, do not throw the run away:
reconnect to a GPU node, use the same environment/directory/tag/flags, and add
`--resume`:

```bash
python -u scripts/python/run_cv.py --part2 --run-tag baseline01 --epochs 60 --resume 2>&1 | tee -a "$HOME/jane-street/logs/baseline01.log"
```

Resume authenticity is checked: configuration, data range/count, features,
mode, seed, evaluation bounds and tag must match. If the run completed its
fold but stopped during evaluation, resume reuses the completed fold and
restarts the evaluation/export step unless all final outputs already exist.
Do not change the tag or delete
`cv_state.json` to "fix" a mismatch.

Efficiency rules:

- Run one GPU job at a time. This is not a multi-GPU implementation; two full
  jobs will compete for memory and provide no speedup.
- Keep the preflight cheap; do not add `--part2` to it expecting training.
- Use `--smoke` once before each meaningful code change that touches loading,
  shapes, checkpointing or evaluation. A smoke pass is a gate, not evidence.
- Monitor in the same allocation: tail the log and query `nvidia-smi` in
  another terminal attached to that node. Do not request a second GPU just
  to watch the first.
- If a run is going to end early because of time, let it reach a checkpoint
  boundary or send an interrupt and verify the latest checkpoint's time; then
  resume.
- Reuse the remote data and environment. Re-uploading 12.3 GB or reinstalling
  packages burns time without improving the model.

## 9. Monitoring and copy-back

Keep the terminal log on the compute node, for example:

```bash
tail -f "$HOME/jane-street/logs/baseline01.log"
nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv -l 10
```

After the run, archive the report evidence separately from resumable
checkpoints:

```bash
RUN="$HOME/jane-street/models/training_runs/gru_3.0_700_cv_part2_1530_1698_baseline01"
mkdir -p "$HOME/jane-street/exports"
tar -czf "$HOME/jane-street/exports/baseline01-report.tgz" \
  -C "$HOME/jane-street/models/training_runs" \
  --exclude='*.pt' \
  "$(basename "$RUN")"
```

From **local PowerShell**, download the report bundle and inspect it:

```powershell
New-Item -ItemType Directory -Force .\sol_learning\remote_runs | Out-Null
scp "${Remote}:~/jane-street/exports/baseline01-report.tgz" .\sol_learning\remote_runs\
Test-Path .\sol_learning\remote_runs\baseline01-report.tgz
```

Keep the remote checkpoints until the paper is written and the run is backed
up. If you later want to rerun inference from the best model, copy
`bestmodel_fold0.pt` and the run's `fold0/` joblib artifacts separately; they
are not needed for plotting or the report table.

## 10. Recommended sequence for the next 2.5 days

| Order | Action | Stop/go rule |
| --- | --- | --- |
| 1 | Upload code; verify remote data and existing environment; request enough RAM | If data/env/allocation is wrong, stop before training |
| 2 | Run cheap preflight and one smoke with a unique tag | Verify all smoke artifacts; use no smoke score in the report |
| 3 | Start one frozen baseline run; write report sections while it runs | Keep at most one GPU job active |
| 4 | If iterating: use a time-capped `--validation-only` candidate, then freeze it and run a fresh `--part2` | Selection only on 1299-1498 |
| 5 | Validate outer row counts/metrics; make curves and tables from saved stats | If a discrepancy exists, stop and diagnose |
| 6 | Finalize the report, appendix and reproducibility README | Do not start gating or broad tuning late enough to delay the report |

The best use of leftover GPU time is stability or one controlled
validation-selected variation, not an unbounded search. Keep every run's
configuration and results even when it loses: a negative or mixed result is
useful evidence for the report and reduces selective reporting.
