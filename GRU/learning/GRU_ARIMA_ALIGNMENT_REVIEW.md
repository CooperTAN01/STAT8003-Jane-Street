# GRU / ARIMA alignment review and 2.5-day plan

Prepared: 2026-12-25 (Asia/Shanghai)

Scope: the teammate's ARIMA study, the local winning-solution replication, the
course requirements and samples, and the minimum work needed before a useful
HKU GPU run. This is a code/protocol review. It is not a GRU result.

> **Status update, 2026-12-26:** The pre-training review below is retained as
> the protocol audit. The Farm smoke, validation-only run, and two-seed Part 2
> runs subsequently completed. The primary outer weighted R2 is 0.014974
> (seed 0) and 0.014997 (seed 1), versus -0.001092 for the delayed adjusted
> ARIMA and 0 for zero. Report-ready tables, figures and interpretation are in
> [`gru_results/GRU_RESULTS_DIGEST.md`](gru_results/GRU_RESULTS_DIGEST.md).
> Statements below about "no GRU result yet" describe the pre-training state.

## Bottom line

The GRU code is a real recurrent panel model, not the lecturer's small
univariate GRU example. Its main correctness risks in this copy are handled:
auxiliary-label provenance is tracked and masked, rows/sequences are ordered,
scaling is fit on training dates, and predictions are restored to input-row
order. The remaining risks are mostly **protocol alignment, runtime, and
reporting**, not "will this array reshape".

Before training, the important correction was the evaluation window. The
teammate scores **date_id 1530-1698**, 169 dates and 6,274,576 rows. The earlier
local Part 2 route scored from 1499. Those are different rows and cannot be
put in one comparison table. The local route now defaults to 1530-1698 and
produces the same weighted R2, unweighted MAE, and unweighted RMSE as the
teammate's evaluator.

Do not start by tuning architecture or implementing gating. First get one
aligned GRU run and place it beside the ARIMA result. Then spend time on the
report. Gating is an optional extension, not a requirement and not a good use
of the first GPU hours.

## The comparison contract

| Item | ARIMA (teammate) | GRU Part 2 (local replication) |
| --- | --- | --- |
| Target | `responder_6` | `responder_6` |
| Assets | 39, `symbol_id` 0-38 | same |
| Evaluation dates | 1530-1698 | now the default |
| Evaluation rows | 6,274,576, all actual present rows | must be the same rows |
| Keys | `(date_id, time_id, symbol_id)` | same |
| Label timing compared | delayed: predicting date d may use labels only through d-1 | previous date's labels update the model before predicting date d |
| Weighted R2 | `1 - sum(w*e^2) / sum(w*y^2)` | now identical |
| MAE / RMSE | unweighted over valid rows | now identical; weighted variants are separate diagnostic columns |
| Primary comparator | zero prediction, R2 = 0 | same zero baseline |
| Input information | past target only in the main ARIMA | contemporaneous features, market averages and rolling features are also used |

Actual parquet checks made during this review:

- Date ids are 0-1698 with no missing dates; rows from 700 onward form complete
  968-time grids for the symbols present on each date.
- The number of present symbols varies by date. For example, date 1530 has 37
  symbols (missing 25 and 29), so row counts are not constant.
- Dates 1530-1698 contain 6,274,576 unique keys, all three key fields have no
  duplicate, weights are finite and positive, targets are finite and signed,
  and all 39 assets appear. This independently matches the teammate's
  reported count.
- The two models are therefore evaluated on the same rows, but they do
  **not** use the same input information set. Report the comparison as a
  pipeline/information-set comparison, not as an isolated GRU-versus-ARIMA
  architecture effect.

## What the ARIMA part actually establishes

The ARIMA is a large rolling study, not one ARIMA(1,1,2) fitted to one series.
The teammate models all 39 assets separately and retains the 968-step grid
when a whole date is absent. Development ends at 1529; the shared comparison
is 1530-1698. The protocol was frozen before the final run, and the saved
audit passes the row/key/metric checks. I inspected these saved outputs; I did
not rerun the full 3,876-fit study.

The main model-selection work is:

- screen 10/20/60-date windows and constant/zero mean with ARMA(1,1) and MA(20)
  on development origins, selecting a 60-date window with estimated mean;
- compare the candidate set Mean, AR(1), AR(2), MA(1), ARMA(1,1), ARMA(2,1),
  ARMA(1,2), MA(19), MA(20), MA(25), MA(26) per asset, with failed estimates
  excluded;
- refit coefficients every five dates while carrying the state forward and
  updating only with labels that are actually available;
- compare AIC/BIC, parameter inference, over-parameterized extensions,
  Ljung-Box at several K, residual normality/ARCH, and interval coverage.

Headline delayed-label results from `ARIMA/results/final/aggregate_metrics.csv`:

| Method | Weighted R2 | MAE | RMSE |
| --- | ---: | ---: | ---: |
| Zero prediction | 0.000000 | 0.534063 | 0.814151 |
| ARIMA selected | -0.001717 | 0.534383 | 0.814827 |
| ARIMA adjusted | -0.001092 | 0.534170 | 0.814574 |

The adjusted delayed ARIMA is slightly worse than predicting zero overall;
11/39 assets beat zero on weighted R2. The development-selected adjustment
shrinks the forecast toward its estimated mean. It is still a valid baseline
and an honest negative result, not a failure to be hidden.

The other headline, **immediate feedback R2 0.837915**, is a different
information rule: the current target is revealed after each time point and
before the next time point is predicted. Its persistence baseline already
gets R2 0.804847. This is a useful stress test of one-step dependence, but it
is not the Kaggle next-day-label protocol and must not be quoted as the GRU's
headline comparator. Compare the GRU only with the delayed table.

The diagnostics are not all favorable: the teammate reports 0/224 diagnostic
groups passing all four residual checks, with non-normal residuals and ARCH
effects. That should become a limitations/next-model discussion (for example
feature-based regression, GARCH or robust intervals), not a claim that the
ARIMA passes every assumption. The course-legacy fixed ten-step case is asset
19, date 1698, time ids 958-967; it is separate from, and much smaller than,
the main 169-date test. It reports MAE 0.2134 and RMSE 0.2736 under the
hypothetical fixed-horizon setup.

The ARIMA code does not need to be imported into GRU training. What should be
reused is the target, split, label timing, row/key contract, metric formulas,
zero baseline, and reporting language. Its `frozen_source_hashes_match=false`
is documented as an interval-only source revision in `source_revision.json`;
the point predictions did not change. It is not a new model result.

## What the GRU replication does

This is the eighth-place Kaggle solution's second architecture, not the
lecturer's univariate example:

- one 1-layer GRU with hidden width 500, then linear layers 500 -> 300 -> 1;
- four such networks produce predictions for `responder_6` and auxiliary
  targets `responder_7`-`responder_10`, then a linear layer combines them;
- features are standardized with fill-null-to-zero, including rolling
  averages/standard deviations over 1,000 time ids and a market average at
  each date/time. Three categorical features are excluded;
- batch size is one date, nominal learning rate 0.0005 with AdamW, and one
  daily online gradient step at learning rate 0.0003 uses only `responder_6`;
- Part 2 runs seed 0 only. The original multi-seed route is separate.

The exact local Part 2 timeline with `--start 700` is:

| Stage | Dates | What happens |
| --- | --- | --- |
| Initial fit | 700-1298 | GRU, auxiliary targets, train-only scaler |
| Early-stopping validation | 1299-1498 | predict each date, then adapt on its labels; select best epoch |
| Warm-up | 1299-1529 | restore the best checkpoint, then online-update on each preceding date's labels |
| Scored comparison | 1530-1698 | update with date d-1 before predicting date d; no current or future labels |

The first validation date is not updated before its prediction. During the
warm-up, the model consumes labels through 1529 before the first scored date.
It does not continue from the separately adapted validation copy; Part 2
copies the saved trained model and replays the warm-up from it. This is the
intended delayed-label protocol.

### Correctness checks that matter

- Auxiliary targets use backward shifts within each symbol, ordered by
  date/time. Their provenance dates are stored, missing tail labels stay
  null, and losses mask targets whose source date reaches the validation
  period. A validation responder cannot sneak into an auxiliary training
  label.
- Daily feature rolling windows are ordered by date/time per symbol. Batched
  sequences are sorted by time and symbol before reshape; the pipeline sorts
  inputs and restores prediction order. The focused tests cover all of these.
- The scaler is fit on training rows only. The `refit=True` passed during
  online update only expands the `feature_time_id` clip range; it does not
  recompute feature means/standard deviations. That argument name is easy to
  misread, but the stored scaler is not refit on the test date.
- Full dates with fewer symbols still reshape correctly because every date
  has a full 0-967 time grid and a whole number of symbols. Tests and the
  actual parquet metadata support this; there is no silent row drop in the
  Part 2 writer.

These are stronger safeguards than the raw winning-solution copy. They do not
make the experiment free of every bias.

## Changes made in this review

Only `8th_winning_sol_Replication/` was edited. The untouched reference
`8th_winning_sol/`, the teammate's committed files, and the team Git branch
were not changed. No data, checkpoint, prediction, or report was produced from
the real training data.

1. `janestreet/part2.py`: score dates 1530-1698 by default at the CLI, enforce
   the requested bounds, count every written evaluation row, and use
   `weight >= 0` for official validity. Metrics now match the teammate:
   weighted R2 plus unweighted MAE/RMSE; weighted MAE/RMSE are separate.
   Predictions include `y_true` and `y_pred`; a six-column
   `predictions.parquet` is written for the team's evaluator.
2. `scripts/python/run_cv.py`: `--part2` defaults to
   `--evaluation-start 1530 --evaluation-end 1698`; the run name and identity
   include both bounds. The documented Part 2 command now targets the same
   rows as ARIMA.
3. `janestreet/pipeline.py`: replaced the scikit-learn ordinal splitter with
   explicit rolling-origin splits. Current scikit-learn rejects
   `TimeSeriesSplit(n_splits=1)`, which broke the repository's own
   one-fold smoke mode. The two-fold dates are unchanged.
4. `janestreet/config.py`: added `JANESTREET_DATA_ROOT` and
   `JANESTREET_MODELS_ROOT` overrides. On the Farm, point the first at the
   folder containing `train.parquet` and the second at a writable model
   output folder; no Linux home-directory guess is required.
5. `tests/test_temporal_leakage.py` and the replication README: added a
   weighted-versus-unweighted metric case including a zero-weight row,
   checked the parquet contract, corrected an old test that expected
   predictions above the model's [-5,5] clipping limit, and updated commands.

Local verification on 2026-12-25:

- 23 Python files compiled in memory;
- The local suite later grew to 21/21 after the added leakage checks; the
  original preparation run passed 19 tests on Python 3.13, CPU-only PyTorch;
- `tqdm` and `wandb` were absent in that interpreter, so small no-op import
  stubs were used only for the test process. `pytest` was not installed for
  that interpreter; the tests are unittest-compatible and were run with
  unittest discovery. These are test-environment workarounds, not claims that
  the Farm environment is ready.
- No full parquet was loaded for training. Full-data checks read only narrow
  key/weight/target columns. No GPU or real model run occurred in this review.

## Remaining risks and what not to claim

1. **Retrospective test.** The team's document says dates 1530-1698 were
   examined in earlier work. The original winning solution also used
   1499-1698 as its second CV fold and selected hyperparameters on related
   folds. The GRU's architecture and schedule come from that solution. The
   eventual number is a common retrospective re-evaluation, not a pristine
   untouched holdout and not evidence of future profitability.
2. **Different information and training scheme.** ARIMA uses only target
   history and refits every five dates. GRU uses contemporaneous features,
   is trained once on 700-1298, then updates online. A score difference is a
   comparison of pipelines, not a clean causal estimate of GRU versus ARIMA.
3. **One seed.** Part 2 uses seed 0. One seed cannot estimate seed
   variability. If the schedule permits, run additional seeds only after the
   first aligned run and report them as stability checks, not as new test
   opportunities for architecture selection.
4. **Resource/runtime unknown.** The training data is about 12.3 GB parquet;
   the original solution asks for roughly 100 GB system RAM and 12 GB GPU
   memory. The GPU environment, installed packages, date range, and timing
   still need to be checked. Do not start a 1,000-epoch job in a short
   interactive allocation without confirming the job can reach a checkpoint.
5. **Smoke is not a score.** `--smoke` uses the latest 40 dates, one epoch and
   one fold. It can include the scored period. Use it only to check plumbing
   and artifacts. `--preflight` also processes data before its checks, so it
   is not a metadata-only command.
6. **No gating implementation exists.** The lecturer's archived code is a
   teaching example, not a leakage-safe Jane Street gate. Training its gate
   on the same sequences used to train the neural expert gives the expert
   unrealistically good errors; its `bfill` can use later observations, and
   zero-initialized online LSTM forecasts pollute early error features. Do
   not run or report that code as-is.

## What is missing from the project deliverables

The two sample PDFs are complete course reports, not merely analysis output.
Sample 1 has the full academic structure (title, abstract, motivation, data,
methodology, results/discussion, conclusion, references, code appendix) and
compares ARIMA with deep models. Sample 2 is shorter but follows the course
checklist very explicitly: time plot, transformation, ADF, ACF/PACF, parameter
estimates, Ljung-Box at several K, over-parameterized models, AIC, normality,
and a small held-out forecast table.

Current repository materials are internal research notes and result files.
They are useful evidence but do not yet form a submission-ready report.

| Deliverable | Current state | Needed work |
| --- | --- | --- |
| One final report | two Chinese research Markdown files, no title page, abstract, table of contents or references | write one cohesive report, probably English; include the course-required sequence explicitly; archive code in appendix |
| GRU results | no trained GRU result on the common 1530-1698 window | one aligned run, aggregate/per-asset metrics, comparisons with zero and delayed ARIMA |
| GRU figures | none | training/validation curves, prediction or error diagnostics, per-asset and per-date summaries |
| GRU integration | code lives outside the team repo; `LSTM/` and `Hybrid/` are placeholders; root README still mentions LSTM | after review, copy the validated GRU code into a team branch, replace the stale placeholders/labels, keep large artifacts out of Git |
| Reproducibility | environment paths/versions and run instructions are split across notes | README with environment, seeds, data window, timing, checkpoint behavior, exact commands, output paths |
| Gate | only lecturer material and a critique | optional future-work section; implement only after the core result and report are safe |

The report must explicitly answer the course questions even though this is a
panel competition dataset: background; stationarity and transformations;
ACF/PACF-based candidates; parameter estimates; Ljung-Box for several K;
over-parameterization; alternatives; AIC or other selection; residual
normality; held-out forecast comparison; insights. The teammate has evidence
for all of these. The missing piece is the coherent narrative that explains
how the 39-asset rolling panel is an adaptation of the course's univariate
setup. Present the last-ten case as a secondary case, not as if the whole
169-date panel test were only ten observations. The report should also say
that the ARIMA residual diagnostics fail and what that implies.

## Recommended 2.5-day execution plan

Times below are elapsed blocks, not promises about GPU speed. Protect the
report from being crowded out by experiments.

| Block | Work | Exit condition |
| --- | --- | --- |
| Now, 30-60 min | User reads this review; verify code diff and choose integration branch | no unresolved protocol objection |
| 2-3 h | Put code in a team branch (GRU folder), add the README and freeze the contract; commit locally, do not push yet if not approved | a reproducible branch and commands |
| First GPU session | Check hostname/GPU, CUDA, free RAM/disk, exact package versions, data paths and date boundaries; run one-epoch `--smoke` with a persistent log | smoke completes, checkpoints and per-date metrics exist |
| Immediately after smoke | Launch the single-seed `--part2` run with the default 1530-1698 bounds in a sufficiently long allocation; use persistent logs and checkpoints | one real aligned result plus saved predictions/curves |
| During the run | Write the report skeleton, ARIMA sections, data/method figure captions and references; do not idle-wait or tune by peeking at evaluation scores | half the report is drafted before results arrive |
| After the first result | Validate count/keys and weighted R2 independently; compare with zero and delayed ARIMA; inspect per-asset and per-date errors | comparison table with honest framing |
| Next (only if time) | Additional seed(s) or one pre-declared validation-set change; preserve the evaluation dates | report-ready robustness note, not leaderboard chasing |
| Last half-day | Final report, figures, appendix, reproducibility check, export | submit-ready document; no gate if it would delay this |

Recommended priority cutoff:

- **Must:** aligned single-seed GRU result; same-row comparison; report that
  answers the course checklist; code and commands.
- **Nice:** more seeds, limited architecture/learning-rate variations selected
  using 1299-1498 only, extra figures.
- **Stretch only:** a fixed blend, then a learned gate trained on genuinely
  out-of-fold development forecasts. If only one of ARIMA/GRU is ready, do not
  start gating. A weak or unfinished gate is worse than a clear "future work"
  section.

## GPU commands after the environment is ready

Set the data root to the folder containing `train.parquet` and a writable
model/output root. Run from the directory that contains the `janestreet`
package and `scripts/` (the replication root or its integrated GRU copy):

```bash
export JANESTREET_DATA_ROOT="$HOME/jane-street/data"
export JANESTREET_MODELS_ROOT="$HOME/jane-street/models"

python scripts/python/run_cv.py --smoke 2>&1 | tee "$HOME/jane-street/logs/gru-smoke.log"
python scripts/python/run_cv.py --part2 2>&1 | tee "$HOME/jane-street/logs/gru-part2.log"
```

The real Part 2 result directory is expected to be:

`$JANESTREET_MODELS_ROOT/training_runs/gru_3.0_700_cv_part2_1530_1698/`

with `predictions.csv`, `predictions.parquet`, `metrics.csv`, validation and
epoch logs, and checkpoints beneath it. The `predictions.parquet` has exactly
`date_id, time_id, symbol_id, weight, y_true, y_pred`, so after the GPU
environment has the teammate's dependencies it can be passed to
`python comparison/evaluation.py <path-to-predictions.parquet>`.

For a resume, use the same command and environment plus `--resume`, but note:
the launcher expects the run directory and `run.json` to already exist. If a
run was interrupted before Part 2 outputs were finalized, the evaluation
phase may be replayed; completed model training is reused. Check the output
state before resuming.

## Optional gating: what would be honest

If there is time after the report is drafted, the first hybrid should be a
fixed-weight average of aligned ARIMA and GRU forecasts, with the weight
chosen only on development rows. Only if that helps should a gate be tried.
It would need:

- genuinely out-of-fold expert forecasts within each outer training window;
- aligned keys, weights and targets, and delayed label availability;
- regime features built only from information available before the forecast;
- no backfill, zero placeholders, or same-row expert errors;
- entropy regularization and any threshold chosen on development data, not
  on 1530-1698.

The lecturer's reply is preserved in
[`LECTURER_GATING_REPLY.md`](LECTURER_GATING_REPLY.md), with the caveats in
[`LECTURER_GATING_GUIDANCE.md`](LECTURER_GATING_GUIDANCE.md). His suggestion to
switch the expert to GRU is directly applicable; his illustrative synthetic
Sharpe numbers are not evidence for this project.

## Follow-up after the alignment review

A separate [HKU GPU runbook](HKU_GPU_RUNBOOK.md) now covers leakage controls,
overfitting decisions, the exact saved training/testing artifacts, efficient
smoke and iteration commands, and the transfer/allocation/resume workflow.
The replication gained lightweight preflight/smoke paths, a validation-only
iteration mode, epoch/checkpoint/seed/run-tag controls, per-date outer-test
metrics, and run-local fold models. All 21 CPU tests still pass; no GPU or
real-data smoke run has been performed.

## Self-audit: what could make this review wrong

- **The audit is not an independent rerun.** The ARIMA findings come from the
  teammate's saved audit, reports and code. I checked row counts and formulas,
  but did not refit 3,876 ARIMA models. If the teammate's upstream preparation
  has a subtle bug that their audit does not check, my summary inherits it.
- **The "same rows" check is for this local snapshot.** The Farm file could be
  a different version. Preflight prints its date range and split; the smoke's
  `run.json` records its data identity. After Part 2, require 169 per-date
  rows, 40 metric rows and an independent evaluator agreement before use.
- **Synthetic tests do not prove the full GPU path.** They cover shapes,
  ordering, masks, checkpoint logic and output schemas with tiny arrays. A
  full load can still fail on RAM, Polars behavior, non-finite features or
  device memory. The bounded GPU smoke, finite loss/R2 checks, run-local
  checkpoints and time-boxed first run are the mitigation; smoke remains only
  a plumbing result.
- **Repeated validation experiments can overfit 1299-1498.** Early stopping is
  itself a validation-based choice, and trying many candidates on that same
  block biases it. Use one-variable changes, few candidates, extra seeds as
  checks and report all runs. The outer window is already retrospective, so
  it cannot repair selection bias by being looked at again.
- **The d-1 label availability is a protocol assumption.** The code matches
  the teammate's delayed-label semantics, not necessarily every detail of
  Kaggle's live feed. If that assumption is wrong, both offline studies answer
  a different question. Keep the delayed result separate from the immediate
  ARIMA experiment and from any live submission claim.
- **Architecture hyperparameters were chosen by someone else on related CV.**
  The eighth-place solution selected its design and schedule using competition
  folds that overlap the outer period. This cannot be undone by a new local
  split. Describe the GRU as a strong retrospective baseline, not a clean
  prospective test of a pre-registered model.
- **Run artifacts changed during preparation.** New run-local fold paths mean
  old pre-change runs should not be resumed; use a fresh run tag. Resume a
  new run only with the exact same flags after the smoke/checkpoint layout is
  verified. Run identity and atomic writes reduce silent mixing mistakes but
  do not protect against deleting or manually copying the wrong directory.
- **The time plan is optimistic.** Two minutes per epoch was measured earlier
  on a different job; data preparation, validation, checkpoint I/O and the
  allocation may differ. Use `--epochs` as a budget, checkpoint every five
  epochs, monitor the first run, and protect writing time. An unfinished
  report is a worse failure than a capped or negative model result.

One factual correction was made during this self-audit: the original text said
weights and targets were positive. The target `responder_6` is signed; only
its observed values are finite, and the weights are finite and positive.
