# GRU future-data leakage audit

Date: 2026-12-26

Scope: the GRU path used for the reported seed-0 and seed-1 runs, from raw
parquet loading through feature construction, training, epoch selection,
online updating and the outer 1530-1698 evaluation.

## Verdict

**No direct future-label or future-feature leakage was found in the executed
GRU path under the team's delayed-label protocol.** The result is a
retrospective, protocol-dependent backtest, not a guarantee about a live
system. The limitations are listed separately below.

Adding the audit checks changed tests only. It did not change the model,
training data or saved predictions; no GPU rerun is required.

## Timeline actually used

| Stage | Dates | Information used |
| --- | --- | --- |
| Initial training | 700-1298 | Training-label losses and training-only feature scaling |
| Epoch selection | 1299-1498 | Predict a date, then use its primary labels before the next date; select the best epoch |
| Warm-up | 1299-1529 | Restore the best checkpoint, then daily updates from prior-date labels |
| Outer evaluation | 1530-1698 | Update with date `d-1` before predicting date `d`; date `d` labels are scored only after its predictions are written |

The outer window is never used for backpropagation, early stopping or feature
normalization. It is the same 169-date, 6,274,576-row window used by the
teammate's delayed ARIMA comparison.

## Controls and evidence

| Leakage route | Control found | Evidence |
| --- | --- | --- |
| Future responder values in inputs | The executed run has 125 features: raw numeric market features, trailing summaries, cross-sectional same-time averages and `feature_time_id`. None is a `responder_*`, weight or target-derived field. | Saved `run.json` feature list |
| Forward auxiliary labels crossing the validation boundary | `responder_9` uses `responder_8.shift(-4)` and `responder_10` uses `responder_6` at +20/+40 rows. Source dates are recorded and rows whose source reaches the validation start are masked out of auxiliary losses. The primary target loss remains valid. | `janestreet/data_processor.py`; mask in `janestreet/pipeline.py`; existing mask tests |
| Backward-looking feature windows | Per-symbol rolling mean/std are computed with a trailing window in `(date_id, time_id)` order. No forward shift is used for input features. | `janestreet/data_processor.py`; new perturbation test |
| Cross-sectional market features | Averages are over symbols at the same date and time only. They use concurrent observations, not later timestamps. | `janestreet/data_processor.py`; ARIMA/GRU information-set caveat below |
| Sequence order leakage | Each date is reshaped after sorting time before symbol. The model is a one-directional GRU stack; no bidirectional layer or future attention exists. | batched dataset code and model forward in `janestreet/models/nn.py`; sequence-order tests |
| Scaling fitted on validation/test | The feature transformer is fitted on the training partition and then applied to validation using stored statistics. | `janestreet/pipeline.py` fit path; train-only preprocessing test |
| Online update refitting feature scaler | Online update calls `transform(..., refit=True)`, but that branch only expands the clip range for `feature_time_id`; it does not recompute feature means or standard deviations. | `janestreet/transformers.py`; `janestreet/pipeline.py` update path |
| Validation/test label used before prediction | Epoch validation predicts a date before feeding that date's primary target. For final validation and outer evaluation, date `d-1` is used before date `d`. | `janestreet/pipeline.py` final validation loop; `janestreet/part2.py`; new update-order test |
| Early stopping selecting on test | Best epoch is chosen on 1299-1498 only. The outer evaluation runs after the checkpoint is selected. | `janestreet/models/nn.py`; saved `epochs.csv` and `folds.csv` |
| Row alignment / wrong labels | The pipeline sorts inputs for model use and restores predictions to original row order; the Part 2 writer checks row counts and dates. | `janestreet/pipeline.py`; `janestreet/part2.py`; row-order tests |
| Candidate overwrite / resume mixing | Fold artifacts, checkpoints, metrics and identity validation are run-local. | `janestreet/pipeline.py`; `janestreet/training_artifacts.py`; run-local tests |

## Audit checks performed

1. Reviewed the executed data path in the local replication source used for the
   uploaded code.
2. Verified the saved model feature list contains no responder/target field
   (125 inputs; no `responder_*`, `weight`, `date_id`, `time_id` or
   `symbol_id`; `feature_time_id` is allowed because time index is known).
3. Ran a small trailing-window perturbation: changing only rows after the
   evaluation point left earlier rolling means unchanged.
4. Added two persistent regression tests:
   - changing future input rows does not change earlier rolling features;
   - the delayed evaluator records the update order
     `update 1 -> update 2 -> predict 3 -> update 3 -> predict 4`, so the
     current date's labels are not used before predicting that date.
5. Ran the complete synthetic suite: **21/21 tests pass**. This includes the
   pre-existing checks for auxiliary source masks, shifted targets following
   date/time order, train-only scaling, sequence ordering, row-order
   restoration, leak-safe metric export and checkpoint resume.
6. Checked saved result contracts: both seeds have 40 metric rows, 169 date
   rows and 6,274,576 rows in the outer evaluation.

The tests were run in the local Python 3.13 CPU environment with ephemeral
no-op stubs for unavailable `tqdm`/`wandb` imports. The GPU runs already
completed in the separate `janestreet` environment. No new GPU training was
performed for this audit.

## Residual limitations and non-leakage risks

- **Protocol assumption.** The evaluation assumes date `d-1` labels are
  available before date `d` predictions, as documented by the team. If that
  timing is wrong for a live feed, the study answers a different question.
  This is not evidence of a coding leak.
- **Cross-sectional information.** Market-average features use contemporaneous
  other-symbol inputs. That is a valid panel information set but wider than a
  univariate ARIMA using target history only. The comparison is a
  pipeline/information-set comparison, not a clean causal test of GRU versus
  ARIMA.
- **Selection and retrospective test.** The winning-solution architecture,
  hyperparameters and similar validation periods were known before this run,
  and the outer dates were inspected in earlier studies. Repeated experiments
  on 1299-1498 can also overfit that validation window. That is selection bias,
  not future-row leakage, and cannot be removed retrospectively.
- **Optional transformer hook.** Calling `DataProcessor` standalone with a
  transformer fits it on the full frame before any CV split. The executed run
  does not do that; it constructs a per-fold transformer inside the training
  pipeline. This hook should be treated as an unused developer footgun.
- **No independent rerun of raw data production.** The raw Kaggle parquet was
  taken as provided. The audit checks code-level causality and saved metadata,
  not the provenance of the competition's supplied features.

## Result

The executed GRU result is suitable to use in the report, provided the report
states the delayed-label assumption, retrospective nature and different input
information sets. Do not claim "zero leakage guaranteed"; say that the
implemented pipeline uses only information available before each prediction
under the stated protocol.
