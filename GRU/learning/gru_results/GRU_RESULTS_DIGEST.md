# GRU results digest for the report

Generated from the downloaded Farm artifacts on 2026-12-26.

Inputs:

- `sol_learning/remote_runs/gru_3.0_700_cv_part2_1530_1698_ep60_baseline01/`
- `sol_learning/remote_runs/gru_3.1_700_cv_part2_1530_1698_ep60_baseline_seed1/`
- teammate ARIMA tables under `STAT8003-Jane-Street/ARIMA/results/final/`

The analysis can be regenerated with `sol_learning/analyze_gru_results.py`.

## Scope and protocol

The GRU predicts `responder_6` for all 39 assets. The common evaluation is
date_id 1530-1698: **169 dates, 6,274,576 rows and all 39 assets**. Weighted R2
is `1 - sum(w e^2) / sum(w y^2)`. MAE and RMSE are **unweighted** over valid
rows; weighted MAE/RMSE in the raw CSV are diagnostic only and are not used in
the comparison.

The reported model is the second GRU architecture from the eighth-place
solution: one GRU layer with hidden width 500, then linear layers 500 -> 300 ->
1, dropout 0.3 on the GRU output and 0.2/0.1 on the linear layers. Four
auxiliary responder heads support training; the scored output is the combined
`responder_6` prediction. Batch size is one complete date, AdamW uses weight
decay 0.01, initial learning rate is 0.0005, and the daily online update uses
learning rate 0.0003 on the primary target only.

The initial fit uses dates 700-1298. Epochs are compared on the
online-adapted chronological validation window 1299-1498. After restoring the
best checkpoint, the model consumes available labels through date 1529 by
daily online updates. The outer score on 1530-1698 is therefore delayed-label:
when predicting date d, labels only through d-1 have been used. The GRU uses
the contemporaneous feature panel; the ARIMA main model uses only past target
history. The comparison is accordingly a pipeline/information-set comparison,
not an isolated architecture effect.

## Headline results

| Method | Validation R2 (1299-1498) | Outer weighted R2 (1530-1698) | MAE | RMSE |
| --- | ---: | ---: | ---: | ---: |
| Zero prediction | - | 0.000000 | 0.534063 | 0.814151 |
| ARIMA delayed adjusted | - | -0.001092 | 0.534170 | 0.814574 |
| **GRU seed 0** | **0.025239** | **0.014974** | **0.530377** | **0.808252** |
| GRU seed 1 | 0.026024 | 0.014997 | 0.530283 | 0.808235 |

Seed 0, the primary run, improves weighted R2 by **1.497 percentage points**
over zero and **1.607 percentage points** over the delayed adjusted ARIMA. Its
weighted squared error is **1.605% lower** than that ARIMA's. On the same
6,274,576 rows it also has lower MAE and RMSE than both comparators.

The seed-0 validation-to-outer drop is `0.010265` R2. This is consistent with
a later-period regime shift and with the original solution's fold-to-fold
variation; the outer score remains positive. Validation is used for epoch and
model selection, so the outer number is the one reported as out-of-sample
performance.

## Seed stability

The two seeds were run with the same frozen protocol and differ only in random
seed:

| Quantity | Result |
| --- | ---: |
| Outer weighted R2 difference (seed 1 minus seed 0) | 0.000023 |
| Correlation of the 39 per-asset R2 values | 0.9915 |
| Mean absolute per-asset R2 difference | 0.000899 |
| Largest absolute per-asset R2 difference | 0.003048 |

The stability check supports the robustness of the result. It is not a search
for the best seed; both runs are reported.

## Training and early stopping

| Seed | Epochs trained | Best epoch | Best epoch-validation R2 | Final validation R2 | Mean seconds/epoch |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 10 | 8 | 0.025290 | 0.025239 | 215.3 |
| 1 | 11 | 9 | 0.026012 | 0.026024 | 215.5 |

Both runs stopped early after two consecutive non-improving epochs. Training
R2 continues to rise after the best checkpoint: for seed 0 it rises from
0.0492 at epoch 8 to 0.0707 at epoch 10 while validation R2 falls from 0.02529
to 0.02447. This is evidence of overfitting in later epochs. The pipeline
restores the best-validation weights, so the evaluated model is the epoch-8
checkpoint rather than the last epoch. The same pattern appears for seed 1:
training R2 reaches 0.0833 at epoch 11 while validation is below its epoch-9
peak.

`epochs.csv` contains full loss, R2, learning-rate, timing and date-range
history. `validation.csv` contains per-date epoch-validation and final-CV
metrics; the protocols are recorded explicitly in each row. The final CV
values agree closely with the best-epoch values despite the small difference
caused by separate final walk-forward evaluation.

![Training and validation curves](gru_training_curves.png)

## Per-asset results

Seed 0:

- positive weighted R2 on **39/39 assets**;
- beats the delayed adjusted ARIMA on weighted R2, MAE and RMSE on **39/39
  assets**;
- minimum weighted R2 `0.002325` (asset 28); maximum `0.036432` (asset 25);
- equal-asset mean R2 `0.014333`; median `0.012634`;
- difference from ARIMA ranges from `0.003044` to `0.036575`, with mean
  `0.015343` and median `0.013917`.

Seed 1 also has positive R2 on all 39 assets and beats ARIMA on every asset.
The full symbol-level comparison is in `per_asset_gru_vs_arima.csv`.

![Per-asset weighted R2](per_asset_r2.png)

## Per-date results

For seed 0 across the 169 outer dates:

- daily weighted R2 is positive on **157/169 dates**;
- the GRU beats the delayed adjusted ARIMA on **156/169 dates**;
- mean daily R2 `0.014699`; median `0.013109`;
- worst date 1571 (`-0.016850`); best date 1596 (`0.065975`).

The mean daily R2 is slightly different from the pooled weighted R2
(`0.014974`) because the official metric pools rows with their weights, while
this daily mean gives each date equal influence. Use the pooled value for the
headline and the daily series for stability/diagnostic discussion.

![Per-date weighted R2](outer_r2_by_date.png)

## Interpretation for the report

1. The GRU adds predictive value under the delayed-label protocol: it beats
   zero and a substantially stronger information set than ARIMA, on the same
   rows, at both aggregate and most asset/date levels.
2. The result is modest in absolute magnitude and is not evidence of a
   trading edge, profitability or a guarantee on future data.
3. The ARIMA's immediate-feedback R2 (`0.837915`) uses same-day prior target
   feedback and is not comparable. Only the delayed-label ARIMA table belongs
   in this comparison.
4. The test dates and winning-solution architecture were examined in earlier
   work. This is a shared retrospective re-evaluation, not a pristine new
   holdout or a pre-registered causal experiment.
5. The validation-to-outer drop and the widening train-validation gap argue
   for keeping the best checkpoint, retaining dropout/weight decay and using
   multiple seeds. They do not justify selecting new hyperparameters on the
   outer score.
6. Two seeds are a useful stability check but not a full uncertainty
   quantification. If space allows, report both individual runs and avoid
   presenting the better seed as the result.

## Report-ready files

| File | Purpose |
| --- | --- |
| `aggregate_comparison.csv` | Headline methods and metrics |
| `per_asset_gru_vs_arima.csv` | 39-asset GRU/ARIMA comparison and deltas |
| `per_date_gru_vs_arima.csv` | 169-date score comparison |
| `summary.json` | Machine-readable aggregates used in this digest |
| `gru_training_curves.png` | Train/validation R2 with best epoch markers |
| `outer_r2_by_date.png` | Daily GRU versus ARIMA R2 on the outer window |
| `per_asset_r2.png` | Per-asset GRU bars with ARIMA markers |

## Suggested report wording

> Under the team's common delayed-label evaluation window (1530-1698), the
> primary GRU run achieved a weighted R2 of 0.014974, compared with
> -0.001092 for the adjusted ARIMA and 0 for the zero forecast. Its weighted
> squared error was 1.60% lower than the ARIMA's, and it had lower MAE and RMSE.
> Performance was positive for all 39 assets and 157 of 169 dates. A second
> random seed produced a nearly identical weighted R2 (0.014997), supporting
> the stability of the result. The lower outer score relative to validation
> (0.025239) and the rise in training R2 after the best epoch show that the
> model is sensitive to regime change and overfitting; best-checkpoint
> restoration and early stopping therefore matter.
