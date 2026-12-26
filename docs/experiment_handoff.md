# Experiment handoff

## Write the report

- [Ten-step asset 19 forecasts](../ARIMA/results/final/course_last10_case.csv) gives the forecast, 95% interval and comparison forecasts for the last ten observations. The locally restored version below also contains the observed values.
- [Data profile](data_profile/) contains aggregate sample counts, missingness, coverage and charts. The selected-asset files in this directory are from the preliminary data review. The course forecast case uses asset 19.
- [Report figures and formulas](report_assets/teal/) contains the teal figure exports and LaTeX equation source.
- [Candidate diagnoses](../ARIMA/results/diagnostics/all_asset_candidate_diagnostics.md) covers the ten dynamic candidates for all 39 assets.
- [ARIMA final results](../ARIMA/results/final/) contains headline, per-asset, per-date and per-asset-per-date metrics. The last of these is stored as sums and counts rather than precomputed ratios.
- [Screening](../ARIMA/results/screen/) and [order tuning](../ARIMA/results/tune/) contain window and model comparisons, per-origin fits and daily validation metrics.
- [GRU results](../GRU/learning/gru_results/) contains the reported comparison tables and training plots.

## Download forecasts

Get the files from [the forecast handoff release](https://github.com/CooperTAN01/STAT8003-Jane-Street/releases/tag/forecast-handoff-2026-12-26). The release manifest records the SHA-256 checksums and schema.

| File | Contents |
| --- | --- |
| arima-development-forecasts.zip | 5,850 candidate forecast arrays from screening and tuning. Each filename identifies the origin, asset, training window, trend and model. |
| arima-test-forecasts.parquet | Forecasts, interval bounds and fallback flags for the 6,274,576 test keys from dates 1530–1698. |

In the development ZIP, every array row represents a date, beginning at the origin in the filename. Columns correspond to time IDs 0 through 967. The arrays include delay and immediate forecasts and standard deviations, fallback flags and the fitted mean. Some positions on the evaluation grid have no corresponding asset observation. Join eligible observations by date_id, time_id and symbol_id when scoring.

In the test Parquet, use P_Delayed_Adjusted for the competition-like ARIMA comparison and P_Immediate_Selected for the immediate-feedback comparison. The files contain model-generated forecasts and join keys. Restore labels and sample weights from your own authorized copy of the training data.

## Restore and score locally

Run from the repository root. Install the dependencies and place the release Parquet in the local predictions directory, or adjust the paths. [Data setup](../data/README.md) explains the expected Kaggle layout.

~~~sh
python -m pip install -r requirements.txt
python comparison/attach_labels.py predictions/arima-test-forecasts.parquet --raw-train raw_data/train.parquet --output predictions/arima-test-labeled.parquet
python comparison/evaluation.py predictions/arima-test-labeled.parquet --arima delayed
python comparison/evaluation.py predictions/arima-test-labeled.parquet --arima immediate
python comparison/attach_labels.py ARIMA/results/final/course_last10_case.csv --raw-train raw_data/train.parquet --output predictions/course-last10-labeled.csv
~~~

The join checks that every forecast has exactly one target and one valid weight. Keep the restored files in local storage. The predictions directory is ignored by Git.

To test a blend, align the models by the three keys and use development forecasts to choose weights before scoring on 1530–1698. Match the delayed-label information rule when comparing ARIMA and GRU. The release contains ARIMA outputs. The GRU team member's per-row forecasts and training checkpoints are needed to reuse those runs directly.

## Run again from Kaggle inputs

- [ARIMA](../ARIMA/README.md) gives the pipeline and diagnostic entry points. To refit from scratch, place the authorized input data at the documented root and use ARIMA/run.py.
- [GRU](../GRU/README.md) gives the GPU environment, data paths, preflight and training commands. Start with preflight before submitting a GPU run.
