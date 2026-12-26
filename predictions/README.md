# Local prediction files

Store each model and information regime in a separate local directory. A standard Parquet file should contain:

```text
date_id, time_id, symbol_id, weight, y_true, y_pred
```

The first three columns form a unique key. ARIMA's native files use `actual` for `y_true`, and `P_Delayed_Adjusted` or `P_Immediate_Selected` for `y_pred`.

Prediction files are ignored by Git because they are large. To score a standard model output from the repository root:

```bash
python comparison/evaluation.py "predictions/model/delayed/**/*.parquet"
```

For ARIMA native outputs, add `--arima delayed` or `--arima immediate`. Install the root `requirements.txt` first.
