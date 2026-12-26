# Data

Download the Jane Street Real-Time Market Data Forecasting data from the [Kaggle competition page](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/data) according to its terms.

For a full ARIMA run, place the relevant files under:

```text
raw_data/train.parquet/partition_id=6/part-0.parquet
raw_data/train.parquet/partition_id=7/part-0.parquet
raw_data/train.parquet/partition_id=8/part-0.parquet
raw_data/train.parquet/partition_id=9/part-0.parquet
```

The command-line entry point accepts the parent directory through `--root`. Raw data are excluded from this public repository. Each contributor should obtain the data independently and comply with Kaggle's rules.
