"""Evaluation helpers for the single-seed GRU Part 2 run."""

import csv
import copy
import os
from pathlib import Path

import numpy as np
import polars as pl

from .config import COL_DATE, COL_ID, COL_TIME, COL_TARGET, COL_WEIGHT


def run_delayed_evaluation(
    model,
    df: pl.DataFrame,
    dates: np.ndarray,
    validation_start_index: int,
    evaluation_start: int,
    run_dir: Path,
    evaluation_end: int | None = None,
) -> None:
    """Update from warm-up dates, then save team-keyed predictions and metrics.

    The defaults infer the final date from the input, but the team comparison
    should explicitly pass 1530--1698 so both models use the same outer window.
    Metrics match ``STAT8003-Jane-Street/comparison/evaluation.py``: weighted R2
    uses sum(w*y^2) as its denominator, while MAE and RMSE are unweighted.
    Weighted MAE/RMSE are extra diagnostics and must not be compared with the
    ARIMA report's MAE/RMSE columns.
    """
    expected_symbols = set(range(39))
    evaluation_end = int(dates[-1]) if evaluation_end is None else int(evaluation_end)
    if evaluation_end < evaluation_start:
        raise ValueError("Evaluation end must not precede evaluation start.")
    evaluation_dates = dates[
        (dates >= evaluation_start) & (dates <= evaluation_end)
    ]
    if (
        not len(evaluation_dates)
        or int(evaluation_dates[0]) != evaluation_start
        or int(evaluation_dates[-1]) != evaluation_end
    ):
        raise ValueError(
            f"Evaluation dates {evaluation_start}--{evaluation_end} are not all present."
        )
    stream_start = int(dates[validation_start_index])
    stream_dates = dates[(dates >= stream_start) & (dates <= evaluation_end)]
    if not np.array_equal(
        stream_dates,
        np.arange(stream_dates[0], stream_dates[-1] + 1),
    ):
        raise ValueError("The warm-up and evaluation dates must be consecutive.")
    if evaluation_start <= int(stream_dates[0]):
        raise ValueError(
            "Evaluation must begin after the first validation date so the model "
            "has a warm-up period."
        )

    predictions_path = run_dir / "predictions.csv"
    predictions_parquet_path = run_dir / "predictions.parquet"
    metrics_path = run_dir / "metrics.csv"
    per_date_metrics_path = run_dir / "per_date_metrics.csv"
    partial_predictions_path = run_dir / "predictions.csv.tmp"
    partial_predictions_parquet_path = run_dir / "predictions.partial.parquet"
    partial_metrics_path = run_dir / "metrics.csv.tmp"
    partial_per_date_metrics_path = run_dir / "per_date_metrics.csv.tmp"
    completed_outputs = (
        predictions_path,
        predictions_parquet_path,
        metrics_path,
        per_date_metrics_path,
    )
    if all(path.exists() for path in completed_outputs):
        print(f"Part 2 outputs already exist in {run_dir}; leaving them unchanged.")
        return
    if any(path.exists() for path in completed_outputs):
        raise FileExistsError(
            f"Some Part 2 outputs already exist in {run_dir}; inspect them before resuming."
        )

    stream_frame = df.filter(
        (pl.col(COL_DATE) >= stream_start)
        & (pl.col(COL_DATE) <= evaluation_end)
    )
    date_frames = {
        int(key[0]): date_frame
        for key, date_frame in stream_frame.partition_by(
            COL_DATE,
            as_dict=True,
            maintain_order=True,
        ).items()
    }
    if set(date_frames) != set(int(date_id) for date_id in stream_dates):
        raise ValueError("Some warm-up or evaluation dates have no rows.")

    symbols_seen = set()
    model_eval = copy.deepcopy(model)
    with partial_predictions_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as prediction_file:
        wrote_header = False
        written_rows = 0
        valid_rows = 0
        for date_index, date_id in enumerate(stream_dates):
            date_id = int(date_id)
            if date_index:
                previous_date = date_frames.get(date_id - 1)
                if previous_date is None:
                    raise ValueError(
                        f"Missing previous date {date_id - 1} before update."
                    )
                model_eval.update(previous_date)

            if date_id < evaluation_start:
                continue

            df_date = date_frames[date_id]
            predictions, _ = model_eval.predict(df_date)
            if len(predictions) != df_date.height:
                raise ValueError(
                    f"Prediction count for date {date_id} does not match its rows."
                )
            if not np.isfinite(predictions).all():
                raise ValueError(f"Non-finite predictions found on date {date_id}.")

            target = df_date.get_column(COL_TARGET).to_numpy()
            weights = df_date.get_column(COL_WEIGHT).to_numpy()
            if np.any(np.isfinite(weights) & (weights < 0)):
                raise ValueError("Evaluation weights must not be negative.")
            valid_for_metrics = (
                np.isfinite(target)
                & np.isfinite(weights)
                & (weights >= 0)
            )
            symbols_seen.update(
                int(symbol_id)
                for symbol_id in df_date.get_column(COL_ID).unique().to_list()
            )
            output = df_date.select(
                [COL_DATE, COL_TIME, COL_ID, COL_WEIGHT]
            ).with_columns(
                pl.Series("y_true", target),
                pl.Series("y_pred", predictions),
                pl.Series("valid_for_metrics", valid_for_metrics),
            )
            output.write_csv(
                prediction_file,
                include_header=not wrote_header,
            )
            wrote_header = True
            written_rows += output.height
            valid_rows += int(valid_for_metrics.sum())

        prediction_file.flush()
        os.fsync(prediction_file.fileno())

    expected_evaluation_rows = int(
        df.filter(
            (pl.col(COL_DATE) >= evaluation_start)
            & (pl.col(COL_DATE) <= evaluation_end)
        ).height
    )
    if written_rows != expected_evaluation_rows:
        raise ValueError(
            "Part 2 prediction output lost rows: "
            f"wrote {written_rows}, expected {expected_evaluation_rows}."
        )
    if valid_rows == 0:
        raise ValueError("No valid evaluation rows were written.")
    if symbols_seen != expected_symbols:
        raise ValueError(
            "Part 2 prediction output must cover all 39 assets; "
            f"found {sorted(symbols_seen)}."
        )

    predictions = pl.scan_csv(partial_predictions_path)
    valid_predictions = predictions.filter(pl.col("valid_for_metrics"))
    metric_expressions = [
        pl.len().alias("n_observations"),
        pl.col(COL_WEIGHT).sum().alias("weight_sum"),
        (
            pl.col(COL_WEIGHT)
            * (pl.col("y_true") - pl.col("y_pred")) ** 2
        ).sum().alias("weighted_squared_error"),
        (
            pl.col(COL_WEIGHT) * pl.col("y_true") ** 2
        ).sum().alias("weighted_target_square"),
        (
            pl.col(COL_WEIGHT)
            * (pl.col("y_true") - pl.col("y_pred")).abs()
        ).sum().alias("weighted_absolute_error"),
        (
            pl.col("y_true") - pl.col("y_pred")
        ).abs().sum().alias("absolute_error"),
        (
            pl.col("y_true") - pl.col("y_pred")
        ).pow(2).sum().alias("squared_error"),
    ]
    aggregate = valid_predictions.select(metric_expressions).collect().row(
        0,
        named=True,
    )
    per_asset = (
        valid_predictions.group_by(COL_ID)
        .agg(metric_expressions)
        .sort(COL_ID)
        .collect()
    )
    per_date = (
        valid_predictions.group_by(COL_DATE)
        .agg(metric_expressions)
        .sort(COL_DATE)
        .collect()
    )
    found_symbols = set(int(symbol_id) for symbol_id in per_asset[COL_ID].to_list())
    if found_symbols != expected_symbols:
        raise ValueError(
            "The valid evaluation rows must cover all 39 assets; "
            f"found {sorted(found_symbols)}."
        )
    found_dates = set(int(date_id) for date_id in per_date[COL_DATE].to_list())
    expected_dates = set(int(date_id) for date_id in evaluation_dates)
    if found_dates != expected_dates:
        raise ValueError(
            "The valid evaluation rows do not cover the requested dates; "
            f"missing {sorted(expected_dates - found_dates)}."
        )

    def metric_values(values: dict) -> dict:
        weight_sum = values["weight_sum"]
        if not weight_sum or weight_sum <= 0:
            raise ValueError("No positive valid evaluation weight.")
        n_observations = values["n_observations"]
        if not n_observations or n_observations <= 0:
            raise ValueError("No valid evaluation rows.")
        weighted_target_square = values["weighted_target_square"]
        if weighted_target_square <= 0:
            raise ValueError("Undefined weighted R2.")
        weighted_mse = values["weighted_squared_error"] / weight_sum
        return {
            "n_observations": n_observations,
            "weight_sum": weight_sum,
            "weighted_squared_error": values["weighted_squared_error"],
            "weighted_target_square": weighted_target_square,
            "weighted_R2": 1.0
            - values["weighted_squared_error"] / weighted_target_square,
            "MAE": values["absolute_error"] / n_observations,
            "RMSE": float(np.sqrt(values["squared_error"] / n_observations)),
            "weighted_MAE": values["weighted_absolute_error"] / weight_sum,
            "weighted_RMSE": float(np.sqrt(weighted_mse)),
        }

    metric_fields = [
        "n_observations",
        "weight_sum",
        "weighted_squared_error",
        "weighted_target_square",
        "weighted_R2",
        "MAE",
        "RMSE",
        "weighted_MAE",
        "weighted_RMSE",
    ]

    def metric_row(asset: str | int, values: dict) -> dict:
        return {"asset": asset, **metric_values(values)}

    metric_rows = [metric_row("all", aggregate)]
    metric_rows.extend(
        metric_row(int(row[COL_ID]), row)
        for row in per_asset.iter_rows(named=True)
    )
    per_date_rows = [
        {"date_id": int(row[COL_DATE]), **metric_values(row)}
        for row in per_date.iter_rows(named=True)
    ]
    with partial_metrics_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as metrics_file:
        writer = csv.DictWriter(
            metrics_file,
            fieldnames=["asset", *metric_fields],
        )
        writer.writeheader()
        writer.writerows(metric_rows)
        metrics_file.flush()
        os.fsync(metrics_file.fileno())
    with partial_per_date_metrics_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as per_date_file:
        writer = csv.DictWriter(
            per_date_file,
            fieldnames=["date_id", *metric_fields],
        )
        writer.writeheader()
        writer.writerows(per_date_rows)
        per_date_file.flush()
        os.fsync(per_date_file.fileno())

    # Also write the contract expected by
    # STAT8003-Jane-Street/comparison/evaluation.py without materializing the
    # full prediction table in memory.
    predictions.select(
        [COL_DATE, COL_TIME, COL_ID, COL_WEIGHT, "y_true", "y_pred"]
    ).sink_parquet(str(partial_predictions_parquet_path))
    os.replace(partial_predictions_parquet_path, predictions_parquet_path)
    os.replace(partial_predictions_path, predictions_path)
    os.replace(partial_metrics_path, metrics_path)
    os.replace(partial_per_date_metrics_path, per_date_metrics_path)
    print(f"Part 2 predictions: {predictions_path}")
    print(f"Part 2 team-contract predictions: {predictions_parquet_path}")
    print(f"Part 2 metrics: {metrics_path}")
    print(f"Part 2 per-date metrics: {per_date_metrics_path}")
    print(
        "Aggregate: "
        f"weighted_R2={metric_rows[0]['weighted_R2']:.6f}, "
        f"MAE={metric_rows[0]['MAE']:.6f}, RMSE={metric_rows[0]['RMSE']:.6f}"
    )
