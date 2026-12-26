"""Add local Kaggle targets and weights to a saved forecast file."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb


KEYS = {"date_id", "time_id", "symbol_id"}


def attach_labels(predictions, raw_train, output):
    if output.exists():
        raise FileExistsError(output)
    if output.suffix.lower() not in {".csv", ".parquet"}:
        raise ValueError("Use a .csv or .parquet output path")
    raw_files = sorted(raw_train.glob("partition_id=*/part-*.parquet")) if raw_train.is_dir() else [raw_train]
    if not raw_files or any(not path.is_file() for path in raw_files):
        raise FileNotFoundError(f"Could not find Jane Street training Parquet files under {raw_train}")

    output.parent.mkdir(parents=True, exist_ok=True)
    with duckdb.connect() as connection, TemporaryDirectory(dir=output.parent) as temporary:
        connection.execute("SET memory_limit='2GB'")
        connection.execute("SET threads=4")
        source = (connection.read_csv(str(predictions)) if predictions.suffix.lower() == ".csv"
                  else connection.read_parquet(str(predictions)))
        names = {column.lower() for column in source.columns}
        if not KEYS.issubset(names) or names.intersection({"actual", "weight", "y_true", "responder_6"}):
            raise ValueError("Forecasts need date_id, time_id and symbol_id and must be detached from labels")
        source.create_view("forecasts")
        connection.read_parquet([str(p) for p in raw_files], hive_partitioning=False).create_view("market")
        n, first, last = connection.execute("SELECT count(*), min(date_id), max(date_id) FROM forecasts").fetchall()[0]
        if not n or first is None:
            raise ValueError("Forecast file contains no valid date IDs")

        joined = connection.sql("""
            SELECT p.*, r.responder_6 AS actual, r.weight
            FROM forecasts p
            LEFT JOIN (
                SELECT date_id, time_id, symbol_id, responder_6, weight
                FROM market WHERE date_id BETWEEN ? AND ?
            ) r USING (date_id, time_id, symbol_id)
            """, params=[first, last])
        pending = Path(temporary) / "joined.parquet"
        joined.write_parquet(str(pending), compression="zstd")
        connection.read_parquet(str(pending)).create_view("joined_result")
        rows, unique, valid = connection.execute("""
            SELECT count(*), count(DISTINCT (date_id, time_id, symbol_id)),
                count(*) FILTER (WHERE date_id IS NOT NULL AND time_id IS NOT NULL
                    AND symbol_id IS NOT NULL AND isfinite(actual) AND isfinite(weight) AND weight > 0)
            FROM joined_result
            """).fetchall()[0]
        if rows != n or unique != n or valid != n:
            raise ValueError(f"Expected {n} unique, labeled rows. Found {rows}, {unique} unique and {valid} valid.")
        if output.suffix.lower() == ".csv":
            csv_path = Path(temporary) / "joined.csv"
            connection.sql("SELECT * FROM joined_result ORDER BY date_id, time_id, symbol_id").write_csv(str(csv_path))
            csv_path.rename(output)
        else:
            pending.rename(output)
    return n


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path, help="Forecast CSV or Parquet with date/time/symbol IDs")
    parser.add_argument("--raw-train", required=True, type=Path, help="Local raw_data/train.parquet directory or file")
    parser.add_argument("--output", required=True, type=Path, help="Local CSV or Parquet destination")
    args = parser.parse_args()
    rows = attach_labels(args.predictions, args.raw_train, args.output)
    print(f"Attached local labels and weights to {rows:,} forecast rows.")


if __name__ == "__main__":
    main()
