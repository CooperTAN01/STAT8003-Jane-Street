"""Fit and diagnose every dynamic ARIMA candidate for the asset-19 course case."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
import os

# Import core before NumPy and SciPy so each worker uses one numeric thread.
from core import ORDERS, STEPS, FINAL_FIRST, dump, fit_model, load, window

import numpy as np
import pandas as pd

from diagnostics_stage import inspect


ASSET = 19
CANDIDATES = {name: order for name, order in ORDERS.items() if name != "Mean"}
OUTPUT = Path(__file__).resolve().parents[1] / "results" / "diagnostics"


def diagnose(name, train, trend):
    p, q = CANDIDATES[name]
    result, fit = fit_model(train, (p, q), trend, cov=True)
    if result is None or fit["status"] != "ok":
        raise RuntimeError(f"{name} failed to fit: {fit['reason']}")
    inference = fit["parameter_inference"]
    if len(inference) != len(result.param_names) or not np.isfinite(
        [[item[field] for field in ("estimate", "standard_error", "pvalue")] for item in inference]
    ).all():
        raise RuntimeError(f"{name} has incomplete parameter inference")

    diagnostic, _, _ = inspect(result, train, p, q)
    keys = ("p", "d", "q", "trend", "observed_n", "grid_n", "missing_n", "status",
            "aic", "aicc", "bic", "llf", "min_AR_root", "min_MA_root", "seconds")
    identity = {"model": name, "p": p, "d": 0, "q": q, "trend": trend}
    return {**identity, **{key: fit[key] for key in keys}, **diagnostic}, [
        {**identity, **item} for item in inference
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-root", type=Path, required=True,
                        help="Experiment directory containing cache/development/symbol_19.npz")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--workers", type=int, default=min(len(CANDIDATES), os.cpu_count() or 1))
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")

    protocol = load(OUTPUT.parents[1] / "frozen_protocol.json")
    specs = [row for row in protocol["selected_dynamic_models"] if row["symbol_id"] == ASSET]
    settings = {(row["window"], row["trend"]) for row in specs}
    if len(settings) != 1 or {row["regime"] for row in specs} != {"delay", "immediate"}:
        raise ValueError("Expected one shared training window and trend for asset 19")
    length, trend = settings.pop()
    train, _, _, _ = window(args.cache_root, "development", ASSET, FINAL_FIRST, length, 0)
    if len(train) != length * STEPS or np.isinf(train).any():
        raise ValueError("Invalid development grid")

    workers = min(args.workers, len(CANDIDATES))
    results = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(diagnose, name, train, trend): name for name in CANDIDATES}
        for future in as_completed(futures):
            name = futures[future]
            results[name] = future.result()
            print(f"Completed {name}", flush=True)

    sample = {"symbol_id": ASSET, "training_start_date": FINAL_FIRST - length,
              "training_end_date": FINAL_FIRST - 1, "training_window_dates": length}
    diagnostics = [{**sample, **results[name][0]} for name in CANDIDATES]
    parameters = [{**sample, **item} for name in CANDIDATES for item in results[name][1]]
    table = pd.DataFrame(diagnostics)
    lags = [int(column[2:-2]) for column in table if column.startswith("LB") and column.endswith("_Q")]
    if lags != [30, 40, 60, 100] or not np.isfinite(table[[f"LB{k}_pvalue" for k in lags]]).all().all():
        raise ValueError("Missing Ljung-Box results")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = "asset19_all_candidate"
    diagnostics_name = f"{stem}_diagnostics.csv"
    parameters_name = f"{stem}_parameters.csv"
    table.to_csv(args.output_dir / diagnostics_name, index=False)
    pd.DataFrame(parameters).to_csv(args.output_dir / parameters_name, index=False)
    dump(args.output_dir / f"{stem}_diagnostics.json", {
        **sample,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "trend": trend,
        "training_observations": int(np.isfinite(train).sum()),
        "grid_positions": len(train),
        "test_data_used": False,
        "candidate_count": len(diagnostics),
        "parameter_count": len(parameters),
        "ljung_box_K": lags,
        "workers": workers,
        "diagnostics_csv": diagnostics_name,
        "parameters_csv": parameters_name,
    })
    print(f"Wrote diagnostics for {len(diagnostics)} models and {len(parameters)} parameters.", flush=True)


if __name__ == "__main__":
    main()
