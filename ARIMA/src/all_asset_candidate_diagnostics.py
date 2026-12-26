"""Complete the asset-level candidate diagnostic tables on development data."""
import argparse
import csv
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path

# The existing asset-19 runner imports core before NumPy to limit worker threads.
from course_asset19_diagnostics import ASSET, CANDIDATES, OUTPUT, diagnose
from core import FINAL_FIRST, STEPS, dump, load, window
from high_order import seed_high_order

import numpy as np
import pandas as pd


STEM = "all_asset_candidate"
LAGS = (30, 40, 60, 100)
CONFIG = ("window", "trend", "p", "q")
FIT_FIELDS = ("observed_n", "grid_n", "missing_n", "status", "aic", "aicc", "bic",
              "llf", "min_AR_root", "min_MA_root", "seconds")
PARAM_FIELDS = ("parameter", "estimate", "standard_error", "pvalue")


def csv_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def sample_info(symbol, length):
    return {"symbol_id": symbol, "training_start_date": FINAL_FIRST - length,
            "training_end_date": FINAL_FIRST - 1, "training_window_dates": length}


def model_info(name, trend):
    p, q = CANDIDATES[name]
    return {"model": name, "p": p, "d": 0, "q": q, "trend": trend}


def pack(diagnostic, parameters, symbol, length, source, initialization=""):
    sample = sample_info(symbol, length)
    return (
        {**sample, **diagnostic, "source": source, "initialization": initialization},
        [{**sample, **row, "source": source} for row in parameters],
    )


def from_selected(cache_root, symbol, length, trend, train, reference):
    path = cache_root / "results" / "diagnostics" / "tasks" / f"symbol_{symbol:02d}.json"
    if not path.is_file():
        return {}, []
    prior = load(path)
    if prior["symbol_id"] != symbol:
        raise ValueError("Unexpected symbol in the previous diagnostic cache")
    tests = {tuple(row[key] for key in CONFIG): row for row in prior["diagnostics"]}
    fits = {tuple(row[key] for key in CONFIG): row for row in prior["fits"]}
    reused = {}
    seeds = []
    for name, (p, q) in CANDIDATES.items():
        key = (length, trend, p, q)
        fit, test = fits.get(key), tests.get(key)
        if not fit or not test or fit["status"] != "ok":
            continue
        published = reference.get((symbol, length, trend, p, q))
        if (not published or fit["training_last_date"] != FINAL_FIRST - 1
                or fit["grid_n"] != len(train) or fit["observed_n"] != np.isfinite(train).sum()
                or any(not np.isclose(test[f"LB{k}_Q"], float(published[f"LB{k}_Q"]), rtol=1e-10)
                       for k in LAGS)):
            raise ValueError(f"Previous diagnostic does not match the published snapshot: {symbol}, {name}")
        identity = model_info(name, trend)
        diagnostic = {**identity, **{field: fit[field] for field in FIT_FIELDS},
                      **{field: value for field, value in test.items()
                         if field not in ("symbol_id", *CONFIG)}}
        parameters = [{**identity, **{field: par[field] for field in PARAM_FIELDS}}
                      for par in fit["parameter_inference"]]
        reused[name] = pack(diagnostic, parameters, symbol, length, "existing_selected_diagnostics")
        if p == 0 and q >= 19:
            seeds.append((q, name, fit))
    return reused, sorted(seeds, key=lambda item: item[0], reverse=True)


def run_one(name, train, trend, seed, checkpoint, signature):
    p, q = CANDIDATES[name]
    if q >= 19:
        # Keep worker history from affecting initialization after pool scheduling changes.
        from high_order import _warm
        _warm.clear()
        if seed:
            seed_high_order(train, (0, seed[0]), trend, seed[2])
    try:
        diagnostic, params = diagnose(name, train, trend)
        initialization = seed[1] if seed else "default"
    except RuntimeError:
        if not seed:
            raise
        _warm.clear()
        diagnostic, params = diagnose(name, train, trend)
        initialization = "default_retry"
    result = {"signature": signature, "diagnostic": diagnostic,
              "parameters": params, "initialization": initialization}
    dump(checkpoint, result)
    return result


def load_course_case():
    diagnostics = pd.read_csv(OUTPUT / "asset19_all_candidate_diagnostics.csv").to_dict("records")
    parameters = pd.read_csv(OUTPUT / "asset19_all_candidate_parameters.csv").to_dict("records")
    course = {}
    for row in diagnostics:
        name = row["model"]
        course[(ASSET, name)] = pack(
            row, [par for par in parameters if par["model"] == name], ASSET,
            row["training_window_dates"], "existing_asset19_course_case", "default")
    return course


def verify_and_write(results, symbols, output, workers, runtime):
    expected = {(symbol, name) for symbol in symbols for name in CANDIDATES}
    if set(results) != expected:
        raise ValueError(f"Missing model diagnoses: {sorted(expected.difference(results))}")
    rows = []
    parameters = []
    for symbol in symbols:
        for name, (p, q) in CANDIDATES.items():
            row, par = results[(symbol, name)]
            if row["status"] != "ok" or row["observed_n"] + row["missing_n"] != row["grid_n"]:
                raise ValueError(f"Invalid fit or sample size: {symbol}, {name}")
            if any(not 0 <= row[f"LB{k}_pvalue"] <= 1 or row[f"LB{k}_df"] != k - p - q for k in LAGS):
                raise ValueError(f"Invalid Ljung-Box diagnostic: {symbol}, {name}")
            if not all(np.isfinite(row[field]) for field in ("aic", "bic", "JB_pvalue", "ARCH10_pvalue")):
                raise ValueError(f"Incomplete diagnostic: {symbol}, {name}")
            if (len({item["parameter"] for item in par}) != len(par)
                    or len(par) != p + q + 1 + (row["trend"] == "c")
                    or not np.isfinite([[item[field] for field in PARAM_FIELDS[1:]] for item in par]).all()):
                raise ValueError(f"Invalid parameter inference: {symbol}, {name}")
            rows.append(row)
            parameters.extend(par)

    diagnostic_name = f"{STEM}_diagnostics.csv"
    parameter_name = f"{STEM}_parameters.csv"
    pd.DataFrame(rows).to_csv(output / diagnostic_name, index=False, lineterminator="\n")
    pd.DataFrame(parameters).to_csv(output / parameter_name, index=False, lineterminator="\n")
    summary = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "test_data_used": False,
        "symbol_count": len(symbols),
        "candidates_per_symbol": len(CANDIDATES),
        "diagnostic_count": len(rows),
        "parameter_count": len(parameters),
        "workers": workers,
        "runtime_seconds": round(runtime, 1),
        "diagnostic_sources": dict(Counter(row["source"] for row in rows)),
        "ljung_box_K": list(LAGS),
        "ljung_box_non_rejections_at_5pct": {
            str(k): sum(row[f"LB{k}_pvalue"] > .05 for row in rows) for k in LAGS
        },
        "ljung_box_no_rejection_at_all_K": sum(row["LB_all_pass"] for row in rows),
        "residual_jarque_bera_rejections": sum(row["JB_pvalue"] < .05 for row in rows),
        "arch10_rejections": sum(row["ARCH10_pvalue"] < .05 for row in rows),
        "diagnostics_csv": diagnostic_name,
        "parameters_csv": parameter_name,
    }
    dump(output / f"{STEM}_summary.json", summary)
    print(summary, flush=True)


def main():
    from time import perf_counter
    started = perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-root", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--reuse-selected", action="store_true",
                        help="Reuse matching fitted-model diagnostics from the original run directory")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")

    protocol = load(OUTPUT.parents[1] / "frozen_protocol.json")
    symbols = sorted({row["symbol_id"] for row in protocol["selected_dynamic_models"]})
    reference = {
        (int(row["symbol_id"]), int(row["window"]), row["trend"], int(row["p"]), int(row["q"])): row
        for row in csv_rows(OUTPUT / "diagnostics.csv")
    } if args.reuse_selected else {}
    result = load_course_case()
    tasks = []
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for symbol in symbols:
        if symbol == ASSET:
            continue
        specs = [row for row in protocol["selected_dynamic_models"] if row["symbol_id"] == symbol]
        settings = {(row["window"], row["trend"]) for row in specs}
        if len(settings) != 1 or {row["regime"] for row in specs} != {"delay", "immediate"}:
            raise ValueError(f"Expected shared window and trend for asset {symbol}")
        length, trend = settings.pop()
        train, _, _, _ = window(args.cache_root, "development", symbol, FINAL_FIRST, length, 0)
        if len(train) != length * STEPS or np.isinf(train).any():
            raise ValueError(f"Invalid development grid for asset {symbol}")
        digest = sha256(train.tobytes()).hexdigest()
        reused, seeds = from_selected(args.cache_root, symbol, length, trend, train, reference) \
            if args.reuse_selected else ({}, [])
        for name, (p, q) in CANDIDATES.items():
            key = (symbol, name)
            if name in reused:
                result[key] = reused[name]
                continue
            seed = next((item for item in seeds if item[0] < q), None) if p == 0 else None
            signature = [digest, length, trend, name, seed[1:] if seed else None]
            # Only the parameter values of a warm start are relevant to cache validity.
            if seed:
                signature[-1] = [seed[1], seed[2]["params"]]
            checkpoint = args.output_dir / "tasks" / STEM / f"symbol_{symbol:02d}_{name}.json"
            if checkpoint.is_file():
                cached = load(checkpoint)
                if cached["signature"] == signature:
                    result[key] = pack(cached["diagnostic"], cached["parameters"], symbol, length,
                                       "new_fit", cached["initialization"])
                    continue
            tasks.append((symbol, length, name, train, trend, seed, checkpoint, signature))

    # Start the largest fits first to reduce idle time at the end.
    tasks.sort(key=lambda t: sum(CANDIDATES[t[2]]), reverse=True)
    workers = min(len(tasks), args.workers)
    print(f"Ready: {len(result)} models, queued: {len(tasks)}, workers: {workers}", flush=True)
    failures = []
    if tasks:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(run_one, name, train, trend, seed, checkpoint, signature):
                       (symbol, length, name)
                       for symbol, length, name, train, trend, seed, checkpoint, signature in tasks}
            for completed, future in enumerate(as_completed(futures), start=1):
                symbol, length, name = futures[future]
                try:
                    record = future.result()
                except Exception as exc:
                    failures.append((symbol, name, str(exc)))
                    print(f"Failed asset {symbol} {name}: {exc}", flush=True)
                else:
                    result[symbol, name] = pack(record["diagnostic"], record["parameters"], symbol, length,
                                                "new_fit", record["initialization"])
                if completed % 10 == 0 or completed == len(tasks):
                    print(f"Finished {completed}/{len(tasks)} queued fits", flush=True)
    if failures:
        raise RuntimeError(f"{len(failures)} fits failed. Completed fits have been saved. {failures}")
    verify_and_write(result, symbols, args.output_dir, workers, perf_counter() - started)


if __name__ == "__main__":
    main()
