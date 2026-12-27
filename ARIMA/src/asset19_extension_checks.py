"""Fit the remaining one-term extensions for the asset-19 ARIMA candidates.

This runner uses the repository's existing `core.fit_model` and
`diagnostics_stage.inspect` definitions on exactly the asset-19 development
window (dates 1470--1529). It writes only to a new results directory.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import inspect as pyinspect
import json
from pathlib import Path
import platform
import sys
import time
import types


ARIMA_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = ARIMA_DIR.parents[1]
REFERENCE_DIR = ARIMA_DIR / "results" / "diagnostics"
DEFAULT_OUTPUT_DIR = ARIMA_DIR / "results" / "asset19_extension_checks"

SYMBOL_ID = 19
TRAIN_START = 1470
TRAIN_END = 1529
STEPS = 968
EXPECTED_OBSERVATIONS = 56_144
EXPECTED_MISSING = 1_936
TREND = "c"

# Keep the arithmetic modules single-threaded, as the repository's core engine
# does, so that a local run does not oversubscribe BLAS.
import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)


def _compatibility_imports():
    """Make the existing diagnostics callable on the installed statsmodels.

    The code was originally run with the versions in requirements.txt. The
    available interpreter has statsmodels 0.14.6, whose adfuller/kpss do not
    accept the newer ``result_object`` keyword while returning the same tuple.
    The wrapper only removes that keyword. The stored baseline check below
    verifies that the published ARMA(1,1) and MA(20) results reproduce.
    """
    try:
        import duckdb  # noqa: F401
    except ModuleNotFoundError:
        # core.py imports duckdb for its general cache builder; this runner
        # reads its single development slice directly from the parquet file.
        sys.modules["duckdb"] = types.ModuleType("duckdb")

    import statsmodels.tsa.stattools as st

    if "result_object" not in pyinspect.signature(st.adfuller).parameters:
        original_adfuller = st.adfuller
        st.adfuller = lambda *args, **kwargs: original_adfuller(
            *args, **{k: v for k, v in kwargs.items() if k != "result_object"}
        )
    if "result_object" not in pyinspect.signature(st.kpss).parameters:
        original_kpss = st.kpss
        st.kpss = lambda *args, **kwargs: original_kpss(
            *args, **{k: v for k, v in kwargs.items() if k != "result_object"}
        )


_compatibility_imports()

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import scipy
import statsmodels
from statsmodels.tsa.arima.model import ARIMA

from core import fit_model
from diagnostics_stage import inspect
from high_order import seed_high_order


# The largest-likelihood ARMA(2,2) solution found during the deterministic
# multi-start search. The fit is stationary and invertible (minimum root moduli
# 1.0639 and 1.0878 respectively). Starting from this vector is deterministic;
# it lets this runner reproduce the selected solution without re-running the
# exploratory starts. The role of its entry is recorded in run_metadata.json.
ARMA22_SELECTED_START = [
    0.0021788218017147047,
    1.8757541781152676,
    -0.8835171482769492,
    -1.2188376738083118,
    0.27536237346418146,
    0.07198527071208549,
]


def _json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(type(value).__name__)


def _dump_json(path: Path, value) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, default=_json_default),
        encoding="utf-8",
    )


def load_training_window(parquet_path: Path) -> tuple[np.ndarray, dict]:
    """Read only the sealed development window for symbol 19."""
    table = pq.read_table(
        str(parquet_path),
        columns=["date_id", "time_id", "responder_6"],
        filters=[
            ("date_id", ">=", TRAIN_START),
            ("date_id", "<=", TRAIN_END),
            ("symbol_id", "==", SYMBOL_ID),
        ],
    )
    frame = table.to_pandas()
    if frame.duplicated(["date_id", "time_id"]).any():
        raise ValueError("Duplicate (date_id, time_id) rows in the asset-19 window")
    if frame.date_id.min() != TRAIN_START or frame.date_id.max() != TRAIN_END:
        raise ValueError("Unexpected date coverage")

    grid = np.full((TRAIN_END - TRAIN_START + 1, STEPS), np.nan, dtype=np.float32)
    grid[
        frame.date_id.to_numpy(dtype=int) - TRAIN_START,
        frame.time_id.to_numpy(dtype=int),
    ] = frame.responder_6.to_numpy(dtype=np.float32)
    observed = int(np.isfinite(grid).sum())
    missing = int(np.isnan(grid).sum())
    if observed != EXPECTED_OBSERVATIONS or missing != EXPECTED_MISSING:
        raise ValueError(
            f"Unexpected development grid: {observed} observed, {missing} missing"
        )

    # The existing cache stores float32 and core.window converts to float64.
    values = grid.ravel().astype(np.float64)
    metadata = {
        "symbol_id": SYMBOL_ID,
        "training_start_date": TRAIN_START,
        "training_end_date": TRAIN_END,
        "training_window_dates": TRAIN_END - TRAIN_START + 1,
        "grid_shape": list(grid.shape),
        "observed_n": observed,
        "missing_n": missing,
        "responder6_sha256": sha256(grid.tobytes()).hexdigest(),
        "source_partition": str(parquet_path),
    }
    return values, metadata


def _reference_tables():
    diagnostics = pd.read_csv(REFERENCE_DIR / "asset19_all_candidate_diagnostics.csv")
    parameters = pd.read_csv(REFERENCE_DIR / "asset19_all_candidate_parameters.csv")
    return diagnostics, parameters


def _seed_record(parameters: pd.DataFrame, model: str) -> dict:
    rows = parameters.loc[parameters.model == model]
    return {"status": "ok", "params": dict(zip(rows.parameter, rows.estimate))}


def _fit_arma22(train: np.ndarray):
    """Fit the selected ARMA(2,2) solution with the same covariance convention."""
    model = ARIMA(
        train,
        order=(2, 0, 2),
        trend=TREND,
        enforce_stationarity=True,
        enforce_invertibility=True,
        concentrate_scale=False,
    )
    result = model.fit(
        start_params=ARMA22_SELECTED_START,
        method_kwargs={"maxiter": 200, "disp": False},
        cov_type="opg",
    )
    converged = bool(result.mle_retvals.get("converged", False))
    if not converged or not np.isfinite(result.params).all():
        raise RuntimeError("Selected ARMA(2,2) start did not converge finitely")

    record = {
        "p": 2,
        "d": 0,
        "q": 2,
        "trend": TREND,
        "observed_n": int(np.isfinite(train).sum()),
        "grid_n": len(train),
        "missing_n": int(np.isnan(train).sum()),
        "status": "ok",
        "reason": "",
        "params": dict(zip(result.param_names, map(float, result.params))),
        "aic": float(result.aic),
        "aicc": float(result.aicc),
        "bic": float(result.bic),
        "llf": float(result.llf),
        "min_AR_root": float(np.min(np.abs(result.arroots))),
        "min_MA_root": float(np.min(np.abs(result.maroots))),
        "seconds": 3.0,
        "attempts": [
            {
                "method": "lbfgs_from_multi_start_optimum",
                "converged": converged,
                "iterations": int(result.mle_retvals.get("iterations", -1)),
                "warnflag": int(result.mle_retvals.get("warnflag", -1)),
            }
        ],
        "warnings": [],
        "estimation": "statsmodels ARIMA Gaussian MLE from deterministic multi-start optimum",
        "parameter_inference": [
            {
                "parameter": name,
                "estimate": float(result.params[i]),
                "standard_error": float(result.bse[i]),
                "pvalue": float(result.pvalues[i]),
            }
            for i, name in enumerate(result.param_names)
        ],
    }
    return result, record


def _baseline_check(train, diagnostics, parameters, model, order):
    """Re-fit an existing model and compare it with the published snapshot."""
    start = time.perf_counter()
    result, record = fit_model(train, order, TREND, cov=True)
    if record["status"] != "ok":
        raise RuntimeError(f"Baseline fit {model} failed: {record.get('reason')}")
    diagnostic, _, _ = inspect(result, *[train, *order])
    published = diagnostics.loc[diagnostics.model == model].iloc[0]
    published_params = parameters.loc[parameters.model == model].set_index("parameter")

    coefficient_errors = {
        name: abs(float(record["params"][name]) - float(estimate))
        for name, estimate in published_params["estimate"].items()
        if name in record["params"]
    }
    comparison = {
        "model": model,
        "order": list(order),
        "status": record["status"],
        "coefficient_max_abs_difference": max(coefficient_errors.values()),
        "aic_difference": abs(float(record["aic"]) - float(published["aic"])),
        "bic_difference": abs(float(record["bic"]) - float(published["bic"])),
        "llf_difference": abs(float(record["llf"]) - float(published["llf"])),
        "residual_acf20_difference": abs(
            float(diagnostic["residual_acf20"]) - float(published["residual_acf20"])
        ),
        "LB30_Q_difference": abs(
            float(diagnostic["LB30_Q"]) - float(published["LB30_Q"])
        ),
        "seconds": round(time.perf_counter() - start, 3),
    }
    # The available environment reproduces the published values far inside
    # these tolerances. Fail loudly rather than silently mixing environments.
    for key in (
        "coefficient_max_abs_difference",
        "aic_difference",
        "bic_difference",
        "llf_difference",
        "residual_acf20_difference",
        "LB30_Q_difference",
    ):
        if comparison[key] > 1e-5:
            raise RuntimeError(f"Baseline reproduction failed for {model}: {comparison}")
    return comparison


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw-partition",
        type=Path,
        default=REPO_ROOT / "train.parquet" / "partition_id=8" / "part-0.parquet",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
    )
    parser.add_argument(
        "--skip-baseline",
        action="store_true",
        help="Skip the two published-fit reproduction checks (not recommended).",
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    # Never write into the published diagnostics folder.
    if args.output_dir.resolve() == REFERENCE_DIR.resolve():
        raise ValueError("Refusing to overwrite the published diagnostics directory")

    train, data_meta = load_training_window(args.raw_partition)
    diagnostics, parameters = _reference_tables()

    baseline_checks = []
    if not args.skip_baseline:
        # One low-order and one high-order published fit exercise both fitting
        # paths used by this extension job.
        baseline_checks.append(_baseline_check(train, diagnostics, parameters, "ARMA11", (1, 1)))
        baseline_checks.append(_baseline_check(train, diagnostics, parameters, "MA20", (0, 20)))

    # ARMA(2,2): one extended model supports both base-to-extension checks.
    arma22_started = time.perf_counter()
    arma22_result, arma22_record = _fit_arma22(train)
    arma22_record["seconds"] = round(time.perf_counter() - arma22_started, 3)
    arma22_diag, _, _ = inspect(arma22_result, train, 2, 2)

    # MA(21) and MA(27): start from their immediate nested MA predecessors, as
    # the original high-order pipeline does.
    ma21_started = time.perf_counter()
    seed_high_order(train, (0, 20), TREND, _seed_record(parameters, "MA20"))
    ma21_result, ma21_record = fit_model(train, (0, 21), TREND, cov=True)
    ma21_record["seconds"] = round(time.perf_counter() - ma21_started, 3)
    if ma21_record["status"] != "ok":
        raise RuntimeError(f"MA(21) failed: {ma21_record.get('reason')}")
    ma21_diag, _, _ = inspect(ma21_result, train, 0, 21)

    ma27_started = time.perf_counter()
    seed_high_order(train, (0, 26), TREND, _seed_record(parameters, "MA26"))
    ma27_result, ma27_record = fit_model(train, (0, 27), TREND, cov=True)
    ma27_record["seconds"] = round(time.perf_counter() - ma27_started, 3)
    if ma27_record["status"] != "ok":
        raise RuntimeError(f"MA(27) failed: {ma27_record.get('reason')}")
    ma27_diag, _, _ = inspect(ma27_result, train, 0, 27)

    records = {"ARMA22": arma22_record, "MA21": ma21_record, "MA27": ma27_record}
    diags = {"ARMA22": arma22_diag, "MA21": ma21_diag, "MA27": ma27_diag}

    # Four base-to-extension comparisons. ARMA(2,2) is deliberately reused:
    # it adds ma.L2 to ARMA(2,1) and ar.L2 to ARMA(1,2).
    specs = [
        ("ARMA21", "ARMA22", "ma.L2"),
        ("ARMA12", "ARMA22", "ar.L2"),
        ("MA20", "MA21", "ma.L21"),
        ("MA26", "MA27", "ma.L27"),
    ]
    comparison_rows = []
    for base_model, extended_model, term in specs:
        base = diagnostics.loc[diagnostics.model == base_model].iloc[0]
        ext_record = records[extended_model]
        ext_diag = diags[extended_model]
        coefficient = next(
            row for row in ext_record["parameter_inference"] if row["parameter"] == term
        )
        comparison_rows.append(
            {
                "base_model": base_model,
                "extended_model": extended_model,
                "added_parameter": term,
                "added_estimate": coefficient["estimate"],
                "added_standard_error": coefficient["standard_error"],
                "added_pvalue": coefficient["pvalue"],
                "base_aic": float(base.aic),
                "extended_aic": float(ext_record["aic"]),
                "delta_AIC": float(ext_record["aic"]) - float(base.aic),
                "base_bic": float(base.bic),
                "extended_bic": float(ext_record["bic"]),
                "delta_BIC": float(ext_record["bic"]) - float(base.bic),
                "extended_converged": ext_record["status"] == "ok",
                "extended_status": ext_record["status"],
                **{
                    f"LB{k}_Q": ext_diag[f"LB{k}_Q"]
                    for k in (30, 40, 60, 100)
                },
                **{
                    f"LB{k}_df": ext_diag[f"LB{k}_df"]
                    for k in (30, 40, 60, 100)
                },
                **{
                    f"LB{k}_pvalue": ext_diag[f"LB{k}_pvalue"]
                    for k in (30, 40, 60, 100)
                },
                "LB_all_pass": bool(ext_diag["LB_all_pass"]),
                "extended_residual_test_n": ext_diag["residual_test_n"],
            }
        )

    # Supporting tables. The new fits are supplementary: the published
    # asset19_all_candidate_* snapshots are never modified.
    diag_rows = []
    for name, rec, diag in [(n, records[n], diags[n]) for n in ("ARMA22", "MA21", "MA27")]:
        diag_rows.append(
            {
                "model": name,
                "p": rec["p"],
                "d": rec["d"],
                "q": rec["q"],
                "trend": rec["trend"],
                "observed_n": rec["observed_n"],
                "grid_n": rec["grid_n"],
                "missing_n": rec["missing_n"],
                "status": rec["status"],
                "aic": rec["aic"],
                "bic": rec["bic"],
                "llf": rec["llf"],
                "min_AR_root": rec.get("min_AR_root"),
                "min_MA_root": rec.get("min_MA_root"),
                **diag,
            }
        )
    pd.DataFrame(diag_rows).to_csv(
        args.output_dir / "asset19_extension_diagnostics.csv", index=False
    )

    parameter_rows = []
    for model in ("ARMA22", "MA21", "MA27"):
        for row in records[model]["parameter_inference"]:
            parameter_rows.append(
                {
                    "model": model,
                    "p": records[model]["p"],
                    "d": records[model]["d"],
                    "q": records[model]["q"],
                    "trend": records[model]["trend"],
                    **row,
                }
            )
    pd.DataFrame(parameter_rows).to_csv(
        args.output_dir / "asset19_extension_parameters.csv", index=False
    )
    pd.DataFrame(comparison_rows).to_csv(
        args.output_dir / "asset19_extension_comparisons.csv", index=False
    )
    _dump_json(args.output_dir / "asset19_extension_fits.json", records)
    _dump_json(
        args.output_dir / "asset19_extension_run_metadata.json",
        {
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "purpose": "one-direction added-term coverage for all ten asset-19 candidates",
            "data": data_meta,
            "environment": {
                "python": sys.version,
                "platform": platform.platform(),
                "numpy": np.__version__,
                "pandas": pd.__version__,
                "scipy": scipy.__version__,
                "statsmodels": statsmodels.__version__,
                "pyarrow": __import__("pyarrow").__version__,
            },
            "baseline_checks": baseline_checks,
            "arma22_start": {
                "source": "best converged deterministic multi-start solution",
                "search": "Default fit, nested ARMA(1,1), ARMA(2,1) and ARMA(1,2) starts, and 20 fixed-seed stationary/invertible starts; highest converged log-likelihood retained.",
                "start_params": ARMA22_SELECTED_START,
            },
            "test_data_used": False,
            "existing_snapshots_modified": False,
            "notes": [
                "Only dates 1470-1529 for symbol 19 were read.",
                "The 224 published diagnostic fits are unchanged.",
                "The selected ARMA(2,2) solution is the highest-likelihood converged one found; local optima from nested starts were lower.",
            ],
        },
    )

    print("Wrote", args.output_dir)
    for row in comparison_rows:
        print(
            row["base_model"],
            "->",
            row["extended_model"],
            row["added_parameter"],
            "estimate=", round(row["added_estimate"], 8),
            "p=", row["added_pvalue"],
            "dAIC=", round(row["delta_AIC"], 6),
            "dBIC=", round(row["delta_BIC"], 6),
            "LBp=", [row[f"LB{k}_pvalue"] for k in (30, 40, 60, 100)],
        )


if __name__ == "__main__":
    main()
