"""Run the GRU baseline, a cheap smoke check, or the aligned team experiment."""

import argparse
import platform
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import polars as pl
import torch

from janestreet.config import (
    COL_DATE,
    COL_ID,
    COL_TARGET,
    COL_TIME,
    COL_WEIGHT,
    PATH_DATA,
    PATH_MODELS,
)
from janestreet.data_processor import DataProcessor
from janestreet.models.nn import NN
from janestreet.part2 import run_delayed_evaluation
from janestreet.pipeline import FullPipeline, PipelineCV, TEST_SIZE
from janestreet.setup_env import setup_environment
from janestreet.tracker import WandbTracker
from janestreet.training_artifacts import TrainingMetricsLogger
from janestreet.transformers import PolarsTransformer


def positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return value


parser = argparse.ArgumentParser(description="Run chronological Jane Street CV.")
parser.add_argument("--resume", action="store_true", help="Resume a saved run.")
parser.add_argument(
    "--preflight",
    action="store_true",
    help="Check paths, schema, GPU and modes without loading the feature matrix.",
)
parser.add_argument(
    "--smoke",
    action="store_true",
    help="One seed/fold/epoch on the latest 40 dates, for plumbing only.",
)
parser.add_argument(
    "--part2",
    action="store_true",
    help="Train one seed on fold 0 and export delayed-label team-comparison predictions.",
)
parser.add_argument(
    "--validation-only",
    action="store_true",
    help="Train one seed on fold 0 and report 1299-1498 validation without outer-test scoring.",
)
parser.add_argument(
    "--evaluation-start",
    type=int,
    default=1530,
    help="First date to score in --part2 mode.",
)
parser.add_argument(
    "--evaluation-end",
    type=int,
    default=1698,
    help="Last date to score in --part2 mode; the team comparison uses 1698.",
)
parser.add_argument("--start", type=int, default=700, help="First date_id to include.")
parser.add_argument(
    "--epochs",
    type=positive_int,
    default=None,
    help="Override the maximum epoch count; unchanged runs keep the configured value.",
)
parser.add_argument(
    "--checkpoint-every",
    type=positive_int,
    default=None,
    help="Override how often a resumable checkpoint is written.",
)
parser.add_argument(
    "--seed",
    type=int,
    default=0,
    help="Seed for --smoke, --part2 or --validation-only; full CV uses seeds 0-2.",
)
parser.add_argument(
    "--run-tag",
    default="",
    help="Short unique suffix for an iteration, e.g. baseline or dropout045.",
)
ARGS = parser.parse_args()

if ARGS.resume and ARGS.smoke:
    parser.error("--resume and --smoke cannot be used together.")
if ARGS.part2 and ARGS.smoke:
    parser.error("--part2 and --smoke cannot be used together.")
if ARGS.part2 and ARGS.validation_only:
    parser.error("--part2 and --validation-only cannot be combined.")
if ARGS.smoke and ARGS.validation_only:
    parser.error("--smoke and --validation-only cannot be combined.")

RUN_TAG = ARGS.run_tag.strip()
if RUN_TAG and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,39}", RUN_TAG):
    parser.error("--run-tag must be 1-40 letters, digits, hyphens or underscores.")
ONE_RUN_MODE = ARGS.smoke or ARGS.part2 or ARGS.validation_only
if ARGS.seed != 0 and not ONE_RUN_MODE:
    parser.error("--seed is only supported with --smoke, --part2 or --validation-only.")

TRACK = False
COMMENT = ""
CATEGORY = "model_ver27_ts"

MODEL_TYPE = "gru"
NUM = 3
LOAD_MODEL = False
REFIT = True
N_SPLITS = 2
START = ARGS.start
TRAIN_SIZE = None
SMOKE_DAYS = 40
# At 968 times per full date and a 1,000-row rolling window, 20 prior dates
# retain far more history than a rolling feature can consume.
SMOKE_LOOKBACK_DAYS = 20

params_nn = {
    "model_type": "gru",

    # ### Model 1
    # "hidden_sizes": [250, 150, 150],
    # "dropout_rates": [0.0, 0.0, 0.0],
    # "hidden_sizes_linear": [],
    # "dropout_rates_linear": [],
    # ###

    ### Model 2 (the baseline used for the first aligned experiment)
    "hidden_sizes": [500],
    "dropout_rates": [0.3, 0.0, 0.0],
    "hidden_sizes_linear": [500, 300],
    "dropout_rates_linear": [0.2, 0.1],
    ###

    "batch_size": 1,
    "early_stopping_patience": 1,
    "lr_refit": 0.0003,
    "lr": 0.0005,

    "epochs": 1000,
    "early_stopping": True,
    "lr_patience": 1000,
    "lr_factor": 0.5,
    "checkpoint_every": 5,
}


def read_available_dates() -> np.ndarray:
    """Read only date_id so preflight does not build the full feature matrix."""
    path = PATH_DATA / "train.parquet"
    if not path.exists():
        raise FileNotFoundError(
            f"Training parquet not found at {path}; set JANESTREET_DATA_ROOT."
        )
    return (
        pl.scan_parquet(str(path))
        .select(COL_DATE)
        .filter(pl.col(COL_DATE) >= START)
        .unique()
        .sort(COL_DATE)
        .collect()
        .get_column(COL_DATE)
        .to_numpy()
    )


def dev_split(dates: np.ndarray, n_splits: int) -> tuple[int, int]:
    """Return validation_start_index and fold-0 validation end."""
    test_size = (
        TEST_SIZE
        if len(dates) > TEST_SIZE * (n_splits + 1)
        else len(dates) // (n_splits + 1)
    )
    if test_size < 1:
        raise ValueError("Not enough dates for the requested chronological split.")
    validation_start_index = len(dates) - n_splits * test_size
    validation_end = int(dates[validation_start_index + test_size - 1])
    return validation_start_index, validation_end


def validate_part2_dates(dates: np.ndarray, validation_end: int) -> None:
    if ARGS.evaluation_end < ARGS.evaluation_start:
        raise ValueError("Evaluation end must not precede evaluation start.")
    if ARGS.evaluation_start <= validation_end:
        raise ValueError(
            f"Evaluation start {ARGS.evaluation_start} must be after "
            f"fold 0 validation end {validation_end}."
        )
    if ARGS.evaluation_start not in dates:
        raise ValueError(
            f"Evaluation start date {ARGS.evaluation_start} is not present."
        )
    if ARGS.evaluation_end not in dates:
        raise ValueError(f"Evaluation end date {ARGS.evaluation_end} is not present.")


def run_model_name(seed: int) -> str:
    name = f"{MODEL_TYPE}_{NUM}.{seed}_{START}_cv"
    if ARGS.validation_only:
        name += "_dev"
    if ARGS.part2:
        name += f"_part2_{ARGS.evaluation_start}_{ARGS.evaluation_end}"
    if ARGS.smoke:
        name += "_smoke"
    if ARGS.epochs is not None:
        name += f"_ep{ARGS.epochs}"
    if RUN_TAG:
        name += f"_{RUN_TAG}"
    return name


def main() -> None:
    setup_environment(TRACK)

    available_dates = read_available_dates()
    if not len(available_dates):
        raise ValueError("No dates were found at or after --start.")
    if ARGS.smoke:
        if len(available_dates) < SMOKE_DAYS:
            raise ValueError(f"--smoke needs at least {SMOKE_DAYS} dates.")
        smoke_dates = available_dates[-SMOKE_DAYS:]
        load_start_index = max(0, len(available_dates) - SMOKE_DAYS - SMOKE_LOOKBACK_DAYS)
        load_start = int(available_dates[load_start_index])
        load_end = int(smoke_dates[-1])
        planned_dates = smoke_dates
    else:
        load_start = START
        load_end = None
        planned_dates = available_dates

    n_splits = 1 if ARGS.smoke else N_SPLITS
    seeds = [ARGS.seed] if ONE_RUN_MODE else list(range(3))
    gpu_available = torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if gpu_available else "unavailable"
    gpu_memory_gib = (
        torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        if gpu_available
        else None
    )

    if not ARGS.preflight and not gpu_available:
        raise RuntimeError(
            "CUDA is not available. Run this job on an allocated GPU compute node."
        )

    mode = (
        "smoke"
        if ARGS.smoke
        else "validation-only"
        if ARGS.validation_only
        else "part2"
        if ARGS.part2
        else "full-cv"
    )
    processor_suffix = f"_{mode.replace('-', '_')}"
    if RUN_TAG:
        processor_suffix += f"_{RUN_TAG}"
    data_processor = DataProcessor(
        f"{MODEL_TYPE}_{NUM}.0_{START}_cv{processor_suffix}",
        skip_days=load_start,
        end_days=load_end,
    )
    features = data_processor.features

    validation_start_index = None
    validation_end = None
    if ARGS.part2 or ARGS.validation_only:
        validation_start_index, validation_end = dev_split(planned_dates, n_splits)
        if ARGS.part2:
            validate_part2_dates(planned_dates, validation_end)

    free_bytes = shutil.disk_usage(PATH_MODELS).free
    print(f"Mode: {mode}; seed(s): {seeds}; run tag: {RUN_TAG or '<none>'}")
    print(f"Host: {platform.node()}; GPU: {gpu_name}; CUDA available: {gpu_available}")
    if gpu_memory_gib is not None:
        print(f"GPU memory: {gpu_memory_gib:.2f} GiB")
    print(
        f"Data dates available from {int(available_dates[0])} to "
        f"{int(available_dates[-1])} ({len(available_dates)} dates)"
    )
    if ARGS.smoke:
        print(
            f"Smoke will process only dates {load_start}-{load_end}, then score the "
            f"latest {SMOKE_DAYS} dates for plumbing checks."
        )
    print(f"Free space at {PATH_MODELS}: {free_bytes / (1024 ** 3):.2f} GiB")

    if ARGS.preflight:
        path = PATH_DATA / "train.parquet"
        schema = pl.scan_parquet(str(path)).collect_schema().names()
        required = {
            COL_DATE,
            COL_TIME,
            COL_ID,
            COL_WEIGHT,
            COL_TARGET,
            *(f"feature_{index:02d}" for index in range(79)),
        }
        missing = sorted(required - set(schema))
        if missing:
            raise ValueError(f"Training parquet is missing required columns: {missing}")
        if ARGS.smoke:
            print("Smoke training dates: " + f"{int(planned_dates[0])}-{int(planned_dates[-1])}")
        elif ARGS.part2:
            print(
                f"Fold-0 validation ends {validation_end}; outer evaluation "
                f"{ARGS.evaluation_start}-{ARGS.evaluation_end}"
            )
        elif ARGS.validation_only:
            print(f"Fold-0 validation ends {validation_end}; outer evaluation skipped")
        print("Preflight passed. No feature matrix or training was loaded.")
        print("Next: run --smoke with a unique --run-tag on the allocated GPU node.")
        return

    df = data_processor.get_train_data()
    dates = df.select(pl.col(COL_DATE).unique().sort()).to_series().to_numpy()
    if ARGS.smoke:
        dates = dates[-SMOKE_DAYS:]
        df = df.filter(pl.col(COL_DATE).is_in(dates))
        if not np.array_equal(dates, planned_dates):
            raise ValueError("Smoke date slice does not match the planned dates.")
        print(
            f"Smoke loaded {df.height} rows, dates {int(dates.min())}-{int(dates.max())}; "
            f"features: {len(features)}"
        )
    else:
        print(f"Loaded {df.height} rows, dates {int(dates.min())}-{int(dates.max())}")

    print(f"Configuration: {params_nn}")

    for seed in seeds:
        model_name = run_model_name(seed)
        run_dir = Path(PATH_MODELS) / "training_runs" / model_name
        configuration = dict(params_nn)
        if ARGS.epochs is not None:
            configuration["epochs"] = ARGS.epochs
        if ARGS.checkpoint_every is not None:
            configuration["checkpoint_every"] = ARGS.checkpoint_every
        if ARGS.smoke:
            if ARGS.epochs is None:
                configuration["epochs"] = 1
            if ARGS.checkpoint_every is None:
                configuration["checkpoint_every"] = 1
        identity = {
            "model_name": model_name,
            "seed": seed,
            "start": START,
            "run_tag": RUN_TAG or None,
            "mode": mode,
            "n_splits": n_splits,
            "train_size": TRAIN_SIZE,
            "fold_indices": [0] if (ARGS.part2 or ARGS.validation_only) else None,
            "evaluation_start": ARGS.evaluation_start if ARGS.part2 else None,
            "evaluation_end": ARGS.evaluation_end if ARGS.part2 else None,
            "configuration": configuration,
            "features": list(features),
            "data": {
                "row_count": df.height,
                "date_count": len(dates),
                "date_start": int(dates.min()),
                "date_end": int(dates.max()),
            },
        }
        metadata = {
            "identity": identity,
            "configuration": configuration,
            "environment": {
                "python": sys.version,
                "platform": platform.platform(),
                "hostname": platform.node(),
                "torch": torch.__version__,
                "cuda": torch.version.cuda,
                "cuda_available": gpu_available,
                "gpu": gpu_name,
                "gpu_memory_gib": gpu_memory_gib,
            },
        }

        metrics_logger = TrainingMetricsLogger(
            run_dir,
            metadata,
            resume=ARGS.resume,
        )
        model = NN(**configuration, random_seed=seed)

        pipeline = FullPipeline(
            model,
            preprocessor=PolarsTransformer(features),
            run_name="full",
            name=model_name,
            load_model=LOAD_MODEL,
            features=features,
            refit=REFIT,
            change_lr=True,
        )

        wandb_tracker = None
        if TRACK:
            params = dict(configuration)
            params["n_splits"] = n_splits
            params["seed"] = seed
            params["start"] = START
            wandb_tracker = WandbTracker(
                model_name,
                params,
                category=CATEGORY,
                comment=COMMENT,
            )
            wandb_tracker.init_run(features)

        cv = PipelineCV(
            pipeline,
            wandb_tracker,
            n_splits=n_splits,
            train_size=TRAIN_SIZE,
        )
        scores = cv.fit(
            df,
            verbose=True,
            resume=ARGS.resume,
            metrics_logger=metrics_logger,
            run_identity=identity,
            seed=seed,
            fold_indices=[0] if (ARGS.part2 or ARGS.validation_only) else None,
        )

        if ARGS.part2:
            run_delayed_evaluation(
                model=cv.models[0],
                df=df,
                dates=dates,
                validation_start_index=validation_start_index,
                evaluation_start=ARGS.evaluation_start,
                evaluation_end=ARGS.evaluation_end,
                run_dir=run_dir,
            )
        elif ARGS.validation_only:
            print(
                "Validation-only run completed; no 1530-1698 evaluation was requested. "
                f"Scores: {scores}; artifacts: {run_dir}"
            )

        if wandb_tracker is not None:
            wandb_tracker.finish()


if __name__ == "__main__":
    main()
