"""Durable checkpoint and metrics helpers for long-running training jobs."""

import csv
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import torch


EPOCH_FIELDS = [
    "seed",
    "fold",
    "epoch",
    "train_loss_total",
    "train_loss_primary",
    "train_loss_aux_1",
    "train_loss_aux_2",
    "train_loss_aux_3",
    "train_loss_aux_4",
    "train_r2",
    "validation_loss",
    "validation_r2",
    "learning_rate",
    "epoch_seconds",
    "best_epoch",
    "best_validation_r2",
    "train_date_start",
    "train_date_end",
    "validation_date_start",
    "validation_date_end",
]

VALIDATION_FIELDS = [
    "seed",
    "fold",
    "stage",
    "epoch",
    "date_id",
    "n_observations",
    "weighted_loss",
    "weighted_r2",
    "protocol",
]

FOLD_FIELDS = [
    "seed",
    "fold",
    "score",
    "best_epoch",
    "train_date_start",
    "train_date_end",
    "validation_date_start",
    "validation_date_end",
]


def atomic_torch_save(payload: dict, path: str | Path) -> None:
    """Write a torch artifact atomically in its destination directory."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            torch.save(payload, temporary_file)
            temporary_file.flush()
            os.fsync(temporary_file.fileno())
        os.replace(temporary_path, destination)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def _atomic_json_save(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            json.dump(payload, temporary_file, indent=2, sort_keys=True, default=str)
            temporary_file.write("\n")
            temporary_file.flush()
            os.fsync(temporary_file.fileno())
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


class TrainingMetricsLogger:
    """Append structured run, epoch, validation-date, and fold metrics."""

    def __init__(self, run_dir: str | Path, metadata: dict, resume: bool = False):
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.metadata_path = self.run_dir / "run.json"
        self.state_path = self.run_dir / "cv_state.json"
        self.epochs_path = self.run_dir / "epochs.csv"
        self.validation_path = self.run_dir / "validation.csv"
        self.folds_path = self.run_dir / "folds.csv"

        if self.metadata_path.exists():
            if not resume:
                raise FileExistsError(
                    f"Run artifacts already exist at {self.run_dir}; use --resume "
                    "or choose a new run name."
                )
            with self.metadata_path.open(encoding="utf-8") as file:
                existing_metadata = json.load(file)
            if existing_metadata.get("identity") != metadata.get("identity"):
                raise ValueError(
                    "Saved run configuration/data identity does not match this run."
                )
            self.identity = existing_metadata.get("identity")
        elif resume:
            raise FileNotFoundError(
                f"Cannot resume: run metadata is missing at {self.metadata_path}."
            )
        else:
            existing_metrics = [
                path
                for path in (self.epochs_path, self.validation_path, self.folds_path)
                if path.exists()
            ]
            if existing_metrics:
                raise FileExistsError(
                    f"Run metrics already exist at {existing_metrics[0]}; use --resume "
                    "or choose a new run name."
                )
            metadata = dict(metadata)
            metadata["created_at_utc"] = datetime.now(timezone.utc).isoformat()
            _atomic_json_save(metadata, self.metadata_path)
            self.identity = metadata.get("identity")

        self.state = {"completed_folds": {}}
        if self.state_path.exists():
            with self.state_path.open(encoding="utf-8") as file:
                self.state = json.load(file)

        if not resume:
            for path, fields in (
                (self.epochs_path, EPOCH_FIELDS),
                (self.validation_path, VALIDATION_FIELDS),
                (self.folds_path, FOLD_FIELDS),
            ):
                if path.exists():
                    raise FileExistsError(
                        f"Run metrics already exist at {path}; use --resume "
                        "or choose a new run name."
                    )
                self._write_header(path, fields)
        else:
            self._validate_header(self.epochs_path, EPOCH_FIELDS)
            self._validate_header(self.validation_path, VALIDATION_FIELDS)
            self._validate_header(self.folds_path, FOLD_FIELDS)

    @staticmethod
    def _write_header(path: Path, fields: list[str]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as file:
            csv.DictWriter(file, fieldnames=fields).writeheader()

    @staticmethod
    def _validate_header(path: Path, fields: list[str]) -> None:
        if not path.exists():
            raise FileNotFoundError(f"Cannot resume: metrics file is missing at {path}.")
        with path.open(newline="", encoding="utf-8") as file:
            reader = csv.reader(file)
            header = next(reader, None)
        if header != fields:
            raise ValueError(f"Unexpected metrics schema in {path}.")

    @staticmethod
    def _append_rows(path: Path, fields: list[str], rows: list[dict]) -> None:
        if not rows:
            return
        with path.open("a", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
            writer.writerows(rows)
            file.flush()
            os.fsync(file.fileno())

    def record_epoch(self, row: dict) -> None:
        self._append_rows(self.epochs_path, EPOCH_FIELDS, [row])

    def record_validation(self, rows: list[dict]) -> None:
        self._append_rows(self.validation_path, VALIDATION_FIELDS, rows)

    def fold_state(self, fold: int) -> dict | None:
        return self.state.get("completed_folds", {}).get(str(fold))

    def record_fold(self, row: dict) -> None:
        existing_rows = []
        if self.folds_path.exists():
            with self.folds_path.open(newline="", encoding="utf-8") as file:
                existing_rows = list(csv.DictReader(file))
        existing_rows = [
            existing for existing in existing_rows
            if not (
                existing.get("seed") == str(row["seed"])
                and existing.get("fold") == str(row["fold"])
            )
        ]
        existing_rows.append(row)
        self._atomic_csv_save(self.folds_path, FOLD_FIELDS, existing_rows)

    def mark_fold_complete(self, fold: int, state: dict) -> None:
        self.state.setdefault("completed_folds", {})[str(fold)] = state
        _atomic_json_save(self.state, self.state_path)

    def rollback_fold_metrics(self, fold: int, completed_epoch: int) -> None:
        """Remove metrics beyond a durable checkpoint before replaying epochs."""
        self._filter_csv(
            self.epochs_path,
            EPOCH_FIELDS,
            lambda row: not (
                row["fold"] == str(fold)
                and int(row["epoch"]) > completed_epoch
            ),
        )
        self._filter_csv(
            self.validation_path,
            VALIDATION_FIELDS,
            lambda row: not (
                row["fold"] == str(fold)
                and row["stage"] == "epoch_validation"
                and int(row["epoch"]) > completed_epoch
            ),
        )

    def clear_final_validation(self, fold: int) -> None:
        self._filter_csv(
            self.validation_path,
            VALIDATION_FIELDS,
            lambda row: not (
                row["fold"] == str(fold)
                and row["stage"] == "final_cv"
            ),
        )

    def _filter_csv(self, path: Path, fields: list[str], keep) -> None:
        if not path.exists():
            return
        with path.open(newline="", encoding="utf-8") as file:
            rows = [row for row in csv.DictReader(file) if keep(row)]
        self._atomic_csv_save(path, fields, rows)

    @staticmethod
    def _atomic_csv_save(path: Path, fields: list[str], rows: list[dict]) -> None:
        temporary_path = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                newline="",
                encoding="utf-8",
                dir=path.parent,
                prefix=f".{path.name}.",
                suffix=".tmp",
                delete=False,
            ) as temporary_file:
                temporary_path = Path(temporary_file.name)
                writer = csv.DictWriter(
                    temporary_file,
                    fieldnames=fields,
                    extrasaction="ignore",
                )
                writer.writeheader()
                writer.writerows(rows)
                temporary_file.flush()
                os.fsync(temporary_file.fileno())
            os.replace(temporary_path, path)
        finally:
            if temporary_path is not None and temporary_path.exists():
                temporary_path.unlink()
