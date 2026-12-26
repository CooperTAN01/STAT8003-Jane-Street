import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from janestreet.models.nn import CustomTensorDataset, NN
from janestreet.training_artifacts import TrainingMetricsLogger


def make_dataset(date_ids):
    time_steps = 4
    n_rows = len(date_ids) * time_steps
    rng = np.random.default_rng(12)
    return (
        rng.normal(size=(n_rows, 2)).astype(np.float32),
        rng.normal(size=(n_rows, 10)).astype(np.float32),
        rng.normal(size=n_rows).astype(np.float32),
        np.ones(n_rows, dtype=np.float32),
        np.zeros(n_rows, dtype=np.int64),
        np.repeat(date_ids, time_steps),
        np.tile(np.arange(time_steps), len(date_ids)),
        np.ones((n_rows, 10), dtype=bool),
    )


class TrainingArtifactTests(unittest.TestCase):
    def test_metrics_logger_rolls_back_uncheckpointed_epoch_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            logger = TrainingMetricsLogger(
                directory,
                {"identity": {"seed": 1}},
            )
            logger.record_epoch({"seed": 1, "fold": 0, "epoch": 1})
            logger.record_epoch({"seed": 1, "fold": 0, "epoch": 2})
            logger.record_validation(
                [
                    {
                        "seed": 1,
                        "fold": 0,
                        "stage": "epoch_validation",
                        "epoch": 1,
                        "date_id": 10,
                    },
                    {
                        "seed": 1,
                        "fold": 0,
                        "stage": "epoch_validation",
                        "epoch": 2,
                        "date_id": 11,
                    },
                    {
                        "seed": 1,
                        "fold": 0,
                        "stage": "final_cv",
                        "epoch": 1,
                        "date_id": 12,
                    },
                ]
            )

            logger.rollback_fold_metrics(fold=0, completed_epoch=1)

            with (Path(directory) / "epochs.csv").open(
                newline="",
                encoding="utf-8",
            ) as file:
                epoch_rows = list(csv.DictReader(file))
            with (Path(directory) / "validation.csv").open(
                newline="",
                encoding="utf-8",
            ) as file:
                validation_rows = list(csv.DictReader(file))

            self.assertEqual([row["epoch"] for row in epoch_rows], ["1"])
            self.assertEqual(
                [(row["stage"], row["epoch"]) for row in validation_rows],
                [("epoch_validation", "1"), ("final_cv", "1")],
            )

    def test_resume_rejects_mismatched_run_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            TrainingMetricsLogger(directory, {"identity": {"seed": 1}})

            with self.assertRaisesRegex(ValueError, "identity does not match"):
                TrainingMetricsLogger(
                    directory,
                    {"identity": {"seed": 2}},
                    resume=True,
                )

    def test_nn_saves_bestmodel_metrics_and_resumes_from_checkpoint(self):
        train_set = make_dataset([0, 1])
        val_set = make_dataset([2, 3])
        identity = {"seed": 4, "fold": 0, "date_start": 0, "date_end": 3}

        with tempfile.TemporaryDirectory() as directory:
            checkpoint_path = Path(directory) / "latest.pt"
            best_model_path = Path(directory) / "bestmodel_fold0.pt"
            epoch_records = []
            validation_records = []
            with patch.object(CustomTensorDataset, "T", 4):
                initial_model = NN(
                    model_type="gru",
                    hidden_sizes=[4],
                    dropout_rates=[0.0],
                    hidden_sizes_linear=[],
                    dropout_rates_linear=[],
                    lr_refit=0.0,
                    batch_size=1,
                    epochs=1,
                    early_stopping_patience=2,
                    random_seed=4,
                )
                initial_model.fit(
                    train_set,
                    val_set,
                    checkpoint_path=str(checkpoint_path),
                    best_model_path=str(best_model_path),
                    checkpoint_identity=identity,
                    epoch_callback=epoch_records.append,
                    validation_callback=validation_records.extend,
                )

                self.assertTrue(checkpoint_path.exists())
                self.assertTrue(best_model_path.exists())
                self.assertEqual(len(epoch_records), 1)
                self.assertEqual(
                    set(epoch_records[0]["train_metrics"]),
                    {"primary", "aux_1", "aux_2", "aux_3", "aux_4", "total"},
                )
                self.assertEqual(len(validation_records), 2)
                self.assertEqual(
                    {row["protocol"] for row in validation_records},
                    {"predict_date_then_update_same_date"},
                )

                completed_records = []
                completed_model = NN(
                    model_type="gru",
                    hidden_sizes=[4],
                    dropout_rates=[0.0],
                    hidden_sizes_linear=[],
                    dropout_rates_linear=[],
                    lr_refit=0.0,
                    batch_size=1,
                    epochs=1,
                    early_stopping_patience=2,
                    random_seed=4,
                )
                completed_model.fit(
                    train_set,
                    val_set,
                    checkpoint_path=str(checkpoint_path),
                    best_model_path=str(best_model_path),
                    resume=True,
                    checkpoint_identity=identity,
                    epoch_callback=completed_records.append,
                )
                self.assertEqual(completed_records, [])

                checkpoint = torch.load(checkpoint_path, weights_only=False)
                checkpoint["training_complete"] = False
                torch.save(checkpoint, checkpoint_path)
                resumed_records = []
                resumed_model = NN(
                    model_type="gru",
                    hidden_sizes=[4],
                    dropout_rates=[0.0],
                    hidden_sizes_linear=[],
                    dropout_rates_linear=[],
                    lr_refit=0.0,
                    batch_size=1,
                    epochs=2,
                    early_stopping_patience=2,
                    random_seed=4,
                )
                resumed_model.fit(
                    train_set,
                    val_set,
                    checkpoint_path=str(checkpoint_path),
                    best_model_path=str(best_model_path),
                    resume=True,
                    checkpoint_identity=identity,
                    epoch_callback=resumed_records.append,
                )

            self.assertEqual([record["epoch"] for record in resumed_records], [2])
            bestmodel = torch.load(best_model_path, weights_only=False)
            self.assertEqual(resumed_model.best_epoch, bestmodel["epoch"])

            mismatched_model = NN(
                model_type="gru",
                hidden_sizes=[4],
                dropout_rates=[0.0],
                hidden_sizes_linear=[],
                dropout_rates_linear=[],
                lr_refit=0.0,
                batch_size=1,
                epochs=2,
                early_stopping_patience=2,
                random_seed=4,
            )
            with patch.object(CustomTensorDataset, "T", 4):
                with self.assertRaisesRegex(ValueError, "identity does not match"):
                    mismatched_model.fit(
                        train_set,
                        val_set,
                        checkpoint_path=str(checkpoint_path),
                        best_model_path=str(best_model_path),
                        resume=True,
                        checkpoint_identity={"seed": 99},
                    )

    def test_pipeline_cv_records_date_scores_and_skips_completed_fold(self):
        try:
            import polars as pl
            from janestreet.pipeline import FullPipeline, PipelineCV
        except ModuleNotFoundError as error:
            if error.name == "polars":
                self.skipTest("polars is required for pipeline CV integration tests")
            raise

        dates = np.repeat(np.arange(6), 4)
        data = {
            "date_id": dates,
            "time_id": np.tile(np.arange(4), 6),
            "symbol_id": np.zeros(len(dates), dtype=np.int64),
            "weight": np.ones(len(dates), dtype=np.float32),
            "feature_00": np.linspace(-1.0, 1.0, len(dates), dtype=np.float32),
        }
        data.update(
            {
                f"responder_{index}": np.linspace(
                    0.1 * index,
                    1.0 + 0.1 * index,
                    len(dates),
                    dtype=np.float32,
                )
                for index in range(11)
            }
        )
        data.update(
            {
                "_responder_9_source_date": dates,
                "_responder_10_source_date_20": dates,
                "_responder_10_source_date_40": dates,
            }
        )
        frame = pl.DataFrame(data)
        model = NN(
            model_type="gru",
            hidden_sizes=[4],
            dropout_rates=[0.0],
            hidden_sizes_linear=[],
            dropout_rates_linear=[],
            lr_refit=0.0,
            batch_size=1,
            epochs=1,
            early_stopping_patience=1,
            random_seed=2,
        )

        with tempfile.TemporaryDirectory() as directory:
            model_root = Path(directory) / "models"
            run_dir = Path(directory) / "training_run"
            identity = {"model": "tiny", "dates": [0, 5], "seed": 2}
            with patch("janestreet.pipeline.PATH_MODELS", model_root):
                logger = TrainingMetricsLogger(run_dir, {"identity": identity})
                pipeline = FullPipeline(
                    model,
                    run_name="full",
                    name="tiny_seed2",
                    features=["feature_00"],
                )
                cv = PipelineCV(pipeline, tracker=None, n_splits=1)

                with patch.object(CustomTensorDataset, "T", 4):
                    scores = cv.fit(
                        frame,
                        resume=False,
                        metrics_logger=logger,
                        run_identity=identity,
                        seed=2,
                    )

                self.assertEqual(len(scores), 1)
                self.assertTrue((run_dir / "fold0").exists())
                with (run_dir / "validation.csv").open(
                    newline="",
                    encoding="utf-8",
                ) as file:
                    validation_rows = list(csv.DictReader(file))
                self.assertEqual(
                    [row["stage"] for row in validation_rows],
                    ["epoch_validation"] * 3 + ["final_cv"] * 3,
                )
                self.assertTrue((run_dir / "bestmodel_fold0.pt").exists())

                resumed_logger = TrainingMetricsLogger(
                    run_dir,
                    {"identity": identity},
                    resume=True,
                )
                resumed_cv = PipelineCV(pipeline, tracker=None, n_splits=1)
                resumed_scores = resumed_cv.fit(
                    frame,
                    resume=True,
                    metrics_logger=resumed_logger,
                    run_identity=identity,
                    seed=2,
                )

            self.assertEqual(scores, resumed_scores)
            self.assertEqual(len(resumed_cv.models), 1)


if __name__ == "__main__":
    unittest.main()
