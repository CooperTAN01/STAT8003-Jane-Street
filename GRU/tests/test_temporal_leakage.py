import unittest
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import polars as pl
import torch

from janestreet.models.nn import CustomTensorDataset, NN
from janestreet.data_processor import DataProcessor
from janestreet.part2 import run_delayed_evaluation
from janestreet.pipeline import FullPipeline, PipelineCV
from janestreet.transformers import PolarsTransformer


class CapturingModel:
    def __init__(self):
        self.features = None

    def fit(self, train_set, val_set, verbose):
        self.train_set = train_set
        self.val_set = val_set


class EchoSequenceModel:
    def predict(self, X, hidden=None, n_times=None):
        self.predict_input = X.copy()
        return X[:, 0], hidden

    def update(self, X, y, weights, n_times):
        self.update_input = X.copy()


class StatefulPredictionModel:
    def __init__(self):
        self.update_count = 0

    def update(self, df):
        self.update_count += 1

    def predict(self, df):
        return np.full(df.height, self.update_count, dtype=np.float32), None


class TemporalLeakageTests(unittest.TestCase):
    def test_data_processor_date_bounds_return_only_requested_slice(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "train.parquet"
            pl.DataFrame(
                {
                    "date_id": [0, 1, 2, 3, 4, 5],
                    "time_id": [0, 0, 0, 0, 0, 0],
                    "symbol_id": [0, 0, 0, 0, 0, 0],
                    "partition_id": [0, 0, 0, 0, 0, 0],
                    "value": [0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
                }
            ).write_parquet(path)
            processor = DataProcessor.__new__(DataProcessor)
            processor.skip_days = 2
            processor.end_days = 4
            with patch("janestreet.data_processor.PATH_DATA", Path(directory)):
                loaded = processor._load_data().collect()

        self.assertEqual(loaded["date_id"].to_list(), [2, 3, 4])
        self.assertEqual(loaded["value"].to_list(), [2.0, 3.0, 4.0])
        self.assertNotIn("partition_id", loaded.columns)

    def test_shifted_targets_track_future_dates_without_zero_filling(self):
        n_rows = 45
        data = {
            "symbol_id": np.zeros(n_rows, dtype=np.int64),
            "date_id": [10] * 5 + [11] * 40,
            "time_id": list(range(5)) + list(range(40)),
            "responder_6": np.arange(n_rows, dtype=np.float32),
            "responder_8": np.arange(n_rows, dtype=np.float32),
        }
        data.update(
            {
                f"responder_{index}": np.ones(n_rows, dtype=np.float32)
                for index in range(11)
                if index not in (6, 8)
            }
        )

        processed = DataProcessor._add_auxiliary_targets(pl.DataFrame(data))

        self.assertEqual(processed["responder_9"][0], 4.0)
        self.assertEqual(processed["responder_10"][0], 60.0)
        self.assertIsNone(processed["responder_9"][-1])
        self.assertIsNone(processed["responder_10"][-1])
        self.assertEqual(processed["_responder_9_source_date"][0], 10)
        self.assertEqual(processed["_responder_9_source_date"][1], 11)

        pipeline = FullPipeline(
            model=None,
            run_name="shift_boundary_test",
            save_to_disc=False,
        )
        masks = pipeline._get_responder_mask(processed, valid_start=11)
        self.assertTrue(masks[0, pipeline.responders.index("responder_9")])
        self.assertFalse(masks[1, pipeline.responders.index("responder_9")])
        self.assertFalse(masks[0, pipeline.responders.index("responder_10")])

    def test_responder_masks_exclude_sources_at_validation_start(self):
        data = {
            f"responder_{index}": [1.0, 1.0]
            for index in range(11)
        }
        data.update(
            {
                "_responder_9_source_date": [2, 4],
                "_responder_10_source_date_20": [3, 3],
                "_responder_10_source_date_40": [3, 4],
            }
        )
        pipeline = FullPipeline(
            model=None,
            run_name="mask_test",
            save_to_disc=False,
        )

        masks = pipeline._get_responder_mask(pl.DataFrame(data), valid_start=4)

        self.assertTrue(masks[0, pipeline.responders.index("responder_9")])
        self.assertFalse(masks[1, pipeline.responders.index("responder_9")])
        self.assertTrue(masks[0, pipeline.responders.index("responder_10")])
        self.assertFalse(masks[1, pipeline.responders.index("responder_10")])
        self.assertTrue(masks[:, pipeline.responders.index("responder_7")].all())

    def test_shifted_targets_follow_date_and_time_order(self):
        data = {
            "symbol_id": [0] * 5,
            "date_id": [3, 0, 4, 1, 2],
            "time_id": [0] * 5,
            "responder_6": [30.0, 0.0, 40.0, 10.0, 20.0],
            "responder_8": [30.0, 0.0, 40.0, 10.0, 20.0],
        }

        processed = DataProcessor._add_auxiliary_targets(pl.DataFrame(data))

        self.assertEqual(processed["responder_9"][1], 40.0)
        self.assertEqual(processed["_responder_9_source_date"][1], 4)
        self.assertIsNone(processed["responder_9"][3])

    def test_rolling_features_follow_date_and_time_order(self):
        processor = DataProcessor.__new__(DataProcessor)
        frame = pl.DataFrame(
            {
                "symbol_id": [0, 0, 0],
                "date_id": [2, 0, 1],
                "time_id": [0, 0, 0],
                "feature_06": [20.0, 0.0, 10.0],
            }
        )

        processed = processor._get_window_average_std(
            frame,
            cols=["feature_06"],
            n=2,
        )

        self.assertEqual(
            processed.filter(pl.col("date_id") == 1)[
                "feature_06_diff_rolling_avg_2"
            ][0],
            5.0,
        )

    def test_future_feature_changes_do_not_change_earlier_rolling_features(self):
        base = pl.DataFrame(
            {
                "symbol_id": [0] * 5,
                "date_id": [0, 1, 2, 3, 4],
                "time_id": [0] * 5,
                "feature_06": [1.0, 2.0, 3.0, 4.0, 5.0],
            }
        )
        altered = base.with_columns(
            pl.when(pl.col("date_id") == 4)
            .then(99.0)
            .otherwise(pl.col("feature_06"))
            .alias("feature_06")
        )
        processor = DataProcessor.__new__(DataProcessor)
        computed = processor._get_window_average_std(
            base,
            cols=["feature_06"],
            n=2,
        ).sort("date_id")
        changed = processor._get_window_average_std(
            altered,
            cols=["feature_06"],
            n=2,
        ).sort("date_id")
        feature_columns = [
            "feature_06_diff_rolling_avg_2",
            "feature_06_rolling_std_2",
        ]

        for column in feature_columns:
            self.assertEqual(
                computed.filter(pl.col("date_id") <= 3)[column]
                .fill_null(-1.0)
                .to_list(),
                changed.filter(pl.col("date_id") <= 3)[column]
                .fill_null(-1.0)
                .to_list(),
            )
        self.assertNotEqual(
            computed.filter(pl.col("date_id") == 4)[
                "feature_06_diff_rolling_avg_2"
            ][0],
            changed.filter(pl.col("date_id") == 4)[
                "feature_06_diff_rolling_avg_2"
            ][0],
        )

    def test_batched_sequences_are_sorted_by_time_then_symbol(self):
        times = np.array([1, 0, 2, 0, 1, 2])
        symbols = np.array([1, 0, 1, 1, 0, 0])
        dataset = CustomTensorDataset(
            X=(times * 10 + symbols).reshape(-1, 1),
            resp=np.ones((6, 10), dtype=np.float32),
            y=np.zeros(6, dtype=np.float32),
            weights=np.ones(6, dtype=np.float32),
            symbols=symbols,
            dates=np.full(6, 10),
            times=times,
            on_batch=True,
        )

        sequences, _, _, _, _ = dataset[0]

        self.assertTrue(
            torch.equal(
                sequences[:, :, 0],
                torch.tensor([[0.0, 10.0, 20.0], [1.0, 11.0, 21.0]]),
            )
        )

    def test_pipeline_orders_model_inputs_and_restores_prediction_row_order(self):
        frame = pl.DataFrame(
            {
                "date_id": [1, 1, 1, 1],
                "time_id": [1, 0, 1, 0],
                "symbol_id": [1, 1, 0, 0],
                "feature_00": [3.0, 1.0, 2.0, 0.0],
                "responder_6": [1.0, 1.0, 1.0, 1.0],
                "weight": [1.0, 1.0, 1.0, 1.0],
            }
        )
        model = EchoSequenceModel()
        pipeline = FullPipeline(
            model=model,
            run_name="row_order_test",
            features=["feature_00"],
            save_to_disc=False,
        )

        predictions, _ = pipeline.predict(frame)
        pipeline.update(frame)

        self.assertEqual(model.predict_input[:, 0].tolist(), [0.0, 1.0, 2.0, 3.0])
        self.assertEqual(predictions.tolist(), [3.0, 1.0, 2.0, 0.0])
        self.assertEqual(model.update_input[:, 0].tolist(), [0.0, 1.0, 2.0, 3.0])

    def test_pipeline_cv_rejects_unavailable_fold_indices(self):
        cross_validator = PipelineCV(model=None, tracker=None, n_splits=1)

        with self.assertRaisesRegex(ValueError, "unavailable folds"):
            cross_validator.fit(
                pl.DataFrame({"date_id": [1, 2]}),
                fold_indices=[1],
            )

    def test_part2_outputs_keyed_predictions_and_weighted_metrics(self):
        dates = np.arange(4)
        frame = pl.DataFrame(
            {
                "date_id": np.repeat(dates, 39),
                "time_id": np.zeros(4 * 39, dtype=np.int64),
                "symbol_id": np.tile(np.arange(39), 4),
                "responder_6": np.ones(4 * 39, dtype=np.float32),
                "weight": np.ones(4 * 39, dtype=np.float32),
            }
        )
        model = StatefulPredictionModel()

        with tempfile.TemporaryDirectory() as output_dir:
            run_delayed_evaluation(
                model=model,
                df=frame,
                dates=dates,
                validation_start_index=1,
                evaluation_start=3,
                run_dir=Path(output_dir),
            )

            predictions = pl.read_csv(Path(output_dir) / "predictions.csv")
            contract_predictions = pl.read_parquet(
                Path(output_dir) / "predictions.parquet"
            )
            metrics = pl.read_csv(Path(output_dir) / "metrics.csv")
            per_date_metrics = pl.read_csv(
                Path(output_dir) / "per_date_metrics.csv"
            )

        self.assertEqual(predictions.height, 39)
        self.assertEqual(contract_predictions.columns, [
            "date_id",
            "time_id",
            "symbol_id",
            "weight",
            "y_true",
            "y_pred",
        ])
        self.assertEqual(contract_predictions.height, 39)
        self.assertEqual(per_date_metrics.height, 1)
        self.assertEqual(per_date_metrics["date_id"].to_list(), [3])
        self.assertAlmostEqual(per_date_metrics["weighted_R2"][0], 0.0)
        self.assertEqual(predictions["date_id"].unique().to_list(), [3])
        self.assertEqual(set(predictions["symbol_id"].to_list()), set(range(39)))
        self.assertEqual(predictions["y_pred"].unique().to_list(), [2.0])
        aggregate = metrics.filter(pl.col("asset") == "all").row(0, named=True)
        self.assertAlmostEqual(aggregate["weighted_R2"], 0.0)
        self.assertAlmostEqual(aggregate["MAE"], 1.0)
        self.assertAlmostEqual(aggregate["RMSE"], 1.0)
        self.assertAlmostEqual(aggregate["weighted_MAE"], 1.0)
        self.assertAlmostEqual(aggregate["weighted_RMSE"], 1.0)
        self.assertEqual(metrics.height, 40)
        self.assertEqual(model.update_count, 0)

    def test_part2_metrics_match_team_convention_and_keep_zero_weight_rows(self):
        dates = np.arange(3)
        rows_per_date = 2 * 39
        target = np.ones(3 * rows_per_date, dtype=np.float32)
        target[2 * rows_per_date] = 10.0
        weights = np.ones(3 * rows_per_date, dtype=np.float32)
        weights[2 * rows_per_date] = 0.0
        frame = pl.DataFrame(
            {
                "date_id": np.repeat(dates, rows_per_date),
                "time_id": np.tile(np.repeat([0, 1], 39), 3),
                "symbol_id": np.tile(np.arange(39), 3 * 2),
                "responder_6": target,
                "weight": weights,
            }
        )

        with tempfile.TemporaryDirectory() as output_dir:
            run_delayed_evaluation(
                model=StatefulPredictionModel(),
                df=frame,
                dates=dates,
                validation_start_index=0,
                evaluation_start=2,
                evaluation_end=2,
                run_dir=Path(output_dir),
            )
            metrics = pl.read_csv(Path(output_dir) / "metrics.csv")

        aggregate = metrics.filter(pl.col("asset") == "all").row(0, named=True)
        self.assertEqual(aggregate["n_observations"], 78)
        self.assertAlmostEqual(aggregate["weighted_R2"], 0.0)
        self.assertAlmostEqual(aggregate["MAE"], 85.0 / 78.0)
        self.assertAlmostEqual(aggregate["RMSE"], np.sqrt(141.0 / 78.0))
        self.assertAlmostEqual(aggregate["weighted_MAE"], 1.0)
        self.assertAlmostEqual(aggregate["weighted_RMSE"], 1.0)
        asset_zero = metrics.filter(pl.col("asset") == "0").row(0, named=True)
        self.assertEqual(asset_zero["n_observations"], 2)
        self.assertAlmostEqual(asset_zero["MAE"], 4.5)
        self.assertAlmostEqual(asset_zero["RMSE"], np.sqrt(32.5))
        self.assertAlmostEqual(asset_zero["weighted_MAE"], 1.0)

    def test_delayed_evaluation_never_updates_on_the_date_before_predicting_it(self):
        class RecordingModel:
            events = []

            def update(self, df):
                self.__class__.events.append(
                    ("update", int(df.get_column("date_id")[0]))
                )

            def predict(self, df):
                date_id = int(df.get_column("date_id")[0])
                self.__class__.events.append(("predict", date_id))
                return np.zeros(df.height, dtype=np.float32), None

        dates = np.arange(5)
        frame = pl.DataFrame(
            {
                "date_id": np.repeat(dates, 39),
                "time_id": np.zeros(5 * 39, dtype=np.int64),
                "symbol_id": np.tile(np.arange(39), 5),
                "responder_6": np.ones(5 * 39, dtype=np.float32),
                "weight": np.ones(5 * 39, dtype=np.float32),
            }
        )

        with tempfile.TemporaryDirectory() as output_dir:
            run_delayed_evaluation(
                model=RecordingModel(),
                df=frame,
                dates=dates,
                validation_start_index=1,
                evaluation_start=3,
                evaluation_end=4,
                run_dir=Path(output_dir),
            )

        self.assertEqual(
            RecordingModel.events,
            [
                ("update", 1),
                ("update", 2),
                ("predict", 3),
                ("update", 3),
                ("predict", 4),
            ],
        )

    def test_mask_is_preserved_without_dropping_sequence_rows(self):
        time_steps = CustomTensorDataset.T
        n_rows = 2 * time_steps
        resp = np.ones((n_rows, 10), dtype=np.float32)
        resp_mask = np.ones_like(resp, dtype=bool)
        resp_mask[-40:, -1] = False
        resp_mask[-40:, -2] = False

        dataset = CustomTensorDataset(
            X=np.zeros((n_rows, 2), dtype=np.float32),
            resp=resp,
            y=np.zeros(n_rows, dtype=np.float32),
            weights=np.ones(n_rows, dtype=np.float32),
            symbols=np.zeros(n_rows, dtype=np.int64),
            dates=np.repeat([10, 11], time_steps),
            times=np.tile(np.arange(time_steps), 2),
            resp_mask=resp_mask,
            on_batch=False,
        )

        _, _, _, _, day_mask = dataset[1]

        self.assertEqual(len(dataset), 2)
        self.assertEqual(day_mask.shape, (1, time_steps, 10))
        self.assertFalse(day_mask[0, -1, -1])

    def test_auxiliary_loss_ignores_masked_targets(self):
        model = NN(
            model_type="gru",
            hidden_sizes=[2],
            dropout_rates=[0.0],
            hidden_sizes_linear=[],
            dropout_rates_linear=[],
        )
        predictions = torch.tensor([0.0, 0.0])
        weights = torch.ones(2)
        mask = torch.tensor([True, False])

        loss_a = model._auxiliary_loss(
            predictions,
            torch.tensor([1.0, 100.0]),
            weights,
            mask,
        )
        loss_b = model._auxiliary_loss(
            predictions,
            torch.tensor([1.0, -100.0]),
            weights,
            mask,
        )

        self.assertTrue(torch.isclose(loss_a, loss_b))

    def test_early_stopping_requires_validation_data(self):
        model = NN(
            model_type="gru",
            hidden_sizes=[2],
            dropout_rates=[0.0],
            hidden_sizes_linear=[],
            dropout_rates_linear=[],
            early_stopping=True,
        )

        with self.assertRaisesRegex(ValueError, "Validation data is required"):
            model.fit(train_set=(), val_set=None)

    def test_pipeline_rejects_overlapping_train_and_validation_dates(self):
        pipeline = FullPipeline(
            model=SimpleNamespace(features=None),
            run_name="chronology_test",
            save_to_disc=False,
        )

        with self.assertRaisesRegex(ValueError, "must all precede validation"):
            pipeline.fit(
                df=pl.DataFrame({"date_id": [1, 2]}),
                df_valid=pl.DataFrame({"date_id": [2, 3]}),
            )

    def test_preprocessor_is_fit_on_training_rows_only(self):
        def make_frame(date_id, feature_values):
            n_rows = len(feature_values)
            data = {
                "date_id": [date_id] * n_rows,
                "time_id": list(range(n_rows)),
                "symbol_id": [0] * n_rows,
                "weight": [1.0] * n_rows,
                "feature_00": feature_values,
                "feature_time_id": list(range(n_rows)),
                "_responder_9_source_date": [date_id] * n_rows,
                "_responder_10_source_date_20": [date_id] * n_rows,
                "_responder_10_source_date_40": [date_id] * n_rows,
            }
            data.update(
                {
                    f"responder_{index}": [1.0] * n_rows
                    for index in range(11)
                }
            )
            return pl.DataFrame(data)

        model = CapturingModel()
        pipeline = FullPipeline(
            model=model,
            preprocessor=PolarsTransformer(["feature_00", "feature_time_id"]),
            run_name="scaler_fit_test",
            features=["feature_00", "feature_time_id"],
            save_to_disc=False,
        )

        pipeline.fit(
            df=make_frame(1, [0.0, 2.0]),
            df_valid=make_frame(2, [100.0, 100.0]),
        )

        self.assertEqual(
            pipeline.preprocessor.statistics_mean_std["feature_00"]["mean"],
            1.0,
        )


if __name__ == "__main__":
    unittest.main()
