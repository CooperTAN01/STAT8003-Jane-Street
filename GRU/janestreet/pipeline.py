"""Custom pipeline classes.

These classes are designed to facilitate model training, cross-validation, and testing 
on time series data, with additional functionalities for model management.

Classes:
    FullPipeline: A custom pipeline for model training, saving, loading, and updating.
    PipelineEnsemble: An ensemble pipeline that aggregates predictions from multiple models.
    PipelineCV: A cross-validation pipeline designed for time series data.
"""

import copy
import gc
import os


import joblib
import numpy as np
import polars as pl

from tqdm.auto import tqdm

from sklearn.base import clone
from sklearn.base import BaseEstimator

import torch

from .config import PATH_MODELS, COL_TARGET, COL_ID, COL_DATE, COL_TIME, COL_WEIGHT, COLS_RESPONDERS
from . import utils
from .metrics import r2_weighted
from .models.nn import NN
from .tracker import WandbTracker


TEST_SIZE = 200
GAP = 0


class FullPipeline:
    """Custom pipeline for model management and time series training.

    This class provides methods for fitting, predicting, updating, saving, and loading models.

    Attributes:
        model (BaseEstimator): The model to be used.
        preprocessor: Optional data preprocessing pipeline.
        name (str): Name of the model for saving/loading purposes.
        load_model (bool): Flag indicating whether to load the model from disk.
        features (list[str] or None): List of feature names to use.
        save_to_disc (bool): Flag indicating whether to save the model to disk.
        refit (bool): Flag indicating whether to refit the model during updates.
        change_lr (bool): Flag indicating whether to change learning rate (if load is True).
        col_target (str): Name of the target column.
    """
    def __init__(
            self,
            model: BaseEstimator,
            preprocessor = None,
            run_name: str = "",
            name: str = "",
            load_model: bool = False,
            features: list | None = None,
            save_to_disc: bool = True,
            refit = True,
            change_lr = False,
            col_target = COL_TARGET,
    ) -> None:
        """Initializes the FullPipeline.

        Args:
            model (BaseEstimator): The model to be used.
            preprocessor: Optional preprocessing pipeline.
            run_name (str): Name of the current run.
            name (str): Name of the model for saving/loading purposes.
            load_model (bool): Whether to load the model from disk.
            features (list[str] or None): List of feature names to use.
            save_to_disc (bool): Whether to save the model to disk.
            refit (bool): Whether to refit the model during updates.
            change_lr (bool): Whether to change learning rate (if load is True).
            col_target (str): Name of the target column.
        """
        self.model = model
        self.preprocessor = preprocessor
        self.name = name
        self.load_model = load_model
        self.features = features
        self.save_to_disc = save_to_disc
        self.refit = refit
        self.change_lr = change_lr
        self.col_target = col_target

        self.responders = [i for i in COLS_RESPONDERS if i != self.col_target]

        self.set_run_name(run_name)
        self.path = os.path.join(PATH_MODELS, f"{self.run_name}")

    def set_run_name(self, run_name: str) -> None:
        """Sets the run name for the model.

        Args:
            run_name (str): The name of the run.

        """
        self.run_name = run_name
        self.path = os.path.join(PATH_MODELS, f"{self.run_name}")
        if self.save_to_disc:
            utils.create_folder(self.path)

    def _get_responder_mask(
        self,
        df: pl.DataFrame,
        valid_start: int | None = None,
    ) -> np.ndarray:
        """Builds per-responder validity masks for auxiliary losses."""
        responder_values = np.asarray(
            df.select(self.responders).to_numpy(),
            dtype=np.float64,
        )
        masks = np.isfinite(responder_values)

        source_date_columns = {
            "responder_9": ["_responder_9_source_date"],
            "responder_10": [
                "_responder_10_source_date_20",
                "_responder_10_source_date_40",
            ],
        }
        for responder, columns in source_date_columns.items():
            if responder not in self.responders:
                continue
            responder_index = self.responders.index(responder)
            for column in columns:
                if column not in df.columns:
                    raise ValueError(
                        f"Missing {column}; regenerate data with DataProcessor "
                        "to track shifted auxiliary targets."
                    )
                source_dates = (
                    df.get_column(column)
                    .fill_null(-1)
                    .cast(pl.Int64)
                    .to_numpy()
                )
                source_valid = source_dates >= 0
                if valid_start is not None:
                    source_valid &= source_dates < valid_start
                masks[:, responder_index] &= source_valid

        return masks

    def fit(
        self,
        df: pl.DataFrame | None = None,
        df_valid: pl.DataFrame | None = None,
        verbose: bool = False,
        training_context: dict | None = None,
    ) -> None:
        """Fits the model pipeline.

        Args:
            df (pl.DataFrame | None): DataFrame containing training data.
            df_valid (pl.DataFrame | None): DataFrame containing validation data.
            verbose (bool): Whether to enable verbose output during fitting.

        """
        if not self.load_model:
            self.model.features = self.features

            valid_start = None
            if df_valid is not None:
                valid_start = df_valid.get_column(COL_DATE).min()
                train_end = df.get_column(COL_DATE).max()
                if valid_start is None or train_end is None or train_end >= valid_start:
                    raise ValueError(
                        "Training dates must all precede validation dates."
                    )

            weights_train = df.select(COL_WEIGHT).to_series().to_numpy()
            dates_train = df.select(COL_DATE).to_series().to_numpy()
            times_train = df.select(COL_TIME).to_series().to_numpy()
            stocks_train = df.select(COL_ID).to_series().to_numpy()

            resp_train = df.select(self.responders).to_numpy()
            resp_mask_train = self._get_responder_mask(df, valid_start)
            resp_train = np.nan_to_num(
                resp_train,
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            )

            if self.preprocessor is not None:
                df = self.preprocessor.fit_transform(df)
                if df_valid is not None:
                    df_valid = self.preprocessor.transform(df_valid)

            X_train = df.select(self.features).to_numpy()
            y_train = df.select(self.col_target).to_series().to_numpy()

            train_set = (
                X_train,
                resp_train,
                y_train,
                weights_train,
                stocks_train,
                dates_train,
                times_train,
                resp_mask_train,
            )
            val_set = None
            if df_valid is not None:
                weights_valid = df_valid.select(COL_WEIGHT).to_series().to_numpy()
                dates_valid = df_valid.select(COL_DATE).to_series().to_numpy()
                times_valid = df_valid.select(COL_TIME).to_series().to_numpy()
                stocks_valid = df_valid.select(COL_ID).to_series().to_numpy()
                resp_valid = df_valid.select(self.responders).to_numpy()
                resp_mask_valid = np.isfinite(
                    np.asarray(resp_valid, dtype=np.float64)
                )
                resp_valid = np.nan_to_num(
                    resp_valid,
                    nan=0.0,
                    posinf=0.0,
                    neginf=0.0,
                )
                y_valid = df_valid.select(self.col_target).to_series().to_numpy()
                X_valid = df_valid.select(self.features).to_numpy()
                val_set = (
                    X_valid,
                    resp_valid,
                    y_valid,
                    weights_valid,
                    stocks_valid,
                    dates_valid,
                    times_valid,
                    resp_mask_valid,
                )

            del df, df_valid
            gc.collect()

            if training_context is None:
                self.model.fit(train_set, val_set, verbose)
            elif isinstance(self.model, NN):
                self.model.fit(
                    train_set,
                    val_set,
                    verbose,
                    **training_context,
                )
            else:
                raise TypeError(
                    "Training artifacts are only supported by janestreet.models.nn.NN."
                )
            if self.save_to_disc:
                self.save()
        else:
            self.load()

    def predict(
        self,
        df: pl.DataFrame,
        hidden: torch.Tensor | list | None = None,
        n_times: int | None = None
    ) -> tuple[np.ndarray, torch.Tensor | list]:
        """Predicts target using the fitted model.

        Args:
            df (pl.DataFrame): DataFrame containing data for prediction.
            hidden (torch.Tensor | list | None): Hidden states for recurrent models.
            n_times (int | None): Number of time steps to predict.

        Returns:
            tuple[np.ndarray, torch.Tensor | list]: Predicted probabilities and hidden states.

        """
        if df.get_column(COL_DATE).n_unique() != 1:
            raise ValueError("Prediction expects rows from exactly one date.")

        row_order_column = "__pipeline_input_order"
        if row_order_column in df.columns:
            raise ValueError(f"Input contains reserved column {row_order_column}.")
        ordered_df = df.with_row_index(row_order_column).sort(
            [COL_DATE, COL_TIME, COL_ID, row_order_column]
        )
        original_order = ordered_df.get_column(row_order_column).to_numpy()
        df = ordered_df.drop(row_order_column)

        if n_times is None:
            n_times = len(df.select(COL_TIME).unique())
        if self.preprocessor is not None:
            df = self.preprocessor.transform(df)
        X = df.select(self.features).to_numpy()
        preds, hidden = self.model.predict(X, hidden=hidden, n_times=n_times)
        preds = np.clip(preds, -5, 5)
        preds = preds[np.argsort(original_order, kind="stable")]
        return preds, hidden

    def update(self, df: pl.DataFrame) -> None:
        """Updates model weights using new data.

        Args:
            df (pl.DataFrame): DataFrame containing data for updating the model.

        """
        if df.get_column(COL_DATE).n_unique() != 1:
            raise ValueError("Update expects rows from exactly one date.")
        df = df.sort([COL_DATE, COL_TIME, COL_ID])

        weights = df.select(COL_WEIGHT).to_series().to_numpy()
        n_times = len(df.select(COL_TIME).unique())
        if self.preprocessor is not None:
            df = self.preprocessor.transform(df, refit=True)

        X = df.select(self.features).to_numpy()
        y = df.select(self.col_target).to_series().to_numpy()
        self.model.update(X, y, weights, n_times)

    def load(self) -> None:
        """Loads the model from disk."""
        if self.change_lr:
            lr_refit = self.model.lr_refit
        self.model = joblib.load(f"{self.path}/model_{self.name}.joblib")
        self.features = self.model.features
        if self.change_lr:
            self.model.lr_refit = lr_refit
        try:
            self.preprocessor = joblib.load(f"{self.path}/preprocessor_{self.name}.joblib")
        except FileNotFoundError:
            self.preprocessor = None
            print("WARNING: Preprocessor not found.")

    def save(self) -> None:
        """Saves the model to disk."""

        joblib.dump(self.model, f"{self.path}/model_{self.name}.joblib")
        if self.preprocessor is not None:
            joblib.dump(self.preprocessor, f"{self.path}/preprocessor_{self.name}.joblib")

    def get_params(self, deep: bool = True) -> dict:
        """Gets parameters for the estimator.

        Args:
            deep (bool): Whether to return the parameters of sub-objects.

        Returns:
            dict: Dictionary of parameters.
        """
        return {
            "model": self.model,
            "preprocessor": self.preprocessor,
            "name": self.name,
            "load_model": self.load_model,
            "features": self.features,
            "save_to_disc": self.save_to_disc,
            "refit": self.refit,
            "change_lr": self.change_lr,
            "col_target": self.col_target,
        }

    def set_params(self, **parameters):
        """Sets the parameters of the estimator.

        Args:
            parameters: A dictionary of parameter names and values.

        Returns:
            self: The updated estimator.
        """
        for parameter, value in parameters.items():
            setattr(self, parameter, value)
        return self


class PipelineEnsemble:
    """Ensemble pipeline for aggregating predictions from multiple models.

    This class manages multiple models, allowing for fitting, prediction, updating,
    and managing ensemble weights. It is designed for time series data, where
    different models can be combined to improve overall prediction performance.

    Attributes:
        models (list): List of models to be used in the ensemble.
        weights (np.ndarray): Array of weights for averaging predictions.
        refit_models (list[bool]): Flags indicating whether each model 
                                   should be refit during updates.
        col_target (str): Name of the target column.
    """
    def __init__(
        self,
        models: list,
        weights: np.array = None,
        refit_models: list[bool] = None,
        col_target: str = COL_TARGET
    ) -> None:
        """Initializes the PipelineEnsemble.

        Args:
            models (list): List of models to be used in the ensemble.
            weights (numpy array or None): Weights for averaging model predictions.
            refit_models (list[bool] or None): Flags for refitting models during updates.
            col_target (str): Name of the target column.
        """
        self.models = models
        self.weights = weights if weights is not None else np.ones(len(self.models))
        self.refit_models = refit_models if refit_models is not None else [True]*len(models)
        self.col_target = col_target
        self.refit = True

    def fit(
        self,
        df: pl.DataFrame | None = None,
        df_valid: pl.DataFrame | None = None,
        verbose: bool = False,
    ) -> None:
        """Fits all models in the ensemble.

        Args:
            df (pl.DataFrame | None): DataFrame containing the training data.
            df_valid (pl.DataFrame | None): DataFrame containing the validation data.
            verbose (bool): Enables verbose output during fitting.

        """
        self.weights = np.array(self.weights) / sum(self.weights)
        for model in self.models:
            model.fit(df, df_valid, verbose)

    def set_run_name(self, run_name: str) -> None:
        """Sets the run name for all models in the ensemble.

        Args:
            run_name (str): The name of the run.

        """
        for model in self.models:
            model.set_run_name(run_name)

    def predict(self, df: pl.DataFrame, hidden_ls=None) -> np.ndarray:
        """Predicts probabilities using all models in the ensemble.

        Args:
            df (pl.DataFrame): DataFrame containing the data for prediction.
            hidden_ls (list or None): List of hidden states for each model.

        Returns:
            tuple[np.ndarray, list]: Averaged predictions and updated hidden states.
        """
        if hidden_ls is None:
            hidden_ls = [None] * len(self.models)

        preds = []
        for i, model in enumerate(self.models):
            preds_i, hidden_ls[i] = model.predict(df, hidden=hidden_ls[i])
            preds.append(preds_i)

        preds = np.average(preds, axis=0, weights=self.weights)
        return preds, hidden_ls

    def update(self, df: pl.DataFrame) -> None:
        """Updates models weights using new data.

        Args:
            df (pl.DataFrame): DataFrame containing data for updating the models.

        """
        for i, model in enumerate(self.models):
            if self.refit_models[i]:
                model.update(df)


    def load(self) -> None:
        """Loads all models in the ensemble from disk.
        """
        for model in self.models:
            model.model.load()

    def save(self) -> None:
        """Saves all models in the ensemble to disk.
        """
        for model in self.models:
            model.model.save()

    def get_params(self, deep: bool = True) -> dict:
        """Gets parameters for the ensemble.

        Args:
            deep (bool): Whether to return parameters of sub-objects.

        Returns:
            dict: Dictionary of parameters.
        """
        return {
            "models": self.models,
            "weights": self.weights,
            "refit_models": self.refit_models,
            "col_target": self.col_target,
        }

    def set_params(self, **parameters):
        """Sets the parameters of the ensemble.

        Args:
            parameters (dict): A dictionary of parameter names and values.

        Returns:
            self: The updated ensemble.
        """
        for parameter, value in parameters.items():
            setattr(self, parameter, value)
        return self

class PipelineCV:
    """Cross-validation pipeline for time series models.

    This class manages cross-validation for time series models, allowing for fitting models on
    multiple folds, tracking results, and handling time-based data splits.

    Attributes:
        model (FullPipeline): The model to be validated.
        tracker (WandbTracker): Tracker for logging metrics during cross-validation.
        n_splits (int): Number of cross-validation splits.
        train_size (int): Maximum size of the training set.
        models (list): List of models fitted on each fold.
    """
    def __init__(
            self,
            model: FullPipeline,
            tracker: WandbTracker,
            n_splits: int,
            train_size: int = False,
    ) -> None:
        """Initializes the PipelineCV.

        Args:
            model (FullPipeline): The model to be validated.
            tracker (WandbTracker): Tracker for logging metrics.
            n_splits (int): Number of cross-validation splits.
            train_size (int, optional): Maximum size of the training set. Defaults to False.
        """
        self.model = model
        self.tracker = tracker
        self.n_splits = n_splits
        self.train_size = train_size
        self.models = []

    def fit(
        self,
        df: pl.DataFrame,
        verbose: bool = False,
        resume: bool = False,
        metrics_logger=None,
        run_identity: dict | None = None,
        seed: int | None = None,
        fold_indices: list[int] | None = None,
    ) -> list:
        """Fits models on cross-validation folds.

        Args:
            df (pl.DataFrame): DataFrame containing the data.
            verbose (bool, optional): Whether to print verbose output. Defaults to False.
            fold_indices (list[int] | None): Optional subset of folds to fit.

        Returns:
            list: Scores for each fold.
        """
        if metrics_logger is not None:
            if run_identity is None or seed is None:
                raise ValueError(
                    "run_identity and seed are required when recording CV artifacts."
                )
            if run_identity != metrics_logger.identity:
                raise ValueError(
                    "CV run identity does not match the metrics logger metadata."
                )
        elif resume:
            raise ValueError("A metrics logger is required to resume cross-validation.")

        dates_unique = df.select(pl.col(COL_DATE).unique().sort()).to_series().to_numpy()

        test_size = (
            TEST_SIZE
            if len(dates_unique) > TEST_SIZE * (self.n_splits + 1)
            else len(dates_unique) // (self.n_splits + 1)
        ) # For testing purposes on small samples
        if self.n_splits < 1:
            raise ValueError("n_splits must be at least 1.")
        if test_size < 1 or len(dates_unique) <= self.n_splits * test_size:
            raise ValueError(
                "Not enough dates for the requested chronological CV split."
            )
        # Explicit rolling-origin splits also support the documented one-fold
        # smoke run. Current scikit-learn releases reject TimeSeriesSplit with
        # n_splits=1 even though that smoke configuration is intentional.
        cv_split = []
        for test_start in range(
            len(dates_unique) - self.n_splits * test_size,
            len(dates_unique),
            test_size,
        ):
            train_start = 0
            if self.train_size and test_start > self.train_size:
                train_start = test_start - self.train_size
            cv_split.append(
                (
                    np.arange(train_start, test_start),
                    np.arange(test_start, test_start + test_size),
                )
            )
        if fold_indices is not None:
            if not fold_indices or len(set(fold_indices)) != len(fold_indices):
                raise ValueError("fold_indices must contain unique fold indices.")
            invalid_folds = set(fold_indices) - set(range(len(cv_split)))
            if invalid_folds:
                raise ValueError(
                    f"fold_indices contains unavailable folds: {sorted(invalid_folds)}."
                )
            selected_folds = set(fold_indices)
        else:
            selected_folds = None

        scores = []
        for fold, (train_idx, valid_idx) in enumerate(cv_split):
            if selected_folds is not None and fold not in selected_folds:
                continue
            completed_fold = (
                metrics_logger.fold_state(fold)
                if resume and metrics_logger is not None
                else None
            )
            model_fold = clone(self.model)
            # Keep the joblib model/preprocessor with this run's checkpoints
            # and metrics. A shared PATH_MODELS/foldN directory lets a later
            # candidate overwrite an earlier candidate or corrupt its resume.
            fold_run_name = (
                os.path.join(str(metrics_logger.run_dir), f"fold{fold}")
                if metrics_logger is not None
                else f"fold{fold}"
            )
            model_fold.set_run_name(fold_run_name)
            if completed_fold is not None:
                model_fold.load()
                self.models.append(model_fold)
                scores.append(float(completed_fold["score"]))
                continue

            if verbose:
                print("-"*20 + f"Fold {fold}" + "-"*20)
                print(
                    f"Train dates from {dates_unique[train_idx].min()}"
                    f" to {dates_unique[train_idx].max()}"
                )
                print(
                    f"Valid dates from {dates_unique[valid_idx].min()}"
                    f" to {dates_unique[valid_idx].max()}"
                )

            dates_train = dates_unique[train_idx]
            dates_valid = dates_unique[valid_idx]

            df_train = df.filter(pl.col(COL_DATE).is_in(dates_train))
            df_valid = df.filter(pl.col(COL_DATE).is_in(dates_valid))

            training_context = None
            if metrics_logger is not None:
                metrics_logger.clear_final_validation(fold)
                fold_identity = dict(run_identity or {})
                fold_identity.update(
                    {
                        "fold": fold,
                        "train_date_start": int(dates_train.min()),
                        "train_date_end": int(dates_train.max()),
                        "validation_date_start": int(dates_valid.min()),
                        "validation_date_end": int(dates_valid.max()),
                    }
                )
                checkpoint_dir = metrics_logger.run_dir / "checkpoints"
                training_context = {
                    "checkpoint_path": str(checkpoint_dir / f"fold{fold}_latest.pt"),
                    "best_model_path": str(
                        metrics_logger.run_dir / f"bestmodel_fold{fold}.pt"
                    ),
                    "resume": resume,
                    "checkpoint_identity": fold_identity,
                    "epoch_callback": lambda record, fold=fold: metrics_logger.record_epoch(
                        {
                            "seed": seed,
                            "fold": fold,
                            "epoch": record["epoch"],
                            "train_loss_total": record["train_metrics"]["total"],
                            "train_loss_primary": record["train_metrics"]["primary"],
                            "train_loss_aux_1": record["train_metrics"]["aux_1"],
                            "train_loss_aux_2": record["train_metrics"]["aux_2"],
                            "train_loss_aux_3": record["train_metrics"]["aux_3"],
                            "train_loss_aux_4": record["train_metrics"]["aux_4"],
                            "train_r2": record["train_r2"],
                            "validation_loss": record["validation_loss"],
                            "validation_r2": record["validation_r2"],
                            "learning_rate": record["learning_rate"],
                            "epoch_seconds": record["epoch_seconds"],
                            "best_epoch": record["best_epoch"],
                            "best_validation_r2": record["best_validation_r2"],
                            "train_date_start": fold_identity["train_date_start"],
                            "train_date_end": fold_identity["train_date_end"],
                            "validation_date_start": fold_identity["validation_date_start"],
                            "validation_date_end": fold_identity["validation_date_end"],
                        }
                    ),
                    "validation_callback": lambda rows, fold=fold: metrics_logger.record_validation(
                        [
                            {
                                "seed": seed,
                                "fold": fold,
                                **row,
                            }
                            for row in rows
                        ]
                    ),
                    "resume_callback": lambda completed_epoch, fold=fold: (
                        metrics_logger.rollback_fold_metrics(fold, completed_epoch)
                    ),
                }
            model_fold.fit(
                df_train,
                df_valid,
                verbose=verbose,
                training_context=training_context,
            )

            self.models.append(model_fold)

            preds = []
            final_validation_rows = []
            cnt_dates = 0
            model_save = copy.deepcopy(model_fold)
            for date_id in tqdm(dates_valid):
                df_valid_date = df_valid.filter(pl.col(COL_DATE) == date_id)

                if model_fold.refit & (cnt_dates > 0):
                    df_upd = df.filter(pl.col(COL_DATE)==date_id-1)
                    if len(df_upd) > 0:
                        model_save.update(df_upd)

                preds_i, _ = model_save.predict(df_valid_date)
                preds += list(preds_i)
                y_date = df_valid_date.select(
                    pl.col(model_fold.col_target)
                ).to_series().to_numpy()
                weights_date = df_valid_date.select(
                    pl.col(COL_WEIGHT)
                ).to_series().to_numpy()
                date_score = r2_weighted(y_date, preds_i, weights_date)
                final_validation_rows.append(
                    {
                        "seed": seed,
                        "fold": fold,
                        "stage": "final_cv",
                        "epoch": model_fold.model.best_epoch,
                        "date_id": int(date_id),
                        "n_observations": len(df_valid_date),
                        "weighted_loss": float(1.0 - date_score),
                        "weighted_r2": float(date_score),
                        "protocol": "update_previous_date_then_predict",
                    }
                )
                cnt_dates += 1
            preds = np.array(preds)

            df_valid = df_valid.fill_null(0.0)
            y_true = df_valid.select(pl.col(model_fold.col_target)).to_series().to_numpy()
            weights = df_valid.select(pl.col(COL_WEIGHT)).to_series().to_numpy()
            score = r2_weighted(y_true, preds, weights)
            scores.append(score)

            print(f"R2: {score:.5f}")
            if metrics_logger is not None:
                metrics_logger.record_validation(final_validation_rows)
                fold_row = {
                    "seed": seed,
                    "fold": fold,
                    "score": float(score),
                    "best_epoch": model_fold.model.best_epoch,
                    "train_date_start": int(dates_train.min()),
                    "train_date_end": int(dates_train.max()),
                    "validation_date_start": int(dates_valid.min()),
                    "validation_date_end": int(dates_valid.max()),
                }
                metrics_logger.record_fold(fold_row)
                metrics_logger.mark_fold_complete(
                    fold,
                    {
                        "score": float(score),
                        "best_epoch": model_fold.model.best_epoch,
                    },
                )
            if self.tracker:
                self.tracker.log_metrics({f"fold_{fold}": score})

        if self.tracker:
            self.tracker.log_metrics({"cv": np.mean(scores)})
        return scores

    def load(self) -> None:
        """Loads models for each fold from disk.
        """
        self.models = []
        for i in range(self.n_splits):
            model = clone(self.model)
            model.set_run_name(f"fold{i}")
            model.fit()
            self.models.append(model)
