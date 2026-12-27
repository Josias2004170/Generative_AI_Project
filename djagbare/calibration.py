"""Calibrate directional agent probabilities against the training price history."""

import argparse
import json
import math
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.model_selection import GroupKFold, KFold

from .config import calibration_config, sim_config

PREDICTION_COLUMNS = {"scenario_id", "date", "asset", "agent", "p_up", "split"}
PRICE_COLUMNS = {"scenario_id", "date", "asset", "price", "split"}
SUPPORTED_METHODS = {"platt", "isotonic"}
EPSILON = 1e-6


def _logit(probabilities: np.ndarray) -> np.ndarray:
    clipped = np.clip(probabilities, EPSILON, 1 - EPSILON)
    return np.log(clipped / (1 - clipped)).reshape(-1, 1)


def _fit_calibrator(method: str, probabilities: np.ndarray, labels: np.ndarray) -> Any:
    if len(np.unique(labels)) < 2:
        raise ValueError(f"{method} calibration requires both up and down labels")
    if method == "platt":
        calibrator = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
        calibrator.fit(_logit(probabilities), labels)
        return calibrator
    if method == "isotonic":
        calibrator = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1)
        calibrator.fit(probabilities, labels)
        return calibrator
    raise ValueError(f"Unsupported calibration method: {method}")


def _predict_calibrated(method: str, calibrator: Any, probabilities: np.ndarray) -> np.ndarray:
    if method == "platt":
        return calibrator.predict_proba(_logit(probabilities))[:, 1]
    return calibrator.predict(probabilities)


def _score(probabilities: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    clipped = np.clip(probabilities, EPSILON, 1 - EPSILON)
    return {
        "brier": float(brier_score_loss(labels, probabilities)),
        "log_loss": float(log_loss(labels, clipped, labels=[0, 1])),
    }


def _attach_direction_labels(
    predictions: pd.DataFrame, prices: pd.DataFrame, horizon: int
) -> pd.DataFrame:
    missing_predictions = PREDICTION_COLUMNS.difference(predictions.columns)
    missing_prices = PRICE_COLUMNS.difference(prices.columns)
    if missing_predictions:
        raise ValueError(
            f"Predictions CSV is missing required columns: {sorted(missing_predictions)}"
        )
    if missing_prices:
        raise ValueError(f"Prices CSV is missing required columns: {sorted(missing_prices)}")
    if horizon <= 0:
        raise ValueError("Prediction horizon must be a positive number of sessions")

    prediction_data = predictions.copy()
    price_data = prices.copy()
    prediction_data["date"] = pd.to_datetime(prediction_data["date"], errors="raise")
    price_data["date"] = pd.to_datetime(price_data["date"], errors="raise")
    prediction_data["p_up"] = pd.to_numeric(prediction_data["p_up"], errors="raise")
    price_data["price"] = pd.to_numeric(price_data["price"], errors="raise")
    if (
        not np.isfinite(prediction_data["p_up"]).all()
        or not prediction_data["p_up"].between(0, 1).all()
    ):
        raise ValueError("Prediction probabilities must be finite values in [0, 1]")
    if (price_data["price"] <= 0).any() or not np.isfinite(price_data["price"]).all():
        raise ValueError("Prices must be finite and greater than zero")
    if not prediction_data["split"].isin(["calibration", "validation"]).all():
        raise ValueError("Prediction split values must be 'calibration' or 'validation'")
    if price_data.duplicated(["scenario_id", "date", "asset"]).any():
        raise ValueError("Prices contain duplicate scenario/date/asset rows")

    price_data = price_data.sort_values(["scenario_id", "asset", "date"]).copy()
    grouped = price_data.groupby(["scenario_id", "asset"], sort=False)
    price_data["future_price"] = grouped["price"].shift(-horizon)
    price_data["future_split"] = grouped["split"].shift(-horizon)
    target_prices = price_data[
        ["scenario_id", "date", "asset", "price", "split", "future_price", "future_split"]
    ].rename(columns={"price": "current_price", "split": "price_split"})

    labeled = prediction_data.merge(
        target_prices,
        on=["scenario_id", "date", "asset"],
        how="left",
        validate="many_to_one",
        indicator=True,
    )
    unmatched = labeled["_merge"].ne("both")
    if unmatched.any():
        raise ValueError(f"{int(unmatched.sum())} predictions do not match a price row")
    if not labeled["split"].eq(labeled["price_split"]).all():
        raise ValueError("Prediction split disagrees with the split in prices.csv")

    eligible = labeled[
        labeled["future_price"].notna()
        & labeled["future_split"].eq(labeled["split"])
    ].copy()
    eligible["label"] = eligible["future_price"].gt(eligible["current_price"]).astype(int)
    return eligible.drop(columns=["_merge", "price_split", "current_price", "future_price", "future_split"])


def calibrate_predictions(
    predictions: pd.DataFrame,
    prices: pd.DataFrame,
    horizon: int = 5,
    methods: tuple[str, ...] | list[str] | None = None,
    n_folds: int | None = None,
    group_by_scenario: bool | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    selected_methods = tuple(
        calibration_config.methods if methods is None else methods
    )
    unknown_methods = set(selected_methods).difference(SUPPORTED_METHODS)
    if not selected_methods or unknown_methods:
        raise ValueError(f"Unsupported calibration methods: {sorted(unknown_methods)}")
    folds_requested = n_folds or calibration_config.n_folds
    grouped_cv = (
        calibration_config.group_by_scenario
        if group_by_scenario is None
        else group_by_scenario
    )
    labeled = _attach_direction_labels(predictions, prices, horizon)
    labeled["p_up_platt"] = np.nan
    labeled["p_up_isotonic"] = np.nan
    reports: dict[str, Any] = {"horizon_sessions": horizon, "agents": {}}

    for agent, group in labeled.groupby("agent", sort=True):
        calibration = group[group["split"].eq("calibration")].copy()
        validation = group[group["split"].eq("validation")].copy()
        if calibration.empty or validation.empty:
            raise ValueError(
                f"Agent {agent!r} requires labeled calibration and validation predictions"
            )
        calibration_labels = calibration["label"].to_numpy(dtype=int)
        raw_calibration = calibration["p_up"].to_numpy(dtype=float)
        raw_validation = validation["p_up"].to_numpy(dtype=float)
        if len(np.unique(calibration_labels)) < 2:
            raise ValueError(f"Agent {agent!r} calibration data must contain both labels")

        if grouped_cv:
            groups = calibration["scenario_id"].to_numpy()
            n_splits = min(folds_requested, len(np.unique(groups)))
            splitter = GroupKFold(n_splits=n_splits) if n_splits >= 2 else None
            splits = (
                splitter.split(raw_calibration, calibration_labels, groups)
                if splitter
                else []
            )
        else:
            n_splits = min(folds_requested, len(calibration))
            splitter = (
                KFold(n_splits=n_splits, shuffle=True, random_state=sim_config.random_seed)
                if n_splits >= 2
                else None
            )
            splits = splitter.split(raw_calibration) if splitter else []
        if not splits:
            raise ValueError(
                f"Agent {agent!r} needs at least two calibration folds "
                "to produce out-of-fold calibrated probabilities"
            )

        cv_probabilities = {method: np.full(len(calibration), np.nan) for method in selected_methods}
        for train_indices, test_indices in splits:
            for method in selected_methods:
                model = _fit_calibrator(
                    method, raw_calibration[train_indices], calibration_labels[train_indices]
                )
                cv_probabilities[method][test_indices] = _predict_calibrated(
                    method, model, raw_calibration[test_indices]
                )

        agent_report: dict[str, Any] = {
            "n_calibration": int(len(calibration)),
            "n_validation": int(len(validation)),
            "calibration_cv": {"raw": _score(raw_calibration, calibration_labels)},
            "validation": {
                "raw": _score(raw_validation, validation["label"].to_numpy(dtype=int))
            },
        }
        for method in selected_methods:
            calibration_column = f"p_up_{method}"
            cv_values = cv_probabilities[method]
            labeled.loc[calibration.index, calibration_column] = cv_values
            fitted = _fit_calibrator(method, raw_calibration, calibration_labels)
            validation_values = _predict_calibrated(method, fitted, raw_validation)
            labeled.loc[validation.index, calibration_column] = validation_values
            agent_report["calibration_cv"][method] = _score(cv_values, calibration_labels)
            agent_report["validation"][method] = _score(
                validation_values, validation["label"].to_numpy(dtype=int)
            )
        reports["agents"][str(agent)] = agent_report

    output_columns = [
        "scenario_id",
        "date",
        "asset",
        "agent",
        "split",
        "p_up",
        *[f"p_up_{method}" for method in selected_methods],
    ]
    calibrated = labeled[output_columns].sort_values(
        ["scenario_id", "date", "asset", "agent"]
    ).reset_index(drop=True)
    calibrated["date"] = calibrated["date"].dt.strftime("%Y-%m-%d")
    return calibrated, reports


class FrozenCalibrator:
    """Contract function calibrate(view): fitted once on calibration, then frozen."""

    def __init__(self, method: str = "platt"):
        if method not in SUPPORTED_METHODS:
            raise ValueError(f"Unsupported calibration method: {method}")
        self.method = method
        self.models: dict[str, Any] = {}

    def fit(
        self, predictions: pd.DataFrame, prices: pd.DataFrame, horizon: int = 5
    ) -> "FrozenCalibrator":
        labeled = _attach_direction_labels(predictions, prices, horizon)
        labeled = labeled[labeled["split"].eq("calibration")]
        self.models = {
            str(agent): _fit_calibrator(
                self.method, group["p_up"].to_numpy(dtype=float), group["label"].to_numpy()
            )
            for agent, group in labeled.groupby("agent")
        }
        return self

    def __call__(self, view):
        # Closed forms of the fitted models: one scikit-learn call per view is too slow
        model = self.models[view.agent]
        if self.method == "platt":
            x = min(max(view.p_up, EPSILON), 1 - EPSILON)
            score = model.coef_[0, 0] * math.log(x / (1 - x)) + model.intercept_[0]
            p = 1 / (1 + math.exp(-score))
        else:
            p = float(np.interp(view.p_up, model.X_thresholds_, model.y_thresholds_))
        return replace(view, p_up_cal=p, confidence=max(p, 1 - p))


def run_calibration(
    predictions_path: str | Path,
    prices_path: str | Path,
    output_path: str | Path,
    metrics_path: str | Path,
    horizon: int = 5,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    predictions = pd.read_csv(predictions_path)
    prices = pd.read_csv(prices_path)
    calibrated, metrics = calibrate_predictions(predictions, prices, horizon=horizon)
    output_file = Path(output_path)
    metrics_file = Path(metrics_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    metrics_file.parent.mkdir(parents=True, exist_ok=True)
    calibrated.to_csv(output_file, index=False)
    metrics_file.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return calibrated, metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", default="delivery/predictions.csv")
    parser.add_argument("--prices", default="delivery/prices.csv")
    parser.add_argument("--output", default="delivery/calibrated_predictions.csv")
    parser.add_argument("--metrics", default="delivery/calibration_metrics.json")
    parser.add_argument("--horizon", type=int, default=sim_config.horizon)
    args = parser.parse_args()
    result, report = run_calibration(
        args.predictions, args.prices, args.output, args.metrics, args.horizon
    )
    print(f"{len(result)} calibrated predictions written to {args.output}")
    print(f"Validation metrics written to {args.metrics}")
    for agent, metrics in report["agents"].items():
        print(f"{agent}: validation Brier scores {metrics['validation']}")


if __name__ == "__main__":
    main()
