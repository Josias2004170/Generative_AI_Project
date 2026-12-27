"""Fit a causal Gaussian HMM to public prices and export regime probabilities."""

import argparse
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from .config import regime_config

PRICE_COLUMNS = {"scenario_id", "date", "asset", "price", "split"}
OUTPUT_COLUMNS = ["scenario_id", "date", "p_bull", "p_bear", "p_crisis"]
MIN_EMISSION_VARIANCE = 0.1


def _price_sequences(prices: pd.DataFrame) -> dict[int, tuple[pd.DataFrame, np.ndarray]]:
    missing = PRICE_COLUMNS.difference(prices.columns)
    if missing:
        raise ValueError(f"Prices CSV is missing required columns: {sorted(missing)}")
    if prices.empty:
        raise ValueError("Prices CSV is empty")

    data = prices.copy()
    data["date"] = pd.to_datetime(data["date"], errors="raise")
    data["price"] = pd.to_numeric(data["price"], errors="raise")
    if (data["price"] <= 0).any() or not np.isfinite(data["price"]).all():
        raise ValueError("Prices must be finite and greater than zero")
    if not data["split"].isin(["calibration", "validation"]).all():
        raise ValueError("Price split values must be 'calibration' or 'validation'")
    if data.duplicated(["scenario_id", "date", "asset"]).any():
        raise ValueError("Prices contain duplicate scenario/date/asset rows")

    sequences: dict[int, tuple[pd.DataFrame, np.ndarray]] = {}
    for scenario_id, frame in data.groupby("scenario_id", sort=True):
        split_counts = frame.groupby("date")["split"].nunique()
        if (split_counts != 1).any():
            raise ValueError(f"Scenario {scenario_id} has inconsistent splits on a date")

        panel = frame.pivot(index="date", columns="asset", values="price").sort_index()
        if panel.isna().any().any():
            raise ValueError(f"Scenario {scenario_id} has incomplete price observations")
        daily_returns = np.log(panel).diff().iloc[1:]
        features = np.column_stack(
            [
                daily_returns.mean(axis=1).to_numpy(),
                daily_returns.abs().mean(axis=1).to_numpy(),
                daily_returns.std(axis=1, ddof=0).to_numpy(),
            ]
        )
        daily_splits = (
            frame.drop_duplicates("date")
            .set_index("date")["split"]
            .reindex(panel.index)
        )
        split_values = daily_splits.to_numpy()
        if np.any((split_values[:-1] == "validation") & (split_values[1:] == "calibration")):
            raise ValueError(f"Scenario {scenario_id} returns to calibration after validation")
        # Keep the split labels separate from market features to prevent leakage.
        sequences[int(scenario_id)] = (
            pd.DataFrame(
                {
                    "date": panel.index[1:],
                    "split": daily_splits.iloc[1:].to_numpy(),
                    "feature_0": features[:, 0],
                    "feature_1": features[:, 1],
                    "feature_2": features[:, 2],
                }
            ),
            features,
        )
    return sequences


def _gaussian_log_likelihood(
    observations: np.ndarray, means: np.ndarray, covariances: np.ndarray
) -> np.ndarray:
    n_states, n_features = means.shape
    result = np.empty((len(observations), n_states))
    for state in range(n_states):
        covariance = covariances[state]
        sign, log_determinant = np.linalg.slogdet(covariance)
        if sign <= 0:
            raise ValueError("HMM emission covariance is not positive definite")
        difference = observations - means[state]
        solved = np.linalg.solve(covariance, difference.T).T
        quadratic = np.einsum("ij,ij->i", difference, solved)
        result[:, state] = -0.5 * (
            n_features * np.log(2 * np.pi) + log_determinant + quadratic
        )
    return result


def _regularize_covariance(covariance: np.ndarray) -> np.ndarray:
    covariance = (covariance + covariance.T) / 2
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    eigenvalues = np.maximum(eigenvalues, MIN_EMISSION_VARIANCE)
    return (eigenvectors * eigenvalues) @ eigenvectors.T


def _forward_backward(
    log_emissions: np.ndarray, start_probabilities: np.ndarray, transition: np.ndarray
) -> tuple[float, np.ndarray]:
    n_steps, n_states = log_emissions.shape
    emission_offsets = log_emissions.max(axis=1)
    emissions = np.exp(log_emissions - emission_offsets[:, None])
    alpha = np.empty((n_steps, n_states))
    scales = np.empty(n_steps)
    alpha[0] = start_probabilities * emissions[0]
    scales[0] = alpha[0].sum()
    alpha[0] /= scales[0]
    for step in range(1, n_steps):
        alpha[step] = (alpha[step - 1] @ transition) * emissions[step]
        scales[step] = alpha[step].sum()
        alpha[step] /= scales[step]

    beta = np.ones((n_steps, n_states))
    for step in range(n_steps - 2, -1, -1):
        beta[step] = transition @ (emissions[step + 1] * beta[step + 1])
        beta[step] /= max(beta[step].max(), 1e-300)
    gamma = alpha * beta
    gamma /= gamma.sum(axis=1, keepdims=True)

    log_likelihood = np.log(scales).sum() + emission_offsets.sum()
    return float(log_likelihood), gamma


class GaussianRegimeHMM:
    """Three-state Gaussian HMM trained only on calibration-period returns."""

    def __init__(self, max_iterations: int = 50, tolerance: float = 1e-3):
        self.max_iterations = max_iterations
        self.tolerance = tolerance
        self.means: np.ndarray | None = None
        self.covariances: np.ndarray | None = None
        self.transition: np.ndarray | None = None
        self.start_probabilities: np.ndarray | None = None
        self.feature_center: np.ndarray | None = None
        self.feature_scale: np.ndarray | None = None

    def fit(self, sequences: Sequence[np.ndarray]) -> "GaussianRegimeHMM":
        if not sequences or any(len(sequence) == 0 for sequence in sequences):
            raise ValueError("HMM training requires non-empty calibration sequences")
        raw = np.concatenate(sequences, axis=0)
        if raw.ndim != 2 or raw.shape[1] != 3 or not np.isfinite(raw).all():
            raise ValueError("HMM observations must be finite rows of three market features")
        self.feature_center = raw.mean(axis=0)
        self.feature_scale = raw.std(axis=0)
        self.feature_scale[self.feature_scale < 1e-8] = 1.0
        standardized = [(seq - self.feature_center) / self.feature_scale for seq in sequences]

        # Regimes differ mainly by volatility: rank by it (features 1 and 2), since
        # daily mean returns are too noisy and split crises into up and down days.
        n_states = 3
        flat = np.concatenate(standardized, axis=0)
        ordered_indices = np.argsort(-flat[:, 1:].sum(axis=1), kind="stable")
        labels = np.empty(len(raw), dtype=int)
        for state, chunk in enumerate(np.array_split(ordered_indices, n_states)):
            labels[chunk] = state

        means = np.zeros((n_states, raw.shape[1]))
        covariances = np.zeros((n_states, raw.shape[1], raw.shape[1]))
        offsets = np.cumsum([0] + [len(seq) for seq in standardized])
        for state in range(n_states):
            members = flat[labels == state]
            means[state] = members.mean(axis=0)
            covariances[state] = _regularize_covariance(
                np.cov(members, rowvar=False)
            )

        config_order = [2, 1, 0]  # Internal states: crisis, bear, bull (decreasing volatility).
        transition_prior = np.asarray(regime_config.transition_matrix, dtype=float)[
            np.ix_(config_order, config_order)
        ]
        transition = transition_prior
        start_probabilities = np.full(n_states, 1 / n_states)

        previous_likelihood = -np.inf
        for _ in range(self.max_iterations):
            state_weights = np.zeros(n_states)
            state_sums = np.zeros_like(means)
            state_outer_products = np.zeros_like(covariances)
            total_likelihood = 0.0
            emissions = _gaussian_log_likelihood(flat, means, covariances)

            for sequence_index, sequence in enumerate(standardized):
                sequence_emissions = emissions[offsets[sequence_index] : offsets[sequence_index + 1]]
                likelihood, posterior = _forward_backward(
                    sequence_emissions, start_probabilities, transition
                )
                total_likelihood += likelihood
                state_weights += posterior.sum(axis=0)
                state_sums += posterior.T @ sequence
                for state in range(n_states):
                    state_outer_products[state] += (
                        sequence.T * posterior[:, state]
                    ) @ sequence

            means = state_sums / np.maximum(state_weights[:, None], 1e-12)
            for state in range(n_states):
                covariance = (
                    state_outer_products[state] / max(state_weights[state], 1e-12)
                    - np.outer(means[state], means[state])
                )
                covariances[state] = _regularize_covariance(covariance)
            if abs(total_likelihood - previous_likelihood) < self.tolerance:
                break
            previous_likelihood = total_likelihood

        order = np.argsort(-means[:, 1:].sum(axis=1), kind="stable")
        self.means = means[order]
        self.covariances = covariances[order]
        self.transition = transition[np.ix_(order, order)]
        self.start_probabilities = start_probabilities[order]
        return self

    def filter(self, observations: np.ndarray) -> np.ndarray:
        if (
            self.means is None
            or self.covariances is None
            or self.transition is None
            or self.start_probabilities is None
            or self.feature_center is None
            or self.feature_scale is None
        ):
            raise RuntimeError("HMM must be fitted before filtering")
        if observations.ndim != 2 or observations.shape[1] != 3:
            raise ValueError("HMM observations must have three market features")
        standardized = (observations - self.feature_center) / self.feature_scale
        emissions = _gaussian_log_likelihood(
            standardized, self.means, self.covariances
        )
        probabilities = np.empty((len(observations) + 1, 3))
        probabilities[0] = self.start_probabilities
        for index, emission in enumerate(emissions, start=1):
            prior = probabilities[index - 1] @ self.transition
            emission_probabilities = np.exp(emission - emission.max())
            posterior = prior * emission_probabilities
            probabilities[index] = posterior / posterior.sum()
        return probabilities


def infer_regime_probabilities(prices: pd.DataFrame) -> pd.DataFrame:
    sequences = _price_sequences(prices)
    training_sequences = []
    for scenario, (observations, features) in sequences.items():
        calibration_mask = observations["split"].eq("calibration").to_numpy()
        train = features[calibration_mask]
        if len(train) == 0:
            raise ValueError(f"Scenario {scenario} has no calibration observations")
        training_sequences.append(train)

    model = GaussianRegimeHMM().fit(training_sequences)
    outputs = []
    for scenario, (observations, features) in sequences.items():
        dates = (
            prices.loc[prices["scenario_id"].eq(scenario), ["date"]]
            .drop_duplicates()
            .sort_values("date")["date"]
            .to_numpy()
        )
        probabilities = model.filter(features)
        result = pd.DataFrame(probabilities, columns=["p_crisis", "p_bear", "p_bull"])
        result.insert(0, "date", dates)
        result.insert(0, "scenario_id", scenario)
        outputs.append(result[OUTPUT_COLUMNS])
    return pd.concat(outputs, ignore_index=True)


def generate_regime_probabilities(
    prices_path: str | Path, output_path: str | Path
) -> pd.DataFrame:
    prices = pd.read_csv(prices_path)
    probabilities = infer_regime_probabilities(prices)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    probabilities.to_csv(output, index=False, date_format="%Y-%m-%d")
    return probabilities


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prices", default="delivery/prices.csv")
    parser.add_argument("--output", default="delivery/regime_probabilities.csv")
    args = parser.parse_args()
    result = generate_regime_probabilities(args.prices, args.output)
    print(f"{len(result)} regime probability rows written to {args.output}")


if __name__ == "__main__":
    main()
