import numpy as np
import pandas as pd
import pytest

from djagbare.calibration import calibrate_predictions
from djagbare.hmm import GaussianRegimeHMM, infer_regime_probabilities


def _synthetic_prices(n_scenarios: int = 4, n_sessions: int = 32) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    records = []
    dates = pd.bdate_range("2026-01-05", periods=n_sessions)
    for scenario in range(1, n_scenarios + 1):
        for asset in ("Actif_01", "Actif_02", "Actif_03"):
            price = 100.0
            for index, date in enumerate(dates):
                split = "calibration" if index < 22 else "validation"
                if index:
                    drift = 0.003 if index % 12 < 6 else -0.004
                    price *= np.exp(drift + rng.normal(0, 0.012))
                records.append(
                    {
                        "scenario_id": scenario,
                        "date": date.strftime("%Y-%m-%d"),
                        "asset": asset,
                        "price": price,
                        "split": split,
                    }
                )
    return pd.DataFrame(records)


def test_hmm_emits_normalized_probabilities_and_does_not_read_hidden_regimes():
    prices = _synthetic_prices()
    result = infer_regime_probabilities(prices)

    assert len(result) == prices["scenario_id"].nunique() * prices["date"].nunique()
    probabilities = result[["p_bull", "p_bear", "p_crisis"]]
    assert ((probabilities >= 0) & (probabilities <= 1)).all().all()
    np.testing.assert_allclose(
        result[["p_bull", "p_bear", "p_crisis"]].sum(axis=1), 1.0, atol=1e-8
    )


def test_hmm_filtering_is_causal_within_the_validation_period():
    prices = _synthetic_prices()
    before = infer_regime_probabilities(prices)
    last_date = prices["date"].max()
    changed = prices.copy()
    changed.loc[changed["date"].eq(last_date), "price"] *= 1.5
    after = infer_regime_probabilities(changed)

    before_prefix = before[before["date"] < last_date].reset_index(drop=True)
    after_prefix = after[after["date"] < last_date].reset_index(drop=True)
    pd.testing.assert_frame_equal(before_prefix, after_prefix)


def test_hmm_requires_fit_before_filtering():
    with pytest.raises(RuntimeError, match="must be fitted"):
        GaussianRegimeHMM().filter(np.zeros((2, 3)))


def test_calibration_uses_same_split_labels_and_outputs_both_methods():
    prices = _synthetic_prices(n_scenarios=4, n_sessions=32)
    predictions = prices[["scenario_id", "date", "asset", "split"]].copy()
    predictions["agent"] = "agent-a"
    predictions["p_up"] = np.where(
        predictions["date"].str.endswith(("05", "06", "07", "08")), 0.7, 0.3
    )

    calibrated, report = calibrate_predictions(
        predictions,
        prices,
        horizon=2,
        methods=("platt", "isotonic"),
        n_folds=2,
    )

    assert set(calibrated["split"]) == {"calibration", "validation"}
    assert calibrated[["p_up_platt", "p_up_isotonic"]].notna().all().all()
    assert report["agents"]["agent-a"]["n_validation"] > 0
    assert set(report["agents"]["agent-a"]["validation"]) == {
        "raw",
        "platt",
        "isotonic",
    }


def test_calibration_rejects_split_mismatch():
    prices = _synthetic_prices(n_scenarios=2, n_sessions=20)
    predictions = prices[["scenario_id", "date", "asset", "split"]].copy()
    predictions["agent"] = "agent-a"
    predictions["p_up"] = 0.5
    predictions.loc[0, "split"] = "validation"

    with pytest.raises(ValueError, match="split disagrees"):
        calibrate_predictions(
            predictions, prices, horizon=2, methods=("platt",), n_folds=2
        )
