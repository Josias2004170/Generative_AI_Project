import numpy as np
import pandas as pd
from .portfolio_optimizer import (
    optimize_oracle,
    markowitz_syn,
    equal_weight_syn,
    gmv_syn,
    risk_parity_syn,
)


def backtest(prices_syn, metadata, oracle):
    mu_all = oracle["mu5_path"]

    Sigma_all = oracle["Sigma5_path"]

    valid5 = oracle["valid5"]

    n_scenarios, n_dates, n_assets = mu_all.shape

    ecarts_mu = np.ptp(mu_all, axis=2)

    if not np.allclose(ecarts_mu[valid5], 0):
        raise ValueError("Rendements non identiques")

    W_oracle = np.full((n_scenarios, n_dates, n_assets), np.nan)

    cov_valides = Sigma_all[valid5]

    ones = np.ones((len(cov_valides), n_assets, 1))

    solution = np.linalg.solve(cov_valides, ones).squeeze(-1)

    weights = solution / solution.sum(axis=1, keepdims=True)

    invalid = (weights < 0).any(axis=1) | (weights > 0.30).any(axis=1)

    mu_valides = mu_all[valid5]

    for k in np.where(invalid)[0]:
        weights[k] = optimize_oracle(mu_valides[k], cov_valides[k])

    W_oracle[valid5] = weights

    WINDOW = 60

    HORIZON = 5

    MAX_WEIGHT = 0.30

    assets_syn = oracle["assets"]

    scenario_ids = oracle["scenario_id"]

    prices_pivot = prices_syn.pivot(
        index=["scenario_id", "date"], columns="asset", values="price"
    )

    prices_pivot = prices_pivot.reindex(columns=assets_syn).sort_index()

    split_summary = metadata.groupby(["scenario_id", "split"]).size().unstack()

    dates_syn = pd.to_datetime(oracle["date"][0])

    meta_first = metadata[metadata["scenario_id"] == scenario_ids[0]].sort_values(
        "date"
    )

    validation_idx = np.where(meta_first["split"].values == "validation")[0]

    rebalance_idx = validation_idx[validation_idx + HORIZON < len(dates_syn)][::HORIZON]

    backtest_results = []

    weights_history = []

    for i, sid in enumerate(scenario_ids):

        P = prices_pivot.loc[sid].to_numpy()

        for t in rebalance_idx:

            # Vérification de la fenêtre oracle
            assert valid5[i, t]

            # Données historiques disponibles
            historical_prices = P[t - WINDOW : t + 1]

            historical_returns = historical_prices[1:] / historical_prices[:-1] - 1

            # Estimation des paramètres
            mu_hist = historical_returns.mean(axis=0)

            cov_hist = np.cov(historical_returns, rowvar=False)

            # Construction des allocations
            strategies_weights = {
                "Équipondéré": equal_weight_syn(n_assets),
                "GMV": gmv_syn(cov_hist),
                "Markowitz": markowitz_syn(mu_hist, cov_hist),
                "Risk Parity": risk_parity_syn(cov_hist),
                "Oracle": W_oracle[i, t],
            }

            # Rendements futurs réalisés
            realized_returns = P[t + HORIZON] / P[t] - 1

            # Évaluation des stratégies
            for strategy, w in strategies_weights.items():

                assert np.isclose(w.sum(), 1)
                assert w.min() >= -1e-8
                assert w.max() <= MAX_WEIGHT + 1e-8

                portfolio_return = w @ realized_returns

                backtest_results.append(
                    {
                        "scenario_id": sid,
                        "date": dates_syn[t],
                        "date_fin": dates_syn[t + HORIZON],
                        "strategie": strategy,
                        "rendement": portfolio_return,
                        "poids_max": w.max(),
                        "concentration_HHI": np.sum(w**2),
                    }
                )

                weights_history.append(
                    {
                        "scenario_id": sid,
                        "date": dates_syn[t],
                        "strategie": strategy,
                        **dict(zip(assets_syn, w)),
                    }
                )

    backtest_df = pd.DataFrame(backtest_results)

    weights_history_df = pd.DataFrame(weights_history)
    return (
        backtest_df,
        weights_history_df,
        prices_pivot,
        assets_syn,
        scenario_ids,
        dates_syn,
        rebalance_idx,
    )
