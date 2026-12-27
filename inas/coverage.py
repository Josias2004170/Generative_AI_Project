import numpy as np
import pandas as pd
from .risk_agent import forecast_garch_var

HORIZON = 5
WINDOW = 60
ALPHA = 0.95
N_SIM = 10000


def coverage(
    weights_history_df, prices_pivot, assets_syn, scenario_ids, dates_syn, rebalance_idx
):
    var_backtest_results = []

    for sid in scenario_ids:

        P = prices_pivot.loc[sid].to_numpy()

        scenario_weights = weights_history_df[
            (weights_history_df["scenario_id"] == sid)
            & (weights_history_df["strategie"] != "Oracle")
        ].set_index(["date", "strategie"])

        for t in rebalance_idx:

            # Historique disponible
            hist_prices = P[t - WINDOW : t + 1]

            # Rendements historiques glissants à 5 séances
            hist_returns_5d = hist_prices[HORIZON:] / hist_prices[:-HORIZON] - 1

            # Rendements futurs réalisés
            actual_returns = P[t + HORIZON] / P[t] - 1

            for strategy in ["Équipondéré", "GMV", "Markowitz", "Risk Parity"]:

                w = scenario_weights.loc[
                    (dates_syn[t], strategy), list(assets_syn)
                ].to_numpy(dtype=float)

                # Distribution historique des pertes
                historical_losses = -(hist_returns_5d @ w)

                # VaR prévisionnelle
                predicted_var = np.quantile(historical_losses, 0.95)

                # Perte réalisée
                actual_loss = -(actual_returns @ w)

                violation = int(actual_loss > predicted_var)

                var_backtest_results.append(
                    {
                        "scenario_id": sid,
                        "date": dates_syn[t],
                        "strategie": strategy,
                        "VaR prévue (%)": predicted_var * 100,
                        "Perte réalisée (%)": actual_loss * 100,
                        "Violation": violation,
                    }
                )

    var_backtest_df = pd.DataFrame(var_backtest_results)

    violations_summary = var_backtest_df.groupby("strategie").agg(
        Observations=("Violation", "count"),
        Violations=("Violation", "sum"),
        Taux_observe=("Violation", "mean"),
        VaR_moyenne=("VaR prévue (%)", "mean"),
    )

    violations_summary["Taux_observe"] *= 100

    violations_summary["Violations attendues"] = (
        violations_summary["Observations"] * 0.05
    )

    violations_summary["Taux théorique (%)"] = 5

    violations_summary["Écart absolu (pts)"] = abs(
        violations_summary["Taux_observe"] - 5
    )

    garch_results = []

    garch_errors = []

    rng_garch = np.random.default_rng(42)

    test_scenarios = scenario_ids

    for sid in test_scenarios:

        P = prices_pivot.loc[sid].to_numpy()

        scenario_weights = weights_history_df[
            (weights_history_df["scenario_id"] == sid)
            & (weights_history_df["strategie"] != "Oracle")
        ].set_index(["date", "strategie"])

        for t in rebalance_idx:

            hist_prices = P[: t + 1]

            hist_returns = hist_prices[1:] / hist_prices[:-1] - 1

            # Rendements historiques à 5 séances
            hist_5d = hist_prices[HORIZON:] / hist_prices[:-HORIZON] - 1

            actual_returns = P[t + HORIZON] / P[t] - 1

            for strategy in ["Équipondéré", "GMV", "Markowitz", "Risk Parity"]:

                w = scenario_weights.loc[
                    (dates_syn[t], strategy), list(assets_syn)
                ].to_numpy(dtype=float)

                portfolio_returns = hist_returns @ w

                actual_loss = -(actual_returns @ w)

                # VaR historique croissante
                var_expanding = np.quantile(-(hist_5d @ w), 0.95)

                # VaR historique 60 séances
                var_rolling = np.quantile(
                    -(hist_5d[-(WINDOW - HORIZON + 1) :] @ w), 0.95
                )

                try:

                    forecast = forecast_garch_var(
                        portfolio_returns,
                        horizon=HORIZON,
                        alpha=ALPHA,
                        n_sim=N_SIM,
                        rng=rng_garch,
                    )

                    var_garch = forecast["VaR"]

                    garch_results.append(
                        {
                            "scenario_id": sid,
                            "date": dates_syn[t],
                            "strategie": strategy,
                            "VaR historique 60": var_rolling * 100,
                            "VaR historique croissante": var_expanding * 100,
                            "VaR GARCH": var_garch * 100,
                            "CVaR GARCH": forecast["CVaR"] * 100,
                            "Violation historique 60": int(actual_loss > var_rolling),
                            "Violation croissante": int(actual_loss > var_expanding),
                            "Violation GARCH": int(actual_loss > var_garch),
                            "Persistance": forecast["Persistance"],
                            "Nu": forecast["Nu"],
                        }
                    )

                except (ValueError, np.linalg.LinAlgError) as e:

                    garch_errors.append(
                        {
                            "scenario_id": sid,
                            "date": dates_syn[t],
                            "strategie": strategy,
                            "erreur": str(e),
                        }
                    )

    garch_test_df = pd.DataFrame(garch_results)

    comparison_garch = garch_test_df.groupby("strategie").agg(
        Observations=("Violation GARCH", "count"),
        Historique_60=("Violation historique 60", "mean"),
        Historique_croissante=("Violation croissante", "mean"),
        GARCH_Student=("Violation GARCH", "mean"),
    )

    cols = ["Historique_60", "Historique_croissante", "GARCH_Student"]

    comparison_garch[cols] *= 100

    comparison_garch["Taux théorique"] = 5
    return {
        "var_backtest_df": var_backtest_df,
        "violations_summary": violations_summary,
        "garch_test_df": garch_test_df,
        "comparison_garch": comparison_garch,
        "errors": pd.DataFrame(garch_errors),
    }
