import numpy as np
import pandas as pd

HORIZON = 5


def evaluate(backtest_df, weights_history_df, prices_pivot, assets_syn, metadata):
    def compute_performance(group):

        group = group.sort_values("date")

        r = group["rendement"].to_numpy()

        # Valeur cumulée avec capital initial
        wealth = np.r_[1, np.cumprod(1 + r)]

        # Rendement cumulé
        cumulative_return = wealth[-1] - 1

        # Volatilité annualisée
        volatility = np.std(r, ddof=1)

        annual_volatility = volatility * np.sqrt(252 / HORIZON)

        # Ratio de Sharpe annualisé
        sharpe = (
            np.mean(r) / volatility * np.sqrt(252 / HORIZON)
            if volatility > 0
            else np.nan
        )

        # Maximum Drawdown
        running_max = np.maximum.accumulate(wealth)

        drawdown = wealth / running_max - 1

        max_drawdown = drawdown.min()

        return {
            "Rendement cumulé (%)": cumulative_return * 100,
            "Volatilité annualisée (%)": annual_volatility * 100,
            "Sharpe": sharpe,
            "Maximum Drawdown (%)": max_drawdown * 100,
            "HHI moyen": group["concentration_HHI"].mean(),
            "Poids maximal moyen (%)": group["poids_max"].mean() * 100,
        }

    performance_results = []

    for (sid, strategy), group in backtest_df.groupby(["scenario_id", "strategie"]):

        metrics = compute_performance(group)

        performance_results.append(
            {"scenario_id": sid, "strategie": strategy, **metrics}
        )

    performance_df = pd.DataFrame(performance_results)

    performance_summary = (
        performance_df.drop(columns="scenario_id")
        .groupby("strategie")
        .mean()
        .sort_values("Sharpe", ascending=False)
    )

    from scipy.stats import t as student_t

    returns_comparison = performance_df.pivot(
        index="scenario_id", columns="strategie", values="Rendement cumulé (%)"
    )

    regret_df = returns_comparison.drop(columns="Oracle").rsub(
        returns_comparison["Oracle"], axis=0
    )

    regret_summary = pd.DataFrame(
        {
            "Regret moyen (pts)": regret_df.mean(),
            "Regret médian (pts)": regret_df.median(),
            "Écart-type (pts)": regret_df.std(),
            "Regret minimal (pts)": regret_df.min(),
            "Regret maximal (pts)": regret_df.max(),
            "Surperformance de l'oracle (%)": (regret_df > 0).mean() * 100,
        }
    )

    n = regret_df.count()

    margin = student_t.ppf(0.975, n - 1) * regret_df.std() / np.sqrt(n)

    regret_summary["IC 95% inférieur"] = regret_df.mean() - margin

    regret_summary["IC 95% supérieur"] = regret_df.mean() + margin

    regret_summary = regret_summary.sort_values("Regret moyen (pts)")

    absolute_regret = regret_df.abs()

    absolute_regret_summary = pd.DataFrame(
        {
            "Regret absolu moyen (pts)": absolute_regret.mean(),
            "Regret absolu médian (pts)": absolute_regret.median(),
            "Regret absolu maximal (pts)": absolute_regret.max(),
            "Percentile 95% (pts)": absolute_regret.quantile(0.95),
        }
    ).sort_values("Regret absolu moyen (pts)")

    risk_results = []

    alpha = 0.95

    for strategy, group in backtest_df.groupby("strategie"):

        losses = -group["rendement"].to_numpy()

        # VaR empirique
        var_95 = np.quantile(losses, alpha)

        # CVaR empirique : 75 pires pertes sur 1 500
        n_tail = round((1 - alpha) * len(losses))

        cvar_95 = np.sort(losses)[-n_tail:].mean()

        risk_results.append(
            {
                "Stratégie": strategy,
                "VaR 95% (%)": var_95 * 100,
                "CVaR 95% (%)": cvar_95 * 100,
                "Perte maximale (%)": losses.max() * 100,
                "Fréquence de perte (%)": (losses > 0).mean() * 100,
                "Observations": len(losses),
            }
        )

    risk_synthetic_df = (
        pd.DataFrame(risk_results).set_index("Stratégie").sort_values("CVaR 95% (%)")
    )

    backtest_regime = backtest_df.merge(
        metadata[["scenario_id", "date", "regime"]],
        on=["scenario_id", "date"],
        how="left",
        validate="many_to_one",
    )

    regime_results = []

    for (regime, strategy), group in backtest_regime.groupby(["regime", "strategie"]):

        r = group["rendement"].to_numpy()

        losses = -r

        var = np.quantile(losses, 0.95)

        # CVaR empirique avec pondération fractionnaire
        sorted_losses = np.sort(losses)[::-1]

        tail_size = 0.05 * len(losses)
        k = int(np.floor(tail_size))
        fraction = tail_size - k

        cvar = (sorted_losses[:k].sum() + fraction * sorted_losses[k]) / tail_size

        regime_results.append(
            {
                "Régime": regime,
                "Stratégie": strategy,
                "Rendement moyen (%)": r.mean() * 100,
                "Volatilité (%)": r.std(ddof=1) * 100,
                "VaR 95% (%)": var * 100,
                "CVaR 95% (%)": cvar * 100,
                "Fréquence de perte (%)": (r < 0).mean() * 100,
                "Observations": len(r),
            }
        )

    regime_performance_df = pd.DataFrame(regime_results)

    final_comparison = performance_summary.copy()

    final_comparison["VaR 95% (%)"] = risk_synthetic_df["VaR 95% (%)"]

    final_comparison["CVaR 95% (%)"] = risk_synthetic_df["CVaR 95% (%)"]

    final_comparison["Regret moyen (pts)"] = regret_df.mean()

    final_comparison["Regret absolu moyen (pts)"] = regret_df.abs().mean()

    final_comparison.loc[
        "Oracle", ["Regret moyen (pts)", "Regret absolu moyen (pts)"]
    ] = 0

    crisis_results = regime_performance_df[
        regime_performance_df["Régime"] == "crisis"
    ].set_index("Stratégie")

    final_comparison["CVaR crise (%)"] = crisis_results["CVaR 95% (%)"]

    final_comparison = final_comparison.loc[
        ["Équipondéré", "GMV", "Markowitz", "Risk Parity", "Oracle"]
    ]

    additional_results = []

    for (sid, strategy), group in backtest_df.groupby(["scenario_id", "strategie"]):

        r = group.sort_values("date")["rendement"].to_numpy()

        # Rendement annualisé géométrique
        annual_return = np.prod(1 + r) ** (252 / (HORIZON * len(r))) - 1

        # Risque de baisse
        downside_deviation = np.sqrt(np.mean(np.minimum(r, 0) ** 2))

        # Ratio de Sortino annualisé
        sortino = (
            r.mean() / downside_deviation * np.sqrt(252 / HORIZON)
            if downside_deviation > 0
            else np.nan
        )

        additional_results.append(
            {
                "scenario_id": sid,
                "strategie": strategy,
                "Rendement annualisé (%)": annual_return * 100,
                "Sortino": sortino,
            }
        )

    additional_df = pd.DataFrame(additional_results)

    additional_summary = additional_df.groupby("strategie")[
        ["Rendement annualisé (%)", "Sortino"]
    ].mean()

    turnover_results = []

    for (sid, strategy), group in weights_history_df.groupby(
        ["scenario_id", "strategie"]
    ):

        group = group.sort_values("date").reset_index(drop=True)

        prices_scenario = prices_pivot.loc[sid]

        for k in range(1, len(group)):

            date_previous = group.loc[k - 1, "date"]
            date_current = group.loc[k, "date"]

            # Poids précédents
            w_previous = group.loc[k - 1, list(assets_syn)].to_numpy(dtype=float)

            # Nouveaux poids cibles
            w_current = group.loc[k, list(assets_syn)].to_numpy(dtype=float)

            # Rendements réalisés entre les deux décisions
            asset_returns = (
                prices_scenario.loc[date_current].to_numpy()
                / prices_scenario.loc[date_previous].to_numpy()
                - 1
            )

            # Poids après évolution des prix
            w_drift = w_previous * (1 + asset_returns)

            w_drift = w_drift / w_drift.sum()

            # Turnover
            turnover = 0.5 * np.abs(w_current - w_drift).sum()

            turnover_results.append(
                {
                    "scenario_id": sid,
                    "strategie": strategy,
                    "date": date_current,
                    "Turnover (%)": turnover * 100,
                }
            )

    turnover_df = pd.DataFrame(turnover_results)

    turnover_summary = turnover_df.groupby("strategie")["Turnover (%)"].agg(
        ["mean", "median", "std", "max", "count"]
    )

    turnover_summary.columns = [
        "Turnover moyen (%)",
        "Turnover médian (%)",
        "Écart-type (%)",
        "Turnover maximal (%)",
        "Observations",
    ]

    verification_metrics = additional_df.groupby("strategie").agg(
        Rendement_annualise_moyen=("Rendement annualisé (%)", "mean"),
        Rendement_annualise_median=("Rendement annualisé (%)", "median"),
        Sortino_moyen=("Sortino", "mean"),
        Sortino_median=("Sortino", "median"),
        Sortino_maximal=("Sortino", "max"),
    )
    return {
        "performance_df": performance_df,
        "performance_summary": performance_summary,
        "regret_df": regret_df,
        "regret_summary": regret_summary,
        "absolute_regret_summary": absolute_regret_summary,
        "risk_synthetic_df": risk_synthetic_df,
        "regime_performance_df": regime_performance_df,
        "final_comparison": final_comparison,
        "additional_df": additional_df,
        "verification_metrics": verification_metrics,
        "turnover_df": turnover_df,
        "turnover_summary": turnover_summary,
    }
