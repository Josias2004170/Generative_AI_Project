"""
Module de génération de fondamentaux synthétiques.
"""

import numpy as np
import pandas as pd
from datetime import date, timedelta
from typing import List

from .config import (
    SimulationConfig,
    FundamentalsConfig,
    sim_config,
    fundamentals_config,
)
from .simulation import ScenarioResult


class FundamentalsGenerator:
    """
    Générateur de fondamentaux synthétiques.

    Simule:
    - fair_value: Valeur fondamentale de l'actif (predictive du rendement futur)
    - roe: Return on Equity (lié au régime)
    - debt_ratio: Ratio d'endettement (plus élevé en crise)
    """

    def __init__(
        self,
        sim_config: SimulationConfig = None,
        fund_config: FundamentalsConfig = None,
    ):
        from .config import sim_config as default_sim, fundamentals_config as default_fund
        self.sim_config = sim_config or default_sim
        self.fund_config = fund_config or default_fund

        np.random.seed(self.sim_config.random_seed + 1)  # Graine différente

    def generate_fundamentals(
        self,
        scenario_result: ScenarioResult,
    ) -> pd.DataFrame:
        """
        Génère les fondamentaux pour un scénario.

        Les fondamentaux sont rendus prédictifs :
        - fair_value: corrélé avec le rendement futur (5 séances)
        - roe: plus élevé en bull, plus bas en crisis
        - debt_ratio: plus élevé en crisis

        Args:
            scenario_result: Résultat de simulation avec prix

        Returns:
            DataFrame des fondamentaux
        """
        records = []

        # Dates disponibles pour les fondamentaux
        dates = scenario_result.prices["date"].unique()

        # Récupérer les régimes vrais
        regimes_df = scenario_result.true_regimes

        # Générer des fondamentaux à intervalles réguliers
        for i, d in enumerate(dates):
            if i % self.fund_config.update_frequency == 0:
                # Régime actuel
                current_regime = regimes_df[regimes_df["date"] == d]["regime"].values[0]

                for asset in self.sim_config.assets:
                    # Prix actuel
                    current_price = scenario_result.prices[
                        (scenario_result.prices["date"] == d) &
                        (scenario_result.prices["asset"] == asset)
                    ]["price"].values[0]

                    # Prix futur (5 séances plus tard si disponible)
                    future_date_idx = min(i + self.sim_config.horizon, len(dates) - 1)
                    future_date = dates[future_date_idx]

                    future_price = scenario_result.prices[
                        (scenario_result.prices["date"] == future_date) &
                        (scenario_result.prices["asset"] == asset)
                    ]["price"].values[0]

                    # Rendement futur
                    future_return = (future_price - current_price) / current_price

                    # Fair value : prédictif du rendement futur
                    # Si le rendement futur est positif, fair_value > price
                    # Ajoutons un signal prédictif avec du bruit
                    signal_strength = 0.6  # Force du signal
                    fair_value_signal = current_price * (1 + signal_strength * future_return)
                    fair_value = fair_value_signal * np.random.uniform(0.95, 1.05)

                    # ROE : lié au régime
                    # Bull : ROE élevé, Bear : moyen, Crisis : bas
                    regime_roe = {
                        "bull": np.random.uniform(0.12, 0.25),
                        "bear": np.random.uniform(0.02, 0.15),
                        "crisis": np.random.uniform(-0.10, 0.05),
                    }
                    roe = regime_roe[current_regime]

                    # Debt ratio : plus élevé en crisis
                    regime_debt = {
                        "bull": np.random.uniform(0.15, 0.45),
                        "bear": np.random.uniform(0.30, 0.60),
                        "crisis": np.random.uniform(0.50, 0.80),
                    }
                    debt_ratio = regime_debt[current_regime]

                    # Déterminer le split
                    split = "calibration" if i < int(len(dates) * self.sim_config.split_ratio) else "validation"

                    records.append({
                        "scenario_id": scenario_result.scenario_id,
                        "available_at": d,
                        "asset": asset,
                        "fair_value": fair_value,
                        "roe": roe,
                        "debt_ratio": debt_ratio,
                        "split": split,
                    })

        return pd.DataFrame(records)


def generate_fundamentals_csv(
    results: List[ScenarioResult],
    output_path: str,
):
    """
    Génère le fichier CSV des fondamentaux.

    Args:
        results: Liste des résultats de scénarios
        output_path: Chemin de sortie
    """
    generator = FundamentalsGenerator()

    all_fundamentals = []
    for result in results:
        fund_df = generator.generate_fundamentals(result)
        all_fundamentals.append(fund_df)

    all_fundamentals_df = pd.concat(all_fundamentals, ignore_index=True)

    # Appliquer le mapping des noms d'actifs
    mapping = sim_config.asset_mapping
    all_fundamentals_df["asset"] = all_fundamentals_df["asset"].map(mapping)

    all_fundamentals_df.to_csv(output_path, index=False)
    print(f"Fondamentaux sauvegardés dans {output_path}")


if __name__ == "__main__":
    from .simulation import MultivariateGBM

    print("Test génération de fondamentaux...")
    gbm = MultivariateGBM()
    results = gbm.simulate_all_scenarios()

    generate_fundamentals_csv(results, "djagbare/fundamentals.csv")
    print("Terminé!")
