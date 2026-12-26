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
    - fair_value: Valeur fondamentale de l'actif
    - roe: Return on Equity
    - debt_ratio: Ratio d'endettement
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

        Args:
            scenario_result: Résultat de simulation avec prix

        Returns:
            DataFrame des fondamentaux
        """
        records = []

        # Dates disponibles pour les fondamentaux
        dates = scenario_result.prices["date"].unique()

        # Générer des fondamentaux à intervalles réguliers
        for i, d in enumerate(dates):
            if i % self.fund_config.update_frequency == 0:
                for asset in self.sim_config.assets:
                    # Valeur fondamentale proche du prix mais avec bruit
                    current_price = scenario_result.prices[
                        (scenario_result.prices["date"] == d) &
                        (scenario_result.prices["asset"] == asset)
                    ]["price"].values[0]

                    fair_value = current_price * np.random.uniform(0.9, 1.1)

                    # ROE dans la plage configurée
                    roe = np.random.uniform(*self.fund_config.roe_range)

                    # Debt ratio dans la plage configurée
                    debt_ratio = np.random.uniform(*self.fund_config.debt_ratio_range)

                    records.append({
                        "scenario_id": scenario_result.scenario_id,
                        "available_at": d,
                        "asset": asset,
                        "fair_value": fair_value,
                        "roe": roe,
                        "debt_ratio": debt_ratio,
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
