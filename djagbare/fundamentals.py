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
    - fair_value: observation bruitée de la valeur cachée V à la date de publication
    - roe, debt_ratio: niveau propre à l'actif, plus un faible effet du régime
      retardé (les comptes sont publiés avec retard) noyé dans un bruit commun

    Aucune donnée postérieure à la date de publication n'est utilisée.
    """

    def __init__(
        self,
        sim_config: SimulationConfig = None,
        fund_config: FundamentalsConfig = None,
    ):
        from .config import sim_config as default_sim, fundamentals_config as default_fund
        self.sim_config = sim_config or default_sim
        self.fund_config = fund_config or default_fund


    def generate_fundamentals(
        self,
        scenario_result: ScenarioResult,
    ) -> pd.DataFrame:
        """
        Génère les fondamentaux pour un scénario (strictement causal).

        Args:
            scenario_result: Résultat de simulation (prix, régimes, valeur cachée)

        Returns:
            DataFrame des fondamentaux
        """
        cfg = self.fund_config
        assets = self.sim_config.assets
        n = len(assets)
        latent = scenario_result.latent_values
        regimes = scenario_result.true_regimes["regime"].to_numpy()
        n_calibration = int(self.sim_config.n_sessions * self.sim_config.split_ratio)
        rng = np.random.default_rng(
            [self.sim_config.random_seed + 1, scenario_result.scenario_id]
        )
        regime_effect = {"bull": 1.0, "bear": 0.0, "crisis": -1.0}

        # Profil permanent de chaque entreprise
        base_roe = rng.uniform(0.02, 0.18, n)
        base_debt = rng.uniform(0.25, 0.65, n)

        records = []
        for i in range(0, len(latent), cfg.update_frequency):
            # Effet du régime de la publication précédente (aucun à la première)
            effect = regime_effect[regimes[i - cfg.update_frequency]] if i else 0.0
            roe = base_roe + 0.01 * effect + rng.normal(0, 0.02) + rng.normal(0, 0.02, n)
            debt = base_debt - 0.02 * effect + rng.normal(0, 0.04) + rng.normal(0, 0.04, n)
            fair_value = latent.iloc[i].to_numpy() * np.exp(rng.normal(0, cfg.fair_value_noise, n))

            for a, asset in enumerate(assets):
                records.append({
                    "scenario_id": scenario_result.scenario_id,
                    "available_at": latent.index[i],
                    "asset": asset,
                    "fair_value": fair_value[a],
                    "roe": float(np.clip(roe[a], *cfg.roe_range)),
                    "debt_ratio": float(np.clip(debt[a], *cfg.debt_ratio_range)),
                    "split": "calibration" if i < n_calibration else "validation",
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

    all_fundamentals_df = all_fundamentals_df.sort_values(["scenario_id", "available_at", "asset"])

    all_fundamentals_df.to_csv(output_path, index=False)
    print(f"Fondamentaux sauvegardés dans {output_path}")


if __name__ == "__main__":
    from .simulation import MultivariateGBM

    print("Test génération de fondamentaux...")
    gbm = MultivariateGBM()
    results = gbm.simulate_all_scenarios()

    generate_fundamentals_csv(results, "djagbare/fundamentals.csv")
    print("Terminé!")
