"""
Module de génération des données pour Inas (risque et optimisation).
Génère les métadonnées des scénarios et les données pour l'oracle.
"""

import numpy as np
import pandas as pd
from typing import List, Dict
import json

from .config import (
    SimulationConfig,
    sim_config,
)
from .simulation import ScenarioResult


class OracleDataGenerator:
    """
    Générateur de données pour l'oracle d'Inas.

    Produit :
    - scenario_metadata.csv : identifiant, type, split de chaque scénario
    - oracle_data.csv : rendements espérés et covariances par scénario et date
    """

    def __init__(self, sim_config: SimulationConfig = None):
        from .config import sim_config as default_sim
        self.sim_config = sim_config or default_sim

        np.random.seed(self.sim_config.random_seed + 3)

        # Types de scénarios possibles
        self.scenario_types = [
            "normal",
            "bull_persistent",
            "bear_persistent",
            "crisis_short",
            "crisis_long",
            "high_volatility",
            "low_volatility",
        ]

    def generate_scenario_metadata(
        self,
        results: List[ScenarioResult],
    ) -> pd.DataFrame:
        """
        Génère les métadonnées des scénarios.

        Args:
            results: Liste des résultats de scénarios

        Returns:
            DataFrame avec colonnes : scenario_id, type, n_calibration, n_validation
        """
        records = []

        for result in results:
            # Déterminer le type de scénario basé sur les régimes
            regimes = result.true_regimes["regime"].values
            n_crisis = np.sum(regimes == "crisis")
            n_bull = np.sum(regimes == "bull")
            n_bear = np.sum(regimes == "bear")

            # Classification du type
            if n_crisis > 100:
                scenario_type = "crisis_long"
            elif n_crisis > 20:
                scenario_type = "crisis_short"
            elif n_bull > 200:
                scenario_type = "bull_persistent"
            elif n_bear > 200:
                scenario_type = "bear_persistent"
            else:
                scenario_type = "normal"

            # Compter les séances par split
            n_total = len(regimes)
            n_calibration = int(n_total * self.sim_config.split_ratio)
            n_validation = n_total - n_calibration

            records.append({
                "scenario_id": result.scenario_id,
                "type": scenario_type,
                "n_calibration": n_calibration,
                "n_validation": n_validation,
                "n_total": n_total,
            })

        return pd.DataFrame(records)

    def generate_oracle_data(
        self,
        results: List[ScenarioResult],
    ) -> pd.DataFrame:
        """
        Génère les données pour l'oracle (rendements espérés et covariances).

        Args:
            results: Liste des résultats de scénarios

        Returns:
            DataFrame avec colonnes : scenario_id, date, expected_returns (JSON), covariance_matrix (JSON)
        """
        records = []

        for result in results:
            # Récupérer les prix
            prices_df = result.prices
            dates = prices_df["date"].unique()
            assets = self.sim_config.assets

            # Récupérer les régimes
            regime_by_date = dict(zip(result.true_regimes["date"], result.true_regimes["regime"]))

            # Table dates x actifs : évite de refiltrer tous les prix à chaque date
            wide = prices_df.pivot(index="date", columns="asset", values="price")[assets]

            for i, date in enumerate(dates):
                # Prix actuels
                current_prices = wide.loc[date]

                # Régime actuel
                current_regime = regime_by_date[date]

                # Rendements futurs (horizon H)
                future_date_idx = min(i + self.sim_config.horizon, len(dates) - 1)
                future_date = dates[future_date_idx]

                future_prices = wide.loc[future_date]

                # Rendements espérés (vrais rendements futurs)
                expected_returns = (future_prices / current_prices - 1).to_dict()

                # Matrice de covariance (basée sur le régime)
                # Pour simplifier, on utilise une matrice par régime
                if current_regime == "crisis":
                    # Covariance plus élevée en crise
                    base_cov = 0.0005
                elif current_regime == "bull":
                    base_cov = 0.0002
                else:  # bear
                    base_cov = 0.0003

                # Construire la matrice de covariance
                n_assets = len(assets)
                cov_matrix = np.zeros((n_assets, n_assets))

                # Définir les variances par régime
                if current_regime == "crisis":
                    variances = np.array([0.0012] * n_assets)
                    correlation = 0.5
                elif current_regime == "bull":
                    variances = np.array([0.0004] * n_assets)
                    correlation = 0.3
                else:  # bear
                    variances = np.array([0.0006] * n_assets)
                    correlation = 0.35

                # Remplir la matrice de covariance
                for a1 in range(n_assets):
                    for a2 in range(n_assets):
                        if a1 == a2:
                            cov_matrix[a1, a2] = variances[a1]
                        else:
                            # Covariance = correlation * sqrt(var1 * var2)
                            cov_matrix[a1, a2] = correlation * np.sqrt(variances[a1] * variances[a2])

                # Convertir en dictionnaire pour JSON
                cov_dict = {}
                for a1, asset1 in enumerate(assets):
                    cov_dict[asset1] = {}
                    for a2, asset2 in enumerate(assets):
                        cov_dict[asset1][asset2] = cov_matrix[a1, a2]

                records.append({
                    "scenario_id": result.scenario_id,
                    "date": date,
                    "expected_returns": json.dumps(expected_returns),
                    "covariance_matrix": json.dumps(cov_dict),
                    "regime": current_regime,  # Pour info seulement (ne doit pas être utilisé par l'oracle)
                })

        return pd.DataFrame(records)


def generate_scenario_metadata_csv(
    results: List[ScenarioResult],
    output_path: str,
):
    """
    Génère le fichier CSV des métadonnées des scénarios.

    Args:
        results: Liste des résultats de scénarios
        output_path: Chemin de sortie
    """
    generator = OracleDataGenerator()
    metadata_df = generator.generate_scenario_metadata(results)

    # Sauvegarder
    metadata_df.to_csv(output_path, index=False)
    print(f"Métadonnées des scénarios sauvegardées dans {output_path}")


def generate_oracle_data_csv(
    results: List[ScenarioResult],
    output_path: str,
):
    """
    Génère le fichier CSV des données pour l'oracle.

    Args:
        results: Liste des résultats de scénarios
        output_path: Chemin de sortie
    """
    generator = OracleDataGenerator()
    oracle_df = generator.generate_oracle_data(results)

    # Noms masqués, comme dans toutes les autres tables échangées
    mapping = sim_config.asset_mapping

    def mask(text):
        data = json.loads(text)
        return json.dumps({
            mapping[a]: {mapping[b]: x for b, x in v.items()} if isinstance(v, dict) else v
            for a, v in data.items()
        })

    for column in ("expected_returns", "covariance_matrix"):
        oracle_df[column] = oracle_df[column].map(mask)

    # Sauvegarder
    oracle_df.to_csv(output_path, index=False)
    print(f"Données oracle sauvegardées dans {output_path}")


if __name__ == "__main__":
    from .simulation import MultivariateGBM

    print("Test génération des données pour Inas...")
    gbm = MultivariateGBM()
    results = gbm.simulate_all_scenarios()

    generate_scenario_metadata_csv(results, "djagbare/scenario_metadata.csv")
    generate_oracle_data_csv(results, "djagbare/oracle_data.csv")
    print("Terminé!")
