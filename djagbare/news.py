"""
Module de génération d'actualités synthétiques.
"""

import numpy as np
import pandas as pd
from datetime import date, timedelta
from typing import List

from .config import (
    SimulationConfig,
    NewsConfig,
    sim_config,
    news_config,
)
from .simulation import ScenarioResult


class NewsGenerator:
    """
    Générateur d'actualités synthétiques.

    Simule:
    - Titres d'actualités
    - Fausses nouvelles
    - Titres ambigus
    - Nouvelles trompeusement positives
    - Ruptures de régime détectables dans les news
    """

    def __init__(
        self,
        sim_config: SimulationConfig = None,
        news_config: NewsConfig = None,
    ):
        from .config import sim_config as default_sim, news_config as default_news
        self.sim_config = sim_config or default_sim
        self.news_config = news_config or default_news

        np.random.seed(self.sim_config.random_seed + 2)  # Graine différente

        # Templates de titres par régime
        self.title_templates = {
            "bull": [
                "{asset} enregistre une forte croissance",
                "Résultats exceptionnels pour {asset}",
                "{asset} surperforme les attentes",
                "Confiance des investisseurs en {asset}",
                "{asset} bénéficie d'un marché favorable",
            ],
            "bear": [
                "{asset} en baisse sur le marché",
                "Inquiétudes autour de {asset}",
                "{asset} sous-performe les prévisions",
                "Volatilité accrue pour {asset}",
                "{asset} fait face à des défis",
            ],
            "crisis": [
                "Panique sur le marché : {asset} chute",
                "{asset} en difficulté majeure",
                "Risque systémique : {asset} impacté",
                "Vente massive sur {asset}",
                "{asset} au centre de la crise",
            ],
        }

        # Templates de fausses nouvelles (plus subtiles)
        self.fake_templates = [
            "Source proche : {asset} pourrait annoncer une alliance stratégique",
            "Rumeur de marché : investisseur majeur intéressé par {asset}",
            "Bruit de couloir : restructuration envisagée chez {asset}",
            "Analyste : {asset} sur la liste des rachats potentiels",
        ]

        # Templates de nouvelles trompeusement positives (plus subtiles)
        self.misleading_templates = [
            "{asset} se stabilise après la volatilité récente",
            "{asset} affiche un rebond technique sur la séance",
            "{asset} maintient son niveau de support",
            "{asset} voit un retour des acheteurs à bas prix",
        ]

    def _get_title_for_regime(self, asset: str, regime: str) -> str:
        """Génère un titre selon le régime."""
        templates = self.title_templates.get(regime, self.title_templates["bull"])
        template = np.random.choice(templates)
        # Utiliser le nom masqué
        masked_asset = self.sim_config.asset_mapping.get(asset, asset)
        return template.format(asset=masked_asset)

    def _generate_fake_news(self, asset: str) -> str:
        """Génère une fausse nouvelle."""
        template = np.random.choice(self.fake_templates)
        masked_asset = self.sim_config.asset_mapping.get(asset, asset)
        return template.format(asset=masked_asset)

    def _generate_misleading_news(self, asset: str) -> str:
        """Génère une nouvelle trompeusement positive."""
        template = np.random.choice(self.misleading_templates)
        masked_asset = self.sim_config.asset_mapping.get(asset, asset)
        return template.format(asset=masked_asset)

    def _generate_ambiguous_news(self, asset: str) -> str:
        """Génère un titre ambigu."""
        ambiguous_templates = [
            "{asset} : perspectives mitigées",
            "Analystes divisés sur {asset}",
            "{asset} à la croisée des chemins",
            "Incertitude autour de {asset}",
        ]
        template = np.random.choice(ambiguous_templates)
        masked_asset = self.sim_config.asset_mapping.get(asset, asset)
        return template.format(asset=masked_asset)

    def generate_news(
        self,
        scenario_result: ScenarioResult,
    ) -> pd.DataFrame:
        """
        Génère les actualités pour un scénario.

        Args:
            scenario_result: Résultat de simulation

        Returns:
            DataFrame des actualités
        """
        records = []

        dates = scenario_result.prices["date"].unique()

        for i, d in enumerate(dates):
            if i % self.news_config.news_frequency == 0:
                # Régime actuel
                current_regime = scenario_result.true_regimes[
                    scenario_result.true_regimes["date"] == d
                ]["regime"].values[0]

                for asset in self.sim_config.assets:
                    # Décider du type de news
                    rand = np.random.random()

                    if rand < self.news_config.fake_news_probability:
                        # Fausse nouvelle
                        headline = self._generate_fake_news(asset)
                        is_fake = True
                        is_misleading = False
                    elif rand < self.news_config.fake_news_probability + self.news_config.misleading_probability:
                        # Nouvelle trompeusement positive
                        headline = self._generate_misleading_news(asset)
                        is_fake = False
                        is_misleading = True
                    elif rand < self.news_config.fake_news_probability + self.news_config.misleading_probability + self.news_config.ambiguous_probability:
                        # Titre ambigu
                        headline = self._generate_ambiguous_news(asset)
                        is_fake = False
                        is_misleading = False
                    else:
                        # News normale selon le régime
                        # Le ton ne suit le régime qu'une partie du temps
                        tone = current_regime
                        if np.random.random() >= self.news_config.regime_fidelity:
                            tone = str(np.random.choice(list(self.title_templates)))
                        headline = self._get_title_for_regime(asset, tone)
                        is_fake = False
                        is_misleading = False

                    # Déterminer le split
                    split = "calibration" if i < int(len(dates) * self.sim_config.split_ratio) else "validation"

                    records.append({
                        "scenario_id": scenario_result.scenario_id,
                        "available_at": d,
                        "asset": asset,
                        "headline": headline,
                        "is_fake": is_fake,
                        "is_misleading": is_misleading,
                        "true_regime": current_regime,
                        "split": split,
                    })

        return pd.DataFrame(records)


def generate_news_csv(
    results: List[ScenarioResult],
    output_path: str,
):
    """
    Génère le fichier CSV des actualités (public).

    Args:
        results: Liste des résultats de scénarios
        output_path: Chemin de sortie
    """
    generator = NewsGenerator()

    all_news = []
    for result in results:
        news_df = generator.generate_news(result)
        all_news.append(news_df)

    all_news_df = pd.concat(all_news, ignore_index=True)

    # Appliquer le mapping des noms d'actifs
    mapping = sim_config.asset_mapping
    all_news_df["asset"] = all_news_df["asset"].map(mapping)

    # Remplacer les noms réels dans les headlines par les noms masqués
    for real_name, masked_name in mapping.items():
        all_news_df["headline"] = all_news_df["headline"].str.replace(real_name, masked_name)

    # Ne garder que les colonnes publiques
    public_columns = ["scenario_id", "available_at", "asset", "headline", "split"]
    all_news_df = all_news_df[public_columns].sort_values(["scenario_id", "available_at", "asset"])

    all_news_df.to_csv(output_path, index=False)
    print(f"Actualités sauvegardées dans {output_path}")


def generate_hidden_news_csv(
    results: List[ScenarioResult],
    output_path: str,
):
    """
    Génère le fichier CSV des actualités avec labels (hidden).
    Conserve les noms réels des actifs pour référence.

    Args:
        results: Liste des résultats de scénarios
        output_path: Chemin de sortie
    """
    generator = NewsGenerator()

    all_news = []
    for result in results:
        news_df = generator.generate_news(result)
        all_news.append(news_df)

    all_news_df = pd.concat(all_news, ignore_index=True)

    # Pour le fichier hidden, on garde les noms réels des actifs (pas de mapping)
    # et on garde toutes les colonnes pour les labels

    all_news_df.to_csv(output_path, index=False)
    print(f"Actualités (avec labels) sauvegardées dans {output_path}")


if __name__ == "__main__":
    from .simulation import MultivariateGBM

    print("Test génération d'actualités...")
    gbm = MultivariateGBM()
    results = gbm.simulate_all_scenarios()

    generate_news_csv(results, "djagbare/news.csv")
    generate_hidden_news_csv(results, "data/hidden/news_labels.csv")
    print("Terminé!")
