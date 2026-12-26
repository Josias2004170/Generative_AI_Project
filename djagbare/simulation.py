"""
Module de simulation de marchés synthétiques.
GBM multivarié avec régimes de Markov.
"""

import numpy as np
import pandas as pd
from datetime import date, timedelta
from typing import Tuple, List, Dict
from dataclasses import dataclass

from .config import (
    SimulationConfig,
    GBMConfig,
    RegimeConfig,
    sim_config,
    gbm_config,
    regime_config,
    fundamentals_config,
    BENCHMARK,
)


def generate_trading_dates(start_date: date, n_sessions: int) -> List[date]:
    """
    Génère des dates de trading (exclut les week-ends).

    Args:
        start_date: Date de début
        n_sessions: Nombre de séances de trading

    Returns:
        Liste des dates de trading
    """
    dates = []
    current_date = start_date
    while len(dates) < n_sessions:
        # Sauter les week-ends (samedi=5, dimanche=6)
        if current_date.weekday() < 5:
            dates.append(current_date)
        current_date += timedelta(days=1)
    return dates


@dataclass
class ScenarioResult:
    """Résultat d'un scénario simulé."""
    scenario_id: int
    prices: pd.DataFrame  # colonnes: scenario_id, date, asset, price, split
    fundamentals: pd.DataFrame
    news: pd.DataFrame
    true_regimes: pd.DataFrame  # Régimes réels (hidden)
    latent_values: pd.DataFrame = None  # Valeur fondamentale cachée (dates x actifs)


class MultivariateGBM:
    """
    Mouvement Brownien Géométrique Multivarié avec régimes de Markov.

    Equations:
    - dS_t = μ_t S_t dt + σ_t S_t dW_t
    - S_{t+1} = S_t * exp((μ_t - 0.5 * σ_t^2) * dt + σ_t * sqrt(dt) * Z_t)
    - où Z_t ~ N(0, Σ_t) avec Σ_t la matrice de corrélation conditionnelle
    """

    def __init__(
        self,
        sim_config: SimulationConfig = None,
        gbm_config: GBMConfig = None,
        regime_config: RegimeConfig = None,
    ):
        from .config import sim_config as default_sim, gbm_config as default_gbm, regime_config as default_regime
        self.sim_config = sim_config or default_sim
        self.gbm_config = gbm_config or default_gbm
        self.regime_config = regime_config or default_regime

        # Fixer la graine
        np.random.seed(self.sim_config.random_seed)

        # Initialiser le générateur de régimes
        self._init_regime_generator()

    def _init_regime_generator(self):
        """Initialise le générateur de chaîne de Markov."""
        self.transition_matrix = np.array(self.regime_config.transition_matrix)
        self.regime_names = self.regime_config.regimes
        self.n_regimes = len(self.regime_names)

    def _generate_regime_sequence(self, n_steps: int) -> List[str]:
        """
        Génère une séquence de régimes par chaîne de Markov.

        Args:
            n_steps: Nombre de pas de temps

        Returns:
            Liste des régimes
        """
        # État initial (probabilité stationnaire ou uniforme)
        current_state = np.random.choice(self.n_regimes)

        regimes = []
        for _ in range(n_steps):
            regime = self.regime_names[current_state]
            regimes.append(regime)

            # Transition vers le prochain état
            current_state = np.random.choice(
                self.n_regimes, p=self.transition_matrix[current_state]
            )

        return regimes

    def _get_correlation_matrix(self, regime: str) -> np.ndarray:
        """
        Retourne la matrice de corrélation selon le régime.

        En crise, les corrélations sont plus fortes.

        Args:
            regime: Régime actuel

        Returns:
            Matrice de corrélation (n_assets x n_assets)
        """
        n_assets = len(self.sim_config.assets)

        if regime == "crisis":
            # Corrélations plus fortes en crise
            base_corr = self.regime_config.base_correlation + self.regime_config.crisis_correlation_boost
        else:
            base_corr = self.regime_config.base_correlation

        # Construire une matrice de corrélation avec structure de facteur commun
        # C = (1-ρ)I + ρJ où J est une matrice de 1
        corr_matrix = (1 - base_corr) * np.eye(n_assets) + base_corr * np.ones((n_assets, n_assets))

        # Ajouter de la variation aléatoire pour éviter la structure parfaite
        noise = np.random.normal(0, 0.05, (n_assets, n_assets))
        noise = (noise + noise.T) / 2  # Symétrique
        corr_matrix = corr_matrix + noise

        # S'assurer que c'est une matrice de corrélation valide
        # (positive semi-définie, diagonale = 1)
        np.fill_diagonal(corr_matrix, 1.0)

        # Projection vers le cône des matrices de corrélation
        eigenvalues, eigenvectors = np.linalg.eigh(corr_matrix)
        eigenvalues = np.maximum(eigenvalues, 1e-8)  # Positivité
        corr_matrix = eigenvectors @ np.diag(eigenvalues) @ eigenvectors.T

        return corr_matrix

    def _get_regime_params(self, regime: str) -> Tuple[float, float]:
        """
        Retourne les paramètres GBM pour un régime.

        Args:
            regime: Régime actuel

        Returns:
            (mu, sigma)
        """
        params = self.regime_config.regime_params.get(regime, self.regime_config.regime_params["bull"])
        return params["mu"], params["sigma"]

    def _generate_correlated_returns(
        self,
        n_steps: int,
        n_assets: int,
        regimes: List[str],
    ) -> np.ndarray:
        """
        Génère des rendements corrélés multivariés.

        Args:
            n_steps: Nombre de pas de temps
            n_assets: Nombre d'actifs
            regimes: Séquence de régimes

        Returns:
            Matrice des rendements (n_steps x n_assets)
        """
        returns = np.zeros((n_steps, n_assets))

        for t in range(n_steps):
            regime = regimes[t]
            mu, sigma = self._get_regime_params(regime)

            # Matrice de corrélation dépendant du régime
            corr_matrix = self._get_correlation_matrix(regime)

            # Cholesky pour générer des corrélations
            L = np.linalg.cholesky(corr_matrix)

            # Variables normales indépendantes
            Z = np.random.standard_normal(n_assets)

            # Rendements corrélés
            Z_corr = L @ Z

            # Rendements GBM
            dt = self.gbm_config.dt
            returns[t, :] = (mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * Z_corr

        return returns

    def simulate_scenario(self, scenario_id: int) -> ScenarioResult:
        """
        Simule un scénario complet.

        Args:
            scenario_id: Identifiant du scénario

        Returns:
            ScenarioResult avec prix, fondamentaux, news, régimes
        """
        n_steps = self.sim_config.n_sessions
        n_assets = len(self.sim_config.assets)

        # Générer la séquence de régimes
        regimes = self._generate_regime_sequence(n_steps)

        # Générer les rendements corrélés
        returns = self._generate_correlated_returns(n_steps, n_assets, regimes)

        # Générer les prix (dates de trading uniquement)
        dates = generate_trading_dates(self.sim_config.start_date, n_steps)

        # Prix initiaux aléatoires autour de 100
        initial_prices = np.random.uniform(80, 120, n_assets)

        # Prix et valeur fondamentale cachée, simulés séance par séance
        prices, latent = self._simulate_paths(scenario_id, initial_prices, returns, regimes)

        # Créer le DataFrame des prix
        price_records = []
        for t in range(n_steps):
            for a, asset in enumerate(self.sim_config.assets):
                # Déterminer le split (70% calibration, 30% validation)
                split = "calibration" if t < int(n_steps * self.sim_config.split_ratio) else "validation"

                price_records.append({
                    "scenario_id": scenario_id,
                    "date": dates[t],
                    "asset": asset,
                    "price": prices[t, a],
                    "split": split,
                })

        prices_df = pd.DataFrame(price_records)

        # DataFrames vides pour fundamentals et news (seront remplis plus tard)
        fundamentals_df = pd.DataFrame(columns=[
            "scenario_id", "available_at", "asset", "fair_value", "roe", "debt_ratio"
        ])
        news_df = pd.DataFrame(columns=[
            "scenario_id", "available_at", "asset", "headline"
        ])

        # DataFrame des régimes vrais
        true_regimes_df = pd.DataFrame([
            {"scenario_id": scenario_id, "date": dates[t], "regime": regimes[t]}
            for t in range(n_steps)
        ])

        return ScenarioResult(
            scenario_id=scenario_id,
            prices=prices_df,
            fundamentals=fundamentals_df,
            news=news_df,
            true_regimes=true_regimes_df,
            latent_values=pd.DataFrame(latent, index=dates, columns=self.sim_config.assets),
        )

    def _simulate_paths(self, scenario_id, initial_prices, returns, regimes):
        """
        Simule conjointement log V (valeur cachée) et log P (prix).

            log V_t = log V_{t-1} + dérive_t + sigma_V * e_t
            log P_t = log P_{t-1} + r_t + kappa * (log V_{t-1} - log P_{t-1})

        Tout est causal : l'état en t ne dépend que de t-1 et des chocs de t.
        L'écart V/P est donc informatif sur la suite sans lire le futur.
        """
        cfg = fundamentals_config
        rng = np.random.default_rng([self.sim_config.random_seed, scenario_id, 7])
        n_steps, n_assets = returns.shape

        # Écart initial tiré dans la loi stationnaire approchée
        gap_std = np.sqrt((0.02**2 + cfg.latent_volatility**2) / (2 * cfg.mean_reversion))
        log_p = np.log(initial_prices)
        log_v = log_p + rng.normal(0, gap_std, n_assets)

        out_p, out_v = np.empty_like(returns), np.empty_like(returns)
        for t in range(n_steps):
            mu, sigma = self._get_regime_params(regimes[t])
            gap = log_v - log_p
            log_p = log_p + returns[t] + cfg.mean_reversion * gap
            log_v = log_v + (mu - 0.5 * sigma**2) + cfg.latent_volatility * rng.standard_normal(n_assets)
            out_p[t], out_v[t] = log_p, log_v
        return np.exp(out_p), np.exp(out_v)

    def simulate_all_scenarios(self) -> List[ScenarioResult]:
        """
        Simule tous les scénarios.

        Returns:
            Liste de ScenarioResult
        """
        results = []
        for scenario_id in range(1, self.sim_config.n_scenarios + 1):
            result = self.simulate_scenario(scenario_id)
            results.append(result)

        return results


def compute_benchmark(prices: pd.DataFrame) -> pd.DataFrame:
    """
    MASI synthétique : indice équipondéré des dix actifs, base 100 à la 1re séance.

    Hypothèse provisoire (pas de capitalisations disponibles) : à remplacer par
    une pondération par capitalisation quand elle sera calibrée.
    """
    wide = prices.pivot(index=["scenario_id", "date"], columns="asset", values="price")
    returns = wide.groupby(level="scenario_id").pct_change().mean(axis=1).fillna(0.0)
    level = 100 * (1 + returns).groupby(level="scenario_id").cumprod()
    out = level.rename("price").reset_index()
    out["asset"] = BENCHMARK
    split = prices[["scenario_id", "date", "split"]].drop_duplicates()
    return out.merge(split, on=["scenario_id", "date"])[list(prices.columns)]


def generate_prices_csv(results: List[ScenarioResult], output_path: str):
    """
    Génère le fichier CSV des prix au format attendu.

    Args:
        results: Liste des résultats de scénarios
        output_path: Chemin de sortie
    """
    all_prices = pd.concat([r.prices for r in results], ignore_index=True)

    # Appliquer le mapping des noms d'actifs
    mapping = sim_config.asset_mapping
    all_prices["asset"] = all_prices["asset"].map(mapping)
    all_prices = pd.concat([all_prices, compute_benchmark(all_prices)], ignore_index=True)

    # Tri par nom masqué : l'ordre des lignes ne doit pas trahir la correspondance
    all_prices = all_prices.sort_values(["scenario_id", "date", "asset"])

    # Sauvegarder
    all_prices.to_csv(output_path, index=False)
    print(f"Prix sauvegardés dans {output_path}")


def generate_regimes_csv(results: List[ScenarioResult], output_path: str):
    """
    Génère le fichier CSV des régimes vrais (hidden).

    Args:
        results: Liste des résultats de scénarios
        output_path: Chemin de sortie
    """
    all_regimes = pd.concat([r.true_regimes for r in results], ignore_index=True)

    # Sauvegarder dans data/hidden/
    all_regimes.to_csv(output_path, index=False)
    print(f"Régimes sauvegardés dans {output_path}")


if __name__ == "__main__":
    # Test rapide
    print("Initialisation de la simulation GBM...")
    gbm = MultivariateGBM()

    print(f"Simulation de {sim_config.n_scenarios} scénarios...")
    results = gbm.simulate_all_scenarios()

    print(f"Génération des fichiers CSV...")
    generate_prices_csv(results, "djagbare/prices.csv")
    generate_regimes_csv(results, "data/hidden/true_regimes.csv")

    print("Terminé!")
