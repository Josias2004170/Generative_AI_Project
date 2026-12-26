"""
Configuration du module Djagbare - Simulation de marchés synthétiques.
Paramètres et constantes pour la génération de données.
"""

from dataclasses import dataclass
from typing import Literal
from datetime import date, timedelta
import json
import os


def load_asset_mapping():
    """Charge le mapping des noms d'actifs depuis le fichier prive."""
    mapping_path = "data/hidden/asset_mapping.json"
    if os.path.exists(mapping_path):
        with open(mapping_path, "r") as f:
            return json.load(f)
    else:
        # Fallback si le fichier n'existe pas
        return {
            "AGRO": "Actif_01",
            "ASSUR": "Actif_02",
            "B-MC": "Actif_03",
            "BANK": "Actif_04",
            "CHIM": "Actif_05",
            "DISTR": "Actif_06",
            "IMMOB": "Actif_07",
            "L-SI": "Actif_08",
            "MINES": "Actif_09",
            "TCOM": "Actif_10",
        }


@dataclass
class SimulationConfig:
    """Configuration principale de la simulation."""

    # Graine aléatoire pour reproductibilité
    random_seed: int = 42

    # Configuration des scénarios
    n_scenarios: int = 100
    n_sessions: int = 252  # 252 séances de trading (~1 an)
    start_date: date = date(2027, 1, 4)  # Un mardi

    # Actifs à simuler (ordre correspond à Actif_01 à Actif_10)
    assets: list[str] = None

    # Split calibration/validation
    split_ratio: float = 0.7  # 70% calibration, 30% validation

    # Horizon de prédiction
    horizon: int = 5  # séances

    # Correspondance privée : nom réel -> nom exporté (charge depuis fichier)
    asset_mapping: dict[str, str] = None

    def __post_init__(self):
        if self.assets is None:
            self.assets = ["AGRO", "ASSUR", "B-MC", "BANK", "CHIM", "DISTR", "IMMOB", "L-SI", "MINES", "TCOM"]

        if self.asset_mapping is None:
            self.asset_mapping = load_asset_mapping()


@dataclass
class GBMConfig:
    """Configuration du mouvement brownien géométrique (GBM)."""

    # Paramètres par défaut (seront estimés sur données réelles)
    mu: float = 0.0005  # Dérive quotidienne moyenne
    sigma: float = 0.015  # Volatilité quotidienne
    dt: float = 1.0  # Pas de temps (1 séance)

    # Prix initial
    initial_price: float = 100.0


@dataclass
class RegimeConfig:
    """Configuration des régimes de Markov."""

    # Noms des régimes
    regimes: list[str] = None

    # Matrice de transition (probabilités de rester dans le même régime)
    transition_matrix: list[list[float]] = None

    # Paramètres GBM par régime (mu, sigma)
    regime_params: dict[str, dict[str, float]] = None

    # Corrélation de base
    base_correlation: float = 0.3

    # Augmentation de corrélation en crise
    crisis_correlation_boost: float = 0.4

    def __post_init__(self):
        if self.regimes is None:
            self.regimes = ["bull", "bear", "crisis"]

        if self.transition_matrix is None:
            # Matrice de transition par défaut
            # Probabilités de transition : bull->bull, bull->bear, bull->crisis, etc.
            self.transition_matrix = [
                [0.95, 0.04, 0.01],  # bull
                [0.03, 0.96, 0.01],  # bear
                [0.02, 0.03, 0.95],  # crisis
            ]

        if self.regime_params is None:
            # Paramètres par régime
            self.regime_params = {
                "bull": {"mu": 0.001, "sigma": 0.012},
                "bear": {"mu": -0.0005, "sigma": 0.018},
                "crisis": {"mu": -0.002, "sigma": 0.035},
            }


@dataclass
class GARCHConfig:
    """Configuration du modèle GARCH(1,1)."""

    omega: float = 0.00001  # Variance à long terme
    alpha: float = 0.1  # ARCH(1) - effet de choc passé
    beta: float = 0.85  # GARCH(1) - persistance de la variance
    nu: float = 5.0  # Degrés de liberté Student-t (queues épaisses)


@dataclass
class JumpConfig:
    """Configuration des sauts de Merton."""

    # Paramètres du processus de Poisson
    jump_intensity: float = 0.01  # Probabilité de saut par séance

    # Distribution des sauts (log-normale)
    jump_mean: float = -0.02  # Moyenne du log-saut (souvent négatif)
    jump_std: float = 0.05  # Écart-type du log-saut


@dataclass
class StressConfig:
    """Configuration des scénarios de stress."""

    # Types de stress
    stress_types: list[str] = None

    # Intensité des stress
    stress_multiplier: float = 2.0  # Multiplicateur de volatilité

    # Stress réservé à la validation
    validation_only_stress: str = "systemic_crisis"

    def __post_init__(self):
        if self.stress_types is None:
            self.stress_types = [
                "market_crash",
                "sector_shock",
                "liquidity_crisis",
                "systemic_crisis",  # Réservé validation
            ]


@dataclass
class FundamentalsConfig:
    """Configuration des fondamentaux synthétiques."""

    # Fréquence de mise à jour (en séances)
    update_frequency: int = 20  # ~1 mois

    # Plages de valeurs
    fair_value_range: tuple[float, float] = (50.0, 200.0)
    roe_range: tuple[float, float] = (-0.1, 0.25)  # -10% à 25%
    debt_ratio_range: tuple[float, float] = (0.1, 0.8)

    # Volatilité des fondamentaux
    fundamentals_volatility: float = 0.02


@dataclass
class NewsConfig:
    """Configuration des actualités synthétiques."""

    # Probabilité de fausse nouvelle
    fake_news_probability: float = 0.05

    # Probabilité de nouvelle trompeusement positive
    misleading_probability: float = 0.08

    # Probabilité de titre ambigu
    ambiguous_probability: float = 0.15

    # Fréquence des nouvelles (en séances)
    news_frequency: int = 5


@dataclass
class HMMConfig:
    """Configuration du HMM pour l'agent macro."""

    # Nombre d'états
    n_states: int = 3

    # Température de recalibration
    temperature: float = 1.0

    # Métriques à calculer
    compute_log_loss: bool = True
    compute_confusion_matrix: bool = True
    compute_detection_delay: bool = True


@dataclass
class CalibrationConfig:
    """Configuration de la calibration directionnelle."""

    # Méthodes de calibration
    methods: list[str] = None

    # Validation croisée
    n_folds: int = 5

    # Groupé par scénario
    group_by_scenario: bool = True

    def __post_init__(self):
        if self.methods is None:
            self.methods = ["platt", "isotonic"]


# Instance de configuration par défaut
sim_config = SimulationConfig()
gbm_config = GBMConfig()
regime_config = RegimeConfig()
garch_config = GARCHConfig()
jump_config = JumpConfig()
stress_config = StressConfig()
fundamentals_config = FundamentalsConfig()
news_config = NewsConfig()
hmm_config = HMMConfig()
calibration_config = CalibrationConfig()
