"""
Schémas communs pour le projet EMI d'IA générative.
Validation des données avec Pydantic 2.
"""

from datetime import date
from typing import Literal
from pydantic import BaseModel, Field, field_validator


# Actifs valides (noms reels)
ALLOWED_ASSETS = {"AGRO", "ASSUR", "B-MC", "BANK", "CHIM", "DISTR", "IMMOB", "L-SI", "MINES", "TCOM"}

# Actifs masques (noms publics)
ALLOWED_MASKED_ASSETS = {"Actif_01", "Actif_02", "Actif_03", "Actif_04", "Actif_05", "Actif_06", "Actif_07", "Actif_08", "Actif_09", "Actif_10"}

# Benchmark : present dans les prix, ne recoit jamais de poids
BENCHMARK = "MASI"

# Regimes de marche
ALLOWED_REGIMES = {"bull", "bear", "crisis"}


class PriceRecord(BaseModel):
    """Enregistrement de prix synthétique."""
    scenario_id: int = Field(..., gt=0)
    date: date
    asset: str  # Accepte les noms masques
    price: float = Field(..., gt=0)
    split: Literal["calibration", "validation"]

    @field_validator('asset')
    @classmethod
    def asset_valid(cls, v):
        """Valide que l'actif est masque, ou qu'il s'agit du benchmark."""
        if v not in ALLOWED_MASKED_ASSETS | {BENCHMARK}:
            raise ValueError(f"Asset must be one of {ALLOWED_MASKED_ASSETS}")
        return v


class FundamentalRecord(BaseModel):
    """Enregistrement de fondamentaux synthétiques."""
    scenario_id: int = Field(..., gt=0)
    available_at: date
    asset: str  # Accepte les noms masques
    fair_value: float = Field(..., gt=0)
    roe: float  # Return on Equity, peut être négatif
    debt_ratio: float = Field(..., ge=0, le=1)  # Ratio d'endettement
    split: Literal["calibration", "validation"]

    @field_validator('asset')
    @classmethod
    def asset_valid(cls, v):
        """Valide que l'actif est dans la liste des actifs masques."""
        if v not in ALLOWED_MASKED_ASSETS:
            raise ValueError(f"Asset must be one of {ALLOWED_MASKED_ASSETS}")
        return v


class NewsRecord(BaseModel):
    """Actualité publique : aucun label de vérité (extra interdit)."""
    model_config = {"extra": "forbid"}

    scenario_id: int = Field(..., gt=0)
    available_at: date
    asset: str  # Accepte les noms masques
    headline: str
    split: Literal["calibration", "validation"]

    @field_validator('asset')
    @classmethod
    def asset_valid(cls, v):
        """Valide que l'actif est dans la liste des actifs masques."""
        if v not in ALLOWED_MASKED_ASSETS:
            raise ValueError(f"Asset must be one of {ALLOWED_MASKED_ASSETS}")
        return v


class RegimeProbability(BaseModel):
    """Probabilités de régime filtrées."""
    scenario_id: int = Field(..., gt=0)
    date: date
    p_bull: float = Field(..., ge=0, le=1)
    p_bear: float = Field(..., ge=0, le=1)
    p_crisis: float = Field(..., ge=0, le=1)

    @field_validator('p_bull', 'p_bear', 'p_crisis')
    @classmethod
    def probabilities_valid(cls, v):
        if not 0 <= v <= 1:
            raise ValueError("Probabilities must be in [0, 1]")
        return v

    @field_validator('p_crisis')
    @classmethod
    def probabilities_sum_to_one(cls, v, info):
        if 'p_bull' in info.data and 'p_bear' in info.data:
            total = info.data['p_bull'] + info.data['p_bear'] + v
            if not (0.99 <= total <= 1.01):  # Tolérance numérique
                raise ValueError("Probabilities must sum to 1")
        return v


class PredictionRecord(BaseModel):
    """Enregistrement de prédictions d'agents."""
    date: date
    asset: str  # Accepte les noms masques
    agent: str
    p_up: float = Field(..., ge=0, le=1)
    scenario_id: int = Field(..., gt=0)
    split: Literal["calibration", "validation"]

    @field_validator('asset')
    @classmethod
    def asset_valid(cls, v):
        """Valide que l'actif est dans la liste des actifs masques."""
        if v not in ALLOWED_MASKED_ASSETS:
            raise ValueError(f"Asset must be one of {ALLOWED_MASKED_ASSETS}")
        return v


class DirectionLabel(BaseModel):
    """Label de direction pour calibration."""
    scenario_id: int = Field(..., gt=0)
    date: date
    asset: str  # Accepte les noms masques
    direction: Literal["up", "down"]

    @field_validator('asset')
    @classmethod
    def asset_valid(cls, v):
        """Valide que l'actif est dans la liste des actifs masques."""
        if v not in ALLOWED_MASKED_ASSETS:
            raise ValueError(f"Asset must be one of {ALLOWED_MASKED_ASSETS}")
        return v


class ScenarioConfig(BaseModel):
    """Configuration d'un scénario."""
    scenario_id: int = Field(..., gt=0)
    start_date: date
    n_sessions: int = Field(default=252, gt=0)
    assets: list[str]  # Accepte les noms reels (pour la configuration)
    split_ratio: float = Field(default=0.7, ge=0, le=1)
