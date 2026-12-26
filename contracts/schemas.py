"""
Schémas communs pour le projet EMI d'IA générative.
Validation des données avec Pydantic.
"""

from datetime import date
from typing import Literal
from pydantic import BaseModel, Field, validator


class Asset(str):
    """Actifs valides."""
    ALLOWED_ASSETS = {"AGRO", "ASSUR", "B-MC", "BANK", "CHIM", "DISTR", "IMMOB", "L-SI", "MINES", "TCOM"}

    @classmethod
    def __get_validators__(cls):
        yield cls.validate

    @classmethod
    def validate(cls, v):
        if v not in cls.ALLOWED_ASSETS:
            raise ValueError(f"Asset must be one of {cls.ALLOWED_ASSETS}")
        return v


class Regime(str):
    """Régimes de marché."""
    ALLOWED_REGIMES = {"bull", "bear", "crisis"}

    @classmethod
    def __get_validators__(cls):
        yield cls.validate

    @classmethod
    def validate(cls, v):
        if v not in cls.ALLOWED_REGIMES:
            raise ValueError(f"Regime must be one of {cls.ALLOWED_REGIMES}")
        return v


class PriceRecord(BaseModel):
    """Enregistrement de prix synthétique."""
    scenario_id: int = Field(..., gt=0)
    date: date
    asset: Asset
    price: float = Field(..., gt=0)
    regime: Regime

    @validator('date')
    def date_format(cls, v):
        """Format de date YYYY-MM-DD."""
        return v


class FundamentalRecord(BaseModel):
    """Enregistrement de fondamentaux synthétiques."""
    scenario_id: int = Field(..., gt=0)
    available_at: date
    asset: Asset
    fair_value: float = Field(..., gt=0)
    roe: float  # Return on Equity, peut être négatif
    debt_ratio: float = Field(..., ge=0, le=1)  # Ratio d'endettement


class NewsRecord(BaseModel):
    """Enregistrement d'actualités synthétiques."""
    scenario_id: int = Field(..., gt=0)
    available_at: date
    asset: Asset
    headline: str
    is_fake: bool = False
    is_misleading: bool = False
    true_regime: Regime = None


class RegimeProbability(BaseModel):
    """Probabilités de régime filtrées."""
    scenario_id: int = Field(..., gt=0)
    date: date
    p_bull: float = Field(..., ge=0, le=1)
    p_bear: float = Field(..., ge=0, le=1)
    p_crisis: float = Field(..., ge=0, le=1)

    @validator('p_bull', 'p_bear', 'p_crisis')
    def probabilities_valid(cls, v):
        if not 0 <= v <= 1:
            raise ValueError("Probabilities must be in [0, 1]")
        return v

    @validator('p_crisis')
    def probabilities_sum_to_one(cls, v, values):
        if 'p_bull' in values and 'p_bear' in values:
            total = values['p_bull'] + values['p_bear'] + v
            if not (0.99 <= total <= 1.01):  # Tolérance numérique
                raise ValueError("Probabilities must sum to 1")
        return v


class PredictionRecord(BaseModel):
    """Enregistrement de prédictions d'agents."""
    date: date
    asset: Asset
    agent: str
    p_up: float = Field(..., ge=0, le=1)
    scenario_id: int = Field(..., gt=0)
    split: Literal["calibration", "validation"]


class DirectionLabel(BaseModel):
    """Label de direction pour calibration."""
    scenario_id: int = Field(..., gt=0)
    date: date
    asset: Asset
    direction: Literal["up", "down"]


class ScenarioConfig(BaseModel):
    """Configuration d'un scénario."""
    scenario_id: int = Field(..., gt=0)
    start_date: date
    n_sessions: int = Field(default=252, gt=0)
    assets: list[Asset]
    split_ratio: float = Field(default=0.7, ge=0, le=1)
