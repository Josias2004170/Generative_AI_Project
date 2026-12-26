"""Objets échangés en mémoire entre les trois modules (section 10 du contrat)."""

from dataclasses import dataclass, field
from datetime import date
from typing import Protocol

import numpy as np
import pandas as pd

HORIZON = 5
REBALANCE_EVERY = 5
BENCHMARK = "MASI"
ASSETS = [f"Actif_{i:02d}" for i in range(1, 11)]


@dataclass(frozen=True)
class Observation:
    """Tout ce qui est connu à la clôture de `date`, et rien d'autre."""
    scenario_id: int
    split: str
    date: date
    prices: pd.DataFrame        # dates <= date ; colonnes = ASSETS
    benchmark: pd.Series        # MASI, dates <= date
    fundamentals: pd.DataFrame  # dernière publication par actif (index = asset)
    news: pd.DataFrame          # titres publiés à ce jour : available_at, asset, headline


@dataclass(frozen=True)
class View:
    """Vue d'un agent sur un actif à l'horizon H (rendement simple, en décimales)."""
    scenario_id: int
    split: str
    date: date
    asset: str
    agent: str
    horizon: int
    p_up: float         # probabilité brute de hausse
    q: float            # rendement attendu
    sigma: float        # dispersion prévisionnelle du rendement
    q_low: float        # intervalle conforme
    q_high: float
    p_up_cal: float     # = p_up tant que calibrate() n'a pas été appliqué
    confidence: float   # probabilité calibrée du sens prévu : max(p, 1 - p)


@dataclass(frozen=True)
class Decision:
    """Réponse de construct() : poids long-only de somme 1, veto, justification."""
    weights: np.ndarray  # ordre de ASSETS
    veto: bool = False
    justification: str = ""
    extra: dict = field(default_factory=dict)


class MacroAgent(Protocol):            # Djagbare
    def __call__(self, observation: Observation) -> dict[str, float]: ...


class Calibrator(Protocol):            # Djagbare
    def __call__(self, view: View) -> View: ...


class PortfolioConstructor(Protocol):  # Inas
    def __call__(self, obs: Observation, views: list[View], h: int,
                 regime: dict[str, float]) -> Decision: ...
