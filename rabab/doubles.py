"""Portefeuille équipondéré, référence commune du backtest.

Les autres portefeuilles sont ceux d'Inas (dossier `inas/`).
"""

import numpy as np

from contracts.interfaces import ASSETS, Decision


def equal_weight(obs, views, h, regime) -> Decision:
    n = len(ASSETS)
    return Decision(np.full(n, 1 / n), False, "équipondéré")
