"""Doubles de test : remplacent le module d'Inas en attendant.

Ils respectent les interfaces du contrat mais ne sont PAS les modèles définitifs :
aucune conclusion financière ne doit reposer sur eux.
"""

import numpy as np

from contracts.interfaces import ASSETS, Decision


def equal_weight(obs, views, h, regime) -> Decision:
    n = len(ASSETS)
    return Decision(np.full(n, 1 / n), False, "équipondéré")


def inverse_volatility(obs, views, h, regime) -> Decision:
    """En attendant le portefeuille classique d'Inas."""
    r = np.diff(np.log(obs.prices.to_numpy()[-61:]), axis=0)
    w = 1 / np.maximum(r.std(axis=0), 1e-4)
    return Decision(w / w.sum(), False, "inverse de la volatilité")


def views_tilt(obs, views, h, regime) -> Decision:
    """En attendant Black-Litterman : inclinaison selon q / sigma moyen des agents."""
    if regime["p_crisis"] > 0.8:
        d = inverse_volatility(obs, views, h, regime)
        return Decision(d.weights, True, f"veto : p_crisis={regime['p_crisis']:.2f}, repli défensif")
    score = {a: [] for a in ASSETS}
    for v in views:
        score[v.asset].append(v.q / v.sigma)
    s = np.array([np.mean(score[a]) for a in ASSETS])
    w = np.clip(0.1 + 0.5 * (s - s.mean()), 0, 0.25)
    w /= w.sum()
    best = ", ".join(ASSETS[i] for i in np.argsort(-w)[:3])
    return Decision(w, False, f"surpondération : {best}")
