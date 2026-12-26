"""Doubles de test : remplacent les modules de Djagbare et d'Inas en attendant.

Ils respectent les interfaces du contrat mais ne sont PAS les modèles définitifs :
aucune conclusion financière ne doit reposer sur eux.
"""

from dataclasses import replace

import numpy as np
from sklearn.linear_model import LogisticRegression

from contracts.interfaces import ASSETS, Decision


def macro_double(obs) -> dict[str, float]:
    """En attendant le HMM : règle causale sur la volatilité et la tendance du MASI."""
    r = np.diff(np.log(obs.benchmark.to_numpy()[-21:]))
    vol, trend = r.std(), r.mean()
    score = np.array([trend / 0.002, -trend / 0.002, (vol - 0.017) / 0.004])
    p = np.exp(np.clip(score, -5, 5))
    p /= p.sum()
    return dict(zip(("p_bull", "p_bear", "p_crisis"), p.tolist()))


class PlattDouble:
    """En attendant la calibration de Djagbare : Platt par agent, puis gelé."""

    @staticmethod
    def _logit(p):
        p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p)).reshape(-1, 1)

    def fit(self, predictions, labels):
        """Ne garde que le split calibration ; labels déjà purgés."""
        df = predictions[predictions["split"] == "calibration"].merge(
            labels, on=["scenario_id", "date", "asset", "split"], validate="many_to_one")
        self.coef_ = {}
        for agent, g in df.groupby("agent"):
            m = LogisticRegression(C=1e6).fit(self._logit(g["p_up"]), g["direction"] == "up")
            self.coef_[agent] = float(m.coef_[0, 0]), float(m.intercept_[0])
        return self

    def __call__(self, view):
        a, b = self.coef_[view.agent]
        p = float(1 / (1 + np.exp(-(a * self._logit(view.p_up)[0, 0] + b))))
        return replace(view, p_up_cal=p, confidence=max(p, 1 - p))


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
