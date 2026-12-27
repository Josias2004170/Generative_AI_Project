"""Agents technique, fondamental et sentiment.

Chaque agent transforme une Observation en variables par actif, puis deux
modèles linéaires donnent p_up (logistique) et q (ridge). Le rendement est
modélisé en unités de volatilité récente : q et sigma s'adaptent au marché.
"""

from functools import lru_cache

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from contracts.interfaces import ASSETS, HORIZON, Observation, View

WARMUP = 20  # séances d'historique nécessaires


def horizon_volatility(obs: Observation, h: int = HORIZON) -> np.ndarray:
    p = np.log(obs.prices.to_numpy()[-(WARMUP + 1):])
    return np.maximum(np.diff(p, axis=0).std(axis=0, ddof=1), 1e-4) * np.sqrt(h)


def technical_features(obs: Observation) -> np.ndarray:
    p = np.log(obs.prices.to_numpy()[-(WARMUP + 1):])
    r = np.diff(p, axis=0)
    vol = np.maximum(r.std(axis=0, ddof=1), 1e-4)
    gains, losses = np.maximum(r[-14:], 0).sum(axis=0), np.maximum(-r[-14:], 0).sum(axis=0)
    rsi = gains / np.maximum(gains + losses, 1e-12) - 0.5
    return np.column_stack([
        (p[-1] - p[-6]) / (vol * np.sqrt(5)),          # momentum 5 séances
        (p[-1] - p[0]) / (vol * np.sqrt(WARMUP)),      # momentum 20 séances
        rsi,
        np.log(r[-5:].std(axis=0) / vol + 1e-3),       # accélération de la volatilité
    ])


def fundamental_features(obs: Observation) -> np.ndarray:
    f = obs.fundamentals
    gap = np.log(f["fair_value"].to_numpy() / obs.prices.to_numpy()[-1])
    return np.column_stack([gap / horizon_volatility(obs), f["roe"], f["debt_ratio"]])


# Lexique par mots-clés, écrit sans connaître les labels de vérité.
LEXICON = {
    "forte croissance": 1, "exceptionnel": 1, "surperforme": 1, "confiance": 1, "favorable": 1,
    "rebond": 0.5, "retour des acheteurs": 0.5, "stabilise": 0.5, "support": 0.5,
    "en baisse": -1, "inquiétude": -1, "sous-performe": -1, "volatilité accrue": -1, "défis": -1,
    "panique": -2, "difficulté": -2, "systémique": -2, "vente massive": -2, "crise": -2,
}


@lru_cache(maxsize=None)
def headline_score(headline: str) -> float:
    text = headline.lower()
    hits = [score for key, score in LEXICON.items() if key in text]
    return float(max(-2, min(2, sum(hits))))


def sentiment_features(obs: Observation) -> np.ndarray:
    scores = np.zeros((len(ASSETS), 2))  # dernier titre, moyenne des 4 derniers
    recent = obs.news.tail(4 * len(ASSETS))
    by_asset = {a: [] for a in ASSETS}
    for asset, headline in recent[["asset", "headline"]].to_numpy(dtype=object):
        by_asset[asset].append(headline_score(headline))
    for i, a in enumerate(ASSETS):
        if by_asset[a]:
            scores[i] = by_asset[a][-1], np.mean(by_asset[a][-4:])
    market = np.full(len(ASSETS), scores[:, 0].mean())  # climat général du jour
    return np.column_stack([scores, market])


FEATURES = {
    "technical": technical_features,
    "fundamental": fundamental_features,
    "sentiment": sentiment_features,
}


class Linear:
    """w.x + b extrait d'un pipeline ajusté : bien plus rapide que scikit-learn par appel."""

    def __init__(self, pipeline):
        scaler, model = pipeline[0], pipeline[-1]
        self.w = np.ravel(model.coef_) / scaler.scale_
        self.b = float(np.ravel(model.intercept_)[0] - self.w @ scaler.mean_)

    def __call__(self, X):
        return X @ self.w + self.b


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


class Agent:
    """Agent prédictif : fit() sur la calibration, puis paramètres gelés."""

    def __init__(self, name: str, coverage: float = 0.90, n_folds: int = 5):
        self.name, self.features = name, FEATURES[name]
        self.coverage, self.n_folds = coverage, n_folds

    @staticmethod
    def _models(X, y, vol):
        z = y / vol
        direction = make_pipeline(StandardScaler(), LogisticRegression(C=0.1)).fit(X, y > 0)
        size = make_pipeline(StandardScaler(), Ridge(alpha=100.0)).fit(X, z)
        return Linear(direction), Linear(size)

    def fit(self, X, y, vol, groups):
        """Renvoie les prévisions hors échantillon (validation croisée par scénario).

        Ce sont elles, et non des prévisions sur données apprises, qui servent à
        la calibration de Djagbare et aux intervalles.
        """
        p_oof, z_oof = np.empty(len(y)), np.empty(len(y))
        self.fold_of_, self.fold_models_ = {}, []
        for k, (tr, te) in enumerate(GroupKFold(self.n_folds).split(X, groups=groups)):
            models = self._models(X[tr], y[tr], vol[tr])
            self.fold_models_.append(models)
            self.fold_of_.update(dict.fromkeys(np.unique(groups[te]).tolist(), k))
            p_oof[te] = sigmoid(models[0](X[te]))
            z_oof[te] = models[1](X[te])
        self.model_ = self._models(X, y, vol)
        residual = y / vol - z_oof
        self.scale_ = float(residual.std())
        # Conforme : quantile fini des résidus absolus hors échantillon
        level = min(1.0, np.ceil((len(y) + 1) * self.coverage) / len(y))
        self.half_width_ = float(np.quantile(np.abs(residual), level, method="higher"))
        return p_oof, z_oof * vol

    def predict(self, obs: Observation) -> list[View]:
        """En calibration, utilise le modèle qui n'a jamais vu ce scénario."""
        models = self.model_
        if obs.split == "calibration" and obs.scenario_id in self.fold_of_:
            models = self.fold_models_[self.fold_of_[obs.scenario_id]]
        X, vol = self.features(obs), horizon_volatility(obs)
        p = sigmoid(models[0](X))
        q = models[1](X) * vol
        half = self.half_width_ * vol
        return [View(obs.scenario_id, obs.split, obs.date, a, self.name, HORIZON,
                     float(p[i]), float(q[i]), float(self.scale_ * vol[i]),
                     float(q[i] - half[i]), float(q[i] + half[i]),
                     float(p[i]), float(max(p[i], 1 - p[i])))
                for i, a in enumerate(ASSETS)]


def fit_agents(market, rebalance_dates, h: int = HORIZON) -> dict[str, Agent]:
    """Apprend sur les dates dont l'étiquette est entièrement en calibration."""
    X = {name: [] for name in FEATURES}
    y, vol, groups = [], [], []
    for sc in market:
        for t in rebalance_dates(sc):
            if t + h >= len(sc.dates) or sc.splits[t + h] != "calibration":
                continue  # purge : l'étiquette déborderait sur la validation
            obs = sc.observe(t)
            for name, features in FEATURES.items():
                X[name].append(features(obs))
            y.append(sc.forward_returns(t, h))
            vol.append(horizon_volatility(obs, h))
            groups.append(np.full(len(ASSETS), sc.id))
    y, vol, groups = map(np.concatenate, (y, vol, groups))
    agents = {name: Agent(name) for name in FEATURES}
    for name, agent in agents.items():
        agent.fit(np.concatenate(X[name]), y, vol, groups)
    return agents
