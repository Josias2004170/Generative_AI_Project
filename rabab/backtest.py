"""Backtest : décision à la clôture de t, rendements encaissés à partir de t+1."""

import numpy as np
import pandas as pd

from contracts.interfaces import ASSETS, HORIZON, REBALANCE_EVERY, Decision
from .agents import WARMUP


def rebalance_dates(scenario) -> range:
    """Positions des séances de décision ; il faut au moins une séance ensuite."""
    return range(WARMUP, len(scenario.dates) - 1, REBALANCE_EVERY)


def make_views(market, agents) -> dict:
    """{(scenario_id, t): [View, ...]} pour toutes les dates de décision."""
    return {(sc.id, t): [v for a in agents.values() for v in a.predict(sc.observe(t))]
            for sc in market for t in rebalance_dates(sc)}


def views_frame(views: dict) -> pd.DataFrame:
    return pd.DataFrame([vars(v) for group in views.values() for v in group])


def direction_labels(market, h: int = HORIZON) -> pd.DataFrame:
    """Étiquettes réalisées. Exclut celles qui chevauchent les deux splits."""
    rows = []
    for sc in market:
        for t in rebalance_dates(sc):
            if t + h >= len(sc.dates) or sc.splits[t] != sc.splits[t + h]:
                continue
            for a, r in zip(ASSETS, sc.forward_returns(t, h)):
                rows.append((sc.id, sc.splits[t], sc.dates[t].date(), a, "up" if r > 0 else "down", r))
    return pd.DataFrame(rows, columns=["scenario_id", "split", "date", "asset", "direction", "realized_return"])


def check_decision(d: Decision) -> np.ndarray:
    w = np.asarray(d.weights, dtype=float)
    if w.shape != (len(ASSETS),) or not np.isfinite(w).all() or (w < -1e-9).any() or abs(w.sum() - 1) > 1e-6:
        raise ValueError(f"poids hors contrat (long-only, somme 1) : {w}")
    return w


def run(market, benchmark, views, strategies, macro, h=HORIZON, cost_bps=10.0):
    """Renvoie (rendements quotidiens, poids, décisions).

    turnover = somme |poids cible - poids dérivé|, achats et ventes comptés ;
    coût = turnover * cost_bps, prélevé sur la première séance suivant la décision.
    `benchmark` est le nom donné au MASI dans les résultats (sans coût).
    """
    daily, weights, decisions = [], [], []
    for sc in market:
        prices, masi = sc.prices.to_numpy(), sc.benchmark.to_numpy()
        steps = list(rebalance_dates(sc))
        obs_macro = {t: (o := sc.observe(t), macro(o)) for t in steps}
        for name, construct in strategies.items():
            held = np.zeros(len(ASSETS))
            for t, end in zip(steps, steps[1:] + [len(sc.dates) - 1]):
                accepts = getattr(construct, "accepts", None)
                if accepts and not accepts(sc, t):
                    continue
                obs, regime = obs_macro[t]
                d = construct(obs, views[sc.id, t], h, regime)
                w = check_decision(d)
                turnover = float(np.abs(w - held).sum())
                key = (sc.id, obs.split, obs.date, name)
                decisions.append((*key, turnover, d.veto, d.justification))
                weights += [(*key, a, x) for a, x in zip(ASSETS, w)]
                held = w
                for s in range(t + 1, end + 1):
                    r = prices[s] / prices[s - 1] - 1
                    gross = float(held @ r)
                    cost = turnover * cost_bps / 1e4 if s == t + 1 else 0.0
                    daily.append((sc.id, sc.splits[s], sc.dates[s].date(), name, gross, (1 - cost) * (1 + gross) - 1))
                    held = held * (1 + r) / (1 + gross)
        for s in range(steps[0] + 1, len(sc.dates)):
            r = masi[s] / masi[s - 1] - 1
            daily.append((sc.id, sc.splits[s], sc.dates[s].date(), benchmark, r, r))
    key = ["scenario_id", "split", "date", "strategy"]
    return (pd.DataFrame(daily, columns=key + ["gross_return", "net_return"]),
            pd.DataFrame(weights, columns=key + ["asset", "weight"]),
            pd.DataFrame(decisions, columns=key + ["turnover", "veto", "justification"]))
