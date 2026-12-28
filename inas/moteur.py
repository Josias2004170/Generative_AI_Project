"""Adaptation isolée de rabab/backtest.py pour les doubles vetos."""

from rabab.backtest import rebalance_dates, check_decision
from contracts.interfaces import HORIZON, ASSETS
import numpy as np
import pandas as pd
from .constructeurs import DoubleVeto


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
                try:
                    d = construct(obs, views[sc.id, t], h, regime)
                    w = check_decision(d)
                    veto, reason = d.veto, d.justification
                except DoubleVeto as error:
                    # Simulation sans transaction. Avant le premier achat, capital hors marché.
                    w = held.copy()
                    veto = True
                    reason = "VALIDATION_HUMAINE | AUCUN ORDRE | " + str(error)
                turnover = float(np.abs(w - held).sum())
                key = (sc.id, obs.split, obs.date, name)
                decisions.append((*key, turnover, veto, reason))
                weights += [(*key, a, x) for a, x in zip(ASSETS, w)]
                if not w.any():
                    weights.append((*key, "CASH", 1.0))
                held = w
                for s in range(t + 1, end + 1):
                    r = prices[s] / prices[s - 1] - 1
                    gross = float(held @ r)
                    cost = turnover * cost_bps / 1e4 if s == t + 1 else 0.0
                    daily.append(
                        (
                            sc.id,
                            sc.splits[s],
                            sc.dates[s].date(),
                            name,
                            gross,
                            (1 - cost) * (1 + gross) - 1,
                        )
                    )
                    held = held * (1 + r) / (1 + gross)
        for s in range(steps[0] + 1, len(sc.dates)):
            r = masi[s] / masi[s - 1] - 1
            daily.append((sc.id, sc.splits[s], sc.dates[s].date(), benchmark, r, r))
    key = ["scenario_id", "split", "date", "strategy"]
    return (
        pd.DataFrame(daily, columns=key + ["gross_return", "net_return"]),
        pd.DataFrame(weights, columns=key + ["asset", "weight"]),
        pd.DataFrame(decisions, columns=key + ["turnover", "veto", "justification"]),
    )
