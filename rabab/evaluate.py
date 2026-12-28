"""Contrôles statistiques des prévisions et résumé du backtest."""

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score


def forecast_metrics(views: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    df = views.merge(labels, on=["scenario_id", "split", "date", "asset"], validate="many_to_one")
    rows = []
    for (split, agent), g in df.groupby(["split", "agent"]):
        up, r = g["direction"] == "up", g["realized_return"]
        rows.append({
            "split": split, "agent": agent, "n": len(g),
            "auc": roc_auc_score(up, g["p_up"]),
            "brier": brier_score_loss(up, g["p_up_cal"]),
            "brier_naif": float(up.mean() * (1 - up.mean())),
            "corr_q": g["q"].corr(r),
            "couverture_90": r.between(g["q_low"], g["q_high"]).mean(),
        })
    return pd.DataFrame(rows).set_index(["split", "agent"])


def backtest_summary(daily: pd.DataFrame, reference="equal_weight", split="validation") -> pd.DataFrame:
    """Moyennes sur les scénarios de chaque stratégie. Sharpe annualisé, taux sans risque nul.
    t_stat : écart apparié à la référence, par scénario."""
    d = daily[daily["split"] == split].sort_values("date")
    stats = {}
    for (name, sid), g in d.groupby(["strategy", "scenario_id"]):
        r = g["net_return"].to_numpy()
        wealth = np.concatenate([[1.0], np.cumprod(1 + r)])
        vol = r.std(ddof=1) * np.sqrt(252)
        stats[name, sid] = (wealth[-1] - 1, vol, r.mean() * 252 / vol if vol else np.nan,
                            (wealth / np.maximum.accumulate(wealth) - 1).min())
    s = pd.DataFrame(stats, index=["rendement", "volatilite_an", "sharpe", "drawdown_max"]).T
    out = s.groupby(level=0).mean()
    out.insert(0, "scenarios", s.groupby(level=0).size())
    ret = s["rendement"].unstack(0)
    diff = ret.sub(ret[reference], axis=0)
    out["ecart_reference"] = diff.mean()
    out["part_gagnee"] = (diff > 0).sum() / diff.count()  # scénarios où la stratégie bat la référence
    out["t_stat"] = diff.mean() / (diff.std(ddof=1) / np.sqrt(diff.count())).replace(0, np.nan)
    return out
