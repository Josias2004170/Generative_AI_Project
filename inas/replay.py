"""Rejouer les vues fournies, sans réentraîner les agents."""

from pathlib import Path
import argparse
import pandas as pd
from contracts.interfaces import View, BENCHMARK
from rabab.data import load_market, RegimeTable
from rabab.doubles import equal_weight
from .constructeurs import (
    construct_classical,
    construct_raw,
    construct_bl,
    construct_parity,
)
from .moteur import run, rebalance_dates

strategies = {
    "equal_weight": equal_weight,
    "Markowitz": construct_classical,
    "Risk Parity": construct_parity,
    "BL brut": construct_raw,
    "BL calibré": construct_bl,
}


def replay(root, n):
    market = list(load_market(str(root / "delivery"), n))
    macro = RegimeTable(pd.read_csv(root / "delivery/regime_probabilities.csv"))
    df = pd.read_csv(root / "data/exchange/views_exchange.csv", parse_dates=["date"])
    df["date"] = df.date.dt.date
    df = df[df.scenario_id.isin([sc.id for sc in market])]
    blocks = {
        (i, d): [View(**row) for row in g.to_dict("records")]
        for (i, d), g in df.groupby(["scenario_id", "date"])
    }
    views = {
        (sc.id, t): blocks[sc.id, sc.dates[t].date()]
        for sc in market
        for t in rebalance_dates(sc)
    }
    return run(market, BENCHMARK, views, strategies, macro)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--scenarios", type=int, default=1)
    parser.add_argument("--out", type=Path, default=Path("essai_inas"))
    a = parser.parse_args()
    if a.out.exists():
        parser.error("Choisir un nouveau dossier")
    daily, weights, decisions = replay(a.root, a.scenarios)
    decisions["status"] = "VALIDE"
    decisions.loc[decisions.veto, "status"] = "REPLI_GMV"
    blocked = decisions.justification.str.startswith("VALIDATION_HUMAINE")
    decisions.loc[blocked, "status"] = "VALIDATION_HUMAINE"
    assert (decisions.loc[blocked, "turnover"] == 0).all()
    assert (
        weights.groupby(["scenario_id", "date", "strategy"]).weight.sum().sub(1).abs()
        < 1e-6
    ).all()
    a.out.mkdir(parents=True)
    for name, frame in [
        ("daily", daily),
        ("positions", weights),
        ("decisions", decisions),
    ]:
        frame.to_csv(a.out / (name + ".csv"), index=False)
    print(pd.crosstab(decisions.strategy, decisions.status))
