"""Chaîne complète : données -> agents -> calibration -> backtest -> CSV d'échange.

    python main.py                       # tous les scénarios
    python main.py --scenarios 20        # essai rapide
    python main.py --llm rabab.ollama:complete --llm-scenarios 5   # ajoute « LLM seul »
"""

import argparse
import importlib
from pathlib import Path

import pandas as pd

from contracts.interfaces import BENCHMARK
from djagbare.calibration import FrozenCalibrator
from rabab import doubles
from rabab.agents import fit_agents
from rabab.backtest import direction_labels, make_views, rebalance_dates, run, views_frame
from rabab.data import RegimeTable, load_market, price_table
from rabab.evaluate import backtest_summary, forecast_metrics
from rabab.llm_only import USAGE, LLMOnly


def pipeline(market, regimes, llm=None, cost_bps=10.0, llm_scenarios=None):
    agents = fit_agents(market, rebalance_dates)
    raw = make_views(market, agents)
    labels = direction_labels(market)
    predictions = views_frame(raw)[["scenario_id", "split", "date", "asset", "agent", "p_up"]]

    # Modules de Djagbare
    calibrate = FrozenCalibrator("platt").fit(predictions, price_table(market))
    macro = RegimeTable(regimes)

    # --- Point d'intégration restant : remplacer les doubles par les modules d'Inas ---
    strategies = {
        "equal_weight": doubles.equal_weight,
        "classique_double": doubles.inverse_volatility,          # Inas
        "agents_double": doubles.views_tilt,                     # Inas (Black-Litterman)
    }
    if llm is not None:
        strategies["llm_seul"] = LLMOnly(llm, llm_scenarios)
        strategies["llm_seul"].prefetch(market, rebalance_dates)

    views = {k: [calibrate(v) for v in vs] for k, vs in raw.items()}
    daily, weights, decisions = run(market, BENCHMARK, views, strategies, macro, cost_bps=cost_bps)
    return {"predictions": predictions, "direction_labels": labels, "views_exchange": views_frame(views),
            "weights_exchange": weights, "decisions_exchange": decisions, "backtest_returns": daily}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="delivery")
    ap.add_argument("--out", default="data/exchange")
    ap.add_argument("--scenarios", type=int)
    ap.add_argument("--cost-bps", type=float, default=10.0)
    ap.add_argument("--llm", help="paquet.module:fonction (prompt -> texte)")
    ap.add_argument("--llm-scenarios", type=int, help="limite « LLM seul » aux N premiers scénarios")
    args = ap.parse_args()
    llm = None
    if args.llm:
        module, name = args.llm.split(":")
        llm = getattr(importlib.import_module(module), name)

    regime_file = Path(args.data) / "regime_probabilities.csv"
    if not regime_file.exists():
        ap.error(f"{regime_file} absent : lancez d'abord python -m djagbare.hmm")

    tables = pipeline(load_market(args.data, args.scenarios), pd.read_csv(regime_file), llm, args.cost_bps, args.llm_scenarios)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.to_csv(out / f"{name}.csv", index=False, encoding="utf-8")

    print(forecast_metrics(tables["views_exchange"], tables["direction_labels"]).round(3).to_string())
    print("\nBacktest, validation, net de coûts (portefeuilles provisoires, pas ceux d'Inas)")
    print(backtest_summary(tables["backtest_returns"]).round(4).to_string())
    d = tables["decisions_exchange"]
    d = d[d["strategy"] == "llm_seul"]
    if len(d):
        bad = d["justification"].str.startswith("REPLI").sum()
        print(f"\nLLM seul : {len(d)} décisions, dont {bad} réponses invalides (repli équipondéré)")
        print(f"Consommation hors cache : {USAGE}")
    print(f"\nCSV écrits dans {out}/")


if __name__ == "__main__":
    main()
