"""Chaîne complète : données -> agents -> calibration -> backtest -> CSV d'échange.

    python main.py                       # tous les scénarios
    python main.py --scenarios 20        # essai rapide
    python main.py --llm rabab.ollama:complete --llm-scenarios 5   # ajoute « LLM seul »
"""

import argparse
import importlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from contracts.interfaces import BENCHMARK
from djagbare.calibration import FrozenCalibrator
from inas.moteur import run
from inas.replay import strategies as PORTFOLIOS
from rabab.agents import fit_agents
from rabab.backtest import direction_labels, make_views, rebalance_dates, views_frame
from rabab.data import RegimeTable, load_market, price_table
from rabab.evaluate import backtest_summary, forecast_metrics
from rabab.llm_only import USAGE, LLMOnly


def run_all(market, views, strategies, regimes, cost_bps, jobs=1):
    """Backtest d'Inas (double veto compris), un scénario par tâche si jobs > 1."""
    if jobs <= 1:
        return run(market, BENCHMARK, views, strategies, RegimeTable(regimes), cost_bps=cost_bps)
    with ProcessPoolExecutor(jobs) as pool:
        tasks = [pool.submit(run, [sc], BENCHMARK, {k: v for k, v in views.items() if k[0] == sc.id}, strategies,
                             RegimeTable(regimes[regimes["scenario_id"] == sc.id]), cost_bps=cost_bps)
                 for sc in market]
        parts = []
        for i, task in enumerate(tasks, 1):
            parts.append(task.result())
            print(f"backtest {i}/{len(tasks)}", flush=True)
    return tuple(pd.concat(p, ignore_index=True) for p in zip(*parts))


def pipeline(market, regimes, llm=None, cost_bps=10.0, llm_scenarios=None, portfolios=PORTFOLIOS, jobs=1):
    agents = fit_agents(market, rebalance_dates)
    raw = make_views(market, agents)
    labels = direction_labels(market)
    predictions = views_frame(raw)[["scenario_id", "split", "date", "asset", "agent", "p_up"]]

    # Calibration de Djagbare (son HMM arrive par `regimes`)
    calibrate = FrozenCalibrator("platt").fit(predictions, price_table(market))

    strategies = dict(portfolios)  # Inas : Markowitz, Risk Parity, BL brut, BL calibré
    if llm is not None:
        strategies["llm_seul"] = LLMOnly(llm, llm_scenarios)
        strategies["llm_seul"].prefetch(market, rebalance_dates)

    views = {k: [calibrate(v) for v in vs] for k, vs in raw.items()}
    daily, weights, decisions = run_all(market, views, strategies, regimes, cost_bps, jobs)
    return {"predictions": predictions, "direction_labels": labels, "views_exchange": views_frame(views),
            "weights_exchange": weights, "decisions_exchange": decisions, "backtest_returns": daily}


def scenario_list(text):
    """« 20 » : les 20 premiers ; « 1,3,15 » : ces scénarios seulement."""
    ids = [int(x) for x in text.split(",")]
    return ids if "," in text else ids[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="delivery")
    ap.add_argument("--out", default="data/exchange")
    ap.add_argument("--scenarios", type=int)
    ap.add_argument("--cost-bps", type=float, default=10.0)
    ap.add_argument("--jobs", type=int, default=1, help="processus en parallèle (environ 300 Mo de RAM chacun)")
    ap.add_argument("--llm", help="paquet.module:fonction (prompt -> texte)")
    ap.add_argument("--llm-scenarios", type=scenario_list,
                    help="limite « LLM seul » aux N premiers scénarios (20) ou à une liste (1,3,15)")
    args = ap.parse_args()
    llm = None
    if args.llm:
        module, name = args.llm.split(":")
        llm = getattr(importlib.import_module(module), name)

    regime_file = Path(args.data) / "regime_probabilities.csv"
    if not regime_file.exists():
        ap.error(f"{regime_file} absent : lancez d'abord python -m djagbare.hmm")

    tables = pipeline(load_market(args.data, args.scenarios), pd.read_csv(regime_file), llm, args.cost_bps, args.llm_scenarios,
                      jobs=args.jobs)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.to_csv(out / f"{name}.csv", index=False, encoding="utf-8")

    print(forecast_metrics(tables["views_exchange"], tables["direction_labels"]).round(3).to_string())
    print("\nBacktest, validation, net de coûts")
    print(backtest_summary(tables["backtest_returns"]).round(4).to_string())
    d = tables["decisions_exchange"]
    blocked = d["justification"].str.startswith("VALIDATION_HUMAINE").groupby(d["strategy"]).mean()
    print("\nPart des décisions sans ordre (double veto) :", blocked.round(3).to_dict())
    d = d[d["strategy"] == "llm_seul"]
    if len(d):
        bad = d["justification"].str.startswith("REPLI").sum()
        print(f"\nLLM seul : {len(d)} décisions, dont {bad} réponses invalides (repli équipondéré)")
        print(f"Consommation hors cache : {USAGE}")
    print(f"\nCSV écrits dans {out}/")


if __name__ == "__main__":
    main()
