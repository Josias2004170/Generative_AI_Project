"""Run the synthetic benchmark from a local Oracle_Inas.zip."""

import argparse
from zipfile import ZipFile
from pathlib import Path
import numpy as np
import pandas as pd
from .backtesting import backtest
from .evaluation import evaluate
from .coverage import coverage


def run(path, output, count=None, with_coverage=False):
    with ZipFile(path) as z:
        prices = pd.read_csv(z.open("prices.csv"), parse_dates=["date"])
        meta = pd.read_csv(z.open("scenario_metadata.csv"), parse_dates=["date"])
        with np.load(z.open("oracle.npz"), allow_pickle=False) as data:
            oracle = {
                k: data[k] if k == "assets" else data[k][:count]
                for k in (
                    "assets",
                    "scenario_id",
                    "date",
                    "valid5",
                    "mu5_path",
                    "Sigma5_path",
                )
            }
    ids = oracle["scenario_id"]
    prices = prices[prices.scenario_id.isin(ids)]
    meta = meta[meta.scenario_id.isin(ids)].sort_values(["scenario_id", "date"])
    if (
        not np.array_equal(
            meta.date.dt.strftime("%Y-%m-%d").to_numpy(), oracle["date"].ravel()
        )
        or not meta.groupby("scenario_id").split.apply(tuple).nunique() == 1
    ):
        raise ValueError("Calendriers ou splits incompatibles")
    result = backtest(prices, meta, oracle)
    out = evaluate(*result[:4], meta)
    out.update(backtest=result[0], weights=result[1])
    if with_coverage:
        out.update(coverage(*result[1:]))
    folder = Path(output)
    folder.mkdir(parents=True, exist_ok=False)
    for key, df in out.items():
        df.to_csv(
            folder / (key + ".csv"), index=not isinstance(df.index, pd.RangeIndex)
        )
    print(out["final_comparison"].round(4))
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive")
    parser.add_argument("output")
    parser.add_argument("--count", type=int)
    parser.add_argument("--coverage", action="store_true")
    args = parser.parse_args()
    run(args.archive, args.output, args.count, args.coverage)
