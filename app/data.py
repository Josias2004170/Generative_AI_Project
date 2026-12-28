"""Lecture des CSV produits par main.py. Aucun calcul de modèle, aucune écriture."""

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rabab.evaluate import backtest_summary, forecast_metrics  # noqa: E402

EXCHANGE = ROOT / "data" / "exchange"
LLM_TRIAL = ROOT / "data" / "exchange_llm_essai"  # essai séparé de « LLM seul »
DELIVERY = ROOT / "delivery"
REQUIRED = [DELIVERY / f"{n}.csv" for n in ("prices", "fundamentals", "news", "regime_probabilities")] + [
    EXCHANGE / f"{n}.csv" for n in ("views_exchange", "weights_exchange", "decisions_exchange",
                                    "backtest_returns", "direction_labels")]
CATEGORIES = {"asset", "agent", "strategy", "split"}


def missing_files() -> list[str]:
    return [str(p.relative_to(ROOT)) for p in REQUIRED if not p.exists()]


@st.cache_data(show_spinner="Lecture des données…", max_entries=20)
def _read(path: str, modified: float) -> pd.DataFrame:
    """`modified` fait partie de la clé : un CSV régénéré est relu."""
    df = pd.read_csv(path)
    for c in df.columns:
        if c in CATEGORIES:
            df[c] = df[c].astype("category")
        elif c in ("date", "available_at"):
            df[c] = pd.to_datetime(df[c])
    return df


def read(path: Path) -> pd.DataFrame:
    return _read(str(path), path.stat().st_mtime)


def delivery(name: str, scenario: int) -> pd.DataFrame:
    df = read(DELIVERY / f"{name}.csv")
    return df[df["scenario_id"] == scenario]


def exchange(name: str) -> pd.DataFrame:
    """Table du backtest, complétée par l'essai LLM s'il n'y figure pas déjà."""
    df, trial = read(EXCHANGE / f"{name}.csv"), LLM_TRIAL / f"{name}.csv"
    if "strategy" in df and "llm_seul" not in set(df["strategy"].cat.categories) and trial.exists():
        extra = read(trial)
        df = pd.concat([df.astype({"strategy": str}),
                        extra[extra["strategy"] == "llm_seul"].astype({"strategy": str})])
    return df


def _stamp() -> tuple:
    files = [EXCHANGE / "backtest_returns.csv", EXCHANGE / "views_exchange.csv", LLM_TRIAL / "backtest_returns.csv"]
    return tuple(p.stat().st_mtime if p.exists() else 0 for p in files)


@st.cache_data(show_spinner="Calcul du résumé…", max_entries=2)
def _summary(stamp, common) -> pd.DataFrame:
    b = exchange("backtest_returns").astype({"strategy": str, "split": str})
    llm = b["strategy"] == "llm_seul"
    # Les moyennes ne se comparent que sur les mêmes scénarios
    b = b[b["scenario_id"].isin(b.loc[llm, "scenario_id"].unique())] if common else b[~llm]
    return backtest_summary(b) if len(b) else pd.DataFrame()


@st.cache_data(show_spinner="Évaluation des agents…", max_entries=2)
def _forecasts(stamp) -> pd.DataFrame:
    keep = lambda n: read(EXCHANGE / f"{n}.csv").astype({"split": str, "asset": str})  # noqa: E731
    out = forecast_metrics(keep("views_exchange").astype({"agent": str}), keep("direction_labels"))
    return out.loc["validation"]


def summary(common: bool = False) -> pd.DataFrame:
    """`common` : toutes les stratégies sur les scénarios du LLM. Sinon tous les scénarios, sans le LLM."""
    return _summary(_stamp(), common)


def risk_limits() -> dict:
    """Seuils réellement utilisés par le contrôle du risque."""
    from inas.risk_agent import risk_limits_bl
    return risk_limits_bl


def llm_scenarios() -> list[int]:
    d = exchange("decisions_exchange")
    return sorted(d.loc[d["strategy"].astype(str) == "llm_seul", "scenario_id"].unique().tolist())


def forecasts() -> pd.DataFrame:
    return _forecasts(_stamp())
