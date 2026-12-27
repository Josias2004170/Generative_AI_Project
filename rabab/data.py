"""Chargement, contrôle et accès point-in-time aux données de Djagbare."""

from pathlib import Path

import numpy as np
import pandas as pd

from contracts.interfaces import ASSETS, BENCHMARK, Observation

COLUMNS = {
    "prices": ["scenario_id", "date", "asset", "price", "split"],
    "fundamentals": ["scenario_id", "available_at", "asset", "fair_value", "roe", "debt_ratio", "split"],
    "news": ["scenario_id", "available_at", "asset", "headline", "split"],
}


def validate(name: str, df: pd.DataFrame) -> None:
    """Refuse toute table hors contrat, y compris une colonne de vérité cachée."""
    if set(df.columns) != set(COLUMNS[name]):
        raise ValueError(f"{name}: colonnes {sorted(df.columns)}, attendu {sorted(COLUMNS[name])}")
    if df.isna().any().any():
        raise ValueError(f"{name}: valeurs manquantes")
    day = "date" if name == "prices" else "available_at"
    if df.duplicated(["scenario_id", day, "asset"]).any():
        raise ValueError(f"{name}: doublons")
    allowed = set(ASSETS) | ({BENCHMARK} if name == "prices" else set())
    if not set(df["asset"]) <= allowed:
        raise ValueError(f"{name}: actifs inconnus {set(df['asset']) - allowed}")
    if not set(df["split"]) <= {"calibration", "validation"}:
        raise ValueError(f"{name}: split invalide")
    positive = {"prices": "price", "fundamentals": "fair_value"}.get(name)
    if positive and not (df[positive] > 0).all():
        raise ValueError(f"{name}: {positive} doit être strictement positif")


class Scenario:
    """Un scénario ; observe(t) ne renvoie que l'information disponible en t."""

    def __init__(self, sid, prices, fundamentals, news):
        self.id = int(sid)
        wide = prices.pivot(index="date", columns="asset", values="price").sort_index()
        if wide.isna().any().any() or set(wide.columns) != set(ASSETS) | {BENCHMARK}:
            raise ValueError(f"scénario {sid}: séries de prix incomplètes")
        self.dates = wide.index
        self.prices = wide[ASSETS]
        self.benchmark = wide[BENCHMARK]
        self.splits = prices.drop_duplicates("date").set_index("date")["split"].reindex(wide.index).to_numpy()
        self._fund = {d: g.set_index("asset").reindex(ASSETS)[["fair_value", "roe", "debt_ratio"]]
                      for d, g in fundamentals.groupby("available_at")}
        self._fund_dates = pd.DatetimeIndex(sorted(self._fund))
        self._news = news.sort_values(["available_at", "asset"])[["available_at", "asset", "headline"]]
        self._news_dates = self._news["available_at"].to_numpy()
        self._cache = {}

    def observe(self, t: int) -> Observation:
        if t not in self._cache:
            self._cache[t] = self._observe(t)
        return self._cache[t]

    def _observe(self, t: int) -> Observation:
        day = self.dates[t]
        k = self._fund_dates.searchsorted(day, side="right") - 1
        if k < 0:
            raise ValueError(f"aucun fondamental publié au {day.date()}")
        n = np.searchsorted(self._news_dates, day.to_datetime64(), side="right")
        return Observation(
            scenario_id=self.id, split=self.splits[t], date=day.date(),
            prices=self.prices.iloc[: t + 1], benchmark=self.benchmark.iloc[: t + 1],
            fundamentals=self._fund[self._fund_dates[k]], news=self._news.iloc[:n],
        )

    def forward_returns(self, t: int, h: int) -> np.ndarray:
        """Rendement réalisé t -> t+h. Réservé à l'apprentissage et à l'évaluation."""
        p = self.prices.to_numpy()
        return p[t + h] / p[t] - 1


def price_table(market) -> pd.DataFrame:
    """Prix au format long de prices.csv, pour les modules de Djagbare."""
    parts = []
    for sc in market:
        wide = sc.prices.assign(**{BENCHMARK: sc.benchmark})
        long = wide.rename_axis(columns="asset").stack().rename("price").reset_index()
        long["split"] = long["date"].map(dict(zip(sc.dates, sc.splits)))
        parts.append(long.assign(scenario_id=sc.id))
    return pd.concat(parts, ignore_index=True)


class RegimeTable:
    """macro(observation) : probabilités filtrées du HMM, lues à la date observée."""

    def __init__(self, table: pd.DataFrame):
        p = table[["p_bull", "p_bear", "p_crisis"]]
        if not p.ge(0).all().all() or not np.allclose(p.sum(axis=1), 1):
            raise ValueError("regime_probabilities : probabilités invalides")
        if table.duplicated(["scenario_id", "date"]).any():
            raise ValueError("regime_probabilities : doublons")
        keys = zip(table["scenario_id"], pd.to_datetime(table["date"]).dt.date)
        self._rows = dict(zip(keys, p.to_dict("records")))

    def __call__(self, obs: Observation) -> dict[str, float]:
        return self._rows[obs.scenario_id, obs.date]


def load_market(folder, n_scenarios: int | None = None) -> list[Scenario]:
    folder = Path(folder)
    tables = {}
    for name in COLUMNS:
        df = pd.read_csv(folder / f"{name}.csv")
        validate(name, df)
        day = "date" if name == "prices" else "available_at"
        df[day] = pd.to_datetime(df[day], format="%Y-%m-%d")
        tables[name] = dict(tuple(df.groupby("scenario_id")))
    ids = sorted(tables["prices"])[:n_scenarios]
    return [Scenario(i, *(tables[name][i] for name in COLUMNS)) for i in ids]
