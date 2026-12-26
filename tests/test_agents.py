import json

import numpy as np
import pandas as pd
import pytest

from contracts.interfaces import ASSETS
from rabab.agents import fit_agents, headline_score
from rabab.backtest import direction_labels, make_views, rebalance_dates, views_frame
from rabab.data import load_market, validate
from rabab.doubles import PlattDouble
from rabab.llm_only import LLMOnly, build_prompt, parse_response


@pytest.fixture(scope="module")
def agents(market):
    return fit_agents(market, rebalance_dates)


def test_observation_sans_futur(market):
    sc = market[0]
    obs = sc.observe(37)
    day = sc.dates[37]
    assert obs.prices.index.max() == obs.benchmark.index.max() == day
    assert obs.news["available_at"].max() <= day


def test_previsions_insensibles_au_futur(folder, market, agents, tmp_path):
    """Tout modifier après t ne change pas les vues émises en t."""
    t = 60
    day = str(market[0].dates[t].date())
    for name, col, value in [("prices", "price", None), ("fundamentals", "fair_value", None),
                             ("news", "headline", "Panique sur le marché")]:
        df = pd.read_csv(folder / f"{name}.csv")
        future = df["date" if name == "prices" else "available_at"] > day
        df.loc[future, col] = value if value else df.loc[future, col] * 3
        df.to_csv(tmp_path / f"{name}.csv", index=False)
    altered = load_market(tmp_path)
    for a in agents.values():
        assert a.predict(market[0].observe(t)) == a.predict(altered[0].observe(t))


def test_apprentissage_ignore_la_validation(folder, agents, tmp_path):
    for name, col in [("prices", "price"), ("fundamentals", "fair_value")]:
        df = pd.read_csv(folder / f"{name}.csv")
        df.loc[df["split"] == "validation", col] *= 2
        df.to_csv(tmp_path / f"{name}.csv", index=False)
    pd.read_csv(folder / "news.csv").to_csv(tmp_path / "news.csv", index=False)
    other = fit_agents(load_market(tmp_path), rebalance_dates)
    for name in agents:
        np.testing.assert_array_equal(agents[name].model_[1][-1].coef_, other[name].model_[1][-1].coef_)
        assert agents[name].half_width_ == other[name].half_width_


def test_etiquettes_purgees(market):
    labels = direction_labels(market[:1])
    dates = [d.date() for d in market[0].dates]
    pos = labels.loc[labels["split"] == "calibration", "date"].map(dates.index)
    assert pos.max() + 5 <= 175


def test_vues_et_calibration(market, agents):
    raw = make_views(market, agents)
    df, labels = views_frame(raw), direction_labels(market)
    assert df["p_up"].between(0, 1).all() and (df["sigma"] > 0).all()
    assert ((df["q_low"] < df["q"]) & (df["q"] < df["q_high"])).all()
    flipped = labels.copy()
    val = flipped["split"] == "validation"
    flipped.loc[val, "direction"] = "up"
    assert PlattDouble().fit(df, labels).coef_ == PlattDouble().fit(df, flipped).coef_


def test_colonne_de_verite_refusee(folder):
    df = pd.read_csv(folder / "prices.csv").assign(regime="bull")
    with pytest.raises(ValueError, match="colonnes"):
        validate("prices", df)


def test_lexique():
    assert headline_score("Panique sur le marché : Actif_01 chute") == -2
    assert headline_score("Actif_01 surperforme les attentes") == 1
    assert headline_score("Actif_01 sous-performe les prévisions") == -1
    assert headline_score("Actif_01 à la croisée des chemins") == 0


def test_llm_seul(market):
    obs = market[0].observe(40)
    prompt = build_prompt(obs)
    assert "2027" not in prompt and "BANK" not in prompt and all(a in prompt for a in ASSETS)
    good = json.dumps({"weights": {a: 0.1 for a in ASSETS}, "justification": "ok"})
    w, why = parse_response(f"```json\n{good}\n```")
    assert w.sum() == pytest.approx(1) and why == "ok"
    for bad in ["désolé", '{"weights": {"Actif_01": 1}}', good.replace("0.1", "-0.1"), good.replace("0.1", "NaN")]:
        llm = LLMOnly(lambda _: bad)
        d = llm(obs, [], 5, {})
        assert llm.failures == 1 and d.justification.startswith("REPLI")
