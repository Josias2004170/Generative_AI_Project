from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from contracts.interfaces import ASSETS, Decision
from rabab.backtest import check_decision, rebalance_dates, run


def toy(returns):
    """Marché jouet : rendements quotidiens imposés (séances x actifs)."""
    prices = pd.DataFrame(100 * np.cumprod(1 + returns, axis=0), columns=ASSETS,
                          index=pd.bdate_range("2027-01-04", periods=len(returns)))
    return SimpleNamespace(
        id=1, dates=prices.index, prices=prices, benchmark=prices.mean(axis=1),
        splits=np.array(["validation"] * len(prices)),
        observe=lambda t: SimpleNamespace(split="validation", date=prices.index[t].date(), t=t))


def go(sc, strategy, cost):
    views = {(1, t): [] for t in rebalance_dates(sc)}
    return run([sc], "MASI", views, {"s": strategy}, lambda o: {}, cost_bps=cost)


def test_decision_appliquee_le_lendemain():
    """Un saut le jour même de la décision ne doit jamais être encaissé."""
    r = np.zeros((31, 10))
    r[20, 0] = 0.50   # jour de décision
    r[21, 0] = 0.10   # lendemain
    d = go(toy(r), lambda *_: Decision(np.eye(10)[0]), 0)[0]
    s = d[d.strategy == "s"]
    assert len(s) == 10
    assert (1 + s.net_return).prod() - 1 == pytest.approx(0.10)


def test_couts_et_rotation():
    r = np.zeros((31, 10))
    r[21:26, 0] = 0.10
    daily, _, dec = go(toy(r), lambda *_: Decision(np.full(10, 0.1)), 10)
    g = 1.1 ** 5
    drifted = np.array([0.1 * g] + [0.1] * 9) / (0.1 * g + 0.9)
    assert dec["turnover"].tolist() == pytest.approx([1.0, np.abs(drifted - 0.1).sum()])
    s = daily[daily.strategy == "s"]
    assert (1 + s.gross_return).prod() == pytest.approx(0.1 * g + 0.9)
    expected = (0.1 * g + 0.9) * (1 - 0.001) * (1 - 0.001 * dec["turnover"][1])
    assert (1 + s.net_return).prod() == pytest.approx(expected)


@pytest.mark.parametrize("w", [np.full(10, 0.2), np.r_[-0.1, 0.2, np.full(8, 0.1125)], np.full(9, 1 / 9),
                               np.full(10, np.nan)])
def test_poids_hors_contrat_refuses(w):
    with pytest.raises(ValueError):
        check_decision(Decision(w))


def test_chaine_complete(market, regimes):
    from main import pipeline
    out = pipeline(market[:6], regimes, jobs=3)
    w = out["weights_exchange"]
    np.testing.assert_allclose(w.groupby(["scenario_id", "date", "strategy"])["weight"].sum(), 1)
    assert "MASI" not in set(w["asset"])
    assert not out["views_exchange"].isna().any().any()
    assert set(w["strategy"]) == {"equal_weight", "Markowitz", "Risk Parity", "BL brut", "BL calibré"}
    assert w["weight"].ge(-1e-9).all() and w.loc[w["asset"] != "CASH", "weight"].lt(1).all()


def test_parallele_identique(market, regimes):
    from main import pipeline
    from inas.replay import strategies
    few = {k: strategies[k] for k in ("equal_weight",)}
    a, b = (pipeline(market[:6], regimes, portfolios=few, jobs=j) for j in (1, 2))
    for name in a:
        pd.testing.assert_frame_equal(a[name], b[name])


def test_llm_limite_a_la_validation(market, regimes):
    import json
    from main import pipeline
    calls = []

    def fake(prompt):
        calls.append(prompt)
        return json.dumps({"weights": {a: 0.1 for a in ASSETS}, "justification": "x"})

    from rabab.doubles import equal_weight
    out = pipeline(market[:6], regimes, fake, llm_scenarios=2, portfolios={"equal_weight": equal_weight})
    assert len(calls) == 2 * 16
    d = out["backtest_returns"]
    llm = d[d["strategy"] == "llm_seul"]
    assert set(llm["scenario_id"]) == {1, 2} and set(llm["split"]) == {"validation"}
    assert (llm.groupby("scenario_id").size() == 76).all()
    # mêmes poids que l'équipondéré : mêmes rendements bruts
    ref = d[(d["strategy"] == "equal_weight") & (d["split"] == "validation") & d["scenario_id"].isin([1, 2])]
    np.testing.assert_allclose(llm["gross_return"], ref["gross_return"], atol=1e-3)


def test_hmm_branche_et_utile(market, regimes, results):
    """Le HMM couvre chaque décision et reconnaît les régimes bien mieux que le hasard."""
    from rabab.data import RegimeTable
    macro = RegimeTable(regimes)
    for t in rebalance_dates(market[0]):
        assert sum(macro(market[0].observe(t)).values()) == pytest.approx(1)
    truth = pd.concat([r.true_regimes for r in results])
    truth["date"] = pd.to_datetime(truth["date"])
    m = regimes.assign(date=pd.to_datetime(regimes["date"])).merge(truth, on=["scenario_id", "date"])
    found = m[["p_bull", "p_bear", "p_crisis"]].idxmax(axis=1).str.removeprefix("p_")
    assert (found == m["regime"]).mean() > 0.7
