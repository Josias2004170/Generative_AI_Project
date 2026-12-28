import json

import numpy as np
import pandas as pd
import pytest

from contracts.interfaces import ASSETS
from djagbare.calibration import FrozenCalibrator, _predict_calibrated
from rabab.agents import fit_agents, headline_score
from rabab.backtest import direction_labels, make_views, rebalance_dates, views_frame
from rabab.data import load_market, price_table, validate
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
        np.testing.assert_array_equal(agents[name].model_[1].w, other[name].model_[1].w)
        assert agents[name].half_width_ == other[name].half_width_


def test_etiquettes_purgees(market):
    labels = direction_labels(market[:1])
    dates = [d.date() for d in market[0].dates]
    pos = labels.loc[labels["split"] == "calibration", "date"].map(dates.index)
    assert pos.max() + 5 <= 175


def test_vues_et_calibration(market, agents):
    raw = make_views(market, agents)
    df = views_frame(raw)
    assert df["p_up"].between(0, 1).all() and (df["sigma"] > 0).all()
    assert ((df["q_low"] < df["q"]) & (df["q"] < df["q_high"])).all()

    # La calibration est gelée : changer les prix de validation ne la modifie pas
    prices = price_table(market)
    changed = prices.copy()
    val = changed["split"] == "validation"
    changed.loc[val, "price"] *= np.random.default_rng(0).uniform(0.5, 2, val.sum())
    view = raw[market[0].id, 200][0]
    a = FrozenCalibrator().fit(df, prices)(view)
    b = FrozenCalibrator().fit(df, changed)(view)
    assert a == b and 0 < a.p_up_cal < 1 and a.confidence >= 0.5

    # Les formules directes donnent les valeurs de scikit-learn
    for method in ("platt", "isotonic"):
        frozen = FrozenCalibrator(method).fit(df, prices)
        for v in raw[market[0].id, 200]:
            expected = _predict_calibrated(method, frozen.models[v.agent], np.array([v.p_up]))[0]
            assert frozen(v).p_up_cal == pytest.approx(expected, abs=1e-6)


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
    w, why = parse_response(good.replace("0.1", "0.2"))
    assert w.sum() == pytest.approx(1) and "normalisée" in why
    for bad in ["désolé", '{"weights": {"Actif_01": 1}}', good.replace("0.1", "-0.1"), good.replace("0.1", "NaN")]:
        llm = LLMOnly(lambda _: bad)
        d = llm(obs, [], 5, {})
        assert llm.failures == 1 and d.justification.startswith("REPLI")


@pytest.fixture
def serveur(monkeypatch, tmp_path):
    """Faux serveur HTTP local : renvoie les réponses de `replies`, note les requêtes."""
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer
    from types import SimpleNamespace
    from rabab import llm_only
    state = SimpleNamespace(seen=[], replies=[])

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            state.seen.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            body = json.dumps(state.replies.pop(0)).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    state.url = f"http://127.0.0.1:{server.server_port}"
    monkeypatch.setattr(llm_only, "CACHE", tmp_path)
    yield state
    server.shutdown()
    server.server_close()


def test_client_ollama(serveur, monkeypatch):
    from rabab import ollama
    monkeypatch.setenv("OLLAMA_URL", serveur.url)
    serveur.replies = [{"message": {"content": "réponse"}}]
    assert ollama.complete("a") == ollama.complete("a") == "réponse"  # 2e fois : cache
    assert len(serveur.seen) == 1 and serveur.seen[0]["options"]["temperature"] == 0
    monkeypatch.setenv("OLLAMA_URL", "http://127.0.0.1:9")
    with pytest.raises(RuntimeError, match="injoignable"):
        ollama.complete("b")


def test_appels_paralleles_et_panne(market):
    seen = []

    def fake(prompt):
        seen.append(prompt)
        return json.dumps({"weights": {a: 0.1 for a in ASSETS}, "justification": ""})

    fake.workers = 4
    chosen = LLMOnly(fake, max_scenarios=[2])
    assert [chosen.accepts(sc, 175) for sc in market[:3]] == [False, True, False]
    llm = LLMOnly(fake, max_scenarios=1)
    llm.prefetch(market, rebalance_dates)
    assert len(seen) == 16
    llm(market[0].observe(175), [], 5, {})
    assert len(seen) == 16  # déjà prêt

    def panne(prompt):
        raise RuntimeError("API indisponible")

    with pytest.raises(RuntimeError, match="indisponible"):
        LLMOnly(panne, 1).prefetch(market, rebalance_dates)
