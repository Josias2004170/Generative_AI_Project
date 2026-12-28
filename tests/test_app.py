"""Chaque page s'affiche sans erreur sur les données locales."""

from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
pytestmark = pytest.mark.skipif(not (ROOT / "data/exchange/backtest_returns.csv").exists(),
                                reason="lancer main.py d'abord")


@pytest.mark.parametrize("name, title", [("page_simple", "Simulateur"), ("page_home", "Le projet"),
                                         ("page_market", "Marché"), ("page_agents", "Agents"),
                                         ("page_portfolio", "Portefeuille"), ("page_results", "Résultats"), ("page_llm", "LLM seul")])
def test_page(name, title, monkeypatch):
    source = (ROOT / "app/streamlit_app.py").read_text(encoding="utf-8")
    assert "page.run()" in source and "current = page.title" in source
    source = source.replace("current = page.title", f"current = {title!r}")
    monkeypatch.syspath_prepend(str(ROOT / "app"))
    at = AppTest.from_string(source.replace("page.run()", f"{name}()"), default_timeout=90).run()
    assert not at.exception, at.exception
    assert at.title
    if name == "page_simple":
        at.main.selectbox[0].set_value(2).run()
        at.main.toggle[0].set_value(True).run()
        assert not at.exception, at.exception
        assert len(at.metric) == 2
    elif name != "page_home":
        at.sidebar.selectbox[0].select_index(1).run()
        assert not at.exception, at.exception
