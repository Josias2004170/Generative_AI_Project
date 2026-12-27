"""Chaque page s'affiche sans erreur sur les données locales."""

from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
pytestmark = pytest.mark.skipif(not (ROOT / "data/exchange/backtest_returns.csv").exists(),
                                reason="lancer main.py d'abord")


@pytest.mark.parametrize("name", ["page_market", "page_agents", "page_portfolio", "page_results", "page_llm"])
def test_page(name, monkeypatch):
    source = (ROOT / "app/streamlit_app.py").read_text(encoding="utf-8")
    assert "page.run()" in source
    monkeypatch.syspath_prepend(str(ROOT / "app"))
    at = AppTest.from_string(source.replace("page.run()", f"{name}()"), default_timeout=90).run()
    assert not at.exception, at.exception
    assert at.title
    at.sidebar.selectbox[0].select_index(1).run()
    assert not at.exception, at.exception
