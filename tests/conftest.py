import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from djagbare.config import SimulationConfig
from djagbare.fundamentals import generate_fundamentals_csv
from djagbare.hmm import infer_regime_probabilities
from djagbare.news import generate_news_csv
from djagbare.simulation import MultivariateGBM, generate_prices_csv


@pytest.fixture(scope="session")
def results():
    return MultivariateGBM(sim_config=SimulationConfig(n_scenarios=8)).simulate_all_scenarios()


@pytest.fixture(scope="session")
def folder(results, tmp_path_factory):
    out = tmp_path_factory.mktemp("delivery")
    generate_prices_csv(results, str(out / "prices.csv"))
    generate_fundamentals_csv(results, str(out / "fundamentals.csv"))
    generate_news_csv(results, str(out / "news.csv"))
    return out


@pytest.fixture(scope="session")
def market(folder):
    from rabab.data import load_market
    return load_market(folder)


@pytest.fixture(scope="session")
def regimes(folder):
    import pandas as pd
    return infer_regime_probabilities(pd.read_csv(folder / "prices.csv"))
