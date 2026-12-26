"""Le générateur ne doit ni lire le futur, ni livrer la vérité cachée."""

import copy
import json

import numpy as np
import pandas as pd
import pytest

from djagbare.fundamentals import FundamentalsGenerator
from djagbare.oracle import generate_oracle_data_csv
from djagbare.simulation import MultivariateGBM

T = 100


def test_fondamentaux_independants_du_futur(results):
    """Test anti-fuite : modifier les prix après T ne change aucun fondamental publié avant."""
    base, changed = results[0], copy.deepcopy(results[0])
    dates = sorted(base.prices["date"].unique())
    future = changed.prices["date"] > dates[T]
    changed.prices.loc[future, "price"] *= np.random.default_rng(0).uniform(0.5, 2, future.sum())
    changed.latent_values.iloc[T + 1:] *= 3
    a = FundamentalsGenerator().generate_fundamentals(base)
    b = FundamentalsGenerator().generate_fundamentals(changed)
    keep = a["available_at"] <= dates[T]
    assert keep.sum() == 60
    pd.testing.assert_frame_equal(a[keep], b[keep])


def test_trajectoires_causales():
    gbm = MultivariateGBM()
    r = np.random.default_rng(1).normal(0, 0.02, (252, 10))
    r2 = r.copy()
    r2[T + 1:] += 0.05
    p, v = gbm._simulate_paths(1, np.full(10, 100.0), r, ["bull"] * 252)
    p2, v2 = gbm._simulate_paths(1, np.full(10, 100.0), r2, ["bull"] * 252)
    np.testing.assert_array_equal(p[:T + 1], p2[:T + 1])
    np.testing.assert_array_equal(v, v2)
    assert not np.allclose(p[T + 1:], p2[T + 1:])


def test_schemas(folder):
    pytest.importorskip("pydantic")
    from contracts import schemas
    for name, model in [("prices", schemas.PriceRecord), ("fundamentals", schemas.FundamentalRecord),
                        ("news", schemas.NewsRecord)]:
        for row in pd.read_csv(folder / f"{name}.csv").to_dict("records"):
            model(**row)


def test_verite_cachee_non_livree():
    source = open("djagbare/deliver_to_team.py", encoding="utf-8").read()
    for hidden in ("true_regimes", "news_labels", "djagbare/oracle_data", "djagbare/scenario_metadata"):
        assert hidden not in source


def test_masi_equipondere(folder):
    p = pd.read_csv(folder / "prices.csv")
    w = p[p.scenario_id == 1].pivot(index="date", columns="asset", values="price")
    assert w["MASI"].iloc[0] == pytest.approx(100)
    expected = w.drop(columns="MASI").pct_change().mean(axis=1)
    np.testing.assert_allclose(w["MASI"].pct_change().iloc[1:], expected.iloc[1:])


def test_oracle_masque_et_coherent(results, folder, tmp_path):
    """L'oracle utilise les noms masqués et correspond aux prix publiés."""
    generate_oracle_data_csv(results[:1], str(tmp_path / "oracle.csv"))
    oracle = pd.read_csv(tmp_path / "oracle.csv")
    p = pd.read_csv(folder / "prices.csv")
    w = p[p.scenario_id == 1].pivot(index="date", columns="asset", values="price")
    got = json.loads(oracle["expected_returns"][30])
    assert set(got) == set(w.columns) - {"MASI"}
    for asset, value in got.items():
        assert value == pytest.approx(w[asset].iloc[35] / w[asset].iloc[30] - 1)
    assert set(json.loads(oracle["covariance_matrix"][30])) == set(got)
