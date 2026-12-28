"""Tests sans fichier de marché ni appel réseau."""

import unittest
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
import pandas as pd
from contracts.interfaces import ASSETS, Observation, Decision, View
from inas.constructeurs import (
    construct_bl,
    construct_classical,
    construct_raw,
    DoubleVeto,
)
from inas.moteur import run
from inas.black_litterman import parameter_grid_bl


class TestInas(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.p = pd.DataFrame(
            100 * np.exp(rng.normal(0, 0.003, (27, 10)).cumsum(0)),
            index=pd.bdate_range("2027-01-04", periods=27),
            columns=ASSETS,
        )
        self.obs = self.observation(20)
        self.r = dict(p_bull=0.6, p_bear=0.3, p_crisis=0.1)
        self.v = [
            View(
                1,
                "calibration",
                self.obs.date,
                a,
                b,
                5,
                0.8,
                0.001,
                0.02,
                -0.01,
                0.02,
                0.6,
                0.6,
            )
            for a in ASSETS
            for b in ("technical", "fundamental", "sentiment")
        ]

    def observation(self, t):
        return Observation(
            1,
            "calibration",
            self.p.index[t].date(),
            self.p.iloc[: t + 1],
            pd.Series(dtype=float),
            pd.DataFrame(),
            pd.DataFrame(),
        )

    def test_constructors(self):
        for f in (construct_classical, construct_raw, construct_bl):
            d = f(self.obs, self.v, 5, self.r)
            self.assertIsInstance(d, Decision)
            self.assertEqual(d.weights.shape, (10,))
            self.assertAlmostEqual(d.weights.sum(), 1)
            self.assertTrue(((d.weights >= -1e-9) & (d.weights <= 0.3000001)).all())

    def test_invalid_views(self):
        with self.assertRaises(ValueError):
            construct_bl(self.obs, self.v[:-1], 5, self.r)

    def test_horizon(self):
        with self.assertRaises(ValueError):
            construct_raw(self.obs, self.v, 1, self.r)

    def test_fallback(self):
        with patch(
            "inas.constructeurs._risk", side_effect=[(True, "refus"), (False, "ok")]
        ):
            self.assertTrue(construct_bl(self.obs, self.v, 5, self.r).veto)

    def test_double(self):
        with patch("inas.constructeurs._risk", return_value=(True, "refus")):
            with self.assertRaises(DoubleVeto):
                construct_bl(self.obs, self.v, 5, self.r)

    def test_cash_and_hold(self):
        sc = SimpleNamespace(
            id=1,
            dates=self.p.index,
            prices=self.p,
            benchmark=self.p.iloc[:, 0],
            splits=["calibration"] * 27,
            observe=self.observation,
        )

        def blocked(*args):
            raise DoubleVeto("test")

        def hold(obs, *args):
            if obs.date != self.obs.date:
                raise DoubleVeto("test")
            return Decision(np.ones(10) / 10)

        _, w, d = run(
            [sc],
            "MASI",
            {(1, 20): [], (1, 25): []},
            {"cash": blocked, "hold": hold},
            lambda obs: self.r,
        )
        self.assertEqual((w.asset == "CASH").sum(), 2)
        self.assertTrue((d.loc[d.veto, "turnover"] == 0).all())
        self.assertTrue(np.allclose(w.groupby(["date", "strategy"]).weight.sum(), 1))

    def test_grid(self):
        self.assertEqual(len(parameter_grid_bl.drop_duplicates()), 25)
