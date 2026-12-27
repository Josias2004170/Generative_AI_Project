"""Adaptateurs de la branche rabab-agents-backtest. Rendements en décimales."""

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf
from scipy.stats import norm
from contracts.interfaces import ASSETS, Decision
from .portfolio_optimizer import gmv_syn, markowitz_syn, risk_parity_syn
from .black_litterman import (
    DELTA_BL,
    TAU_BL,
    compute_equilibrium_returns,
    build_bl_matrices,
    black_litterman_posterior,
)
from .risk_agent import forecast_garch_var, risk_veto_bl, risk_limits_bl


class DoubleVeto(RuntimeError):
    """Aucun ordre autorisé. À intercepter AVANT de traiter les poids."""


def _risk(w, r, cov, mu):
    vol = float(np.sqrt(w @ cov @ w))
    forecast = None
    if len(r) >= 60:
        try:
            forecast = forecast_garch_var(
                r @ w, 5, 0.95, 50000, np.random.default_rng(42)
            )
            if not np.isfinite([forecast["VaR"], forecast["CVaR"]]).all():
                forecast = None
        except (ValueError, np.linalg.LinAlgError, FloatingPointError):
            forecast = None
    if forecast is None:
        z = norm.ppf(0.95)
        var, cvar = z * vol - w @ mu, norm.pdf(z) * vol / 0.05 - w @ mu
        method = "Normale" if len(r) < 60 else "Normale après échec GARCH"
    else:
        var, cvar = forecast["VaR"], forecast["CVaR"]
        method = "GARCH-t"
    control = risk_veto_bl(w, var, cvar, vol, risk_limits_bl)
    return (
        control["veto"],
        f"{method} VaR {var:.2%}, CVaR {cvar:.2%}, vol {vol:.2%} | "
        + control["justification"],
    )


def _build(obs, views, h, regime, model, tau=TAU_BL, delta=DELTA_BL):
    p = obs.prices.loc[:, ASSETS]
    if (
        h != 5
        or len(p) < 21
        or not p.index.is_monotonic_increasing
        or not p.index.is_unique
        or pd.Timestamp(p.index[-1]).date() != obs.date
        or not np.isfinite(p.values).all()
        or (p.values <= 0).any()
    ):
        raise ValueError("Prix ou horizon invalides")
    probs = np.array([regime[k] for k in ("p_bull", "p_bear", "p_crisis")])
    if not np.isclose(probs.sum(), 1) or (probs < 0).any() or (probs > 1).any():
        raise ValueError("Probabilités HMM invalides")
    r = p.pct_change().iloc[1:].to_numpy()
    x = r[-60:]
    cov = h * (
        LedoitWolf().fit(x).covariance_ if len(r) < 60 else np.cov(x, rowvar=False)
    )
    mu = h * x.mean(axis=0)
    if model == "Markowitz":
        w = markowitz_syn(mu, cov, 5)
    elif model == "Risk Parity":
        w = risk_parity_syn(cov)
    else:
        expected = {
            (a, b) for a in ASSETS for b in ("technical", "fundamental", "sentiment")
        }
        if (
            len(views) != 30
            or {(v.asset, v.agent) for v in views} != expected
            or any(
                (v.scenario_id, v.split, pd.Timestamp(v.date).date(), v.horizon)
                != (obs.scenario_id, obs.split, obs.date, h)
                for v in views
            )
        ):
            raise ValueError("Vues incomplètes ou décalées")
        df = pd.DataFrame([vars(v) for v in views])
        prob = df["p_up_cal" if model == "BL calibré" else "p_up"]
        if not prob.between(0, 1).all():
            raise ValueError("Probabilités invalides")
        df["confidence"] = np.maximum(prob, 1 - prob)
        pi = compute_equilibrium_returns(cov, np.ones(10) / 10, delta)
        post, pred = black_litterman_posterior(
            pi, cov, *build_bl_matrices(df, ASSETS), tau
        )
        w = markowitz_syn(post, pred, delta)
    veto, reason = _risk(w, r, cov, mu)
    msg = f"{model} | P(crise) {probs[2]:.2%} | {reason}"
    if veto:
        w = gmv_syn(cov)
        refused, reason = _risk(w, r, cov, mu)
        msg += " | GMV " + reason
        if refused:
            raise DoubleVeto(msg)
    return Decision(
        np.asarray(w), bool(veto), msg, {"status": "REPLI_GMV" if veto else "VALIDE"}
    )


def construct_classical(obs, views, h, regime):
    return _build(obs, views, h, regime, "Markowitz")


def construct_bl(obs, views, h, regime):
    return _build(obs, views, h, regime, "BL calibré")


def construct_raw(obs, views, h, regime):
    return _build(obs, views, h, regime, "BL brut")


def construct_parity(obs, views, h, regime):
    return _build(obs, views, h, regime, "Risk Parity")
