import numpy as np
import pandas as pd
from scipy.optimize import minimize, linprog
from scipy.stats import norm, t, chi2
from scipy.special import xlogy
from arch import arch_model


def equal_weight_portfolio(n_assets):
    """
    Construction d'un portefeuille équipondéré.
    """
    return np.ones(n_assets) / n_assets


def portfolio_stats(weights, mu, cov_matrix, rf=0.0):

    # Rendement espéré
    portfolio_return = weights @ mu

    # Volatilité
    portfolio_volatility = np.sqrt(weights @ cov_matrix @ weights)

    # Ratio de Sharpe
    sharpe = (portfolio_return - rf) / portfolio_volatility

    return portfolio_return, portfolio_volatility, sharpe


def minimum_variance_portfolio(cov_matrix, max_weight=0.30):

    n_assets = len(cov_matrix)

    # Fonction objectif : variance du portefeuille
    def objective(weights):
        return weights @ cov_matrix @ weights

    # Initialisation équipondérée
    w0 = np.ones(n_assets) / n_assets

    # Contrainte de budget
    constraints = {"type": "eq", "fun": lambda w: np.sum(w) - 1}

    # Bornes des poids
    bounds = [(0, max_weight)] * n_assets

    # Résolution du problème
    result = minimize(
        objective,
        w0,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"ftol": 1e-12, "maxiter": 1000},
    )

    if not result.success:
        raise ValueError(result.message)

    return result.x


def markowitz_portfolio(mu, cov_matrix, risk_aversion=3, max_weight=0.30):

    n_assets = len(mu)

    # Fonction objectif à minimiser
    def objective(weights):

        expected_return = weights @ mu

        variance = weights @ cov_matrix @ weights

        return (risk_aversion / 2) * variance - expected_return

    # Initialisation
    w0 = np.ones(n_assets) / n_assets

    # Contrainte budgétaire
    constraints = {"type": "eq", "fun": lambda w: np.sum(w) - 1}

    # Bornes des poids
    bounds = [(0, max_weight)] * n_assets

    # Optimisation
    result = minimize(
        objective,
        w0,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"ftol": 1e-12, "maxiter": 1000},
    )

    if not result.success:
        raise ValueError(result.message)

    return result.x


def efficient_frontier(mu, cov_matrix, n_points=100, max_weight=0.30):

    mu = np.asarray(mu)
    cov_matrix = np.asarray(cov_matrix)

    n_assets = len(mu)

    bounds = [(0, max_weight)] * n_assets

    # Portefeuille GMV
    w_min = minimum_variance_portfolio(cov_matrix, max_weight)

    min_return = w_min @ mu

    # Rendement maximal réalisable
    result_max = linprog(
        -mu, A_eq=np.ones((1, n_assets)), b_eq=[1], bounds=bounds, method="highs"
    )

    if not result_max.success:
        raise ValueError(result_max.message)

    max_return = -result_max.fun

    target_returns = np.linspace(min_return, max_return, n_points)

    frontier_vol = []
    frontier_ret = []

    for target in target_returns:

        constraints = [
            {"type": "eq", "fun": lambda w: np.sum(w) - 1},
            {"type": "eq", "fun": lambda w, t=target: w @ mu - t},
        ]

        # Initialisation réalisable
        alpha = (target - min_return) / (max_return - min_return)

        w0 = (1 - alpha) * w_min + alpha * result_max.x

        result = minimize(
            lambda w: w @ cov_matrix @ w,
            w0,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"ftol": 1e-12, "maxiter": 1000},
        )

        if not result.success:
            raise ValueError(result.message)

        frontier_vol.append(np.sqrt(result.fun))
        frontier_ret.append(target)

    return np.array(frontier_vol), np.array(frontier_ret)


def risk_contributions(weights, cov_matrix):

    weights = np.asarray(weights)
    cov_matrix = np.asarray(cov_matrix)

    # Variance totale
    variance = weights @ cov_matrix @ weights

    # Volatilité totale
    sigma_p = np.sqrt(variance)

    # Contribution marginale
    marginal_risk = (cov_matrix @ weights) / sigma_p

    # Contribution individuelle
    risk_contrib = weights * marginal_risk

    # Contribution relative
    relative_risk = risk_contrib / sigma_p

    return relative_risk


def risk_parity_portfolio(cov_matrix, max_weight=0.30):

    cov_matrix = np.asarray(cov_matrix)
    n_assets = len(cov_matrix)

    # Contribution cible
    target_risk = np.ones(n_assets) / n_assets

    # Fonction objectif
    def objective(weights):

        rc = risk_contributions(weights, cov_matrix)

        return np.sum((rc - target_risk) ** 2)

    # Initialisation
    w0 = np.ones(n_assets) / n_assets

    # Contrainte budgétaire
    constraints = {"type": "eq", "fun": lambda w: np.sum(w) - 1}

    # Bornes
    bounds = [(0, max_weight)] * n_assets

    # Optimisation
    result = minimize(
        objective,
        w0,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"ftol": 1e-12, "maxiter": 1000},
    )

    if not result.success:
        raise ValueError(result.message)

    return result.x


def historical_var_cvar(returns, confidence=0.95):

    # Conversion des rendements en pertes
    losses = -np.asarray(returns)

    # VaR historique
    var = np.quantile(losses, confidence, method="inverted_cdf")

    # CVaR empirique
    cvar = var + np.mean(np.maximum(losses - var, 0)) / (1 - confidence)

    return var, cvar


def parametric_var_cvar(returns, confidence=0.95):

    mean = np.mean(returns)

    sigma = np.std(returns, ddof=1)

    z = norm.ppf(confidence)

    # VaR paramétrique
    var = -mean + sigma * z

    # CVaR paramétrique
    cvar = -mean + sigma * norm.pdf(z) / (1 - confidence)

    return var, cvar


def monte_carlo_var_cvar(
    returns, confidence=0.95, n_simulations=100000, distribution="normal", nu=5, seed=42
):

    rng = np.random.default_rng(seed)

    mean = np.mean(returns)
    sigma = np.std(returns, ddof=1)

    # Simulation des innovations
    if distribution == "normal":

        innovations = rng.standard_normal(n_simulations)

    elif distribution == "student":

        if nu <= 2:
            raise ValueError("Les degrés de liberté doivent dépasser 2.")

        innovations = rng.standard_t(nu, n_simulations) * np.sqrt((nu - 2) / nu)

    else:
        raise ValueError("Distribution inconnue")

    # Rendements simulés
    simulated_returns = mean + sigma * innovations

    # Calcul de la VaR et de la CVaR
    var, cvar = historical_var_cvar(simulated_returns, confidence)

    return var, cvar, simulated_returns


def calibrated_student_mc(returns, confidence=0.95, n_simulations=100000, seed=42):

    rng = np.random.default_rng(seed)

    # Estimation par maximum de vraisemblance
    nu, loc, scale = t.fit(returns)

    # Simulation selon la loi ajustée
    simulated_returns = t.rvs(
        df=nu, loc=loc, scale=scale, size=n_simulations, random_state=rng
    )

    # Calcul du risque
    var, cvar = historical_var_cvar(simulated_returns, confidence)

    return var, cvar, simulated_returns, nu


def fit_garch_student(returns):

    # Conversion en pourcentage
    data = returns * 100

    model = arch_model(
        data, mean="Constant", vol="GARCH", p=1, q=1, dist="StudentsT", rescale=False
    )

    result = model.fit(disp="off")

    if result.convergence_flag != 0:
        raise ValueError("Problème de convergence du modèle GARCH")

    return result


def fit_ar_garch(returns, lags=1):

    data = returns * 100

    model = arch_model(
        data,
        mean="AR",
        lags=lags,
        vol="GARCH",
        p=1,
        q=1,
        dist="StudentsT",
        rescale=False,
    )

    result = model.fit(disp="off")

    if result.convergence_flag != 0:
        raise ValueError("Problème de convergence")

    return result


def dynamic_var_cvar(mean, sigma, nu, confidence=0.95):

    if nu <= 2:
        raise ValueError("Nu doit être supérieur à 2")

    # Quantile de Student
    q = t.ppf(confidence, df=nu)

    # Facteur de standardisation
    scale = np.sqrt((nu - 2) / nu)

    # VaR dynamique
    var = -mean + sigma * scale * q

    # CVaR dynamique
    cvar = -mean + sigma * scale * ((nu + q**2) / (nu - 1)) * t.pdf(q, df=nu) / (
        1 - confidence
    )

    return var, cvar


def kupiec_test(violations, confidence=0.95):

    violations = np.asarray(violations)

    T = len(violations)
    x = int(violations.sum())

    p = 1 - confidence
    p_hat = x / T

    # Log-vraisemblance sous H0
    log_L0 = xlogy(T - x, 1 - p) + xlogy(x, p)

    # Log-vraisemblance sous H1
    log_L1 = xlogy(T - x, 1 - p_hat) + xlogy(x, p_hat)

    LR_uc = max(0, 2 * (log_L1 - log_L0))

    p_value = chi2.sf(LR_uc, df=1)

    return LR_uc, p_value


def christoffersen_test(violations):

    v = np.asarray(violations, dtype=int)

    n00 = np.sum((v[:-1] == 0) & (v[1:] == 0))
    n01 = np.sum((v[:-1] == 0) & (v[1:] == 1))
    n10 = np.sum((v[:-1] == 1) & (v[1:] == 0))
    n11 = np.sum((v[:-1] == 1) & (v[1:] == 1))

    if min(n00 + n01, n10 + n11) == 0:
        return np.nan, np.nan, n11

    pi0 = n01 / (n00 + n01)
    pi1 = n11 / (n10 + n11)

    pi = (n01 + n11) / (n00 + n01 + n10 + n11)

    log_L0 = xlogy(n00 + n10, 1 - pi) + xlogy(n01 + n11, pi)

    log_L1 = (
        xlogy(n00, 1 - pi0) + xlogy(n01, pi0) + xlogy(n10, 1 - pi1) + xlogy(n11, pi1)
    )

    LR_ind = max(0, 2 * (log_L1 - log_L0))

    p_value = chi2.sf(LR_ind, df=1)

    return LR_ind, p_value, n11


class RiskAgent:

    def __init__(self, limits, confidence=0.95):

        self.limits = limits.copy()
        self.confidence = confidence

    def evaluate(self, weights, var, cvar, volatility):

        weights = np.asarray(weights, dtype=float)

        violations = []

        # Vérification des données
        if (
            weights.ndim != 1
            or weights.size == 0
            or not np.all(np.isfinite(weights))
            or not np.all(np.isfinite([var, cvar, volatility]))
        ):
            return {
                "decision": "VETO",
                "veto": True,
                "violations": ["Données de risque invalides"],
            }

        # Contrainte budgétaire
        if not np.isclose(weights.sum(), 1, atol=1e-6):
            violations.append("Somme des poids différente de 100 %")

        # Vente à découvert
        if np.min(weights) < self.limits["min_weight"] - 1e-8:
            violations.append("Vente à découvert interdite")

        # Concentration
        if np.max(weights) > self.limits["max_weight"] + 1e-8:
            violations.append("Dépassement du poids maximal")

        # Contrôle de la VaR
        if var > self.limits["max_var"]:
            violations.append(f"VaR excessive : {var:.2%}")

        # Contrôle de la CVaR
        if cvar > self.limits["max_cvar"]:
            violations.append(f"CVaR excessive : {cvar:.2%}")

        # Contrôle de la volatilité
        if volatility > self.limits["max_volatility"]:
            violations.append(f"Volatilité excessive : {volatility:.2%}")

        # Contrôle de cohérence
        if volatility < 0 or cvar < var:
            violations.append("Indicateurs de risque incohérents")

        # Décision finale
        veto = len(violations) > 0

        return {
            "decision": "VETO" if veto else "VALIDÉ",
            "veto": veto,
            "VaR": float(var),
            "CVaR": float(cvar),
            "volatility": float(volatility),
            "max_weight": float(np.max(weights)),
            "violations": violations,
            "constraints": self.limits.copy(),
        }


def black_litterman(cov_matrix, market_weights, P, Q, confidences, tau=0.05, delta=3):

    sigma = np.asarray(cov_matrix)
    P = np.asarray(P)
    Q = np.asarray(Q)
    market_weights = np.asarray(market_weights)

    confidences = np.clip(np.asarray(confidences), 0.001, 0.999)

    # Rendements d'équilibre
    pi = delta * sigma @ market_weights

    # Incertitude des vues
    view_variance = np.diag(P @ sigma @ P.T)

    omega = np.diag(view_variance * (1 - confidences) / confidences)

    # Rendements postérieurs
    A = P @ (tau * sigma) @ P.T + omega

    mu_bl = pi + (tau * sigma @ P.T @ np.linalg.solve(A, Q - P @ pi))

    return pi, mu_bl, omega


def build_views(views_df, assets):

    assets = list(assets)

    n_assets = len(assets)
    n_views = len(views_df)

    P = np.zeros((n_views, n_assets))

    Q = views_df["expected_return"].to_numpy(dtype=float)

    confidences = views_df["confidence"].to_numpy(dtype=float)

    for i, asset in enumerate(views_df["asset"]):

        if asset not in assets:
            raise ValueError(f"Actif inconnu : {asset}")

        j = assets.index(asset)

        P[i, j] = 1

    if not np.isfinite(Q).all():
        raise ValueError("Rendements invalides")

    if (
        not np.isfinite(confidences).all()
        or np.any(confidences < 0)
        or np.any(confidences > 1)
    ):
        raise ValueError("Confiances invalides")

    return P, Q, confidences


class PortfolioConstructor:

    def __init__(self, tau=0.05, delta=3, risk_aversion=3, max_weight=0.30):

        self.tau = tau
        self.delta = delta
        self.risk_aversion = risk_aversion
        self.max_weight = max_weight

    def construct(self, cov_matrix, market_weights, views_df):

        assets = list(cov_matrix.columns)

        P, Q, confidences = build_views(views_df, assets)

        # Modèle Black-Litterman
        pi, mu_bl, omega = black_litterman(
            cov_matrix,
            market_weights,
            P,
            Q,
            confidences,
            tau=self.tau,
            delta=self.delta,
        )

        # Optimisation
        weights = markowitz_portfolio(
            mu_bl,
            cov_matrix,
            risk_aversion=self.risk_aversion,
            max_weight=self.max_weight,
        )

        # Caractéristiques du portefeuille
        expected_return = float(weights @ mu_bl)

        volatility = float(np.sqrt(weights @ cov_matrix @ weights))

        # Actifs principaux
        allocation = pd.Series(weights, index=assets)

        top_assets = allocation.nlargest(3)

        justification = (
            "Allocation obtenue par agrégation "
            "des vues avec Black-Litterman et "
            "optimisation moyenne-variance. "
            f"Nombre de vues : {len(Q)}. "
            f"Principales positions : "
            f"{top_assets.index.tolist()}. "
            f"Rendement anticipé : {expected_return:.2%}. "
            f"Volatilité estimée : {volatility:.2%}."
        )

        return {
            "weights": weights,
            "allocation": allocation.to_dict(),
            "equilibrium_returns": pi,
            "posterior_returns": mu_bl,
            "omega": omega,
            "expected_return": expected_return,
            "volatility": volatility,
            "justification": justification,
        }


def estimate_allocation_risk(weights, historical_returns, confidence=0.95):

    weights = np.asarray(weights, dtype=float)

    # Rendements du portefeuille proposé
    portfolio_data = historical_returns @ weights

    if portfolio_data.isna().any():
        raise ValueError("Rendements incomplets")

    # Estimation GARCH Student-t
    model = fit_garch_student(portfolio_data)

    # Prévision à une séance
    forecast = model.forecast(horizon=1, reindex=False)

    mean_forecast = forecast.mean.iloc[-1, 0] / 100

    sigma_forecast = np.sqrt(forecast.variance.iloc[-1, 0]) / 100

    nu = model.params["nu"]

    var, cvar = dynamic_var_cvar(mean_forecast, sigma_forecast, nu, confidence)

    return {
        "VaR": float(var),
        "CVaR": float(cvar),
        "volatility": float(sigma_forecast),
        "nu": float(nu),
    }


def construct_with_risk_control(
    constructor,
    risk_agent,
    historical_returns,
    cov_matrix,
    market_weights,
    views_df,
    max_attempts=3,
):

    history = []

    if not historical_returns.columns.equals(cov_matrix.columns):
        raise ValueError("Ordre des actifs incompatible")

    for attempt in range(max_attempts):

        # Augmentation progressive de l'aversion
        current_lambda = constructor.risk_aversion * (2**attempt)

        current_constructor = PortfolioConstructor(
            tau=constructor.tau,
            delta=constructor.delta,
            risk_aversion=current_lambda,
            max_weight=constructor.max_weight,
        )

        # Construction du portefeuille
        proposal = current_constructor.construct(cov_matrix, market_weights, views_df)

        weights = proposal["weights"]

        # Estimation du risque
        risk = estimate_allocation_risk(
            weights, historical_returns, confidence=risk_agent.confidence
        )

        # Décision de l'agent risque
        decision = risk_agent.evaluate(
            weights=weights,
            var=risk["VaR"],
            cvar=risk["CVaR"],
            volatility=risk["volatility"],
        )

        history.append(
            {
                "attempt": attempt + 1,
                "risk_aversion": current_lambda,
                "decision": decision["decision"],
                "violations": decision["violations"],
                "risk": risk,
            }
        )

        # Acceptation
        if not decision["veto"]:

            return {
                "status": "VALIDATED",
                "weights": weights,
                "portfolio": proposal,
                "risk": risk,
                "history": history,
                "human_validation": False,
            }

    # Si toutes les propositions sont refusées
    return {
        "status": "HUMAN_REVIEW",
        "weights": None,
        "history": history,
        "human_validation": True,
    }


def oracle_portfolio(true_returns, true_covariance, risk_aversion=3, max_weight=0.30):

    true_returns = np.asarray(true_returns, dtype=float)

    true_covariance = np.asarray(true_covariance, dtype=float)

    # Optimisation avec les vrais paramètres
    weights = markowitz_portfolio(
        true_returns,
        true_covariance,
        risk_aversion=risk_aversion,
        max_weight=max_weight,
    )

    expected_return = float(weights @ true_returns)

    volatility = float(np.sqrt(weights @ true_covariance @ weights))

    return {
        "weights": weights,
        "expected_return": expected_return,
        "volatility": volatility,
    }


def calculate_regret(oracle_returns, strategy_returns):

    oracle_returns = np.asarray(oracle_returns, dtype=float)

    strategy_returns = np.asarray(strategy_returns, dtype=float)

    if oracle_returns.shape != strategy_returns.shape:
        raise ValueError("Horizons incompatibles")

    if not (np.isfinite(oracle_returns).all() and np.isfinite(strategy_returns).all()):
        raise ValueError("Rendements invalides")

    oracle_performance = np.prod(1 + oracle_returns) - 1

    strategy_performance = np.prod(1 + strategy_returns) - 1

    regret = oracle_performance - strategy_performance

    return {
        "oracle_performance": oracle_performance,
        "strategy_performance": strategy_performance,
        "regret": regret,
    }
