import numpy as np
from scipy.optimize import minimize

MAX_WEIGHT = 0.30


def optimize_oracle(mu, Sigma, max_weight=0.30):

    n = len(mu)

    if not np.allclose(mu, mu[0]):
        raise ValueError("Rendements espérés différents")

    w0 = np.ones(n) / n

    constraints = {"type": "eq", "fun": lambda w: np.sum(w) - 1}

    bounds = [(0, max_weight)] * n

    result = minimize(
        lambda w: w @ Sigma @ w,
        w0,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"ftol": 1e-12, "maxiter": 1000},
    )

    if not result.success:
        raise ValueError(result.message)

    return result.x


from scipy.optimize import minimize

# Coefficient d'aversion au risque
LAMBDA = 5


# Fonction générale d'optimisation
def optimize_strategy(objective, n):

    w0 = np.ones(n) / n

    bounds = [(0, MAX_WEIGHT)] * n

    constraints = {"type": "eq", "fun": lambda w: np.sum(w) - 1}

    result = minimize(
        objective,
        w0,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"ftol": 1e-12, "maxiter": 500},
    )

    if not result.success:
        raise ValueError(result.message)

    return result.x


# 1. Portefeuille équipondéré
def equal_weight_syn(n):
    return np.ones(n) / n


# 2. Portefeuille GMV
def gmv_syn(cov):

    n = len(cov)

    def objective(w):
        return w @ cov @ w

    return optimize_strategy(objective, n)


# 3. Portefeuille Markowitz
def markowitz_syn(mu, cov, risk_aversion=LAMBDA):

    n = len(mu)

    def objective(w):

        expected_return = w @ mu
        variance = w @ cov @ w

        return -(expected_return - risk_aversion / 2 * variance)

    return optimize_strategy(objective, n)


# 4. Portefeuille Risk Parity
def risk_parity_syn(cov):

    n = len(cov)

    def objective(w):

        variance = w @ cov @ w

        contributions = (w * (cov @ w)) / variance

        return np.sum((contributions - 1 / n) ** 2)

    return optimize_strategy(objective, n)
