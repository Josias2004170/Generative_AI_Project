import numpy as np
from arch import arch_model


def forecast_garch_var(returns, horizon=5, alpha=0.95, n_sim=10000, rng=None):

    if rng is None:
        rng = np.random.default_rng(42)

    # Conversion en pourcentage
    data = np.asarray(returns) * 100

    # Estimation GARCH Student-t
    model = arch_model(
        data, mean="Constant", vol="GARCH", p=1, q=1, dist="t", rescale=False
    )

    result = model.fit(disp="off")

    if result.convergence_flag != 0:
        raise ValueError("Non-convergence GARCH")

    params = result.params

    mu = params["mu"]
    omega = params["omega"]
    a = params["alpha[1]"]
    b = params["beta[1]"]
    nu = params["nu"]

    # Dernières observations
    last_resid = np.asarray(result.resid)[-1]

    last_variance = np.asarray(result.conditional_volatility)[-1] ** 2

    # Initialisation
    variance = np.full(n_sim, last_variance)

    residuals = np.full(n_sim, last_resid)

    wealth = np.ones(n_sim)

    # Simulation récursive
    for h in range(horizon):

        variance = omega + a * residuals**2 + b * variance

        # Innovations Student standardisées
        z = rng.standard_t(nu, size=n_sim)

        z *= np.sqrt((nu - 2) / nu)

        residuals = np.sqrt(variance) * z

        simulated_returns = (mu + residuals) / 100

        wealth *= 1 + simulated_returns

    # Pertes cumulées
    losses = 1 - wealth

    # VaR et CVaR
    var = np.quantile(losses, alpha)

    cvar = losses[losses >= var].mean()

    return {"VaR": var, "CVaR": cvar, "Persistance": a + b, "Nu": nu}


# Seuils définitifs à 5 séances (règle C) : seuils initiaux (5 %, 7,5 %, 4 %) x 1,25,
# choisis sur la calibration seulement, avant la validation.
risk_limits_bl = {
    "max_var": 0.0625,
    "max_cvar": 0.09375,
    "max_volatility": 0.05,
    "max_weight": 0.30,
    "min_weight": 0.0,
}


def risk_veto_bl(weights, var, cvar, volatility, limits):

    weights = np.asarray(weights)

    violations = []

    if not np.isfinite(weights).all() or not np.isfinite([var, cvar, volatility]).all():
        violations.append("Indicateurs invalides")

    if var > limits["max_var"]:
        violations.append(f"VaR excessive : {var:.2%}")

    if cvar > limits["max_cvar"]:
        violations.append(f"CVaR excessive : {cvar:.2%}")

    if volatility > limits["max_volatility"]:
        violations.append(f"Volatilité excessive : {volatility:.2%}")

    if weights.max() > limits["max_weight"] + 1e-8:
        violations.append("Concentration excessive")

    if weights.min() < limits["min_weight"] - 1e-8:
        violations.append("Poids négatif")

    if not np.isclose(weights.sum(), 1, atol=1e-8, rtol=0):
        violations.append("Contrainte budgétaire non respectée")

    veto = len(violations) > 0

    return {
        "decision": "VETO" if veto else "VALIDÉ",
        "veto": veto,
        "VaR (%)": var * 100,
        "CVaR (%)": cvar * 100,
        "Volatilité (%)": volatility * 100,
        "Poids maximal (%)": weights.max() * 100,
        "justification": (
            " | ".join(violations) if veto else "Toutes les contraintes sont respectées"
        ),
    }
