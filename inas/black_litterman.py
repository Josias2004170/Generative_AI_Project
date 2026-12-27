import numpy as np
import pandas as pd
from .portfolio_optimizer import markowitz_syn
from .risk_agent import risk_limits_bl, risk_veto_bl, forecast_garch_var

WINDOW = 60
# Fixés sur la calibration (100 scénarios, meilleur Sharpe net moyen, tau <= 1), avant la validation.
TAU_BL = 1.0

DELTA_BL = 2.5

HORIZON_BL = 5


def compute_equilibrium_returns(cov_matrix, reference_weights=None, delta=DELTA_BL):

    cov_matrix = np.asarray(cov_matrix, dtype=float)

    n = cov_matrix.shape[0]

    if reference_weights is None:
        reference_weights = np.ones(n) / n

    reference_weights = np.asarray(reference_weights)

    if cov_matrix.shape != (n, n):
        raise ValueError("Dimensions incorrectes")

    if not np.isclose(reference_weights.sum(), 1):
        raise ValueError("Somme des poids différente de 1")

    # Rendements d'équilibre
    pi = delta * cov_matrix @ reference_weights

    return pi


def build_bl_matrices(views_df, assets):

    assets = list(assets)

    n = len(assets)
    k = len(views_df)

    required = {"asset", "agent", "q", "confidence", "sigma"}

    if not required.issubset(views_df.columns):
        raise ValueError("Colonnes manquantes")

    if k == 0:
        raise ValueError("Aucune vue disponible")

    # Initialisation
    P = np.zeros((k, n))
    Q = np.zeros(k)
    Omega = np.zeros((k, k))

    for i, (_, row) in enumerate(views_df.iterrows()):

        asset = row["asset"]

        if asset not in assets:
            raise ValueError(f"Actif inconnu : {asset}")

        j = assets.index(asset)

        q = float(row["q"])
        sigma = float(row["sigma"])
        confidence = float(row["confidence"])

        if not np.isfinite([q, sigma, confidence]).all():
            raise ValueError("Valeurs non finies")

        if sigma <= 0:
            raise ValueError("Dispersion invalide")

        if not 0 <= confidence <= 1:
            raise ValueError("Confiance invalide")

        confidence = np.clip(confidence, 0.01, 0.99)

        # Matrice de sélection
        P[i, j] = 1

        # Rendement anticipé
        Q[i] = q

        # Incertitude
        Omega[i, i] = sigma**2 * (1 - confidence) / confidence

    return P, Q, Omega


def black_litterman_posterior(pi, cov, P, Q, Omega, tau=TAU_BL):

    if tau <= 0:
        raise ValueError("Tau doit être positif")

    tau_cov = tau * cov

    A = P @ tau_cov @ P.T + Omega

    # Correction des rendements
    adjustment = tau_cov @ P.T @ np.linalg.solve(A, Q - P @ pi)

    mu_bl = pi + adjustment

    # Covariance postérieure de la moyenne
    M = tau_cov - tau_cov @ P.T @ np.linalg.solve(A, P @ tau_cov)

    # Covariance prédictive
    sigma_bl = cov + M

    # Symétrisation numérique
    sigma_bl = (sigma_bl + sigma_bl.T) / 2

    return mu_bl, sigma_bl


from itertools import product

tau_grid = [0.01, 0.025, 0.05, 0.075, 0.10]

delta_grid = [1, 2.5, 5, 7.5, 10]

parameter_grid_bl = pd.DataFrame(
    list(product(tau_grid, delta_grid)), columns=["tau", "delta"]
)


