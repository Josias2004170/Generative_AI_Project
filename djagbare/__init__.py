"""
Package Djagbare - Simulation de marchés synthétiques pour le projet EMI.
"""

from .config import (
    sim_config,
    gbm_config,
    regime_config,
    garch_config,
    jump_config,
    stress_config,
    fundamentals_config,
    news_config,
    hmm_config,
    calibration_config,
)
from .simulation import MultivariateGBM, ScenarioResult, generate_prices_csv, generate_regimes_csv
from .fundamentals import FundamentalsGenerator, generate_fundamentals_csv
from .news import NewsGenerator, generate_news_csv, generate_hidden_news_csv
from .oracle import OracleDataGenerator, generate_scenario_metadata_csv, generate_oracle_data_csv

__all__ = [
    "sim_config",
    "gbm_config",
    "regime_config",
    "garch_config",
    "jump_config",
    "stress_config",
    "fundamentals_config",
    "news_config",
    "hmm_config",
    "calibration_config",
    "MultivariateGBM",
    "ScenarioResult",
    "generate_prices_csv",
    "generate_regimes_csv",
    "FundamentalsGenerator",
    "generate_fundamentals_csv",
    "NewsGenerator",
    "generate_news_csv",
    "generate_hidden_news_csv",
    "OracleDataGenerator",
    "generate_scenario_metadata_csv",
    "generate_oracle_data_csv",
]
