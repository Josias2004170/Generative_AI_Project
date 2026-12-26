"""
Script principal de génération des données synthétiques.
Étape 1 : GBM + CSV au bon format.
"""

import os
from .simulation import MultivariateGBM, generate_prices_csv, generate_regimes_csv
from .fundamentals import generate_fundamentals_csv
from .news import generate_news_csv, generate_hidden_news_csv
from .config import sim_config


def main():
    """Génère tous les fichiers de données synthétiques."""

    print("=" * 60)
    print("Génération de données synthétiques - Projet EMI")
    print("=" * 60)
    print(f"Nombre de scénarios : {sim_config.n_scenarios}")
    print(f"Nombre de séances : {sim_config.n_sessions}")
    print(f"Date de début : {sim_config.start_date}")
    print(f"Actifs : {len(sim_config.assets)}")
    print("=" * 60)

    # Créer les dossiers de sortie
    os.makedirs("djagbare", exist_ok=True)
    os.makedirs("data/hidden", exist_ok=True)

    # Initialiser le simulateur
    print("\n[1/4] Initialisation du simulateur GBM...")
    gbm = MultivariateGBM()

    # Simuler tous les scénarios
    print(f"[2/4] Simulation de {sim_config.n_scenarios} scénarios...")
    results = gbm.simulate_all_scenarios()
    print(f"      {len(results)} scénarios générés")

    # Générer les fichiers CSV
    print("\n[3/4] Génération des fichiers CSV...")

    # Prix (format public avec noms masqués)
    print("      - prices.csv")
    generate_prices_csv(results, "djagbare/prices.csv")

    # Fondamentaux
    print("      - fundamentals.csv")
    generate_fundamentals_csv(results, "djagbare/fundamentals.csv")

    # Actualités (format public)
    print("      - news.csv")
    generate_news_csv(results, "djagbare/news.csv")

    # Régimes vrais (hidden)
    print("      - true_regimes.csv (hidden)")
    generate_regimes_csv(results, "data/hidden/true_regimes.csv")

    # Labels des news (hidden)
    print("      - news_labels.csv (hidden)")
    generate_hidden_news_csv(results, "data/hidden/news_labels.csv")

    print("\n[4/4] Terminé!")
    print("\nFichiers générés :")
    print("  - djagbare/prices.csv")
    print("  - djagbare/fundamentals.csv")
    print("  - djagbare/news.csv")
    print("  - data/hidden/true_regimes.csv")
    print("  - data/hidden/news_labels.csv")
    print("\nLes fichiers sont prêts pour l'équipe!")


if __name__ == "__main__":
    main()
