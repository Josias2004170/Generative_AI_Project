"""
Script de livraison des fichiers a Inas.
Prepare les fichiers pour le module de risque et optimisation.
"""

import os
import shutil
from datetime import datetime


def prepare_delivery():
    """Prepare les fichiers pour livraison a Inas."""

    print("=" * 60)
    print("Preparation des fichiers pour livraison a Inas")
    print("=" * 60)

    # Creer le dossier de livraison
    delivery_dir = "delivery_inas"
    os.makedirs(delivery_dir, exist_ok=True)

    # Fichiers a livrer
    files_to_deliver = {
        "scenario_metadata.csv": "djagbare/scenario_metadata.csv",
        "oracle_data.csv": "djagbare/oracle_data.csv",
    }

    print("\nFichiers a livrer :")
    for dest_name, source_path in files_to_deliver.items():
        if os.path.exists(source_path):
            dest_path = os.path.join(delivery_dir, dest_name)
            shutil.copy2(source_path, dest_path)
            print(f"  [OK] {dest_name} <- {source_path}")
        else:
            print(f"  [MISSING] {dest_name} <- {source_path}")

    # Creer un fichier README pour Inas
    readme_lines = [
        "# Livraison a Inas - Projet EMI IA Generative",
        "",
        f"Date de livraison : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "## Fichiers inclus",
        "",
        "1. **scenario_metadata.csv** - Metadonnees des scenarios",
        "   - Colonnes : scenario_id, type, n_calibration, n_validation, n_total",
        "   - Types : normal, bull_persistent, bear_persistent, crisis_short, crisis_long, high_volatility, low_volatility",
        "   - Split : 70% calibration, 30% validation",
        "",
        "2. **oracle_data.csv** - Donnees pour l'oracle (portefeuille optimal)",
        "   - Colonnes : scenario_id, date, expected_returns (JSON), covariance_matrix (JSON), regime",
        "   - expected_returns : dictionnaire des rendements futurs par actif",
        "   - covariance_matrix : matrice de covariance 10x10 par actif",
        "   - regime : regime de marche (pour info seulement, ne pas utiliser pour l'optimisation)",
        "",
        "## Notes importantes",
        "",
        "- Les rendements espérés sont les vrais rendements futurs (oracle)",
        "- A utiliser uniquement comme borne superieure de performance, jamais pour les portefeuilles evalues",
        "- Les matrices de covariance varient selon le regime",
        "- La colonne regime est fournie pour information mais ne doit pas etre utilisee",
        "- Les noms d'actifs dans les dictionnaires sont masques (Actif_01 a Actif_10)",
        "",
        "## Utilisation",
        "",
        "Pour construire le portefeuille oracle :",
        "1. Charger scenario_metadata.csv pour connaitre le type de chaque scenario",
        "2. Charger oracle_data.csv pour obtenir les rendements et covariances",
        "3. Parser les colonnes expected_returns et covariance_matrix (JSON)",
        "4. Utiliser ces donnees pour l'optimisation du portefeuille",
        "",
        "## A faire pour Inas",
        "",
        "1. Utiliser ces donnees pour :",
        "   - Construction du portefeuille oracle",
        "   - Analyse de risque",
        "   - Optimisation de portefeuille",
        "",
        "2. Respecter le split calibration/validation",
        "3. Ne pas utiliser la colonne regime pour l'optimisation",
        "",
        "## Contact",
        "",
        "Pour toute question sur les donnees : Djagbare",
    ]

    readme_path = os.path.join(delivery_dir, "README_INAS.md")
    with open(readme_path, "w", encoding="utf-8") as f:
        f.write("\n".join(readme_lines))

    print(f"\n  [OK] README_INAS.md cree")

    print("\n" + "=" * 60)
    print(f"Fichiers prets dans le dossier : {delivery_dir}/")
    print("=" * 60)
    print("\nPour transmettre a Inas :")
    print("  - Option 1 : Copier le dossier delivery_inas/ sur un partage reseau")
    print("  - Option 2 : Creer une archive ZIP")
    print("  - Option 3 : Envoyer par email")


if __name__ == "__main__":
    prepare_delivery()
