"""
Script de livraison des fichiers a Rabab.
Prepare les 4 fichiers demandes :
1. Simulations des prix (prices.csv)
2. Fondamentaux (fundamentals.csv)
3. Nouveaux regimes (news.csv + true_regimes.csv pour reference)
4. Calibrations (fichier de configuration)

Les fichiers sont copies dans un dossier delivery/ pour transmission.
"""

import os
import shutil
from datetime import datetime


def prepare_delivery():
    """Prepare les fichiers pour livraison a Rabab."""

    print("=" * 60)
    print("Preparation des fichiers pour livraison a Rabab")
    print("=" * 60)

    # Creer le dossier de livraison
    delivery_dir = "delivery"
    os.makedirs(delivery_dir, exist_ok=True)

    # Fichiers a livrer
    files_to_deliver = {
        "prices.csv": "djagbare/prices.csv",
        "fundamentals.csv": "djagbare/fundamentals.csv",
        "news.csv": "djagbare/news.csv",
        "regimes.csv": "data/hidden/true_regimes.csv",
        "calibration_config.json": "djagbare/calibration_config.json",
    }

    print("\nFichiers a livrer :")
    for dest_name, source_path in files_to_deliver.items():
        if os.path.exists(source_path):
            dest_path = os.path.join(delivery_dir, dest_name)
            shutil.copy2(source_path, dest_path)
            print(f"  [OK] {dest_name} <- {source_path}")
        else:
            print(f"  [MISSING] {dest_name} <- {source_path}")

    # Creer un fichier README pour Rabab
    readme_lines = [
        "# Livraison a Rabab - Projet EMI IA Generative",
        "",
        f"Date de livraison : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "## Fichiers inclus",
        "",
        "1. **prices.csv** - Simulations des prix synthetiques",
        "   - Colonnes : scenario_id, date, asset, price, regime",
        "   - Actifs masques : Actif_01 a Actif_10",
        "   - 100 scenarios de 252 seances",
        "   - Dates : 2027-01-04 a fin 2027",
        "",
        "2. **fundamentals.csv** - Fondamentaux synthetiques",
        "   - Colonnes : scenario_id, available_at, asset, fair_value, roe, debt_ratio",
        "   - Mise a jour tous les ~20 seances",
        "",
        "3. **news.csv** - Actualites synthetiques",
        "   - Colonnes : scenario_id, available_at, asset, headline",
        "   - Contient des fausses nouvelles et news trompeuses",
        "   - Titres ambigus inclus",
        "",
        "4. **regimes.csv** - Regimes de marche (reference)",
        "   - Colonnes : scenario_id, date, regime",
        "   - Regimes : bull, bear, crisis",
        "   - Ce fichier est pour information, les agents ne doivent pas l'utiliser",
        "",
        "5. **calibration_config.json** - Configuration de la simulation",
        "   - Contient tous les parametres utilises pour generer les donnees",
        "   - Permet de reproduire exactement la simulation",
        "",
        "## Structure des scenarios",
        "",
        "- **Calibration** : 70% des seances (premieres ~176 seances)",
        "- **Validation** : 30% des seances (dernieres ~76 seances)",
        "- **Horizon de prediction** : 5 seances",
        "",
        "## Notes importantes",
        "",
        "- Les noms d'actifs (Actif_01 a Actif_10) sont masques",
        "- La correspondance reelle est privee (connue uniquement par Djagbare)",
        "- Aucune information future n'est accessible aux agents",
        "- Les donnees respectent les contraintes temporelles du contrat",
        "",
        "## A faire pour Rabab",
        "",
        "1. Utiliser ces donnees pour :",
        "   - Entrainement des agents predictifs",
        "   - Effectuer le backtest",
        "   - Generer predictions.csv",
        "",
        "2. Respecter le split calibration/validation",
        "3. Ne pas utiliser les regimes (regimes.csv) pour l'entrainement",
        "",
        "## Contact",
        "",
        "Pour toute question sur les donnees : Djagbare",
    ]

    readme_path = os.path.join(delivery_dir, "README_RABAB.md")
    with open(readme_path, "w", encoding="utf-8") as f:
        f.write("\n".join(readme_lines))

    print(f"\n  [OK] README_RABAB.md cree")

    print("\n" + "=" * 60)
    print(f"Fichiers prets dans le dossier : {delivery_dir}/")
    print("=" * 60)
    print("\nPour transmettre a Rabab :")
    print("  - Option 1 : Copier le dossier delivery/ sur un partage reseau")
    print("  - Option 2 : Creer une archive ZIP")
    print("  - Option 3 : Envoyer par email (si dossier petit)")


if __name__ == "__main__":
    prepare_delivery()
