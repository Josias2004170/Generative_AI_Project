"""
Script de livraison des fichiers a l'equipe (Rabab et Inas).
Prepare les fichiers pour :
- Rabab : Agents predictifs, backtest
- Inas : Risque, optimisation

Les fichiers sont copies dans un dossier delivery/ pour transmission.
"""

import os
import shutil
from datetime import datetime


def prepare_delivery():
    """Prepare les fichiers pour livraison a l'equipe."""

    print("=" * 60)
    print("Preparation des fichiers pour livraison a l'equipe")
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
        "scenario_metadata.csv": "djagbare/scenario_metadata.csv",  # Pour Inas
        "oracle_data.csv": "djagbare/oracle_data.csv",  # Pour Inas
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
        "# Livraison a l'equipe - Projet EMI IA Generative (v2 - Corrections)",
        "",
        f"Date de livraison : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "## Corrections apres revue de Rabab",
        "",
        "1. **Suppression de la colonne regime** de prices.csv (plus de fuite de donnees)",
        "2. **Correction des schemas Pydantic 2** (Asset.validate remplace par field_validator)",
        "3. **Mapping des noms deplace** vers data/hidden/asset_mapping.json (vrai prive)",
        "4. **Dates corriges** pour exclure les week-ends (jours de trading uniquement)",
        "5. **Fondamentaux rendus predictifs** (fair_value correle aux rendements futurs)",
        "6. **News trompeuses moins evidentes** (templates plus subtiles)",
        "7. **Colonne split ajoutee** a tous les fichiers (calibration/validation explicite)",
        "",
        "## Fichiers inclus",
        "",
        "### Pour Rabab (Agents predictifs, backtest)",
        "",
        "1. **prices.csv** - Simulations des prix synthetiques",
        "   - Colonnes : scenario_id, date, asset, price, split",
        "   - Actifs masques : Actif_01 a Actif_10",
        "   - 100 scenarios de 252 seances de trading",
        "   - Dates : 2027-01-04 a fin 2027 (sans week-ends)",
        "   - Split : 70% calibration, 30% validation",
        "",
        "2. **fundamentals.csv** - Fondamentaux synthetiques",
        "   - Colonnes : scenario_id, available_at, asset, fair_value, roe, debt_ratio, split",
        "   - Mise a jour tous les ~20 seances",
        "   - fair_value predictif du rendement a 5 seances",
        "   - roe et debt_ratio lies au regime (mais regime non divulgue)",
        "",
        "3. **news.csv** - Actualites synthetiques",
        "   - Colonnes : scenario_id, available_at, asset, headline",
        "   - Contient des fausses nouvelles et news trompeuses (plus subtiles)",
        "   - Titres ambigus inclus",
        "",
        "4. **regimes.csv** - Regimes de marche (reference)",
        "   - Colonnes : scenario_id, date, regime",
        "   - Regimes : bull, bear, crisis",
        "   - Ce fichier est pour information SEULEMENT, les agents ne doivent pas l'utiliser",
        "",
        "### Pour Inas (Risque, optimisation)",
        "",
        "5. **scenario_metadata.csv** - Metadonnees des scenarios",
        "   - Colonnes : scenario_id, type, n_calibration, n_validation, n_total",
        "   - Types : normal, bull_persistent, bear_persistent, crisis_short, crisis_long",
        "",
        "6. **oracle_data.csv** - Donnees pour l'oracle (portefeuille optimal)",
        "   - Colonnes : scenario_id, date, expected_returns (JSON), covariance_matrix (JSON), regime",
        "   - expected_returns : dictionnaire des rendements futurs par actif",
        "   - covariance_matrix : matrice de covariance 10x10 par actif",
        "   - NOTE : regime est pour info seulement, ne pas utiliser pour l'optimisation",
        "",
        "### Commun",
        "",
        "7. **calibration_config.json** - Configuration de la simulation",
        "   - Contient les parametres de simulation (sans le mapping des noms)",
        "   - Permet de reproduire la simulation",
        "",
        "## Structure des scenarios",
        "",
        "- **Calibration** : 70% des seances (premieres ~176 seances, split='calibration')",
        "- **Validation** : 30% des seances (dernieres ~76 seances, split='validation')",
        "- **Horizon de prediction** : 5 seances",
        "",
        "## Notes importantes",
        "",
        "- Les noms d'actifs (Actif_01 a Actif_10) sont masques pour Rabab",
        "- La correspondance reelle est dans data/hidden/asset_mapping.json (prive)",
        "- Pour Inas, les noms d'actifs dans oracle_data.csv sont les noms reels",
        "- Aucune information future n'est accessible aux agents",
        "- Les donnees respectent les contraintes temporelles du contrat",
        "- La colonne split est explicite dans chaque fichier",
        "",
        "## A faire pour Rabab",
        "",
        "1. Utiliser ces donnees pour :",
        "   - Entrainement des agents predictifs",
        "   - Effectuer le backtest",
        "   - Generer predictions.csv",
        "",
        "2. Respecter le split calibration/validation (colonne split)",
        "3. Ne pas utiliser les regimes (regimes.csv) pour l'entrainement",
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
