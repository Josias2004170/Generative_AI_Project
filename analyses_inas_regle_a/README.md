# Black-Litterman et contrôle du risque · Inas

Résultats de calibration sous la règle A. En cas de double veto, aucun ordre n’est passé. Les positions sont conservées, ou le portefeuille reste en liquidités avant le premier achat.

## Lire les résultats

| Paramètre | Valeur |
|---|---|
| Scénarios | 100, avec 31 décisions chacun |
| Grille | 25 couples, soit 77 500 décisions |
| Critère | Moyenne des Sharpe annualisés par scénario, taux sans risque nul, coût de 10 points de base sur la rotation |
| Meilleur couple de la grille | τ = 0,10 et δ = 2,5 |
| Sharpe moyen | 0,8003 contre 0,7174 avec τ = 0,05 et δ = 2,5 |
| Limites à cinq séances | VaR 5 %, CVaR 7,5 %, volatilité 4 % |

![Sensibilité des performances](figures/Heatmaps_Black_Litterman.png)

Le meilleur τ atteint la borne supérieure de la grille. Le classement porte uniquement sur la calibration. Les résultats de validation, la règle C et la comparaison finale des six stratégies restent à établir.

- [Classement des 25 couples](tableaux/02_classement_final.csv) et [2 500 résultats individuels](tableaux/01_calibration_complete.csv).
- Les tableaux 03 à 06 comparent les paramètres. Les tests sur les trois premiers couples sont exploratoires.
- Le tableau 07 décrit le test Monte-Carlo sur 100 graines et un portefeuille équipondéré. La grille utilise 10 000 simulations pour les prévisions GARCH. Le test à 50 000 est séparé.
- Les tableaux 08 à 17 portent sur cinq scénarios, soit 155 décisions dont 80 vetos initiaux et 74 doubles vetos. Le tableau 16 porte sur les 74 refus du GMV. Le tableau 17 compare les 80 tentatives de repli. Le taux de double veto sur les 100 scénarios pour le couple sélectionné est de 30,29 %.
- Des avertissements de convergence GARCH ont été observés. Le moteur utilise alors une estimation normale de secours. Leur fréquence sur toute la grille reste inconnue.

## Vérification rapide

Depuis ce dossier ou la racine du dépôt, exécuter le script avec Python, pandas et NumPy. Depuis ce dossier, utiliser la commande suivante.

```bash
python verifier_classement.py
```

Le script recalcule le classement à partir des CSV sans lancer de simulation.

## Carnet Colab

[Inas_Colab.ipynb](Inas_Colab.ipynb) conserve les études historiques et le code de travail sans les sorties. Les sections intégrées utilisent les vues de livraison_inas.zip. Les premières expériences sur l’oracle sont séparées. Les sources externes et les archives d’intégration ne sont pas incluses. La section 8 suppose code_inas.zip dans /content, la livraison extraite dans /content/rabab_delivery et demande Inas_Rabab_test.zip. La section 9 relance une calibration longue. Les graphiques et tableaux exportés sont directement consultables sans exécuter le carnet.
