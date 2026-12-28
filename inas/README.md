# Inas · Gestion de portefeuille et risque

Contribution à la branche rabab-agents-backtest. Copier les trois dossiers inas, notebooks et tests à la racine du dépôt en conservant les fichiers existants. Les interfaces utilisées sont celles de code_inas.zip, version dc6334c. Aucun changement automatique de main.py.

## Démarrage

Depuis la racine, dans un environnement Python 3.11 ou 3.12, exécuter les commandes suivantes. La première installe les dépendances communes et arch.

```bash
python -m pip install -r requirements.txt -r inas/requirements.txt
python -m unittest discover -s tests -p test_inas.py -v
python -m inas.replay ../livraison_inas --scenarios 1 --out essai_1
```

Extraire livraison_inas.zip en dehors du dépôt. Le premier argument doit contenir delivery/ et data/exchange/. Utiliser un dossier de sortie inexistant. Pour les détails du branchement et la politique de double veto, voir [INTEGRATION.md](INTEGRATION.md).

## Contenu

- [Carnet Colab](../notebooks/Inas_Portfolio_Management.ipynb) : MASI, simulations, graphiques, analyses et intégration. Les cellules Colab sont interactives et nécessitent les données d'origine.
- historical.py : fonctions historiques, optimisation, VaR, CVaR, GARCH et tests de couverture.
- black_litterman.py, risk_agent.py, portfolio_optimizer.py : calcul des vues, grille de 25 couples, contrôle du risque et allocation.
- constructeurs.py, moteur.py et replay.py : intégration de Markowitz, Risk Parity et Black-Litterman brut et calibré avec les objets de Rabab. Le portefeuille équipondéré utilise le module de Rabab.
- backtesting.py, coverage.py, evaluation.py et run.py : étude synthétique initiale et oracle. Les résultats de cette étude ne doivent pas être joints à la livraison de Rabab, dont le calendrier et les identifiants diffèrent.

Pour reproduire séparément le benchmark initial sur deux scénarios, utiliser l’archive privée déjà générée et un nouveau dossier de sortie.

```bash
python -m inas.run ../Oracle_Inas.zip essai_oracle --count 2
```

L’option --coverage ajoute les prévisions GARCH et les comparaisons historiques. Elle peut prendre plusieurs minutes.

## État de validation

Sur la copie dc6334c, sept tests passent. Le rejeu du scénario 1 donne 235 décisions et 1 386 rendements journaliers, MASI inclus. Les paramètres et la politique de suspension des ordres restent provisoires. Le HMM sert à la justification, sans modulation automatique des seuils. L'expérience à six stratégies avec LLM seul, la calibration finale et la validation sur de nouvelles familles ne sont pas terminées. Les données de marché et les clés restent hors dépôt.
