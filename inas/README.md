# Construction des portefeuilles et gestion du risque

Le module `inas` fournit les constructeurs Markowitz, Risk Parity et Black-Litterman avec confiances brutes ou calibrées. Il contrôle le risque des allocations proposées et évalue un portefeuille de variance minimale (GMV) en cas de veto. Le MASI sert de référence et ne reçoit aucun poids.

## Configuration finale de validation

Les paramètres ont été fixés avant la validation hors échantillon. La règle C conserve le mécanisme de double veto et multiplie les trois seuils initiaux par 1,25.

| Paramètre | Valeur retenue |
|---|---:|
| Incertitude sur les rendements d’équilibre (τ) | 1 |
| Aversion au risque Black-Litterman (δ) | 2,5 |
| Horizon du contrôle | 5 séances |
| VaR à 95 % maximale | 6,25 % |
| CVaR à 95 % maximale | 9,375 % |
| Volatilité maximale sur 5 séances | 5 % |
| Simulations Monte-Carlo par prévision GARCH | 50 000 |
| Poids maximal par actif pour les constructeurs Inas | 30 % |
| Coût par unité de rotation | 10 points de base |

Les seuils restent fixes quel que soit le régime HMM. Le [guide d’intégration](INTEGRATION.md) détaille les décisions, le traitement du double veto et les conventions de calcul.

## Vérification depuis la racine du dépôt

Utiliser Python 3.11 ou 3.12.

```bash
python -m pip install -r requirements.txt -r app/requirements.txt pytest
python validation_inas/verifier.py
python -m pytest -q
```

Le premier script vérifie la cohérence des tableaux enregistrés. Certains tests peuvent être ignorés lorsque les données externes sont absentes. Les données nécessaires à l’interface sont distribuées séparément par l’équipe. Conserver les paramètres et les données de référence pour reproduire les résultats publiés.

## Résultats et périmètres

- [Validation sur 100 scénarios](../validation_inas/scenarios_100/) — équipondération, Markowitz, Risk Parity, BL brut et BL calibré, avec le MASI comme référence.
- [Comparaison sur 20 scénarios communs](../validation_inas/scenarios_20/) — les cinq stratégies précédentes et le LLM seul, avec le MASI comme référence.
- [Notebook de validation](../validation_inas/Inas_Colab.ipynb) — les sections 15 à 18 regroupent les analyses finales.
- [Calibration initiale sous la règle A](../analyses_inas_regle_a/) — la grille de 25 couples et le diagnostic sur cinq scénarios documentent une étape antérieure. La sélection finale a intégré des valeurs de τ plus élevées sous la règle C.

## Organisation du module

- `black_litterman.py`, `portfolio_optimizer.py` et `risk_agent.py` regroupent les modèles, l’optimisation et les mesures de risque.
- `constructeurs.py`, `moteur.py` et `replay.py` relient les décisions au moteur de simulation.
- `historical.py`, `backtesting.py`, `coverage.py`, `evaluation.py` et `run.py` documentent les études antérieures. Le calendrier de l’étude synthétique initiale diffère de celui de la validation finale.
