# Inas · essai d’intégration pour Rabab

Base testée : branche rabab-agents-backtest, archive code_inas.zip (dc6334c). Copier le dossier inas à la racine du dépôt dans une branche de travail. Conserver les dossiers contracts et rabab d’origine. Les données sont fournies séparément. Utiliser Python 3.11 ou 3.12.

## Rejouer les vues déjà calculées

Décompresser livraison_inas.zip dans un dossier séparé, par exemple livraison_inas. À la racine du dépôt, lancer

```bash
python -m pip install -r requirements.txt -r inas/requirements.txt
python -m inas.replay livraison_inas --scenarios 1 --out essai_1
```

Choisir un dossier de sortie neuf. Le script produit daily.csv, decisions.csv et positions.csv. Il utilise uniquement delivery et data/exchange/views_exchange.csv. Il ne relance ni la calibration de Rabab ni un LLM et ne lit pas l’oracle.

## Intégration dans main.py après accord sur le double veto

Dans une copie de travail, remplacer le bloc strategies de pipeline par

```python
from inas.replay import strategies as inas_strategies
strategies = inas_strategies.copy()
```

Remplacer uniquement l’appel de run dans pipeline par

```python
from inas.moteur import run as run_inas
daily, weights, decisions = run_inas(market, BENCHMARK, views, strategies, macro, cost_bps=cost_bps)
```

Conserver le bloc llm_seul si souhaité. Les constructeurs inas.constructeurs.construct_classical (Markowitz), construct_bl (calibré), construct_raw et construct_parity prennent obs, views, h, regime. Les décisions acceptées et le repli GMV validé utilisent contracts.interfaces.Decision avec 10 poids de somme 1. Le drapeau veto indique le rejet de la proposition initiale. Le HMM est signalé dans la justification uniquement. Les seuils à cinq séances et les hyperparamètres restent provisoires.

## Double veto et limites

Ne pas brancher les constructeurs seuls dans le run d’origine. DoubleVeto est intercepté par inas.moteur, adaptation de rabab/backtest.py. Hypothèse de simulation à valider : aucune transaction, conservation des positions après dérive ou capital initial en liquidités à rendement nul. La mention VALIDATION_HUMAINE journalise une demande de revue sans simuler son acceptation. Des positions conservées peuvent rester hors limites. positions.csv décrit les positions effectives et ajoute une ligne CASH de poids 1 hors marché. Ce fichier ne doit pas alimenter tel quel un consommateur limité à dix actifs. Le MASI reste hors allocation.

Le calendrier et le turnover suivent Rabab (somme absolue achats et ventes, coût de 10 pb par unité). La dernière décision peut porter sur moins de cinq séances réalisées. Écarter les fenêtres tronquées ou qui traversent les splits pour tester la VaR à cinq séances. Ce test technique ne valide ni les seuils, ni les résultats financiers, ni l’absence de biais dans la calibration amont.
