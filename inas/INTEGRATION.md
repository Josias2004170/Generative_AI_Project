# Intégration des constructeurs et de l’agent de risque

La configuration finale de la règle C est consignée dans le [README du module](README.md#configuration-finale-de-validation). Le projet intègre les constructeurs dans le backtesting commun. La vérification des résultats existants ne nécessite aucune modification de `main.py` ni aucune régénération des données.

## Interface

Les fonctions de `inas.constructeurs` reçoivent les arguments `obs, views, h, regime`.

| Fonction | Stratégie |
|---|---|
| `construct_classical` | Markowitz |
| `construct_parity` | Risk Parity |
| `construct_raw` | Black-Litterman avec probabilités brutes |
| `construct_bl` | Black-Litterman avec probabilités calibrées |

L’horizon est de cinq séances. Pour Black-Litterman, les 30 vues couvrent dix actifs et trois agents à la même date de décision. Les deux variantes utilisent τ = 1 et δ = 2,5. Les probabilités HMM contextualisent la décision sans modifier les seuils.

## Contrôle du risque et règle C

Les limites sur cinq séances sont de 6,25 % pour la VaR à 95 %, 9,375 % pour la CVaR à 95 % et 5 % pour la volatilité. Les prévisions GARCH Student-t utilisent 50 000 simulations Monte-Carlo. Le moteur recourt à une approximation normale lorsque l’historique compte moins de 60 rendements ou que l’estimation GARCH échoue.

| Situation | Traitement |
|---|---|
| Allocation initiale conforme | Exécution des poids proposés, avec `veto=False`. |
| Veto initial et GMV conforme | Exécution du GMV, avec `veto=True` pour tracer le refus initial. |
| Double veto | Aucun ordre. Le journal indique `VALIDATION_HUMAINE` et la rotation est nulle. |

Les allocations exécutables renvoient un objet `contracts.interfaces.Decision` avec dix poids dont la somme vaut 1. En cas de double veto, le moteur intercepte `DoubleVeto` et conserve les positions après dérive. Avant tout investissement, le capital reste en liquidités à rendement nul. Le journal signale la demande de revue humaine sans présumer d’une approbation. Les positions conservées peuvent encore dépasser les limites.

## Calendrier et coûts

Les 16 dernières décisions par scénario agissent sur les 76 séances de validation. La première est prise le 6 septembre 2027, à la clôture de la calibration, pour application le 7 septembre. Pour les décisions et la rotation, retenir ces 16 dates par scénario et stratégie. Pour les rendements, utiliser les séances marquées `validation`.

La rotation est la somme des écarts absolus entre poids cibles et poids après dérive. Le coût de 10 points de base par unité de rotation est imputé à la première séance suivant la décision. Pour les tests de couverture de la VaR à cinq séances, exclure les horizons incomplets ou qui traversent la séparation entre calibration et validation.

Le LLM seul est évalué sur 20 scénarios communs. Il démarre en liquidités, paie le coût initial et ne passe ni par le veto ni par le plafond de 30 % des constructeurs Inas.

## Rejeu technique facultatif

Pour contrôler les constructeurs avec les vues existantes, utiliser la livraison déjà extraite hors du dépôt. Depuis la racine, indiquer le répertoire contenant `delivery/` et `data/exchange/views_exchange.csv`, puis choisir un dossier de sortie neuf.

```bash
python -m inas.replay ../livraison_inas --scenarios 1 --out essai_1
```

Ce rejeu utilise les vues fournies, sans entraîner les agents ni appeler le LLM. Il écrit `daily.csv`, `decisions.csv` et `positions.csv`. Une ligne `CASH` de poids 1 peut représenter les liquidités. Le MASI reste hors allocation. Les informations futures de l’oracle sont réservées au calcul rétrospectif du regret.
