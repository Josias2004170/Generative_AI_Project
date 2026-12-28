# Validation des portefeuilles · Règle C

Les rendements nets couvrent 76 séances. Le MASI sert de référence dans les deux tableaux.

| Échantillon | BL calibré | BL brut | LLM seul | MASI |
|---|---:|---:|---:|---:|
| [100 scénarios, cinq stratégies](scenarios_100/tableaux/01_performances_validation.csv) | 6,866 % | 6,895 % | Non évalué | −1,631 % |
| [20 scénarios, six stratégies](scenarios_20/tableaux/02_indicateurs_financiers.csv) | 5,664 % | 5,617 % | −3,748 % | −3,091 % |

Le classement des deux variantes Black-Litterman s’inverse selon l’échantillon. Les [tests appariés sur 100 scénarios](scenarios_100/tableaux/06_tests_statistiques.csv) ne détectent pas de différence au seuil de 5 %. Les 20 scénarios forment un sous-ensemble comprenant 12 crises courtes, 6 marchés normaux et 2 crises longues. Les régimes persistants haussier et baissier sont absents.

![Six stratégies et indice](scenarios_20/figures/01_Comparaison_six_strategies.png)

## Protocole

- Paramètres figés avant validation, τ = 1 et δ = 2,5. Seuils à cinq séances de 6,25 % pour la VaR, 9,375 % pour la CVaR et 5 % pour la volatilité. Prévisions GARCH avec 50 000 simulations. Coût de 10 points de base par unité de rotation.
- Chaque scénario comprend 16 décisions affectant la validation, dont celle du 6 septembre 2027. Sur 1 600 décisions BL calibré, 294 doubles vetos ont bloqué les transactions. Le taux atteint 70,07 % en régime de crise selon le HMM.
- Llama 3.2 3B sous Ollama, température 0 et graine 42. Le modèle démarre sans positions et paie le coût initial. Aucun veto ni plafond de 30 % ne lui est appliqué. Sur 320 réponses, 319 ont nécessité une normalisation et cinq allocations dépassent le plafond. Cette asymétrie limite la comparaison.
- L’oracle rétrospectif connaît les rendements futurs réalisés. Il maximise le rendement brut de chaque intervalle avec un plafond de 30 %, puis les coûts sont déduits. Il ne garantit pas le meilleur rendement net global. Les regrets sont en points de pourcentage.
- La validation porte sur les dernières séances des mêmes trajectoires. Elle ne démontre pas une généralisation à des scénarios entièrement nouveaux.

## Vérification

Depuis la racine du dépôt, avec NumPy et pandas installés, lancer `python validation_inas/verifier.py`. Ce contrôle compare les agrégats aux CSV détaillés et vérifie les décisions sans réexécuter le backtest.

Le [notebook Colab](Inas_Colab.ipynb) reprend le carnet complet sans sorties. Pour reproduire uniquement les sections 15 à 18, charger successivement `resultats_finaux_inas.zip`, `livraison_inas.zip`, puis `resultats_finaux_inas_v2.zip`. À la section 18, réimporter `Validation_Inas_Regle_C.zip` généré à la section 17. Les archives sources restent externes. Les CSV et figures peuvent se consulter directement.
