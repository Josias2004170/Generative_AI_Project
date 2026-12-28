# Module Rabab : agents, intervalles et backtest

```bash
pip install -r requirements.txt
python -m djagbare.main && python -m djagbare.deliver_to_team   # données
python -m djagbare.hmm                                           # régimes (HMM)
python main.py --jobs 3                                          # chaîne complète
python -m pytest tests                                           # tests
```

| Fichier | Rôle |
|---|---|
| `data.py` | Contrôle des CSV et `observe(t)` : seulement l'information disponible en t |
| `agents.py` | Agents technique, fondamental, sentiment ; `p_up`, `q`, `sigma`, intervalle à 90 % |
| `llm_only.py` | Stratégie « LLM seul », indépendante du fournisseur |
| `ollama.py` | Client Ollama : modèle local et gratuit |
| `backtest.py` | Rééquilibrage tous les 5 jours, poids appliqués à partir de t+1, coûts |
| `evaluate.py` | AUC, Brier, couverture, résumé du backtest |
| `doubles.py` | Portefeuille équipondéré, référence commune |

## LLM seul

```bash
ollama pull llama3.2:3b     # gratuit, local, environ 2 Go
python main.py --jobs 4 --llm rabab.ollama:complete --llm-scenarios 1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,20,22,26,29,32
```

Prévoir environ 3 Go de RAM libre. Le modèle décide seulement sur la validation : 16 appels par scénario. Il achète donc son
portefeuille au début de la validation, coût compris. Comparer avec `ecart_reference`, calculé
sur les mêmes scénarios. Les réponses sont gardées dans `data/llm_cache/` : relancer ne refait
pas les appels. Autre modèle : variable
`OLLAMA_MODEL`.

Le LLM est limité à 20 scénarios, car il est lent (8 à 15 minutes par scénario). Ils ont été choisis
sur leur type, pas sur les résultats : les premiers identifiants de chaque type, à peu près dans les proportions des
100 scénarios (12 crises courtes, 6 normaux, 2 crises longues). Les six stratégies se comparent sur ces
20 scénarios. Le LLM ne passe pas par le contrôle du risque.

## Interface de démonstration

```bash
pip install -r requirements.txt -r app/requirements.txt
streamlit run app/streamlit_app.py   # depuis la racine, après main.py
```

Elle lit seulement les CSV de `delivery/` et `data/exchange/`. Une nouvelle stratégie y apparaît
dès que `main.py` est relancé.

## Fichiers produits (`data/exchange/`)

- Vers Djagbare : `predictions.csv` (probabilités brutes) et `direction_labels.csv`
- Vers Inas : `views_exchange.csv`, `weights_exchange.csv`, `decisions_exchange.csv`, `backtest_returns.csv`

## Choix méthodologiques

- Les agents apprennent sur la calibration seulement. Les dates dont l'étiquette à 5 séances
  déborde sur la validation sont exclues.
- Les prévisions du split calibration viennent d'une validation croisée par scénario : Djagbare
  calibre donc sur des prévisions hors échantillon.
- `confidence` = probabilité calibrée du sens prévu. Pour Ω, utiliser `sigma`.
- `sigma` est en rendement à 5 séances, et suit la volatilité récente de chaque actif.
- Coût par défaut : 10 points de base par unité de rotation (achats + ventes).
- Paramètres fixés sur la calibration, avant la validation : tau = 1, delta = 2,5, seuils de risque × 1,25
  (VaR 6,25 %, CVaR 9,375 %, volatilité 5 %) et 50 000 simulations. Ils ne changent plus.

## Intégration

Les points de branchement sont regroupés dans `pipeline()` de `main.py` ; signatures dans
`contracts/interfaces.py`.

- Djagbare (branché) : HMM via `delivery/regime_probabilities.csv`, calibration Platt gelée
  (`FrozenCalibrator`)
- Inas (branché) : portefeuilles et double veto du dossier `inas/`, exécutés par `inas/moteur.py`.
  Signature : `construct(obs, views, h, regime) -> Decision(weights, veto, justification)`.
  `regime` a été ajouté à la signature du contrat pour permettre le veto en crise.

Après un double veto, aucun ordre n'est passé : les positions sont conservées, ou le capital reste
en liquidités (ligne `CASH` de `weights_exchange.csv`). Règle validée avec Inas.
