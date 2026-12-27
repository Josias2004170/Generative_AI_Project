# Module Djagbare - Simulation de Marchés Synthétiques

## Vue d'ensemble

Ce module génère des données de marché synthétiques pour le projet EMI d'IA générative sur la sélection de portefeuilles.

## Fichiers livrés (Étape 1)

1. **prices.csv** - Prix synthétiques et MASI
2. **fundamentals.csv** - Fondamentaux synthétiques
3. news.csv - Actualités synthétiques
4. **data/hidden/true_regimes.csv** - Vrais régimes (privé)
5. **data/hidden/news_labels.csv** - Labels des news (privé)

## Configuration par défaut

- **100 scénarios** de 252 séances (~1 an de trading)
- **Date de début** : 2027-01-04
- **10 actifs** : AGRO, ASSUR, B-MC, BANK, CHIM, DISTR, IMMOB, L-SI, MINES, TCOM
- **Split** : 70% calibration, 30% validation
- **Horizon** : 5 séances

La correspondance entre noms réels et noms masqués est privée : elle est tirée au hasard au
premier lancement et enregistrée dans `data/hidden/asset_mapping.json` (ignoré par Git).

## Équations

### 1. Mouvement Brownien Géométrique (GBM)

Le prix d'un actif suit :

```
dS_t = μ_t S_t dt + σ_t S_t dW_t
```

Forme discrétisée pour une séance :

```
S_{t+1} = S_t * exp((μ_t - 0.5 * σ_t^2) * dt + σ_t * sqrt(dt) * Z_t)
```

où :
- `S_t` : Prix à l'instant t
- `μ_t` : Dérive (dépend du régime)
- `σ_t` : Volatilité (dépend du régime)
- `dt` : Pas de temps (1 séance)
- `Z_t` ~ N(0, Σ_t) : Vecteur normal corrélé

### 2. Chaîne de Markov pour les Régimes

Les régimes (bull, bear, crisis) suivent une chaîne de Markov :

```
P(R_{t+1} = j | R_t = i) = T_{ij}
```

où `T` est la matrice de transition :

```
T = [[0.95, 0.04, 0.01],    # bull → bull, bear, crisis
     [0.03, 0.96, 0.01],    # bear → bull, bear, crisis
     [0.02, 0.03, 0.95]]    # crisis → bull, bear, crisis
```

### 3. Corrélations Dépendantes du Régime

La matrice de corrélation Σ_t dépend du régime :

```
Σ_t = (1 - ρ_t)I + ρ_tJ + ε
```

où :
- `ρ_t` : Corrélation de base (0.3) ou en crise (0.7)
- `I` : Matrice identité
- `J` : Matrice de 1
- `ε` : Bruit gaussien pour éviter la structure parfaite

En crise, les corrélations sont plus fortes (effet de contagion).

### 4. Valeur fondamentale cachée

```
log V_t = log V_{t-1} + dérive_t + σ_V * e_t
log P_t = log P_{t-1} + r_t + κ * (log V_{t-1} - log P_{t-1})
fair_value_t = V_t * exp(bruit)
```

Le prix revient lentement vers V (κ = 0.02) : `fair_value` est informatif sans jamais lire
un prix futur.

### 5. Paramètres par Régime

| Régime | μ (dérive) | σ (volatilité) |
|--------|-----------|----------------|
| bull   | 0.001     | 0.012          |
| bear   | -0.0005   | 0.018          |
| crisis | -0.002    | 0.035          |

## Structure des fichiers

### prices.csv
```
scenario_id, date, asset, price, split
1, 2027-01-04, Actif_01, 98.45, calibration
1, 2027-01-04, MASI, 100.00, calibration
...
```

### fundamentals.csv
```
scenario_id, available_at, asset, fair_value, roe, debt_ratio, split
1, 2027-01-04, Actif_01, 100.20, 0.15, 0.45, calibration
...
```

### news.csv
```
scenario_id, available_at, asset, headline, split
1, 2027-01-04, Actif_01, Actif_01 enregistre une forte croissance, calibration
...
```

## Installation

```bash
pip install -r requirements.txt
```

## Exécution

```bash
python -m djagbare.main
```

## À confirmer avec l'équipe

- [ ] Nombre de scénarios (100 par défaut)
- [ ] Horizon (5 séances par défaut)
- [ ] Actifs à inclure
- [ ] Correspondance privée des noms
- [ ] Emplacement des fichiers de sortie

## Prochaines étapes

- [ ] Étape 2 : GARCH(1,1) Student-t
- [ ] Étape 3 : Sauts de Merton
- [ ] Étape 4 : Scénarios de stress
- [ ] Étape 5 : Analyse réalisme (comparaison réel/synthétique)
- [x] Étape 6 : Agent macro HMM (`delivery/regime_probabilities.csv`)
- [ ] Étape 7 : Calibration directionnelle

## HMM et calibration directionnelle

Le HMM gaussien utilise les rendements agrégés des prix publics, ajuste ses
paramètres uniquement sur les séances `calibration` et filtre les probabilités
dans l'ordre chronologique. Il reprend la matrice de transition déclarée dans la
configuration publique du simulateur :

```bash
python -m djagbare.hmm
```

Le calibrateur nécessite le fichier de prédictions produit par Rabab :

```bash
python -m djagbare.calibration
```

Il compare Platt et isotonic, écrit les prédictions calibrées et les scores
Brier/log-loss de validation. Sans `delivery/predictions.csv`, la calibration
ne peut pas produire de résultats réels.
