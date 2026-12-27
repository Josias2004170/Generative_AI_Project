# Projet EMI - IA Générative pour Sélection de Portefeuilles

## Équipe

- **Djagbare** - Simulation de marchés synthétiques (moi)
- **Rabab** - Agents prédictifs, backtest
- **Inas** - Risque, optimisation

## Structure du projet

```
IA_Générative_projet/
├── contracts/              # Schémas communs et validation
│   └── schemas.py
├── djagbare/              # Module Djagbare (simulation)
│   ├── config.py         # Configuration
│   ├── simulation.py     # GBM multivarié
│   ├── fundamentals.py   # Fondamentaux synthétiques
│   ├── news.py           # Actualités synthétiques
│   ├── main.py           # Script principal
│   ├── deliver_to_team.py  # Livraison des données observables
│   ├── deliver_to_inas.py  # Livraison des données oracle
│   ├── oracle.py         # Données oracle
│   ├── calibration_config.json
│   └── README.md
├── data/
│   ├── raw/              # Données réelles (à remplir)
│   └── hidden/           # Données privées (régimes, labels, mapping)
├── delivery/             # Fichiers à livrer à Rabab
└── docs/                 # Documentation
```

## Étape 1 - Complétée ✓ (v2 avec corrections)

### Modules livrés

1. **Schémas de validation** (`contracts/schemas.py`)
   - Validation Pydantic 2 (field_validator)
   - Contraintes : prix > 0, probabilités dans [0,1], actifs valides
   - Accepte les noms masqués (Actif_01 à Actif_10)

2. **Simulation GBM** (`djagbare/simulation.py`)
   - Mouvement brownien géométrique multivarié
   - Régimes de Markov (bull, bear, crisis)
   - Corrélations dépendantes du régime
   - 100 scénarios de 252 séances de trading (sans week-ends)
   - Colonne split explicite (calibration/validation)

3. **Fondamentaux** (`djagbare/fundamentals.py`)
   - Valeur fondamentale, ROE, debt ratio
   - Mise à jour tous les ~20 séances
   - fair_value : observation bruitée d'une valeur cachée vers laquelle le prix revient
   - ROE et debt_ratio propres à l'actif, faiblement liés au régime retardé

4. **Actualités** (`djagbare/news.py`)
   - Titres selon le régime
   - Fausses nouvelles (5%)
   - Nouvelles trompeusement positives (8%) - templates plus subtiles
   - Titres ambigus (15%)

5. **Données pour Inas** (`djagbare/oracle.py`)
   - Métadonnées des scénarios (type, split)
   - Données pour l'oracle (rendements espérés, covariances)
   - Matrices de covariance dépendantes du régime

### Corrections apportées (v2)

1. **Suppression de la colonne regime** de prices.csv (plus de fuite de données)
2. **Correction des schémas Pydantic 2** (Asset.validate remplacé par field_validator)
3. **Mapping des noms déplacé** vers data/hidden/asset_mapping.json (vrai privé)
4. **Dates corrigées** pour exclure les week-ends (jours de trading uniquement)
5. **Fondamentaux rendus prédictifs** (fair_value corrélé aux rendements futurs)
6. **News trompeuses moins évidentes** (templates plus subtiles)
7. **Colonne split ajoutée** à tous les fichiers (calibration/validation explicite)

### Corrections apportées (v3)

1. **Fuite du futur supprimée** : `fair_value` n'utilise plus le prix à 5 séances
2. **Régime moins révélé** par `roe`, `debt_ratio` et le ton des titres
3. **MASI ajouté** à prices.csv (équipondéré, provisoire)
4. **regimes.csv retiré** de la livraison
5. **Split ajouté** à news.csv
6. **Correspondance des actifs** retirée du code et de la documentation

### Fichiers générés

- `djagbare/prices.csv` - Prix (sans régime, avec split)
- `djagbare/fundamentals.csv` - Fondamentaux (avec split)
- `djagbare/news.csv` - Actualités (noms masqués)
- `djagbare/scenario_metadata.csv` - Métadonnées des scénarios (pour Inas)
- `djagbare/oracle_data.csv` - Données pour l'oracle (pour Inas)
- `data/hidden/true_regimes.csv` - Régimes vrais (privé)
- `data/hidden/news_labels.csv` - Labels des news (privé)
- `data/hidden/asset_mapping.json` - Correspondance des noms (privé)

### Livraison à l'équipe

Les fichiers sont prêts dans les dossiers `delivery/` (pour toute l'équipe) et `delivery_inas/` (pour Inas uniquement) :

```bash
python -m djagbare.deliver_to_team
python -m djagbare.deliver_to_inas
```

Contenu du dossier delivery (pour toute l'équipe) :
- `prices.csv` - Simulations des prix
- `fundamentals.csv` - Fondamentaux
- `news.csv` - Actualités (avec split)
- `calibration_config.json` - Configuration (sans mapping)
- `README_RABAB.md` - Instructions pour Rabab

## Configuration par défaut

- **100 scénarios** de 252 séances de trading
- **Date de début** : 2027-01-04 (lundi)
- **10 actifs** : AGRO, ASSUR, B-MC, BANK, CHIM, DISTR, IMMOB, L-SI, MINES, TCOM
- **Split** : 70% calibration, 30% validation (colonne split explicite)
- **Horizon** : 5 séances
- **Graine aléatoire** : 42

## Correspondance privée (noms exportés)

La correspondance est stockée dans `data/hidden/asset_mapping.json` (privé, non livré).

Elle est tirée au hasard au premier lancement ; ne jamais la recopier dans le code ou la documentation.

## Installation

```bash
pip install -r requirements.txt
```

## Utilisation

### Générer les données

```bash
python -m djagbare.main
```

### Préparer la livraison à l'équipe

```bash
python -m djagbare.deliver_to_team
```

## Prochaines étapes

- [ ] Étape 2 : GARCH(1,1) Student-t
- [ ] Étape 3 : Sauts de Merton
- [ ] Étape 4 : Scénarios de stress
- [ ] Étape 5 : Analyse réalisme (comparaison réel/synthétique)
- [x] Étape 6 : HMM macro et `delivery/regime_probabilities.csv`
- [x] Étape 7 : Calibration directionnelle

### HMM et calibration directionnelle

Générer les probabilités filtrées des régimes depuis les seuls prix publics
(l'entraînement du HMM n'utilise que les observations `calibration`) :

```bash
python -m djagbare.hmm
```

Le résultat `delivery/regime_probabilities.csv` contient `scenario_id`, `date`,
`p_bull`, `p_bear` et `p_crisis`. Chaque ligne est une distribution normalisée;
les probabilités sont filtrées, pas lissées avec les dates futures.
Les émissions sont estimées sur `calibration`; la matrice de transition et la
probabilité initiale uniforme reprennent la configuration publique du simulateur.

`main.py` de Rabab applique la calibration directement. Pour comparer Platt et isotonic,
à partir de `data/exchange/predictions.csv` (`scenario_id`, `date`,
`asset`, `agent`, `p_up`, `split`) :

```bash
python -m djagbare.calibration --predictions data/exchange/predictions.csv
```

Les paramètres Platt et isotonic sont ajustés sur le split `calibration`.
Les prédictions de calibration exportées sont hors-fold, groupées par scénario;
les métriques finales sont calculées sur `validation`. Les étiquettes directionnelles
sont calculées à l'horizon configuré (5 séances par défaut), sans inclure les
observations dont l'horizon traverse la frontière entre les splits. Les sorties sont
`delivery/calibrated_predictions.csv` et `delivery/calibration_metrics.json`.

## Équations (Étape 1)

### GBM

```
S_{t+1} = S_t * exp((μ_t - 0.5 * σ_t^2) * dt + σ_t * sqrt(dt) * Z_t)
```

### Chaîne de Markov

```
P(R_{t+1} = j | R_t = i) = T_{ij}
```

### Corrélations

```
Σ_t = (1 - ρ_t)I + ρ_tJ + ε
```

En crise : ρ_t = 0.7, sinon ρ_t = 0.3

## À confirmer avec l'équipe

- [x] Corrections suite à la revue de Rabab
- [ ] Nombre de scénarios (100 par défaut)
- [ ] Horizon (5 séances par défaut)
- [ ] Actifs à inclure
- [ ] Emplacement des fichiers de sortie
