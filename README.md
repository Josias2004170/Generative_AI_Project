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
│   ├── deliver_to_rabab.py # Livraison à Rabab
│   ├── calibration_config.json
│   └── README.md
├── data/
│   ├── raw/              # Données réelles (à remplir)
│   └── hidden/           # Données privées (régimes, labels)
├── delivery/             # Fichiers à livrer à Rabab
└── docs/                 # Documentation
```

## Étape 1 - Complétée ✓

### Modules livrés

1. **Schémas de validation** (`contracts/schemas.py`)
   - Validation Pydantic pour tous les types de données
   - Contraintes : prix > 0, probabilités dans [0,1], actifs valides

2. **Simulation GBM** (`djagbare/simulation.py`)
   - Mouvement brownien géométrique multivarié
   - Régimes de Markov (bull, bear, crisis)
   - Corrélations dépendantes du régime
   - 100 scénarios de 252 séances

3. **Fondamentaux** (`djagbare/fundamentals.py`)
   - Valeur fondamentale, ROE, debt ratio
   - Mise à jour tous les ~20 séances

4. **Actualités** (`djagbare/news.py`)
   - Titres selon le régime
   - Fausses nouvelles (5%)
   - Nouvelles trompeusement positives (8%)
   - Titres ambigus (15%)

### Fichiers générés

- `djagbare/prices.csv` - Prix avec régimes
- `djagbare/fundamentals.csv` - Fondamentaux
- `djagbare/news.csv` - Actualités (noms masqués)
- `data/hidden/true_regimes.csv` - Régimes vrais (privé)
- `data/hidden/news_labels.csv` - Labels des news (privé)

### Livraison à Rabab

Les fichiers sont prêts dans le dossier `delivery/` :

```bash
python -m djagbare.deliver_to_rabab
```

Contenu du dossier delivery :
- `prices.csv` - Simulations des prix
- `fundamentals.csv` - Fondamentaux
- `news.csv` - Nouveaux régimes (actualités)
- `regimes.csv` - Régimes de marché (référence)
- `calibration_config.json` - Configuration
- `README_RABAB.md` - Instructions pour Rabab

## Configuration par défaut

- **100 scénarios** de 252 séances
- **Date de début** : 2027-01-04
- **10 actifs** : AGRO, ASSUR, B-MC, BANK, CHIM, DISTR, IMMOB, L-SI, MINES, TCOM
- **Split** : 70% calibration, 30% validation
- **Horizon** : 5 séances
- **Graine aléatoire** : 42

## Correspondance privée (noms exportés)

| Nom réel | Nom exporté |
|----------|-------------|
| AGRO     | Actif_01    |
| ASSUR    | Actif_02    |
| B-MC     | Actif_03    |
| BANK     | Actif_04    |
| CHIM     | Actif_05    |
| DISTR    | Actif_06    |
| IMMOB    | Actif_07    |
| L-SI     | Actif_08    |
| MINES    | Actif_09    |
| TCOM     | Actif_10    |

## Installation

```bash
pip install -r requirements.txt
```

## Utilisation

### Générer les données

```bash
python -m djagbare.main
```

### Préparer la livraison à Rabab

```bash
python -m djagbare.deliver_to_rabab
```

## Prochaines étapes

- [ ] Étape 2 : GARCH(1,1) Student-t
- [ ] Étape 3 : Sauts de Merton
- [ ] Étape 4 : Scénarios de stress
- [ ] Étape 5 : Analyse réalisme (comparaison réel/synthétique)
- [ ] Étape 6 : Agent macro HMM
- [ ] Étape 7 : Calibration directionnelle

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

- [ ] Nombre de scénarios (100 par défaut)
- [ ] Horizon (5 séances par défaut)
- [ ] Actifs à inclure
- [ ] Correspondance privée des noms
- [ ] Emplacement des fichiers de sortie
