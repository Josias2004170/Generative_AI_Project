from pathlib import Path
import numpy as np
import pandas as pd

base = Path("analyses_inas_regle_a")
if not base.is_dir():
    base = Path(".")
tables = base / "tableaux"
df = pd.read_csv(tables / "01_calibration_complete.csv")
ranking = pd.read_csv(tables / "02_classement_final.csv")
scores = df.pivot(index="scenario_id", columns=["Tau", "Delta"], values="Sharpe")
assert scores.shape == (100, 25) and np.isfinite(scores.to_numpy()).all()
means = scores.mean().sort_values(ascending=False)
saved = ranking.set_index(["Tau", "Delta"])["Sharpe"]
assert means.index.equals(saved.index) and np.allclose(means, saved)
print("Classement vérifié sur les 100 scénarios")
print(ranking.head(3).to_string(index=False))
