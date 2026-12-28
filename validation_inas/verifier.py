"""Exécuter avec Python, pandas et NumPy depuis tout répertoire."""
from pathlib import Path
import pandas as pd
import numpy as np

root = Path(__file__).resolve().parent

def lire(n, i):
    dossier = root / f"scenarios_{n}" / "tableaux"
    return pd.read_csv(next(dossier.glob(f"{i:02d}_*.csv")))

for n, i, col, k in [(100, 10, "strategie", 6), (20, 7, "Stratégie", 7)]:
    df = lire(n, i)
    assert len(df) == n*k and df.scenario_id.nunique() == n
    assert not df.duplicated(["scenario_id", col]).any()
    assert df.groupby(col).size().eq(n).all()
    oracle = lire(n, i-1).set_index("scenario_id")["Rendement oracle"]
    np.testing.assert_allclose(df.scenario_id.map(oracle), df["Rendement oracle"])
    regret = 100*(df["Rendement oracle"]-df.rendement_net)
    np.testing.assert_allclose(regret, df["Regret (pts)"])
    perf = lire(n, 1).set_index(col)
    for src, dest, factor in [("sharpe","Sharpe",1),("rendement_net","Rendement net (%)",100)]:
        means = df.groupby(col)[src].mean()*factor
        np.testing.assert_allclose(means, perf.loc[means.index, dest])
    avg = regret.groupby(df[col]).mean()
    np.testing.assert_allclose(avg, lire(n,i+1).set_index(col).loc[avg.index,"Regret moyen"])
    print(n, "scénarios vérifiés, MASI compris")

d = lire(100,2)
assert len(d)==6400 and d.groupby(["scenario_id","strategy"]).date.nunique().eq(16).all()
bl = d[d.strategy=="BL calibré"]
assert len(bl)==1600 and (bl.Statut=="Double veto").sum()==294
assert bl.loc[bl.Statut=="Double veto","turnover"].eq(0).all()
llm = lire(20,5)
assert len(llm)==320 and not llm.reponse_invalide.any()
assert set(llm.scenario_id)==set(lire(20,9).scenario_id)
assert (~np.isclose(llm.somme_donnee,1)).sum()==319
print("Décisions vérifiées")
