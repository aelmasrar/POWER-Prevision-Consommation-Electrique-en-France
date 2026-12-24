"""Validation glissante sur 3 ans, en météo PRÉVUE (TIGGE).

Mêmes plis que experiences_lightgbm.py :
  pli 1 : entraînement <= 2021, validation 2022
  pli 2 : entraînement <= 2022, validation 2023
  pli 3 : entraînement <= 2023, validation 2024
Deux modèles, réglages de train_lightgbm.PARAMS :
  T : météo prévue TIGGE dans l'entraînement dès qu'elle existe (2022+),
      trous comblés (Open-Meteo en 2024, mesurée avant) ;
  M : entraînement en météo mesurée.
Validation : météo prévue TIGGE pour les deux (Open-Meteo en mai 2024),
arrêt anticipé sur l'année validée. Scores sur les heures où une vraie
prévision existe et où RTE J-1 existe. 2025 n'est jamais lue.
Au pli 1, T n'a aucune prévision dans son entraînement : T = M.

Lancer : .venv/bin/python glissante_meteo_prevue.py
Sortie : resultats/glissante_meteo_prevue.csv
"""

import warnings

import lightgbm as lgb
import pandas as pd

import train_lightgbm as tl

warnings.filterwarnings("ignore", category=UserWarning)
PLIS = [(2021, 2022), (2022, 2023), (2023, 2024)]


def main():
    brut = tl.charger()
    brut = brut[brut.index.year <= 2024]
    prevue = tl.meteo_tigge_comblee()
    vraie = prevue.index                       # heures avec vraie prévision
    mes, features, cat = tl.preparer(brut.copy())
    prev = tl.preparer(tl.avec_meteo_prevue(
        brut, prevue, annees=(2022, 2023, 2024), combler=True))[0]

    lignes = []
    for fin, an in PLIS:
        va = prev[prev.index.year == an]
        h = va.index[va.index.isin(vraie) & va["prevision_j1_mw"].notna()]
        y = va.loc[h, tl.TARGET_COL]
        for nom, src in (("T (train prévue)", prev), ("M (train mesurée)", mes)):
            tr = src[src.index.year <= fin]
            m = lgb.LGBMRegressor(**tl.PARAMS)
            m.fit(tr[features], tr[tl.TARGET_COL],
                  eval_set=[(va[features], va[tl.TARGET_COL])],
                  categorical_feature=cat,
                  callbacks=[lgb.early_stopping(100, verbose=False)])
            s = tl.scores(y, m.predict(va.loc[h, features]))
            lignes.append(dict(validation=an, modele=nom,
                               arbres=m.best_iteration_, **s))
            print(f"{an} {nom:18s} MAE {s['mae']:5.0f}  RMSE {s['rmse']:5.0f}"
                  f"  ({len(h)} h, {m.best_iteration_} arbres)", flush=True)
        s = tl.scores(y, va.loc[h, "prevision_j1_mw"])
        lignes.append(dict(validation=an, modele="RTE J-1", arbres=0, **s))
        print(f"{an} {'RTE J-1':18s} MAE {s['mae']:5.0f}  RMSE {s['rmse']:5.0f}")

    r = pd.DataFrame(lignes)
    r.to_csv("resultats/glissante_meteo_prevue.csv", index=False)
    print("\nMAE par année (MW) :")
    t = r.pivot(index="modele", columns="validation", values="mae")
    t["moyenne"] = t.mean(axis=1)
    print(t.round(0).to_string())
    print("\nRMSE par année (MW) :")
    t = r.pivot(index="modele", columns="validation", values="rmse")
    t["moyenne"] = t.mean(axis=1)
    print(t.round(0).to_string())


if __name__ == "__main__":
    main()
