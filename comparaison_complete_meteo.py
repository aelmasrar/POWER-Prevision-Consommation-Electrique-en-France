"""Comparaison complète sur 2024 : modèles T et M, chaque source de météo, RTE.

Complète comparaison_annee_meteo.py, qui ne testait pas toutes les
combinaisons. Ici, chaque modèle reçoit plusieurs météos de 2024 (M + TIGGE non retenu) :
  T : entraîné en météo prévue TIGGE 2022-23 (trous comblés) ;
  M : entraîné en météo mesurée.
  Météo 2024 : TIGGE (mai comblé par Open-Meteo), Open-Meteo (1-18 janvier
  comblés par TIGGE), mesurée (référence optimiste : inconnue la veille).
Mêmes heures pour tout le monde (conso et prévision RTE présentes).
Arrêt anticipé sur 2024 comme dans comparaison_annee_meteo.py. 2025 non lue.

Lancer : .venv/bin/python comparaison_complete_meteo.py
Sortie : resultats/comparaison_complete_meteo.csv
"""

import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd

import train_lightgbm as tl

warnings.filterwarnings("ignore")
PIC, FROID = 75000, 3
SAISONS = {12: "hiver", 1: "hiver", 2: "hiver", 3: "printemps", 4: "printemps",
           5: "printemps", 6: "été", 7: "été", 8: "été", 9: "automne",
           10: "automne", 11: "automne"}


def complet(p):
    return p[p.notna().all(axis=1)]


def main():
    brut = tl.charger()
    brut = brut[brut.index.year <= 2024]
    tigge = complet(tl.charger_meteo_tigge())
    openm = complet(tl.charger_meteo_prevue())
    tigge_2024 = tigge.combine_first(openm)
    openm_2024 = openm.combine_first(tigge)

    # Jeux de données : (météo d'entraînement 2022-23, météo de 2024)
    j_mes, features, cat = tl.preparer(brut.copy())
    train_tig = tl.avec_meteo_prevue(brut, tigge_2024, annees=(2022, 2023),
                                     combler=True)
    jeux = {
        ("T", "TIGGE"): tl.avec_meteo_prevue(train_tig, tigge_2024,
                                             annees=(2024,), combler=True),
        ("T", "Open-Meteo"): tl.avec_meteo_prevue(train_tig, openm_2024,
                                                  annees=(2024,), combler=True),
        ("T", "mesurée"): train_tig,
        ("M", "Open-Meteo"): tl.avec_meteo_prevue(brut, openm_2024,
                                                  annees=(2024,), combler=True),
        ("M", "mesurée"): brut,
    }
    jeux = {k: tl.preparer(v.copy())[0] for k, v in jeux.items()}

    def fit(train_df, valid_df):
        tr = train_df[train_df.index.year <= 2023]
        va = valid_df[valid_df.index.year == 2024]
        m = lgb.LGBMRegressor(**tl.PARAMS)
        m.fit(tr[features], tr[tl.TARGET_COL],
              eval_set=[(va[features], va[tl.TARGET_COL])],
              categorical_feature=cat,
              callbacks=[lgb.early_stopping(100, verbose=False)])
        print(f"  {len(tr)} h d'entraînement, arrêt à {m.best_iteration_}")
        return m

    # Mêmes réglages que comparaison_annee_meteo.py
    print("Modèle T (train TIGGE)")
    modeles = {"T": fit(jeux[("T", "TIGGE")], jeux[("T", "TIGGE")])}
    print("Modèle M (train mesurée)")
    modeles["M"] = fit(j_mes, jeux[("M", "Open-Meteo")])

    ref = jeux[("T", "TIGGE")]
    h = ref.index[(ref.index.year == 2024) & ref["prevision_j1_mw"].notna()]
    for x in jeux.values():
        h = h.intersection(x.index)
    y = j_mes.loc[h, tl.TARGET_COL]
    temp_vraie = j_mes.loc[h, "temp_moy_24h"]

    preds = {f"LightGBM {m}, météo {meteo}":
             modeles[m].predict(jeux[(m, meteo)].loc[h, features])
             for m, meteo in jeux}
    preds["RTE J-1"] = ref.loc[h, "prevision_j1_mw"].values

    lignes, saison = [], {}
    sais = y.index.tz_convert("Europe/Paris").month.map(SAISONS)
    for nom, p in preds.items():
        p = pd.Series(np.asarray(p, float), index=h)
        e = p - y
        s = tl.scores(y, p)
        s.update(erreur_max=float(e.abs().max()),
                 p95=float(e.abs().quantile(0.95)),
                 p99=float(e.abs().quantile(0.99)),
                 h_sup_2gw=int((e.abs() > 2000).sum()),
                 h_sup_3gw=int((e.abs() > 3000).sum()),
                 mae_pics=float(e[y > PIC].abs().mean()),
                 mae_froid=float(e[temp_vraie < FROID].abs().mean()))
        lignes.append(dict(prevision=nom, **s))
        saison[nom] = e.abs().groupby(sais).mean()
    res = pd.DataFrame(lignes)
    print(f"\n2024 : {len(h)} heures, {(y > PIC).sum()} h > {PIC//1000} GW, "
          f"{(temp_vraie < FROID).sum()} h < {FROID} °C")
    print(res.round(1).to_string(index=False))
    print("\nMAE par saison :")
    print(pd.DataFrame(saison).T[["hiver", "printemps", "été", "automne"]]
          .round(0).to_string())
    res.to_csv("resultats/comparaison_complete_meteo.csv", index=False)


if __name__ == "__main__":
    main()
