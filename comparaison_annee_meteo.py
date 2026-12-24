"""Erreurs de prédiction sur TOUTE l'année 2024 : LightGBM en météo prévue
(TIGGE ou Open-Meteo) contre la prévision RTE J-1.

Modèles (mêmes réglages que train_lightgbm.py, arrêt anticipé sur 2024) :
  T : entraîné en météo prévue TIGGE 2022-23 (modèle retenu) ;
  M : entraîné en météo mesurée (pour mémoire).
Météo 2024 donnée en entrée, sur toutes les heures :
  TIGGE      : TIGGE, trous (mai) comblés par Open-Meteo ;
  Open-Meteo : Open-Meteo (Neon), 1-18 janvier comblés par TIGGE.
Scores sur les heures 2024 où la conso et la prévision RTE existent.
2025 n'est pas lue.

Lancer : .venv/bin/python comparaison_annee_meteo.py
Sorties : resultats/comparaison_annee_meteo.csv,
          resultats/predictions_annee_meteo.parquet (pour les figures),
          figures/lightgbm_17_annee_meteo_par_mois.png
"""

import warnings

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import train_lightgbm as tl

warnings.filterwarnings("ignore", category=UserWarning)


def complet(p):
    return p[p.notna().all(axis=1)]


def main():
    brut = tl.charger()
    brut = brut[brut.index.year <= 2024]
    tigge = complet(tl.charger_meteo_tigge())
    openm = complet(tl.charger_meteo_prevue())
    tigge_2024 = tigge.combine_first(openm)
    openm_2024 = openm.combine_first(tigge)

    j_mes, features, cat = tl.preparer(brut.copy())
    j_tig = tl.preparer(tl.avec_meteo_prevue(
        brut, tigge_2024, annees=(2022, 2023, 2024), combler=True))[0]
    j_om = tl.preparer(tl.avec_meteo_prevue(
        tl.avec_meteo_prevue(
            brut, tigge_2024, annees=(2022, 2023), combler=True),
        openm_2024, annees=(2024,), combler=True))[0]
    j_om_mes = tl.preparer(tl.avec_meteo_prevue(
        brut, openm_2024, annees=(2024,), combler=True))[0]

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

    print("\nModèle T (train TIGGE)")
    T = fit(j_tig, j_tig)
    print("Modèle M (train mesurée)")
    M = fit(j_mes, j_om_mes)

    v = j_tig[(j_tig.index.year == 2024) & j_tig["prevision_j1_mw"].notna()]
    h = v.index
    for x in (j_om, j_om_mes):
        h = h.intersection(x.index)
    y = j_tig.loc[h, tl.TARGET_COL]
    preds = {
        "LightGBM T, météo TIGGE": T.predict(j_tig.loc[h, features]),
        "LightGBM T, météo Open-Meteo": T.predict(j_om.loc[h, features]),
        "LightGBM M, météo Open-Meteo": M.predict(j_om_mes.loc[h, features]),
        "RTE J-1": j_tig.loc[h, "prevision_j1_mw"].values,
    }
    # Prédictions et météo gardées pour les figures (figures_annee_meteo.py).
    sortie = pd.DataFrame(preds, index=h)
    sortie["reel"] = y
    sortie["temp_tigge"] = j_tig.loc[h, "temperature_c"]
    sortie["temp_openmeteo"] = j_om.loc[h, "temperature_c"]
    sortie["temp_mesuree"] = j_mes.loc[h, "temperature_c"]
    sortie.to_parquet("resultats/predictions_annee_meteo.parquet")
    lignes, par_mois = [], {}
    for nom, p in preds.items():
        p = pd.Series(np.asarray(p, float), index=h)
        e = p - y
        s = tl.scores(y, p)
        s.update(erreur_max=float(e.abs().max()),
                 p95=float(e.abs().quantile(0.95)),
                 h_sup_2gw=int((e.abs() > 2000).sum()))
        lignes.append(dict(prevision=nom, **s))
        par_mois[nom] = e.abs().groupby(
            y.index.tz_convert("Europe/Paris").month).mean()
    res = pd.DataFrame(lignes)
    print(f"\nTOUTE L'ANNÉE 2024 : {len(h)} heures "
          f"({h.min():%d/%m/%Y} -> {h.max():%d/%m/%Y})")
    print(res.round(3).to_string(index=False))
    res.to_csv("resultats/comparaison_annee_meteo.csv", index=False)
    pm = pd.DataFrame(par_mois)
    print("\nMAE par mois :\n" + pm.round(0).to_string())

    couleurs = {"LightGBM T, météo TIGGE": tl.BLEU,
                "LightGBM T, météo Open-Meteo": tl.VERT,
                "LightGBM M, météo Open-Meteo": tl.GRIS,
                "RTE J-1": tl.ORANGE}
    fig, ax = plt.subplots(figsize=(11, 4.8))
    w = 0.2
    for j, nom in enumerate(pm.columns):
        mae = res.loc[res.prevision == nom, "mae"].iloc[0]
        ax.bar(pm.index + (j - 1.5) * w, pm[nom], w, color=couleurs[nom],
               label=f"{nom} (année : {mae:.0f} MW)")
    ax.set_xticks(range(1, 13))
    ax.set_xticklabels(["janv.", "févr.", "mars", "avr.", "mai", "juin",
                        "juil.", "août", "sept.", "oct.", "nov.", "déc."])
    ax.set_ylabel("Erreur absolue moyenne (MW)")
    ax.set_title("Erreur de prévision par mois, toute l'année 2024, "
                 "météo prévue la veille")
    ax.legend(fontsize=9, loc="upper right")
    fig.savefig("figures/lightgbm_17_annee_meteo_par_mois.png")


if __name__ == "__main__":
    main()
