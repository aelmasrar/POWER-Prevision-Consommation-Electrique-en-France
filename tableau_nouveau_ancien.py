"""Tableau final 2024 : nouveau modèle, ancien modèle, RTE J-1.

Nouveau modèle : PARAMS actuels (min_child_samples 800), entraîné en météo
  prévue TIGGE (2022-23), prédit 2024 en météo prévue TIGGE.
  Prédictions lues dans resultats/predictions_annee_meteo.parquet.
Ancien modèle : mêmes PARAMS mais min_child_samples 400, entraîné en météo
  mesurée, arrêt anticipé sur 2024 en mesurée (comme le run officiel
  d'avant). Prédit 2024 en météo mesurée (optimiste) et en Open-Meteo
  (1-18 janvier comblés par TIGGE).
Scores sur les mêmes 8 783 h de 2024 ; norme infinie = erreur absolue max.

Lancer : .venv/bin/python tableau_nouveau_ancien.py
Sorties : resultats/tableau_nouveau_ancien.csv,
          resultats/predictions_nouveau_ancien.parquet,
          figures/lightgbm_26_nouveau_ancien_mois.png,
          figures/lightgbm_27_nouveau_ancien_queue.png
"""

import warnings

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import train_lightgbm as tl

warnings.filterwarnings("ignore")


def main():
    pred = pd.read_parquet("resultats/predictions_annee_meteo.parquet")
    h = pred.index
    brut = tl.charger()
    brut = brut[brut.index.year <= 2024]
    tigge = tl.charger_meteo_tigge()
    openm = tl.charger_meteo_prevue()
    openm = openm[openm.notna().all(axis=1)].combine_first(
        tigge[tigge.notna().all(axis=1)])
    mes, features, cat = tl.preparer(brut.copy())
    om = tl.preparer(tl.avec_meteo_prevue(brut, openm, combler=True))[0]
    # Nouveau modèle réentraîné comme dans comparaison_annee_meteo.py
    # (train TIGGE 2022-23, arrêt anticipé TIGGE 2024) pour le noter aussi
    # en Open-Meteo et en météo mesurée.
    t = tigge[tigge.notna().all(axis=1)]
    tig = tl.preparer(tl.avec_meteo_prevue(
        brut, t.combine_first(openm), annees=(2022, 2023, 2024),
        combler=True))[0]
    tr_t, va_t = tig[tig.index.year <= 2023], tig[tig.index.year == 2024]
    nouveau = lgb.LGBMRegressor(**tl.PARAMS)
    nouveau.fit(tr_t[features], tr_t[tl.TARGET_COL],
                eval_set=[(va_t[features], va_t[tl.TARGET_COL])],
                categorical_feature=cat,
                callbacks=[lgb.early_stopping(100, verbose=False)])
    print(f"Nouveau modèle : arrêt à {nouveau.best_iteration_} arbres")

    tr, va = mes[mes.index.year <= 2023], mes[mes.index.year == 2024]
    ancien = lgb.LGBMRegressor(**{**tl.PARAMS, "min_child_samples": 400})
    ancien.fit(tr[features], tr[tl.TARGET_COL],
               eval_set=[(va[features], va[tl.TARGET_COL])],
               categorical_feature=cat,
               callbacks=[lgb.early_stopping(100, verbose=False)])
    print(f"Ancien modèle : arrêt à {ancien.best_iteration_} arbres")

    y = pred["reel"]
    lignes = {
        "Nouveau modèle (min 800), météo prévue TIGGE":
            pred["LightGBM T, météo TIGGE"],
        "Nouveau modèle (min 800), météo prévue Open-Meteo":
            nouveau.predict(om.loc[h, features]),
        "Nouveau modèle (min 800), météo mesurée (optimiste)":
            nouveau.predict(mes.loc[h, features]),
        "Nouveau modèle réentraîné, météo prévue TIGGE (contrôle)":
            nouveau.predict(tig.loc[h, features]),
        "Ancien modèle (min 400), météo mesurée (optimiste)":
            ancien.predict(mes.loc[h, features]),
        "Ancien modèle (min 400), météo prévue Open-Meteo":
            ancien.predict(om.loc[h, features]),
        "RTE J-1": pred["RTE J-1"],
    }
    res = []
    for nom, p in lignes.items():
        p = pd.Series(np.asarray(p, float), index=h)
        jour = (p - y).abs().groupby(h.tz_convert("Europe/Paris").date).mean()
        s = tl.scores(y, p)
        res.append(dict(modele=nom, mae=s["mae"], rmse=s["rmse"],
                        mape=s["mape"], norme_infinie=(p - y).abs().max(),
                        date_max=(p - y).abs().idxmax(),
                        pire_jour=jour.max(), date_pire_jour=jour.idxmax(),
                        biais=s["biais"],
                        n=s["n"]))
    r = pd.DataFrame(res)
    r.to_csv("resultats/tableau_nouveau_ancien.csv", index=False)
    print(r.round(2).to_string(index=False))
    p = pd.DataFrame({k: np.asarray(v, float) for k, v in lignes.items()},
                     index=h)
    p["reel"] = y
    p.to_parquet("resultats/predictions_nouveau_ancien.parquet")
    figures(p)


COURT = {"Nouveau modèle (min 800), météo prévue TIGGE": "Nouveau (TIGGE)",
         "Ancien modèle (min 400), météo prévue Open-Meteo":
             "Ancien (Open-Meteo)",
         "Ancien modèle (min 400), météo mesurée (optimiste)":
             "Ancien (mesurée, optimiste)",
         "RTE J-1": "RTE J-1"}
COUL = {"Nouveau (TIGGE)": tl.BLEU, "Ancien (Open-Meteo)": tl.GRIS,
        "Ancien (mesurée, optimiste)": "#C9C9D3", "RTE J-1": tl.ORANGE}


def figures(p):
    y = p.pop("reel").rename("reel")
    p = p.rename(columns=COURT)[list(COURT.values())]
    e = p.sub(y, axis=0)
    mois = p.index.tz_convert("Europe/Paris").month
    pm = e.abs().groupby(mois).mean()
    fig, ax = plt.subplots(figsize=(11, 4.6))
    w = 0.2
    for j, c in enumerate(pm.columns):
        ax.bar(pm.index + (j - 1.5) * w, pm[c], w, color=COUL[c],
               label=f"{c} : {e[c].abs().mean():.0f} MW sur l'année")
    ax.set_xticks(range(1, 13))
    ax.set_xticklabels(["janv.", "févr.", "mars", "avr.", "mai", "juin",
                        "juil.", "août", "sept.", "oct.", "nov.", "déc."])
    ax.set_ylabel("Erreur absolue moyenne (MW)")
    ax.set_title("Nouveau et ancien modèle, erreur par mois · 2024")
    ax.legend(fontsize=9)
    fig.savefig("figures/lightgbm_26_nouveau_ancien_mois.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.6))
    for c in e.columns:
        s = np.sort(e[c].abs().values)
        ax.plot(s, 100 * (1 - np.arange(len(s)) / len(s)), color=COUL[c],
                lw=2, label=f"{c} (max {s[-1]:,.0f} MW)".replace(",", " "))
    ax.set_yscale("log")
    ax.set_xlabel("Seuil d'erreur absolue (MW)")
    ax.set_ylabel("% des heures au-dessus")
    ax.set_title("Queue des erreurs · 2024")
    ax.legend(fontsize=9)
    fig.savefig("figures/lightgbm_27_nouveau_ancien_queue.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
