"""Queues de la distribution des erreurs de LightGBM : norme infinie (projet POWER).

Remarque de l'encadrant (1er décembre 2026) : la MAE et la RMSE résument le
centre de la distribution, mais pour le réseau ce sont les grosses erreurs qui
coûtent. On regarde donc :
  - la norme infinie ||e||_inf = max |prévu - réel| ;
  - la plus forte surestimation et la plus forte sous-estimation ;
  - les quantiles extrêmes (0,1 %, 1 %, 99 %, 99,9 %) ;
  - le nombre d'heures où l'erreur dépasse 2 GW et 3 GW ;
  - les 10 pires heures, avec leur type de jour.

Comparaison : modèle officiel à 32 variables (avec pont), modèle à 29 variables
(sans pont) et prévision RTE J-1, sur les mêmes heures.
Années : validation glissante 2022, 2023, 2024 en météo mesurée (entraînement
jusqu'à l'année d'avant), puis 2024 en météo prévue la veille.
2025 n'est jamais utilisée.

Lancer :  python queues_erreurs_lightgbm.py
Résultats : resultats/queues_erreurs_lightgbm.csv,
            figures/lightgbm_13_queues_erreurs.png
"""

import os

import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import evaluer_meteo_prevue as ev
import train_lightgbm as base

PONT = ["pont", "veille_ferie", "lendemain_ferie"]
QUANTILES = [0.001, 0.01, 0.99, 0.999]


def ajuster(train, valid, feats, cat):
    m = lgb.LGBMRegressor(**base.PARAMS)
    m.fit(train[feats], train[base.TARGET_COL],
          eval_set=[(valid[feats], valid[base.TARGET_COL])],
          categorical_feature=[c for c in cat if c in feats],
          callbacks=[lgb.early_stopping(100, verbose=False)])
    return m


def queues(e):
    """Indicateurs de queue d'une série d'erreurs (MW, prévu - réel)."""
    q = e.quantile(QUANTILES)
    return dict(
        mae=float(e.abs().mean()),
        rmse=float(np.sqrt((e ** 2).mean())),
        norme_inf=float(e.abs().max()),
        max_sur=float(e.max()),
        max_sous=float(e.min()),
        q001=float(q[0.001]), q01=float(q[0.01]),
        q99=float(q[0.99]), q999=float(q[0.999]),
        h_2gw=int((e.abs() > 2000).sum()),
        h_3gw=int((e.abs() > 3000).sum()),
        n=int(len(e)),
    )


def type_jour(v):
    t = np.where(v["pont"] == 1, "pont",
        np.where(v["est_ferie"] == 1, "férié",
        np.where(v["est_weekend"] == 1, "week-end",
        np.where(v["periode_noel"] == 1, "Noël", "ouvré"))))
    return pd.Series(t, index=v.index)


def afficher(titre, lignes):
    print("\n" + titre)
    print(f"  {'':16s} {'MAE':>6s} {'RMSE':>6s} {'||e||inf':>9s} {'max +':>7s} "
          f"{'max -':>7s} {'q0,1%':>7s} {'q99,9%':>7s} {'>2GW':>5s} {'>3GW':>5s}")
    for nom, s in lignes:
        print(f"  {nom:16s} {s['mae']:6.0f} {s['rmse']:6.0f} {s['norme_inf']:9.0f} "
              f"{s['max_sur']:+7.0f} {s['max_sous']:+7.0f} {s['q001']:+7.0f} "
              f"{s['q999']:+7.0f} {s['h_2gw']:5d} {s['h_3gw']:5d}")


def pires_heures(e, v, n=10):
    pire = e.abs().sort_values(ascending=False).head(n).index
    t = type_jour(v)
    print(f"  {n} pires heures (32 variables) :")
    for h in pire:
        loc = v.loc[h, "heure_locale"]
        print(f"    {loc:%a %d/%m/%Y %Hh}  erreur {e[h]:+6.0f} MW  ({t[h]})")


def main():
    brut = ev.charger()
    d, feats32, cat = base.preparer(brut.copy())
    feats29 = [f for f in feats32 if f not in PONT]

    prevue = (pd.read_parquet(ev.PREVUE).xs("FR", level="code_region")
              .sort_index())
    prevue.index = pd.to_datetime(prevue.index, utc=True)
    brut_pv, ok = ev.version_prevue(brut, prevue)
    d_pv, _, _ = base.preparer(brut_pv)

    lignes_csv, erreurs_2024 = [], {}
    for annee in (2022, 2023, 2024):
        train = d[d.index.year <= annee - 1]
        valid = d[d.index.year == annee]
        h = valid.index[valid["prevision_j1_mw"].notna()]
        if annee == 2024:
            v_pv = d_pv[d_pv.index.year == 2024]
            h_pv = h.intersection(v_pv.index).intersection(ok.index[ok.values])
        y = valid.loc[h, base.TARGET_COL]
        res = []
        for nom, f in (("32 var. (pont)", feats32), ("29 var.", feats29)):
            m = ajuster(train, valid, f, cat)
            e = pd.Series(m.predict(valid.loc[h, f]), index=h) - y
            res.append((nom, queues(e)))
            if annee == 2024:
                y_pv = valid.loc[h_pv, base.TARGET_COL]
                e_pv = pd.Series(m.predict(v_pv.loc[h_pv, f]), index=h_pv) - y_pv
                erreurs_2024[nom] = e_pv
            if nom.startswith("32"):
                e32 = e
        e_rte = valid.loc[h, "prevision_j1_mw"] - y
        res.append(("RTE J-1", queues(e_rte)))
        afficher(f"Validation {annee}, météo mesurée ({len(h)} h)", res)
        pires_heures(e32, valid.loc[h])
        for nom, s in res:
            lignes_csv.append(dict(validation=annee, meteo="mesurée",
                                   modele=nom, **s))

    # 2024 en météo prévue la veille (le cas réaliste).
    v24 = d[d.index.year == 2024]
    y_pv = v24.loc[h_pv, base.TARGET_COL]
    erreurs_2024["RTE J-1"] = v24.loc[h_pv, "prevision_j1_mw"] - y_pv
    res = [(nom, queues(e)) for nom, e in erreurs_2024.items()]
    afficher(f"Validation 2024, météo PRÉVUE la veille ({len(h_pv)} h)", res)
    pires_heures(erreurs_2024["32 var. (pont)"], v24.loc[h_pv])
    for nom, s in res:
        lignes_csv.append(dict(validation=2024, meteo="prévue", modele=nom, **s))

    os.makedirs("resultats", exist_ok=True)
    pd.DataFrame(lignes_csv).to_csv("resultats/queues_erreurs_lightgbm.csv",
                                    index=False)
    fig_queues(erreurs_2024, "figures/lightgbm_13_queues_erreurs.png")
    print("\nrésultats/queues_erreurs_lightgbm.csv et "
          "figures/lightgbm_13_queues_erreurs.png écrits")


def fig_queues(erreurs, chemin):
    """Gauche : histogramme en échelle log (les queues deviennent visibles).
    Droite : part des heures dont l'erreur dépasse un seuil."""
    couleurs = {"32 var. (pont)": base.BLEU, "29 var.": base.GRIS,
                "RTE J-1": base.ORANGE}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.5, 4.6))
    bins = np.arange(-9, 9.01, 0.25)
    for nom, e in erreurs.items():
        a1.hist(e / 1000, bins=bins, histtype="step", lw=1.8,
                color=couleurs[nom], label=nom)
    a1.set_yscale("log")
    a1.axvline(0, color=base.NOIR, lw=1)
    a1.set_xlabel("Erreur (GW) · positif = surestimé")
    a1.set_ylabel("Nombre d'heures (échelle log)")
    a1.set_title("Les queues de la distribution", loc="left")
    a1.legend(loc="upper left", fontsize=9)

    seuils = np.arange(0, max(e.abs().max() for e in erreurs.values()) / 1000
                       + 0.11, 0.1)
    for nom, e in erreurs.items():
        a = (e.abs() / 1000).values
        part = [(a > s).mean() * 100 for s in seuils]
        a2.plot(seuils, part, color=couleurs[nom], lw=2,
                label=f"{nom} (max {a.max():.1f} GW)")
    a2.set_yscale("log")
    a2.set_xlabel("Seuil d'erreur absolue (GW)")
    a2.set_ylabel("Heures au-dessus du seuil (%)")
    a2.set_title("Norme infinie : où la courbe tombe à zéro", loc="left")
    a2.grid(alpha=0.2, which="both")
    a2.legend(loc="upper right", fontsize=9)
    fig.suptitle("2024, météo prévue la veille, mêmes heures", x=0.01,
                 ha="left", fontsize=10, color=base.GRIS)
    fig.tight_layout()
    fig.savefig(chemin)
    plt.close(fig)


if __name__ == "__main__":
    main()
