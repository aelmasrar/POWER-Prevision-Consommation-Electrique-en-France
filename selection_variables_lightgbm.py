"""Sélection des variables de LightGBM, comme Amine pour XGBoost (projet POWER).

Deux méthodes, toutes deux par importance SHAP :

1. SHAP-80 / 85 / 90 / 95 : garder les variables qui portent 80 % (85, 90,
   95 %) de l'importance SHAP totale. Pour chaque pli de la validation
   glissante, l'importance est calculée sur l'année qui PRÉCÈDE l'année
   validée (modèle entraîné jusqu'à l'année d'avant), donc l'année validée ne
   sert jamais au choix des variables.

       pli 2022 : SHAP d'un modèle <= 2020 sur 2021, puis entraînement <= 2021
       pli 2023 : SHAP d'un modèle <= 2021 sur 2022, puis entraînement <= 2022
       pli 2024 : SHAP d'un modèle <= 2022 sur 2023, puis entraînement <= 2023

2. RFE (élimination pas à pas) : on part des 29 variables, on retire à chaque
   tour la moins importante (SHAP moyen sur 2022 et 2023), on réentraîne, et
   on note la RMSE de validation interne (moyenne 2022 et 2023). On garde le
   nombre de variables p* qui minimise cette RMSE, puis on évalue ce
   sous-ensemble sur 2024 (météo mesurée et prévue). 2024 ne sert pas au choix.

SHAP n'existe pas pour les arbres linéaires : l'importance est calculée sur
le « jumeau » (même réglage, linear_tree=False), le score sur le vrai modèle.
2025 n'est jamais utilisée.

Lancer :  python selection_variables_lightgbm.py shap
          python selection_variables_lightgbm.py rfe
Résultats : resultats/selection_shap.csv, resultats/selection_rfe.csv,
            figures/lightgbm_11_rfe.png
"""

import os
import sys
import time

import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import evaluer_meteo_prevue as ev
import train_lightgbm as base

CACHE = os.environ.get("CACHE_BASE")
SEUILS = [80, 85, 90, 95]
PLIS = [(2021, 2022), (2022, 2023), (2023, 2024)]
JUMEAU = {**base.PARAMS, "linear_tree": False}


def charger():
    if CACHE and os.path.exists(CACHE):
        return pd.read_pickle(CACHE)
    return base.charger()


def ajuster(params, train, valid, feats, cat):
    m = lgb.LGBMRegressor(**params)
    m.fit(train[feats], train[base.TARGET_COL],
          eval_set=[(valid[feats], valid[base.TARGET_COL])],
          categorical_feature=[c for c in cat if c in feats],
          callbacks=[lgb.early_stopping(100, verbose=False)])
    return m


def part_shap(d, fin_train, annee, feats, cat):
    """Part de chaque variable dans l'importance SHAP, sur `annee`."""
    train = d[d.index.year <= fin_train]
    valid = d[d.index.year == annee]
    m = ajuster(JUMEAU, train, valid, feats, cat)
    return base.importance_shap(m, valid[feats])


def garder(part, seuil):
    """Plus petit ensemble de variables qui porte `seuil` % de l'importance."""
    cumul = part.cumsum()
    n = int((cumul < seuil).sum()) + 1
    return list(part.index[:n])


def score_valid(m, valid, feats):
    v = valid[valid["prevision_j1_mw"].notna()]
    return base.scores(v[base.TARGET_COL], m.predict(v[feats]))


def versions_2024(brut):
    """Base préparée en météo mesurée et en météo prévue (2024 seulement)."""
    prevue = (pd.read_parquet(ev.PREVUE).xs("FR", level="code_region")
              .sort_index())
    prevue.index = pd.to_datetime(prevue.index, utc=True)
    d_pv, ok = ev.version_prevue(brut, prevue)
    d_pv, _, _ = base.preparer(d_pv)
    return d_pv, ok


def eval_2024(d, d_pv, ok, feats, cat):
    """Entraînement <= 2023, arrêt sur 2024 mesurée ; scores mesurée et prévue
    sur les mêmes heures (prévision RTE et météo prévue présentes)."""
    train = d[d.index.year <= 2023]
    v_mes = d[d.index.year == 2024]
    v_pv = d_pv[d_pv.index.year == 2024]
    m = ajuster(base.PARAMS, train, v_mes, feats, cat)
    h = (v_mes.index[v_mes["prevision_j1_mw"].notna()]
         .intersection(v_pv.index).intersection(ok.index[ok.values]))
    y = v_mes.loc[h, base.TARGET_COL]
    return (base.scores(y, m.predict(v_mes.loc[h, feats])),
            base.scores(y, m.predict(v_pv.loc[h, feats])), m.best_iteration_)


def methode_shap(d, feats, cat, d_pv, ok):
    lignes = []
    for fin_train, annee in PLIS:
        t0 = time.time()
        part = part_shap(d, fin_train - 1, fin_train, feats, cat)
        print(f"\nPli {annee} : SHAP calculé sur {fin_train} "
              f"({time.time() - t0:.0f} s). Tête : "
              + ", ".join(f"{k} {v:.1f} %" for k, v in part.head(6).items()),
              flush=True)
        train = d[d.index.year <= fin_train]
        valid = d[d.index.year == annee]
        for seuil in [100] + SEUILS:
            sel = feats if seuil == 100 else garder(part, seuil)
            m = ajuster(base.PARAMS, train, valid, sel, cat)
            s = score_valid(m, valid, sel)
            lignes.append(dict(methode=f"SHAP-{seuil}" if seuil < 100
                               else "toutes", validation=annee,
                               n_variables=len(sel), arbres=m.best_iteration_,
                               variables=" ".join(sel), **s))
            print(f"  {lignes[-1]['methode']:8s} {len(sel):2d} var.  MAE "
                  f"{s['mae']:5.0f}  RMSE {s['rmse']:5.0f}  MAPE "
                  f"{s['mape']:.2f} %  biais {s['biais']:+5.0f}", flush=True)
    res = pd.DataFrame(lignes)

    # 2024 en météo prévue, avec les variables choisies sur 2023.
    print("\n2024, mêmes heures, météo mesurée / prévue :")
    ext = []
    for meth, g in res[res.validation == 2024].groupby("methode", sort=False):
        sel = g["variables"].iloc[0].split()
        s_mes, s_pv, arbres = eval_2024(d, d_pv, ok, sel, cat)
        ext.append(dict(methode=meth, validation="2024_prevue",
                        n_variables=len(sel), arbres=arbres,
                        variables=" ".join(sel), **s_pv))
        print(f"  {meth:8s} {len(sel):2d} var.  RMSE {s_mes['rmse']:5.0f} / "
              f"{s_pv['rmse']:5.0f}  MAE {s_mes['mae']:5.0f} / "
              f"{s_pv['mae']:5.0f}  MAPE {s_pv['mape']:.2f} % (prévue)",
              flush=True)
    res = pd.concat([res, pd.DataFrame(ext)], ignore_index=True)
    res.to_csv("resultats/selection_shap.csv", index=False)

    moy = (res[res.validation.isin([2022, 2023, 2024])]
           .groupby("methode", sort=False)[["n_variables", "mae", "rmse",
                                            "mape", "biais"]].mean())
    print("\nMoyenne des 3 années (météo mesurée) :")
    print(moy.round(2).to_string())


def methode_rfe(d, feats, cat, d_pv, ok):
    plis_internes = [(2021, 2022), (2022, 2023)]
    restantes = list(feats)
    lignes = []
    while restantes:
        t0 = time.time()
        rmse, parts = [], []
        for fin_train, annee in plis_internes:
            train = d[d.index.year <= fin_train]
            valid = d[d.index.year == annee]
            m = ajuster(JUMEAU, train, valid, restantes, cat)
            rmse.append(score_valid(m, valid, restantes)["rmse"])
            parts.append(base.importance_shap(m, valid[restantes]))
        part = pd.concat(parts, axis=1).mean(axis=1).sort_values()
        moins = part.index[0]
        lignes.append(dict(n_variables=len(restantes),
                           rmse_2022=rmse[0], rmse_2023=rmse[1],
                           rmse_moyenne=float(np.mean(rmse)),
                           retiree_ensuite=moins,
                           variables=" ".join(restantes)))
        print(f"  {len(restantes):2d} var.  RMSE 2022 {rmse[0]:5.0f}  2023 "
              f"{rmse[1]:5.0f}  moyenne {np.mean(rmse):5.0f}  -> on retire "
              f"{moins} ({time.time() - t0:.0f} s)", flush=True)
        restantes.remove(moins)
    res = pd.DataFrame(lignes)
    res.to_csv("resultats/selection_rfe.csv", index=False)

    best = res.loc[res.rmse_moyenne.idxmin()]
    sel = best["variables"].split()
    print(f"\np* = {len(sel)} variables (RMSE interne {best.rmse_moyenne:.0f}"
          f" MW) : {', '.join(sel)}")
    # Plus petit ensemble à moins de 2 % de la meilleure RMSE interne.
    proche = res[res.rmse_moyenne <= best.rmse_moyenne * 1.02]
    petit = proche.loc[proche.n_variables.idxmin()]
    sel_petit = petit["variables"].split()
    print(f"Plus petit ensemble à moins de 2 % : {len(sel_petit)} variables "
          f"({petit.rmse_moyenne:.0f} MW)")

    print("\n2024 (vrai modèle, arbres linéaires), mêmes heures, "
          "météo mesurée / prévue :")
    for nom, s in [("toutes", feats), (f"RFE p*={len(sel)}", sel),
                   (f"RFE {len(sel_petit)} (à 2 %)", sel_petit)]:
        s_mes, s_pv, arbres = eval_2024(d, d_pv, ok, s, cat)
        print(f"  {nom:16s} {len(s):2d} var.  RMSE {s_mes['rmse']:5.0f} / "
              f"{s_pv['rmse']:5.0f}  MAE {s_mes['mae']:5.0f} / "
              f"{s_pv['mae']:5.0f}  MAPE {s_pv['mape']:.2f} % (prévue)  "
              f"biais {s_pv['biais']:+.0f}", flush=True)
    fig_rfe(res, len(sel), "figures/lightgbm_11_rfe.png")


def fig_rfe(res, p_etoile, chemin):
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    ax.plot(res.n_variables, res.rmse_2022, color=base.GRIS, lw=1.2,
            label="validation 2022")
    ax.plot(res.n_variables, res.rmse_2023, color=base.VERT, lw=1.2,
            label="validation 2023")
    ax.plot(res.n_variables, res.rmse_moyenne, color=base.BLEU, lw=2.2,
            marker="o", ms=3.5, label="moyenne")
    ax.axvline(p_etoile, color=base.ORANGE, ls="--", lw=1.4)
    ax.annotate(f"p* = {p_etoile}", (p_etoile, res.rmse_moyenne.min()),
                xytext=(8, 30), textcoords="offset points",
                color=base.ORANGE, fontweight="bold")
    ax.set_xlabel("Nombre de variables gardées")
    ax.set_ylabel("RMSE de validation (MW)")
    ax.set_ylim(top=min(res.rmse_moyenne.max(), 4000))
    ax.invert_xaxis()
    ax.set_title("Élimination pas à pas : on retire la variable la moins "
                 "importante (SHAP)", loc="left")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(chemin)
    plt.close(fig)


def main():
    quoi = sys.argv[1:] or ["shap", "rfe"]
    brut = charger()
    d, feats, cat = base.preparer(brut.copy())
    d_pv, ok = versions_2024(brut)
    os.makedirs("resultats", exist_ok=True)
    if "shap" in quoi:
        print("=" * 70 + "\nSÉLECTION PAR SHAP (80 / 85 / 90 / 95 %)\n" + "=" * 70)
        methode_shap(d, feats, cat, d_pv, ok)
    if "rfe" in quoi:
        print("=" * 70 + "\nÉLIMINATION PAS À PAS (RFE)\n" + "=" * 70)
        methode_rfe(d, feats, cat, d_pv, ok)


if __name__ == "__main__":
    main()
