"""CatBoost v4 : sélection de variables par SHAP (même méthode que celle utilisée pour XGBoost).

Méthode :
  1. Entraîner le modèle COMPLET (protocole commun v3, sans Tempo : 35 variables,
     réglage retenu par la validation 3 ans : depth 6, l2_leaf_reg 30).
  2. Importance de chaque variable = moyenne de |SHAP| sur les heures d'entraînement
     2012-2023 (pas sur 2024 : sinon on choisirait les variables avec l'année
     qui sert ensuite à les noter). Moyenne sur les 3 graines.
  3. Trier par importance décroissante, part cumulée = somme cumulée / somme totale.
     SHAP-X garde le PLUS PETIT nombre de variables dont la part cumulée atteint X %
     (part cumulée >= X %), pour X = 80, 85, 90.
  4. Réentraîner CatBoost avec ces seules variables (mêmes réglages, mêmes graines),
     noter train 2012-2023, validation 2024 (météo prévue, 8 339 h) et test 2025
     (le test 2025 seulement si TEST_FINAL = True dans commun.py).
  5. Mesurer le temps d'entraînement (fit seul, avec arrêt anticipé sur 2024).

Usage (depuis le dossier POWER, avec le python de Spyder ; ~30-40 min sur 4 cœurs) :
    python code/modeles/catboost_v4_selection_shap.py
Entrées : base (cache donnees/base/v_base_modele.parquet) + donnees/meteo_prevue/
Sorties dans code/modeles/resultats/v4_selection_shap/ :
    importance_shap.csv   (|SHAP| moyen, part et part cumulée de chaque variable)
    par_graine.csv        (scores et temps de chaque modèle et graine)
    resume.csv            (moyenne sur 3 graines : le tableau de la diapo)
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor

import catboost_v3_meteo_prevue_cv as v3
from catboost_v1_tempo_evenements import TEMPO, pool
from commun import CIBLE, TEST_FINAL, metriques

SORTIE = Path(__file__).resolve().parent / "resultats" / "v4_selection_shap"
FEATURES = [f for f in v3.ESSAIS["v0 + tous"] if f not in TEMPO]     # 35 variables
REGLAGE = {"depth": 6, "l2_leaf_reg": 30}        # choisi par la validation 3 ans (v3 sans Tempo)
SEUILS = (80, 85, 90)
GRAINES = v3.GRAINES


def entrainer(train, valid, features, graine):
    m = CatBoostRegressor(**{**v3.BASE, **REGLAGE, "random_seed": graine,
                             "allow_writing_files": False})
    t0 = time.perf_counter()
    m.fit(pool(train, features), eval_set=pool(valid, features), use_best_model=True)
    return m, time.perf_counter() - t0


def noter(nom, features, graine, m, duree, train, v24, t25):
    res = {"modele": nom, "nb_variables": len(features), "graine": graine,
           "arbres": m.get_best_iteration() + 1, "duree_entrainement_s": duree}
    for partie, d in (("train", train), ("valid", v24), ("test", t25)):
        if partie == "test" and not TEST_FINAL:
            continue                                    # 2025 non lu avant le test final
        s = metriques(d[CIBLE], m.predict(pool(d, features)))
        res |= {f"RMSE {partie}": s["RMSE_MW"], f"MAE {partie}": s["MAE_MW"],
                f"MAPE {partie}": s["MAPE_%"]}
    print(f"{nom:8s} ({len(features):2d} var.) graine {graine:4d} : RMSE train "
          f"{res['RMSE train']:.0f} / valid {res['RMSE valid']:.0f} MW, MAPE valid "
          f"{res['MAPE valid']:.2f} %, {res['arbres']} arbres, {duree:.0f} s", flush=True)
    return res


def main() -> None:
    SORTIE.mkdir(parents=True, exist_ok=True)
    mesuree, mixte, dispo = v3.charger_deux_bases()
    train = v3.annees(mesuree, 2012, 2023)
    v24 = v3.annees(mixte, 2024, 2024)
    v24 = v24[dispo.reindex(v24.index)]                 # 8 339 h avec météo prévue
    t25 = v3.annees(mixte, 2025, 2025)                  # vide sans TEST_FINAL
    print(f"{len(FEATURES)} variables ; train {len(train)} h, valid {len(v24)} h"
          + (f", test {len(t25)} h" if TEST_FINAL else ""))

    # ------------------------------------------- 1-2. modèle complet + SHAP
    lignes, shap = [], []
    for g in GRAINES:
        m, duree = entrainer(train, v24, FEATURES, g)
        lignes.append(noter("Toutes", FEATURES, g, m, duree, train, v24, t25))
        sv = m.get_feature_importance(pool(train, FEATURES), type="ShapValues")[:, :-1]
        shap.append(np.abs(sv).mean(axis=0))

    imp = pd.DataFrame({"variable": FEATURES, "shap_abs_moyen_MW": np.mean(shap, axis=0)})
    imp = imp.sort_values("shap_abs_moyen_MW", ascending=False).reset_index(drop=True)
    imp["part_%"] = 100 * imp["shap_abs_moyen_MW"] / imp["shap_abs_moyen_MW"].sum()
    imp["part_cumulee_%"] = imp["part_%"].cumsum()
    imp.index += 1
    imp.to_csv(SORTIE / "importance_shap.csv", index_label="rang")
    print(imp.round(2).to_string())

    # ------------------------------------------- 3-4. sous-ensembles
    selections = {}
    for x in SEUILS:
        k = int(np.argmax(imp["part_cumulee_%"].to_numpy() >= x)) + 1
        selections[f"SHAP-{x}"] = imp["variable"].iloc[:k].tolist()
        print(f"SHAP-{x} : {k} variables -> {selections[f'SHAP-{x}']}")
    pd.Series({n: ", ".join(v) for n, v in selections.items()}).to_csv(
        SORTIE / "variables_retenues.csv", header=["variables"])

    for nom, feats in selections.items():
        for g in GRAINES:
            m, duree = entrainer(train, v24, feats, g)
            lignes.append(noter(nom, feats, g, m, duree, train, v24, t25))
            pd.DataFrame(lignes).to_csv(SORTIE / "par_graine.csv", index=False)
    pd.DataFrame(lignes).to_csv(SORTIE / "par_graine.csv", index=False)

    # ------------------------------------------- 5. tableau moyen
    df = pd.DataFrame(lignes)
    res = df.groupby("modele", sort=False).mean(numeric_only=True).drop(columns="graine")
    res["duree_par_arbre_ms"] = 1000 * res["duree_entrainement_s"] / res["arbres"]
    ref = res.loc["Toutes"]
    res["variables_vs_toutes_%"] = 100 * (res["nb_variables"] / ref["nb_variables"] - 1)
    res["duree_vs_toutes_%"] = 100 * (res["duree_entrainement_s"] / ref["duree_entrainement_s"] - 1)
    res["RMSE_valid_vs_toutes_%"] = 100 * (res["RMSE valid"] / ref["RMSE valid"] - 1)
    res.to_csv(SORTIE / "resume.csv")
    print("\nMoyenne sur 3 graines :\n", res.round(2).T.to_string())


if __name__ == "__main__":
    main()
