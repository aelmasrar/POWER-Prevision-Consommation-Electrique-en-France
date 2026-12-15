"""CatBoost v2 : effet des options propres à CatBoost.

Toutes choses égales par ailleurs (variables v1 « v0 + tous », train 2012-2023,
arrêt anticipé sur 2024, test 2025, 3 graines), on change UNE option à la fois :

  référence (v1)         : has_time=True, seule « saison » est catégorielle
  has_time=False         : CatBoost mélange les lignes au lieu de garder l'ordre du temps
  catégorielles natives  : heure, jour de la semaine et mois traités comme des catégories
                           (CatBoost les encode lui-même) au lieu de nombres
  poids récents (6 ans)  : une heure de 2017 compte moitié moins qu'une heure de 2023
  poids récents (3 ans)  : une heure de 2020 compte moitié moins qu'une heure de 2023

Usage (depuis le dossier POWER, avec le python de Spyder) :
    python code/modeles/catboost_v2_options.py        (≈ 20 min sur 4 cœurs)
Sortie : code/modeles/resultats/options/options_catboost.csv
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool

from catboost_v1_tempo_evenements import ESSAIS, PARAMS, pool
from commun import bloquer_sans_test_final, CIBLE, ajouter_features_v0, charger_base, decouper, metriques

SORTIE = Path(__file__).resolve().parent / "resultats" / "options"
FEATURES = ESSAIS["v0 + tous"]
GRAINES = (42, 7, 2025)


def pool_cat(d: pd.DataFrame, cats: list[str], poids=None) -> Pool:
    X = d[FEATURES].copy()
    for col in X.columns:
        if col in cats:
            X[col] = X[col].astype(str)
        else:
            X[col] = pd.to_numeric(X[col], errors="coerce").astype(float)
    return Pool(X, d[CIBLE], cat_features=cats, weight=poids)


def poids_recents(d: pd.DataFrame, demi_vie_ans: float) -> np.ndarray:
    age = (d.index.max() - d.index).days / 365.25
    return np.asarray(0.5 ** (age / demi_vie_ans), dtype=float)


def main() -> None:
    bloquer_sans_test_final("catboost_v2_options.py")
    parties = decouper(ajouter_features_v0(charger_base()))
    tr, va, te = parties["train"], parties["valid"], parties["test"]
    cat_v1 = ["saison"]
    cat_nat = ["saison", "heure", "jour_semaine", "mois"]
    essais = {
        "référence (v1)": ({}, cat_v1, None),
        "has_time=False": ({"has_time": False}, cat_v1, None),
        "catégorielles natives": ({}, cat_nat, None),
        "poids récents (demi-vie 6 ans)": ({}, cat_v1, 6),
        "poids récents (demi-vie 3 ans)": ({}, cat_v1, 3),
    }
    lignes = []
    for nom, (opt, cats, demi_vie) in essais.items():
        p_tr = poids_recents(tr, demi_vie) if demi_vie else None
        P_tr, P_va, P_te = pool_cat(tr, cats, p_tr), pool_cat(va, cats), pool_cat(te, cats)
        for g in GRAINES:
            t0 = time.time()
            m = CatBoostRegressor(**{**PARAMS, **opt, "random_seed": g})
            m.fit(P_tr, eval_set=P_va, use_best_model=True)
            sv = metriques(va[CIBLE], m.predict(P_va))
            st = metriques(te[CIBLE], m.predict(P_te))
            lignes.append({"essai": nom, "graine": g, "arbres": m.get_best_iteration() + 1,
                           "duree_s": round(time.time() - t0), "MAPE_valid_%": sv["MAPE_%"],
                           "MAPE_test_%": st["MAPE_%"], "RMSE_test_MW": st["RMSE_MW"]})
            print(f"{nom:32s} graine {g:4d} : valid {sv['MAPE_%']:.3f} %, test {st['MAPE_%']:.3f} %, "
                  f"{lignes[-1]['arbres']} arbres, {lignes[-1]['duree_s']} s", flush=True)
    res = pd.DataFrame(lignes)
    SORTIE.mkdir(parents=True, exist_ok=True)
    res.to_csv(SORTIE / "options_catboost_par_graine.csv", index=False)
    resume = res.groupby("essai", sort=False).agg(
        MAPE_valid=("MAPE_valid_%", "mean"), MAPE_test=("MAPE_test_%", "mean"),
        MAPE_test_ecart_type=("MAPE_test_%", "std"), RMSE_test=("RMSE_test_MW", "mean"),
        arbres=("arbres", "mean"), duree_s=("duree_s", "mean"))
    resume.to_csv(SORTIE / "options_catboost.csv")
    print("\n" + resume.round(3).to_string())


if __name__ == "__main__":
    main()
