"""CatBoost v0 : premier essai sur la base actuelle (v_base_modele).

- Features : FEATURES_V0 de commun.py (calendrier + météo mesurée + lags >= 48 h).
- Apprentissage sur 2012-2023, arrêt anticipé sur 2024, score final sur 2025.
- has_time=True : CatBoost respecte l'ordre chronologique des lignes.

Usage (depuis le dossier POWER, avec le python de Spyder) :
    python code/modeles/catboost_v0.py
Sorties dans POWER/code/modeles/resultats/ :
    catboost_v0_scores.csv, catboost_v0_importance.csv, catboost_v0_predictions.parquet,
    catboost_v0.cbm (modèle).
"""
from __future__ import annotations

import time
from pathlib import Path

import pandas as pd
from catboost import CatBoostRegressor, Pool

from commun import (bloquer_sans_test_final, CATEGORIELLES_V0, CIBLE, FEATURES_V0, REFERENCE_RTE,
                    ajouter_features_v0, charger_base, decouper, evaluer)

SORTIE = Path(__file__).resolve().parent / "resultats"

PARAMS = dict(
    loss_function="RMSE",
    iterations=5000,
    learning_rate=0.05,
    depth=8,
    l2_leaf_reg=3,
    has_time=True,
    od_type="Iter", od_wait=200,         # arrêt si 200 itérations sans progrès sur 2024
    random_seed=42,
    thread_count=-1,
    verbose=500,
)


def pool(d: pd.DataFrame) -> Pool:
    X = d[FEATURES_V0].copy()
    for col in X.columns:
        if col in CATEGORIELLES_V0:
            X[col] = X[col].astype(str)
        elif X[col].dtype == bool or str(X[col].dtype) == "boolean":
            X[col] = X[col].astype(float)
    return Pool(X, d[CIBLE], cat_features=CATEGORIELLES_V0)


def main() -> None:
    bloquer_sans_test_final("catboost_v0.py")
    df = ajouter_features_v0(charger_base())
    parties = decouper(df)
    for nom, d in parties.items():
        print(f"{nom:5s} : {len(d):6d} h, {d.index[0]} -> {d.index[-1]}")

    t0 = time.time()
    modele = CatBoostRegressor(**PARAMS)
    modele.fit(pool(parties["train"]), eval_set=pool(parties["valid"]), use_best_model=True)
    print(f"Entraînement : {time.time() - t0:.0f} s, meilleure itération {modele.get_best_iteration()}")

    predictions = {p: modele.predict(pool(parties[p])) for p in ("train", "valid", "test")}
    scores = evaluer("CatBoost v0", parties, predictions)
    print(scores.to_string(index=False, float_format=lambda x: f"{x:.2f}"))

    SORTIE.mkdir(exist_ok=True)
    scores.to_csv(SORTIE / "catboost_v0_scores.csv", index=False)
    imp = pd.Series(modele.get_feature_importance(), index=FEATURES_V0).sort_values(ascending=False)
    imp.rename("importance_%").to_csv(SORTIE / "catboost_v0_importance.csv")
    print("\nImportance des variables (top 10) :")
    print(imp.head(10).round(1).to_string())

    preds = pd.concat([
        pd.DataFrame({"partie": p, "reel_mw": parties[p][CIBLE],
                      "catboost_v0_mw": predictions[p],
                      "rte_j1_mw": parties[p][REFERENCE_RTE]})
        for p in ("valid", "test")])
    preds.to_parquet(SORTIE / "catboost_v0_predictions.parquet")
    modele.save_model(str(SORTIE / "catboost_v0.cbm"))


if __name__ == "__main__":
    main()
