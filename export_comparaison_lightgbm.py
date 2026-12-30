"""Exporte le modèle LightGBM officiel au format commun de comparaison
(journal/consignes_comparaison_equipe.md) :
code/modeles/resultats/comparaison/lightgbm_predictions_2024.parquet,
lightgbm_importance.csv, lightgbm_apprentissage.csv.

Modèle officiel : train_lightgbm.PARAMS, entraîné <= 2023 en météo prévue
TIGGE (comblée), arrêt anticipé sur 2024 en TIGGE (comblée Open-Meteo).
source_meteo : TIGGE si la prévision ECMWF existe, Open-Meteo sinon ;
"mesuree" si aucune prévision (aucune heure en 2024)."""
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd

import train_lightgbm as tl

sys.path.insert(0, "code/graphiques")
from comparaison_modeles import exporter, importance_shap  # noqa: E402


def source_meteo(index):
    tigge = tl.charger_meteo_tigge()
    tigge = tigge[tigge.notna().all(axis=1)].index
    prevue = tl.meteo_tigge_comblee().index
    return np.where(index.isin(tigge), "TIGGE",
                    np.where(index.isin(prevue), "Open-Meteo", "mesuree"))


def main():
    df = tl.charger()
    df = tl.avec_meteo_prevue(df, tl.meteo_tigge_comblee(),
                              annees=(2022, 2023, 2024), combler=True)
    df, features, cat = tl.preparer(df)
    train = df[df.index.year <= 2023]
    valid = df[df.index.year == 2024]

    historique = {}
    model = lgb.LGBMRegressor(**tl.PARAMS)
    model.fit(train[features], train[tl.TARGET_COL],
              eval_set=[(train[features], train[tl.TARGET_COL]),
                        (valid[features], valid[tl.TARGET_COL])],
              eval_names=["train", "valid"], eval_metric="l2",
              categorical_feature=cat,
              callbacks=[lgb.early_stopping(100, verbose=False),
                         lgb.record_evaluation(historique)])
    print(f"Arrêt à l'itération {model.best_iteration_}")
    pred = model.predict(valid[features])

    # SHAP impossible sur arbres linéaires : jumeau sans linear_tree.
    jumeau = lgb.LGBMRegressor(**{**tl.PARAMS, "linear_tree": False})
    jumeau.fit(train[features], train[tl.TARGET_COL],
               eval_set=[(valid[features], valid[tl.TARGET_COL])],
               categorical_feature=cat,
               callbacks=[lgb.early_stopping(100, verbose=False)])

    hist = pd.DataFrame({
        "rmse_train": np.sqrt(historique["train"]["l2"]),
        "rmse_valid": np.sqrt(historique["valid"]["l2"]),
    })
    src = source_meteo(valid.index)
    exporter("lightgbm", heure_utc=valid.index, reel=valid[tl.TARGET_COL],
             rte=valid["prevision_j1_mw"], prevu=pred,
             importance=importance_shap(jumeau, valid[features]),
             historique=hist, meilleure_iteration=model.best_iteration_ - 1,
             source_meteo=src)

    h = valid["prevision_j1_mw"].notna() & (src != "mesuree")
    s = tl.scores(valid.loc[h, tl.TARGET_COL], pd.Series(pred, valid.index)[h])
    print(pd.Series(src).value_counts().to_string())
    print(f"{int(h.sum())} h notées : MAE {s['mae']:.0f}  RMSE {s['rmse']:.0f}  "
          f"MAPE {s['mape']:.2f} %  biais {s['biais']:+.0f} (réel − prévu)  "
          f"pire heure {s['erreur_max']:.0f}")


if __name__ == "__main__":
    main()
