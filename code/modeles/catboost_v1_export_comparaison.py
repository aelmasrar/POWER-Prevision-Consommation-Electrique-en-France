"""CatBoost v1 (« v0 + tous ») : exporte les 3 fichiers du format commun de comparaison.

Même modèle, mêmes variables et mêmes réglages que l'essai « v0 + tous » de
catboost_v1_tempo_evenements.py (calendrier + météo mesurée + lags >= 48 h
+ Tempo + événements connus la veille). On le réentraîne ici pour récupérer ce
que l'autre script ne garde pas : l'historique d'apprentissage et les SHAP.

Usage (depuis le dossier POWER, avec le python de Spyder) :
    python code/modeles/catboost_v1_export_comparaison.py
puis :
    python code/graphiques/comparaison_modeles.py

Sorties dans POWER/code/modeles/resultats/comparaison/ (format décrit dans
code/graphiques/comparaison_modeles.py) :
    catboost_predictions_2024.parquet, catboost_importance.csv,
    catboost_apprentissage.csv
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor

from catboost_v1_tempo_evenements import ESSAIS, PARAMS, pool
from commun import CIBLE, REFERENCE_RTE, ajouter_features_v0, charger_base, decouper

ICI = Path(__file__).resolve().parent
sys.path.insert(0, str(ICI.parent / "graphiques"))
from comparaison_modeles import exporter          # noqa: E402  (format commun)

FEATURES = ESSAIS["v0 + tous"]


def main() -> None:
    df = ajouter_features_v0(charger_base())
    parties = decouper(df)
    train, valid = pool(parties["train"], FEATURES), pool(parties["valid"], FEATURES)

    t0 = time.time()
    m = CatBoostRegressor(**PARAMS)
    # Arrêt anticipé sur 2024, comme tous les essais CatBoost du groupe.
    m.fit(train, eval_set=valid, use_best_model=True)
    print(f"Entraînement : {time.time() - t0:.0f} s, meilleure itération {m.get_best_iteration()}")

    prevu = m.predict(valid)

    # Historique : RMSE à chaque arbre, sur l'entraînement et sur 2024.
    # (CatBoost calcule le RMSE d'entraînement sur des prédictions « ordonnées »,
    #  un peu pessimistes ; l'écart avec la validation reste lisible.)
    h = m.get_evals_result()
    historique = pd.DataFrame({"rmse_train": h["learn"]["RMSE"],
                               "rmse_valid": h["validation"]["RMSE"]})

    # Importance SHAP : moyenne de |SHAP| sur les heures de 2024.
    shap = m.get_feature_importance(valid, type="ShapValues")[:, :-1]
    importance = pd.Series(np.abs(shap).mean(axis=0), index=FEATURES)

    d = parties["valid"]
    exporter("catboost", heure_utc=d.index, reel=d[CIBLE], rte=d[REFERENCE_RTE],
             prevu=prevu, importance=importance, historique=historique,
             meilleure_iteration=m.get_best_iteration())


if __name__ == "__main__":
    main()
