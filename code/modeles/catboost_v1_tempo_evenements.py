"""CatBoost v1 : que gagne-t-on avec Tempo et les événements ?

Même modèle et mêmes réglages que CatBoost v0, même découpage (train 2012-2023,
arrêt anticipé sur 2024, score sur 2025). On ne change QUE les variables :

    v0            : FEATURES_V0 (calendrier + météo mesurée + lags >= 48 h)
    v0 + tempo    : + tempo_blanc, tempo_rouge (vides avant le 01/09/2014)
    v0 + evt      : + evt_* connus la veille (PAS evt_imprevisible : fuite)
    v0 + tous     : + Tempo + evt_*
    v0 + tous sans « après 2022 » : idem sans evt_geopolitique ni evt_energie,
                    qui valent 1 sur tout 2024 et 2025 (marche d'escalier, pas événement)

La base est relue depuis Neon (rafraichir=True) pour avoir les nouvelles colonnes.

Usage (depuis le dossier POWER, avec le python de Spyder) :
    python code/modeles/catboost_v1_tempo_evenements.py
Sorties dans POWER/code/modeles/resultats/ :
    catboost_v1_comparaison.csv (scores des 5 essais), catboost_v1_importance.csv,
    catboost_v1_predictions.parquet (prédictions 2024-2025 des 5 essais).
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool

from commun import (bloquer_sans_test_final, CATEGORIELLES_V0, CIBLE, FEATURES_V0, REFERENCE_RTE,
                    ajouter_features_v0, charger_base, decouper, metriques)

SORTIE = Path(__file__).resolve().parent / "resultats"

PARAMS = dict(                         # identiques à catboost_v0.py
    loss_function="RMSE", iterations=5000, learning_rate=0.05, depth=8,
    l2_leaf_reg=3, has_time=True, od_type="Iter", od_wait=200,
    random_seed=42, thread_count=-1, verbose=0,
)

TEMPO = ["tempo_blanc", "tempo_rouge"]          # bleu = ni blanc ni rouge
EVT_APRES_2022 = ["evt_geopolitique", "evt_energie"]
EVT = ["evt_sanitaire", "evt_social", "evt_reglementaire", "evt_sport",
       "evt_meteo", "evt_choc_national"] + EVT_APRES_2022
# evt_imprevisible n'est JAMAIS une variable : les attentats ne sont pas connus la veille.

ESSAIS = {
    "v0": FEATURES_V0,
    "v0 + tempo": FEATURES_V0 + TEMPO,
    "v0 + evt": FEATURES_V0 + EVT,
    "v0 + tous": FEATURES_V0 + TEMPO + EVT,
    "v0 + tous sans apres 2022": FEATURES_V0 + TEMPO + [e for e in EVT if e not in EVT_APRES_2022],
}


def pool(d: pd.DataFrame, features: list[str]) -> Pool:
    X = d[features].copy()
    for col in X.columns:
        if col in CATEGORIELLES_V0:
            X[col] = X[col].astype(str)
        else:
            X[col] = pd.to_numeric(X[col], errors="coerce").astype(float)  # NULL -> NaN
    return Pool(X, d[CIBLE], cat_features=[c for c in CATEGORIELLES_V0 if c in features])


def main() -> None:
    bloquer_sans_test_final("catboost_v1_tempo_evenements.py")
    df = ajouter_features_v0(charger_base(rafraichir=True))
    manquantes = [c for c in TEMPO + EVT if c not in df.columns]
    if manquantes:
        raise SystemExit(f"Colonnes absentes de la vue : {manquantes} (lancer l'étape 07)")
    parties = decouper(df)

    scores, importances, preds = [], {}, {}
    for nom, features in ESSAIS.items():
        t0 = time.time()
        m = CatBoostRegressor(**PARAMS)
        m.fit(pool(parties["train"], features), eval_set=pool(parties["valid"], features),
              use_best_model=True)
        for partie in ("train", "valid", "test"):
            p = m.predict(pool(parties[partie], features))
            scores.append({"essai": nom, "partie": partie, "nb_variables": len(features),
                           "iterations": m.get_best_iteration(),
                           **metriques(parties[partie][CIBLE], p)})
            if partie != "train":
                preds[(nom, partie)] = p
        importances[nom] = pd.Series(m.get_feature_importance(), index=features)
        print(f"{nom:28s} : {time.time() - t0:4.0f} s, test MAPE "
              f"{scores[-1]['MAPE_%']:.3f} %")

    for partie in ("valid", "test"):        # référence RTE J-1 sur les mêmes heures
        d = parties[partie]
        scores.append({"essai": "RTE J-1", "partie": partie,
                       **metriques(d[CIBLE], d[REFERENCE_RTE])})
    scores = pd.DataFrame(scores)
    print()
    print(scores.pivot(index="essai", columns="partie", values="MAPE_%")
          .reindex(list(ESSAIS) + ["RTE J-1"]).round(3).to_string())

    # Où se fait la différence ? Erreur 2025 selon la couleur Tempo (jours rouges : grand froid).
    test = parties["test"]
    lignes = []
    for nom in ESSAIS:
        err = np.abs(test[CIBLE] - preds[(nom, "test")]) / test[CIBLE] * 100
        for couleur in ("bleu", "blanc", "rouge"):
            lignes.append({"essai": nom, "couleur": couleur,
                           "MAPE_%": err[test["tempo_couleur"] == couleur].mean()})
    par_couleur = pd.DataFrame(lignes).pivot(index="essai", columns="couleur", values="MAPE_%")
    print("\nMAPE 2025 selon la couleur Tempo du jour :")
    print(par_couleur.reindex(list(ESSAIS)).round(2).to_string())

    SORTIE.mkdir(exist_ok=True)
    scores.to_csv(SORTIE / "catboost_v1_comparaison.csv", index=False)
    par_couleur.to_csv(SORTIE / "catboost_v1_mape_par_couleur_2025.csv")
    pd.DataFrame(importances).round(2).to_csv(SORTIE / "catboost_v1_importance.csv")
    out = []
    for partie in ("valid", "test"):
        d = parties[partie]
        bloc = pd.DataFrame({"partie": partie, "reel_mw": d[CIBLE],
                             "rte_j1_mw": d[REFERENCE_RTE],
                             "tempo_couleur": d["tempo_couleur"]})
        for nom in ESSAIS:
            bloc[nom] = preds[(nom, partie)]
        out.append(bloc)
    pd.concat(out).to_parquet(SORTIE / "catboost_v1_predictions.parquet")


if __name__ == "__main__":
    main()
