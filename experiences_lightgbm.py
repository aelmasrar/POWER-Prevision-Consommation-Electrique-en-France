"""Essais LightGBM avec validation glissante (projet POWER).

Trois plis, toujours dans l'ordre du temps, arrêt anticipé sur l'année de
validation de chaque pli :

  pli 1 : entraînement <= 2021, validation 2022
  pli 2 : entraînement <= 2022, validation 2023
  pli 3 : entraînement <= 2023, validation 2024  (découpage officiel)

2025 n'est jamais utilisée. Un réglage n'est gardé que s'il améliore la
moyenne des trois années, et si possible chacune d'elles.

Lancer :  python experiences_lightgbm.py reference lag336 ...
          python experiences_lightgbm.py --liste
Les résultats s'ajoutent à resultats/experiences_lightgbm.csv.
"""

import os
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

import train_lightgbm as base

PLIS = [(2021, 2022), (2022, 2023), (2023, 2024)]
CACHE = os.environ.get("CACHE_BASE")  # copie locale de la vue, facultative
SORTIE = "resultats/experiences_lightgbm.csv"

PEU_UTILES = ["fin_annee", "vacances_zone_a", "vacances_zone_b",
              "vacances_zone_c", "est_weekend", "mois"]

# Chaque essai : variables à ajouter / retirer, paramètres modifiés, poids.
# Les paramètres s'appliquent PAR-DESSUS train_lightgbm.PARAMS. Les essais du
# 24/11/2026 ont été faits avec l'ancien PARAMS (3000 arbres, pas 0,03,
# 63 feuilles, 50 lignes, colsample 0,8) ; depuis, PARAMS = combo_400_lr005,
# donc "reference" désigne ce nouveau réglage.
# pont, veille_ferie, lendemain_ferie : dans la référence depuis le 06/12/2026
# (32 variables, calculées par preparer). Les essais « pont* » plus bas sont
# donc identiques à la référence ; gardés pour l'historique.
ESSAIS = {
    "reference": {},
    "lag336": {"ajout": ["lag_336h"]},
    "geopol": {"ajout": ["evt_geopolitique"]},
    "lag336_geopol": {"ajout": ["lag_336h", "evt_geopolitique"]},
    "lr006": {"params": {"learning_rate": 0.06, "n_estimators": 6000}},
    "feuilles31": {"params": {"num_leaves": 31, "min_child_samples": 100}},
    "feuilles31_200": {"params": {"num_leaves": 31, "min_child_samples": 200}},
    "lambda5": {"params": {"reg_lambda": 5}},
    "col06": {"params": {"colsample_bytree": 0.6}},
    "sans_peu_utiles": {"retrait": PEU_UTILES},
    "degres_jours": {"ajout": ["dj_chauffage", "dj_chauffage_24h"]},
    "linear_tree": {"params": {"linear_tree": True, "linear_lambda": 1.0}},
    "poids_recents": {"poids": "recents"},
    # Deuxième tour : combinaison des deux gagnants du premier.
    "combo": {"params": {"num_leaves": 31, "min_child_samples": 200,
                         "colsample_bytree": 0.6}},
    "combo_400": {"params": {"num_leaves": 31, "min_child_samples": 400,
                             "colsample_bytree": 0.6}},
    "combo_15": {"params": {"num_leaves": 15, "min_child_samples": 200,
                            "colsample_bytree": 0.6}},
    "combo_lr005": {"params": {"num_leaves": 31, "min_child_samples": 200,
                               "colsample_bytree": 0.6,
                               "learning_rate": 0.05, "n_estimators": 8000}},
    # Juillet-août : effet des températures lissées.
    "sans_temp_lisse": {"retrait": ["temp_moy_24h", "temp_moy_72h"]},
    # Troisième tour, autour du meilleur (combo_400).
    "combo_800": {"params": {"num_leaves": 31, "min_child_samples": 800,
                             "colsample_bytree": 0.6}},
    "combo_400_lr005": {"params": {"num_leaves": 31, "min_child_samples": 400,
                                   "colsample_bytree": 0.6,
                                   "learning_rate": 0.05,
                                   "n_estimators": 8000}},
    # Lissage seulement côté froid : degrés-jours lissés à la place.
    "combo_400_dj": {"params": {"num_leaves": 31, "min_child_samples": 400,
                                "colsample_bytree": 0.6},
                     "retrait": ["temp_moy_24h", "temp_moy_72h"],
                     "ajout": ["dj_chauffage_24h", "dj_chauffage_72h"]},
    # Quatrième tour, sur le nouveau PARAMS (= combo_400_lr005).
    "v2_reference": {},
    "v2_poids15": {"poids": "recents", "facteur": 1.5},
    "v2_poids2": {"poids": "recents", "facteur": 2.0},
    "v2_linear10": {"params": {"linear_tree": True, "linear_lambda": 10.0}},
    "v2_linear100": {"params": {"linear_tree": True, "linear_lambda": 100.0}},
    "v2_linear1000": {"params": {"linear_tree": True, "linear_lambda": 1000.0}},
    # 29/11/2026 : ponts surestimés de 2,5 GW en 2024 (analyse_erreurs_lightgbm.py).
    "pont": {"ajout": ["pont"]},
    "pont_veille_lendemain": {"ajout": ["pont", "veille_ferie", "lendemain_ferie"]},
    # Même chose avec d'autres graines, pour séparer l'effet du hasard.
    "reference_g1": {"params": {"random_state": 1}},
    "reference_g2": {"params": {"random_state": 2}},
    "pont_g1": {"ajout": ["pont"], "params": {"random_state": 1}},
    "pont_g2": {"ajout": ["pont"], "params": {"random_state": 2}},
    "pvl_g1": {"ajout": ["pont", "veille_ferie", "lendemain_ferie"],
               "params": {"random_state": 1}},
    "pvl_g2": {"ajout": ["pont", "veille_ferie", "lendemain_ferie"],
               "params": {"random_state": 2}},
}


def charger():
    if CACHE and os.path.exists(CACHE):
        df = pd.read_pickle(CACHE)
        print(f"Base lue dans le cache : {len(df)} lignes")
        return df
    df = base.charger()
    if CACHE:
        df.to_pickle(CACHE)
    return df


def variables_en_plus(df):
    """Variables candidates, calculées pour tous les essais."""
    grille = pd.date_range(df.index.min(), df.index.max(), freq="h", tz="UTC")
    conso = df[base.TARGET_COL].reindex(grille)
    # Même créneau deux semaines plus tôt (>= 48 h, règle respectée).
    df["lag_336h"] = conso.shift(336).reindex(df.index)
    # Degrés-jours de chauffage : 0 quand il fait doux, grandit avec le froid.
    df["dj_chauffage"] = np.maximum(0, 15 - df["temperature_c"])
    df["dj_chauffage_24h"] = np.maximum(0, 15 - df["temp_moy_24h"])
    df["dj_chauffage_72h"] = np.maximum(0, 15 - df["temp_moy_72h"])
    return df


def poids(index, mode, facteur=2.0):
    if mode != "recents":
        return None
    # Années depuis 2022 (après la crise de l'énergie) pèsent `facteur` fois.
    return np.where(index.year >= 2022, facteur, 1.0)


def lancer(nom, df, features, cat):
    essai = ESSAIS[nom]
    feats = [f for f in features if f not in essai.get("retrait", [])]
    feats += [f for f in essai.get("ajout", []) if f not in feats]
    cats = [c for c in cat if c in feats]
    params = {**base.PARAMS, **essai.get("params", {})}
    d = df.dropna(subset=feats)

    lignes = []
    for fin_train, annee_val in PLIS:
        train = d[d.index.year <= fin_train]
        valid = d[d.index.year == annee_val]
        t0 = time.time()
        model = lgb.LGBMRegressor(**params)
        model.fit(train[feats], train[base.TARGET_COL],
                  sample_weight=poids(train.index, essai.get("poids"),
                                      essai.get("facteur", 2.0)),
                  eval_set=[(valid[feats], valid[base.TARGET_COL])],
                  categorical_feature=cats,
                  callbacks=[lgb.early_stopping(100, verbose=False)])
        # Convention commune : heures où la prévision RTE existe.
        v = valid[valid["prevision_j1_mw"].notna()]
        p = pd.Series(model.predict(v[feats]), index=v.index)
        s = base.scores(v[base.TARGET_COL], p)
        ligne = dict(essai=nom, validation=annee_val,
                     arbres=model.best_iteration_,
                     max_arbres=params["n_estimators"],
                     minutes=round((time.time() - t0) / 60, 1), **s)
        # Erreurs par saison, pour juillet-août et l'hiver.
        mois = v.index.tz_convert("Europe/Paris").month
        err = (p - v[base.TARGET_COL]).abs()
        ligne["mae_juil_aout"] = float(err[np.isin(mois, [7, 8])].mean())
        ligne["mae_hiver"] = float(err[np.isin(mois, [12, 1, 2])].mean())
        ligne["mae_pics75"] = float(err[v[base.TARGET_COL] > 75000].mean())
        ponts = v["pont"] == 1
        ligne["mae_ponts"] = float(err[ponts].mean())
        ligne["biais_ponts"] = float((p - v[base.TARGET_COL])[ponts].mean())
        ligne["heures_ponts"] = int(ponts.sum())
        lignes.append(ligne)
        print(f"  {nom:16s} {annee_val}  MAE {s['mae']:5.0f}  RMSE "
              f"{s['rmse']:5.0f}  MAPE {s['mape']:.2f} %  biais "
              f"{s['biais']:+5.0f}  arbres {model.best_iteration_}"
              f"/{params['n_estimators']}  ponts MAE {ligne['mae_ponts']:.0f}"
              f" biais {ligne['biais_ponts']:+.0f} ({ligne['heures_ponts']} h)"
              f"  ({ligne['minutes']} min)",
              flush=True)
    res = pd.DataFrame(lignes)
    m = res[["mae", "rmse", "mape", "biais"]].mean()
    print(f"  {nom:16s} MOYENNE  MAE {m['mae']:5.0f}  RMSE {m['rmse']:5.0f}  "
          f"MAPE {m['mape']:.2f} %  biais {m['biais']:+5.0f}", flush=True)
    return res


def main():
    noms = [a for a in sys.argv[1:] if not a.startswith("--")]
    if "--liste" in sys.argv or not noms:
        print("Essais :", ", ".join(ESSAIS))
        return
    inconnus = [n for n in noms if n not in ESSAIS]
    if inconnus:
        raise SystemExit(f"essais inconnus : {inconnus}")

    df, features, cat = base.preparer(charger())
    # preparer a déjà calculé temp_moy_24h ; evt_geopolitique est dans la vue.
    df = variables_en_plus(df)
    os.makedirs(os.path.dirname(SORTIE), exist_ok=True)
    for nom in noms:
        res = lancer(nom, df, features, cat)
        res.to_csv(SORTIE, mode="a", index=False,
                   header=not os.path.exists(SORTIE))


if __name__ == "__main__":
    main()
