"""CatBoost v2 : réglage des hyperparamètres avec Optuna.

Étapes :
  1. Optuna essaie des réglages (profondeur, vitesse d'apprentissage, l2...) :
     chaque essai s'entraîne sur 2012-2023 et est noté sur 2024 (RMSE), avec
     arrêt anticipé. 2025 n'est JAMAIS regardé pendant cette étape.
  2. On garde le meilleur réglage et le nombre d'arbres trouvé, puis on
     réentraîne sur 2012-2024 (une année de plus, la plus récente) et on teste
     sur 2025. Sans validation pour l'arrêt anticipé, on prend le nombre
     d'arbres trouvé à l'étape 1, augmenté de 8 % (8 % de données en plus).
  3. Pour savoir ce qui vient du réglage et ce qui vient de l'année en plus,
     on refait la même chose avec les réglages de v1. Chaque modèle final est
     entraîné avec 3 graines et on donne la moyenne.

Mêmes variables que CatBoost v1 « v0 + tous ».

Usage (depuis le dossier POWER, avec le python de Spyder) :
    python code/modeles/catboost_v2_optuna.py        (≈ 1 h sur 4 cœurs)
Sorties dans code/modeles/resultats/optuna/ :
    essais_optuna.csv (tous les essais), meilleurs_parametres.json, scores_finaux.csv
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
from catboost import CatBoostRegressor

from catboost_v1_tempo_evenements import ESSAIS, PARAMS, pool
from commun import bloquer_sans_test_final, CIBLE, REFERENCE_RTE, ajouter_features_v0, charger_base, decouper, metriques

SORTIE = Path(__file__).resolve().parent / "resultats" / "optuna"
FEATURES = ESSAIS["v0 + tous"]
DUREE_MAX_S = 45 * 60          # temps donné à Optuna
GRAINES = (42, 7, 2025)


def main() -> None:
    bloquer_sans_test_final("catboost_v2_optuna.py")
    df = ajouter_features_v0(charger_base())
    parties = decouper(df)
    tr, va, te = (pool(parties[k], FEATURES) for k in ("train", "valid", "test"))
    trva = pool(pd.concat([parties["train"], parties["valid"]]), FEATURES)

    def objectif(essai: optuna.Trial) -> float:
        p = {**PARAMS,
             "depth": essai.suggest_int("depth", 4, 10),
             "learning_rate": essai.suggest_float("learning_rate", 0.02, 0.2, log=True),
             "l2_leaf_reg": essai.suggest_float("l2_leaf_reg", 0.5, 50, log=True),
             "random_strength": essai.suggest_float("random_strength", 0.1, 10, log=True),
             "bagging_temperature": essai.suggest_float("bagging_temperature", 0, 2),
             "border_count": essai.suggest_categorical("border_count", [128, 254]),
             "iterations": 6000, "od_wait": 150}
        t0 = time.time()
        m = CatBoostRegressor(**p)
        m.fit(tr, eval_set=va, use_best_model=True)
        pred = m.predict(va)
        s = metriques(parties["valid"][CIBLE], pred)
        essai.set_user_attr("arbres", m.get_best_iteration() + 1)
        essai.set_user_attr("MAPE_valid_%", s["MAPE_%"])
        essai.set_user_attr("duree_s", round(time.time() - t0))
        print(f"essai {essai.number:3d} : RMSE 2024 {s['RMSE_MW']:.0f} MW, MAPE {s['MAPE_%']:.3f} %, "
              f"{m.get_best_iteration() + 1} arbres, {time.time() - t0:.0f} s, {essai.params}")
        return s["RMSE_MW"]

    etude = optuna.create_study(direction="minimize",
                                sampler=optuna.samplers.TPESampler(seed=42))
    # Premier essai = réglages de v1, pour partir d'une référence connue.
    etude.enqueue_trial({"depth": 8, "learning_rate": 0.05, "l2_leaf_reg": 3,
                         "random_strength": 1, "bagging_temperature": 1, "border_count": 254})
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    etude.optimize(objectif, timeout=DUREE_MAX_S)

    SORTIE.mkdir(parents=True, exist_ok=True)
    etude.trials_dataframe().to_csv(SORTIE / "essais_optuna.csv", index=False)
    best = etude.best_trial
    print(f"\n{len(etude.trials)} essais. Meilleur : n° {best.number}, RMSE 2024 {best.value:.0f} MW, "
          f"MAPE {best.user_attrs['MAPE_valid_%']:.3f} %, {best.user_attrs['arbres']} arbres")
    print(best.params)
    json.dump({"params": best.params, "arbres_2012_2023": best.user_attrs["arbres"],
               "RMSE_valid_MW": best.value, "MAPE_valid_%": best.user_attrs["MAPE_valid_%"]},
              open(SORTIE / "meilleurs_parametres.json", "w"), indent=2)

    # ---- étape 2-3 : modèles finaux, 3 graines
    v1 = etude.trials[0]
    reglages = {"v1 (réglages d'origine)": (v1.params, v1.user_attrs["arbres"]),
                "v2 (réglages Optuna)": (best.params, best.user_attrs["arbres"])}
    lignes = []
    for nom, (prm, arbres) in reglages.items():
        for graine in GRAINES:
            base = {**PARAMS, **prm, "random_seed": graine}
            # a) entraîné sur 2012-2023, arrêt anticipé sur 2024 (comme v1)
            m = CatBoostRegressor(**{**base, "iterations": 6000, "od_wait": 150})
            m.fit(tr, eval_set=va, use_best_model=True)
            lignes.append({"reglages": nom, "entrainement": "2012-2023", "graine": graine,
                           "arbres": m.get_best_iteration() + 1,
                           **metriques(parties["test"][CIBLE], m.predict(te))})
            # b) réentraîné sur 2012-2024, nombre d'arbres fixé
            n = int(round(arbres * len(trva.get_label()) / len(tr.get_label())))
            base = {k: v for k, v in base.items() if not k.startswith("od_")}
            m = CatBoostRegressor(**{**base, "iterations": n})
            m.fit(trva)
            lignes.append({"reglages": nom, "entrainement": "2012-2024", "graine": graine,
                           "arbres": n, **metriques(parties["test"][CIBLE], m.predict(te))})
            print(lignes[-2]["reglages"], graine, f"{lignes[-2]['MAPE_%']:.3f} / {lignes[-1]['MAPE_%']:.3f}")
    res = pd.DataFrame(lignes)
    res.to_csv(SORTIE / "scores_finaux_par_graine.csv", index=False)
    resume = res.groupby(["reglages", "entrainement"])[["MAPE_%", "RMSE_MW", "MAE_MW"]] \
        .agg(["mean", "std"]).round(3)
    rte = metriques(parties["test"][CIBLE], parties["test"][REFERENCE_RTE])
    resume.to_csv(SORTIE / "scores_finaux.csv")
    print("\nTest 2025 (moyenne et écart-type sur 3 graines) :")
    print(resume.to_string())
    print(f"RTE J-1 : MAPE {rte['MAPE_%']:.3f} %, RMSE {rte['RMSE_MW']:.0f} MW")


if __name__ == "__main__":
    main()
