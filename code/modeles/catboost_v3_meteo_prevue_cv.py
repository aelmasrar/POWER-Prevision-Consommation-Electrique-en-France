"""CatBoost v3 : protocole commun du groupe (météo PRÉVUE + réglage validé sur 3 ans).

Demande du chef de groupe pour comparer les 3 modèles à égalité :
  1. Prévoir avec la météo PRÉVUE (fichier du groupe, 2024-2025 seulement) au lieu
     de la météo mesurée.
  2. Choisir les réglages par validation sur 3 années : pour chaque réglage,
     entraîner sur les années avant 2022 et noter 2022, puis avant 2023 -> 2023,
     puis avant 2024 -> 2024 ; garder le réglage de meilleure erreur MOYENNE.
  3. Valider ce réglage sur 2024 (entraîné 2012-2023). Le test 2025 n'est calculé que si
     TEST_FINAL = True dans commun.py (test final de janvier) ; sinon 2025 n'est pas lu.
  4. Mesurer le surapprentissage : écart entre l'erreur sur les années
     d'entraînement et l'erreur sur l'année de validation, avant et après.

Météo :
  - La météo prévue n'existe que pour 2024-2025 (et pas avant le 19/01/2024 11 h UTC).
    L'entraînement se fait donc forcément sur la météo MESURÉE (2012-2023), et on
    prévoit 2024 et 2025 avec la météo PRÉVUE (c'est ce qui se passe en vrai : on
    apprend sur le passé mesuré, on prévoit le lendemain avec la prévision).
  - Les plis 2022 et 2023 n'ont pas de météo prévue : ils sont notés avec la mesurée.
  - Les 444 premières heures de 2024 sans prévision gardent la météo mesurée pour
    calculer les variables, mais sont RETIRÉES des scores 2024 (tous les modèles sont
    notés sur les mêmes 8 339 heures).
  - Les moyennes de température 24 h / 72 h sont recalculées sur la série prévue.

Mêmes 37 variables que CatBoost v1 « v0 + tous ». Lags conso >= 48 h, has_time=True.

Usage (depuis le dossier POWER, avec le python de Spyder ; environ 40 min sur 4 cœurs) :
    python code/modeles/catboost_v3_meteo_prevue_cv.py
    python code/modeles/catboost_v3_meteo_prevue_cv.py --sans-tempo   (35 variables, sans Tempo :
        choix du groupe ; sorties dans resultats/v3_meteo_prevue_cv_sans_tempo/)
Entrée en plus de la base : donnees/meteo_prevue/meteo_prevue_horaire.parquet
Sorties dans code/modeles/resultats/v3_meteo_prevue_cv/ :
    cv_par_pli.csv, cv_resume.csv, final_par_graine.csv, final_resume.csv,
    predictions_2024_2025.parquet
"""
from __future__ import annotations

import argparse
import itertools
import time
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor

from catboost_v1_tempo_evenements import ESSAIS, PARAMS, TEMPO, pool
from commun import (CIBLE, RACINE, REFERENCE_RTE, TEST_FINAL, ajouter_features_v0, charger_base,
                    metriques)

SORTIE = Path(__file__).resolve().parent / "resultats" / "v3_meteo_prevue_cv"
FICHIER_PREVUE = RACINE / "donnees" / "meteo_prevue" / "meteo_prevue_horaire.parquet"
METEO = ["temperature_c", "humidite_pct", "vent_ms", "rayonnement_wm2",
         "ensoleillement_min", "precipitation_mm"]
FEATURES = ESSAIS["v0 + tous"]
ANNEES_CV = (2022, 2023, 2024)
GRAINES = (42, 7, 2025)
# Grille centrée sur ce qui freine le surapprentissage : arbres moins profonds,
# régularisation l2 plus forte. Vitesse d'apprentissage fixée (0,05 comme v1).
GRILLE = [{"depth": d, "l2_leaf_reg": l} for d, l in itertools.product((4, 6, 8), (3, 10, 30))]
BASE = {**PARAMS, "iterations": 8000, "od_wait": 200}
V1 = {"depth": 8, "l2_leaf_reg": 3}


def charger_deux_bases() -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Base météo mesurée, base météo prévue (2024-2025 remplacées), masque des heures prévues."""
    brut = charger_base()
    prevue = pd.read_parquet(FICHIER_PREVUE).reset_index()
    prevue = prevue[prevue["code_region"] == "FR"].copy()
    prevue["heure_utc"] = pd.to_datetime(prevue["heure_utc"], utc=True)
    prevue = prevue.set_index("heure_utc")[METEO].astype(float)
    if prevue.index.duplicated().any():
        raise SystemExit("Heures en double dans la météo prévue")
    prevue = prevue.reindex(brut.index)                  # NaN hors 2024-2025
    dispo = prevue.notna().all(axis=1)

    mixte = brut.copy()
    for c in METEO:
        mixte[c] = mixte[c].astype(float)
        mixte.loc[dispo, c] = prevue.loc[dispo, c]
    print(f"Météo prévue : {int(dispo.sum())} heures de {dispo[dispo].index[0]} "
          f"à {dispo[dispo].index[-1]}")
    return ajouter_features_v0(brut), ajouter_features_v0(mixte), dispo


def annees(df: pd.DataFrame, a: int, b: int) -> pd.DataFrame:
    df = df[df[CIBLE].notna()]
    return df[(df.index.year >= a) & (df.index.year <= b)]


def entrainer(train: pd.DataFrame, valid: pd.DataFrame, reglage: dict, graine: int = 42,
              iterations: int | None = None) -> CatBoostRegressor:
    p = {**BASE, **reglage, "random_seed": graine}
    m = CatBoostRegressor(**p) if iterations is None else CatBoostRegressor(
        **{k: v for k, v in p.items() if not k.startswith("od_")} | {"iterations": iterations})
    if iterations is None:
        m.fit(pool(train, FEATURES), eval_set=pool(valid, FEATURES), use_best_model=True)
    else:
        m.fit(pool(train, FEATURES))
    return m


def predire(m, d):
    return m.predict(pool(d, FEATURES))


def main() -> None:
    global FEATURES, SORTIE
    a = argparse.ArgumentParser()
    a.add_argument("--sans-tempo", action="store_true",
                   help="retire tempo_blanc et tempo_rouge (choix du groupe, comme LightGBM)")
    if a.parse_args().sans_tempo:
        FEATURES = [f for f in FEATURES if f not in TEMPO]
        SORTIE = SORTIE.with_name(SORTIE.name + "_sans_tempo")
    print(f"{len(FEATURES)} variables, sorties dans {SORTIE}")
    mesuree, mixte, dispo = charger_deux_bases()
    SORTIE.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------ 1. validation sur 3 ans
    lignes = []
    for reglage, annee in itertools.product(GRILLE, ANNEES_CV):
        t0 = time.time()
        train = annees(mesuree, 2012, annee - 1)
        valid = annees(mixte, annee, annee)                # prévue si elle existe (2024)
        if annee == 2024:
            valid = valid[dispo.reindex(valid.index)]
        m = entrainer(train, valid, reglage)
        s_tr = metriques(train[CIBLE], predire(m, train))
        s_va = metriques(valid[CIBLE], predire(m, valid))
        lignes.append({**reglage, "annee_valid": annee, "arbres": m.get_best_iteration() + 1,
                       "MAPE_train_%": s_tr["MAPE_%"], "MAPE_valid_%": s_va["MAPE_%"],
                       "RMSE_train_MW": s_tr["RMSE_MW"], "RMSE_valid_MW": s_va["RMSE_MW"],
                       "duree_s": round(time.time() - t0)})
        print(f"depth {reglage['depth']} l2 {reglage['l2_leaf_reg']:>2} -> {annee} : "
              f"MAPE train {s_tr['MAPE_%']:.2f} % / valid {s_va['MAPE_%']:.2f} %, "
              f"{lignes[-1]['arbres']} arbres, {time.time() - t0:.0f} s", flush=True)
        pd.DataFrame(lignes).to_csv(SORTIE / "cv_par_pli.csv", index=False)

    cv = pd.DataFrame(lignes)
    resume = (cv.groupby(["depth", "l2_leaf_reg"])
              [["MAPE_train_%", "MAPE_valid_%", "RMSE_train_MW", "RMSE_valid_MW", "arbres"]]
              .mean().reset_index())
    resume["ecart_RMSE_MW"] = resume["RMSE_valid_MW"] - resume["RMSE_train_MW"]
    resume["ratio_RMSE"] = resume["RMSE_valid_MW"] / resume["RMSE_train_MW"]
    resume = resume.sort_values("MAPE_valid_%")
    resume.to_csv(SORTIE / "cv_resume.csv", index=False)
    print("\nMoyenne des 3 années de validation :\n", resume.round(3).to_string(index=False))
    meilleur = {k: int(resume.iloc[0][k]) for k in ("depth", "l2_leaf_reg")}
    print("Réglage retenu :", meilleur)

    # ------------------------------------------------ 2. avant / après, 3 graines
    train = annees(mesuree, 2012, 2023)
    trva = annees(mesuree, 2012, 2024)
    v24_mes = annees(mesuree, 2024, 2024)
    v24_mes = v24_mes[dispo.reindex(v24_mes.index)]
    v24_prv = annees(mixte, 2024, 2024)
    v24_prv = v24_prv[dispo.reindex(v24_prv.index)]
    t25_mes, t25_prv = annees(mesuree, 2025, 2025), annees(mixte, 2025, 2025)   # vides sans TEST_FINAL

    essais = {
        "avant : v1, météo mesurée": (V1, v24_mes, t25_mes),
        "v1, météo prévue": (V1, v24_prv, t25_prv),
        "après : réglage 3 ans, météo prévue": (meilleur, v24_prv, t25_prv),
    }
    lignes, preds = [], {}
    for (nom, (reglage, v24, t25)), graine in itertools.product(essais.items(), GRAINES):
        m = entrainer(train, v24, reglage, graine)
        arbres = m.get_best_iteration() + 1
        res = {"essai": nom, **reglage, "graine": graine, "arbres": arbres}
        parties = [("train 2012-2023", train), ("valid 2024", v24)]
        if TEST_FINAL:
            parties.append(("test 2025", t25))
        for partie, d in parties:
            p = predire(m, d)
            s = metriques(d[CIBLE], p)
            res[f"MAPE {partie}"], res[f"RMSE {partie}"] = s["MAPE_%"], s["RMSE_MW"]
            if graine == 42 and partie != "train 2012-2023":
                preds[(nom, partie)] = pd.Series(p, index=d.index)
        texte = (f"{nom:38s} graine {graine:4d} : train {res['MAPE train 2012-2023']:.2f} % / "
                 f"valid {res['MAPE valid 2024']:.2f} %")
        if TEST_FINAL:
            # Réentraîné sur 2012-2024 (nombre d'arbres x données en plus), testé sur 2025
            n = int(round(arbres * len(trva) / len(train)))
            m2 = entrainer(trva, None, reglage, graine, iterations=n)
            res["MAPE test 2025 (réentr. 2012-2024)"] = metriques(t25[CIBLE], predire(m2, t25))["MAPE_%"]
            texte += (f" / test {res['MAPE test 2025']:.2f} % "
                      f"/ test réentr. {res['MAPE test 2025 (réentr. 2012-2024)']:.2f} %")
        lignes.append(res)
        print(texte, flush=True)
        pd.DataFrame(lignes).to_csv(SORTIE / "final_par_graine.csv", index=False)

    fin = pd.DataFrame(lignes)
    cols = [c for c in fin.columns if c.startswith(("MAPE", "RMSE"))] + ["arbres"]
    fr = fin.groupby("essai", sort=False)[cols].mean()
    fr["écart RMSE valid-train MW"] = fr["RMSE valid 2024"] - fr["RMSE train 2012-2023"]
    fr["ratio RMSE valid/train"] = fr["RMSE valid 2024"] / fr["RMSE train 2012-2023"]
    rte24 = metriques(v24_prv[CIBLE], v24_prv[REFERENCE_RTE])
    fr.loc["RTE J-1", ["MAPE valid 2024", "RMSE valid 2024"]] = [rte24["MAPE_%"], rte24["RMSE_MW"]]
    if TEST_FINAL:
        rte25 = metriques(t25_prv[CIBLE], t25_prv[REFERENCE_RTE])
        fr.loc["RTE J-1", ["MAPE test 2025", "RMSE test 2025"]] = [rte25["MAPE_%"], rte25["RMSE_MW"]]
    fr.to_csv(SORTIE / "final_resume.csv")
    print("\nMoyenne sur 3 graines :\n", fr.round(3).T.to_string())

    out = pd.DataFrame({k[0] + " | " + k[1]: v for k, v in preds.items()})
    out.to_parquet(SORTIE / ("predictions_2024_2025.parquet" if TEST_FINAL else "predictions_2024.parquet"))


if __name__ == "__main__":
    main()
