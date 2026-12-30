"""CatBoost v8 : les consignes communes du groupe (journal/consignes_comparaison_equipe.md, 25/12/2026).

Ce script ne recode PAS la préparation : il importe celle du LightGBM officiel
(train_lightgbm.py du dépôt POWER-github), comme le demandent les consignes, pour avoir
exactement les mêmes données, les mêmes 33 variables et la même météo :
    charger() -> avec_meteo_prevue(df, meteo_tigge_comblee(), (2022, 2023, 2024), combler=True)
    -> preparer(df)
Seule différence : CatBoost reçoit saison et nom_ferie en cat_features (consigne).

Deux façons de noter 2024 (les consignes en donnent deux, voir le journal) :
  A. « officiel » (consignes § 2, comme LightGBM) : entraînement <= 2023, arrêt anticipé
     sur 2024 (patience 100), note sur 2024. Un peu optimiste : 2024 choisit le nombre d'arbres.
  B. « emboîté » (consignes § 6) : pour l'année A = 2022, 2023, 2024 :
     entraîner <= A-2, arrêt anticipé sur A-1 -> nombre d'arbres ; réentraîner <= A-1 avec
     ce nombre ; noter A. Aucune information de A ne sert au modèle.
Réglage : depth 6, l2 3, pas 0,05, choisi par catboost_v8_reglage.py (consignes § 6) ; 3 graines.

Heures notées (consignes § 4) : source_meteo TIGGE ou Open-Meteo, réel + prévu + RTE présents,
et présentes dans le fichier LightGBM du dépôt (resultats/predictions_2024_lightgbm.parquet).
Erreur = réel - prévision (consignes § 5 : biais positif = on sous-estime).

2025 n'est jamais lue : la base est coupée au 31/12/2024 dès le chargement.

Avant de lancer : « git pull » (il faut le train_lightgbm.py du 24/12), un fichier .env avec
DATABASE_URL à la racine, et pip install -r code/requirements.txt.
Usage (Spyder, Exécuter, sans argument ; environ 15 min sur 4 cœurs).
Sorties :
    resultats/comparaison/catboost_predictions_2024.parquet à la racine du dépôt (format des
        consignes § 1) ; hors du dépôt, dans code/modeles/resultats/v8_consignes/
    code/modeles/resultats/v8_consignes/ : scores_2024.csv, emboite_par_annee.csv,
        comparaison_lightgbm.csv
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool
from dotenv import load_dotenv

ICI = Path(__file__).resolve().parent
RACINE = ICI.parents[1]
# Le script marche depuis le dépôt du groupe (RACINE = le dépôt) ou depuis une copie de travail
# à côté du dépôt (POWER/ et POWER-github/ dans le même dossier).
DANS_LE_DEPOT = (RACINE / "train_lightgbm.py").exists()
DEPOT = RACINE if DANS_LE_DEPOT else Path(
    os.environ.get("POWER_GITHUB", RACINE.parent / "POWER-github"))
SORTIE = ICI / "resultats" / "v8_consignes"
FICHIER_COMMUN = (DEPOT / "resultats" / "comparaison" if DANS_LE_DEPOT else SORTIE
                  ) / "catboost_predictions_2024.parquet"
FICHIER_LGBM = DEPOT / "resultats" / "predictions_2024_lightgbm.parquet"

REGLAGE = dict(loss_function="RMSE", learning_rate=0.05, depth=6, l2_leaf_reg=3,
               has_time=True, thread_count=-1, verbose=0, allow_writing_files=False)
ARBRES_MAX, PATIENCE = 8000, 100
GRAINES = (42, 123, 456)
CIBLE, RTE = "conso_mw", "prevision_j1_mw"

sys.path.insert(0, str(DEPOT))
import train_lightgbm as tl  # noqa: E402  (préparation commune, ne pas recoder)

tl.DOSSIER_TIGGE = str(DEPOT / "donnees" / "meteo_prevue_tigge")


# ---------------------------------------------------------------- données communes
def source_meteo(index: pd.DatetimeIndex) -> pd.Series:
    """TIGGE / Open-Meteo / mesuree pour chaque heure, avec la même règle que
    meteo_tigge_comblee() : TIGGE complet d'abord, puis Open-Meteo (2024), sinon mesurée."""
    t = tl.charger_meteo_tigge()
    o = tl.charger_meteo_prevue()
    t_ok = t.notna().all(axis=1).reindex(index, fill_value=False)
    o_ok = o.notna().all(axis=1).reindex(index, fill_value=False)
    s = pd.Series("mesuree", index=index)
    a_remplacer = index.year.isin([2022, 2023, 2024])
    s[a_remplacer & o_ok.values] = "Open-Meteo"
    s[a_remplacer & t_ok.values] = "TIGGE"
    return s


def donnees(df: pd.DataFrame | None = None):
    if df is None:
        load_dotenv(RACINE / ".env")
        df = tl.charger()
    df = df[df.index < "2025-01-01"].copy()          # 2025 cachée jusqu'au test final
    src = source_meteo(df.index)
    df = tl.avec_meteo_prevue(df, tl.meteo_tigge_comblee(),
                              annees=(2022, 2023, 2024), combler=True)
    df, features, cat = tl.preparer(df)
    assert len(features) == 33, f"{len(features)} variables au lieu de 33"
    df["source_meteo"] = src.reindex(df.index)
    return df, features, cat


# ---------------------------------------------------------------- modèle
def pool(d, features, cat):
    return Pool(d[features], d[CIBLE], cat_features=cat)


def entrainer(train, arret, features, cat, graine, arbres=None):
    if arbres is None:
        m = CatBoostRegressor(iterations=ARBRES_MAX, random_seed=graine,
                              od_type="Iter", od_wait=PATIENCE, **REGLAGE)
        m.fit(pool(train, features, cat), eval_set=pool(arret, features, cat),
              use_best_model=True)
    else:
        m = CatBoostRegressor(iterations=arbres, random_seed=graine, **REGLAGE)
        m.fit(pool(train, features, cat))
    return m


# ---------------------------------------------------------------- scores (consignes § 5)
def indicateurs(reel: pd.Series, prevu: pd.Series) -> dict:
    e = reel - prevu                                      # positif = sous-estimé
    jour = e.groupby(e.index.tz_convert("Europe/Paris").date).mean()
    return {"MAE": e.abs().mean(), "RMSE": float(np.sqrt((e ** 2).mean())),
            "MAPE_%": (e.abs() / reel).mean() * 100, "biais": e.mean(),
            "pire_heure": e.abs().max(), "pire_jour": jour.abs().max(), "heures": len(e)}


def diebold_mariano(e1: pd.Series, e2: pd.Series, h: int = 168) -> tuple[float, float]:
    """DM sur la perte absolue, variance HAC (Newey-West, h retards). Stat < 0 : modèle 1 meilleur."""
    from scipy.stats import norm
    d = (e1.abs() - e2.abs()).to_numpy()
    n, dm = len(d), d.mean()
    dc = d - dm
    v = dc @ dc / n
    for k in range(1, h + 1):
        v += 2 * (1 - k / (h + 1)) * (dc[k:] @ dc[:-k]) / n
    stat = dm / np.sqrt(v / n)
    return float(stat), float(2 * norm.sf(abs(stat)))


def bootstrap_blocs(e1, e2, bloc=168, n=2000, graine=0):
    """Écart de MAE (1 - 2) et intervalle 95 % par bootstrap par blocs de 168 h."""
    d = (e1.abs() - e2.abs()).to_numpy()
    rng = np.random.default_rng(graine)
    nb = int(np.ceil(len(d) / bloc))
    debuts = rng.integers(0, len(d) - bloc, size=(n, nb))
    moy = np.array([np.concatenate([d[s:s + bloc] for s in ligne])[:len(d)].mean()
                    for ligne in debuts])
    return float(d.mean()), float(np.percentile(moy, 2.5)), float(np.percentile(moy, 97.5))


# ---------------------------------------------------------------- main
def main(df=None):
    t0 = time.time()
    SORTIE.mkdir(parents=True, exist_ok=True)
    FICHIER_COMMUN.parent.mkdir(parents=True, exist_ok=True)
    df, features, cat = donnees(df)
    an = df.index.year
    print(f"{len(features)} variables, catégorielles : {cat}")
    print(df[an >= 2022].groupby([df.index.year[an >= 2022], "source_meteo"]).size())

    # ---- A. officiel : <= 2023, arrêt anticipé sur 2024
    train, valid = df[an <= 2023], df[an == 2024]
    preds_a = {}
    for g in GRAINES:
        m = entrainer(train, valid, features, cat, g)
        preds_a[g] = pd.Series(m.predict(valid[features]), index=valid.index)
        print(f"A graine {g} : arrêt à {m.get_best_iteration() + 1} arbres "
              f"({time.time() - t0:.0f} s)", flush=True)

    # Fichier commun (§ 1) : toutes les heures 2024, graine 42 (comme LightGBM random_state=42)
    commun = pd.DataFrame({"heure_utc": valid.index, "reel_mw": valid[CIBLE].values,
                           "prevu_mw": preds_a[42].values, "rte_j1_mw": valid[RTE].values,
                           "source_meteo": valid["source_meteo"].values})
    commun.to_parquet(FICHIER_COMMUN, index=False)

    # ---- B. emboîté (§ 6)
    preds_b, lignes_b = {}, []
    for annee in (2022, 2023, 2024):
        for g in GRAINES:
            m0 = entrainer(df[an <= annee - 2], df[an == annee - 1], features, cat, g)
            arbres = m0.get_best_iteration() + 1
            m = entrainer(df[an <= annee - 1], None, features, cat, g, arbres=arbres)
            v = df[an == annee]
            preds_b[(annee, g)] = pd.Series(m.predict(v[features]), index=v.index)
            note = v[v["source_meteo"].ne("mesuree") & v[RTE].notna()]
            s = indicateurs(note[CIBLE], preds_b[(annee, g)][note.index])
            lignes_b.append({"annee": annee, "graine": g, "arbres": arbres, **s})
            print(f"B {annee} graine {g} : {arbres} arbres, MAE {s['MAE']:.0f} MW "
                  f"({time.time() - t0:.0f} s)", flush=True)
        note = df[(an == annee) & df["source_meteo"].ne("mesuree") & df[RTE].notna()]
        for nom, p in [("RTE J-1", note[RTE]), ("naïve 7 j", note["lag_168h"])]:
            lignes_b.append({"annee": annee, "graine": nom, **indicateurs(note[CIBLE], p)})
    pd.DataFrame(lignes_b).to_csv(SORTIE / "emboite_par_annee.csv", index=False)

    # ---- heures notées 2024 (§ 4), communes avec LightGBM
    lgbm = pd.read_parquet(FICHIER_LGBM)["prediction"] if FICHIER_LGBM.exists() else None
    note = valid[valid["source_meteo"].ne("mesuree") & valid[RTE].notna()]
    if lgbm is not None:
        note = note[note.index.isin(lgbm.dropna().index)]
    y = note[CIBLE]
    lignes = []
    for g in GRAINES:
        lignes.append({"prevision": f"CatBoost A graine {g}", **indicateurs(y, preds_a[g][y.index])})
    lignes.append({"prevision": "CatBoost A moyenne 3 graines",
                   **indicateurs(y, pd.concat(preds_a, axis=1).mean(axis=1)[y.index])})
    for g in GRAINES:
        lignes.append({"prevision": f"CatBoost B graine {g}",
                       **indicateurs(y, preds_b[(2024, g)][y.index])})
    if lgbm is not None:
        lignes.append({"prevision": "LightGBM (fichier du dépôt)", **indicateurs(y, lgbm[y.index])})
        lignes.append({"prevision": "Moyenne CatBoost A g42 + LightGBM",
                       **indicateurs(y, (preds_a[42][y.index] + lgbm[y.index]) / 2)})
    lignes.append({"prevision": "RTE J-1", **indicateurs(y, note[RTE])})
    lignes.append({"prevision": "Naïve 7 jours", **indicateurs(y, note["lag_168h"])})
    tab = pd.DataFrame(lignes)
    tab.to_csv(SORTIE / "scores_2024.csv", index=False)
    print(tab.round(2).to_string(index=False))

    if lgbm is not None:
        e_cb, e_lg, e_rte = y - preds_a[42][y.index], y - lgbm[y.index], y - note[RTE]
        e_moy = (e_cb + e_lg) / 2                          # erreur de la moyenne des deux
        comp = []
        for a, e1, b, e2 in [("CatBoost", e_cb, "LightGBM", e_lg),
                             ("CatBoost", e_cb, "RTE J-1", e_rte),
                             ("Moyenne des deux", e_moy, "LightGBM", e_lg),
                             ("Moyenne des deux", e_moy, "CatBoost", e_cb)]:
            dm, p = diebold_mariano(e1, e2)
            ecart, bas, haut = bootstrap_blocs(e1, e2)
            comp.append({"modele": a, "contre": b, "écart MAE (MW)": ecart, "IC95 bas": bas,
                         "IC95 haut": haut, "DM": dm, "p": p,
                         "corr. erreurs": float(np.corrcoef(e1, e2)[0, 1])})
        comp = pd.DataFrame(comp)
        comp.to_csv(SORTIE / "comparaison_lightgbm.csv", index=False)
        print(comp.round(3).to_string(index=False))
    print(f"Terminé en {(time.time() - t0) / 60:.0f} min")


if __name__ == "__main__":
    main()
