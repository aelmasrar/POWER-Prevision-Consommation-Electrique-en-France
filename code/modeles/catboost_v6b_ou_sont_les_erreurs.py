"""CatBoost v6b : où se trompe le modèle AVEC est_pont (validation sur 3 ans) ?

Même protocole que catboost_v6_ponts_validation_3ans.py, essai « avec est_pont » seulement,
3 graines, mais on GARDE la prévision de chaque heure de 2022, 2023 et 2024 (moyenne des graines)
pour découper l'erreur : par type de jour, par mois, par heure, et les pires jours.

Usage (Spyder, Exécuter, sans argument ; ~6 min sur 4 cœurs) :
    python code/modeles/catboost_v6b_ou_sont_les_erreurs.py
Sorties dans code/modeles/resultats/v6_ponts_validation_3ans/ :
    predictions_2022_2024.parquet, erreurs_par_type_de_jour.csv, erreurs_par_mois.csv,
    erreurs_par_heure.csv, pires_jours.csv
"""
from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import pandas as pd

import catboost_v3_meteo_prevue_cv as v3
from catboost_v5_ponts import ESSAIS, REGLAGE, verifier_ponts
from commun import CIBLE, REFERENCE_RTE

SORTIE = Path(__file__).resolve().parent / "resultats" / "v6_ponts_validation_3ans"


def type_de_jour(j: pd.DataFrame) -> pd.Series:
    """Une étiquette par jour (dans l'ordre de priorité)."""
    ferie = j["est_ferie"].astype(bool)
    veille = ferie.shift(-1, fill_value=False) & ~ferie & ~j["est_weekend"].astype(bool)
    lendemain = ferie.shift(1, fill_value=False) & ~ferie & ~j["est_weekend"].astype(bool)
    t = pd.Series("jour ouvré normal", index=j.index)
    t[j["est_weekend"].astype(bool)] = "week-end"
    t[(j["periode_noel"].astype(bool) | j["fin_annee"].astype(bool))
      & ~j["est_weekend"].astype(bool)] = "fêtes de fin d'année (ouvré)"
    t[veille | lendemain] = "veille / lendemain de férié"
    t[j["est_pont"].astype(bool)] = "pont"
    t[ferie] = "férié"
    return t


def tableau(e: pd.DataFrame, cle) -> pd.DataFrame:
    g = e.groupby(cle)
    t = pd.DataFrame({
        "heures": g.size(),
        "MAPE_%": g["ape"].mean(),
        "biais_MW": g["err"].mean(),
        "MAPE_RTE_%": g["ape_rte"].mean(),
        "part_erreur_%": g["abs"].sum() / e["abs"].sum() * 100,
    })
    t["part_heures_%"] = t["heures"] / len(e) * 100
    return t.round(2)


def main() -> None:
    verifier_ponts()
    mesuree, mixte, dispo = v3.charger_deux_bases()
    SORTIE.mkdir(parents=True, exist_ok=True)
    v3.FEATURES = ESSAIS["avec est_pont"]
    morceaux = []
    for annee in v3.ANNEES_CV:
        train = v3.annees(mesuree, 2012, annee - 1)
        valid = v3.annees(mixte, annee, annee)
        if annee == 2024:
            valid = valid[dispo.reindex(valid.index)]
        p = np.mean([v3.predire(v3.entrainer(train, valid, REGLAGE, g), valid)
                     for g in v3.GRAINES], axis=0)
        morceaux.append(valid.assign(prevu=p))
        print(f"{annee} fait", flush=True)
    e = pd.concat(morceaux)
    e["err"] = e["prevu"] - e[CIBLE]
    e["abs"] = e["err"].abs()
    e["ape"] = e["abs"] / e[CIBLE] * 100
    e["ape_rte"] = (e[REFERENCE_RTE] - e[CIBLE]).abs() / e[CIBLE] * 100
    hl = pd.to_datetime(e["heure_locale"])
    e["jour"] = hl.dt.date
    e["heure"] = hl.dt.hour
    e["mois"] = hl.dt.month
    e["annee"] = hl.dt.year

    jours = e.groupby("jour")[["est_ferie", "est_weekend", "est_pont", "periode_noel", "fin_annee"]].first()
    jours = jours.reindex(pd.date_range(min(jours.index), max(jours.index)).date)
    jours = jours.ffill()                    # trous éventuels (janvier 2024 sans météo prévue)
    e["type_jour"] = e["jour"].map(type_de_jour(jours))
    e[["prevu", CIBLE, REFERENCE_RTE, "type_jour"]].to_parquet(SORTIE / "predictions_2022_2024.parquet")

    print(f"MAPE 3 ans : {e['ape'].mean():.3f} %")
    for nom, cle in (("type_de_jour", "type_jour"), ("mois", "mois"), ("heure", "heure")):
        t = tableau(e, cle)
        t.to_csv(SORTIE / f"erreurs_par_{nom}.csv")
        print(f"\nPar {nom} :\n", t.to_string())

    d = e.groupby("jour").agg(type_jour=("type_jour", "first"), MAPE=("ape", "mean"),
                              biais_MW=("err", "mean"), temp=("temperature_c", "mean"),
                              MAPE_RTE=("ape_rte", "mean"))
    d["dtemp_7j"] = d["temp"] - d["temp"].shift(7)
    pires = d.sort_values("MAPE", ascending=False).head(25).round(2)
    pires.to_csv(SORTIE / "pires_jours.csv")
    print("\n25 pires jours :\n", pires.to_string())
    # part de l'erreur dans les 5 % de pires jours
    seuil = d["MAPE"].quantile(0.95)
    part = e[e["jour"].map(d["MAPE"]) >= seuil]["abs"].sum() / e["abs"].sum() * 100
    print(f"\nLes 5 % de pires jours font {part:.1f} % de l'erreur totale")


if __name__ == "__main__":
    main()
