"""
Étape 8a : télécharger et mettre au pas horaire la consommation des 12 régions.

Source : ODRÉ, jeu « eco2mix-regional-cons-def » (éCO2mix régional consolidé et
définitif, RTE). Pas de compte ni de clé d'API. Corse non couverte par RTE.
Les données régionales commencent le 1er janvier 2013 à 00:00 heure de Paris
(vérifié le 29/11/2026) : il n'y a RIEN pour 2012. La base régionale va donc de 2013
à 2025, alors que la France entière commence en 2012.

Même règles que les étapes 1 et 2 pour la France :
- le fichier brut est gardé tel quel dans donnees/brut/ ;
- une ligne = une heure (UTC, début de l'heure) et une région ;
- la valeur horaire = moyenne des valeurs publiées dans l'heure (pas de 30 min, donc
  la moyenne de :00 et :30), en MW ;
- les lignes fictives que RTE ajoute pour l'heure qui n'existe pas au passage à
  l'heure d'été sont retirées (mêmes lignes recopiées que dans le fichier national) ;
- aucun autre nettoyage : les trous restent vides.

Entrées  : téléchargement ODRÉ (ou le fichier déjà présent dans donnees/brut/)
           donnees/base/v_base_modele.parquet ou base_power_horaire.parquet (France,
           seulement pour la vérification)
Sorties  : donnees/brut/eco2mix-regional-cons-def_2013_2025.csv
           donnees/base/conso_regions_horaire.parquet (heure_utc, code_region, conso_mw, nb_points)
           donnees/base/verification_conso_regions.txt (somme des régions / France, trous)

Usage (depuis le dossier POWER) :
    python code/donnees/08a_construire_conso_regions.py
    python code/donnees/08a_construire_conso_regions.py --sans-telechargement
"""

import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import requests

RACINE = Path(__file__).resolve().parents[2]
DOSSIER_BRUT = RACINE / "donnees" / "brut"
DOSSIER_BASE = RACINE / "donnees" / "base"
BRUT = DOSSIER_BRUT / "eco2mix-regional-cons-def_2013_2025.csv"
SORTIE = DOSSIER_BASE / "conso_regions_horaire.parquet"
CONSTAT = DOSSIER_BASE / "verification_conso_regions.txt"

URL = ("https://odre.opendatasoft.com/api/explore/v2.1/catalog/datasets/"
       "eco2mix-regional-cons-def/exports/csv")
TZ = "Europe/Paris"
DEBUT = pd.Timestamp("2013-01-01 00:00", tz=TZ).tz_convert("UTC")
FIN = pd.Timestamp("2025-12-31 23:00", tz=TZ).tz_convert("UTC")

# Code INSEE de la région (dans le fichier RTE) -> code court, le même que dans la
# météo de Hugo (meteo_observee_horaire.parquet) pour pouvoir joindre les deux.
REGIONS = {
    "11": "IDF", "24": "CVL", "27": "BFC", "28": "NOR", "32": "HDF", "44": "GES",
    "52": "PDL", "53": "BRE", "75": "NAQ", "76": "OCC", "84": "ARA", "93": "PAC",
}

# Réutilise la règle des heures fictives de l'étape 2 (une seule version du code).
_spec = importlib.util.spec_from_file_location(
    "etape2", Path(__file__).with_name("02_construire_base.py"))
_etape2 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_etape2)


def telecharger() -> None:
    params = {
        "select": "code_insee_region, libelle_region, nature, date, heure, "
                  "date_heure, consommation",
        # Filtre en UTC : 01/01/2013 00:00 à Paris = 31/12/2012 23:00 UTC.
        "where": "date_heure >= date'2012-12-31T23:00:00Z' "
                 "AND date_heure < date'2026-01-01T00:00:00Z'",
        "timezone": "UTC",
        "delimiter": ";",
    }
    DOSSIER_BRUT.mkdir(parents=True, exist_ok=True)
    print("Téléchargement de eco2mix-regional-cons-def (2013-2025, ~2,7 millions de lignes)...")
    with requests.get(URL, params=params, stream=True, timeout=1800) as r:
        r.raise_for_status()
        with open(BRUT, "wb") as f:
            for bloc in r.iter_content(chunk_size=1 << 20):
                f.write(bloc)
    print(f"OK : {BRUT} ({BRUT.stat().st_size / 1e6:.0f} Mo)")


def construire() -> pd.DataFrame:
    brut = pd.read_csv(BRUT, sep=";", dtype={"code_insee_region": str}, low_memory=False)
    inconnues = set(brut["code_insee_region"]) - set(REGIONS)
    if inconnues:
        raise SystemExit(f"Régions inattendues dans le fichier : {sorted(inconnues)}")
    # Même ligne téléchargée deux fois -> une seule. date_heure est dans la clé : à l'automne
    # l'heure locale 02:xx existe deux fois (deux instants UTC différents).
    brut = brut.drop_duplicates(subset=["code_insee_region", "date", "heure", "date_heure"],
                                keep="last")

    gardees, nb_fictives = [], 0
    for _, part in brut.groupby("code_insee_region"):
        part, n = _etape2.retirer_heures_fictives(part.reset_index(drop=True))
        gardees.append(part)
        nb_fictives += n
    brut = pd.concat(gardees)
    print(f"Lignes fictives retirées (passage à l'heure d'été) : {nb_fictives}")

    brut["code_region"] = brut["code_insee_region"].map(REGIONS)
    brut["heure_utc"] = pd.to_datetime(brut["date_heure"], utc=True).dt.floor("h")
    brut["consommation"] = pd.to_numeric(brut["consommation"], errors="coerce")
    horaire = (brut.groupby(["code_region", "heure_utc"])["consommation"]
               .agg(conso_mw="mean", nb_points="count"))

    # Grille complète : toutes les heures x toutes les régions (les trous restent NaN).
    index = pd.MultiIndex.from_product(
        [sorted(REGIONS.values()),
         pd.date_range(DEBUT, FIN, freq="h", tz="UTC")],
        names=["code_region", "heure_utc"])
    horaire = horaire.reindex(index)
    horaire["conso_mw"] = horaire["conso_mw"].astype("float32")
    horaire["nb_points"] = horaire["nb_points"].fillna(0).astype("int16")
    return horaire.reset_index()


def lire_france() -> pd.Series:
    for nom in ("v_base_modele.parquet", "base_power_horaire.parquet"):
        f = DOSSIER_BASE / nom
        if f.exists():
            df = pd.read_parquet(f)
            if "heure_utc" in df.columns:
                df = df.set_index("heure_utc")
            if "code_region" in df.columns:
                df = df[df["code_region"] == "FR"]
            s = df["conso_mw"]
            s.index = pd.to_datetime(s.index, utc=True)
            return s
    return pd.Series(dtype="float32")


def verifier(horaire: pd.DataFrame) -> list[str]:
    larg = horaire.pivot(index="heure_utc", columns="code_region", values="conso_mw")
    constat = [
        f"Lignes : {len(horaire)} = {larg.shape[1]} régions x {larg.shape[0]} heures "
        f"({larg.index[0]} -> {larg.index[-1]} UTC)",
        f"Heures sans conso (toutes régions) : {int(larg.isna().sum().sum())}",
    ]
    trous = larg.isna().any(axis=1)
    if trous.any():
        constat.append("Heures avec au moins une région vide (UTC) : "
                       + ", ".join(str(h) for h in larg.index[trous][:40])
                       + (" ..." if trous.sum() > 40 else ""))
    constat.append("Conso moyenne par région (MW) : " + ", ".join(
        f"{c} {v:.0f}" for c, v in larg.mean().sort_values(ascending=False).items()))

    france = lire_france()
    if france.empty:
        constat.append("Pas de fichier France dans donnees/base/ : vérification somme sautée.")
        return constat
    somme = larg.sum(axis=1, min_count=larg.shape[1])
    ecart = ((somme - france.reindex(somme.index)) / france.reindex(somme.index) * 100).dropna()
    constat += [
        f"Somme des 12 régions / France (en %, {len(ecart)} heures comparables) : "
        f"moyenne {ecart.mean():+.2f}, médiane {ecart.median():+.2f}, "
        f"écart absolu moyen {ecart.abs().mean():.2f}, "
        f"min {ecart.min():+.2f}, max {ecart.max():+.2f}",
        f"Heures où l'écart dépasse 2 % : {int((ecart.abs() > 2).sum())}",
    ]
    par_an = ecart.groupby(ecart.index.tz_convert(TZ).year).agg(["mean", "max"])
    for annee, r in par_an.iterrows():
        constat.append(f"  {annee} : écart moyen {r['mean']:+.2f} %, max {r['max']:+.2f} %")
    return constat


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--sans-telechargement", action="store_true",
                   help="réutiliser le fichier déjà présent dans donnees/brut/")
    a = p.parse_args()
    if not (a.sans_telechargement and BRUT.exists()):
        telecharger()
    DOSSIER_BASE.mkdir(parents=True, exist_ok=True)
    horaire = construire()
    horaire.to_parquet(SORTIE, index=False)
    constat = verifier(horaire)
    CONSTAT.write_text("\n".join(constat) + "\n", encoding="utf-8")
    print(f"Écrit : {SORTIE}")
    print("\n".join(constat))


if __name__ == "__main__":
    main()
