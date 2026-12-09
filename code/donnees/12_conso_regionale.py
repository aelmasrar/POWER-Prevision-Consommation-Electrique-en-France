"""
Étape 12 : consommation électrique des 12 régions (RTE éCO2mix), propre et horaire, 2013-2025.

Pourquoi : pour prédire la conso région par région avec la météo de chaque région, puis
additionner les 12 prédictions pour obtenir la France (la relation météo -> conso n'est pas
linéaire : moyenner la météo avant de prédire fait perdre de la précision).

Source : ODRÉ, jeu « eco2mix-regional-cons-def » (RTE, consolidé et définitif, pas de 30 min).
Pas de compte ni de clé. Les 12 régions métropolitaines, sans la Corse : ce sont les mêmes que
nos 12 stations météo (donnees/stations_meteo.csv).

Ce que fait le script :
1. Télécharge une année à la fois dans donnees/brut/rte_regional/ (seulement les colonnes
   utiles). Une année déjà téléchargée n'est pas retéléchargée : si le script s'arrête,
   le relancer reprend où il en était. Le serveur ODRÉ est lent (souvent < 100 Ko/s).
2. Passe à l'heure, en UTC : moyenne des valeurs publiées dans l'heure, comme l'étape 2.
   Les lignes fictives que RTE ajoute pour l'heure inexistante du passage à l'heure d'été
   sont retirées.
3. Nettoie chaque région comme l'étape 5 : trous de 3 h ou moins comblés par interpolation
   linéaire, trous plus longs laissés vides, valeurs suspectes (hors bornes, pics isolés)
   marquées mais NON modifiées.
4. Vérifie que la somme des 12 régions colle à la conso France (si le brut national de
   l'étape 1 est présent dans donnees/brut/).

Sorties :
  donnees/conso_regionale/conso_regionale_horaire.parquet   (à pousser sur GitHub)
      index (heure_utc, code_region) comme meteo_observee_horaire.parquet ;
      colonnes : conso_mw (nettoyée), conso_brute_mw, methode ('aucune' / 'interpolation'),
      est_aberrante, nb_points (pas de 30 min moyennés), nature (définitive, consolidée...)
  donnees/conso_regionale/etat_conso_regionale.txt          (constat, à pousser aussi)
  donnees/base/base_regionale_horaire.parquet               (local, pour entraîner)
      conso nettoyée + météo observée de la région + split + heure_locale

Usage (depuis le dossier du dépôt, .venv activé) :
    python code/donnees/12_conso_regionale.py
    python code/donnees/12_conso_regionale.py --sans-telechargement   # refaire à partir du brut
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

RACINE = Path(__file__).resolve().parents[2]
DOSSIER_BRUT = RACINE / "donnees" / "brut" / "rte_regional"
DOSSIER_SORTIE = RACINE / "donnees" / "conso_regionale"
DOSSIER_BASE = RACINE / "donnees" / "base"

JEU = "eco2mix-regional-cons-def"
URL_EXPORT = f"https://odre.opendatasoft.com/api/explore/v2.1/catalog/datasets/{JEU}/exports/csv"
CHAMPS = ["date_heure", "date", "heure", "code_insee_region", "libelle_region",
          "nature", "consommation"]

TZ = "Europe/Paris"
ANNEES = range(2013, 2026)
DECOUPAGE = {**{a: "train" for a in range(2013, 2022)},
             **{a: "valid" for a in range(2022, 2025)}, 2025: "test"}

# Code INSEE de la région -> notre code (celui des stations météo)
REGIONS = {11: "IDF", 24: "CVL", 27: "BFC", 28: "NOR", 32: "HDF", 44: "GES",
           52: "PDL", 53: "BRE", 75: "NAQ", 76: "OCC", 84: "ARA", 93: "PAC"}

TROU_MAX_H = 3          # trous plus longs : laissés vides
SEUIL_PIC = 8.0         # pic isolé au-delà de 8 écarts robustes (comme l'étape 5)
BORNES_RELATIVES = (0.2, 3.0)   # hors de [0,2 ; 3] x la médiane de la région : forcément faux


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------- 1. téléchargement

def telecharger_annee(annee: int, essais: int = 4) -> Path:
    """Une année de l'heure de Paris = du 31/12 de l'année d'avant au 01/01 de l'année
    d'après en UTC (le recouvrement d'un jour entre deux fichiers est dédoublonné ensuite)."""
    sortie = DOSSIER_BRUT / f"{JEU}_{annee}.csv"
    if sortie.exists() and sortie.stat().st_size > 0:
        log(f"{annee} : déjà téléchargé ({sortie.stat().st_size / 1e6:.1f} Mo)")
        return sortie
    DOSSIER_BRUT.mkdir(parents=True, exist_ok=True)
    partiel = sortie.with_suffix(".part")
    params = {
        "select": ", ".join(CHAMPS),
        "where": f"date_heure >= date'{annee - 1}-12-31' AND date_heure < date'{annee + 1}-01-01'",
        "timezone": "UTC",
        "delimiter": ";",
    }
    for essai in range(1, essais + 1):
        try:
            log(f"{annee} : téléchargement (essai {essai}/{essais})...")
            debut = time.time()
            with requests.get(URL_EXPORT, params=params, stream=True, timeout=(30, 600)) as r:
                if r.status_code == 400 and "select" in params:
                    # un nom de colonne a changé côté ODRÉ : on prend tout (plus lent)
                    log(f"{annee} : colonnes refusées par le serveur ({r.text[:200]}), "
                        "on télécharge toutes les colonnes")
                    params.pop("select")
                    continue
                r.raise_for_status()
                recu, dernier = 0, time.time()
                with open(partiel, "wb") as f:
                    for bloc in r.iter_content(chunk_size=1 << 20):
                        f.write(bloc)
                        recu += len(bloc)
                        if time.time() - dernier > 30:
                            vitesse = recu / 1e3 / (time.time() - debut)
                            log(f"{annee} : {recu / 1e6:.1f} Mo reçus ({vitesse:.0f} Ko/s)")
                            dernier = time.time()
            partiel.replace(sortie)
            log(f"{annee} : OK, {sortie.stat().st_size / 1e6:.1f} Mo en {time.time() - debut:.0f} s")
            return sortie
        except requests.RequestException as e:
            log(f"{annee} : échec ({e})")
            time.sleep(30 * essai)
    sys.exit(f"{annee} : téléchargement impossible après {essais} essais. Relancer le script : "
             "les années déjà reçues sont gardées.")


# ---------------------------------------------------------------- 2. passage à l'heure

def lire_brut() -> pd.DataFrame:
    fichiers = sorted(DOSSIER_BRUT.glob(f"{JEU}_*.csv"))
    if not fichiers:
        sys.exit(f"Aucun fichier dans {DOSSIER_BRUT} : lancer sans --sans-telechargement.")
    df = pd.concat([pd.read_csv(f, sep=";", low_memory=False) for f in fichiers], ignore_index=True)
    manque = {"date_heure", "code_insee_region", "consommation"} - set(df.columns)
    if manque:
        sys.exit(f"Colonnes absentes du brut : {manque}. Colonnes trouvées : {list(df.columns)}")
    df["code_region"] = pd.to_numeric(df["code_insee_region"], errors="coerce").map(REGIONS)
    df = df[df["code_region"].notna()].copy()
    df["date_heure"] = pd.to_datetime(df["date_heure"], utc=True)
    df["consommation"] = pd.to_numeric(df["consommation"], errors="coerce")
    return df.drop_duplicates(subset=["code_region", "date_heure"], keep="last")


def retirer_heures_fictives(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Comme l'étape 2 : retire les lignes de l'heure qui n'existe pas au passage à l'heure
    d'été (RTE leur donne le même horodatage UTC que les vraies lignes de 03:00)."""
    if not {"date", "heure"} <= set(df.columns):
        return df, 0
    local = pd.to_datetime(df["date"].astype(str) + " " + df["heure"].astype(str), errors="coerce")
    inexistante = local.dt.tz_localize(
        TZ, ambiguous=np.ones(len(df), dtype=bool), nonexistent="NaT").isna() & local.notna()
    return df[~inexistante.to_numpy()], int(inexistante.sum())


def vers_horaire(df: pd.DataFrame) -> pd.DataFrame:
    df = df.assign(heure_utc=df["date_heure"].dt.floor("h"))
    g = df.groupby(["heure_utc", "code_region"])
    h = pd.DataFrame({
        "conso_brute_mw": g["consommation"].mean(),
        "nb_points": g["consommation"].count(),
    })
    if "nature" in df.columns:
        h["nature"] = g["nature"].first()
    return h


def grille_complete() -> pd.MultiIndex:
    debut = pd.Timestamp(f"{ANNEES[0]}-01-01 00:00", tz=TZ).tz_convert("UTC")
    fin = pd.Timestamp(f"{ANNEES[-1]}-12-31 23:00", tz=TZ).tz_convert("UTC")
    heures = pd.date_range(debut, fin, freq="h", tz="UTC", name="heure_utc")
    return pd.MultiIndex.from_product([heures, sorted(REGIONS.values())],
                                      names=["heure_utc", "code_region"])


# ---------------------------------------------------------------- 3. nettoyage (par région)

def est_heure_hiver(t: pd.Timestamp) -> bool:
    return t.hour == 0 and t.month == 10 and t.weekday() == 6 and t.day >= 25


def lister_trous(s: pd.Series) -> pd.DataFrame:
    vide = s.isna()
    numero = (vide != vide.shift(fill_value=False)).cumsum()
    lignes = [{"debut_utc": g.index[0], "heures": len(g),
               "heure_hiver": len(g) == 1 and est_heure_hiver(g.index[0])}
              for _, g in s[vide].groupby(numero[vide])]
    return pd.DataFrame(lignes, columns=["debut_utc", "heures", "heure_hiver"])


def combler(s: pd.Series) -> tuple[pd.Series, pd.Series]:
    vide = s.isna()
    longueur = vide.groupby((~vide).cumsum()).transform("sum")
    interp = s.interpolate(method="linear", limit_area="inside")
    comble = vide & (longueur <= TROU_MAX_H) & interp.notna()
    return s.where(~comble, interp), comble


def reperer_suspects(s: pd.Series, comble: pd.Series) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Même méthode que l'étape 5 ; les bornes sont relatives à la médiane de la région
    (une région consomme 2 à 13 GW, des bornes fixes n'auraient pas de sens)."""
    h = np.asarray(s.index.tz_convert(TZ).hour)
    med = s.median()
    hors_bornes = ((s < BORNES_RELATIVES[0] * med) | (s > BORNES_RELATIVES[1] * med)).fillna(False)
    ecart = s - (s.shift(1) + s.shift(-1)) / 2
    typique = ecart.groupby(h).transform("median")
    echelle = 1.4826 * (ecart - typique).abs().groupby(h).transform("median")
    az = ((ecart - typique) / echelle.replace(0, np.nan)).abs()
    pic = (az > SEUIL_PIC) & (az >= az.shift(1).fillna(0)) & (az >= az.shift(-1).fillna(0))
    suspect = (hors_bornes | pic) & ~comble & s.notna()
    return suspect, hors_bornes & suspect, pic & suspect


def nettoyer(horaire: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    morceaux, constat = [], []
    nb_hiver_attendu = len(ANNEES)
    for region, bloc in horaire.groupby(level="code_region", sort=True):
        brute = bloc["conso_brute_mw"].droplevel("code_region")
        trous = lister_trous(brute)
        propre, comble = combler(brute)
        suspect, hors_b, pic = reperer_suspects(propre, comble)
        sortie = bloc.copy()
        sortie["conso_mw"] = propre.to_numpy()
        sortie["methode"] = np.where(comble.to_numpy(), "interpolation", "aucune")
        sortie["est_aberrante"] = suspect.to_numpy()
        morceaux.append(sortie)

        autres = trous[~trous["heure_hiver"]]
        nb_hiver = int(trous["heure_hiver"].sum())
        ligne = (f"  {region} : vides avant {int(brute.isna().sum())} h "
                 f"(heure d'hiver {nb_hiver}/{nb_hiver_attendu}, autres trous {len(autres)} "
                 f"= {int(autres['heures'].sum())} h) ; comblées {int(comble.sum())} ; "
                 f"encore vides {int(propre.isna().sum())} ; suspectes {int(suspect.sum())} "
                 f"(hors bornes {int(hors_b.sum())}, pics {int(pic.sum())}) ; "
                 f"min/moy/max {propre.min():.0f}/{propre.mean():.0f}/{propre.max():.0f} MW")
        constat.append(ligne)
        for _, r in autres.sort_values("heures", ascending=False).head(5).iterrows():
            constat.append(f"      trou : {r.debut_utc} ({r.heures} h)")
        for t in suspect[suspect].index[:5]:
            constat.append(f"      suspecte : {t} = {propre[t]:.0f} MW")
    return pd.concat(morceaux).sort_index(), constat


# ---------------------------------------------------------------- 4. contrôles

def comparer_au_national(conso: pd.DataFrame) -> list[str]:
    fichiers = sorted((RACINE / "donnees" / "brut").glob("eco2mix-national-*.csv"))
    if not fichiers:
        return ["  brut national absent (étape 1 non lancée ici) : comparaison sautée."]
    nat = pd.concat([pd.read_csv(f, sep=";", usecols=lambda c: c.lower() in
                                 {"date_heure", "consommation"}) for f in fichiers])
    nat.columns = [c.lower() for c in nat.columns]
    nat["date_heure"] = pd.to_datetime(nat["date_heure"], utc=True)
    nat["consommation"] = pd.to_numeric(nat["consommation"], errors="coerce")
    nat = nat.drop_duplicates("date_heure").set_index("date_heure")["consommation"]
    nat = nat.groupby(nat.index.floor("h")).mean()

    somme = conso["conso_mw"].unstack("code_region")
    complet = somme.notna().all(axis=1)
    somme = somme[complet].sum(axis=1)
    commun = somme.index.intersection(nat.dropna().index)
    if len(commun) == 0:
        return ["  aucune heure commune avec le national."]
    ratio = somme[commun] / nat[commun]
    ecart = (ratio - 1).abs()
    lignes = [f"  heures comparées : {len(commun)}",
              f"  somme des 12 régions / France : médiane {ratio.median():.4f}, "
              f"5 % {ratio.quantile(.05):.4f}, 95 % {ratio.quantile(.95):.4f}",
              f"  écart moyen |somme - France| : {ecart.mean() * 100:.2f} %"]
    par_an = ratio.groupby(ratio.index.tz_convert(TZ).year).median()
    lignes.append("  ratio médian par année : " +
                  ", ".join(f"{a} {v:.4f}" for a, v in par_an.items()))
    return lignes


def base_avec_meteo(conso: pd.DataFrame) -> Path | None:
    chemin = DOSSIER_BASE / "meteo_observee_horaire.parquet"
    if not chemin.exists():
        log(f"{chemin} absent : base_regionale_horaire.parquet non écrite (lancer l'étape 4).")
        return None
    meteo = pd.read_parquet(chemin)
    base = conso[["conso_mw", "est_aberrante", "methode"]].join(meteo, how="left")
    heures = base.index.get_level_values("heure_utc").tz_convert(TZ)
    base.insert(0, "heure_locale", heures.tz_localize(None))
    base.insert(1, "split", pd.Categorical(pd.Series(heures.year).map(DECOUPAGE)))
    sortie = DOSSIER_BASE / "base_regionale_horaire.parquet"
    base.to_parquet(sortie)
    return sortie


# ---------------------------------------------------------------- main

def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sans-telechargement", action="store_true",
                   help="ne rien télécharger, repartir du brut déjà présent")
    a = p.parse_args()

    if not a.sans_telechargement:
        log(f"Phase 1/3 : téléchargement {ANNEES[0]}-{ANNEES[-1]} ({JEU})")
        for annee in ANNEES:
            telecharger_annee(annee)

    log("Phase 2/3 : passage à l'heure")
    brut, nb_fictives = retirer_heures_fictives(lire_brut())
    horaire = vers_horaire(brut).reindex(grille_complete())
    horaire["nb_points"] = horaire["nb_points"].fillna(0).astype("int8")

    log("Phase 3/3 : nettoyage par région")
    conso, constat_regions = nettoyer(horaire)
    conso["conso_mw"] = conso["conso_mw"].astype("float32")
    conso["conso_brute_mw"] = conso["conso_brute_mw"].astype("float32")
    if "nature" in conso.columns:
        conso["nature"] = conso["nature"].astype("category")
    colonnes = ["conso_mw", "conso_brute_mw", "methode", "est_aberrante", "nb_points", "nature"]
    conso = conso[[c for c in colonnes if c in conso.columns]]
    conso["methode"] = conso["methode"].astype("category")

    DOSSIER_SORTIE.mkdir(parents=True, exist_ok=True)
    conso.to_parquet(DOSSIER_SORTIE / "conso_regionale_horaire.parquet")

    heures = conso.index.get_level_values("heure_utc")
    constat = [
        f"=== Conso régionale RTE ({JEU}), horaire, {ANNEES[0]}-{ANNEES[-1]} ===",
        f"Lignes brutes (12 régions, pas de 30 min) : {len(brut)}",
        f"Lignes fictives retirées (passage à l'heure d'été) : {nb_fictives}",
        f"Pas de temps trouvés (min) : "
        f"{brut.sort_values('date_heure').groupby('code_region')['date_heure'].diff().dt.total_seconds().div(60).value_counts().head(3).to_dict()}",
        f"Heures x régions : {len(conso)} ({heures.min()} -> {heures.max()} UTC)",
        f"Couverture conso nettoyée : {conso['conso_mw'].notna().mean() * 100:.2f} %",
    ]
    if "nature" in conso.columns:
        constat.append(f"Nature des données : {conso['nature'].value_counts().to_dict()}")
    constat += ["", "[Par région] (trous <= 3 h comblés, suspectes marquées non modifiées)",
                *constat_regions,
                "", "[Contrôle] somme des 12 régions vs France (Corse et pertes non incluses)",
                *comparer_au_national(conso)]
    sortie_base = base_avec_meteo(conso)
    constat += ["", f"Base pour l'entraînement : {sortie_base or 'non écrite'}"]

    (DOSSIER_SORTIE / "etat_conso_regionale.txt").write_text("\n".join(constat) + "\n",
                                                            encoding="utf-8")
    print("\n".join(constat))
    log(f"Terminé : {DOSSIER_SORTIE / 'conso_regionale_horaire.parquet'}")


if __name__ == "__main__":
    main()
