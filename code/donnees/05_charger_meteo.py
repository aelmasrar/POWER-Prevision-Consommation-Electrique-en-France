"""
Étape 5 : charger la météo de Hugo (sortie de 04_meteo_meteofrance.py) dans PostgreSQL.

Entrée  : donnees/base/meteo_observee_horaire.parquet  (index heure_utc + code_region,
          12 régions + 'FR', une ligne par heure)
          donnees/stations_meteo.csv                    (noms et populations des régions)
Sortie  : table meteo remplie, et la vue v_base_modele qui la relie à la conso sur
          heure_utc (code_region = 'FR' pour la France entière).

Par défaut, seule la France ('FR') est chargée : c'est elle que les modèles utilisent.
--toutes-regions charge aussi les 12 régions (1,6 million de lignes sur 14 ans, environ
150 à 200 Mo sur les 0,5 Go gratuits de Neon), par exemple pour un dashboard régional.

La table meteo est entièrement remplacée par le contenu du fichier : relancer le
script après une nouvelle version de la météo suffit (pas de doublon possible).
Il ne touche pas aux tables de conso ni à celles des autres membres.

Connexion : comme l'étape 3, DATABASE_URL ou le fichier POWER/.env.

Usage (depuis le dossier POWER) :
    python code/donnees/05_charger_meteo.py
    python code/donnees/05_charger_meteo.py --fichier chemin/vers/meteo_observee_horaire.parquet
    python code/donnees/05_charger_meteo.py --france-seule   # seulement FR
"""

import argparse
import importlib.util
from pathlib import Path

import pandas as pd
import psycopg

RACINE = Path(__file__).resolve().parents[2]
FICHIER = RACINE / "donnees" / "base" / "meteo_observee_horaire.parquet"
STATIONS = RACINE / "donnees" / "stations_meteo.csv"
SCHEMA = RACINE / "donnees" / "schema_power.sql"
COLONNES = ["temperature_c", "humidite_pct", "vent_ms", "rayonnement_wm2",
            "ensoleillement_min", "precipitation_mm"]

# Même lecture de DATABASE_URL que l'étape 3.
_spec = importlib.util.spec_from_file_location(
    "etape3", Path(__file__).with_name("03_charger_postgres.py"))
_etape3 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_etape3)


def valeur(x):
    return None if pd.isna(x) else float(x)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--fichier", type=Path, default=FICHIER)
    # Par défaut : France + 12 régions (pour le dashboard). --france-seule = ancien comportement.
    # --toutes-regions est gardé pour les anciennes commandes (sans effet, c'est le défaut).
    p.add_argument("--toutes-regions", action="store_true")
    p.add_argument("--france-seule", action="store_true")
    a = p.parse_args()

    meteo = pd.read_parquet(a.fichier).reset_index()
    if a.france_seule:
        meteo = meteo[meteo["code_region"] == "FR"].copy()
    manquantes = {"heure_utc", "code_region", *COLONNES} - set(meteo.columns)
    if manquantes:
        raise SystemExit(f"Colonnes absentes de {a.fichier} : {sorted(manquantes)}")
    meteo["heure_utc"] = pd.to_datetime(meteo["heure_utc"], utc=True)
    if meteo.duplicated(["heure_utc", "code_region"]).any():
        raise SystemExit("Heures en double dans le fichier météo : à corriger avant de charger.")

    regions = (pd.read_csv(STATIONS, sep=";")
               .groupby("code_region")
               .agg(nom=("nom_region", "first"), population=("population_milliers", "first")))

    with psycopg.connect(_etape3.adresse_base()) as conn, conn.cursor() as cur:
        # Le schéma crée les tables et retire l'ancienne meteo_prevue si elle est vide.
        cur.execute(SCHEMA.read_text(encoding="utf-8"))

        for code in meteo["code_region"].unique():
            nom, pop = (regions.loc[code, ["nom", "population"]]
                        if code in regions.index else ("France", None))
            cur.execute(
                "INSERT INTO region (code_region, nom, population) VALUES (%s, %s, %s) "
                "ON CONFLICT (code_region) DO NOTHING",
                (code, nom, None if pd.isna(pop) else int(pop) * 1000))

        cur.execute("DELETE FROM meteo")
        with cur.copy(f"COPY meteo (heure_utc, code_region, {', '.join(COLONNES)}) "
                      "FROM STDIN") as copie:
            for ligne in meteo[["heure_utc", "code_region", *COLONNES]].itertuples(index=False):
                copie.write_row((ligne[0], ligne[1], *map(valeur, ligne[2:])))

        cur.execute("SELECT count(*), min(heure_utc), max(heure_utc) FROM meteo "
                    "WHERE code_region = 'FR'")
        n_fr, debut, fin = cur.fetchone()
        cur.execute("SELECT count(*), count(temperature_c) FROM v_base_modele "
                    "WHERE code_region = 'FR'")
        n_vue, avec_meteo = cur.fetchone()

    print(f"meteo : {len(meteo)} lignes ({meteo['code_region'].nunique()} zones), "
          f"France : {n_fr} heures de {debut} à {fin}")
    print(f"v_base_modele : {avec_meteo} heures de conso sur {n_vue} ont une température "
          f"({n_vue - avec_meteo} sans)")


if __name__ == "__main__":
    main()
