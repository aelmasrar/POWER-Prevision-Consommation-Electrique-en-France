"""
Étape 8b : charger la consommation horaire des 12 régions dans la base PostgreSQL (Neon).

Entrée  : donnees/base/conso_regions_horaire.parquet (sortie de l'étape 8a)
Sorties : table conso_region remplie (une ligne par heure et par région, 2013-2025),
          12 lignes dans la table region (nom + zone de vacances),
          vue v_conso_zones (France + 12 régions) pour le dashboard.

Pourquoi une table à part et pas des lignes en plus dans conso_rte ?
conso_rte et la vue v_base_modele servent aux 3 modèles : y ajouter les régions
multiplierait par 13 les lignes de quiconque lit la vue sans filtrer code_region = 'FR'.
Une table séparée ne change rien pour les modèles.

Le script peut être relancé autant de fois que voulu : clé (heure_utc, code_region),
les lignes déjà présentes sont mises à jour, jamais dupliquées (même principe que
l'étape 3). Il ne touche qu'à conso_region et aux 12 lignes de région.

Connexion : DATABASE_URL ou POWER/.env, comme l'étape 3.

Usage (depuis le dossier POWER) :
    python code/donnees/08b_charger_conso_regions.py
"""

import importlib.util
from pathlib import Path

import pandas as pd
import psycopg

RACINE = Path(__file__).resolve().parents[2]
FICHIER = RACINE / "donnees" / "base" / "conso_regions_horaire.parquet"
SCHEMA = RACINE / "donnees" / "schema_power.sql"

# Nom officiel et zone de vacances scolaires (toutes les académies d'une région sont
# dans la même zone depuis la réforme de 2016).
REGIONS = {
    "ARA": ("Auvergne-Rhône-Alpes", "A"), "BFC": ("Bourgogne-Franche-Comté", "A"),
    "BRE": ("Bretagne", "B"), "CVL": ("Centre-Val de Loire", "B"),
    "GES": ("Grand Est", "B"), "HDF": ("Hauts-de-France", "B"),
    "IDF": ("Île-de-France", "C"), "NAQ": ("Nouvelle-Aquitaine", "A"),
    "NOR": ("Normandie", "B"), "OCC": ("Occitanie", "C"),
    "PAC": ("Provence-Alpes-Côte d'Azur", "B"), "PDL": ("Pays de la Loire", "B"),
}

_spec = importlib.util.spec_from_file_location(
    "etape3", Path(__file__).with_name("03_charger_postgres.py"))
_etape3 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_etape3)


def main() -> None:
    df = pd.read_parquet(FICHIER)
    df["heure_utc"] = pd.to_datetime(df["heure_utc"], utc=True)
    if df.duplicated(["heure_utc", "code_region"]).any():
        raise SystemExit("Heures en double dans le fichier : relancer l'étape 8a.")
    if set(df["code_region"]) != set(REGIONS):
        raise SystemExit(f"Régions inattendues : {sorted(set(df['code_region']) ^ set(REGIONS))}")

    with psycopg.connect(_etape3.adresse_base()) as conn, conn.cursor() as cur:
        cur.execute(SCHEMA.read_text(encoding="utf-8"))
        for code, (nom, zone) in REGIONS.items():
            # On ne remplace pas une population déjà mise par l'étape 5 (météo).
            cur.execute(
                "INSERT INTO region (code_region, nom, zone_vacances) VALUES (%s, %s, %s) "
                "ON CONFLICT (code_region) DO UPDATE "
                "SET nom = EXCLUDED.nom, zone_vacances = EXCLUDED.zone_vacances",
                (code, nom, zone))

        # Comme remplacer() de l'étape 3, mais une ligne identique n'est PAS réécrite :
        # 1,4 million de lignes réécrites à chaque relance doubleraient la place prise
        # dans Neon (0,5 Go gratuits) jusqu'au prochain nettoyage automatique.
        cur.execute("CREATE TEMP TABLE tmp (LIKE conso_region) ON COMMIT DROP")
        with cur.copy("COPY tmp (heure_utc, code_region, conso_mw, nb_points) FROM STDIN") as copie:
            for r in df.itertuples(index=False):
                copie.write_row((r.heure_utc, r.code_region, _etape3.valeur(r.conso_mw),
                                 int(r.nb_points)))
        cur.execute(
            "INSERT INTO conso_region (heure_utc, code_region, conso_mw, nb_points) "
            "SELECT heure_utc, code_region, conso_mw, nb_points FROM tmp "
            "ON CONFLICT (heure_utc, code_region) DO UPDATE "
            "SET conso_mw = EXCLUDED.conso_mw, nb_points = EXCLUDED.nb_points "
            "WHERE (conso_region.conso_mw, conso_region.nb_points) "
            "IS DISTINCT FROM (EXCLUDED.conso_mw, EXCLUDED.nb_points)")
        n = cur.rowcount
        cur.execute("DROP TABLE tmp")
        # Lignes hors de la période du fichier (ancienne version) : supprimées.
        cur.execute("DELETE FROM conso_region WHERE heure_utc < %s OR heure_utc > %s",
                    (df["heure_utc"].min(), df["heure_utc"].max()))

        cur.execute("SELECT count(*), count(conso_mw), count(DISTINCT code_region), "
                    "min(heure_utc), max(heure_utc) FROM conso_region")
        total, avec, nb_reg, debut, fin = cur.fetchone()
        cur.execute("SELECT code_region, count(*) FROM v_conso_zones "
                    "GROUP BY code_region ORDER BY code_region")
        zones = cur.fetchall()

    if total != len(df):
        raise SystemExit(f"conso_region : {total} lignes en base au lieu de {len(df)}")
    print(f"conso_region : {n} lignes nouvelles ou modifiées ; dans la base : {total} lignes, "
          f"{nb_reg} régions, {total - avec} sans conso, de {debut} à {fin}")
    print("v_conso_zones : " + ", ".join(f"{c} {k}" for c, k in zones))


if __name__ == "__main__":
    main()
