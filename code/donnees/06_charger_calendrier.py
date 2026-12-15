"""
Étape 6 : charger le calendrier d'Amine dans PostgreSQL.

Entrée  : calendrier_2012_2025.csv (racine du dépôt) : une ligne par jour, heure de Paris,
          du 01/01/2012 au 31/12/2025, colonnes d'Amine (« Date », « Jour_férié »...).
Sortie  : table calendrier (une ligne par jour, clé date_locale) ; la vue v_base_modele
          recopie chaque jour sur ses 23, 24 ou 25 heures (jointure sur la date de Paris).

Le script renomme les colonnes d'Amine en minuscules sans accents (voir RENOMMAGE),
vérifie qu'il y a exactement un jour par date, sans trou, puis remplace toute la table :
il peut être relancé après chaque nouvelle version du CSV, sans doublon.
Il ne touche pas aux tables de conso ni à la météo.

Connexion : comme l'étape 3, DATABASE_URL ou le fichier POWER/.env.

Usage (depuis le dossier POWER) :
    python code/donnees/06_charger_calendrier.py
    python code/donnees/06_charger_calendrier.py --fichier chemin/vers/calendrier.csv
"""

import argparse
import importlib.util
from pathlib import Path

import pandas as pd
import psycopg

RACINE = Path(__file__).resolve().parents[2]
FICHIER = RACINE / "calendrier_2012_2025.csv"
SCHEMA = RACINE / "donnees" / "schema_power.sql"
DEBUT, FIN = "2012-01-01", "2025-12-31"

# Colonne d'Amine -> colonne de la base
RENOMMAGE = {
    "Date": "date_locale", "Année": "annee", "Mois_num": "mois",
    "Jour_du_mois": "jour_du_mois", "Jour_semaine_num": "jour_semaine",
    "Semaine_ISO": "semaine_iso", "Saison_météorologique": "saison",
    "Weekend": "est_weekend", "Jour_férié": "est_ferie", "Nom_jour_férié": "nom_ferie",
    "Jour_ouvré": "est_jour_ouvre",
    "Vacances_zone_A": "vacances_zone_a", "Vacances_zone_B": "vacances_zone_b",
    "Vacances_zone_C": "vacances_zone_c",
    "Type_vacances_A": "type_vacances_a", "Type_vacances_B": "type_vacances_b",
    "Type_vacances_C": "type_vacances_c",
    "Nombre_zones_vacances": "nb_zones_vacances",
    "Période_Noël_20_26_dec": "periode_noel", "Fin_année_15_31_dec": "fin_annee",
    "Début_mois": "debut_mois", "Fin_mois": "fin_mois",
    "Saison_chauffage_oct_mars": "saison_chauffage",
}
BOOLEENS = ["est_weekend", "est_ferie", "est_jour_ouvre", "vacances_zone_a",
            "vacances_zone_b", "vacances_zone_c", "periode_noel", "fin_annee",
            "debut_mois", "fin_mois", "saison_chauffage"]
TEXTES = ["saison", "nom_ferie", "type_vacances_a", "type_vacances_b", "type_vacances_c"]

# Même lecture de DATABASE_URL que l'étape 3.
_spec = importlib.util.spec_from_file_location(
    "etape3", Path(__file__).with_name("03_charger_postgres.py"))
_etape3 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_etape3)


def lire(fichier: Path) -> pd.DataFrame:
    cal = pd.read_csv(fichier, encoding="utf-8-sig")
    manquantes = set(RENOMMAGE) - set(cal.columns)
    if manquantes:
        raise SystemExit(f"Colonnes absentes de {fichier} : {sorted(manquantes)}")
    cal = cal[list(RENOMMAGE)].rename(columns=RENOMMAGE)
    cal["date_locale"] = pd.to_datetime(cal["date_locale"], format="%Y-%m-%d").dt.date

    attendu = pd.date_range(DEBUT, FIN, freq="D").date
    if cal["date_locale"].duplicated().any():
        raise SystemExit("Dates en double dans le calendrier : à corriger avant de charger.")
    absents = sorted(set(attendu) - set(cal["date_locale"]))
    if absents:
        raise SystemExit(f"{len(absents)} jours manquants, par exemple {absents[:3]}")
    cal = cal[cal["date_locale"].isin(set(attendu))].sort_values("date_locale")
    assert len(cal) == len(attendu)  # 5 114 jours du 01/01/2012 au 31/12/2025

    for col in BOOLEENS:
        if not cal[col].isin([0, 1]).all():
            raise SystemExit(f"{col} contient autre chose que 0/1")
    return cal


def valeur(col: str, x):
    if pd.isna(x):
        return None
    if col in BOOLEENS:
        return bool(x)
    if col in TEXTES or col == "date_locale":
        return x
    return int(x)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--fichier", type=Path, default=FICHIER)
    a = p.parse_args()
    cal = lire(a.fichier)
    colonnes = list(cal.columns)

    with psycopg.connect(_etape3.adresse_base()) as conn, conn.cursor() as cur:
        # Le schéma remplace l'ancien calendrier horaire (jamais rempli) s'il est vide,
        # et s'arrête sans rien toucher s'il ne l'est pas.
        cur.execute(SCHEMA.read_text(encoding="utf-8"))

        cur.execute("DELETE FROM calendrier")
        with cur.copy(f"COPY calendrier ({', '.join(colonnes)}) FROM STDIN") as copie:
            for ligne in cal.itertuples(index=False):
                copie.write_row([valeur(c, x) for c, x in zip(colonnes, ligne)])

        cur.execute("SELECT count(*), min(date_locale), max(date_locale), "
                    "count(*) FILTER (WHERE est_ferie) FROM calendrier")
        n, debut, fin, feries = cur.fetchone()
        cur.execute("SELECT count(*), count(est_ferie) FROM v_base_modele "
                    "WHERE code_region = 'FR'")
        n_vue, avec_cal = cur.fetchone()

    print(f"calendrier : {n} jours, du {debut} au {fin}, dont {feries} jours fériés")
    print(f"v_base_modele : {avec_cal} heures de conso sur {n_vue} ont le calendrier "
          f"({n_vue - avec_cal} sans)")


if __name__ == "__main__":
    main()
