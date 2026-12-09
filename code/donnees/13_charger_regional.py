"""
Étape 13 : mettre la conso et la météo des 12 régions dans la base Neon.

Deux temps, parce que les fichiers météo de Hugo sont dans donnees/base/ (hors Git) :

1. Hugo (sans .env) : copie la météo des 12 régions dans donnees/conso_regionale/, à pousser.
       python code/donnees/13_charger_regional.py --preparer
2. Quelqu'un qui a le .env (DATABASE_URL), après git pull :
       python code/donnees/13_charger_regional.py

Tables remplies (créées si besoin, relançable : mise à jour, jamais de doublon) :
  region            + les 12 régions (nom, zone de vacances, population)
  conso_regionale   conso horaire par région, nettoyée (12_conso_regionale.py)
  meteo_regionale   météo horaire par région : type 'observee' (Météo-France, 2013-2025)
                    et 'prevue_tigge' (ECMWF prévue la veille, 2022-2024)

Pourquoi des tables à part (et pas conso_rte / meteo) : la vue v_base_modele lit conso_rte
sans filtrer la région. Y ajouter les régions multiplierait les lignes lues par
train_lightgbm.py. Les tables à part laissent le modèle national tel quel, pour comparer.

Place : Neon gratuit = 0,5 Go. Le script affiche la taille de la base avant et après, et
s'arrête avant d'écrire si l'estimation dépasse 0,48 Go (option --forcer pour passer outre).

Usage (depuis le dossier du dépôt, .venv activé) :
    python code/donnees/13_charger_regional.py --preparer      # Hugo : prépare les fichiers à pousser
    python code/donnees/13_charger_regional.py --verifier      # lit les fichiers, n'écrit rien
    python code/donnees/13_charger_regional.py                 # charge dans Neon
    python code/donnees/13_charger_regional.py --sans-meteo    # la conso seulement
"""

import argparse
import io
import os
import sys
import time
from pathlib import Path

import pandas as pd

RACINE = Path(__file__).resolve().parents[2]
DOSSIER = RACINE / "donnees" / "conso_regionale"
DOSSIER_BASE = RACINE / "donnees" / "base"

CONSO = DOSSIER / "conso_regionale_horaire.parquet"
METEO = {  # type -> (fichier poussé, fichier local de Hugo d'où il est tiré)
    "observee": (DOSSIER / "meteo_observee_regionale.parquet",
                 DOSSIER_BASE / "meteo_observee_horaire.parquet"),
    "prevue_tigge": (DOSSIER / "meteo_prevue_tigge_regionale.parquet",
                     DOSSIER_BASE / "meteo_prevue_tigge_horaire.parquet"),
}
COLS_METEO = ["temperature_c", "humidite_pct", "vent_ms", "rayonnement_wm2",
              "ensoleillement_min", "precipitation_mm"]
DEBUT = pd.Timestamp("2012-12-31 23:00", tz="UTC")   # 01/01/2013 00:00 heure de Paris

ZONES = {"ARA": "A", "BFC": "A", "NAQ": "A",
         "BRE": "B", "CVL": "B", "GES": "B", "HDF": "B", "NOR": "B", "PAC": "B", "PDL": "B",
         "IDF": "C", "OCC": "C"}
LIMITE_OCTETS = 0.48e9
OCTETS_PAR_LIGNE = {"conso_regionale": 80, "meteo_regionale": 100}   # données + index, large

SCHEMA = """
CREATE TABLE IF NOT EXISTS conso_regionale (
    heure_utc       TIMESTAMPTZ NOT NULL,
    code_region     TEXT NOT NULL REFERENCES region(code_region),
    conso_mw        REAL,          -- nettoyée : trous <= 3 h interpolés
    est_interpolee  BOOLEAN,       -- TRUE si la valeur a été comblée
    est_aberrante   BOOLEAN,       -- marquée suspecte, NON modifiée
    PRIMARY KEY (heure_utc, code_region)
);
COMMENT ON TABLE conso_regionale IS
  'Conso horaire des 12 régions (RTE eco2mix-regional-cons-def), 2013-2025, nettoyée par code/donnees/12_conso_regionale.py. Somme des 12 régions ~ France sans la Corse.';
CREATE TABLE IF NOT EXISTS meteo_regionale (
    heure_utc           TIMESTAMPTZ NOT NULL,
    code_region         TEXT NOT NULL REFERENCES region(code_region),
    type                TEXT NOT NULL CHECK (type IN ('observee', 'prevue_tigge')),
    temperature_c       REAL, humidite_pct REAL, vent_ms REAL,
    rayonnement_wm2     REAL, ensoleillement_min REAL, precipitation_mm REAL,
    PRIMARY KEY (heure_utc, code_region, type)
);
COMMENT ON TABLE meteo_regionale IS
  'Météo horaire des 12 régions (une station par région). observee : Météo-France 2013-2025 (04_meteo_meteofrance.py). prevue_tigge : ECMWF prévue la veille 2022-2024 (meteo_prevue_tigge/). Pour la validation, utiliser prevue_tigge.';
"""


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------- lecture des fichiers

def regions_de_reference() -> pd.DataFrame:
    st = pd.read_csv(RACINE / "donnees" / "stations_meteo.csv", sep=";")
    st = st.drop_duplicates("code_region")
    return pd.DataFrame({"code_region": st["code_region"], "nom": st["nom_region"],
                         "zone_vacances": st["code_region"].map(ZONES),
                         "population": (st["population_milliers"] * 1000).astype(int)})


def lire_conso() -> pd.DataFrame:
    if not CONSO.exists():
        sys.exit(f"{CONSO} absent : lancer 12_conso_regionale.py (ou git pull).")
    c = pd.read_parquet(CONSO).reset_index()
    return pd.DataFrame({"heure_utc": c["heure_utc"], "code_region": c["code_region"].astype(str),
                         "conso_mw": c["conso_mw"],
                         "est_interpolee": c["methode"].astype(str).eq("interpolation"),
                         "est_aberrante": c["est_aberrante"].astype(bool)})


def extraire_meteo(chemin: Path, regions: set) -> pd.DataFrame:
    m = pd.read_parquet(chemin).reset_index()
    m["heure_utc"] = pd.to_datetime(m["heure_utc"], utc=True)
    m = m[m["code_region"].isin(regions) & (m["heure_utc"] >= DEBUT)]
    m = m.dropna(subset=COLS_METEO, how="all")
    return m[["heure_utc", "code_region", *COLS_METEO]].reset_index(drop=True)


def preparer() -> None:
    """Copie la météo des 12 régions (sans FR, depuis 2013) dans le dossier poussé."""
    regions = set(ZONES)
    for type_, (pousse, local) in METEO.items():
        if not local.exists():
            log(f"{type_} : {local} absent, sauté")
            continue
        m = extraire_meteo(local, regions)
        m.to_parquet(pousse, index=False)
        log(f"{type_} : {len(m)} lignes ({m['heure_utc'].min()} -> {m['heure_utc'].max()}), "
            f"couverture température {m['temperature_c'].notna().mean() * 100:.1f} % -> "
            f"{pousse.relative_to(RACINE)} ({pousse.stat().st_size / 1e6:.1f} Mo)")


def lire_meteo() -> pd.DataFrame:
    morceaux = []
    for type_, (pousse, local) in METEO.items():
        chemin = pousse if pousse.exists() else local
        if not chemin.exists():
            log(f"météo {type_} : aucun fichier (ni {pousse.name} ni {local.name}), sautée")
            continue
        m = extraire_meteo(chemin, set(ZONES))
        m.insert(2, "type", type_)
        morceaux.append(m)
        log(f"météo {type_} : {len(m)} lignes lues dans {chemin.relative_to(RACINE)}")
    return pd.concat(morceaux, ignore_index=True) if morceaux else pd.DataFrame()


# ---------------------------------------------------------------- écriture

def adresse_base() -> str:
    try:
        from dotenv import load_dotenv
        load_dotenv(RACINE / ".env")
    except ImportError:
        pass
    url = os.environ.get("DATABASE_URL")
    if not url:
        sys.exit("DATABASE_URL introuvable : il faut le fichier .env à la racine du dépôt.")
    return url


def taille_base(cur) -> int:
    cur.execute("SELECT pg_database_size(current_database())")
    return int(cur.fetchone()[0])


def copier(cur, table: str, cle: list[str], df: pd.DataFrame, bloc: int = 200_000) -> int:
    """COPY par blocs dans une table temporaire, puis INSERT ... ON CONFLICT DO UPDATE."""
    cols = list(df.columns)
    cur.execute(f"CREATE TEMP TABLE tmp (LIKE {table} INCLUDING DEFAULTS) ON COMMIT DROP")
    for i in range(0, len(df), bloc):
        tampon = io.StringIO()
        morceau = df.iloc[i:i + bloc].copy()
        morceau["heure_utc"] = morceau["heure_utc"].dt.strftime("%Y-%m-%d %H:%M:%S+00")
        morceau.to_csv(tampon, index=False, header=False, na_rep="")
        with cur.copy(f"COPY tmp ({', '.join(cols)}) FROM STDIN (FORMAT csv)") as cp:
            cp.write(tampon.getvalue())
        log(f"  {table} : {min(i + bloc, len(df))}/{len(df)} lignes envoyées")
    valeurs = [c for c in cols if c not in cle]
    maj = ", ".join(f"{c} = EXCLUDED.{c}" for c in valeurs)
    # WHERE : une ligne identique n'est pas réécrite (sinon PostgreSQL en garde une copie
    # morte et la base gonfle à chaque relance, ce qui compte avec les 0,5 Go de Neon)
    differe = (f"({', '.join('t.' + c for c in valeurs)}) IS DISTINCT FROM "
               f"({', '.join('EXCLUDED.' + c for c in valeurs)})")
    cur.execute(f"INSERT INTO {table} AS t ({', '.join(cols)}) SELECT {', '.join(cols)} FROM tmp "
                f"ON CONFLICT ({', '.join(cle)}) DO UPDATE SET {maj} WHERE {differe}")
    n = cur.rowcount
    cur.execute("DROP TABLE tmp")
    return n


def charger(conso: pd.DataFrame, meteo: pd.DataFrame, forcer: bool) -> None:
    import psycopg
    regions = regions_de_reference()
    with psycopg.connect(adresse_base()) as conn, conn.cursor() as cur:
        avant = taille_base(cur)
        deja = {}
        for t in OCTETS_PAR_LIGNE:
            cur.execute("SELECT to_regclass(%s) IS NOT NULL", (t,))
            if cur.fetchone()[0]:
                cur.execute(f"SELECT count(*) FROM {t}")
                deja[t] = cur.fetchone()[0]
        nouveau = {"conso_regionale": len(conso), "meteo_regionale": len(meteo)}
        estime = avant + sum(max(nouveau[t] - deja.get(t, 0), 0) * o
                             for t, o in OCTETS_PAR_LIGNE.items())
        log(f"Taille de la base : {avant / 1e6:.0f} Mo ; estimée après : {estime / 1e6:.0f} Mo "
            f"(limite Neon gratuit 500 Mo)")
        if estime > LIMITE_OCTETS and not forcer:
            sys.exit("Trop gros pour Neon gratuit : rien n'a été écrit. Charger la conso seule "
                     "(--sans-meteo), ou --forcer si la limite du compte est plus haute.")

        cur.execute("ALTER TABLE region ADD COLUMN IF NOT EXISTS zone_vacances CHAR(1)")
        cur.execute("ALTER TABLE region ADD COLUMN IF NOT EXISTS population INTEGER")
        for r in regions.itertuples(index=False):
            cur.execute("INSERT INTO region (code_region, nom, zone_vacances, population) "
                        "VALUES (%s, %s, %s, %s) ON CONFLICT (code_region) DO UPDATE SET "
                        "nom = EXCLUDED.nom, zone_vacances = EXCLUDED.zone_vacances, "
                        "population = EXCLUDED.population",
                        (r.code_region, r.nom, r.zone_vacances, int(r.population)))
        log(f"region : {len(regions)} régions ajoutées ou mises à jour")
        cur.execute(SCHEMA)

        n = copier(cur, "conso_regionale", ["heure_utc", "code_region"], conso)
        log(f"conso_regionale : {n} lignes nouvelles ou changées (0 = déjà à jour)")
        if len(meteo):
            n = copier(cur, "meteo_regionale", ["heure_utc", "code_region", "type"], meteo)
            log(f"meteo_regionale : {n} lignes nouvelles ou changées (0 = déjà à jour)")
        conn.commit()

        log("Vérification :")
        cur.execute("SELECT code_region, count(*), count(conso_mw), min(heure_utc), max(heure_utc), "
                    "round(avg(conso_mw)) FROM conso_regionale GROUP BY 1 ORDER BY 1")
        for r in cur.fetchall():
            print(f"    conso {r[0]} : {r[1]} h, {r[2]} avec conso, {r[3]} -> {r[4]}, moyenne {r[5]} MW")
        if len(meteo):
            cur.execute("SELECT type, count(*), count(temperature_c), min(heure_utc), max(heure_utc) "
                        "FROM meteo_regionale GROUP BY 1 ORDER BY 1")
            for r in cur.fetchall():
                print(f"    météo {r[0]} : {r[1]} lignes, {r[2]} avec température, {r[3]} -> {r[4]}")
        log(f"Taille de la base après : {taille_base(cur) / 1e6:.0f} Mo")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--preparer", action="store_true",
                   help="copier la météo régionale dans donnees/conso_regionale/ (à pousser), sans base")
    p.add_argument("--verifier", action="store_true", help="lire les fichiers, ne rien écrire")
    p.add_argument("--sans-meteo", action="store_true", help="charger la conso seulement")
    p.add_argument("--forcer", action="store_true", help="ignorer la limite de 0,5 Go")
    a = p.parse_args()

    if a.preparer:
        preparer()
        return
    conso = lire_conso()
    log(f"conso_regionale : {len(conso)} lignes, {conso['code_region'].nunique()} régions, "
        f"{conso['conso_mw'].notna().mean() * 100:.2f} % avec conso")
    meteo = pd.DataFrame() if a.sans_meteo else lire_meteo()
    if a.verifier:
        log("--verifier : rien n'est écrit.")
        return
    charger(conso, meteo, a.forcer)
    log("Terminé.")


if __name__ == "__main__":
    main()
