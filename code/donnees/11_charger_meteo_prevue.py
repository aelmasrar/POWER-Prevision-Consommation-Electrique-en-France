"""
Étape 11 : charger la météo PRÉVUE la veille dans la base Neon (table meteo_prevue).

Entrée : donnees/base/meteo_prevue_horaire.parquet (produit par 10_meteo_prevue.py).
Sortie : table meteo_prevue, mêmes colonnes et unités que meteo, série France (FR)
seulement (la table region ne contient que FR), heures entièrement vides retirées,
colonne source. Crée la table : à ne lancer qu'une fois (échoue si elle existe).

Usage (depuis le dossier POWER) :  python code/donnees/11_charger_meteo_prevue.py
"""
import os
import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine, text
load_dotenv(".env")
COLS=["temperature_c","humidite_pct","vent_ms","rayonnement_wm2","ensoleillement_min","precipitation_mm"]
d=pd.read_parquet("donnees/base/meteo_prevue_horaire.parquet").xs("FR",level="code_region")
d.index=pd.to_datetime(d.index,utc=True)
d=d.dropna(how="all")
d=d.reset_index().assign(code_region="FR", source="open-meteo previous runs, prevision de la veille (day1)")
print(len(d), d.heure_utc.min(), d.heure_utc.max())
e=create_engine(os.environ["DATABASE_URL"])
with e.begin() as c:
    c.execute(text("""
      CREATE TABLE meteo_prevue (
        heure_utc timestamptz NOT NULL,
        code_region text NOT NULL REFERENCES region(code_region),
        temperature_c real, humidite_pct real, vent_ms real,
        rayonnement_wm2 real, ensoleillement_min real, precipitation_mm real,
        source text NOT NULL,
        PRIMARY KEY (heure_utc, code_region))"""))
    c.execute(text("""COMMENT ON TABLE meteo_prevue IS
      'Météo PRÉVUE la veille (Open-Meteo, API des runs précédents, échéance J-1), France pondérée par la population, mêmes colonnes et unités que meteo. 2024-2025 seulement. Produite par code/donnees/10_meteo_prevue.py. Pour la validation et le test, pas pour l''entraînement.'"""))
    d[["heure_utc","code_region"]+COLS+["source"]].to_sql("meteo_prevue", c, if_exists="append", index=False, method="multi", chunksize=2000)
with e.connect() as c:
    print(c.execute(text("select count(*), min(heure_utc), max(heure_utc), count(temperature_c) from meteo_prevue")).fetchone())
    print(c.execute(text("select extract(year from heure_utc) a, count(*) from meteo_prevue group by 1 order by 1")).fetchall())
    print(c.execute(text("""select round(avg(abs(p.temperature_c-m.temperature_c))::numeric,2), count(*) from meteo_prevue p join meteo m using(heure_utc,code_region) where extract(year from p.heure_utc)=2024""")).fetchone())
