"""
Prépare les données du dashboard POWER (application web statique : dashboard/public/).

Entrées :
  resultats/regional/<modele>_predictions.parquet            (regional_<modele>.py)
  resultats/regional/<modele>_predictions_par_region.parquet
  donnees/conso_regionale/conso_regionale_horaire.parquet    (12_conso_regionale.py)
  calendrier_2012_2025.csv, donnees/stations_meteo.csv
  donnees/geo/regions_france.geojson   (contours IGN Admin Express via data.gouv.fr, simplifiés)
Sorties :
  dashboard/public/data/meta.json      régions, contours, normales 2013-2021, calendrier
  dashboard/public/data/series.txt     conso réelle et prévisions heure par heure (gzip + base64, ~2 Mo)

Lancer (depuis le dossier du dépôt), après les scripts regional_*.py :
    python code/dashboard/construire_dashboard.py
    python3 -m http.server 8080 -d dashboard/public      puis http://localhost:8080
Mise en ligne : voir dashboard/LISEZMOI.md (Firebase Hosting).
"""

import base64
import datetime as dt
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

RACINE = Path(__file__).resolve().parents[2]
RES = RACINE / "resultats" / "regional"
DATA = RACINE / "dashboard" / "public" / "data"
TZ = "Europe/Paris"

REGIONS = ["ARA", "BFC", "BRE", "CVL", "GES", "HDF", "IDF", "NAQ", "NOR", "OCC", "PAC", "PDL"]
COURT = {"ARA": "Auvergne-Rhône-Alpes", "BFC": "Bourgogne-Franche-Comté", "BRE": "Bretagne",
         "CVL": "Centre-Val de Loire", "GES": "Grand Est", "HDF": "Hauts-de-France",
         "IDF": "Île-de-France", "NAQ": "Nouvelle-Aquitaine", "NOR": "Normandie",
         "OCC": "Occitanie", "PAC": "Provence-Alpes-Côte d'Azur", "PDL": "Pays de la Loire"}
ETIQ = {"ARA": "Auvergne-RA", "BFC": "Bourgogne-FC", "BRE": "Bretagne", "CVL": "Centre-VdL",
        "GES": "Grand Est", "HDF": "Hauts-de-France", "IDF": "Île-de-France",
        "NAQ": "Nouvelle-Aquitaine", "NOR": "Normandie", "OCC": "Occitanie", "PAC": "PACA",
        "PDL": "Pays de la Loire"}
MODELES = [("lightgbm", "LightGBM"), ("xgboost", "XGBoost"), ("catboost", "CatBoost")]
VIDE = 65535


def u16(a: np.ndarray, pas: float = 1.0) -> np.ndarray:
    a = np.asarray(a, dtype="float64") / pas
    out = np.full(a.shape, VIDE, dtype="<u2")
    ok = np.isfinite(a)
    out[ok] = np.clip(np.round(a[ok]), 0, VIDE - 1)
    return out


def main() -> None:
    heures = pd.date_range("2021-12-31 23:00", "2024-12-31 22:00", freq="h", tz="UTC")
    local = heures.tz_convert(TZ)
    jour0 = pd.Timestamp("2022-01-01")
    jour = (local.tz_localize(None).normalize() - jour0).days.to_numpy()
    nb_jours = int(jour.max()) + 1
    dates = pd.date_range(jour0, periods=nb_jours, freq="D")

    cal = pd.read_csv(RACINE / "calendrier_2012_2025.csv", encoding="utf-8-sig")
    cal["Date"] = pd.to_datetime(cal["Date"])
    ferie = cal.set_index("Date")["Jour_férié"].reindex(dates).fillna(0).astype(int)

    conso = pd.read_parquet(RACINE / "donnees" / "conso_regionale" / "conso_regionale_horaire.parquet")
    large = conso["conso_mw"].unstack("code_region")[REGIONS]
    large.index = pd.to_datetime(large.index, utc=True)
    reel = large.reindex(heures)

    # Normale : conso moyenne 2013-2021 par région, mois, jour ouvré ou non, heure de Paris
    app = large[(large.index.tz_convert(TZ).year >= 2013) & (large.index.tz_convert(TZ).year <= 2021)]
    la = app.index.tz_convert(TZ)
    jf = cal.set_index("Date")["Jour_férié"]
    ferie_app = jf.reindex(la.tz_localize(None).normalize()).fillna(0).to_numpy().astype(bool)
    ouvre = (la.dayofweek < 5) & ~ferie_app
    g = app.groupby([la.month, ouvre.astype(int), la.hour]).mean()
    normale = np.zeros((len(REGIONS), 12, 2, 24))
    for (m, o, h), ligne in g.iterrows():
        normale[:, m - 1, o, h] = ligne[REGIONS].to_numpy()

    st = pd.read_csv(RACINE / "donnees" / "stations_meteo.csv", sep=";").drop_duplicates("code_region")
    pop = st.set_index("code_region")["population_milliers"].reindex(REGIONS)

    preds, nats, scores = [], [], {}
    for nom, _ in MODELES:
        p = pd.read_parquet(RES / f"{nom}_predictions_par_region.parquet")
        p.index = pd.to_datetime(p.index, utc=True)
        preds.append(p.reindex(heures)[REGIONS].to_numpy().T)
        q = pd.read_parquet(RES / f"{nom}_predictions.parquet")
        q.index = pd.to_datetime(q.index, utc=True)
        nats.append(q["national_prevue"].reindex(heures).to_numpy())
        scores[nom] = json.loads((RES / f"{nom}_scores.json").read_text())

    blocs = [u16(reel.to_numpy().T).ravel(),
             u16(np.stack(preds)).ravel(),
             u16(np.stack(nats), pas=2.0).ravel(),
             jour.astype("<u2"),
             local.hour.to_numpy().astype("u1")]
    brut = b"".join(b.tobytes() for b in blocs)
    meta = {
        "regions": [{"code": r, "nom": COURT[r], "etiq": ETIQ[r], "pop": float(pop[r])} for r in REGIONS],
        "modeles": [{"id": i, "nom": n} for i, n in MODELES],
        "nH": len(heures), "nD": nb_jours, "jour0": "2022-01-01",
        "jours": {"sem": [int(d.dayofweek) for d in dates], "ferie": ferie.tolist()},
        "normale": np.round(normale).astype(int).ravel().tolist(),
        "geo": json.loads((RACINE / "donnees" / "geo" / "regions_france.geojson").read_text()),
        "rapide": any(s.get("rapide") for s in scores.values()),
        # SHAP : poids moyen (MW) et sens de chaque variable, par modèle et par architecture
        "shap": {nom: {archi: {"mw": info.get("shap_mw"), "sens": info.get("shap_sens")}
                       for archi, info in sc.get("entrainement", {}).items() if info.get("shap_mw")}
                 for nom, sc in scores.items()},
        "genere": dt.date.today().isoformat(),
    }
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    # séries heure par heure, compressées (la page les décompresse elle-même)
    # (gzip puis base64 : un simple fichier texte, servi partout, Firebase comme localhost)
    (DATA / "series.txt").write_text(base64.b64encode(gzip.compress(brut, 9)).decode(), encoding="ascii")
    ancien = DATA / "series.bin"
    if ancien.exists():
        ancien.unlink()
    couv = np.isfinite(preds[0]).all(axis=0).mean() * 100
    taille = sum(f.stat().st_size for f in DATA.iterdir()) / 1e6
    print(f"{DATA.relative_to(RACINE)} : {taille:.1f} Mo, prédictions sur {couv:.0f} % des heures 2022-2024"
          + (" (résultats d'essai rapide)" if meta["rapide"] else ""))


if __name__ == "__main__":
    main()
