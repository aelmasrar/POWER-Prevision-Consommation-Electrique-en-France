"""
Météo PRÉVUE LA VEILLE par l'ECMWF (archive TIGGE), téléchargée à 5 en parallèle.

Pourquoi à 5 : le serveur de l'ECMWF n'accepte qu'une requête en attente par compte, et
chaque requête attend 7 à 24 h. Avec 5 comptes, on a 5 files en même temps.

Chacun lance SON script (hugo_, momo_, yassine_, maxou_, amine_get_forecast.py), qui :
  1. télécharge sa part (une requête à la fois, jusqu'à 6 mois par requête, France seulement),
     avec reprise automatique : relancer la MÊME commande après un arrêt de l'ordinateur ;
  2. extrait les valeurs aux 12 stations -> donnees/meteo_prevue_tigge/points/ (petits fichiers) ;
  3. passe de 6 h à 1 h, nettoie, fait la moyenne France, et écrit sa part propre :
     donnees/meteo_prevue_tigge/<prenom>_meteo_prevue_horaire.parquet
Ensuite chacun pousse le dossier donnees/meteo_prevue_tigge/ sur GitHub, et Hugo lance
`python code/donnees/meteo_prevue_tigge/hugo_get_forecast.py --fusion` pour assembler
2022-2024 en un seul fichier : donnees/base/meteo_prevue_tigge_horaire.parquet.

Source : ECMWF, archive TIGGE, portail ECDS. Gratuit recherche/enseignement, licence
CC BY-NC 4.0, à citer : « ECMWF, archive TIGGE ».
  - prévision haute résolution jusqu'au 11/11/2024, prévision de contrôle ensuite ;
  - run de 00 h UTC du jour J-1, échéances 24 à 48 h = la journée J entière ;
  - une valeur toutes les 6 h, grille 0,25°, rectangle autour de la France.

Mêmes 6 variables et mêmes unités que la météo mesurée (meteo_observee_horaire.parquet) :
  temperature_c, humidite_pct (Magnus, à partir du point de rosée), vent_ms (10 m),
  rayonnement_wm2 (net TIGGE / (1 - albédo 0,15) = global), ensoleillement_min, precipitation_mm.

Passage de 6 h à 1 h :
  - température, humidité, vent : interpolation + profil journalier moyen de la station ;
  - rayonnement, ensoleillement : total de 6 h réparti selon la hauteur du soleil ;
  - pluie : total de 6 h réparti selon le profil horaire moyen de la pluie à la station.
Les profils (profils_stations.parquet) viennent de la météo MESURÉE 2012-2021 (années
d'entraînement) : rien n'est appris sur les années de validation.
Nettoyage : bruit de calcul négatif -> 0, humidité <= 100 %, ensoleillement <= 60 min,
valeurs hors bornes physiques -> vide.
"""

import argparse
import json
import time
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=FutureWarning)

RACINE = Path(__file__).resolve().parents[3]
DOSSIER = RACINE / "donnees" / "meteo_prevue_tigge"          # suivi par Git : on le pousse
DOSSIER_POINTS = DOSSIER / "points"
PROFILS = DOSSIER / "profils_stations.parquet"
DOSSIER_GRIB = RACINE / "donnees" / "brut" / "tigge" / "grib"  # hors Git (gros fichiers bruts)
DOSSIER_BASE = RACINE / "donnees" / "base"
STATIONS = RACINE / "donnees" / "stations_meteo.csv"
OBSERVEE = DOSSIER_BASE / "meteo_observee_horaire.parquet"
CONFIG = Path.home() / ".cdsapirc"

DEBUT_TOTAL, FIN_TOTAL = "2022-01-01", "2024-12-31"           # validation
BASCULE_CONTROLE = pd.Timestamp("2024-11-12")
ZONE = [51.5, -5.5, 42.0, 9.5]                                # nord, ouest, sud, est
ECHEANCES = [24, 30, 36, 42, 48]
VARIABLES_API = ["2_m_temperature", "2_m_dewpoint_temperature",
                 "10_m_u_component_of_wind", "10_m_v_component_of_wind",
                 "sunshine_duration", "surface_net_solar_radiation", "total_precipitation"]
VARIABLES_GRIB = ["t2m", "d2m", "u10", "v10", "sund", "ssr", "tp"]
NOMS = ["temperature_c", "humidite_pct", "vent_ms", "rayonnement_wm2",
        "ensoleillement_min", "precipitation_mm"]
BORNES = {"temperature_c": (-30, 45), "humidite_pct": (0, 100), "vent_ms": (0, 60),
          "rayonnement_wm2": (0, 1400), "ensoleillement_min": (0, 60), "precipitation_mm": (0, 150)}
ALBEDO = 0.15
TAILLE = 6                     # mois au plus par requête
ATTENTE_S = 60                 # entre deux vérifications du serveur
POINT_S = 600                  # un point d'avancement toutes les 10 min
DUREE_REQUETE_H = 15.0         # attente par requête constatée fin novembre 2026 (7 à 24 h)
ESSAIS_MAX = 4

# Partage des RUNS (jours de lancement de la prévision ; le run du jour J-1 prévoit le jour J).
# Mois déjà reçus par Hugo avant le partage : 2021-12 (31/12), 2022-01, 2022-06, 2022-08,
# 2023-01, 2024-05. Février 2022 est déjà en file sur le compte de Hugo.
# Novembre 2024 est coupé en deux au changement de modèle (haute résolution -> contrôle).
PARTS = {
    "hugo":    [("2022-02-01", "2022-07-31")],
    "momo":    [("2022-09-01", "2022-12-31"), ("2024-11-01", "2024-11-11")],
    "yassine": [("2023-02-01", "2023-07-31"), ("2024-11-12", "2024-12-31")],
    "maxou":   [("2023-08-01", "2023-12-31"), ("2024-01-01", "2024-04-30")],
    "amine":   [("2024-06-01", "2024-10-31")],
}


def log(msg: str) -> None:
    print(f"[{datetime.now():%d/%m %H:%M}] {msg}", flush=True)


def duree(h: float) -> str:
    return f"{h * 60:.0f} min" if h < 1 else (f"{h:.1f} h" if h < 48 else f"{h / 24:.1f} jours")


# ---------------------------------------------------------------- lots (un lot = un mois de runs)

def lots(debut: str, fin: str) -> list[dict]:
    """Découpe une plage de runs en lots mensuels ; novembre 2024 est coupé au changement de modèle."""
    jours = pd.date_range(debut, fin, freq="D")
    res = []
    for (an, mois), js in pd.Series(jours, index=jours).groupby([jours.year, jours.month]):
        for type_ in ["high_resolution_forecast", "control_forecast"]:
            sel = [j for j in js if (j < BASCULE_CONTROLE) == (type_ == "high_resolution_forecast")]
            if not sel:
                continue
            entier = len(sel) == pd.Period(f"{an}-{mois:02d}").days_in_month
            cle = f"{an}-{mois:02d}" if entier else f"{an}-{mois:02d}_{sel[0].day:02d}-{sel[-1].day:02d}"
            res.append({"cle": cle, "annee": an, "mois": mois, "jours": [j.day for j in sel],
                        "type": type_, "entier": entier})
    return res


def fichier_points(lot: dict) -> Path:
    return DOSSIER_POINTS / f"tigge_{lot['cle']}.parquet"


def lot_fait(lot: dict) -> bool:
    f = fichier_points(lot)
    if not f.exists():
        return False
    try:
        p = pd.read_parquet(f, columns=["variable"])
    except Exception:
        return False
    return set(VARIABLES_GRIB) <= set(p["variable"].astype(str).unique())


def grouper(tous: list[dict], a_faire: set[str]) -> list[list[dict]]:
    """Blocs de mois consécutifs sans trou (même année, même modèle), au plus TAILLE mois.
    Un mois déjà reçu peut être redemandé s'il est au milieu d'un bloc : l'attente vient
    de la file, pas de la taille. Seuls les blocs qui contiennent un mois à faire sont gardés."""
    groupes, cour = [], []
    for u in tous:
        if cour:
            p = cour[-1]
            fin_de_mois = p["jours"][-1] == pd.Period(f"{p['annee']}-{p['mois']:02d}").days_in_month
            suite = (fin_de_mois and u["jours"][0] == 1 and u["annee"] == p["annee"]
                     and u["mois"] == p["mois"] + 1 and u["type"] == p["type"])
            if not suite or len(cour) >= TAILLE:
                groupes.append(cour)
                cour = []
        cour.append(u)
    if cour:
        groupes.append(cour)
    res = []
    for g in groupes:
        idx = [i for i, u in enumerate(g) if u["cle"] in a_faire]
        if idx:
            res.append(g[idx[0]: idx[-1] + 1])        # on enlève les mois déjà reçus aux bords
    return res


def requete(g: list[dict]) -> dict:
    jours = sorted({d for u in g for d in u["jours"]})
    return {"origin": "ecmwf", "year": [str(g[0]["annee"])], "month": [f"{u['mois']:02d}" for u in g],
            "day": [f"{d:02d}" for d in jours], "time": "00:00", "level_type": "single_level",
            "variable": VARIABLES_API, "forecast_type": g[0]["type"],
            "leadtime_hour": [str(e) for e in ECHEANCES], "area": ZONE, "grid": "0.25/0.25",
            "data_format": "grib"}


# ---------------------------------------------------------------- extraction

def extraire(grib: Path, stations: pd.DataFrame) -> pd.DataFrame:
    import cfgrib
    import xarray as xr
    lat = xr.DataArray(stations["lat"].to_numpy(), dims="station")
    lon = xr.DataArray(stations["lon"].to_numpy(), dims="station")
    morceaux = []
    for ds in cfgrib.open_datasets(str(grib), backend_kwargs={"indexpath": ""}):
        for nom in ds.data_vars:
            if nom not in VARIABLES_GRIB:
                continue
            da = ds[nom]
            if "time" not in da.dims:
                da = da.expand_dims("time")
            if "step" not in da.dims:
                da = da.expand_dims("step")
            p = da.sel(latitude=lat, longitude=lon, method="nearest")
            df = p.to_dataframe(name="valeur").reset_index()[["time", "step", "station", "valeur"]]
            df["variable"] = nom
            morceaux.append(df)
    if not morceaux:
        return pd.DataFrame()
    b = pd.concat(morceaux, ignore_index=True)
    b["code_region"] = stations["code_region"].to_numpy()[b["station"].to_numpy()]
    b["run"] = pd.to_datetime(b["time"]).dt.tz_localize("UTC")
    b["echeance_h"] = (pd.to_timedelta(b["step"]) / pd.Timedelta(hours=1)).round().astype("int16")
    return b[["code_region", "run", "echeance_h", "variable", "valeur"]].astype(
        {"valeur": "float32", "code_region": "category", "variable": "category"})


def traiter_grib(g: list[dict], grib: Path, stations: pd.DataFrame) -> list[str]:
    """Extrait un fichier reçu et le range en un parquet par lot. Renvoie les lots complets."""
    try:
        b = extraire(grib, stations)
    except Exception as e:
        log(f"  fichier illisible ({str(e)[:120]}), il sera redemandé")
        grib.unlink(missing_ok=True)
        return []
    faits = []
    if not len(b):
        return faits
    jour_run = b["run"].dt.tz_convert(None).dt.normalize()
    for u in g:
        dates = pd.to_datetime([f"{u['annee']}-{u['mois']:02d}-{d:02d}" for d in u["jours"]])
        part = b[jour_run.isin(dates)]
        if set(VARIABLES_GRIB) - set(part["variable"].astype(str).unique()):
            log(f"  {u['cle']} : absent ou incomplet dans le fichier, il sera redemandé")
            continue
        tmp = fichier_points(u).with_suffix(".part")
        part.to_parquet(tmp, index=False)
        tmp.replace(fichier_points(u))
        log(f"  {u['cle']} : extrait ({part['run'].dt.date.nunique()}/{len(u['jours'])} runs)")
        faits.append(u["cle"])
    return faits


# ---------------------------------------------------------------- phase 1 : téléchargement

def client_ecds():
    from ecmwf.datastores import Client
    if not CONFIG.exists():
        raise SystemExit(f"Fichier {CONFIG} absent : voir le LISEZMOI (clé de l'API ECDS).")
    cfg = dict(l.split(":", 1) for l in CONFIG.read_text().splitlines() if ":" in l)
    return Client(url=cfg["url"].strip(), key=cfg["key"].strip(), progress=False)


def depuis(texte: str | None) -> float:
    if not texte:
        return 0.0
    return (datetime.now() - datetime.strptime(texte, "%Y-%m-%d %H:%M")).total_seconds() / 3600


def telecharger(prenom: str, tous: list[dict], stations: pd.DataFrame) -> None:
    suivi_f = RACINE / "donnees" / "brut" / "tigge" / f"requetes_{prenom}.json"

    def sauver(s: dict) -> None:
        tmp = suivi_f.with_suffix(".part")
        tmp.write_text(json.dumps(s, indent=1))
        tmp.replace(suivi_f)

    try:
        suivi = json.loads(suivi_f.read_text())
    except Exception:
        suivi = {}
    par_cle = {u["cle"]: u for u in tous}
    a_faire = {u["cle"] for u in tous if not lot_fait(u)}
    for f in sorted(DOSSIER_GRIB.glob("tigge_*.grib")):     # reçu mais pas extrait (arrêt juste après)
        g = [par_cle[c] for c in f.stem.removeprefix("tigge_").split("+") if c in a_faire]
        if g:
            a_faire -= set(traiter_grib(g, f, stations))
    n = len(tous)

    def reste(durees: list[float]) -> str:
        h = float(np.median(durees)) if durees else DUREE_REQUETE_H
        pris = {c for s in suivi.values() for c in s["unites"]}
        n_req = len(grouper(tous, a_faire - pris)) + len(suivi)
        return f"{n_req} requête(s) restante(s), environ {duree(n_req * h)}"

    log(f"Phase 1/3 : téléchargement de ta part. Prêts : {n - len(a_faire)}/{n} mois. {reste([])}.")
    if not a_faire:
        return
    client = client_ecds()
    durees, essais, dernier = [], {}, 0.0
    while a_faire:
        try:
            # 1. requête en cours (y compris d'un lancement précédent)
            for cle_req, s in list(suivi.items()):
                try:
                    remote = client.get_remote(s["id"])
                    etat = remote.status
                except Exception as e:
                    if "404" in str(e) or "not found" in str(e).lower():
                        log(f"  {cle_req} : requête inconnue du serveur (expirée), elle sera renvoyée")
                        suivi.pop(cle_req)
                        sauver(suivi)
                        continue
                    raise
                if etat != s.get("etat"):
                    if etat == "running":
                        log(f"  {cle_req} : le serveur traite la requête (après {duree(depuis(s['envoye']))} d'attente)")
                    s["etat"] = etat
                if etat == "successful":
                    grib = DOSSIER_GRIB / f"tigge_{cle_req}.grib"
                    tmp = grib.with_suffix(".part")
                    tmp.unlink(missing_ok=True)
                    remote.download(str(tmp))
                    tmp.replace(grib)
                    h = depuis(s["envoye"])
                    durees.append(h)
                    log(f"  {cle_req} : téléchargé ({grib.stat().st_size / 1e6:.1f} Mo, {duree(h)} après l'envoi)")
                    a_faire -= set(traiter_grib([par_cle[c] for c in s["unites"] if c in par_cle], grib, stations))
                    suivi.pop(cle_req)
                elif etat in ("failed", "rejected", "dismissed", "deleted"):
                    msg = ""
                    try:
                        remote.results_ready
                    except Exception as e:
                        msg = str(e)[:300]
                    suivi.pop(cle_req)
                    if "queued requests" in msg or "Maximum number" in msg:
                        log(f"  {cle_req} : file pleine côté serveur, nouvel envoi plus tard")
                    else:
                        essais[cle_req] = essais.get(cle_req, 0) + 1
                        log(f"  {cle_req} : refusée par le serveur, essai {essais[cle_req]}/{ESSAIS_MAX} ({msg[:150]})")
                        if essais[cle_req] >= ESSAIS_MAX:
                            log(f"  {cle_req} : abandonnée pour ce lancement. Relancer plus tard, ou prévenir Hugo.")
                            a_faire -= set(s["unites"])
                sauver(suivi)

            # 2. une seule requête en attente à la fois (limite du serveur)
            if not suivi and a_faire:
                g = grouper(tous, a_faire)[0]
                cle_req = "+".join(u["cle"] for u in g)
                remote = client.submit("tigge-forecasts", requete(g))
                suivi[cle_req] = {"id": remote.request_id, "etat": "accepted",
                                  "unites": [u["cle"] for u in g], "envoye": f"{datetime.now():%Y-%m-%d %H:%M}"}
                sauver(suivi)
                log(f"  {cle_req} : requête envoyée ({', '.join(u['cle'] for u in g)})")

            # 3. point d'avancement
            if time.time() - dernier > POINT_S:
                faits = n - len(a_faire)
                en_cours = [f"{c} ({s.get('etat')} depuis {duree(depuis(s['envoye']))})" for c, s in suivi.items()]
                log(f"Avancement : {faits}/{n} mois ({faits / n:.0%}) | en cours : "
                    f"{', '.join(en_cours) or 'aucune'} | {reste(durees)}")
                dernier = time.time()
        except KeyboardInterrupt:
            log("Arrêt demandé. Relancer la même commande pour reprendre (la requête en cours est gardée).")
            raise SystemExit(1)
        except Exception as e:
            log(f"Problème de connexion ({str(e)[:120]}). Nouvel essai dans {ATTENTE_S} s.")
        if a_faire:
            time.sleep(ATTENTE_S)


# ---------------------------------------------------------------- phases 2 et 3 : 6 h -> 1 h

def points_6h(brut: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    b = brut.drop_duplicates(["code_region", "run", "echeance_h", "variable"]).pivot_table(
        index=["code_region", "run", "echeance_h"], columns="variable", values="valeur", observed=True).reset_index()
    b.columns = [str(c) for c in b.columns]
    b["valide"] = b["run"] + pd.to_timedelta(b["echeance_h"].astype(int), unit="h")
    b = b.sort_values(["code_region", "run", "echeance_h"])
    g = b.groupby(["code_region", "run"], observed=True)
    for v in ["ssr", "tp", "sund"]:
        b[f"{v}_6h"] = g[v].diff()
    inst = b[b["echeance_h"].between(24, 42)].copy()
    t, d = inst["t2m"] - 273.15, inst["d2m"] - 273.15
    inst["temperature_c"] = t
    inst["humidite_pct"] = 100 * np.exp(17.625 * d / (243.04 + d)) / np.exp(17.625 * t / (243.04 + t))
    inst["vent_ms"] = np.hypot(inst["u10"], inst["v10"])
    inst = inst.set_index(["code_region", "valide"])[["temperature_c", "humidite_pct", "vent_ms"]]
    cum = b[b["echeance_h"].between(30, 48)].copy()
    cum["debut"] = cum["valide"] - pd.Timedelta(hours=6)
    cum["ssr_6h_wm2"] = cum["ssr_6h"] / 21600 / (1 - ALBEDO)
    cum["tp_6h_mm"] = cum["tp_6h"]
    cum["sund_6h_min"] = cum["sund_6h"] / 60
    cum = cum.set_index(["code_region", "debut"])[["ssr_6h_wm2", "tp_6h_mm", "sund_6h_min"]]
    return inst[~inst.index.duplicated()], cum[~cum.index.duplicated()]


def hauteur_soleil(index: pd.DatetimeIndex, lat: float, lon: float) -> np.ndarray:
    tm = index + pd.Timedelta(minutes=30)
    doy, hh = tm.dayofyear.values, tm.hour.values + tm.minute.values / 60
    dec = np.radians(23.44) * np.sin(2 * np.pi * (284 + doy) / 365)
    ha = np.radians(15 * (hh + lon / 15 - 12))
    la = np.radians(lat)
    return np.clip(np.sin(la) * np.sin(dec) + np.cos(la) * np.cos(dec) * np.cos(ha), 0, None)


def repartir(total: pd.Series, poids: pd.Series, bloc: pd.DatetimeIndex) -> pd.Series:
    s = poids.groupby(bloc).transform("sum")
    return total * (poids / s.replace(0, np.nan)).fillna(1 / 6)


def vers_horaire(inst, cum, st, index, prof: pd.DataFrame) -> pd.DataFrame:
    h = pd.DataFrame(index=index)
    cle = list(zip(index.month, index.hour))
    for nom in ["temperature_c", "humidite_pct", "vent_ms"]:
        s = inst[nom].reindex(index) if nom in inst else pd.Series(np.nan, index=index)
        lin = s.interpolate("time", limit=5, limit_area="inside")
        h[nom] = lin + np.nan_to_num(prof[f"ecart_{nom}"].reindex(cle).to_numpy())
    bloc = index.floor("6h")
    tot = cum.reindex(bloc)
    tot.index = index
    soleil = pd.Series(hauteur_soleil(index, st.lat, st.lon), index=index)
    h["rayonnement_wm2"] = repartir(tot["ssr_6h_wm2"] * 6, soleil, bloc)
    h["ensoleillement_min"] = repartir(tot["sund_6h_min"], soleil, bloc)
    pluie = pd.Series(prof["pluie_moyenne_mm"].reindex(cle).to_numpy(), index=index)
    h["precipitation_mm"] = repartir(tot["tp_6h_mm"], pluie, bloc)
    return h


def nettoyer(h: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    c = {}
    for nom, (mini, maxi) in BORNES.items():
        s = h[nom]
        if nom != "temperature_c":
            s = s.mask((s < 0) & (s > -1), 0)
        if nom in ("humidite_pct", "ensoleillement_min"):
            s = s.clip(upper=maxi)
        hors = (s < mini) | (s > maxi)
        c[nom] = int(hors.sum())
        h[nom] = s.mask(hors)
    return h.astype("float32"), c


def moyenne_ponderee(par_region: dict, poids: pd.Series) -> pd.DataFrame:
    noms = next(iter(par_region.values())).columns
    res = {}
    for nom in noms:
        v = pd.DataFrame({r: d[nom] for r, d in par_region.items()})
        w = v.notna().mul(poids[v.columns], axis=1)
        res[nom] = (v.fillna(0) * w).sum(axis=1) / w.sum(axis=1).replace(0, np.nan)
    return pd.DataFrame(res).astype("float32")


def construire(fichiers: list[Path], jours_prevus: pd.DatetimeIndex, stations: pd.DataFrame,
               sortie: Path, csv_fr: Path | None, etat: Path) -> None:
    log(f"Phase 2/3 : lecture de {len(fichiers)} fichiers de points, calcul des points de 6 h")
    brut = pd.concat([pd.read_parquet(f) for f in fichiers], ignore_index=True)
    brut["code_region"] = brut["code_region"].astype(str)
    brut["variable"] = brut["variable"].astype(str)
    inst, cum = points_6h(brut)
    prof_tout = pd.read_parquet(PROFILS).set_index(["code_region", "mois", "heure"])

    log("Phase 3/3 : passage à l'heure (profils du jour, soleil, pluie), nettoyage, moyenne France")
    index = pd.date_range(jours_prevus.min(), jours_prevus.max() + pd.Timedelta(hours=23),
                          freq="h", tz="UTC", name="heure_utc")
    index = index[index.normalize().tz_localize(None).isin(jours_prevus)]
    regions = set(inst.index.get_level_values(0))
    par_region, nettoyage = {}, {}
    for k, st in enumerate(stations.itertuples(), 1):
        i = inst.xs(st.code_region, level="code_region") if st.code_region in regions else pd.DataFrame()
        c = cum.xs(st.code_region, level="code_region") if st.code_region in regions else \
            pd.DataFrame(columns=cum.columns)
        h, n = nettoyer(vers_horaire(i, c, st, index, prof_tout.loc[st.code_region]))
        par_region[st.code_region], nettoyage[st.code_region] = h[NOMS], n
        log(f"  station {k}/{len(stations)} ({k / len(stations):.0%}) : {st.code_region} {st.nom_station}")
    poids = stations.groupby("code_region")["population_milliers"].first()
    france = moyenne_ponderee(par_region, poids)
    longue = pd.concat([d.assign(code_region=r) for r, d in {**par_region, "FR": france}.items()])
    longue = longue.reset_index().set_index(["heure_utc", "code_region"]).sort_index()
    sortie.parent.mkdir(parents=True, exist_ok=True)
    longue.to_parquet(sortie)
    if csv_fr:
        france.to_csv(csv_fr, sep=";", decimal=",")

    vides = france["temperature_c"].isna()
    jours_vides = sorted({str(d.date()) for d in france.index[vides]})
    constat = ["Météo prévue la veille, ECMWF via TIGGE (run 00 h UTC de J-1, échéances 24-48 h)",
               f"Jours couverts : {jours_prevus.min():%d/%m/%Y} -> {jours_prevus.max():%d/%m/%Y} "
               f"({len(index)} heures)",
               f"Heures sans température (France) : {int(vides.sum())}"
               + (f" ; jours touchés : {', '.join(jours_vides[:15])}{' ...' if len(jours_vides) > 15 else ''}"
                  if jours_vides else ""),
               "", "Nettoyage (valeurs impossibles mises à vide, par station) :"]
    for r, n in nettoyage.items():
        constat.append(f"    {r} : " + (", ".join(f"{k} {v}" for k, v in n.items() if v) or "rien"))
    constat += ["", "[FR] heures couvertes :"]
    for nom in france.columns:
        constat.append(f"    {nom:<20} {france[nom].notna().mean():6.1%}")
    if OBSERVEE.exists():
        obs = pd.read_parquet(OBSERVEE).xs("FR", level="code_region").reindex(index)
        e = france - obs
        constat += ["", "[FR] écart prévue - mesurée (erreur moyenne | biais) :"]
        for nom in NOMS:
            constat.append(f"    {nom:<20} {e[nom].abs().mean():7.2f} | {e[nom].mean():+7.2f}")
    etat.write_text("\n".join(constat) + "\n", encoding="utf-8")
    print("\n".join(constat))
    log(f"Terminé : {sortie.relative_to(RACINE)}")


# ---------------------------------------------------------------- programmes

def lancer(prenom: str) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--fusion", action="store_true",
                   help="(Hugo) assemble les parts de tout le monde en un seul fichier 2022-2024")
    p.add_argument("--sans-telechargement", action="store_true",
                   help="refait seulement le fichier propre à partir des points déjà là")
    a = p.parse_args()
    for d in (DOSSIER_POINTS, DOSSIER_GRIB, DOSSIER_BASE):
        d.mkdir(parents=True, exist_ok=True)
    stations = pd.read_csv(STATIONS, sep=";", dtype={"num_poste": str})

    if a.fusion:
        tous = [u for d, f in [(DEBUT_TOTAL, FIN_TOTAL)] for u in lots("2021-12-31", f)]
        manque = [u["cle"] for u in tous if u["entier"] and not lot_fait(u)
                  and not any(DOSSIER_POINTS.glob(f"tigge_{u['cle']}*.parquet"))]
        log(f"Fusion 2022-2024 : {len(tous) - len(manque)} mois de runs présents"
            + (f", manquants : {', '.join(manque)}" if manque else ", rien ne manque"))
        construire(sorted(DOSSIER_POINTS.glob("tigge_*.parquet")),
                   pd.date_range(DEBUT_TOTAL, FIN_TOTAL, freq="D"), stations,
                   DOSSIER_BASE / "meteo_prevue_tigge_horaire.parquet",
                   DOSSIER_BASE / "meteo_prevue_tigge_fr_horaire.csv",
                   DOSSIER_BASE / "etat_meteo_tigge.txt")
        return

    tous = [u for d, f in PARTS[prenom] for u in lots(d, f)]
    log(f"Bonjour {prenom} : ta part = runs du " + " et du ".join(
        f"{pd.Timestamp(d):%d/%m/%Y} au {pd.Timestamp(f):%d/%m/%Y}" for d, f in PARTS[prenom])
        + f" ({len(tous)} mois).")
    if not a.sans_telechargement:
        telecharger(prenom, tous, stations)
    restants = [u["cle"] for u in tous if not lot_fait(u)]
    if restants:
        log(f"Il manque encore : {', '.join(restants)}. Relancer la même commande.")
        return
    log("Toute ta part est téléchargée.")
    # le run du jour J-1 prévoit le jour J
    jours = pd.DatetimeIndex(sorted({pd.Timestamp(u["annee"], u["mois"], d) + pd.Timedelta(days=1)
                                     for u in tous for d in u["jours"]}))
    fichiers = [fichier_points(u) for u in tous]
    construire(fichiers, jours, stations, DOSSIER / f"{prenom}_meteo_prevue_horaire.parquet", None,
               DOSSIER / f"etat_{prenom}.txt")
    log("Il reste à pousser sur GitHub (voir le LISEZMOI) :")
    log("  git add donnees/meteo_prevue_tigge && git commit -m \"Météo prévue TIGGE : part de "
        f"{prenom}\" && git pull --rebase && git push")
