"""
Étape 11 : météo PRÉVUE LA VEILLE par l'ECMWF, pour la validation 2022-2024 (archive TIGGE).

Pourquoi : le modèle apprend sur la météo mesurée (2012-2021) mais doit être noté avec
la météo qu'on connaît vraiment au moment de prévoir : la prévision de la veille.

Le script fait tout, du téléchargement au fichier final prêt à l'emploi :
  1. Téléchargement : UNE requête à la fois (le serveur refuse les requêtes en parallèle),
     jusqu'à 6 mois par requête (l'attente est surtout la file, pas la taille), zone France.
     Si le serveur refuse une requête trop grosse, elle est coupée en deux automatiquement. Reprise automatique : relancer la MÊME commande
     après un arrêt du Mac. Les mois déjà extraits (donnees/brut/tigge/points/) sont sautés,
     la requête en cours sur le serveur (donnees/brut/tigge/requetes.json) est reprise au
     lieu d'être renvoyée, donc on ne refait pas la file d'attente.
  2. Extraction : dès qu'un mois arrive, valeurs aux 12 stations -> petit parquet par mois.
  3. Quand tous les mois sont là, automatiquement : passage de 6 h à 1 h, nettoyage,
     moyenne France pondérée par la population, fichiers finaux dans donnees/base/.

Source : ECMWF, archive TIGGE, portail ECDS. Gratuit recherche/enseignement, licence
CC BY-NC 4.0, à citer : « ECMWF, archive TIGGE ».
  - prévision haute résolution jusqu'au 11/11/2024, prévision de contrôle ensuite
    (depuis le 12/11/2024 le contrôle tourne à 9 km et remplace la haute résolution) ;
  - run de 00 h UTC du jour J-1, échéances 24 à 48 h = la journée J entière ;
  - une valeur toutes les 6 h, grille 0,25°, rectangle autour de la France.

Mêmes 6 variables et mêmes unités que la météo mesurée (meteo_observee_horaire.parquet) :
  temperature_c       température à 2 m
  humidite_pct        à partir de la température et du point de rosée à 2 m (formule de Magnus)
  vent_ms             vitesse du vent à 10 m (à partir des composantes est-ouest et nord-sud)
  rayonnement_wm2     rayonnement solaire net TIGGE ramené au rayonnement global :
                      global = net / (1 - albédo), albédo moyen du sol fixé à 0,15
  ensoleillement_min  durée d'ensoleillement
  precipitation_mm    pluie

Passage de 6 h à 1 h, sans ligne droite naïve (méthodes testées sur la météo observée) :
  - température, humidité, vent : interpolation entre les points de 6 h + profil journalier
    moyen de la station (écart moyen à la ligne droite, par mois et par heure) ;
  - rayonnement, ensoleillement : total de 6 h réparti selon la hauteur du soleil ;
  - pluie : total de 6 h réparti selon le profil horaire moyen de la pluie à la station.
Tous les profils sont appris sur la météo MESURÉE des années d'entraînement (2012-2021)
seulement : rien n'est appris sur les années de validation ou de test.
Cumuls : la valeur de l'heure h couvre h -> h+1, comme dans la base.

Nettoyage : petites valeurs négatives dues au calcul -> 0, humidité plafonnée à 100 %,
ensoleillement à 60 min, valeurs hors bornes physiques -> vide, comptées dans le constat.

Sorties finales (donnees/base/, hors Git) :
  meteo_prevue_tigge_horaire.parquet   par région + 'FR', même format que meteo_observee_horaire
  meteo_prevue_tigge_fr_horaire.csv    France seule
  etat_meteo_tigge.txt                 jours manquants, nettoyage, écart prévue / mesurée par année

Installation (une fois, dans le .venv) :
    pip install ecmwf-datastores-client cfgrib eccodes xarray
    fichier ~/.cdsapirc :  url: https://ecds.ecmwf.int/api
                           key: <token ECDS>

Usage (depuis le dossier POWER), Mac empêché de dormir :
    caffeinate -dis python code/donnees/11_meteo_tigge.py
    caffeinate -dis python code/donnees/11_meteo_tigge.py --fin 2025-12-31   # ajouter le test 2025
    caffeinate -dis python code/donnees/11_meteo_tigge.py --mois-par-requete 3
    python code/donnees/11_meteo_tigge.py --finir-quand-meme                  # avec ce qui est déjà là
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

RACINE = Path(__file__).resolve().parents[2]
DOSSIER_TIGGE = RACINE / "donnees" / "brut" / "tigge"
DOSSIER_GRIB = DOSSIER_TIGGE / "grib"
DOSSIER_POINTS = DOSSIER_TIGGE / "points"
SUIVI = DOSSIER_TIGGE / "requetes.json"
DOSSIER_BASE = RACINE / "donnees" / "base"
STATIONS = RACINE / "donnees" / "stations_meteo.csv"
OBSERVEE = DOSSIER_BASE / "meteo_observee_horaire.parquet"
CONFIG = Path.home() / ".cdsapirc"

APPRENTISSAGE = slice("2012", "2021")           # années d'entraînement : seuls les profils viennent d'ici
BASCULE_CONTROLE = pd.Timestamp("2024-11-12")
ZONE = [51.5, -5.5, 42.0, 9.5]                  # nord, ouest, sud, est
ECHEANCES = [24, 30, 36, 42, 48]
VARIABLES_API = ["2_m_temperature", "2_m_dewpoint_temperature",
                 "10_m_u_component_of_wind", "10_m_v_component_of_wind",
                 "sunshine_duration", "surface_net_solar_radiation", "total_precipitation"]
VARIABLES_GRIB = ["t2m", "d2m", "u10", "v10", "sund", "ssr", "tp"]
NOMS = ["temperature_c", "humidite_pct", "vent_ms", "rayonnement_wm2",
        "ensoleillement_min", "precipitation_mm"]
BORNES = {"temperature_c": (-30, 45), "humidite_pct": (0, 100), "vent_ms": (0, 60),
          "rayonnement_wm2": (0, 1400), "ensoleillement_min": (0, 60), "precipitation_mm": (0, 150)}
ALBEDO = 0.15                                   # rayonnement net -> global
ATTENTE_S = 60                                  # entre deux vérifications du serveur
POINT_S = 600                                   # un point d'avancement toutes les 10 min
DUREE_REQUETE_H = 10.0                          # attente par requête constatée fin novembre 2026
ESSAIS_MAX = 4


def log(msg: str) -> None:
    print(f"[{datetime.now():%d/%m %H:%M}] {msg}", flush=True)


def duree(h: float) -> str:
    return f"{h * 60:.0f} min" if h < 1 else (f"{h:.1f} h" if h < 48 else f"{h / 24:.1f} jours")


# ---------------------------------------------------------------- lots à télécharger

def lots(debut: pd.Timestamp, fin: pd.Timestamp) -> list[dict]:
    """Un lot = une requête (un mois, ou un morceau de mois au changement de modèle).
    Le premier lot ne contient que le run de la veille du début (prévision du premier jour)."""
    res = []
    veille = debut - pd.Timedelta(days=1)
    for mois in pd.date_range(veille.replace(day=1), fin, freq="MS"):
        jours = pd.date_range(mois, mois + pd.offsets.MonthEnd(0), freq="D")
        jours = jours[(jours >= veille) & (jours < fin)]          # run de J-1 pour chaque jour J
        for type_ in ["high_resolution_forecast", "control_forecast"]:
            js = [j for j in jours if (j < BASCULE_CONTROLE) == (type_ == "high_resolution_forecast")]
            if js:
                coupe = len(js) != len(jours) and type_ == "control_forecast"
                res.append({"cle": f"{mois:%Y-%m}" + ("_ctrl" if coupe else ""), "annee": mois.year,
                            "mois": mois.month, "jours": [j.day for j in js], "type": type_})
    return res


def requete(unites: list[dict], type_: str) -> dict:
    """Une requête pour un ou plusieurs lots consécutifs de la même année.
    Les listes année x mois x jour sont croisées par le serveur, les dates impossibles ignorées."""
    jours = sorted({d for u in unites for d in u["jours"]})
    return {"origin": "ecmwf", "year": [str(unites[0]["annee"])],
            "month": [f"{u['mois']:02d}" for u in unites], "day": [f"{d:02d}" for d in jours],
            "time": "00:00", "level_type": "single_level", "variable": VARIABLES_API,
            "forecast_type": type_, "leadtime_hour": [str(e) for e in ECHEANCES], "area": ZONE,
            "grid": "0.25/0.25", "data_format": "grib"}


def mois_entier(u: dict) -> bool:
    return len(u["jours"]) == pd.Period(f"{u['annee']}-{u['mois']:02d}").days_in_month


def grouper(libres: list[dict], taille: int) -> list[list[dict]]:
    """Regroupe des lots consécutifs (mois entiers, même année, même modèle) par paquets de `taille`."""
    groupes, cour = [], []
    for u in libres:
        if cour:
            prec = cour[-1]
            suite = (u["annee"] == prec["annee"] and u["mois"] == prec["mois"] + 1 and u["type"] == prec["type"]
                     and mois_entier(u) and mois_entier(prec))
            if not suite or len(cour) >= taille:
                groupes.append(cour)
                cour = []
        cour.append(u)
    if cour:
        groupes.append(cour)
    return groupes


# ---------------------------------------------------------------- extraction d'un mois

def extraire(grib: Path, stations: pd.DataFrame) -> pd.DataFrame:
    """Valeurs brutes au point de grille le plus proche de chaque station, format long."""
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


def fichier_points(lot: dict) -> Path:
    return DOSSIER_POINTS / f"tigge_{lot['cle']}.parquet"


def lot_fait(lot: dict) -> bool:
    """Un lot est fait si son parquet existe, se lit et contient les 7 variables."""
    f = fichier_points(lot)
    if not f.exists():
        return False
    try:
        p = pd.read_parquet(f, columns=["variable"])
    except Exception:
        return False
    return set(VARIABLES_GRIB) <= set(p["variable"].astype(str).unique())


def traiter_grib(unites: list[dict], grib: Path, stations: pd.DataFrame) -> list[str]:
    """Extrait un fichier et le découpe en un parquet par lot. Renvoie les lots complets."""
    try:
        b = extraire(grib, stations)
    except Exception as e:
        log(f"  fichier illisible ({str(e)[:120]}), il sera retéléchargé")
        grib.unlink(missing_ok=True)
        return []
    faits = []
    if not len(b):
        return faits
    jour_run = b["run"].dt.tz_convert(None).dt.normalize()
    for u in unites:
        dates = pd.to_datetime([f"{u['annee']}-{u['mois']:02d}-{d:02d}" for d in u["jours"]])
        part = b[jour_run.isin(dates)]
        manque = set(VARIABLES_GRIB) - set(part["variable"].astype(str).unique())
        if manque:
            log(f"  {u['cle']} : absent ou incomplet dans le fichier ({len(part)} valeurs), il sera redemandé")
            continue
        tmp = fichier_points(u).with_suffix(".part")
        part.to_parquet(tmp, index=False)
        tmp.replace(fichier_points(u))               # jamais de parquet à moitié écrit
        log(f"  {u['cle']} : extrait ({part['run'].dt.date.nunique()}/{len(u['jours'])} runs)")
        faits.append(u["cle"])
    return faits


# ---------------------------------------------------------------- phase 1 : téléchargement

def client_ecds():
    from ecmwf.datastores import Client
    cfg = dict(l.split(":", 1) for l in CONFIG.read_text().splitlines() if ":" in l)
    return Client(url=cfg["url"].strip(), key=cfg["key"].strip(), progress=False)


def charger_suivi() -> dict:
    try:
        return json.loads(SUIVI.read_text())
    except Exception:
        return {}


def sauver_suivi(suivi: dict) -> None:
    tmp = SUIVI.with_suffix(".part")
    tmp.write_text(json.dumps(suivi, indent=1))
    tmp.replace(SUIVI)


def depuis(texte: str | None) -> float:
    """Heures écoulées depuis une date 'AAAA-MM-JJ HH:MM'."""
    if not texte:
        return 0.0
    return (datetime.now() - datetime.strptime(texte, "%Y-%m-%d %H:%M")).total_seconds() / 3600


def telecharger_tout(tous: list[dict], stations: pd.DataFrame, taille: int) -> list[dict]:
    restants = {l["cle"]: l for l in tous if not lot_fait(l)}
    tous_par_cle = {l["cle"]: l for l in tous}
    for f in sorted(DOSSIER_GRIB.glob("tigge_*.grib")):    # téléchargé mais pas extrait (arrêt juste après)
        unites = [restants[c] for c in f.stem.removeprefix("tigge_").split("+") if c in restants]
        if unites:
            for c in traiter_grib(unites, f, stations):
                restants.pop(c, None)
    n_tot = len(tous)

    def estimation(durees: list[float]) -> str:
        h = float(np.median(durees)) if durees else DUREE_REQUETE_H
        n_req = len(grouper(list(restants.values()), taille))
        return f"{duree(n_req * h)} ({n_req} requêtes de ~{duree(h)})"

    log(f"Phase 1/3 : téléchargement, jusqu'à {taille} mois par requête. Prêts : {n_tot - len(restants)}/{n_tot} "
        f"({(n_tot - len(restants)) / n_tot:.0%}). Restants : {len(restants)}, soit environ {estimation([])}.")
    if not restants:
        return []

    client = client_ecds()
    suivi = charger_suivi()
    for k, s in suivi.items():                         # ancien format : une requête = un lot
        s.setdefault("unites", [k])
    abandonnes, durees, essais = [], [], {}
    dernier_point = 0.0
    while restants:
        try:
            # 1. faire avancer les requêtes déjà envoyées (y compris celles d'un lancement précédent)
            for cle_req, s in list(suivi.items()):
                if not s.get("id"):
                    suivi.pop(cle_req)
                    continue
                try:
                    remote = client.get_remote(s["id"])
                    etat = remote.status
                except Exception as e:
                    if "404" in str(e) or "not found" in str(e).lower():
                        log(f"  {cle_req} : requête inconnue du serveur (expirée), elle sera renvoyée")
                        suivi.pop(cle_req)
                        sauver_suivi(suivi)
                        continue
                    raise
                if etat != s.get("etat"):
                    if etat == "running":
                        log(f"  {cle_req} : le serveur traite la requête (après {duree(depuis(s.get('envoye')))} d'attente)")
                    s["etat"] = etat
                if etat == "successful":
                    grib = DOSSIER_GRIB / f"tigge_{cle_req}.grib"
                    tmp = grib.with_suffix(".part")
                    tmp.unlink(missing_ok=True)
                    remote.download(str(tmp))
                    tmp.replace(grib)
                    h = depuis(s.get("envoye"))
                    log(f"  {cle_req} : téléchargé ({grib.stat().st_size / 1e6:.1f} Mo, {duree(h)} après l'envoi)")
                    unites = [restants[c] for c in s["unites"] if c in restants]
                    if sum(len(tous_par_cle[c]["jours"]) for c in s["unites"] if c in tous_par_cle) >= 28:
                        durees.append(h)                     # ne compte pas les petits lots (un seul jour)
                    for c in traiter_grib(unites, grib, stations):
                        restants.pop(c, None)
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
                    elif len(s["unites"]) > 1:
                        taille = max(1, len(s["unites"]) // 2)   # requête trop grosse ? on coupe en deux
                        log(f"  {cle_req} : refusée ({msg[:120]}). Nouvel essai par paquets de {taille} mois.")
                    else:
                        c = s["unites"][0]
                        essais[c] = essais.get(c, 0) + 1
                        log(f"  {c} : échec côté serveur, essai {essais[c]}/{ESSAIS_MAX} ({msg[:150]})")
                        if essais[c] >= 2 and c in restants and restants[c]["type"] == "high_resolution_forecast":
                            restants[c]["type"] = "control_forecast"   # repli si la haute résolution manque
                            log(f"  {c} : nouvel essai avec la prévision de contrôle")
                        if essais[c] >= ESSAIS_MAX and c in restants:
                            log(f"  {c} : abandonné. Il sera réessayé au prochain lancement.")
                            abandonnes.append(restants.pop(c))
                sauver_suivi(suivi)

            # 2. une seule requête en attente à la fois (limite du serveur)
            pris = {c for s in suivi.values() for c in s["unites"]}
            libres = [u for u in restants.values() if u["cle"] not in pris]
            if not suivi and libres:
                g = grouper(libres, taille)[0]
                cle_req = "+".join(u["cle"] for u in g)
                remote = client.submit("tigge-forecasts", requete(g, g[0]["type"]))
                suivi[cle_req] = {"id": remote.request_id, "etat": "accepted", "unites": [u["cle"] for u in g],
                                  "envoye": f"{datetime.now():%Y-%m-%d %H:%M}"}
                sauver_suivi(suivi)
                log(f"  {cle_req} : requête envoyée ({sum(len(u['jours']) for u in g)} runs, "
                    f"{g[0]['type'].split('_')[0]})")

            # 3. point d'avancement
            if time.time() - dernier_point > POINT_S or not restants:
                faits = n_tot - len(restants) - len(abandonnes)
                en_cours = [f"{c} ({s.get('etat')} depuis {duree(depuis(s.get('envoye')))})" for c, s in suivi.items()]
                log(f"Avancement : {faits}/{n_tot} mois ({faits / n_tot:.1%}) | en cours : "
                    f"{', '.join(en_cours) or 'aucun'} | reste environ {estimation(durees)}")
                dernier_point = time.time()
        except KeyboardInterrupt:
            log("Arrêt demandé. Relancer la même commande pour reprendre (la requête en cours est gardée).")
            raise SystemExit(1)
        except Exception as e:
            log(f"Problème de connexion ({str(e)[:120]}). Nouvel essai dans {ATTENTE_S} s.")
        if restants:
            time.sleep(ATTENTE_S)
    return abandonnes


# ---------------------------------------------------------------- phase 2 : points de 6 h

def points_6h(brut: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Instantanés aux heures 00/06/12/18 UTC et cumuls par tranche de 6 h, pour chaque station.
    Jour J = run de J-1 à 00 h. Une tranche [s, s+6h) = différence des deux échéances qui l'encadrent."""
    b = brut.pivot_table(index=["code_region", "run", "echeance_h"], columns="variable",
                         values="valeur", observed=True).reset_index()
    b.columns = [str(c) for c in b.columns]
    b["valide"] = b["run"] + pd.to_timedelta(b["echeance_h"].astype(int), unit="h")
    b = b.sort_values(["code_region", "run", "echeance_h"])
    g = b.groupby(["code_region", "run"], observed=True)
    for v in ["ssr", "tp", "sund"]:
        b[f"{v}_6h"] = g[v].diff()                          # cumul depuis l'échéance 0 -> cumul sur 6 h
    inst = b[b["echeance_h"].between(24, 42)].copy()        # 00/06/12/18 h du jour J
    t, d = inst["t2m"] - 273.15, inst["d2m"] - 273.15
    inst["temperature_c"] = t
    inst["humidite_pct"] = 100 * np.exp(17.625 * d / (243.04 + d)) / np.exp(17.625 * t / (243.04 + t))
    inst["vent_ms"] = np.hypot(inst["u10"], inst["v10"])
    inst = inst.set_index(["code_region", "valide"])[["temperature_c", "humidite_pct", "vent_ms"]]
    cum = b[b["echeance_h"].between(30, 48)].copy()         # tranches qui finissent à 06, 12, 18, 24 h
    cum["debut"] = cum["valide"] - pd.Timedelta(hours=6)
    cum["ssr_6h_wm2"] = cum["ssr_6h"] / 21600 / (1 - ALBEDO)  # J/m² net sur 6 h -> W/m² global moyen
    cum["tp_6h_mm"] = cum["tp_6h"]                            # kg/m² = mm
    cum["sund_6h_min"] = cum["sund_6h"] / 60
    cum = cum.set_index(["code_region", "debut"])[["ssr_6h_wm2", "tp_6h_mm", "sund_6h_min"]]
    return inst[~inst.index.duplicated()], cum[~cum.index.duplicated()]


# ---------------------------------------------------------------- phase 3 : passage à l'heure

def hauteur_soleil(index: pd.DatetimeIndex, lat: float, lon: float) -> np.ndarray:
    """cos de l'angle zénithal au milieu de chaque heure (0 la nuit)."""
    tm = index + pd.Timedelta(minutes=30)
    doy, hh = tm.dayofyear.values, tm.hour.values + tm.minute.values / 60
    dec = np.radians(23.44) * np.sin(2 * np.pi * (284 + doy) / 365)
    ha = np.radians(15 * (hh + lon / 15 - 12))
    la = np.radians(lat)
    return np.clip(np.sin(la) * np.sin(dec) + np.cos(la) * np.cos(dec) * np.cos(ha), 0, None)


def profil(obs: pd.Series, index: pd.DatetimeIndex) -> np.ndarray:
    """Écart moyen de la mesure à sa ligne droite entre points de 6 h, par mois et par heure,
    appris sur les années d'entraînement, puis recopié sur `index`."""
    o = obs.loc[APPRENTISSAGE]
    o_lin = o.where(o.index.hour % 6 == 0).interpolate("time", limit=5, limit_area="inside")
    ecart = o - o_lin
    p = ecart.groupby([ecart.index.month, ecart.index.hour]).mean()
    return np.nan_to_num(p.reindex(list(zip(index.month, index.hour))).to_numpy())


def repartir(total: pd.Series, poids: pd.Series, bloc: pd.DatetimeIndex) -> pd.Series:
    """Répartit le total de chaque tranche de 6 h selon des poids horaires (somme = total)."""
    s = poids.groupby(bloc).transform("sum")
    part = (poids / s.replace(0, np.nan)).fillna(1 / 6)       # poids tous nuls : parts égales
    return total * part


def vers_horaire(inst: pd.DataFrame, cum: pd.DataFrame, st, index: pd.DatetimeIndex,
                 obs: pd.DataFrame | None) -> pd.DataFrame:
    h = pd.DataFrame(index=index)
    # instantanés : interpolation + profil journalier de la station
    for nom in ["temperature_c", "humidite_pct", "vent_ms"]:
        s = inst[nom].reindex(index) if nom in inst else pd.Series(np.nan, index=index)
        lin = s.interpolate("time", limit=5, limit_area="inside")   # ne comble jamais un jour manquant
        if obs is not None and nom in obs:
            lin = lin + profil(obs[nom], index)
        h[nom] = lin
    # cumuls : chaque heure reçoit une part du total de sa tranche de 6 h
    bloc = index.floor("6h")
    tot = cum.reindex(bloc)
    tot.index = index
    soleil = pd.Series(hauteur_soleil(index, st.lat, st.lon), index=index)
    h["rayonnement_wm2"] = repartir(tot["ssr_6h_wm2"] * 6, soleil, bloc)        # 6 h x moyenne = total
    h["ensoleillement_min"] = repartir(tot["sund_6h_min"], soleil, bloc)
    if obs is not None and "precipitation_mm" in obs:                           # pluie : profil horaire moyen
        o = obs["precipitation_mm"].loc[APPRENTISSAGE]
        p = o.groupby([o.index.month, o.index.hour]).mean()
        poids_pluie = pd.Series(p.reindex(list(zip(index.month, index.hour))).to_numpy(), index=index)
    else:
        poids_pluie = pd.Series(1.0, index=index)
    h["precipitation_mm"] = repartir(tot["tp_6h_mm"], poids_pluie, bloc)
    return h


def nettoyer(h: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Petites valeurs négatives dues au calcul -> 0 ; plafonds physiques ; valeurs impossibles -> vide."""
    c = {}
    for nom, (mini, maxi) in BORNES.items():
        s = h[nom]
        if nom != "temperature_c":
            s = s.mask((s < 0) & (s > -1), 0)
        if nom in ("humidite_pct", "ensoleillement_min"):
            s = s.clip(upper=maxi)                         # 100,3 % -> 100 %, 60,2 min -> 60
        hors = (s < mini) | (s > maxi)
        c[nom] = int(hors.sum())
        h[nom] = s.mask(hors)
    return h.astype("float32"), c


def moyenne_ponderee(par_region: dict[str, pd.DataFrame], poids: pd.Series) -> pd.DataFrame:
    """Même calcul que 04_meteo_meteofrance.py : repondérée si une région manque."""
    noms = next(iter(par_region.values())).columns
    resultat = {}
    for nom in noms:
        valeurs = pd.DataFrame({r: d[nom] for r, d in par_region.items()})
        w = valeurs.notna().mul(poids[valeurs.columns], axis=1)
        resultat[nom] = (valeurs.fillna(0) * w).sum(axis=1) / w.sum(axis=1).replace(0, np.nan)
    return pd.DataFrame(resultat).astype("float32")


def construire_base(tous: list[dict], stations: pd.DataFrame, debut: pd.Timestamp,
                    fin: pd.Timestamp, abandonnes: list[dict]) -> None:
    fichiers = [fichier_points(l) for l in tous if fichier_points(l).exists()]
    log(f"Phase 2/3 : lecture des {len(fichiers)} mois extraits, points de 6 h")
    brut = pd.concat([pd.read_parquet(f) for f in fichiers], ignore_index=True)
    brut["code_region"] = brut["code_region"].astype(str)
    brut["variable"] = brut["variable"].astype(str)
    inst, cum = points_6h(brut)

    log("Phase 3/3 : passage à l'heure (profils du jour, soleil, pluie), nettoyage, moyenne France")
    index = pd.date_range(debut, fin + pd.Timedelta(hours=23), freq="h", name="heure_utc")
    obs_long = pd.read_parquet(OBSERVEE) if OBSERVEE.exists() else None
    if obs_long is None:
        log("  attention : météo mesurée absente, pas de profil journalier (interpolation simple)")
    par_region, nettoyage = {}, {}
    regions = set(inst.index.get_level_values(0))
    for k, st in enumerate(stations.itertuples(), 1):
        obs = obs_long.xs(st.code_region, level="code_region") if obs_long is not None else None
        i = inst.xs(st.code_region, level="code_region") if st.code_region in regions else pd.DataFrame()
        c = cum.xs(st.code_region, level="code_region") if st.code_region in regions else \
            pd.DataFrame(columns=cum.columns)
        h, n = nettoyer(vers_horaire(i, c, st, index, obs))
        par_region[st.code_region], nettoyage[st.code_region] = h[NOMS], n
        log(f"  station {k}/{len(stations)} ({k / len(stations):.0%}) : {st.code_region} {st.nom_station}")

    poids = stations.groupby("code_region")["population_milliers"].first()
    france = moyenne_ponderee(par_region, poids)
    longue = pd.concat([d.assign(code_region=r) for r, d in {**par_region, "FR": france}.items()])
    longue = longue.reset_index().set_index(["heure_utc", "code_region"]).sort_index()
    longue.to_parquet(DOSSIER_BASE / "meteo_prevue_tigge_horaire.parquet")
    france.to_csv(DOSSIER_BASE / "meteo_prevue_tigge_fr_horaire.csv", sep=";", decimal=",")

    # ---- constat
    jours_runs = set(brut["run"].dt.date.unique())
    attendus = pd.date_range(debut - pd.Timedelta(days=1), fin - pd.Timedelta(days=1), freq="D").date
    manquants = [str(j) for j in attendus if j not in jours_runs]
    constat = ["Météo prévue la veille, ECMWF via TIGGE (run 00 h UTC de J-1, échéances 24-48 h)",
               f"Période : {index[0]} -> {index[-1]} ({len(index)} heures)",
               f"Profils horaires appris sur la météo mesurée {APPRENTISSAGE.start}-{APPRENTISSAGE.stop}, "
               f"albédo {ALBEDO}",
               f"Mois abandonnés : {', '.join(l['cle'] for l in abandonnes) or 'aucun'}",
               f"Runs manquants : {len(manquants)}" + (f" ({', '.join(manquants[:20])}"
                                                       f"{' ...' if len(manquants) > 20 else ''})" if manquants else ""),
               "", "Nettoyage (valeurs impossibles mises à vide, par station) :"]
    for r, n in nettoyage.items():
        details = ", ".join(f"{k} {v}" for k, v in n.items() if v)
        constat.append(f"    {r} : {details or 'rien'}")
    constat += ["", "[FR] heures couvertes :"]
    for nom in france.columns:
        constat.append(f"    {nom:<20} {france[nom].notna().mean():6.1%}")
    if obs_long is not None:
        obs = obs_long.xs("FR", level="code_region").reindex(index)
        constat += ["", "[FR] écart prévue - mesurée (erreur moyenne | biais) par année :",
                    "    année   temp °C        hum %       vent m/s     ray W/m²     soleil min   pluie mm"]
        for an in range(debut.year, fin.year + 1):
            e = france.loc[str(an)] - obs.loc[str(an)]
            m, b = e.abs().mean(), e.mean()
            constat.append("    " + f"{an}   " + "  ".join(
                f"{m[n]:5.2f} {b[n]:+5.2f}" for n in NOMS))
    (DOSSIER_BASE / "etat_meteo_tigge.txt").write_text("\n".join(constat) + "\n", encoding="utf-8")
    print("\n".join(constat))
    log("Terminé : donnees/base/meteo_prevue_tigge_horaire.parquet")


# ---------------------------------------------------------------- programme

def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--debut", default="2022-01-01", help="premier jour prévu (défaut : début de la validation)")
    p.add_argument("--fin", default="2024-12-31", help="dernier jour prévu (2025-12-31 pour ajouter le test)")
    p.add_argument("--mois-par-requete", type=int, default=6,
                   help="mois regroupés dans une requête (l'attente est surtout la file, pas la taille)")
    p.add_argument("--finir-quand-meme", action="store_true",
                   help="construit les fichiers finaux avec les mois déjà là, sans télécharger")
    a = p.parse_args()
    debut, fin = pd.Timestamp(a.debut, tz="UTC"), pd.Timestamp(a.fin, tz="UTC")

    for d in (DOSSIER_GRIB, DOSSIER_POINTS, DOSSIER_BASE):
        d.mkdir(parents=True, exist_ok=True)
    stations = pd.read_csv(STATIONS, sep=";", dtype={"num_poste": str})
    tous = lots(debut.tz_localize(None), fin.tz_localize(None) + pd.Timedelta(days=1))
    log(f"Météo prévue la veille du {debut:%d/%m/%Y} au {fin:%d/%m/%Y} : {len(tous)} mois à réunir.")

    abandonnes = [] if a.finir_quand_meme else telecharger_tout(tous, stations, a.mois_par_requete)
    restants = [l for l in tous if not lot_fait(l)]
    if restants and not a.finir_quand_meme:
        log(f"{len(restants)} mois manquent encore : relancer la même commande.")
        return
    if restants:
        log(f"{len(restants)} mois absents ({', '.join(l['cle'] for l in restants)}) : leurs jours resteront vides.")
    else:
        log("Tous les mois sont là.")
    construire_base(tous, stations, debut, fin, abandonnes)


if __name__ == "__main__":
    main()
