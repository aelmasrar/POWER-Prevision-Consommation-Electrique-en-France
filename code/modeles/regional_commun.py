"""
Partie commune aux trois modèles « national contre régional » (LightGBM, XGBoost, CatBoost).

Question posée : vaut-il mieux
  A. NATIONAL : un modèle qui prédit la conso France à partir de la météo France
     (moyenne des 12 stations pondérée par la population), comme aujourd'hui ;
  B. RÉGIONAL : un modèle qui prédit la conso de chaque région avec SA météo, puis on
     additionne les 12 prédictions ?
La relation météo -> conso n'est pas linéaire (chauffage sous ~15 °C, clim au-dessus de
~25 °C) : moyenner la météo avant de prédire fait perdre de l'information.

Pour une comparaison juste, tout est identique entre A et B sauf l'architecture :
  - même cible : la somme des 12 régions (France sans la Corse), même heures notées ;
  - mêmes variables (calendrier, événements, retards de conso, météo, températures lissées) ;
    B a en plus la région et les vacances scolaires de SA zone ;
  - même découpage : apprentissage 2013-2021 sur météo MESURÉE (arrêt anticipé réglé sur
    2021, puis réapprentissage sur 2013-2021), validation 2022-2024 sur météo PRÉVUE la
    veille (ECMWF via TIGGE). 2025 (test) n'est pas touchée.
  - B est UN seul modèle pour les 12 régions (colonne région) : 12 fois plus d'exemples.
    Sa cible et ses retards sont divisés par la conso moyenne de la région (2013-2021),
    pour que la forme de la réponse à la température soit partagée entre régions.

Tout est lu dans des fichiers locaux (pas besoin de Neon) :
  donnees/conso_regionale/conso_regionale_horaire.parquet       (12_conso_regionale.py)
  météo mesurée : donnees/base/meteo_observee_horaire.parquet ou
                  donnees/conso_regionale/meteo_observee_regionale.parquet
  météo prévue  : donnees/base/meteo_prevue_tigge_horaire.parquet ou
                  donnees/conso_regionale/meteo_prevue_tigge_regionale.parquet
  calendrier_2012_2025.csv, donnees/base/evenements_horaire.parquet, donnees/stations_meteo.csv

Sorties, par modèle : resultats/regional/<modele>_predictions.parquet, <modele>_scores.json.
Le graphique et le tableau qui comparent les modèles : comparer_regional.py.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

RACINE = Path(__file__).resolve().parents[2]
DONNEES = RACINE / "donnees"
SORTIE = RACINE / "resultats" / "regional"

TZ = "Europe/Paris"
REGIONS = ["ARA", "BFC", "BRE", "CVL", "GES", "HDF", "IDF", "NAQ", "NOR", "OCC", "PAC", "PDL"]
ZONES = {"ARA": "a", "BFC": "a", "NAQ": "a",
         "BRE": "b", "CVL": "b", "GES": "b", "HDF": "b", "NOR": "b", "PAC": "b", "PDL": "b",
         "IDF": "c", "OCC": "c"}
METEO = ["temperature_c", "humidite_pct", "vent_ms", "rayonnement_wm2",
         "ensoleillement_min", "precipitation_mm"]
EVT_GARDES = ["evt_energie", "evt_sanitaire"]   # evt_energie : seul evt_* utile (Momo, 17/11)
                                                # evt_sanitaire : confinements (en_confinement de la vue)
ANNEES_TRAIN = range(2013, 2021)    # apprentissage avant réglage du nombre d'arbres
ANNEE_ARRET = 2021                  # année qui règle le nombre d'arbres (météo mesurée)
ANNEES_VALID = range(2022, 2025)    # validation, météo prévue la veille
FIN_MESURE = pd.Timestamp("2022-01-01 00:00", tz=TZ).tz_convert("UTC")  # après : météo prévue

CIBLE = "y"           # ce que le modèle apprend (voir variables_serie)
# Cible relative au niveau de la semaine passée (conso / moyenne des 7 jours finissant 48 h
# avant) : la conso de 2022-2024 est ~ 7 % sous celle de 2013-2021 (sobriété après la crise
# de l'énergie). Un modèle qui apprend la conso brute surestime tout 2022-2024 de ~ 2 GW.
# En apprenant le rapport au niveau récent, il suit ce changement de niveau.
# Par défaut : conso brute, comme train_lightgbm.py. Variante : CIBLE=relative python ...
import os
CIBLE_RELATIVE = os.environ.get("CIBLE", "brute") == "relative"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------- lecture

def _lire_meteo(noms: list[Path], quoi: str) -> pd.DataFrame:
    """Prend le plus complet des fichiers présents, garde les 12 régions."""
    meilleur = None
    for chemin in noms:
        if chemin.exists():
            m = pd.read_parquet(chemin)
            if not isinstance(m.index, pd.MultiIndex):
                m = m.set_index(["heure_utc", "code_region"])
            m = m[m.index.get_level_values("code_region").isin(REGIONS)]
            n = int(m["temperature_c"].notna().sum())
            if meilleur is None or n > meilleur[1]:
                meilleur = (m, n, chemin)
    if meilleur is None:
        sys.exit(f"Météo {quoi} introuvable : " + ", ".join(str(n.relative_to(RACINE)) for n in noms))
    m, _, chemin = meilleur
    log(f"météo {quoi} : {chemin.relative_to(RACINE)}")
    m = m[METEO].astype("float32")
    idx = m.index.set_levels(pd.to_datetime(m.index.levels[0], utc=True), level=0)
    m.index = idx
    return m.sort_index()


def lire_donnees() -> dict:
    conso = pd.read_parquet(DONNEES / "conso_regionale" / "conso_regionale_horaire.parquet")
    conso = conso[["conso_mw", "methode"]].copy()
    conso["interpolee"] = conso["methode"].astype(str).eq("interpolation")
    conso = conso.drop(columns="methode")

    obs = _lire_meteo([DONNEES / "base" / "meteo_observee_horaire.parquet",
                       DONNEES / "conso_regionale" / "meteo_observee_regionale.parquet"], "mesurée")
    prev = _lire_meteo([DONNEES / "base" / "meteo_prevue_tigge_horaire.parquet",
                        DONNEES / "conso_regionale" / "meteo_prevue_tigge_regionale.parquet"],
                       "prévue (TIGGE)")

    st = pd.read_csv(DONNEES / "stations_meteo.csv", sep=";").drop_duplicates("code_region")
    population = st.set_index("code_region")["population_milliers"].reindex(REGIONS).astype(float)

    cal = pd.read_csv(RACINE / "calendrier_2012_2025.csv", encoding="utf-8-sig")
    evt = pd.read_parquet(DONNEES / "base" / "evenements_horaire.parquet")[EVT_GARDES]
    return dict(conso=conso, obs=obs, prev=prev, population=population, cal=cal, evt=evt)


# ---------------------------------------------------------------- variables

def calendrier_horaire(cal: pd.DataFrame, heures: pd.DatetimeIndex) -> pd.DataFrame:
    """Calendrier journalier (heure de Paris) -> une ligne par heure UTC."""
    j = pd.DataFrame({
        "date": pd.to_datetime(cal["Date"]).dt.date,
        "est_ferie": cal["Jour_férié"].astype("int8"),
        "est_weekend": cal["Weekend"].astype("int8"),
        "vacances_zone_a": cal["Vacances_zone_A"].astype("int8"),
        "vacances_zone_b": cal["Vacances_zone_B"].astype("int8"),
        "vacances_zone_c": cal["Vacances_zone_C"].astype("int8"),
        "nb_zones_vacances": cal["Nombre_zones_vacances"].astype("int8"),
        "periode_noel": cal["Période_Noël_20_26_dec"].astype("int8"),
        "fin_annee": cal["Fin_année_15_31_dec"].astype("int8"),
    }).set_index("date")
    # Pont : jour ouvré coincé entre un férié et un week-end (ex. vendredi après l'Ascension)
    f, w = j["est_ferie"].astype(bool), j["est_weekend"].astype(bool)
    j["est_pont"] = (~f & ~w & ((f.shift(1, fill_value=False) & w.shift(-1, fill_value=False))
                               | (w.shift(1, fill_value=False) & f.shift(-1, fill_value=False)))
                     ).astype("int8")

    local = heures.tz_convert(TZ)
    h = j.reindex(local.date)
    h.index = heures
    h["heure"] = local.hour.astype("int8")
    h["jour_semaine"] = local.dayofweek.astype("int8")
    h["jour_annee"] = local.dayofyear.astype("int16")
    h["mois"] = local.month.astype("int8")
    return h


def _meteo_continue(obs: pd.Series | pd.DataFrame, prev: pd.Series | pd.DataFrame, prevue: bool):
    """Météo mesurée jusqu'au 31/12/2021, puis prévue (si prevue) ou mesurée."""
    if not prevue:
        return obs
    avant = obs[obs.index < FIN_MESURE]
    apres = prev[prev.index >= FIN_MESURE]
    return pd.concat([avant, apres])


def variables_serie(cible: pd.Series, meteo: pd.DataFrame, cal: pd.DataFrame,
                    evt: pd.DataFrame, grille: pd.DatetimeIndex) -> pd.DataFrame:
    """Toutes les variables pour UNE série (une région ou la France), sur la grille horaire.

    Règle du projet : rien d'inconnu la veille, donc retards de conso d'au moins 48 h.
    Températures lissées 24 h / 72 h (inertie des bâtiments), comme train_lightgbm.py.
    """
    c = cible.reindex(grille)
    d = pd.DataFrame(index=grille)
    niveau = c.shift(48).rolling(168, min_periods=120).mean()
    d["niveau"] = niveau                 # moyenne des 7 jours finissant 48 h avant
    base = niveau if CIBLE_RELATIVE else 1.0
    d[CIBLE] = c / base
    d["lag_48h"] = c.shift(48) / base
    d["lag_168h"] = c.shift(168) / base
    if not CIBLE_RELATIVE:
        d = d.rename(columns={"niveau": "moy_7j_48h"})
    m = meteo.reindex(grille)
    for col in METEO:
        d[col] = m[col]
    for h in (24, 72):
        d[f"temp_moy_{h}h"] = m["temperature_c"].rolling(h, min_periods=int(h * 0.75)).mean()
    d = d.join(cal).join(evt.reindex(grille).fillna(0).astype("int8"))
    return d


def construire(donnees: dict, prevue: bool) -> dict:
    """Renvoie les tables (national, régional) avec météo mesurée partout (prevue=False)
    ou mesurée puis prévue à partir de 2022 (prevue=True)."""
    conso, obs, prev, pop = donnees["conso"], donnees["obs"], donnees["prev"], donnees["population"]
    heures = conso.index.get_level_values("heure_utc").unique().sort_values()
    grille = pd.date_range(heures.min(), heures.max(), freq="h", tz="UTC", name="heure_utc")
    cal = calendrier_horaire(donnees["cal"], grille)
    evt = donnees["evt"]

    large = conso["conso_mw"].unstack("code_region").reindex(grille)[REGIONS]
    annee = grille.tz_convert(TZ).year
    apprent = (annee >= ANNEES_TRAIN.start) & (annee <= ANNEE_ARRET)
    echelles = large[apprent].mean()

    # --- régional
    morceaux = []
    for r in REGIONS:
        m_obs = obs.xs(r, level="code_region")
        m_prev = prev.xs(r, level="code_region") if r in prev.index.get_level_values(1) else m_obs.iloc[:0]
        d = variables_serie(large[r] / echelles[r], _meteo_continue(m_obs, m_prev, prevue),
                            cal, evt, grille)
        d["region"] = r
        d["vacances_region"] = d[f"vacances_zone_{ZONES[r]}"]
        d["echelle"] = np.float32(echelles[r])
        morceaux.append(d)
    reg = pd.concat(morceaux)
    reg["region"] = pd.Categorical(reg["region"], categories=REGIONS)
    reg.index.name = "heure_utc"

    # --- national : cible = somme des 12 régions ; météo = moyenne pondérée par la population
    def france(m: pd.DataFrame) -> pd.DataFrame:
        sorties = {}
        for col in METEO:
            v = m[col].unstack("code_region").reindex(columns=REGIONS)
            w = v.notna().mul(pop.values, axis=1)
            sorties[col] = (v.fillna(0).mul(pop.values, axis=1).sum(axis=1)
                            / w.sum(axis=1).replace(0, np.nan))
            # une région sans valeur à cette heure : moyenne repondérée sur les autres, comme
            # la série FR de 04_meteo_meteofrance.py (Rouen n'a pas de rayonnement avant 2022)
        return pd.DataFrame(sorties).astype("float32")

    fr_obs, fr_prev = france(obs), france(prev)
    somme = large.sum(axis=1, min_count=len(REGIONS))
    echelle_fr = float(somme[apprent].mean())
    nat = variables_serie(somme / echelle_fr, _meteo_continue(fr_obs, fr_prev, prevue),
                          cal, evt, grille)
    nat["echelle"] = np.float32(echelle_fr)
    nat.index.name = "heure_utc"

    # Heures à ne pas noter : une région comblée par interpolation
    interp = conso["interpolee"].unstack("code_region").reindex(grille).fillna(False).astype(bool).any(axis=1)
    return dict(nat=nat, reg=reg, somme=somme, large=large, interpolee=interp, echelles=echelles,
                echelle_fr=echelle_fr, temp_prev_regions=prev["temperature_c"].unstack("code_region"))


def colonnes(table: pd.DataFrame, regional: bool) -> tuple[list[str], list[str]]:
    """National : les 3 zones de vacances. Régional : la région, les vacances de SA zone et
    le nombre de zones en vacances (pour savoir si tout le pays est en vacances)."""
    if regional:
        exclues = {CIBLE, "echelle", "vacances_zone_a", "vacances_zone_b", "vacances_zone_c"}
    else:
        exclues = {CIBLE, "echelle"}
    feats = [c for c in table.columns if c not in exclues]
    return feats, (["region"] if regional else [])


def annee_locale(index: pd.Index) -> np.ndarray:
    return pd.DatetimeIndex(index).tz_convert(TZ).year.to_numpy()


# ---------------------------------------------------------------- scores

def scores(reel: pd.Series, pred: pd.Series) -> dict:
    e = (pred - reel).astype("float64")
    return dict(mae_mw=float(e.abs().mean()), rmse_mw=float(np.sqrt((e ** 2).mean())),
                mape_pct=float((e.abs() / reel).mean() * 100), biais_mw=float(e.mean()),
                n_heures=int(len(e)))


# ---------------------------------------------------------------- déroulé commun

def lancer(nom: str, entrainer, rapide: bool = False) -> None:
    """entrainer(X_app, y_app, X_arret, y_arret, cat, refit_sur=(X, y)) -> objet avec .predict(X)
    et .n_arbres. Fait : national et régional, prédictions sur 2022-2024 avec météo mesurée
    et prévue, scores sur la somme des 12 régions aux mêmes heures."""
    debut = time.time()
    SORTIE.mkdir(parents=True, exist_ok=True)
    log(f"=== {nom} : national contre régional ===")
    donnees = lire_donnees()
    log("Variables (météo mesurée partout)")
    t_obs = construire(donnees, prevue=False)
    log("Variables (météo prévue à partir de 2022)")
    t_prev = construire(donnees, prevue=True)

    preds, infos = {}, {}
    for archi in ("national", "regional"):
        regional = archi == "regional"
        tab_o = t_obs["reg" if regional else "nat"]
        tab_p = t_prev["reg" if regional else "nat"]
        feats, cat = colonnes(tab_o, regional)
        an = annee_locale(tab_o.index)
        ok = tab_o[CIBLE].notna().to_numpy()
        app = ok & (an >= ANNEES_TRAIN.start) & (an < ANNEE_ARRET)
        arret = ok & (an == ANNEE_ARRET)
        tout = ok & (an >= ANNEES_TRAIN.start) & (an <= ANNEE_ARRET)
        if rapide:   # essai rapide : une heure sur 3 en apprentissage
            app &= (np.arange(len(app)) % 3 == 0)
            tout &= (np.arange(len(tout)) % 3 == 0)
        log(f"{archi} : {len(feats)} variables, apprentissage {app.sum()} lignes, "
            f"arrêt anticipé {arret.sum()}, réapprentissage {tout.sum()}")
        t0 = time.time()
        modele = entrainer(tab_o.loc[app, feats], tab_o.loc[app, CIBLE],
                           tab_o.loc[arret, feats], tab_o.loc[arret, CIBLE], cat,
                           refit_sur=None if rapide else (tab_o.loc[tout, feats], tab_o.loc[tout, CIBLE]))
        infos[archi] = dict(n_arbres=int(modele.n_arbres), duree_s=round(time.time() - t0),
                            variables=feats)
        log(f"{archi} : {modele.n_arbres} arbres, {time.time() - t0:.0f} s")

        # SHAP : poids moyen de chaque variable dans les prévisions de 2022-2024 (météo prévue),
        # sur 4 000 heures tirées au hasard (le calcul exact sur tout serait très long)
        an_p = annee_locale(tab_p.index)
        lignes = np.flatnonzero(np.isin(an_p, list(ANNEES_VALID)) & tab_p["temperature_c"].notna().to_numpy())
        sv = None
        if len(lignes) and hasattr(modele, "shap"):
            tirage = np.random.default_rng(0).choice(lignes, size=min(4000, len(lignes)), replace=False)
            Xs = tab_p.iloc[np.sort(tirage)][feats]
            try:
                sv = np.asarray(modele.shap(Xs), dtype="float64") * tab_p.iloc[np.sort(tirage)]["echelle"].to_numpy()[:, None]
            except Exception as e:   # LightGBM à arbres linéaires : SHAP pas disponible
                log(f"{archi} : SHAP impossible ({e})")
        if sv is not None:
            infos[archi]["shap_mw"] = {f: float(v) for f, v in zip(feats, np.abs(sv).mean(axis=0))}
            # sens : corrélation entre la valeur de la variable et son effet (+ : plus elle monte, plus la conso prévue monte)
            sens = {}
            for k, f in enumerate(feats):
                x = pd.to_numeric(Xs[f], errors="coerce") if f != "region" else None
                ok = x.notna().to_numpy() if x is not None else None
                sens[f] = float(np.corrcoef(x.to_numpy()[ok], sv[ok, k])[0, 1]) if x is not None and ok.sum() > 10 and np.std(sv[ok, k]) > 0 and np.std(x.to_numpy()[ok]) > 0 else None
            infos[archi]["shap_sens"] = sens
            log(f"{archi} : SHAP calculé sur {len(Xs)} heures")

        val = np.isin(an, list(ANNEES_VALID))
        for meteo, tab in (("mesuree", tab_o), ("prevue", tab_p)):
            facteur = tab.loc[val, "echelle"].to_numpy()
            if CIBLE_RELATIVE:
                facteur = facteur * tab.loc[val, "niveau"].to_numpy()
            p = pd.Series(modele.predict(tab.loc[val, feats]), index=tab.index[val]) * facteur
            # une heure sans météo prévue n'a pas de prédiction (pas de repli sur la mesurée)
            manque = tab.loc[val, "temperature_c"].isna().to_numpy()
            p[manque] = np.nan
            if regional:
                large = p.to_frame("p").assign(region=tab.loc[val, "region"].to_numpy()) \
                    .set_index("region", append=True)["p"].unstack("region")
                preds[f"regional_{meteo}_par_region"] = large
                p = large.sum(axis=1, min_count=len(REGIONS))
            preds[f"{archi}_{meteo}"] = p

    # --- mêmes heures pour tout le monde
    reel = t_obs["somme"]
    df = pd.DataFrame({"reel": reel}).join(pd.DataFrame(
        {k: v for k, v in preds.items() if not k.endswith("par_region")}), how="inner")
    df["naif_7j"] = t_obs["somme"].shift(168).reindex(df.index)
    df = df[np.isin(annee_locale(df.index), list(ANNEES_VALID))]
    df["interpolee"] = t_obs["interpolee"].reindex(df.index).to_numpy()
    tp = t_prev["temp_prev_regions"].reindex(df.index)
    df["ecart_temp_regions"] = (tp.max(axis=1) - tp.min(axis=1)).astype("float32")
    df["temp_fr_prevue"] = t_prev["nat"]["temperature_c"].reindex(df.index)
    df.to_parquet(SORTIE / f"{nom}_predictions.parquet")
    par_r = preds["regional_prevue_par_region"].reindex(df.index)
    par_r.columns = par_r.columns.astype(str)
    par_r.to_parquet(SORTIE / f"{nom}_predictions_par_region.parquet")

    commun = df.drop(columns=["ecart_temp_regions", "temp_fr_prevue"]).notna().all(axis=1) \
        & ~df["interpolee"]
    d = df[commun]
    res = {k: scores(d["reel"], d[k]) for k in
           ("national_prevue", "regional_prevue", "national_mesuree", "regional_mesuree", "naif_7j")}

    # par région (modèle régional, météo prévue) : utile pour voir où ça marche
    par_region = {}
    reel_r = t_obs["large"]
    pr = preds["regional_prevue_par_region"].reindex(d.index)
    pr.columns = pr.columns.astype(str)
    for r in REGIONS:
        par_region[r] = scores(reel_r[r].reindex(d.index), pr[r])

    resume = dict(modele=nom, rapide=rapide, cible="relative" if CIBLE_RELATIVE else "brute", heures_notees=int(commun.sum()),
                  heures_validation=int(len(df)),
                  part_meteo_prevue_dispo=float(df["regional_prevue"].notna().mean()),
                  scores=res, par_region=par_region, entrainement=infos,
                  duree_totale_s=round(time.time() - debut))
    (SORTIE / f"{nom}_scores.json").write_text(json.dumps(resume, indent=2, ensure_ascii=False))

    log(f"Validation 2022-2024 : {commun.sum()} heures notées "
        f"(météo prévue disponible sur {resume['part_meteo_prevue_dispo'] * 100:.0f} % des heures)")
    print(f"\n{'':28s} {'MAE MW':>8s} {'RMSE MW':>8s} {'MAPE %':>7s} {'biais MW':>9s}")
    for k, v in res.items():
        print(f"{k:28s} {v['mae_mw']:8.0f} {v['rmse_mw']:8.0f} {v['mape_pct']:7.2f} {v['biais_mw']:9.0f}")
    g = 1 - res["regional_prevue"]["mae_mw"] / res["national_prevue"]["mae_mw"]
    print(f"\nGain du régional sur le national (météo prévue, MAE) : {g * 100:+.1f} %")
    log(f"Fini en {time.time() - debut:.0f} s -> {SORTIE.relative_to(RACINE)}/{nom}_*")
