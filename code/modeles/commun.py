"""Fonctions communes aux trois modèles (CatBoost, LightGBM, XGBoost).

Objectif : que les trois modèles soient comparés sur EXACTEMENT les mêmes
heures, le même découpage et les mêmes métriques. Chacun importe ce fichier :

    from commun import charger_base, ajouter_features_v0, decouper, evaluer

Données : la vue v_base_modele de Neon (une ligne par heure UTC, France).
La première lecture interroge Neon (DATABASE_URL ou POWER/.env, comme
l'étape 3) puis garde une copie dans POWER/donnees/base/v_base_modele.parquet ;
les lectures suivantes utilisent cette copie (passer rafraichir=True pour
relire Neon après un chargement de nouvelles données).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RACINE = Path(__file__).resolve().parents[2]          # dossier POWER
CACHE = RACINE / "donnees" / "base" / "v_base_modele.parquet"

CIBLE = "conso_mw"
REFERENCE_RTE = "prevision_j1_mw"                     # prévision RTE de la veille

# Découpage chronologique fixé par le groupe.
ANNEES = {"train": (2012, 2023), "valid": (2024, 2024), "test": (2025, 2025)}

# ---------------------------------------------------------------- test final
# INTERRUPTEUR UNIQUE du test final. Tant qu'il vaut False, aucun script ne voit
# 2025 : charger_base() coupe la base au 31/12/2024 (heure UTC), decouper() ne
# renvoie pas de partie « test » et les scripts qui ne servaient qu'à noter 2025
# s'arrêtent avec un message. Tous les choix (variables, réglages, modèle) se
# font sur la validation 3 ans (2022, 2023, 2024).
# Passer à True UNE SEULE FOIS, en janvier, quand le modèle final est figé.
TEST_FINAL = False
DERNIERE_ANNEE_VISIBLE = 2024


def bloquer_sans_test_final(nom_script: str) -> None:
    """Arrête un script qui ne sert qu'à noter 2025, tant que TEST_FINAL vaut False."""
    if not TEST_FINAL:
        raise SystemExit(
            f"{nom_script} : ce script note l'année 2025 (test final). Bloqué tant que "
            "TEST_FINAL = False dans code/modeles/commun.py. Pour comparer des essais, "
            "utiliser la validation 3 ans (catboost_v6_ponts_validation_3ans.py).")


# ---------------------------------------------------------------- lecture
def adresse_base() -> str:
    if os.environ.get("DATABASE_URL"):
        return os.environ["DATABASE_URL"]
    env = RACINE / ".env"
    if env.exists():
        for ligne in env.read_text(encoding="utf-8").splitlines():
            if ligne.strip().startswith("DATABASE_URL="):
                return ligne.split("=", 1)[1].strip().strip('"')
    sys.exit("DATABASE_URL introuvable : créer POWER/.env avec DATABASE_URL=postgresql://...")


def charger_base(rafraichir: bool = False, voir_2025: bool = False) -> pd.DataFrame:
    """Renvoie la vue v_base_modele, indexée par heure_utc, triée, sans trou d'index.

    Sans TEST_FINAL, la base s'arrête au 31/12/2024 (le cache garde tout).
    voir_2025=True : réservé aux figures qui DÉCRIVENT les données (g01 à g04),
    jamais à un modèle ni à un score."""
    if CACHE.exists() and not rafraichir:
        df = pd.read_parquet(CACHE)
    else:
        import psycopg                                 # seulement si on lit Neon
        with psycopg.connect(adresse_base()) as conn:
            df = pd.read_sql("SELECT * FROM v_base_modele WHERE code_region = 'FR' "
                             "ORDER BY heure_utc", conn)
        df["heure_utc"] = pd.to_datetime(df["heure_utc"], utc=True)
        df = df.set_index("heure_utc")
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(CACHE)
    df.index = pd.to_datetime(df.index, utc=True)
    df = df.sort_index()
    if not (TEST_FINAL or voir_2025):
        df = df[df.index.year <= DERNIERE_ANNEE_VISIBLE]

    # Les lags se font par décalage de lignes : il faut une heure par ligne, sans trou.
    attendu = pd.date_range(df.index[0], df.index[-1], freq="h", tz="UTC")
    if len(attendu) != len(df) or not df.index.equals(attendu):
        raise SystemExit(f"Index horaire incomplet : {len(df)} lignes pour {len(attendu)} heures")
    return df


# ---------------------------------------------------------------- features
def ajouter_features_v0(df: pd.DataFrame) -> pd.DataFrame:
    """Features PROVISOIRES calculées ici en attendant celles d'Amine et Hugo.

    Règle anti-fuite : on prévoit la veille pour le lendemain, donc aucune
    conso plus récente que 48 h n'est utilisée.
    """
    df = df.copy()
    loc = pd.to_datetime(df["heure_locale"])
    df["heure"] = loc.dt.hour
    df["jour_annee"] = loc.dt.dayofyear
    df["annee"] = df.index.year                         # utilisé pour le découpage seulement

    c = df[CIBLE]
    df["conso_lag_48h"] = c.shift(48)
    df["conso_lag_168h"] = c.shift(168)                 # même heure, 7 jours avant
    df["conso_lag_336h"] = c.shift(336)                 # même heure, 14 jours avant
    # Moyenne des 24 h qui se terminent 48 h avant (niveau récent de la conso).
    df["conso_moy24_lag48h"] = c.shift(48).rolling(24, min_periods=20).mean()

    # Inertie thermique des bâtiments : température lissée sur le passé.
    t = df["temperature_c"]
    df["temp_moy_24h"] = t.rolling(24, min_periods=20).mean()
    df["temp_moy_72h"] = t.rolling(72, min_periods=60).mean()
    return df


FEATURES_V0 = [
    # calendrier
    "heure", "jour_semaine", "mois", "jour_annee", "saison",
    "est_weekend", "est_ferie", "est_jour_ouvre",
    "vacances_zone_a", "vacances_zone_b", "vacances_zone_c", "nb_zones_vacances",
    "periode_noel", "fin_annee", "saison_chauffage",
    # météo mesurée (France)
    "temperature_c", "humidite_pct", "vent_ms", "rayonnement_wm2",
    "ensoleillement_min", "precipitation_mm", "temp_moy_24h", "temp_moy_72h",
    # passé de la conso
    "conso_lag_48h", "conso_lag_168h", "conso_lag_336h", "conso_moy24_lag48h",
]
CATEGORIELLES_V0 = ["saison"]


# ---------------------------------------------------------------- découpage
def decouper(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Train 2012-2023 / valid 2024 / test 2025, en retirant les heures sans conso
    (les 14 heures vides des changements d'heure d'octobre).
    Pas de partie « test » tant que TEST_FINAL vaut False."""
    df = df[df[CIBLE].notna()]
    annee = df.index.year
    return {nom: df[(annee >= a) & (annee <= b)] for nom, (a, b) in ANNEES.items()
            if nom != "test" or TEST_FINAL}


# ---------------------------------------------------------------- évaluation
def metriques(reel, prevu) -> dict[str, float]:
    reel = np.asarray(reel, dtype=float)
    prevu = np.asarray(prevu, dtype=float)
    ok = ~(np.isnan(reel) | np.isnan(prevu))
    r, p = reel[ok], prevu[ok]
    return {
        "MAPE_%": float(np.mean(np.abs((r - p) / r)) * 100),
        "RMSE_MW": float(np.sqrt(np.mean((r - p) ** 2))),
        "MAE_MW": float(np.mean(np.abs(r - p))),
        "n_heures": int(ok.sum()),
    }


def evaluer(nom_modele: str, parties: dict[str, pd.DataFrame],
            predictions: dict[str, np.ndarray]) -> pd.DataFrame:
    """Tableau des scores du modèle et de la prévision RTE J-1 sur les mêmes heures."""
    lignes = []
    for partie, prevu in predictions.items():
        d = parties[partie]
        lignes.append({"modele": nom_modele, "partie": partie,
                       **metriques(d[CIBLE], prevu)})
        lignes.append({"modele": "RTE J-1", "partie": partie,
                       **metriques(d[CIBLE], d[REFERENCE_RTE])})
    return pd.DataFrame(lignes)
