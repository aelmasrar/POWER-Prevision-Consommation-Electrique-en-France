"""g10 : SHAP contre importance « native » de CatBoost (diapos SHAP).

Modèle : CatBoost v1 « v0 + tous » (mêmes variables et réglages que
code/modeles/catboost_v1_tempo_evenements.py), arrêt anticipé sur 2024.

Calcule :
  - l'importance native de CatBoost (PredictionValuesChange, celle que donne
    model.get_feature_importance() par défaut) ;
  - les valeurs SHAP de chaque heure de 2024 (validation) ;
  - pour séparer l'effet « méthode » de l'effet « données », la moyenne de |SHAP|
    sur les heures 2012-2023 (entraînement) aussi.

Figures (POWER/code/graphiques/figures/) :
  g10a_shap_une_heure_2024.png        : une heure de 2024 décomposée (cascade)
  g10b_importance_native_vs_shap.png  : classement natif (train) contre SHAP (2024)

Usage : ouvrir dans Spyder, F5 (depuis POWER). Le premier lancement entraîne le
modèle (environ 10-15 min) et garde les résultats dans
POWER/code/modeles/resultats/shap/ ; les suivants ne font que tracer.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, PercentFormatter

import outils_graphiques as og                         # style + chemins (ajoute modeles/ au path)

DOSSIER = og.RESULTATS / "shap"
HEURE_EXEMPLE = "2024-01-10 19:00"                      # heure de Paris (vague de froid, pointe du soir)
NB_VARIABLES = 12

NOMS_LISIBLES = {
    "heure": "heure de la journée", "jour_semaine": "jour de la semaine",
    "jour_annee": "jour de l'année", "mois": "mois", "saison": "saison",
    "est_jour_ouvre": "jour ouvré", "est_weekend": "week-end", "est_ferie": "jour férié",
    "nb_zones_vacances": "nb de zones en vacances", "saison_chauffage": "saison de chauffage",
    "temperature_c": "température", "temp_moy_24h": "température moy. 24 h",
    "temp_moy_72h": "température moy. 72 h", "humidite_pct": "humidité", "vent_ms": "vent",
    "rayonnement_wm2": "rayonnement", "ensoleillement_min": "ensoleillement",
    "precipitation_mm": "pluie",
    "conso_lag_48h": "conso il y a 48 h", "conso_lag_168h": "conso il y a 7 j",
    "conso_lag_336h": "conso il y a 14 j", "conso_moy24_lag48h": "conso moy. 24 h (J-2)",
    "evt_energie": "crise énergie (après 2022)", "evt_geopolitique": "guerre Ukraine (après 2022)",
    "evt_sanitaire": "Covid", "tempo_rouge": "jour Tempo rouge", "tempo_blanc": "jour Tempo blanc",
}


def fr(x: float, d: int = 1) -> str:
    """52.3 -> '52,3' (virgule décimale)."""
    return f"{x:.{d}f}".replace(".", ",").replace("-", "\u2212")


def lisible(v: str) -> str:
    return NOMS_LISIBLES.get(v, v)


# ============================================================ calcul (une fois)
def calculer() -> None:
    from catboost import CatBoostRegressor
    from catboost_v1_tempo_evenements import ESSAIS, PARAMS, pool
    from commun import CIBLE, ajouter_features_v0, charger_base, decouper

    features = ESSAIS["v0 + tous"]
    parties = decouper(ajouter_features_v0(charger_base()))
    train, valid = pool(parties["train"], features), pool(parties["valid"], features)

    m = CatBoostRegressor(**PARAMS)
    m.fit(train, eval_set=valid, use_best_model=True)
    print(f"Meilleure itération : {m.get_best_iteration()}")

    # 1) Importance native : PredictionValuesChange (défaut de CatBoost),
    #    calculée à partir des feuilles apprises sur l'entraînement.
    native = pd.Series(m.get_feature_importance(), index=features)

    # 2) SHAP sur chaque heure de 2024 : une colonne par variable + la valeur de base.
    s = m.get_feature_importance(valid, type="ShapValues")
    shap24 = pd.DataFrame(s[:, :-1], columns=features, index=parties["valid"].index)
    shap24["base"] = s[:, -1]
    shap24["prevu_mw"] = m.predict(valid)
    shap24["reel_mw"] = parties["valid"][CIBLE].values

    # 3) SHAP sur l'entraînement (pour séparer méthode et données).
    s_tr = m.get_feature_importance(train, type="ShapValues")[:, :-1]
    shap_train = pd.Series(np.abs(s_tr).mean(axis=0), index=features)

    # Valeurs des variables de l'heure d'exemple (pour l'oral).
    x24 = parties["valid"][features].copy()

    DOSSIER.mkdir(parents=True, exist_ok=True)
    shap24.to_parquet(DOSSIER / "catboost_shap_2024.parquet")
    x24.to_parquet(DOSSIER / "catboost_variables_2024.parquet")
    pd.DataFrame({"native_train": native,
                  "shap_train": shap_train,
                  "shap_2024": shap24[features].abs().mean()}
                 ).rename_axis("variable").to_csv(DOSSIER / "importances_comparees.csv")
    print(f"Résultats écrits dans {DOSSIER}")


def lire():
    if not (DOSSIER / "importances_comparees.csv").exists():
        calculer()
    imp = pd.read_csv(DOSSIER / "importances_comparees.csv", index_col="variable")
    shap24 = pd.read_parquet(DOSSIER / "catboost_shap_2024.parquet")
    x24 = pd.read_parquet(DOSSIER / "catboost_variables_2024.parquet")
    for d in (shap24, x24):
        d.index = pd.to_datetime(d.index, utc=True)
    return imp, shap24, x24


# ============================================================ figure a : une heure
def cascade(shap24: pd.DataFrame, x24: pd.DataFrame, nb: int = 7):
    t = pd.Timestamp(HEURE_EXEMPLE, tz="Europe/Paris").tz_convert("UTC")
    ligne = shap24.loc[t]
    features = list(x24.columns)
    contrib = ligne[features].astype(float)
    base = float(ligne["base"])
    prevu, reel = float(ligne["prevu_mw"]), float(ligne["reel_mw"])

    haut = contrib.reindex(contrib.abs().sort_values(ascending=False).index)[:nb]
    autres = contrib.sum() - haut.sum()
    etapes = [(lisible(v), float(c)) for v, c in haut.items()] + \
             [(f"{len(features) - nb} autres variables", float(autres))]

    fig, ax = plt.subplots(figsize=(12, 6.75))
    noms = ["moyenne du modèle"] + [e[0] for e in etapes] + ["prévision"]
    y = np.arange(len(noms))[::-1]
    gw = 1000
    ax.barh(y[0], base / gw, color=og.GRIS)
    ax.text(base / gw + 0.4, y[0], f"{fr(base / gw)} GW", va="center", fontsize=12, color=og.ENCRE_2)
    cumul = base
    for yi, (nom, c) in zip(y[1:-1], etapes):
        coul = "#c0392b" if c > 0 else og.CATBOOST
        ax.barh(yi, c / gw, left=cumul / gw, color=coul)
        signe = "+" if c > 0 else "−"
        bout = (cumul + max(c, 0)) / gw
        ax.text(bout + 0.4, yi, f"{signe}{fr(abs(c) / gw)} GW", va="center", fontsize=12,
                color=og.ENCRE_2)
        ax.plot([(cumul + c) / gw] * 2, [yi - 0.4, yi - 0.6], color=og.GRIS, lw=1)
        cumul += c
    ax.barh(y[-1], prevu / gw, color=og.ENCRE)
    ax.text(prevu / gw + 0.4, y[-1], f"{fr(prevu / gw)} GW  (réel : {fr(reel / gw)} GW)",
            va="center", fontsize=12, color=og.ENCRE)
    ax.set_yticks(y, noms, fontsize=13)
    ax.set_xlim(0, max(prevu, base, cumul) / gw * 1.18)
    ax.set_xlabel("Consommation (GW)")
    ax.grid(axis="y", visible=False)
    jour = t.tz_convert("Europe/Paris")
    ax.set_title(f"Pourquoi {prevu / gw:.0f} GW le mercredi {jour.day} janvier 2024 à {jour.hour} h ?")
    x = x24.loc[t]
    og.source(fig, f"CatBoost v1, valeurs SHAP. Ce jour-là : {fr(x['temperature_c'])} °C, "
                   f"moyenne 24 h {fr(x['temp_moy_24h'])} °C. Rouge : fait monter la prévision, "
                   "bleu : la fait baisser.")
    return fig, {"base": base, "prevu": prevu, "reel": reel, "etapes": etapes,
                 "temp": float(x["temperature_c"])}


# ============================================================ figure b : classements
def comparaison(imp: pd.DataFrame, nb: int = NB_VARIABLES):
    pct = imp / imp.sum() * 100
    ordre = pct["shap_2024"].sort_values(ascending=False).index
    top = list(dict.fromkeys(list(ordre[:nb]) +
                             list(pct["native_train"].sort_values(ascending=False).index[:nb])))
    top = sorted(top, key=lambda v: pct.loc[v, "shap_2024"])[-nb - 2:]
    p = pct.loc[top]

    rang_n = pct["native_train"].rank(ascending=False).astype(int)
    rang_s = pct["shap_2024"].rank(ascending=False).astype(int)

    fig, ax = plt.subplots(figsize=(12, 7.5))
    y = np.arange(len(p))
    h = 0.38
    ax.barh(y + h / 2, p["native_train"], height=h, color="#b8b6b0",
            label="Importance native CatBoost (apprise sur 2012-2023)")
    ax.barh(y - h / 2, p["shap_2024"], height=h, color=og.CATBOOST,
            label="SHAP : part moyenne dans les prévisions 2024")
    ax.set_yticks(y, [f"{lisible(v)}  ({rang_n[v]}ᵉ → {rang_s[v]}ᵉ)" for v in p.index],
                  fontsize=12)
    for yi, v in zip(y, p.index):
        ax.text(p.loc[v, "native_train"] + 0.3, yi + h / 2, fr(p.loc[v, 'native_train']),
                va="center", fontsize=10, color=og.ENCRE_2)
        ax.text(p.loc[v, "shap_2024"] + 0.3, yi - h / 2, fr(p.loc[v, 'shap_2024']),
                va="center", fontsize=10, color=og.CATBOOST)
    ax.xaxis.set_major_locator(MultipleLocator(5))
    ax.xaxis.set_major_formatter(PercentFormatter(decimals=0))
    ax.set_xlabel("Part de l'importance totale")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right")
    ax.set_title("Deux classements différents pour le même modèle")
    og.source(fig, "Entre parenthèses : rang natif → rang SHAP (sur 37 variables).")
    return fig, pct


if __name__ == "__main__":
    imp, shap24, x24 = lire()
    fig, info = cascade(shap24, x24)
    og.enregistrer(fig, "g10a_shap_une_heure_2024")
    fig, pct = comparaison(imp)
    og.enregistrer(fig, "g10b_importance_native_vs_shap")

    print(f"\nHeure d'exemple {HEURE_EXEMPLE} : base {info['base']:.0f} MW, "
          f"prévu {info['prevu']:.0f}, réel {info['reel']:.0f}, {info['temp']:.1f} °C")
    for nom, c in info["etapes"]:
        print(f"  {nom:32s} {c:+8.0f} MW")
    print("\nParts (%) : native train | SHAP train | SHAP 2024")
    print(pct.sort_values("shap_2024", ascending=False).round(1).to_string())
