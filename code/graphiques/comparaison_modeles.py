"""Figures et métriques COMMUNES pour comparer XGBoost, LightGBM et CatBoost.

Règles fixées par le groupe :
  - tout est calculé sur la validation 2024 (2025 n'est pas touché) ;
  - uniquement sur les heures où la conso réelle, la prévision RTE de la veille
    ET la prévision du modèle existent toutes (en 2024 : 8 783 heures, une
    heure n'a pas de prévision RTE) ;
  - mêmes 6 figures, mêmes 5 métriques, mêmes couleurs pour tout le monde.

--------------------------------------------------------------------------
1) Chacun exporte 3 fichiers depuis son script d'entraînement
--------------------------------------------------------------------------
Le plus simple est d'appeler la fonction exporter() de ce fichier à la fin de
son script (exemple complet : code/modeles/catboost_v1_export_comparaison.py) :

    import sys; sys.path.insert(0, "code/graphiques")
    from comparaison_modeles import exporter, importance_shap
    exporter("lightgbm",                     # "xgboost", "lightgbm" ou "catboost"
             heure_utc=valid.index,          # heures 2024 (UTC)
             reel=valid["conso_mw"], rte=valid["prevision_j1_mw"],
             prevu=modele.predict(X_valid),  # MW
             importance=importance_shap(modele, X_valid),
             historique=historique,          # DataFrame rmse_train, rmse_valid (1 ligne / arbre)
             meilleure_iteration=...)        # nb d'arbres retenus (arrêt anticipé), sinon None

Fichiers écrits dans POWER/code/modeles/resultats/comparaison/ :
  <modele>_predictions_2024.parquet : heure_utc (UTC), reel_mw, rte_j1_mw, prevu_mw,
                                      source_meteo (TIGGE / Open-Meteo / mesuree)
  <modele>_importance.csv           : variable, importance  (moyenne de |SHAP| sur 2024)
  <modele>_apprentissage.csv        : arbre, rmse_train, rmse_valid, retenu (1 = arbre retenu)

Historique d'apprentissage :
  - XGBoost  : XGBRegressor(eval_metric="rmse"), fit(..., eval_set=[(X_train, y_train), (X_valid, y_valid)]),
               puis h = modele.evals_result() -> h["validation_0"]["rmse"], h["validation_1"]["rmse"]
  - LightGBM : fit(..., eval_set=[(X_train, y_train), (X_valid, y_valid)], eval_metric="rmse"),
               puis h = modele.evals_result_ -> h["training"]["rmse"], h["valid_1"]["rmse"]
  - CatBoost : modele.get_evals_result() -> ["learn"]["RMSE"], ["validation"]["RMSE"]

Importance : l'importance « native » (gain, split, PredictionValuesChange...) n'a
pas la même définition d'une librairie à l'autre, donc on ne peut pas comparer
les pourcentages. On utilise la même méthode pour les trois : la moyenne de la
valeur absolue des SHAP sur les heures de 2024 (importance_shap ci-dessous).

--------------------------------------------------------------------------
2) Puis on trace (Spyder : ouvrir ce fichier, régler MODELE, F5)
--------------------------------------------------------------------------
Figures dans POWER/code/graphiques/figures/comparaison/<modele>_c1 ... c6.png
Métriques dans POWER/code/modeles/resultats/comparaison/<modele>_metriques_2024.csv
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter, PercentFormatter

import outils_graphiques as og

# ===================================================================== réglage
MODELE = "catboost"          # "xgboost", "lightgbm" ou "catboost"
# =============================================================================

DOSSIER = og.RESULTATS / "comparaison"
FIGURES = og.FIGURES / "comparaison"

NOMS = {"xgboost": "XGBoost", "lightgbm": "LightGBM", "catboost": "CatBoost"}
# Une couleur fixe par modèle, la même dans les trois présentations.
COULEURS = {"catboost": og.CATBOOST, "lightgbm": "#c2417a", "xgboost": "#7a5a2e"}

# Familles de variables (figure 4), mêmes couleurs pour tout le monde.
GROUPES = {
    "Passé de la conso": "#6a4fc9",
    "Météo": og.TROISIEME,
    "Calendrier": "#e0a72e",
    "Tempo et événements": og.GRIS,
}
# Si une de vos variables tombe dans la mauvaise famille, la forcer ici :
GROUPES_FORCES: dict[str, str] = {}

SEMAINES = {"Hiver": "2024-01-08", "Été": "2024-07-08"}   # du 8 au 15 inclus (heure de Paris)


# ============================================================ export (modèles)
def importance_shap(modele, X) -> pd.Series:
    """Moyenne de |SHAP| par variable sur X (marche pour XGBoost, LightGBM, CatBoost).
    Nécessite le paquet shap (pip install shap)."""
    import shap
    valeurs = shap.TreeExplainer(modele).shap_values(X)
    return pd.Series(np.abs(valeurs).mean(axis=0), index=list(X.columns))


def exporter(modele: str, heure_utc, reel, rte, prevu, importance: pd.Series,
             historique: pd.DataFrame, meilleure_iteration: int | None = None,
             source_meteo=None) -> None:
    """Écrit les 3 fichiers du format commun pour `modele`.
    source_meteo : pour chaque heure, "TIGGE", "Open-Meteo" ou "mesuree"
    (consignes du 25/12/2026). Les heures "mesuree" ne sont pas notées."""
    if modele not in NOMS:
        raise ValueError(f"modele doit être parmi {list(NOMS)}")
    DOSSIER.mkdir(parents=True, exist_ok=True)

    idx = pd.DatetimeIndex(heure_utc)
    idx = idx.tz_localize("UTC") if idx.tz is None else idx.tz_convert("UTC")
    p = pd.DataFrame({"reel_mw": np.asarray(reel, float), "rte_j1_mw": np.asarray(rte, float),
                      "prevu_mw": np.asarray(prevu, float)}, index=idx.rename("heure_utc"))
    if source_meteo is not None:
        p["source_meteo"] = np.asarray(source_meteo, object)
    p = p[p.index.year == 2024]
    p.to_parquet(DOSSIER / f"{modele}_predictions_2024.parquet")

    imp = importance.rename("importance").rename_axis("variable").reset_index()
    imp.to_csv(DOSSIER / f"{modele}_importance.csv", index=False)

    h = historique[["rmse_train", "rmse_valid"]].reset_index(drop=True).copy()
    h.insert(0, "arbre", np.arange(1, len(h) + 1))
    h["retenu"] = 0
    if meilleure_iteration is not None:          # numérotation à partir de 0 chez les 3 libs
        h.loc[h["arbre"] == meilleure_iteration + 1, "retenu"] = 1
    h.to_csv(DOSSIER / f"{modele}_apprentissage.csv", index=False)
    print(f"Fichiers de comparaison écrits dans {DOSSIER} ({len(p)} heures 2024)")


# ================================================================= lecture
def lire(modele: str):
    p = pd.read_parquet(DOSSIER / f"{modele}_predictions_2024.parquet")
    if "heure_utc" in p.columns:
        p = p.set_index("heure_utc")
    p.index = pd.to_datetime(p.index, utc=True)
    p = p[p.index.year == 2024]
    n0 = len(p)
    p = p.dropna(subset=["reel_mw", "rte_j1_mw", "prevu_mw"])     # heures communes
    if "source_meteo" in p.columns:                               # jamais noter la mesurée
        p = p[p["source_meteo"].isin(["TIGGE", "Open-Meteo"])]
    p["heure_paris"] = p.index.tz_convert("Europe/Paris")
    imp = pd.read_csv(DOSSIER / f"{modele}_importance.csv")
    hist = pd.read_csv(DOSSIER / f"{modele}_apprentissage.csv")
    print(f"{NOMS[modele]} : {len(p)} heures communes sur {n0} en 2024 "
          f"(attendu 8 783 pour tout le monde)")
    return p, imp, hist


def groupe(variable: str) -> str:
    if variable in GROUPES_FORCES:
        return GROUPES_FORCES[variable]
    v = variable.lower()
    if v.startswith(("tempo", "evt_", "en_confinement")):
        return "Tempo et événements"
    if any(m in v for m in ("temp", "humid", "vent", "wind", "rayon", "solei", "precip",
                            "nebul", "meteo", "dju", "chauff_deg")):
        return "Météo"
    if v.startswith("conso") or "lag" in v or "conso" in v:
        return "Passé de la conso"
    return "Calendrier"


# ================================================================ métriques
def metriques(reel, prevu) -> dict[str, float]:
    r, p = np.asarray(reel, float), np.asarray(prevu, float)
    e = r - p                     # convention d'équipe : réel − prévu, > 0 : sous-estime
    return {
        "MAE_MW": float(np.mean(np.abs(e))),
        "RMSE_MW": float(np.sqrt(np.mean(e ** 2))),
        "MAPE_%": float(np.mean(np.abs(e) / r) * 100),
        "R2": float(1 - np.sum(e ** 2) / np.sum((r - r.mean()) ** 2)),
        "biais_GW": float(np.mean(e) / 1000),
        "n_heures": int(len(r)),
    }


def virgule(x: float, d: int = 1) -> str:
    return f"{x:.{d}f}".replace(".", ",")


def mape_par(p: pd.DataFrame, cle) -> pd.DataFrame:
    err = pd.DataFrame({"modele": (p["prevu_mw"] - p["reel_mw"]).abs() / p["reel_mw"] * 100,
                        "rte": (p["rte_j1_mw"] - p["reel_mw"]).abs() / p["reel_mw"] * 100})
    return err.groupby(cle).mean()


NOTE = ("Validation 2024, {n} heures communes (réel, RTE et modèle disponibles). "
        "Météo mesurée : avantage pour le modèle face à RTE, qui utilise une météo prévue.")


# ================================================================== figures
def c1_semaines(p, nom, coul):
    fig, axes = plt.subplots(2, 1, figsize=(12, 9))
    s = p.set_index("heure_paris")
    for ax, (saison, debut) in zip(axes, SEMAINES.items()):
        d0 = pd.Timestamp(debut, tz="Europe/Paris")
        w = s[(s.index >= d0) & (s.index < d0 + pd.Timedelta(days=8))]
        m_mod = metriques(w["reel_mw"], w["prevu_mw"])["MAPE_%"]
        m_rte = metriques(w["reel_mw"], w["rte_j1_mw"])["MAPE_%"]
        ax.plot(w.index, w["reel_mw"], color=og.REEL, linewidth=3, label="Réel")
        ax.plot(w.index, w["prevu_mw"], color=coul, label=f"{nom} (MAPE {virgule(m_mod, 2)} %)")
        ax.plot(w.index, w["rte_j1_mw"], color=og.RTE, linestyle="--",
                label=f"RTE veille (MAPE {virgule(m_rte, 2)} %)")
        ax.xaxis.set_major_locator(mdates.DayLocator(tz=w.index.tz))
        ax.xaxis.set_major_formatter(FuncFormatter(
            lambda x, _: (lambda d: f"{og.JOURS[d.weekday()]} {d:%d/%m}")(
                mdates.num2date(x, tz=w.index.tz))))
        ax.yaxis.set_major_formatter(FuncFormatter(og.mw))
        ax.set_title(f"{saison} : du {d0:%d/%m} au {(d0 + pd.Timedelta(days=7)):%d/%m/%Y}",
                     fontsize=15)
        ax.legend(loc="upper left", ncol=3, fontsize=11, bbox_to_anchor=(0, 1.0))
        ax.set_ylim(top=ax.get_ylim()[1] * 1.08)
    fig.suptitle(f"{nom} : réel et prévisions sur deux semaines de 2024",
                 x=0.01, ha="left", fontsize=18, fontweight="bold")
    fig.tight_layout()
    og.source(fig, NOTE.format(n=og.nb(len(p))))
    return fig


def _barres(ax, t, etiquettes, nom, coul):
    x = np.arange(len(t))
    ax.bar(x - 0.2, t["modele"], 0.4, color=coul, label=nom)
    ax.bar(x + 0.2, t["rte"], 0.4, color=og.RTE, label="RTE veille")
    ax.set_xticks(x, etiquettes)
    ax.yaxis.set_major_formatter(PercentFormatter(decimals=1))
    ax.set_ylabel("MAPE (erreur moyenne en %)")
    ax.legend(loc="upper right")


def c2_mois(p, nom, coul):
    t = mape_par(p, p["heure_paris"].dt.month)
    fig, ax = plt.subplots()
    _barres(ax, t, [og.MOIS[m - 1] for m in t.index], nom, coul)
    ax.set_title(f"{nom} : erreur moyenne par mois, face à RTE")
    og.source(fig, NOTE.format(n=og.nb(len(p))))
    return fig


def c3_heure(p, nom, coul):
    t = mape_par(p, p["heure_paris"].dt.hour)
    fig, ax = plt.subplots()
    _barres(ax, t, [f"{h}h" for h in t.index], nom, coul)
    ax.tick_params(axis="x", labelsize=11)
    ax.set_xlabel("Heure de Paris")
    ax.set_title(f"{nom} : erreur moyenne selon l'heure de la journée")
    og.source(fig, NOTE.format(n=og.nb(len(p))))
    return fig


def c4_importance(imp, nom, nb_max=15):
    imp = imp.copy()
    imp["pct"] = imp["importance"] / imp["importance"].sum() * 100
    imp["groupe"] = imp["variable"].map(groupe)
    totaux = imp.groupby("groupe")["pct"].sum()
    imp = imp.sort_values("pct", ascending=False)
    haut = imp.head(nb_max).iloc[::-1]
    reste = imp["pct"].iloc[nb_max:].sum()

    fig, ax = plt.subplots(figsize=(12, 7.5))
    y = np.arange(len(haut))
    ax.barh(y, haut["pct"], color=haut["groupe"].map(GROUPES))
    ax.set_yticks(y, haut["variable"], fontsize=12)
    for yi, v in zip(y, haut["pct"]):
        ax.text(v + 0.3, yi, f"{virgule(v)} %", va="center", fontsize=11, color=og.ENCRE_2)
    ax.xaxis.set_major_formatter(PercentFormatter(decimals=0))
    ax.set_xlabel("Part de l'importance totale (moyenne de |SHAP| sur 2024)")
    ax.grid(axis="y", visible=False)
    poignees = [plt.Rectangle((0, 0), 1, 1, color=c) for g, c in GROUPES.items() if g in totaux]
    libelles = [f"{g} : {virgule(totaux[g], 0)} %" for g in GROUPES if g in totaux]
    ax.legend(poignees, libelles, loc="lower right", title="Total par famille")
    ax.set_title(f"{nom} : sur quoi le modèle s'appuie ({nb_max} premières variables)")
    og.source(fig, f"Les {len(imp) - len(haut)} autres variables pèsent {virgule(reste)} % au total. "
                   "Même méthode (SHAP) pour les trois modèles : pourcentages comparables.")
    return fig, totaux


def c5_apprentissage(hist, nom, coul):
    fig, ax = plt.subplots()
    ax.plot(hist["arbre"], hist["rmse_train"], color=coul, linestyle="--",
            label="Entraînement 2012-2023")
    ax.plot(hist["arbre"], hist["rmse_valid"], color=coul, label="Validation 2024")
    # Axe vertical : on coupe le tout début (erreur énorme au 1er arbre).
    ax.set_ylim(0, hist["rmse_valid"].iloc[min(50, len(hist) - 1)] * 1.6)
    ret = hist[hist["retenu"] == 1]
    if len(ret):
        a = int(ret["arbre"].iloc[0])
        ax.axvline(a, color=og.GRIS, linestyle=":", linewidth=1.5)
        ax.text(a, 0.37, f"arrêt : {og.nb(a)} arbres  \nvalidation {og.nb(ret['rmse_valid'].iloc[0])} MW  ",
                transform=ax.get_xaxis_transform(), ha="right", va="center",
                fontsize=12, color=og.ENCRE_2)
    # Verdict chiffré sur le sur-apprentissage, calculé pareil pour les 3 modèles.
    fin = hist[hist["retenu"] == 1].iloc[0] if (hist["retenu"] == 1).any() else hist.iloc[-1]
    a_fin = int(fin["arbre"])
    a_mi = max(1, a_fin // 3)                       # comparer le dernier tiers des arbres
    mi = hist[hist["arbre"] == a_mi].iloc[0]
    baisse_tr = (1 - fin["rmse_train"] / mi["rmse_train"]) * 100
    baisse_va = (1 - fin["rmse_valid"] / mi["rmse_valid"]) * 100
    remonte = hist["rmse_valid"].iloc[-1] > hist["rmse_valid"].min() * 1.01
    texte = (f"Écart à l'arrêt : validation {virgule(fin['rmse_valid'] / fin['rmse_train'])} fois "
             f"l'entraînement ({og.nb(fin['rmse_valid'])} contre {og.nb(fin['rmse_train'])} MW)\n"
             f"De {og.nb(a_mi)} à {og.nb(a_fin)} arbres : entraînement −{virgule(baisse_tr, 0)} %, "
             f"validation −{virgule(baisse_va, 0)} %\n"
             + ("La validation remonte : sur-apprentissage net." if remonte else
                "La validation ne remonte pas : les derniers arbres apprennent\n"
                "surtout le passé par cœur, sans dégrader 2024."))
    ax.text(0.98, 0.62, texte, transform=ax.transAxes, ha="right", va="top", fontsize=12,
            color=og.ENCRE, bbox=dict(boxstyle="round,pad=0.5", fc="white", ec="#c9c7c1"))
    print(texte)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: og.nb(x)))
    ax.set_xlabel("Nombre d'arbres")
    ax.set_ylabel("RMSE (MW)")
    ax.legend(loc="upper right")
    ax.set_title(f"{nom} : courbe d'apprentissage")
    og.source(fig, "Les deux courbes s'écartent : plus le train baisse sans que la "
                   "validation suive, plus le modèle apprend par cœur.")
    return fig


def c6_erreurs(p, nom, coul):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 6.5))
    e_mod = (p["reel_mw"] - p["prevu_mw"]) / 1000          # réel − prévu
    e_rte = (p["reel_mw"] - p["rte_j1_mw"]) / 1000
    bornes = np.arange(-8, 8.01, 0.25)
    for e, c, lab in ((e_rte, og.RTE, "RTE veille"), (e_mod, coul, nom)):
        a1.hist(e.clip(-8, 8), bins=bornes, color=c, alpha=0.55,
                label=f"{lab} : biais {virgule(e.mean(), 2)} GW")
        a1.axvline(e.mean(), color=c, linewidth=2)
    a1.axvline(0, color=og.ENCRE, linewidth=1)
    a1.set_xlabel("Erreur = réel − prévu (GW)\n< 0 : surestime   |   > 0 : sous-estime")
    a1.set_ylabel("Nombre d'heures")
    a1.legend(loc="upper left", fontsize=11)
    a1.set_title("Distribution des erreurs", fontsize=15)

    a2.scatter(p["reel_mw"] / 1000, p["prevu_mw"] / 1000, s=3, alpha=0.25, color=coul,
               rasterized=True)
    lim = [p[["reel_mw", "prevu_mw"]].min().min() / 1000 * 0.97,
           p[["reel_mw", "prevu_mw"]].max().max() / 1000 * 1.02]
    a2.plot(lim, lim, color=og.ENCRE, linewidth=1, label="Prévision parfaite")
    a2.set_xlim(lim), a2.set_ylim(lim)
    a2.set_xlabel("Réel (GW)")
    a2.set_ylabel(f"Prévu par {nom} (GW)")
    a2.legend(loc="upper left", fontsize=11)
    a2.set_title("Prévu contre réel, heure par heure", fontsize=15)
    fig.suptitle(f"{nom} : biais et erreurs selon le niveau de consommation",
                 x=0.01, ha="left", fontsize=18, fontweight="bold")
    fig.tight_layout()
    og.source(fig, NOTE.format(n=og.nb(len(p))) + " Histogramme coupé à ±8 GW.")
    return fig


# ===================================================================== main
def tracer(modele: str = MODELE) -> pd.DataFrame:
    og.FIGURES = FIGURES                       # enregistrer dans figures/comparaison/
    nom, coul = NOMS[modele], COULEURS[modele]
    p, imp, hist = lire(modele)

    tab = pd.DataFrame([{"modele": nom, **metriques(p["reel_mw"], p["prevu_mw"])},
                        {"modele": "RTE veille", **metriques(p["reel_mw"], p["rte_j1_mw"])}])
    tab.to_csv(DOSSIER / f"{modele}_metriques_2024.csv", index=False)
    print(tab.round({"MAE_MW": 0, "RMSE_MW": 0, "MAPE_%": 3, "R2": 4, "biais_GW": 3})
          .to_string(index=False))

    og.enregistrer(c1_semaines(p, nom, coul), f"{modele}_c1_deux_semaines_2024")
    og.enregistrer(c2_mois(p, nom, coul), f"{modele}_c2_erreur_par_mois_2024")
    og.enregistrer(c3_heure(p, nom, coul), f"{modele}_c3_erreur_par_heure_2024")
    fig, totaux = c4_importance(imp, nom)
    print("Importance par famille (%) :", totaux.round(1).to_dict())
    og.enregistrer(fig, f"{modele}_c4_importance_variables")
    og.enregistrer(c5_apprentissage(hist, nom, coul), f"{modele}_c5_courbe_apprentissage")
    og.enregistrer(c6_erreurs(p, nom, coul), f"{modele}_c6_erreurs_et_biais_2024")
    return tab


if __name__ == "__main__":
    tracer()
