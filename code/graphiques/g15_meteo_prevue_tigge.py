"""Figures 15 et 16 : CatBoost noté avec la météo PRÉVUE la veille (ECMWF, TIGGE).

g15 : erreur (MAPE) par année de validation, 4 barres par année :
      météo mesurée (optimiste), météo prévue brute, météo prévue corrigée du biais, RTE J-1.
      Résultat de code/modeles/catboost_v7_meteo_prevue_3ans.py (moyenne de 3 graines).
g16 : le biais de la prévision de température (prévue - mesurée, France) par mois et par heure.

Données : code/modeles/resultats/v7_meteo_prevue_3ans/par_pli.csv,
          donnees/meteo_prevue_tigge/meteo_prevue_tigge_horaire.parquet et la base.
Utilisation : ouvrir dans Spyder, F5. Les figures vont dans figures/.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import outils_graphiques as og

PAR_PLI = og.RESULTATS / "v7_meteo_prevue_3ans" / "par_pli.csv"
TIGGE = og.RACINE / "donnees" / "meteo_prevue_tigge" / "meteo_prevue_tigge_horaire.parquet"
ESSAIS = [("A. météo mesurée", og.GRIS, "CatBoost, météo mesurée (trop optimiste)"),
          ("B. météo prévue TIGGE", "#9db8e0", "CatBoost, météo prévue brute"),
          ("C. prévue TIGGE corrigée du biais", og.CATBOOST, "CatBoost, météo prévue corrigée"),
          ("RTE J-1", og.RTE, "RTE (prévision de la veille)")]


def virgule(v: float) -> str:
    return f"{v:.2f}".replace(".", ",")


def g15() -> None:
    d = pd.read_csv(PAR_PLI)
    m = d.groupby(["essai", "annee_valid"])["MAPE valid"].mean().unstack()
    m.loc["RTE J-1"] = d[d["essai"] == ESSAIS[0][0]].groupby("annee_valid")["MAPE RTE J-1"].mean()
    annees = list(m.columns)
    fig, ax = plt.subplots()
    x = np.arange(len(annees))
    l = 0.2
    for k, (essai, coul, nom) in enumerate(ESSAIS):
        v = m.loc[essai].reindex(annees)
        b = ax.bar(x + (k - 1.5) * l, v, l, color=coul, label=nom)
        ax.bar_label(b, labels=["" if np.isnan(t) else virgule(t) for t in v], fontsize=10,
                     padding=2, color=og.ENCRE_2)
        if essai.startswith("C"):
            ax.text(x[0] + (k - 1.5) * l, 0.08, "impossible\n(pas de\nprévision\navant)",
                    ha="center", va="bottom", fontsize=8.5, color=og.ENCRE_2)
    ax.set_xticks(x, [str(a) for a in annees])
    ax.set_ylabel("Erreur moyenne (MAPE, %)")
    ax.grid(axis="x", visible=False)
    ax.set_ylim(0, 3.9)
    ax.set_title("Validation sur 3 ans : la météo prévue change le classement")
    ax.legend(loc="upper right", ncol=2, fontsize=11)
    og.source(fig, "Chaque année est prévue par un modèle entraîné sur les années d'avant (météo mesurée). "
                   "CatBoost : moyenne de 3 graines, 36 variables.")
    og.enregistrer(fig, "g15_meteo_prevue_mape_par_annee")


def g16() -> None:
    p = pd.read_parquet(TIGGE).xs("FR", level="code_region")["temperature_c"].astype(float)
    p.index = pd.to_datetime(p.index, utc=True)
    base = og.charger_base()
    e = (p - base["temperature_c"].astype(float).reindex(p.index)).dropna()
    paris = e.index.tz_convert("Europe/Paris")
    fig, (a1, a2) = plt.subplots(1, 2, gridspec_kw={"width_ratios": [1, 1]})
    par_mois = e.groupby(paris.month).mean()
    a1.bar(np.arange(12), par_mois.values, color=og.CATBOOST)
    a1.set_xticks(np.arange(12), og.MOIS, fontsize=10, rotation=45)
    a1.set_title("Par mois", fontsize=15)
    a1.set_ylabel("Prévue − mesurée (°C)")
    par_heure = e.groupby(paris.hour).mean()
    a2.plot(par_heure.index, par_heure.values, color=og.CATBOOST, marker="o", ms=4)
    a2.set_xticks(range(0, 24, 3), [f"{h} h" for h in range(0, 24, 3)], fontsize=10)
    a2.set_title("Par heure (heure de Paris)", fontsize=15)
    for a in (a1, a2):
        a.axhline(0, color=og.ENCRE, lw=1)
        a.axhline(e.mean(), color=og.RTE, lw=1.5, ls="--")
        a.set_ylim(-1.2, 0.15)
        a.grid(axis="x", visible=False)
    a2.text(0.5, e.mean() + 0.06, f"moyenne {e.mean():+.2f} °C".replace(".", ","), color=og.RTE, fontsize=11)
    fig.suptitle("La prévision ECMWF est toujours trop froide", x=0.01, ha="left",
                 fontsize=18, fontweight="bold")
    og.source(fig, "Température France (12 stations pondérées par la population), 2022-2024, "
                   f"{og.nb(len(e))} heures. Prévision faite la veille (run 0 h UTC, échéances 24-48 h).")
    og.enregistrer(fig, "g16_biais_temperature_tigge")


if __name__ == "__main__":
    g15()
    g16()
