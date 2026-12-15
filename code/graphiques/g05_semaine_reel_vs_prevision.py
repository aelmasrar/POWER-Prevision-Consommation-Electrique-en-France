"""Figure 5 : une semaine de 2025 heure par heure : réel, CatBoost v0, RTE J-1.

Message pour la diapo : CatBoost suit bien la forme de chaque journée.
Changer DEBUTS ci-dessous pour tracer d'autres semaines (un lundi de 2024 ou 2025).
"""
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter

import outils_graphiques as og

og.bloquer_sans_test_final("g05_semaine_reel_vs_prevision.py")  # figure sur 2025

# Lundi de début de chaque semaine tracée (heure de Paris) et nom du fichier.
DEBUTS = {
    "hiver": "2025-01-13",
    "ete": "2025-07-07",
}

p = og.charger_predictions().set_index("heure_paris")


def mape(reel, prevu):
    ok = reel.notna() & prevu.notna()
    return float(np.mean(np.abs((reel[ok] - prevu[ok]) / reel[ok])) * 100)


for nom, debut in DEBUTS.items():
    d0 = pd.Timestamp(debut, tz="Europe/Paris")
    s = p[(p.index >= d0) & (p.index < d0 + pd.Timedelta(days=7))]
    if s.empty:
        print(f"Pas de prédiction pour la semaine du {debut}")
        continue
    m_cb, m_rte = mape(s["reel_mw"], s["catboost_v0_mw"]), mape(s["reel_mw"], s["rte_j1_mw"])

    fig, ax = plt.subplots()
    ax.plot(s.index, s["reel_mw"], color=og.REEL, linewidth=3, label="Réel")
    ax.plot(s.index, s["catboost_v0_mw"], color=og.CATBOOST,
            label=f"CatBoost v0 (erreur moy. {m_cb:.1f} %)".replace(".", ","))
    ax.plot(s.index, s["rte_j1_mw"], color=og.RTE, linestyle="--",
            label=f"Prévision RTE de la veille ({m_rte:.1f} %)".replace(".", ","))

    ax.xaxis.set_major_locator(mdates.DayLocator(tz=s.index.tz))
    ax.xaxis.set_major_formatter(FuncFormatter(
        lambda x, _: (lambda d: f"{og.JOURS[d.weekday()]} {d:%d/%m}")(
            mdates.num2date(x, tz=s.index.tz))))
    ax.xaxis.set_minor_locator(mdates.HourLocator(byhour=[12], tz=s.index.tz))
    ax.grid(axis="x", which="major", color="#d6d4cf")
    ax.yaxis.set_major_formatter(FuncFormatter(og.mw))
    ax.set_ylabel("Consommation")
    fin = (d0 + pd.Timedelta(days=6)).strftime("%d/%m/%Y")
    ax.set_title(f"Semaine du {d0:%d/%m} au {fin} : réel et prévisions")
    ax.legend(loc="upper left", ncol=3, bbox_to_anchor=(0, -0.07))
    fig.text(0.01, -0.07, "Test 2025, jamais vu à l'entraînement. Météo mesurée : "
                   "le score de CatBoost est optimiste face à RTE (qui utilise une météo prévue).",
             fontsize=10, color=og.GRIS, ha="left", va="top")
    print(f"Semaine {nom} ({debut}) : MAPE CatBoost {m_cb:.2f} %, RTE J-1 {m_rte:.2f} %")
    og.enregistrer(fig, f"g05_semaine_{nom}_2025")
