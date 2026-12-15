"""Figure 8 : où le modèle se trompe : erreur moyenne par heure de la journée et par mois (test 2025).

Message pour la diapo : repérer les heures et les mois difficiles (ex. matin,
transitions de saison, août et fin décembre avec les vacances).
"""
import matplotlib.pyplot as plt
import numpy as np

import outils_graphiques as og

PARTIE = "valid"         # 2024 ; "test" (2025) seulement après le test final

p = og.charger_predictions()
p = p[(p["partie"] == PARTIE) & p["reel_mw"].notna()].copy()
for col in ["catboost_v0_mw", "rte_j1_mw"]:
    p["err_" + col] = (p[col] - p["reel_mw"]).abs() / p["reel_mw"] * 100
p["heure"] = p["heure_paris"].dt.hour
p["mois"] = p["heure_paris"].dt.month

fig, axes = plt.subplots(1, 2, figsize=(15, 5.6), sharey=True,
                         gridspec_kw={"width_ratios": [1.4, 1]})
for ax, cle, ticks, etiquettes, titre in [
        (axes[0], "heure", range(0, 24, 3), [f"{h} h" for h in range(0, 24, 3)],
         "Par heure de la journée (Paris)"),
        (axes[1], "mois", range(1, 13), [m[0].upper() for m in og.MOIS], "Par mois")]:
    g = p.groupby(cle)[["err_catboost_v0_mw", "err_rte_j1_mw"]].mean()
    ax.plot(g.index, g["err_catboost_v0_mw"], color=og.CATBOOST, marker="o",
            markersize=6, label="CatBoost v0")
    ax.plot(g.index, g["err_rte_j1_mw"], color=og.RTE, marker="o", markersize=6,
            linestyle="--", label="RTE J-1")
    ax.set_xticks(list(ticks), etiquettes)
    ax.set_title(titre, fontsize=16)
    pire = g["err_catboost_v0_mw"].idxmax()
    print(f"{titre} : pire = {pire} ({g.loc[pire, 'err_catboost_v0_mw']:.2f} %), "
          f"meilleur = {g['err_catboost_v0_mw'].idxmin()} "
          f"({g['err_catboost_v0_mw'].min():.2f} %)")
axes[0].set_ylabel("Erreur moyenne (MAPE, %)")
axes[0].set_ylim(0, None)
axes[0].legend(loc="upper left")
annee = "2025" if PARTIE == "test" else "2024"
fig.suptitle(f"Où CatBoost se trompe le plus ({annee})", x=0.01, ha="left",
             fontsize=18, fontweight="bold")
fig.tight_layout()
og.source(fig, f"Erreur absolue en % de la conso réelle, moyennée sur les heures de {annee}.")
og.enregistrer(fig, f"g08_erreur_par_heure_et_mois_{annee}")
