"""Figure 9 : erreur jour par jour sur 2025, avec les pires jours de CatBoost.

Message pour la diapo (limites) : les grosses erreurs tombent sur des jours
particuliers (fériés, ponts, fêtes de fin d'année, vagues de froid) : c'est là
qu'il faut de meilleures variables (ponts, événements).
"""
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

import outils_graphiques as og

og.bloquer_sans_test_final("g09_erreur_jour_par_jour.py")  # figure sur 2025

PARTIE = "test"
N_PIRES = 4

p = og.charger_predictions()
p = p[(p["partie"] == PARTIE) & p["reel_mw"].notna()].set_index("heure_paris")
err = p[["catboost_v0_mw", "rte_j1_mw"]].sub(p["reel_mw"], axis=0).abs() \
        .div(p["reel_mw"], axis=0).mul(100)
jour = err.resample("D").mean().dropna()

fig, ax = plt.subplots()
ax.plot(jour.index, jour["rte_j1_mw"], color=og.RTE, linewidth=1.2, alpha=0.8,
        label="RTE J-1")
ax.plot(jour.index, jour["catboost_v0_mw"], color=og.CATBOOST, linewidth=1.6,
        label="CatBoost v0")
pires = jour["catboost_v0_mw"].nlargest(N_PIRES)
for k, (d, v) in enumerate(pires.sort_index().items()):
    ax.scatter([d], [v], s=60, color=og.CATBOOST, edgecolors="white", linewidths=2, zorder=3)
    ax.annotate(f"{og.JOURS[d.weekday()]} {d:%d/%m}", (d, v), xytext=(0, 8 if k % 2 == 0 else 28),
                textcoords="offset points", ha="center", fontsize=12, color=og.ENCRE)
ax.xaxis.set_major_locator(mdates.MonthLocator())
ax.xaxis.set_major_formatter(FuncFormatter(
    lambda x, _: og.MOIS[mdates.num2date(x, tz=jour.index.tz).month - 1]))
ax.set_ylabel("Erreur moyenne du jour (MAPE, %)")
ax.set_ylim(0, None)
ax.set_title("Erreur jour par jour en 2025 : quelques jours pèsent lourd")
ax.legend(loc="upper center", ncol=2)
print("Pires jours CatBoost :")
print(pires.round(2).to_string())
print(f"Jours où CatBoost fait mieux que RTE : "
      f"{(jour['catboost_v0_mw'] < jour['rte_j1_mw']).mean() * 100:.0f} %")
og.source(fig, "Test 2025. Chaque point = moyenne des 24 erreurs horaires du jour.")
og.enregistrer(fig, "g09_erreur_jour_par_jour_2025")
