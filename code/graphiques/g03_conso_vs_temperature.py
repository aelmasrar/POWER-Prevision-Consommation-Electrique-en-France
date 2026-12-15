"""Figure 3 : la conso en fonction de la température (thermosensibilité).

Message pour la diapo : en dessous d'environ 15 °C, chaque degré en moins ajoute
de la conso (chauffage électrique) ; au-dessus, la courbe est presque plate
(un peu de climatisation l'été). C'est pour ça que la température lissée est la
2e variable la plus importante de CatBoost.
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

import outils_graphiques as og

df = og.charger_base(voir_2025=True)    # description des données, pas un score
df = df[df["conso_mw"].notna()]
jour = (df.tz_convert("Europe/Paris")
          .resample("D")
          .agg({"conso_mw": "mean", "temperature_c": "mean", "est_jour_ouvre": "first"})
          .dropna())
jour["est_jour_ouvre"] = jour["est_jour_ouvre"].astype(bool)

fig, ax = plt.subplots()
for ouvre, nom, couleur in [(True, "Jours ouvrés", og.CATBOOST),
                            (False, "Week-ends et fériés", og.RTE)]:
    d = jour[jour["est_jour_ouvre"] == ouvre]
    ax.scatter(d["temperature_c"], d["conso_mw"], s=9, alpha=0.35,
               color=couleur, edgecolors="none", label=nom)

# Pente moyenne sous 15 °C (jours ouvrés), pour l'ordre de grandeur à dire à l'oral.
froid = jour[(jour["temperature_c"] < 15) & jour["est_jour_ouvre"]]
pente, origine = np.polyfit(froid["temperature_c"], froid["conso_mw"], 1)
x = np.array([froid["temperature_c"].min(), 15])
ax.plot(x, pente * x + origine, color=og.ENCRE, linewidth=2, linestyle="--")
ax.annotate(f"≈ {og.nb(abs(pente))} MW de plus\npar degré en moins",
            xy=(x.mean(), pente * x.mean() + origine), xytext=(12, 25),
            textcoords="offset points", fontsize=13, color=og.ENCRE)
print(f"Pente sous 15 °C (jours ouvrés) : {pente:.0f} MW par °C")

ax.yaxis.set_major_formatter(FuncFormatter(og.mw))
ax.set_xlabel("Température moyenne du jour en France (°C)")
ax.set_ylabel("Consommation moyenne du jour")
ax.set_title("Plus il fait froid, plus la France consomme")
ax.legend(loc="upper right", markerscale=3)
og.source(fig, f"Un point = un jour ({og.nb(len(jour))} jours, 2012-2025). "
               + "Météo mesurée, conso RTE.")
og.enregistrer(fig, "g03_conso_vs_temperature")
