"""g11 : une semaine de 2025 avec la fourchette d'incertitude de CatBoost (diapo).

Lit code/modeles/resultats/incertitude/predictions_2024_2025.parquet
(produit par code/modeles/catboost_v2_incertitude.py) : réel, médiane q50 et
fourchette 10-90 % calibrée sur 2024 (bas_cal, haut_cal).
Semaine de l'Ascension 2025 : jours normaux bien couverts, pont du vendredi 30 mai raté.
Spyder : F5. Sortie : figures/g11_fourchette_semaine_ascension_2025.png
"""
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import FuncFormatter

import outils_graphiques as og

og.bloquer_sans_test_final("g11_fourchette_une_semaine.py")  # figure sur 2025

p = pd.read_parquet(og.RESULTATS / "incertitude" / "predictions_2024_2025.parquet")
p.index = pd.to_datetime(p.index, utc=True)
paris = p.index.tz_convert("Europe/Paris")
debut = pd.Timestamp("2025-05-26", tz="Europe/Paris")
sel = (paris >= debut) & (paris < debut + pd.Timedelta(days=7))
s, x = p[sel], paris[sel]
dedans = ((s["reel_mw"] >= s["bas_cal"]) & (s["reel_mw"] <= s["haut_cal"])).mean() * 100

fig, ax = plt.subplots()
ax.fill_between(x, s["bas_cal"], s["haut_cal"], color=og.CATBOOST, alpha=0.22, lw=0,
                label="fourchette 80 % (10-90 %)")
ax.plot(x, s["q50"], color=og.CATBOOST, lw=1.8, label="prévision CatBoost")
ax.plot(x, s["reel_mw"], color=og.REEL, lw=2, label="consommation réelle")
jours = pd.date_range(debut, periods=7, freq="D")
ax.set_xticks(jours + pd.Timedelta(hours=12),
              [f"{og.JOURS[j.dayofweek]} {j.day}" for j in jours], fontsize=13)
for j in jours[1:]:
    ax.axvline(j, color="#e6e4df", lw=0.8, zorder=0)
ax.grid(axis="x", visible=False)
ax.yaxis.set_major_formatter(FuncFormatter(og.mw))
ax.axvspan(debut + pd.Timedelta(days=3), debut + pd.Timedelta(days=5), color=og.GRIS, alpha=0.10, lw=0)
ax.annotate("Ascension (jeu.) et pont (ven.) :\nle réel sort de la fourchette",
            xy=(debut + pd.Timedelta(days=4, hours=12), 47000), xytext=(debut + pd.Timedelta(days=5, hours=2), 50500),
            fontsize=12, color=og.ENCRE_2, arrowprops=dict(arrowstyle="->", color=og.ENCRE_2))
ax.set_title("Semaine de l'Ascension 2025 : prévision et fourchette d'incertitude")
ax.legend(loc="lower left", ncol=3, fontsize=12)
og.source(fig, f"Test 2025, fourchette calibrée sur 2024. Cette semaine : {dedans:.0f} % des heures dans la fourchette "
               "(79,8 % sur toute l'année). Météo mesurée.")
og.enregistrer(fig, "g11_fourchette_semaine_ascension_2025")
