"""Figure 1 : la consommation française de 2012 à 2025 et le découpage train/valid/test.

Message pour la diapo : 14 ans de données horaires ; la conso suit les saisons
(pic l'hiver) et baisse nettement après 2022 (sobriété, crise de l'énergie).
"""
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import FuncFormatter

import outils_graphiques as og

df = og.charger_base(voir_2025=True)    # description des données, pas un score
jour = df["conso_mw"].tz_convert("Europe/Paris").resample("D").mean()
lisse = jour.rolling(365, center=True, min_periods=365).mean()   # pas de moyenne sur une demi-année aux bords

fig, ax = plt.subplots()
ax.plot(jour.index, jour, color=og.REEL, linewidth=0.6, alpha=0.55,
        label="Moyenne de chaque jour")
ax.plot(lisse.index, lisse, color=og.CATBOOST, linewidth=2.5,
        label="Moyenne glissante sur 1 an")

# Bandes du découpage chronologique.
tz = "Europe/Paris"
for debut, fin, texte, couleur in [
        ("2012-01-01", "2024-01-01", "Apprentissage 2012-2023", "#f2f1ee"),
        ("2024-01-01", "2025-01-01", "Validation\n2024", "#e3eefb"),
        ("2025-01-01", "2026-01-01", "Test\n2025", "#fde9df")]:
    d0, d1 = pd.Timestamp(debut, tz=tz), pd.Timestamp(fin, tz=tz)
    ax.axvspan(d0, d1, color=couleur, zorder=0)
    ax.text(d0 + (d1 - d0) / 2, 0.97, texte, transform=ax.get_xaxis_transform(),
            ha="center", va="top", fontsize=12, color=og.ENCRE_2)

ax.yaxis.set_major_formatter(FuncFormatter(og.mw))
ax.xaxis.set_major_locator(mdates.YearLocator(2))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
ax.set_xlim(pd.Timestamp("2012-01-01", tz=tz), pd.Timestamp("2026-01-01", tz=tz))
ax.set_ylabel("Consommation moyenne")
ax.set_title("Consommation électrique en France, 2012-2025")
ax.legend(loc="upper left", ncol=2, bbox_to_anchor=(0, -0.07))
og.source(fig, f"Source : RTE eCO2mix, base POWER (v_base_modele), "
               f"{og.nb(df['conso_mw'].notna().sum())} heures.")
og.enregistrer(fig, "g01_conso_2012_2025")
