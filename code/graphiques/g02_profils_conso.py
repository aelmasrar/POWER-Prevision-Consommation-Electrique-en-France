"""Figure 2 : les trois rythmes de la consommation (journée, semaine, année).

Message pour la diapo : la conso dépend fortement de l'heure, du jour (week-end
plus bas) et de la saison (hiver bien plus haut) : d'où les variables calendrier.
"""
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

import outils_graphiques as og

df = og.charger_base(voir_2025=True)    # description des données, pas un score
df = df[df["conso_mw"].notna()].copy()
loc = df["heure_locale"]
df["heure"] = loc.dt.hour
df["hiver"] = df["mois"].isin([12, 1, 2])
df["ete"] = df["mois"].isin([6, 7, 8])

fig, axes = plt.subplots(1, 3, figsize=(15, 5.6), sharey=True)

# 1) profil journalier, hiver vs été
ax = axes[0]
for masque, nom, couleur in [(df["hiver"], "Hiver (déc-févr)", og.CATBOOST),
                             (df["ete"], "Été (juin-août)", og.RTE)]:
    prof = df[masque].groupby("heure")["conso_mw"].mean()
    ax.plot(prof.index, prof, color=couleur, label=nom)
ax.set_xticks(range(0, 24, 4))
ax.set_xlabel("Heure (Paris)")
ax.set_title("Dans la journée")
ax.legend(loc="lower right", fontsize=12)

# 2) profil hebdomadaire
ax = axes[1]
sem = df.groupby("jour_semaine")["conso_mw"].mean()
ax.plot(sem.index, sem, color=og.CATBOOST, marker="o", markersize=8)
ax.axvspan(5.5, 7.5, color="#f2f1ee", zorder=0)
ax.text(6.5, 0.04, "week-end", transform=ax.get_xaxis_transform(), ha="center",
        fontsize=12, color=og.ENCRE_2)
ax.set_xticks(range(1, 8), og.JOURS)
ax.set_xlim(0.5, 7.5)
ax.set_title("Dans la semaine")

# 3) profil annuel
ax = axes[2]
an = df.groupby("mois")["conso_mw"].mean()
ax.plot(an.index, an, color=og.CATBOOST, marker="o", markersize=7)
ax.set_xticks(range(1, 13), [m[0].upper() for m in og.MOIS])
ax.set_title("Dans l'année")

axes[0].yaxis.set_major_formatter(FuncFormatter(og.mw))
axes[0].set_ylabel("Consommation moyenne")
for ax in axes:
    ax.title.set_fontsize(16)
fig.suptitle("Trois rythmes de la consommation (moyennes 2012-2025)",
             x=0.01, ha="left", fontsize=18, fontweight="bold")
fig.tight_layout()
og.source(fig, f"Source : RTE eCO2mix, base POWER ({og.nb(len(df))} heures avec conso).")
og.enregistrer(fig, "g02_profils_conso")
