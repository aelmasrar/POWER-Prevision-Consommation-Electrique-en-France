from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

dossier = Path(__file__).resolve().parent
fichier = dossier.parent / "resultats/comparaison/xgboost_predictions_2024.parquet"
colonnes = ["reel_mw", "prevu_mw", "rte_j1_mw"]

df = pd.read_parquet(fichier).set_index("heure_utc").sort_index()
df.index = pd.to_datetime(df.index, utc=True)
df = df[df.source_meteo.isin(["TIGGE", "Open-Meteo"])].dropna(subset=colonnes)
assert df.index.is_unique

# Même masque pour les trois séries, et conversion MW -> GW.
journalier = df[colonnes].resample("D").mean() / 1000
semaine = df[colonnes].loc["2024-01-08":"2024-01-14"] / 1000

plt.rcParams.update({
    "font.size": 8.5,
    "axes.labelsize": 8.5,
    "axes.titlesize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "pdf.fonttype": 42,
})
fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.2))
styles = [
    ("reel_mw", "Réel", "#303030", "-", 1.15),
    ("prevu_mw", "XGBoost final", "#24629A", "-", 1.0),
    ("rte_j1_mw", "RTE J-1", "#B55C10", (0, (3, 2)), 1.0),
]

for ax, data, titre in zip(
    axes, [journalier, semaine],
    ["(a) Moyennes journalières — 2024", "(b) Prévisions horaires — janvier"],
):
    for col, nom, couleur, trait, largeur in styles:
        ax.plot(data.index, data[col], label=nom, color=couleur,
                linestyle=trait, linewidth=largeur, alpha=0.95)
    ax.set_title(titre, fontweight="bold", pad=5)
    ax.set_ylabel("Consommation (GW)")
    ax.grid(axis="y", color="#C9CFD5", linewidth=0.55, alpha=0.65)
    ax.spines[["top", "right"]].set_visible(False)
    ax.margins(x=0.01)

mois = pd.date_range("2024-01-01", "2024-12-01", freq="2MS", tz="UTC")
axes[0].set_xticks(mois, ["Janv.", "Mars", "Mai", "Juil.", "Sept.", "Nov."])
jours = pd.date_range("2024-01-08", "2024-01-14", freq="D", tz="UTC")
axes[1].set_xticks(jours, [str(j.day) for j in jours])
axes[1].set_xlabel("Jour de janvier (UTC)")
axes[0].set_xlabel("Mois (UTC)")
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.005),
           ncol=3, frameon=False, handlelength=2.6, columnspacing=1.6)
fig.subplots_adjust(left=0.081, right=0.98, bottom=0.20, top=0.76, wspace=0.33)
fig.savefig(dossier / "comparaison_previsions_2024.pdf")
plt.close(fig)

print("Heures communes :", len(df))
print("Heures du zoom :", len(semaine))
print("MAE du zoom en MW :", ((semaine[["prevu_mw", "rte_j1_mw"]].sub(semaine.reel_mw, axis=0)).abs().mean()*1000).to_dict())
