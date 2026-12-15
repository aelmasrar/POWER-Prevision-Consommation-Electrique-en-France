"""Figure 4 : complétude de la base, par année et par source.

Message pour la diapo : la base finale (vue v_base_modele) a une ligne par heure
de 2012 à 2025 et chaque source est remplie à 100 %, sauf 14 heures sans conso
(une par an : l'heure en double du passage à l'heure d'hiver, que RTE ne
publie qu'une fois).
"""
import matplotlib.pyplot as plt
import numpy as np

import outils_graphiques as og

df = og.charger_base(voir_2025=True)    # description des données, pas un score
annee = df["heure_locale"].dt.year               # année à Paris (122 736 h en tout)

sources = {
    "Conso RTE": "conso_mw",
    "Prévision RTE J-1": "prevision_j1_mw",
    "Météo": "temperature_c",
    "Calendrier": "jour_semaine",
}
tab = (df[list(sources.values())].notna()
         .groupby(annee).mean().mul(100)
         .rename(columns={v: k for k, v in sources.items()}).T)
vides = df[list(sources.values())].isna().groupby(annee).sum() \
          .rename(columns={v: k for k, v in sources.items()}).T
heures = df.groupby(annee).size()

fig, ax = plt.subplots(figsize=(14, 4.8))
from matplotlib.colors import ListedColormap
# Vert pâle = 100 % rempli, orange pâle = au moins une heure vide.
ax.imshow((vides.values > 0).astype(int), cmap=ListedColormap(["#dff3ea", "#fde3d6"]),
          vmin=0, vmax=1, aspect="auto")
ax.grid(False)
ax.set_xticks(np.arange(-0.5, tab.shape[1]), minor=True)
ax.set_yticks(np.arange(-0.5, tab.shape[0]), minor=True)
ax.grid(which="minor", color="white", linewidth=3)
ax.tick_params(which="minor", length=0)
for i in range(tab.shape[0]):
    for j in range(tab.shape[1]):
        n = int(vides.iat[i, j])
        ax.text(j, i, "100 %" if n == 0 else f"{n} h\nvide", ha="center", va="center",
                fontsize=11, color=og.ENCRE)
ax.set_xticks(range(tab.shape[1]), [str(a) for a in tab.columns], fontsize=12)
ax.set_yticks(range(tab.shape[0]), tab.index)
ax.tick_params(length=0)
for s in ax.spines.values():
    s.set_visible(False)
ax.set_title(f"Base POWER : {og.nb(len(df))} heures, 2012-2025")
og.source(fig, "Lecture : part des heures remplies pour chaque source. "
               "« 1 h vide » = heure en double du passage à l'heure d'hiver, "
               "publiée une seule fois par RTE.")
print("Heures par an :", heures.to_dict())
print("Heures vides par source :", vides.sum(axis=1).to_dict())
og.enregistrer(fig, "g04_completude_base")
