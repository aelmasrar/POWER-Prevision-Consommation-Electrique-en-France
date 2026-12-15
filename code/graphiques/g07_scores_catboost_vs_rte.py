"""Figure 7 : erreur moyenne (MAPE) de CatBoost v0 et de RTE J-1, validation 2024 et test 2025.

Message pour la diapo : 1,67 % contre 2,81 % sur 2025, MAIS comparaison flatteuse
(météo mesurée chez nous, prévue chez RTE). À dire clairement à l'oral.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import outils_graphiques as og

og.bloquer_sans_test_final("g07_scores_catboost_vs_rte.py")  # figure sur 2025

sc = pd.read_csv(og.RESULTATS / "catboost_v0_scores.csv")
sc = sc[sc["partie"].isin(["valid", "test"])]
tab = sc.pivot(index="partie", columns="modele", values="MAPE_%").loc[["valid", "test"]]
print(sc.to_string(index=False))

x = np.arange(len(tab))
l = 0.36
fig, ax = plt.subplots(figsize=(10, 6.2))
for k, (col, couleur, nom) in enumerate([("CatBoost v0", og.CATBOOST, "CatBoost v0"),
                                         ("RTE J-1", og.RTE, "Prévision RTE de la veille")]):
    barres = ax.bar(x + (k - 0.5) * (l + 0.02), tab[col], width=l, color=couleur, label=nom)
    for b in barres:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.05,
                f"{b.get_height():.2f} %".replace(".", ","), ha="center", va="bottom",
                fontsize=14, fontweight="bold", color=og.ENCRE)
ax.set_xticks(x, ["Validation 2024", "Test 2025"])
ax.set_ylabel("Erreur moyenne en % (MAPE)")
ax.set_ylim(0, tab.values.max() * 1.25)
ax.grid(axis="x", visible=False)
ax.set_title("Erreur moyenne heure par heure")
ax.legend(loc="upper left")
og.source(fig, "Mêmes heures pour les deux. Limite : CatBoost utilise la météo mesurée, "
               "RTE une météo prévue la veille, donc l'écart est surestimé.")
og.enregistrer(fig, "g07_scores_catboost_vs_rte")
