"""Figure 6 : importance des variables de CatBoost v0 (top 12).

Message pour la diapo : le modèle s'appuie d'abord sur la conso d'il y a 7 jours,
la température lissée sur 24 h, l'heure, la conso d'il y a 48 h et le jour ouvré.
Attention : « importance » = part des gains de découpage (PredictionValuesChange),
pas un effet causal ; les SHAP viendront ensuite.
"""
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Patch

import outils_graphiques as og

TOP = 12

imp = pd.read_csv(og.RESULTATS / "catboost_v0_importance.csv", index_col=0).iloc[:, 0]
imp = imp.sort_values(ascending=False)

GROUPES = {
    "Passé de la conso": (og.RTE, lambda v: v.startswith("conso_")),
    "Météo": (og.TROISIEME, lambda v: v in {"temperature_c", "humidite_pct", "vent_ms",
                                            "rayonnement_wm2", "ensoleillement_min",
                                            "precipitation_mm", "temp_moy_24h",
                                            "temp_moy_72h"}),
    "Calendrier": (og.CATBOOST, lambda v: True),
}
NOMS = {
    "conso_lag_168h": "Conso il y a 7 jours (même heure)",
    "temp_moy_24h": "Température moyenne des 24 h",
    "heure": "Heure de la journée",
    "conso_lag_48h": "Conso il y a 48 h",
    "est_jour_ouvre": "Jour ouvré",
    "jour_annee": "Jour de l'année",
    "jour_semaine": "Jour de la semaine",
    "temperature_c": "Température",
    "temp_moy_72h": "Température moyenne des 72 h",
    "conso_lag_336h": "Conso il y a 14 jours",
    "saison": "Saison",
    "humidite_pct": "Humidité",
    "ensoleillement_min": "Ensoleillement",
    "conso_moy24_lag48h": "Conso moyenne (24 h, il y a 48 h)",
    "rayonnement_wm2": "Rayonnement solaire",
    "vent_ms": "Vent",
}


def groupe(v):
    for nom, (couleur, test) in GROUPES.items():
        if test(v):
            return nom, couleur


top = imp.head(TOP)[::-1]
couleurs = [groupe(v)[1] for v in top.index]

fig, ax = plt.subplots()
ax.barh([NOMS.get(v, v) for v in top.index], top.values, color=couleurs, height=0.7)
for y, val in enumerate(top.values):
    ax.text(val + 0.3, y, f"{val:.0f} %" if val >= 1 else f"{val:.1f} %",
            va="center", fontsize=12, color=og.ENCRE_2)
ax.grid(axis="y", visible=False)
ax.set_xlabel("Importance (% du total)")
ax.set_title("Ce sur quoi CatBoost s'appuie le plus")
ax.legend(handles=[Patch(color=c, label=n) for n, (c, _) in GROUPES.items()],
          loc="lower right")

part = imp.groupby([groupe(v)[0] for v in imp.index]).sum().round(0)
print("Part par groupe (%) :", part.to_dict())
og.source(fig, f"CatBoost v0, 27 variables (top {TOP} affiché). "
               + ", ".join(f"{k} : {v:.0f} %" for k, v in part.items()) + " au total.")
og.enregistrer(fig, "g06_importance_variables")
