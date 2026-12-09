"""Figure 14 : les 7 jours de pont de 2024-2025, avec et sans la variable est_pont.

Convention (comme g12) : erreur = prévu - réel, moyenne des 24 heures du jour, en GW.
  au-dessus de 0 = le modèle a SURESTIMÉ (il croyait à une journée de travail normale).

Trois barres par pont :
  - CatBoost sans est_pont (protocole commun, v3 sans Tempo) ;
  - CatBoost avec est_pont (seule différence) ;
  - prévision RTE de la veille (J-1), pour comparer.
CatBoost = moyenne de 3 graines, météo prévue (résultat de code/modeles/catboost_v5_ponts.py).

Données : code/modeles/resultats/v5_ponts/ponts_par_jour.csv + la base (pour RTE J-1).
Utilisation : ouvrir dans Spyder, F5. La figure va dans figures/.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import outils_graphiques as og

FICHIER = og.RESULTATS / "v5_ponts" / "ponts_par_jour.csv"
SANS, AVEC = "sans est_pont (v3 sans Tempo)", "avec est_pont"
NOMS = {"2024-05-10": "ven. 10/05/24\n(Ascension)", "2024-08-16": "ven. 16/08/24\n(15 août)",
        "2025-05-02": "ven. 02/05/25\n(1er mai)", "2025-05-09": "ven. 09/05/25\n(8 mai)",
        "2025-05-30": "ven. 30/05/25\n(Ascension)", "2025-11-10": "lun. 10/11/25\n(11 nov.)",
        "2025-12-26": "ven. 26/12/25\n(Noël)"}


def main() -> None:
    p = pd.read_csv(FICHIER, index_col="jour")
    base = og.charger_base()
    jour = pd.to_datetime(base["heure_locale"]).dt.date.astype(str)
    rte = (base["prevision_j1_mw"] - base["conso_mw"]).groupby(jour.values).mean()
    p["RTE J-1"] = rte.reindex(p.index)

    fig, ax = plt.subplots()
    x = np.arange(len(p))
    l = 0.27
    for k, (col, coul, nom) in enumerate([(SANS, og.GRIS, "CatBoost sans est_pont"),
                                         (AVEC, og.CATBOOST, "CatBoost avec est_pont"),
                                         ("RTE J-1", og.RTE, "RTE (prévision de la veille)")]):
        b = ax.bar(x + (k - 1) * l, p[col] / 1000, l, color=coul, label=nom)
        if k < 2:
            ax.bar_label(b, labels=[f"{v / 1000:+.1f}".replace(".", ",") for v in p[col]], fontsize=10,
                         padding=2, color=og.ENCRE_2)
    ax.axhline(0, color=og.ENCRE, lw=1)
    ax.set_xticks(x, [NOMS.get(j, j) for j in p.index], fontsize=11)
    ax.set_ylabel("Erreur moyenne du jour (GW)\n> 0 : conso surestimée")
    ax.grid(axis="x", visible=False)
    ax.set_title("Les jours de pont : erreur avec et sans la variable est_pont")
    ax.set_ylim(top=4.8)
    ax.legend(loc="upper center", ncol=3, fontsize=12)
    og.source(fig, "Erreur = prévu - réel, moyenne des 24 h. CatBoost : moyenne de 3 graines, "
                   "météo prévue, entraîné 2012-2023. 2024 = validation, 2025 = test.")
    og.enregistrer(fig, "g14_ponts_avec_sans_est_pont")


if __name__ == "__main__":
    main()
