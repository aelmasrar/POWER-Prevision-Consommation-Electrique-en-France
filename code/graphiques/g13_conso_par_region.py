"""Figure 13 : la consommation des 12 régions de métropole en 2025.

Pourquoi : le tableau de bord doit pouvoir montrer « France » ou une région. La base a donc la conso de chaque région (table conso_region, vue v_conso_zones, 2013-2025).

Lecture : deux barres par région = conso moyenne de l'hiver 2025 (janvier-février, orange)
et de l'été 2025 (juillet-août, vert), en GW. Le rapport hiver / été dit à quel point la
région chauffe à l'électricité.

Données : petit fichier code/modeles/resultats/regions/conso_par_region_2025.csv.
S'il n'existe pas, le script le recrée en lisant la vue v_conso_zones dans Neon
(adresse lue dans POWER/.env, jamais affichée).

Utilisation : ouvrir dans Spyder, F5. La figure va dans figures/.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import outils_graphiques as og

FICHIER = og.RESULTATS / "regions" / "conso_par_region_2025.csv"
REQUETE = """
SELECT code_region, min(nom) AS nom,
       avg(conso_mw) AS moy_2025_mw,
       avg(conso_mw) FILTER (WHERE extract(month FROM heure_locale) IN (1, 2)) AS hiver_2025_mw,
       avg(conso_mw) FILTER (WHERE extract(month FROM heure_locale) IN (7, 8)) AS ete_2025_mw
FROM v_conso_zones
WHERE heure_utc >= '2025-01-01' AND heure_utc < '2026-01-01'
GROUP BY code_region ORDER BY moy_2025_mw DESC
"""


def lire() -> pd.DataFrame:
    if not FICHIER.exists():
        import psycopg
        from commun import adresse_base
        with psycopg.connect(adresse_base()) as conn:
            d = pd.read_sql(REQUETE, conn)
        FICHIER.parent.mkdir(parents=True, exist_ok=True)
        d.round(1).to_csv(FICHIER, index=False)
    return pd.read_csv(FICHIER)


def main() -> None:
    d = lire()
    fr = d[d.code_region == "FR"].iloc[0]
    r = d[d.code_region != "FR"].sort_values("hiver_2025_mw")
    ratio = r.hiver_2025_mw / r.ete_2025_mw

    fig, ax = plt.subplots()
    y = np.arange(len(r))
    h = 0.38
    ax.barh(y + h / 2, r.hiver_2025_mw / 1000, h, color=og.RTE, label="hiver (janv.-févr.)")
    ax.barh(y - h / 2, r.ete_2025_mw / 1000, h, color=og.TROISIEME, label="été (juil.-août)")
    for i, (v, k) in enumerate(zip(r.hiver_2025_mw, ratio)):
        ax.text(v / 1000 + 0.12, i + h / 2, f"hiver = été × {k:.1f}".replace(".", ","),
                va="center", fontsize=12, color=og.ENCRE_2)
    ax.set_yticks(y, r.nom)
    ax.set_xlim(0, 12.2)
    ax.set_xlabel("Consommation moyenne (GW)")
    ax.grid(axis="y", visible=False)
    ax.set_title("Consommation par région en 2025 : hiver et été")
    ax.legend(loc="lower right")
    total = f"{fr.moy_2025_mw / 1000:.1f}".replace(".", ",")
    og.source(fig, "Source : RTE éCO2mix régional (ODRÉ), vue v_conso_zones. "
                   f"France 2025 : {total} GW en moyenne = somme des 12 régions.")
    og.enregistrer(fig, "g13_conso_par_region_2025")


if __name__ == "__main__":
    main()
