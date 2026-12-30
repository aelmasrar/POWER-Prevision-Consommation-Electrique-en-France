"""Réglage de CatBoost v8 par validation emboîtée (consignes communes § 6).

Pour chaque réglage et chaque année A = 2022, 2023, 2024 : entraîner <= A-2, arrêt anticipé
sur A-1, réentraîner <= A-1 avec ce nombre d'arbres, noter A. Critère : MAE moyenne des 3 ans ;
la RMSE et la pire heure ne doivent pas se dégrader nettement. Graine 42 pour trier.
Résultat du 28/12/2026 : depth 6, l2 3 retenu (confirmé avec les graines 123 et 456).

Usage : python catboost_v8_reglage.py            (tous les réglages, ~25 min)
Sortie : resultats/v8_consignes/reglage.csv (complété, une ligne par réglage x année x graine).
"""
import sys

import pandas as pd

import catboost_v8_consignes_communes as v8

REGLAGES = {
    "depth6_l2_30": dict(depth=6, l2_leaf_reg=30),      # ancien réglage (v3 à v7)
    "depth4_l2_30": dict(depth=4, l2_leaf_reg=30),
    "depth8_l2_30": dict(depth=8, l2_leaf_reg=30),
    "depth6_l2_3": dict(depth=6, l2_leaf_reg=3),
    "depth6_l2_100": dict(depth=6, l2_leaf_reg=100),
    "depth6_l2_30_rsm06": dict(depth=6, l2_leaf_reg=30, rsm=0.6),
}


def main(df=None, noms=None, graine=42):
    d, f, c = v8.donnees(df)
    an, base = d.index.year, dict(v8.REGLAGE)
    for nom in noms or REGLAGES:
        v8.REGLAGE.clear()
        v8.REGLAGE.update({**base, **REGLAGES[nom]})
        lignes = []
        for a in (2022, 2023, 2024):
            n = v8.entrainer(d[an <= a - 2], d[an == a - 1], f, c, graine).get_best_iteration() + 1
            m = v8.entrainer(d[an <= a - 1], None, f, c, graine, arbres=n)
            v = d[(an == a) & d["source_meteo"].ne("mesuree") & d[v8.RTE].notna()]
            s = v8.indicateurs(v[v8.CIBLE], pd.Series(m.predict(v[f]), index=v.index))
            lignes.append({"reglage": nom, "annee": a, "graine": graine, "arbres": n, **s})
            print(nom, a, n, f"MAE {s['MAE']:.0f}", flush=True)
        sortie = v8.SORTIE / "reglage.csv"
        ancien = pd.read_csv(sortie) if sortie.exists() else pd.DataFrame()
        pd.concat([ancien, pd.DataFrame(lignes)]).drop_duplicates(
            ["reglage", "annee", "graine"], keep="last").to_csv(sortie, index=False)


if __name__ == "__main__":
    main(noms=sys.argv[1:] or None)
