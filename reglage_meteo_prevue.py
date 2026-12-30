"""Recherche de paramètres LightGBM en météo PRÉVUE, validation glissante.

Plis : (<= 2021 -> 2022), (<= 2022 -> 2023), (<= 2023 -> 2024).
Modèle T : météo prévue TIGGE dans l'entraînement dès 2022 (trous comblés :
Open-Meteo en 2024, mesurée avant). Scores sur les heures avec une vraie
prévision et une prévision RTE (heures comblées en mesurée exclues).
2025 n'est jamais lue.

Validation EMBOÎTÉE (24/12/2026) : pour noter l'année A, l'arrêt anticipé se
fait sur A-1 (entraînement <= A-2), puis le modèle est réentraîné sur <= A-1
avec ce nombre d'arbres et noté sur A, jamais regardée avant. Limite : pour
noter 2022, l'arrêt se fait sur 2021, en météo mesurée.
Erreur = réel - prédiction (convention d'équipe).

Chaque réglage modifie train_lightgbm.PARAMS. Règle : on garde un réglage
s'il améliore la MAE moyenne des trois années, sans dégrader nettement le
RMSE ni la pire heure (erreur_max).

Lancer : .venv/bin/python reglage_meteo_prevue.py
         .venv/bin/python reglage_meteo_prevue.py --graines 0 1 2 reference lambda_30
           (réglages choisis, répétés avec plusieurs graines)
Sorties : resultats/reglage_meteo_prevue_emboitee.csv (une ligne par réglage et pli),
          resultats/reglage_meteo_prevue_emboitee_graines.csv (avec --graines)
(les anciens CSV sans « _emboitee » gardent l'ancienne méthode)
"""

import sys
import time
import warnings

import lightgbm as lgb
import pandas as pd

import train_lightgbm as tl

warnings.filterwarnings("ignore")
PLIS = [(2021, 2022), (2022, 2023), (2023, 2024)]
SORTIE = "resultats/reglage_meteo_prevue_emboitee.csv"
REGLAGES = {
    "reference": {},
    "sans_lineaire": dict(linear_tree=False),
    "lambda_30": dict(linear_lambda=30.0),
    "lambda_300": dict(linear_lambda=300.0),
    "lambda_1000": dict(linear_lambda=1000.0),
    "feuilles_15": dict(num_leaves=15),
    "feuilles_63": dict(num_leaves=63),
    "min_200": dict(min_child_samples=200),
    "min_400": dict(min_child_samples=400),
    "min_1600": dict(min_child_samples=1600),
    "col_04": dict(colsample_bytree=0.4),
    "col_08": dict(colsample_bytree=0.8),
    "pas_003": dict(learning_rate=0.03),
    "sans_lin_63_100": dict(linear_tree=False, num_leaves=63,
                            min_child_samples=100),
    "lambda_30_min_800": dict(linear_lambda=30.0, min_child_samples=800),
}


def lire_arguments():
    """--graines g1 g2 ... puis noms de réglages (tous par défaut)."""
    args, graines = sys.argv[1:], [tl.PARAMS["random_state"]]
    if args[:1] == ["--graines"]:
        args, graines = args[1:], []
        while args and args[0].isdigit():
            graines.append(int(args.pop(0)))
    noms = args or [n for n in REGLAGES if n != "lambda_30_min_800"]
    return noms, graines


def main():
    noms, graines = lire_arguments()
    sortie = SORTIE if len(graines) == 1 else \
        SORTIE.replace(".csv", "_graines.csv")
    brut = tl.charger()
    brut = brut[brut.index.year <= 2024]
    prevue = tl.meteo_tigge_comblee()
    vraie = prevue.index
    df, features, cat = tl.preparer(tl.avec_meteo_prevue(
        brut, prevue, annees=(2022, 2023, 2024), combler=True))

    plis = []
    for fin, an in PLIS:
        va = df[df.index.year == an]
        h = va.index[va.index.isin(vraie) & va["prevision_j1_mw"].notna()]
        arret = df[df.index.year == fin]          # année d'arrêt anticipé
        plis.append((fin, an, df[df.index.year <= fin - 1], arret,
                     df[df.index.year <= fin], va, h))

    lignes = []
    for nom, graine in [(n, g) for n in noms for g in graines]:
        modif = REGLAGES[nom]
        for fin, an, tr0, arret, tr, va, h in plis:
            t0 = time.time()
            params = {**tl.PARAMS, **modif, "random_state": graine}
            # 1) nombre d'arbres choisi sur l'année d'avant
            m0 = lgb.LGBMRegressor(**params)
            m0.fit(tr0[features], tr0[tl.TARGET_COL],
                   eval_set=[(arret[features], arret[tl.TARGET_COL])],
                   categorical_feature=cat,
                   callbacks=[lgb.early_stopping(100, verbose=False)])
            n = max(m0.best_iteration_, 1)
            # 2) réentraîné jusqu'à l'année d'avant, noté sur l'année suivante
            m = lgb.LGBMRegressor(**{**params, "n_estimators": n})
            m.fit(tr[features], tr[tl.TARGET_COL], categorical_feature=cat)
            s = tl.scores(va.loc[h, tl.TARGET_COL],
                          m.predict(va.loc[h, features]))
            lignes.append(dict(reglage=nom, graine=graine, validation=an,
                               arbres=n, minutes=(time.time() - t0) / 60,
                               **s))
            print(f"{nom:18s} g{graine:<3d} {an}  MAE {s['mae']:5.0f}  RMSE {s['rmse']:5.0f}"
                  f"  max {s['erreur_max']:5.0f}  biais {s['biais']:+6.0f}"
                  f"  {n:5d} arbres", flush=True)
        pd.DataFrame(lignes).to_csv(sortie, index=False)

    r = pd.DataFrame(lignes)
    for crit in ("mae", "rmse", "erreur_max"):
        rte = {an: tl.scores(va.loc[h, tl.TARGET_COL],
                             va.loc[h, "prevision_j1_mw"])[crit]
               for _, an, _, _, _, va, h in plis}
        t = r.pivot_table(index="reglage", columns="validation",
                          values=crit, aggfunc="mean")
        t["moyenne"] = t.mean(axis=1)
        t.loc["RTE J-1"] = list(rte.values()) + [sum(rte.values()) / 3]
        print(f"\n{crit.upper()} (MW) par année, moyenne sur les graines, triée :")
        print(t.sort_values("moyenne").round(0).to_string())
    if len(graines) > 1:
        e = r.groupby(["reglage", "validation"])["mae"].agg(["min", "max"])
        print("\nMAE min / max selon la graine :")
        print(e.unstack().round(0).to_string())


if __name__ == "__main__":
    main()
