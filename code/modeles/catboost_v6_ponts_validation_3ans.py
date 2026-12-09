"""CatBoost v6 : est_pont jugé par la validation sur 3 ans (règle du groupe).

Même comparaison que catboost_v5_ponts.py (seule différence : la colonne est_pont), mais
la validation n'est plus seulement 2024 : comme dans le protocole commun (v3), on fait
3 plis et on garde la MOYENNE :
    entraîner 2012-2021 -> noter 2022 ;  2012-2022 -> noter 2023 ;  2012-2023 -> noter 2024.
Entraînement sur la météo MESURÉE ; 2022 et 2023 notés avec la mesurée (pas de prévue
avant 2024), 2024 avec la météo PRÉVUE sur les 8 339 heures qui en ont une.
Réglage fixe (depth 6, l2 30, retenu par v3 --sans-tempo), 3 graines (42, 7, 2025).
Le test 2025 n'est pas refait ici : il est dans resultats/v5_ponts/ (inchangé).

Ponts dans les plis : 3 en 2022, 2 en 2023, 2 en 2024 (7 jours).

Usage (Spyder, Exécuter, sans argument ; ~15 min sur 4 cœurs) :
    python code/modeles/catboost_v6_ponts_validation_3ans.py
Sorties dans code/modeles/resultats/v6_ponts_validation_3ans/ :
    par_pli.csv (1 ligne par essai x année x graine), resume.csv (moyenne des 3 ans)
"""
from __future__ import annotations

import itertools
import time
from pathlib import Path

import pandas as pd

import catboost_v3_meteo_prevue_cv as v3
from catboost_v5_ponts import ESSAIS, REGLAGE, scores_jours, verifier_ponts
from commun import CIBLE, REFERENCE_RTE, metriques

SORTIE = Path(__file__).resolve().parent / "resultats" / "v6_ponts_validation_3ans"


def main() -> None:
    verifier_ponts()
    mesuree, mixte, dispo = v3.charger_deux_bases()
    SORTIE.mkdir(parents=True, exist_ok=True)
    lignes = []
    for (nom, feats), annee, graine in itertools.product(ESSAIS.items(), v3.ANNEES_CV, v3.GRAINES):
        t0 = time.time()
        v3.FEATURES = feats
        train = v3.annees(mesuree, 2012, annee - 1)
        valid = v3.annees(mixte, annee, annee)
        if annee == 2024:
            valid = valid[dispo.reindex(valid.index)]
        m = v3.entrainer(train, valid, REGLAGE, graine)
        p = v3.predire(m, valid)
        res = {"essai": nom, "annee_valid": annee, "graine": graine,
               "arbres": m.get_best_iteration() + 1,
               "MAPE valid": metriques(valid[CIBLE], p)["MAPE_%"],
               "RMSE valid": metriques(valid[CIBLE], p)["RMSE_MW"],
               "jours de pont": int(valid["est_pont"].astype(bool).sum() // 24)}
        res.update(scores_jours(valid, p))
        res["MAPE RTE J-1"] = metriques(valid[CIBLE], valid[REFERENCE_RTE])["MAPE_%"]
        lignes.append(res)
        print(f"{nom:30s} {annee} graine {graine:4d} : {res['MAPE valid']:.3f} % | ponts "
              f"{res['MAPE ponts']:.2f} % ({time.time() - t0:.0f} s)", flush=True)
        pd.DataFrame(lignes).to_csv(SORTIE / "par_pli.csv", index=False)

    d = pd.DataFrame(lignes)
    par_annee = d.groupby(["essai", "annee_valid"], sort=False).mean(numeric_only=True)
    resume = par_annee.groupby("essai", sort=False).mean().drop(columns=["graine"])
    for a in v3.ANNEES_CV:
        resume[f"MAPE {a}"] = par_annee.xs(a, level="annee_valid")["MAPE valid"]
        resume[f"MAPE ponts {a}"] = par_annee.xs(a, level="annee_valid")["MAPE ponts"]
    resume.to_csv(SORTIE / "resume.csv")
    print("\nMoyenne des 3 années (3 graines) :\n", resume.round(3).T.to_string())


if __name__ == "__main__":
    main()
