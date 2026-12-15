"""CatBoost v5 : est-ce que la variable est_pont améliore les prévisions ?

Comparaison à protocole identique (celui du groupe, v3 sans Tempo) :
  - 35 variables de v3 sans Tempo, réglage retenu par la validation 3 ans (depth 6, l2 30) ;
  - entraînement 2012-2023 sur la météo MESURÉE, validation 2024 et test 2025 sur la météo
    PRÉVUE (2024 noté sur les 8 339 heures qui ont une prévision) ;
  - test 2025 (et après réentraînement sur 2012-2024) SEULEMENT si TEST_FINAL = True dans
    commun.py ; sinon 2025 n'est pas lu. Pour juger un essai : catboost_v6 (validation 3 ans) ;
  - 3 graines (42, 7, 2025), moyenne.
Seule différence entre les deux essais : la colonne est_pont (vue v_ponts, script
code/donnees/12_ajouter_ponts.py).

En plus du score global, on note l'erreur sur les jours de pont, sur les autres jours ouvrés
et l'erreur moyenne par jour (prévu - réel) sur les ponts, car ils ne font que 7 jours sur
2024-2025 : le score global bouge peu même si les ponts sont bien mieux prévus.

Usage (depuis le dossier POWER, avec le python de Spyder ; environ 15 min sur 4 cœurs) :
    python code/modeles/catboost_v5_ponts.py
Il faut une base qui contient est_pont : le script relit Neon une fois (charger_base(rafraichir=True))
si le cache n'a pas la colonne.
Sorties dans code/modeles/resultats/v5_ponts/ : par_graine.csv, resume.csv, ponts_par_jour.csv
"""
from __future__ import annotations

import itertools
import time
from pathlib import Path

import pandas as pd

import catboost_v3_meteo_prevue_cv as v3
from catboost_v1_tempo_evenements import TEMPO
from commun import CIBLE, REFERENCE_RTE, TEST_FINAL, metriques

SORTIE = Path(__file__).resolve().parent / "resultats" / "v5_ponts"
REGLAGE = {"depth": 6, "l2_leaf_reg": 30}          # choisi par v3 --sans-tempo
SANS = [f for f in v3.ESSAIS["v0 + tous"] if f not in TEMPO]    # 35 variables
ESSAIS = {"sans est_pont (v3 sans Tempo)": SANS, "avec est_pont": SANS + ["est_pont"]}


def verifier_ponts():
    """Recharge Neon si le cache est ancien (sans est_pont)."""
    import commun
    base = commun.charger_base()
    if "est_pont" not in base.columns:
        print("Le cache n'a pas est_pont : relecture de Neon.")
        commun.charger_base(rafraichir=True)


def scores_jours(d: pd.DataFrame, p) -> dict:
    """MAPE sur les ponts / autres jours ouvrés, et biais moyen des ponts (MW)."""
    pont = d["est_pont"].astype(bool).to_numpy()
    ouvre = (d["est_jour_ouvre"].astype(bool).to_numpy()) & ~pont
    err = pd.Series(p, index=d.index) - d[CIBLE]
    return {"MAPE ponts": metriques(d[CIBLE][pont], p[pont])["MAPE_%"],
            "MAPE autres jours ouvrés": metriques(d[CIBLE][ouvre], p[ouvre])["MAPE_%"],
            "biais ponts MW": float(err[pont].mean())}


def main() -> None:
    verifier_ponts()
    mesuree, mixte, dispo = v3.charger_deux_bases()
    SORTIE.mkdir(parents=True, exist_ok=True)
    train = v3.annees(mesuree, 2012, 2023)
    trva = v3.annees(mesuree, 2012, 2024)
    v24 = v3.annees(mixte, 2024, 2024)
    v24 = v24[dispo.reindex(v24.index)]
    t25 = v3.annees(mixte, 2025, 2025)                  # vide sans TEST_FINAL
    parties = [("train 2012-2023", train), ("valid 2024", v24)]
    if TEST_FINAL:
        parties.append(("test 2025", t25))
    print(f"Ponts : {int(train['est_pont'].sum() / 24)} j env. dans le train, "
          f"{v24['est_pont'].sum()} h en 2024")

    lignes, jours = [], []
    for (nom, feats), graine in itertools.product(ESSAIS.items(), v3.GRAINES):
        t0 = time.time()
        v3.FEATURES = feats                           # utilisé par v3.entrainer / v3.predire
        m = v3.entrainer(train, v24, REGLAGE, graine)
        arbres = m.get_best_iteration() + 1
        res = {"essai": nom, "graine": graine, "arbres": arbres}
        for partie, d in parties:
            p = v3.predire(m, d)
            s = metriques(d[CIBLE], p)
            res[f"MAPE {partie}"], res[f"RMSE {partie}"] = s["MAPE_%"], s["RMSE_MW"]
            if partie != "train 2012-2023":
                for k, v in scores_jours(d, p).items():
                    res[f"{k} {partie}"] = v
                e = (pd.Series(p, index=d.index) - d[CIBLE])[d["est_pont"].astype(bool)]
                jour = pd.to_datetime(d.loc[e.index, "heure_locale"]).dt.date
                for j, v in e.groupby(jour.values).mean().items():
                    jours.append({"essai": nom, "graine": graine, "jour": j, "erreur_MW": v})
        texte = (f"{nom:30s} graine {graine:4d} : valid {res['MAPE valid 2024']:.3f} %"
                 f" | ponts 2024 {res['MAPE ponts valid 2024']:.2f} %")
        if TEST_FINAL:
            n = int(round(arbres * len(trva) / len(train)))
            m2 = v3.entrainer(trva, None, REGLAGE, graine, iterations=n)
            p2 = v3.predire(m2, t25)
            res["MAPE test 2025 (réentr. 2012-2024)"] = metriques(t25[CIBLE], p2)["MAPE_%"]
            res["MAPE ponts test 2025 (réentr.)"] = scores_jours(t25, p2)["MAPE ponts"]
            texte += (f" | test 2025 {res['MAPE test 2025']:.3f} %, réentr. "
                      f"{res['MAPE test 2025 (réentr. 2012-2024)']:.3f} %, ponts 2025 "
                      f"{res['MAPE ponts test 2025']:.2f} %")
        lignes.append(res)
        print(f"{texte} ({time.time() - t0:.0f} s)", flush=True)
        pd.DataFrame(lignes).to_csv(SORTIE / "par_graine.csv", index=False)

    fin = pd.DataFrame(lignes)
    resume = fin.groupby("essai", sort=False).mean(numeric_only=True).drop(columns="graine")
    for partie, d in parties[1:]:
        resume.loc["RTE J-1", f"MAPE {partie}"] = metriques(d[CIBLE], d[REFERENCE_RTE])["MAPE_%"]
        resume.loc["RTE J-1", f"biais ponts MW {partie}"] = float(
            (d[REFERENCE_RTE] - d[CIBLE])[d["est_pont"].astype(bool)].mean())
    resume.to_csv(SORTIE / "resume.csv")
    print("\nMoyenne sur 3 graines :\n", resume.round(3).T.to_string())

    pj = (pd.DataFrame(jours).groupby(["jour", "essai"])["erreur_MW"].mean()
          .unstack("essai").round(0))
    pj.to_csv(SORTIE / "ponts_par_jour.csv")
    print("\nErreur moyenne par jour de pont (prévu - réel, MW) :\n", pj.to_string())


if __name__ == "__main__":
    main()
