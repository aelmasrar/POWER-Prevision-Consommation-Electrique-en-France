"""Réglage du LightGBM RÉGIONAL en météo PRÉVUE, validation glissante.

Plis : (<= 2021 -> 2022), (<= 2022 -> 2023), (<= 2023 -> 2024).
Météo : mesurée jusqu'en 2021, prévue TIGGE 2022-2024 (trous : Open-Meteo
en 2024, mesurée avant). Arrêt anticipé sur l'année validée. Score : MAE de
la SOMME des 12 régions contre la conso nationale, sur les heures où les 12
régions ont une vraie prévision et où RTE J-1 existe. 2025 n'est jamais lue.
Grille : min_child_samples 400 / 800 / 1600, num_leaves 31 / 63,
linear_tree oui / non (le reste = train_lightgbm.PARAMS).
Règle : on garde un réglage s'il améliore la MAE moyenne des 3 ans et, si
possible, chaque année.

Lancer :
  .venv/bin/python reglage_regional_meteo_prevue.py --archi global
  .venv/bin/python reglage_regional_meteo_prevue.py --archi global \\
      --graines 0 1 --reglages lin_m800_f31 lin_m1600_f31
Sorties :
  resultats/reglage_regional_meteo_prevue.csv  (une ligne par réglage,
      graine, pli ; ajoutée au fil de l'eau)
  resultats/reglage_regional_predictions/<archi>_<reglage>_g<graine>_<an>.parquet
      (prédictions de la somme, pour la comparaison normaux / linéaires)
"""

import argparse
import os
import time

import pandas as pd

import lightgbm_regional_meteo_prevue as reg
import train_lightgbm as tl

PLIS = [(2021, 2022), (2022, 2023), (2023, 2024)]
SORTIE = "resultats/reglage_regional_meteo_prevue.csv"
DOSSIER = "resultats/reglage_regional_predictions"
TABLE = os.environ.get("TABLE_REGIONALE",
                       "resultats/reglage_regional_predictions/table.pkl")


def reglages():
    g = {}
    for lin in (True, False):
        for m in (400, 800, 1600):
            for f in (31, 63):
                g[f"{'lin' if lin else 'norm'}_m{m}_f{f}"] = dict(
                    linear_tree=lin, min_child_samples=m, num_leaves=f)
    return g


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--archi", default="global", choices=["global", "par_region"])
    a.add_argument("--graines", nargs="*", type=int, default=[42])
    a.add_argument("--reglages", nargs="*", default=None)
    a.add_argument("--plis", nargs="*", type=int, default=[2022, 2023, 2024])
    args = a.parse_args()
    grille = reglages()
    noms = args.reglages or list(grille)

    os.makedirs(DOSSIER, exist_ok=True)
    if os.path.exists(TABLE):
        t, feats, cat, base = pd.read_pickle(TABLE)
    else:
        t, feats, cat, base = reg.construire()
        pd.to_pickle((t, feats, cat, base), TABLE)
    fn = reg.predire_global if args.archi == "global" else reg.predire_par_region
    plis = [(f, an) for f, an in PLIS if an in args.plis]
    heures = {an: reg.heures_notees(t, base, an) for _, an in plis}

    deja = pd.read_csv(SORTIE) if os.path.exists(SORTIE) else pd.DataFrame()
    for nom in noms:
        for g in args.graines:
            for fin, an in plis:
                if len(deja) and ((deja.archi == args.archi) & (deja.reglage == nom)
                                  & (deja.graine == g) & (deja.validation == an)).any():
                    continue
                t0 = time.time()
                params = {**tl.PARAMS, **grille[nom], "random_state": g}
                p, n = fn(t, feats, cat, fin, an, params)
                h = heures[an]
                somme = reg.large(p).loc[h].sum(axis=1)
                y = base.loc[h, tl.TARGET_COL]
                s = reg.indicateurs(y, somme)
                ligne = dict(archi=args.archi, reglage=nom, graine=g,
                             validation=an, arbres=n,
                             minutes=(time.time() - t0) / 60,
                             **{k: s[k] for k in ("mae", "rmse", "mape", "biais",
                                                  "pire_heure", "pire_jour", "n")})
                deja = pd.concat([deja, pd.DataFrame([ligne])], ignore_index=True)
                deja.to_csv(SORTIE, index=False)
                somme.rename("p").to_frame().to_parquet(
                    f"{DOSSIER}/{args.archi}_{nom}_g{g}_{an}.parquet")
                print(f"{args.archi} {nom:14s} g{g:<3d} {an}  MAE {s['mae']:5.0f}"
                      f"  RMSE {s['rmse']:5.0f}  biais {s['biais']:+6.0f}"
                      f"  {n:6.0f} arbres  {ligne['minutes']:.1f} min",
                      flush=True)

    d = deja[(deja.archi == args.archi) & deja.reglage.isin(noms)]
    tab = d.pivot_table(index="reglage", columns="validation", values="mae")
    tab["moyenne"] = tab.mean(axis=1)
    print("\nMAE (MW) de la somme des régions, moyenne sur les graines :")
    print(tab.sort_values("moyenne").round(0).to_string())


if __name__ == "__main__":
    main()
