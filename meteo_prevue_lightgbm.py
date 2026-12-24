"""LightGBM et météo prévue : ce que change l'entraînement sur des prévisions.

Deux modèles, mêmes réglages que train_lightgbm.py :
  M : entraîné en météo mesurée (2016-2023) ;
  T : entraîné en météo mesurée jusqu'en 2021 puis prévue TIGGE 2022-2023
      (trous TIGGE comblés : Open-Meteo en 2024, mesurée avant ; aucune
      heure retirée).
Chacun est scoré sur 2024 avec trois météos : mesurée, prévue TIGGE (ECMWF)
et prévue Open-Meteo (table meteo_prevue de Neon), sur les MÊMES heures
(celles où les trois météos et la prévision RTE existent).
Arrêt anticipé sur 2024 en météo TIGGE pour les deux. 2025 n'est pas lue.

Lancer : .venv/bin/python meteo_prevue_lightgbm.py
Sortie : resultats/meteo_prevue_lightgbm.csv
"""

import warnings

import lightgbm as lgb
import pandas as pd

import train_lightgbm as tl

warnings.filterwarnings("ignore", category=UserWarning)


def ecart_meteo(a, b, nom):
    """Écart de température entre deux sources sur leurs heures communes."""
    i = a.index.intersection(b.index)
    d = (a.loc[i, "temperature_c"] - b.loc[i, "temperature_c"]).dropna()
    print(f"Température {nom} : écart moyen {d.mean():+.2f} °C, "
          f"écart absolu moyen {d.abs().mean():.2f} °C ({len(d)} h)")


def main():
    brut = tl.charger()
    brut = brut[brut.index.year <= 2024]          # 2025 = test, jamais lu ici
    tigge = tl.charger_meteo_tigge()
    openm = tl.charger_meteo_prevue()

    mes = brut[tl.COLS_METEO]
    for an in (2022, 2023, 2024):
        ecart_meteo(tigge[tigge.index.year == an], mes, f"TIGGE - mesurée {an}")
    ecart_meteo(openm, mes, "Open-Meteo - mesurée 2024")
    ecart_meteo(openm, tigge, "Open-Meteo - TIGGE 2024")

    jeux = {
        "mesuree": tl.preparer(brut.copy()),
        "tigge": tl.preparer(tl.avec_meteo_prevue(
            brut, tl.meteo_tigge_comblee(), annees=(2022, 2023, 2024),
            combler=True)),
        "openmeteo": tl.preparer(tl.avec_meteo_prevue(brut, openm)),
    }
    features, cat = jeux["mesuree"][1], jeux["mesuree"][2]
    d = {k: v[0] for k, v in jeux.items()}

    # Heures 2024 communes : les trois météos et la prévision RTE existent.
    communes = None
    for x in d.values():
        v = x[(x.index.year == 2024) & x["prevision_j1_mw"].notna()].index
        communes = v if communes is None else communes.intersection(v)
    print(f"\nHeures 2024 communes : {len(communes)}")

    valid_es = d["tigge"][d["tigge"].index.year == 2024]
    modeles = {}
    for nom, src in (("M (train mesurée)", "mesuree"),
                     ("T (train TIGGE 22-23)", "tigge")):
        train = d[src][d[src].index.year <= 2023]
        print(f"\n{nom} : {len(train)} lignes d'entraînement")
        m = lgb.LGBMRegressor(**tl.PARAMS)
        m.fit(train[features], train[tl.TARGET_COL],
              eval_set=[(valid_es[features], valid_es[tl.TARGET_COL])],
              categorical_feature=cat,
              callbacks=[lgb.early_stopping(100, verbose=False)])
        print(f"  arrêt à {m.best_iteration_} arbres")
        modeles[nom] = m

    y = d["mesuree"].loc[communes, tl.TARGET_COL]
    lignes = []
    for nom, m in modeles.items():
        for src in ("mesuree", "tigge", "openmeteo"):
            p = m.predict(d[src].loc[communes, features])
            lignes.append(dict(modele=nom, meteo_2024=src,
                               **tl.scores(y, pd.Series(p, index=communes))))
    for nom, col in (("RTE J-1", "prevision_j1_mw"),
                     ("Naïve 7 jours", "lag_168h")):
        lignes.append(dict(modele=nom, meteo_2024="-", **tl.scores(
            y, d["mesuree"].loc[communes, col])))
    res = pd.DataFrame(lignes)
    print("\n" + res.round(4).to_string(index=False))
    res.to_csv("resultats/meteo_prevue_lightgbm.csv", index=False)


if __name__ == "__main__":
    main()
