"""LightGBM évalué sur 2024 avec la météo PRÉVUE la veille (projet POWER).

Le modèle s'entraîne sur la météo mesurée (<= 2023). Pour la validation 2024,
on remplace la météo mesurée par la prévision Open-Meteo de la veille
(`donnees/base/meteo_prevue_horaire.parquet`, fichier de Hugo, hors Git,
produit par code/donnees/10_meteo_prevue.py). C'est la seule comparaison
équitable avec RTE, qui ne connaît pas non plus la météo du lendemain.

Les températures lissées (24 h, 72 h) sont recalculées sur une série
« mesurée jusqu'au 31/12/2023, prévue ensuite » : en 2024, toute la fenêtre
vient de la prévision (hypothèse prudente : en vrai, les heures déjà passées
au moment de la prévision seraient mesurées).

Deux versions :
  A. modèle officiel (arrêt anticipé sur 2024 mesurée), prédit avec la prévue ;
  B. arrêt anticipé sur 2024 prévue (cohérent si la validation est en prévue).
Scores sur les heures où conso, prévision RTE et météo prévue existent.
2025 n'est pas touchée.

Lancer :  python evaluer_meteo_prevue.py
"""

import os

import lightgbm as lgb
import numpy as np
import pandas as pd

import train_lightgbm as base

PREVUE = "donnees/base/meteo_prevue_horaire.parquet"
CACHE = os.environ.get("CACHE_BASE")
METEO = ["temperature_c", "humidite_pct", "vent_ms", "rayonnement_wm2",
         "ensoleillement_min", "precipitation_mm"]


def charger():
    if CACHE and os.path.exists(CACHE):
        return pd.read_pickle(CACHE)
    df = base.charger()
    if CACHE:
        df.to_pickle(CACHE)
    return df


def version_prevue(brut, prevue):
    """Copie de la base où la météo de 2024 est remplacée par la prévue."""
    d = brut.copy()
    a_remplacer = d.index.year >= 2024
    p = prevue.reindex(d.index[a_remplacer])
    for col in METEO:
        d.loc[a_remplacer, col] = p[col].values
    return d, p.notna().all(axis=1)


def entrainer(train, valid, features, cat):
    m = lgb.LGBMRegressor(**base.PARAMS)
    m.fit(train[features], train[base.TARGET_COL],
          eval_set=[(valid[features], valid[base.TARGET_COL])],
          categorical_feature=cat,
          callbacks=[lgb.early_stopping(100, verbose=False)])
    return m


def ligne(nom, y, p):
    s = base.scores(y, p)
    print(f"{nom:34s} MAE {s['mae']:6.0f}  RMSE {s['rmse']:6.0f}  "
          f"MAPE {s['mape']:5.2f} %  biais {s['biais']:+6.0f}  (n={s['n']})")
    return s


def main():
    brut = charger()
    prevue = (pd.read_parquet(PREVUE).xs("FR", level="code_region")
              .sort_index())
    prevue.index = pd.to_datetime(prevue.index, utc=True)

    # Erreur de la prévision météo elle-même, France, 2024.
    obs = brut.loc[brut.index.year == 2024, METEO]
    pv = prevue.reindex(obs.index)
    print("Erreur de la météo prévue la veille, France 2024 (MAE / biais) :")
    for col in METEO:
        e = (pv[col] - obs[col]).dropna()
        print(f"  {col:20s} {e.abs().mean():7.2f}  {e.mean():+7.2f}  "
              f"({len(e)} h)")
    t = (pv["temperature_c"] - obs["temperature_c"]).dropna()
    hiver = t[t.index.month.isin([12, 1, 2])]
    print(f"  température en hiver : MAE {hiver.abs().mean():.2f} °C")

    # Base mesurée (officielle) et base où 2024 est en météo prévue.
    d_mes, features, cat = base.preparer(brut.copy())
    brut_pv, ok_pv = version_prevue(brut, prevue)
    print("\n(préparation de la version météo prévue)")
    d_pv, _, _ = base.preparer(brut_pv)

    train = d_mes[d_mes.index.year <= 2023]
    v_mes = d_mes[d_mes.index.year == 2024]
    v_pv = d_pv[d_pv.index.year == 2024]
    # Mêmes heures partout : conso, prévision RTE et météo prévue présentes.
    heures = (v_mes.index[v_mes["prevision_j1_mw"].notna()]
              .intersection(v_pv.index)
              .intersection(ok_pv.index[ok_pv.values]))
    print(f"\nHeures comparées : {len(heures)} "
          f"(météo prévue manquante sur {int((~ok_pv).sum())} h de 2024)")

    print("\nModèle A : arrêt anticipé sur 2024 mesurée (modèle officiel)")
    m_a = entrainer(train, v_mes, features, cat)
    print(f"  arrêt à {m_a.best_iteration_} arbres")
    print("Modèle B : arrêt anticipé sur 2024 prévue")
    m_b = entrainer(train, v_pv, features, cat)
    print(f"  arrêt à {m_b.best_iteration_} arbres")

    y = v_mes.loc[heures, base.TARGET_COL]
    print("\n" + "=" * 90)
    print("VALIDATION 2024, mêmes heures")
    print("=" * 90)
    res = {
        "A, météo mesurée (optimiste)": ligne(
            "A, météo mesurée (optimiste)", y,
            m_a.predict(v_mes.loc[heures, features])),
        "A, météo prévue la veille": ligne(
            "A, météo prévue la veille", y,
            m_a.predict(v_pv.loc[heures, features])),
        "B, météo prévue la veille": ligne(
            "B, météo prévue la veille", y,
            m_b.predict(v_pv.loc[heures, features])),
        "RTE J-1": ligne("RTE J-1", y, v_mes.loc[heures, "prevision_j1_mw"]),
    }
    print("=" * 90)

    # Par saison : où la prévision météo coûte le plus.
    mois = heures.tz_convert("Europe/Paris").month
    p_mes = m_a.predict(v_mes.loc[heures, features])
    p_pv = m_a.predict(v_pv.loc[heures, features])
    rte = v_mes.loc[heures, "prevision_j1_mw"].values
    tab = pd.DataFrame({"mesuree": np.abs(p_mes - y.values),
                        "prevue": np.abs(p_pv - y.values),
                        "rte": np.abs(rte - y.values)}, index=heures)
    saison = np.select([np.isin(mois, [12, 1, 2]), np.isin(mois, [3, 4, 5]),
                        np.isin(mois, [6, 7, 8])],
                       ["hiver", "printemps", "été"], "automne")
    print("\nMAE par saison (modèle A, MW) :")
    print(tab.groupby(saison).mean().round(0).to_string())
    return res


if __name__ == "__main__":
    main()
