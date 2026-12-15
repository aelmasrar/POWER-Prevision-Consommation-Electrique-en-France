"""CatBoost v2 : que devient le score si la température est une PRÉVISION ?

Le modèle utilise la température mesurée (connue après coup). En vrai, la veille,
on n'a qu'une prévision météo, qui se trompe d'environ 1 °C sur la moyenne France.
On simule cette erreur : on ajoute un bruit à la température de 2025, on recalcule
les moyennes 24 h et 72 h, et on regarde de combien la MAPE monte.

Bruit simulé (en °C), pour chaque niveau σ :
    erreur d'une heure = décalage du jour (même pour les 24 h du jour, σ × 0,8)
                       + petite erreur qui varie lentement d'heure en heure (σ × 0,6)
(une prévision qui se trompe se trompe en général toute la journée dans le même sens).
Chaque niveau est tiré 20 fois, on donne la moyenne et l'écart min-max.

Limites (à dire) : seule la température est bruitée (pas le vent ni le soleil) et
les moyennes 24 h / 72 h sont bruitées en entier alors qu'une partie est déjà mesurée
au moment de prévoir : le test est un peu pessimiste sur ce point, optimiste sur l'autre.

Usage (depuis le dossier POWER, avec le python de Spyder) :
    python code/modeles/catboost_v2_robustesse_meteo.py
Sorties : code/modeles/resultats/robustesse/robustesse_temperature.csv
          code/graphiques/figures/incertitude/i4_robustesse_temperature.png
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor

from catboost_v1_tempo_evenements import ESSAIS, PARAMS, pool
from commun import bloquer_sans_test_final, CIBLE, REFERENCE_RTE, ajouter_features_v0, charger_base, decouper, metriques

ICI = Path(__file__).resolve().parent
SORTIE = ICI / "resultats" / "robustesse"
FIGURES = ICI.parent / "graphiques" / "figures" / "incertitude"
FEATURES = ESSAIS["v0 + tous"]
SIGMAS = (0, 0.5, 1.0, 1.5, 2.0, 3.0)
TIRAGES = 20


def bruit(index: pd.DatetimeIndex, sigma: float, rng: np.random.Generator) -> np.ndarray:
    jours = index.tz_convert("Europe/Paris").normalize()
    codes, uniques = pd.factorize(jours)
    decalage = rng.normal(0, sigma * 0.8, len(uniques))[codes]
    rho = 0.95                                    # AR(1) heure par heure
    e = np.empty(len(index))
    e[0] = rng.normal(0, sigma * 0.6)
    eps = rng.normal(0, sigma * 0.6 * np.sqrt(1 - rho ** 2), len(index))
    for i in range(1, len(index)):
        e[i] = rho * e[i - 1] + eps[i]
    return decalage + e


def main() -> None:
    bloquer_sans_test_final("catboost_v2_robustesse_meteo.py")
    base = charger_base()
    base["temperature_c"] = base["temperature_c"].astype("float64")
    df = ajouter_features_v0(base)
    parties = decouper(df)
    m = CatBoostRegressor(**PARAMS)
    m.fit(pool(parties["train"], FEATURES), eval_set=pool(parties["valid"], FEATURES),
          use_best_model=True)
    test_idx = parties["test"].index
    y = parties["test"][CIBLE]
    rte = metriques(y, parties["test"][REFERENCE_RTE])["MAPE_%"]

    # Sensibilité « physique » : +1 °C partout en hiver, combien de MW en moins ?
    hiver = test_idx[test_idx.month.isin([1, 2, 12])]

    rng = np.random.default_rng(0)
    an = base.index.year == 2025
    lignes = []
    for s in SIGMAS:
        for k in range(TIRAGES if s > 0 else 1):
            b = base.copy()
            if s > 0:
                b.loc[an, "temperature_c"] = b.loc[an, "temperature_c"] + bruit(b.index[an], s, rng)
            d = ajouter_features_v0(b).loc[test_idx]
            p = m.predict(pool(d, FEATURES))
            err_t = (d["temperature_c"] - df.loc[test_idx, "temperature_c"])
            lignes.append({"sigma_C": s, "tirage": k,
                           "erreur_temp_moy_abs_C": float(err_t.abs().mean()),
                           **metriques(y, p)})
        r = pd.DataFrame(lignes)
        r = r[r.sigma_C == s]
        print(f"σ = {s:.1f} °C (erreur moyenne {r['erreur_temp_moy_abs_C'].mean():.2f} °C) : "
              f"MAPE {r['MAPE_%'].mean():.3f} % [{r['MAPE_%'].min():.3f} ; {r['MAPE_%'].max():.3f}]")
    res = pd.DataFrame(lignes)

    b = base.copy()
    b.loc[an, "temperature_c"] += 1.0
    d1 = ajouter_features_v0(b).loc[hiver]
    d0 = df.loc[hiver]
    delta = float(np.mean(m.predict(pool(d1, FEATURES)) - m.predict(pool(d0, FEATURES))))
    print(f"\n+1 °C partout en hiver 2025 : le modèle prévoit {delta:+.0f} MW en moyenne "
          f"(RTE annonce environ -2 400 MW par °C en hiver)")

    resume = res.groupby("sigma_C").agg(erreur_temp_C=("erreur_temp_moy_abs_C", "mean"),
                                        MAPE_moy=("MAPE_%", "mean"), MAPE_min=("MAPE_%", "min"),
                                        MAPE_max=("MAPE_%", "max"), RMSE_moy=("RMSE_MW", "mean"))
    resume["hausse_MAPE_pts"] = resume["MAPE_moy"] - resume.loc[0, "MAPE_moy"]
    resume["MAPE_RTE_J1"] = rte
    print(resume.round(3).to_string())
    SORTIE.mkdir(parents=True, exist_ok=True)
    res.to_csv(SORTIE / "robustesse_temperature_tirages.csv", index=False)
    resume.assign(sensibilite_hiver_MW_par_C=delta).to_csv(SORTIE / "robustesse_temperature.csv")

    import sys
    sys.path.insert(0, str(ICI.parent / "graphiques"))
    import outils_graphiques as og
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots()
    x = resume["erreur_temp_C"]
    ax.fill_between(x, resume["MAPE_min"], resume["MAPE_max"], color=og.CATBOOST, alpha=0.2, lw=0)
    ax.plot(x, resume["MAPE_moy"], color=og.CATBOOST, marker="o", label="CatBoost, température bruitée")
    ax.axhline(rte, color=og.RTE, ls="--", label="prévision RTE de la veille")
    ax.axvspan(0.5, 1.0, color=og.GRIS, alpha=0.12, lw=0)
    ax.text(0.75, ax.get_ylim()[0] + 0.05, "hypothèse : erreur\nd'une prévision J-1", ha="center",
            fontsize=11, color=og.ENCRE_2)
    ax.set_xlabel("erreur moyenne ajoutée sur la température (°C)")
    ax.set_ylabel("MAPE test 2025 (%)")
    ax.set_title("Score de CatBoost si la température était une prévision")
    ax.legend(loc="upper left")
    og.source(fig, f"Test 2025, {TIRAGES} tirages par niveau ; bande = min-max. Seule la température est bruitée.")
    fig.savefig(FIGURES / "i4_robustesse_temperature.png", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
