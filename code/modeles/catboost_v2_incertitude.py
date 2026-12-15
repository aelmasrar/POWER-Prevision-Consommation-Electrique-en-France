"""CatBoost v2 : prévision avec une fourchette d'incertitude (intervalle 10-90 %).

Idée : au lieu d'UN chiffre (la valeur la plus probable), CatBoost donne TROIS
prévisions pour chaque heure, avec la fonction de perte MultiQuantile :
    q10 : valeur basse  (la vraie conso ne devrait être en dessous que 10 % du temps)
    q50 : valeur du milieu (la médiane, sert de prévision « centrale »)
    q90 : valeur haute  (dépassée seulement 10 % du temps)
Entre q10 et q90 on devrait donc trouver la vraie conso 80 % du temps.

Même découpage et mêmes variables que CatBoost v1 « v0 + tous » :
train 2012-2023, arrêt anticipé sur 2024, score sur 2025.

Deux versions de la fourchette sont comparées sur 2025 :
  1. brute     : q10 et q90 tels que CatBoost les sort ;
  2. calibrée  : q10 abaissé d'une marge en MW et q90 relevé d'une autre marge,
                 choisies sur 2024 pour qu'on y ait exactement 10 % des heures sous
                 la fourchette et 10 % au-dessus (méthode « conformal quantile
                 regression », version à deux marges). 2025 n'est pas touché pour
                 choisir les marges : c'est un vrai test.

Pourquoi calibrer : sur les années d'entraînement, CatBoost colle trop aux données
(MAPE 1,1 % contre 1,5 % en 2024), donc la fourchette apprise est trop étroite pour
des années qu'il n'a jamais vues.

Usage (depuis le dossier POWER, avec le python de Spyder) :
    python code/modeles/catboost_v2_incertitude.py
Sorties :
    code/modeles/resultats/incertitude/  predictions_2024_2025.parquet,
        couverture.csv (global), couverture_par_type_2025.csv, scores.csv
    code/graphiques/figures/incertitude/ i1 à i3 (PNG 16:9)
"""
from __future__ import annotations

import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor

from catboost_v1_tempo_evenements import ESSAIS, PARAMS, pool
from commun import bloquer_sans_test_final, CIBLE, REFERENCE_RTE, ajouter_features_v0, charger_base, decouper, metriques

ICI = Path(__file__).resolve().parent
SORTIE = ICI / "resultats" / "incertitude"
FIGURES = ICI.parent / "graphiques" / "figures" / "incertitude"
FEATURES = ESSAIS["v0 + tous"]
ALPHAS = (0.1, 0.5, 0.9)
CIBLE_COUVERTURE = 0.80

PARAMS_MQ = {**PARAMS,
             "loss_function": f"MultiQuantile:alpha={','.join(map(str, ALPHAS))}",
             "iterations": 8000, "learning_rate": 0.05, "depth": 6, "l2_leaf_reg": 10}
# Profondeur 6 et l2 = 10 (au lieu de 8 et 3) : essai fait le 24/11, MAPE de la médiane
# 1,53 % au lieu de 1,61 % et fourchette un peu mieux répartie selon les jours.


# ----------------------------------------------------------------- types de jours
def types_de_jour(d: pd.DataFrame) -> pd.Series:
    """Étiquette de chaque heure pour l'analyse (PAS une variable du modèle).

    pont : jour ouvré coincé entre un jour férié et un week-end (ex. vendredi
    après l'Ascension). Calculé ici seulement pour regarder la fourchette ;
    la vraie colonne « pont » est à créer dans les features du groupe.
    """
    jour = pd.to_datetime(d["heure_locale"]).dt.normalize()
    cal = (d.assign(jour=jour.values).groupby("jour")
           [["est_ferie", "est_weekend", "temperature_c", "tempo_couleur"]]
           .agg({"est_ferie": "max", "est_weekend": "max", "temperature_c": "mean",
                 "tempo_couleur": "first"}))
    cal = cal.asfreq("D")
    off = (cal["est_ferie"].fillna(0) + cal["est_weekend"].fillna(0)) > 0
    ferie = cal["est_ferie"].fillna(0) > 0
    we = cal["est_weekend"].fillna(0) > 0
    pont = ~off & ((ferie.shift(1, fill_value=False) & we.shift(-1, fill_value=False))
                   | (we.shift(1, fill_value=False) & ferie.shift(-1, fill_value=False)))
    t = pd.Series("jour ouvré", index=cal.index)
    t[we] = "week-end"
    t[ferie] = "jour férié"
    t[pont] = "pont"
    t[(t == "jour ouvré") & (cal["temperature_c"] < 3)] = "jour ouvré froid (< 3 °C)"
    noel = (cal.index.month == 12) & (cal.index.day >= 24) | (cal.index.month == 1) & (cal.index.day <= 2)
    t[noel] = "Noël - jour de l'an"
    return pd.Series(t.reindex(jour).values, index=d.index)


# ----------------------------------------------------------------- mesures
def couverture(reel, bas, haut) -> dict[str, float]:
    reel, bas, haut = map(np.asarray, (reel, bas, haut))
    return {"couverture_%": float(np.mean((reel >= bas) & (reel <= haut)) * 100),
            "sous_q10_%": float(np.mean(reel < bas) * 100),
            "au_dessus_q90_%": float(np.mean(reel > haut) * 100),
            "largeur_moy_MW": float(np.mean(haut - bas)),
            "largeur_mediane_MW": float(np.median(haut - bas))}


def pinball(reel, q, a) -> float:
    e = np.asarray(reel) - np.asarray(q)
    return float(np.mean(np.maximum(a * e, (a - 1) * e)))


def main() -> None:
    bloquer_sans_test_final("catboost_v2_incertitude.py")
    df = ajouter_features_v0(charger_base())
    parties = decouper(df)
    pools = {k: pool(parties[k], FEATURES) for k in parties}

    t0 = time.time()
    m = CatBoostRegressor(**PARAMS_MQ)
    m.fit(pools["train"], eval_set=pools["valid"], use_best_model=True)
    print(f"Entraînement MultiQuantile : {time.time() - t0:.0f} s, "
          f"meilleure itération {m.get_best_iteration()}")

    q = {}
    for k in ("train", "valid", "test"):
        p = np.sort(m.predict(pools[k]), axis=1)       # évite q10 > q50 (croisement rare)
        q[k] = pd.DataFrame(p, index=parties[k].index, columns=["q10", "q50", "q90"])

    # Marges de calibration choisies sur 2024 : de combien la vraie valeur passe
    # sous q10 (ou au-dessus de q90), négatif si elle est dedans. On prend, de
    # chaque côté, la valeur dépassée par 10 % des heures de 2024.
    v, yv = q["valid"], parties["valid"][CIBLE]
    n = len(yv)
    niveau = min(1.0, np.ceil((n + 1) * (1 - (1 - CIBLE_COUVERTURE) / 2)) / n)
    marge_bas = float(np.quantile(v["q10"] - yv, niveau))
    marge_haut = float(np.quantile(yv - v["q90"], niveau))
    print(f"Marges de calibration (2024) : q10 abaissé de {marge_bas:+.0f} MW, "
          f"q90 relevé de {marge_haut:+.0f} MW")
    for k in q:
        q[k]["bas_cal"] = q[k]["q10"] - marge_bas
        q[k]["haut_cal"] = q[k]["q90"] + marge_haut

    lignes, scores = [], []
    for k in ("train", "valid", "test"):
        y = parties[k][CIBLE]
        for version, (b, h) in {"brute": ("q10", "q90"), "calibrée": ("bas_cal", "haut_cal")}.items():
            lignes.append({"partie": k, "fourchette": version, **couverture(y, q[k][b], q[k][h])})
        scores.append({"partie": k, "modele": "CatBoost q50", **metriques(y, q[k]["q50"]),
                       **{f"pinball_q{int(a*100)}": pinball(y, q[k][c], a)
                          for a, c in zip(ALPHAS, ("q10", "q50", "q90"))}})
        if k != "train":
            scores.append({"partie": k, "modele": "RTE J-1",
                           **metriques(y, parties[k][REFERENCE_RTE])})
    cov = pd.DataFrame(lignes)
    scores = pd.DataFrame(scores)
    print("\nCouverture de la fourchette (objectif 80 %) :")
    print(cov.round(1).to_string(index=False))
    print("\nScores de la prévision centrale q50 :")
    print(scores[["partie", "modele", "MAPE_%", "RMSE_MW"]].round(3).to_string(index=False))

    # Par type de jour, sur 2025
    test, qt = parties["test"], q["test"]
    types = types_de_jour(test)
    par_type = []
    for t_, idx in types.groupby(types).groups.items():
        y = test.loc[idx, CIBLE]
        par_type.append({"type_de_jour": t_, "n_heures": len(idx),
                         "MAPE_q50_%": metriques(y, qt.loc[idx, "q50"])["MAPE_%"],
                         **{f"{k}_brute": v_ for k, v_ in couverture(y, qt.loc[idx, "q10"], qt.loc[idx, "q90"]).items()
                            if k in ("couverture_%", "largeur_moy_MW")},
                         **{f"{k}_calibree": v_ for k, v_ in couverture(y, qt.loc[idx, "bas_cal"], qt.loc[idx, "haut_cal"]).items()
                            if k in ("couverture_%", "largeur_moy_MW")}})
    par_type = pd.DataFrame(par_type).sort_values("largeur_moy_MW_brute")
    print("\nPar type de jour (2025) :")
    print(par_type.round(1).to_string(index=False))

    # Largeur selon l'heure et le mois (2025)
    loc = pd.to_datetime(test["heure_locale"])
    larg = qt["haut_cal"] - qt["bas_cal"]
    par_heure = larg.groupby(loc.dt.hour.values).mean()
    par_mois = larg.groupby(loc.dt.month.values).mean()
    cov_mois = (((test[CIBLE] >= qt["bas_cal"]) & (test[CIBLE] <= qt["haut_cal"]))
                .groupby(loc.dt.month.values).mean() * 100)

    SORTIE.mkdir(parents=True, exist_ok=True)
    cov.to_csv(SORTIE / "couverture.csv", index=False)
    par_type.to_csv(SORTIE / "couverture_par_type_2025.csv", index=False)
    scores.to_csv(SORTIE / "scores.csv", index=False)
    pd.DataFrame({"marge_bas_MW": [marge_bas], "marge_haut_MW": [marge_haut]}) \
        .to_csv(SORTIE / "marges_calibration_2024.csv", index=False)
    pd.DataFrame({"largeur_moy_MW": par_mois, "couverture_%": cov_mois}).rename_axis("mois") \
        .to_csv(SORTIE / "par_mois_2025.csv")
    out = []
    for k in ("valid", "test"):
        b = q[k].copy()
        b.insert(0, "partie", k)
        b["reel_mw"] = parties[k][CIBLE]
        b["rte_j1_mw"] = parties[k][REFERENCE_RTE]
        out.append(b)
    pd.concat(out).to_parquet(SORTIE / "predictions_2024_2025.parquet")
    m.save_model(str(SORTIE / "catboost_multiquantile.cbm"))

    figures(test, qt, types, par_type, par_heure, par_mois, cov_mois, cov)


# ----------------------------------------------------------------- figures
def figures(test, qt, types, par_type, par_heure, par_mois, cov_mois, cov) -> None:
    import sys
    sys.path.insert(0, str(ICI.parent / "graphiques"))
    import outils_graphiques as og                      # style commun du groupe
    from matplotlib.ticker import FuncFormatter
    FIGURES.mkdir(parents=True, exist_ok=True)
    paris = test.index.tz_convert("Europe/Paris")

    # i1 : deux semaines avec la fourchette (janvier, froid + pont de l'Ascension)
    fig, axes = plt.subplots(2, 1, figsize=(12, 7.5), sharey=False)
    for ax, (debut, titre) in zip(axes, [("2025-01-06", "Semaine d'hiver (6-12 janvier 2025)"),
                                          ("2025-05-26", "Semaine de l'Ascension (26 mai - 1er juin 2025)")]):
        sel = (paris >= pd.Timestamp(debut, tz="Europe/Paris")) & \
              (paris < pd.Timestamp(debut, tz="Europe/Paris") + pd.Timedelta(days=7))
        x = paris[sel]
        ax.fill_between(x, qt["bas_cal"][sel], qt["haut_cal"][sel], color=og.CATBOOST,
                        alpha=0.22, linewidth=0, label="fourchette 80 % (calibrée)")
        ax.plot(x, qt["q50"][sel], color=og.CATBOOST, lw=1.6, label="CatBoost (médiane)")
        ax.plot(x, test[CIBLE][sel], color=og.REEL, lw=1.8, label="consommation réelle")
        ax.set_title(titre, fontsize=15)
        ax.yaxis.set_major_formatter(FuncFormatter(og.mw))
        jours = pd.date_range(debut, periods=7, freq="D", tz="Europe/Paris")
        ax.set_xticks(jours, [f"{og.JOURS[j.dayofweek]} {j.day}" for j in jours])
    axes[0].legend(loc="upper right", ncol=3, fontsize=11)
    fig.tight_layout()
    og.source(fig, "Test 2025, modèle entraîné sur 2012-2023 avec la météo mesurée (score optimiste).")
    fig.savefig(FIGURES / "i1_fourchette_deux_semaines_2025.png", facecolor="white")
    plt.close(fig)

    # i2 : largeur et couverture par type de jour
    pt = par_type.sort_values("largeur_moy_MW_calibree")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 6.75), gridspec_kw={"width_ratios": [1.4, 1]})
    yy = np.arange(len(pt))
    a1.barh(yy, pt["largeur_moy_MW_calibree"] / 1000, color=og.CATBOOST)
    a1.set_yticks(yy, [f"{t} ({n} h)" for t, n in zip(pt["type_de_jour"], pt["n_heures"])])
    a1.set_xlabel("largeur moyenne de la fourchette (GW)")
    a1.set_title("Les jours difficiles, la fourchette s'élargit peu", fontsize=15)
    for i, v in enumerate(pt["largeur_moy_MW_calibree"] / 1000):
        a1.text(v + 0.05, i, f"{v:.1f}".replace(".", ","), va="center", fontsize=12)
    a2.barh(yy, pt["couverture_%_calibree"], color=og.GRIS)
    a2.axvline(80, color=og.RTE, lw=2, ls="--")
    a2.text(80.5, len(pt) - 0.4, "objectif 80 %", color=og.RTE, fontsize=12)
    a2.set_yticks(yy, [""] * len(pt))
    a2.set_xlim(0, 100)
    a2.set_xlabel("% d'heures dans la fourchette")
    a2.set_title("Couverture réelle en 2025", fontsize=15)
    for i, v in enumerate(pt["couverture_%_calibree"]):
        a2.text(min(v, 92) + 1, i, f"{v:.0f} %", va="center", fontsize=12)
    fig.tight_layout()
    og.source(fig, "Test 2025, fourchette calibrée sur 2024. « Pont » et « froid » : étiquettes d'analyse, pas des variables du modèle.")
    fig.savefig(FIGURES / "i2_fourchette_par_type_de_jour_2025.png", facecolor="white")
    plt.close(fig)

    # i3 : largeur par heure et couverture par mois
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 6.75))
    a1.plot(par_heure.index, par_heure / 1000, color=og.CATBOOST, marker="o")
    a1.set_xticks(range(0, 24, 3))
    a1.set_xlabel("heure (Paris)")
    a1.set_ylabel("largeur moyenne (GW)")
    a1.set_title("Largeur selon l'heure", fontsize=15)
    a2.bar(range(1, 13), cov_mois, color=og.GRIS)
    a2.axhline(80, color=og.RTE, lw=2, ls="--")
    a2.set_xticks(range(1, 13), og.MOIS, rotation=45)
    a2.set_ylim(0, 100)
    a2.set_ylabel("% d'heures dans la fourchette")
    a2.set_title("Couverture selon le mois", fontsize=15)
    fig.tight_layout()
    og.source(fig, "Test 2025, fourchette 80 % calibrée sur 2024.")
    fig.savefig(FIGURES / "i3_fourchette_heure_et_mois_2025.png", facecolor="white")
    plt.close(fig)
    print(f"Figures enregistrées dans {FIGURES}")


if __name__ == "__main__":
    main()
