"""Résidus de LightGBM : test gaussien, double prédiction et bascule sans fuite.

Consignes de la séance du 9 décembre 2026 :
  1. Test gaussien des erreurs (QQ-plot, kurtosis, Jarque-Bera).
  2. Moyenne et variance non biaisées des erreurs, densité de probabilité.
  3. Double prédiction : la conso ET un écart-type sigma pour chaque heure.
     -> détection d'anomalie : heures où |erreur| > k * sigma.
     -> bascule vers les arbres linéaires sans fuite : dans la vraie vie on ne
        sait pas à l'avance qu'il y aura une valeur extrême. La bascule ne peut
        utiliser que ce qui est connu la veille (conso prévue, sigma prévu,
        température prévue), et ses seuils sont choisis sans regarder 2024.

Protocole (aucune donnée de 2024 ne sert à choisir quoi que ce soit, sauf
l'arrêt anticipé du modèle final, comme dans train_lightgbm.py) :
  - Prédictions hors échantillon 2016-2023 : pour chaque année Y, entraînement
    jusqu'à Y-2, arrêt anticipé sur Y-1, prédiction de Y. Arbres normaux (N)
    et arbres linéaires (L), 32 variables.
  - Modèle sigma : LightGBM entraîné sur |erreur hors échantillon - biais de
    l'année| de N. On retire le biais annuel (médiane) : sinon le biais de la
    crise de 2022 (+700 MW hors échantillon) est appris comme de l'incertitude.
    sigma = sqrt(pi/2) * E|erreur| (égalité exacte pour une loi normale).
  - Seuils des bascules choisis sur 2022-2023 (hors échantillon), critère RMSE.
  - Évaluation finale : 2024, météo prévue la veille. 2025 jamais utilisée.
  - 2024 n'a qu'une dizaine d'heures au-dessus de 75 GW : on teste aussi les
    bascules en croisé (seuils choisis sur 2022, testés sur 2023, et l'inverse).

Lancer :  .venv/bin/python incertitude_lightgbm.py
Résultats : resultats/incertitude_lightgbm.csv,
            figures/lightgbm_14_residus_gauss.png,
            figures/lightgbm_15_double_prediction.png
"""

import math
import os
import warnings
from statistics import NormalDist

import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.dates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import evaluer_meteo_prevue as ev
import train_lightgbm as base
from queues_erreurs_lightgbm import queues

warnings.filterwarnings("ignore", message=".*eval_set.*")

T = base.TARGET_COL
NORMAL = {**base.PARAMS, "linear_tree": False}
LINEAIRE = {**base.PARAMS, "linear_tree": True}
ANNEES_OOF = range(2016, 2024)
PIC = 75000          # « pic » pour l'évaluation seulement (vraie conso)
FROID = 3            # « froid » : température moyenne 24 h < 3 °C
N01 = NormalDist()


def ajuster(train, es, feats, cat, params, cible=None, cible_es=None):
    cible = train[T] if cible is None else cible
    cible_es = es[T] if cible_es is None else cible_es
    m = lgb.LGBMRegressor(**params)
    m.fit(train[feats], cible, eval_set=[(es[feats], cible_es)],
          categorical_feature=[c for c in cat if c in feats],
          callbacks=[lgb.early_stopping(100, verbose=False)])
    return m


# ---------------------------------------------------------------- statistiques
def stats_gauss(e):
    """Moyenne, variance non biaisée, asymétrie, kurtosis, Jarque-Bera."""
    e = np.asarray(e, float)
    n = len(e)
    moy = e.mean()
    var = e.var(ddof=1)                       # non biaisée : divise par n - 1
    s = math.sqrt(var)
    c = e - moy
    asym = (c ** 3).mean() / c.var() ** 1.5
    kurt = (c ** 4).mean() / c.var() ** 2 - 3  # excès : 0 pour une normale
    jb = n / 6 * (asym ** 2 + kurt ** 2 / 4)
    # loi du khi-deux à 2 degrés de liberté : P(X > x) = exp(-x / 2)
    p_jb = math.exp(-jb / 2)
    z = np.abs(c) / s
    p3, p4 = 2 * (1 - N01.cdf(3)), 2 * (1 - N01.cdf(4))
    return dict(n=n, moyenne=moy, variance=var, ecart_type=s, asymetrie=asym,
                kurtosis_exces=kurt, jarque_bera=jb, p_valeur_jb=p_jb,
                h_3s=int((z > 3).sum()), h_3s_attendu_normale=n * p3,
                h_4s=int((z > 4).sum()), h_4s_attendu_normale=n * p4)


def densite_noyau(x, grille):
    """Densité par noyau gaussien, largeur de Silverman."""
    x = np.asarray(x, float)
    b = 1.06 * x.std(ddof=1) * len(x) ** (-1 / 5)
    out = np.zeros_like(grille)
    for i in range(0, len(x), 5000):
        u = (grille[:, None] - x[None, i:i + 5000]) / b
        out += np.exp(-0.5 * u ** 2).sum(axis=1)
    return out / (len(x) * b * math.sqrt(2 * math.pi))


# ---------------------------------------------------------------- bascules
def poids(x, a, b):
    """0 sous a, 1 au-dessus de b, linéaire entre les deux (a < b)."""
    return np.clip((x - a) / (b - a), 0, 1)


def bascules_candidates(oof):
    """Toutes les règles à tester, avec leurs seuils possibles.
    Chaque règle ne lit que des colonnes connues la veille."""
    regles = []
    for a in (60000, 65000, 70000, 75000):
        for l in (5000, 10000, 15000):
            regles.append(("conso prévue", f"{a//1000}-{(a+l)//1000} GW",
                           lambda df, a=a, l=l: poids(df["pN"], a, a + l)))
    qs = oof["sigma"].quantile([0.5, 0.7, 0.8, 0.9, 0.95, 0.98]).values
    for i, a in enumerate(qs):
        for b in qs[i + 1:]:
            regles.append(("sigma prévu", f"{a:.0f}-{b:.0f} MW",
                           lambda df, a=a, b=b: poids(df["sigma"], a, b)))
    for a in (8, 6, 4, 2):
        for l in (2, 4, 6):
            regles.append(("température prévue", f"{a}→{a-l} °C",
                           lambda df, a=a, l=l: poids(-df["temp"], -a, -a + l)))
    return regles


def rmse(e):
    return float(np.sqrt(np.mean(np.square(e))))


def evaluer(nom, df, w):
    p = w * df["pL"] + (1 - w) * df["pN"]
    e = p - df["y"]
    s = queues(e)
    pic, froid = df["y"] > PIC, df["temp_mesuree"] < FROID
    s["mae_pics"] = float(e[pic].abs().mean()) if pic.any() else np.nan
    s["mae_froid"] = float(e[froid].abs().mean()) if froid.any() else np.nan
    s["part_lineaire"] = float(np.mean(w))
    return dict(piste=nom, **s)


# ---------------------------------------------------------------- figures
def fig_gauss(e24, e_oof, chemin):
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.4))
    for a, (e, titre) in zip(ax[:2], ((e24, "2024, météo prévue"),
                                      (e_oof, "2016-2023, hors échantillon"))):
        e = np.asarray(e) / 1000
        moy, s = e.mean(), e.std(ddof=1)
        g = np.linspace(e.min(), e.max(), 400)
        a.hist(e, bins=120, density=True, color=base.BLEU, alpha=0.25,
               label="histogramme")
        a.plot(g, densite_noyau(e, g), color=base.BLEU, lw=2,
               label="densité estimée")
        a.plot(g, [N01.pdf((v - moy) / s) / s for v in g], color=base.ORANGE,
               lw=2, ls="--", label="loi normale, même μ et σ")
        a.set_yscale("log")
        a.set_ylim(1e-4, None)
        a.set_xlabel("Erreur (GW) · positif = surestimé")
        a.set_title(f"{titre}\nμ = {moy*1000:+.0f} MW, σ = {s*1000:.0f} MW",
                    loc="left", fontsize=10)
    ax[0].set_ylabel("Densité (échelle log)")
    ax[0].legend(fontsize=8, loc="upper left")
    # QQ-plot
    a = ax[2]
    for e, coul, lab in ((e24, base.BLEU, "2024 prévue"),
                         (e_oof, base.GRIS, "2016-2023")):
        z = np.sort((np.asarray(e) - np.mean(e)) / np.std(e, ddof=1))
        n = len(z)
        q = np.array([N01.inv_cdf((i - 0.5) / n) for i in range(1, n + 1)])
        a.plot(q, z, ".", ms=2, color=coul, label=lab)
    a.plot([-4.5, 4.5], [-4.5, 4.5], color=base.NOIR, lw=1)
    a.set_xlabel("Quantile de la loi normale")
    a.set_ylabel("Quantile observé (erreur centrée réduite)")
    a.set_title("QQ-plot : sur la droite = gaussien", loc="left", fontsize=10)
    a.legend(fontsize=8, loc="upper left", markerscale=5)
    fig.tight_layout()
    fig.savefig(chemin, dpi=130)
    plt.close(fig)


def fig_double(df, k, chemin):
    """Gauche : semaine la plus froide de 2024 avec la bande ± k sigma.
    Droite : erreur réelle selon le sigma prévu (déciles)."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.4),
                                 gridspec_kw=dict(width_ratios=[1.7, 1]))
    jour = df["temp_mesuree"].resample("D").mean().idxmin()
    s = df.loc[jour - pd.Timedelta(days=3): jour + pd.Timedelta(days=4)]
    a1.plot(s.index, s["y"] / 1000, color=base.NOIR, lw=1.5, label="réel")
    a1.plot(s.index, s["pN"] / 1000, color=base.BLEU, lw=1.5, label="prévu")
    a1.fill_between(s.index, (s["pN"] - 1.96 * s["sigma"]) / 1000,
                    (s["pN"] + 1.96 * s["sigma"]) / 1000, color=base.BLEU,
                    alpha=0.15, label="prévu ± 1,96 σ (95 % si gaussien)")
    ano = s[s["anomalie"]]
    a1.plot(ano.index, ano["y"] / 1000, "o", color=base.ORANGE, ms=5,
            label=f"anomalie (> {k:.1f} σ)")
    a1.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%d/%m"))
    a1.set_ylabel("Conso (GW)")
    a1.set_title("Semaine la plus froide de 2024 (météo prévue)", loc="left",
                 fontsize=10)
    a1.legend(fontsize=8, loc="upper left", ncol=2)
    dec = pd.qcut(df["sigma"], 10, labels=False)
    g = df.groupby(dec).agg(sig=("sigma", "mean"),
                            err=("e", lambda e: np.sqrt(np.mean(e ** 2))))
    a2.plot(g["sig"], g["err"], "o-", color=base.BLEU, label="2024")
    lim = [0, max(g["sig"].max(), g["err"].max()) * 1.05]
    a2.plot(lim, lim, color=base.GRIS, ls="--", label="σ prévu = erreur réelle")
    a2.set_xlabel("σ prévu la veille (MW), par dixième")
    a2.set_ylabel("Écart-type réel de l'erreur (MW)")
    a2.set_title("Le σ prévu suit-il l'erreur réelle ?", loc="left",
                 fontsize=10)
    a2.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(chemin, dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------- programme
def main():
    brut = ev.charger()
    d, f32, cat = base.preparer(brut.copy())
    prevue = (pd.read_parquet(ev.PREVUE).xs("FR", level="code_region")
              .sort_index())
    prevue.index = pd.to_datetime(prevue.index, utc=True)
    brut_pv, ok = ev.version_prevue(brut, prevue)
    d_pv, _, _ = base.preparer(brut_pv)
    an = d.index.year

    # 1. Prédictions hors échantillon 2016-2023 (N et L).
    morceaux = []
    for Y in ANNEES_OOF:
        tr, es, te = d[an <= Y - 2], d[an == Y - 1], d[an == Y]
        mN = ajuster(tr, es, f32, cat, NORMAL)
        mL = ajuster(tr, es, f32, cat, LINEAIRE)
        morceaux.append(pd.DataFrame(dict(
            y=te[T], pN=mN.predict(te[f32]), pL=mL.predict(te[f32]),
            temp=te["temp_moy_24h"], temp_mesuree=te["temp_moy_24h"]),
            index=te.index))
        print(Y, "arbres N", mN.best_iteration_, "L", mL.best_iteration_,
              flush=True)
    oof = pd.concat(morceaux)
    oof["e"] = oof["pN"] - oof["y"]

    # 2. Modèle final 2024 (protocole du projet), météo prévue la veille.
    tr, va = d[an <= 2023], d[an == 2024]
    mN = ajuster(tr, va, f32, cat, NORMAL)
    mL = ajuster(tr, va, f32, cat, LINEAIRE)
    v_pv = d_pv[d_pv.index.year == 2024]
    h = (va.index[va["prevision_j1_mw"].notna()].intersection(v_pv.index)
         .intersection(ok.index[ok.values]))
    t24 = pd.DataFrame(dict(y=va.loc[h, T], pN=mN.predict(v_pv.loc[h, f32]),
                            pL=mL.predict(v_pv.loc[h, f32]),
                            temp=v_pv.loc[h, "temp_moy_24h"],
                            temp_mesuree=va.loc[h, "temp_moy_24h"]), index=h)
    t24["e"] = t24["pN"] - t24["y"]
    print("2024 arbres N", mN.best_iteration_, "L", mL.best_iteration_)

    # 3. Modèle sigma : variables + conso prévue -> |erreur hors échantillon|.
    fs = f32 + ["pN"]
    X = d.loc[oof.index].copy()
    X["pN"] = oof["pN"]
    ya = X.index.year
    biais_an = oof["e"].groupby(ya).transform("median")
    cible = (oof["e"] - biais_an).abs()
    # a) sigma hors échantillon pour 2022-2023 (choix des seuils)
    sig_tune = []
    for Y in (2022, 2023):
        m = ajuster(X[ya < Y - 1], X[ya == Y - 1], fs, cat, NORMAL,
                    cible[ya < Y - 1], cible[ya == Y - 1])
        sig_tune.append(pd.Series(m.predict(X[ya == Y][fs]),
                                  index=X.index[ya == Y]))
    oof["sigma"] = pd.concat(sig_tune).clip(lower=50) * math.sqrt(math.pi / 2)
    # b) sigma pour 2024 : appris sur 2016-2022, arrêt anticipé sur 2023
    mS = ajuster(X[ya <= 2022], X[ya == 2023], fs, cat, NORMAL,
                 cible[ya <= 2022], cible[ya == 2023])
    X24 = v_pv.loc[h].copy()
    X24["pN"] = t24["pN"]
    t24["sigma"] = np.clip(mS.predict(X24[fs]), 50, None) * math.sqrt(math.pi / 2)

    # 4. Test gaussien + moyenne / variance non biaisées.
    lignes = []
    g24, goof = stats_gauss(t24["e"]), stats_gauss(oof["e"])
    z24 = t24["e"] / t24["sigma"]
    gz = stats_gauss(z24)
    for nom, g in (("erreurs 2024 (météo prévue)", g24),
                   ("erreurs 2016-2023 (hors échantillon)", goof),
                   ("erreurs 2024 / sigma prévu", gz)):
        print(f"\n{nom}")
        for k, v in g.items():
            print(f"  {k:22s} {v:,.4g}")
        lignes.append(dict(bloc="gauss", piste=nom, **g))

    # 5. Détection d'anomalie : k calé sur 2022-2023 pour signaler 1 % des heures.
    t22 = oof.dropna(subset=["sigma"])
    k = float(((t22["e"] - biais_an.loc[t22.index]).abs()
               / t22["sigma"]).quantile(0.99))
    t24["anomalie"] = t24["e"].abs() > k * t24["sigma"]
    gros = t24["e"].abs() > 2000
    top10 = t24["sigma"] >= t24["sigma"].quantile(0.9)
    ano = dict(k=k, part_signalee=float(t24["anomalie"].mean()),
               couverture_1_96=float((z24.abs() <= 1.96).mean()),
               h_2gw=int(gros.sum()),
               h_2gw_dans_10pct_sigma_max=int((gros & top10).sum()),
               corr_sigma_abs_e=float(np.corrcoef(t24["sigma"],
                                                  t24["e"].abs())[0, 1]))
    print("\nDétection d'anomalie 2024 :", {a: round(b, 3) for a, b in ano.items()})
    lignes.append(dict(bloc="anomalie", piste="sigma prévu", **ano))

    # 6. Bascule vers les arbres linéaires, seuils choisis sur 2022-2023.
    meilleures = {}
    for famille, seuils, f in bascules_candidates(t22):
        r = rmse(f(t22) * t22["pL"] + (1 - f(t22)) * t22["pN"] - t22["y"])
        if famille not in meilleures or r < meilleures[famille][0]:
            meilleures[famille] = (r, seuils, f)
    res = [evaluer("arbres normaux seuls", t24, np.zeros(len(t24))),
           evaluer("arbres linéaires seuls", t24, np.ones(len(t24))),
           evaluer("moitié-moitié", t24, np.full(len(t24), 0.5)),
           evaluer("ancienne bascule 65-80 GW (seuils vus sur 2024)", t24,
                   poids(t24["pN"], 65000, 80000))]
    for famille, (r, seuils, f) in meilleures.items():
        res.append(evaluer(f"bascule {famille} {seuils}", t24, f(t24).values))
    res.append(evaluer("TRICHE : linéaire si vraie conso > 75 GW", t24,
                       (t24["y"] > PIC).astype(float).values))
    tab = pd.DataFrame(res).set_index("piste")
    print("\nBascules, 2024 météo prévue (seuils choisis sur 2022-2023) :")
    print(tab[["mae", "rmse", "norme_inf", "h_2gw", "h_3gw", "mae_pics",
               "mae_froid", "part_lineaire"]].round(2).to_string())
    print(f"heures de pic (> {PIC//1000} GW) en 2024 : {(t24['y'] > PIC).sum()}, "
          f"heures froides (< {FROID} °C) : {(t24['temp_mesuree'] < FROID).sum()}")
    for _, r in tab.reset_index().iterrows():
        lignes.append(dict(bloc="bascule 2024", **r.to_dict()))

    # 7. Test croisé : seuils choisis sur une année, testés sur l'autre.
    croise = []
    for choix, test in ((2022, 2023), (2023, 2022)):
        a, b = t22[t22.index.year == choix], t22[t22.index.year == test]
        res = [evaluer("arbres normaux seuls", b, np.zeros(len(b))),
               evaluer("arbres linéaires seuls", b, np.ones(len(b))),
               evaluer("moitié-moitié", b, np.full(len(b), 0.5))]
        best = {}
        for famille, seuils, f in bascules_candidates(a):
            r = rmse(f(a) * a["pL"] + (1 - f(a)) * a["pN"] - a["y"])
            if famille not in best or r < best[famille][0]:
                best[famille] = (r, seuils, f)
        for famille, (r, seuils, f) in best.items():
            res.append(evaluer(f"bascule {famille} {seuils}", b,
                               np.asarray(f(b))))
        res.append(evaluer("TRICHE : linéaire si vraie conso > 75 GW", b,
                           (b["y"] > PIC).astype(float).values))
        for r in res:
            r.update(test=test, choix=choix)
            lignes.append(dict(bloc="bascule croisée", **r))
        croise += res
        print(f"\nSeuils choisis sur {choix}, test sur {test} "
              f"({(b['y'] > PIC).sum()} h > {PIC//1000} GW, "
              f"{(b['temp_mesuree'] < FROID).sum()} h < {FROID} °C) :")
        print(pd.DataFrame(res).set_index("piste")[
            ["mae", "rmse", "norme_inf", "h_3gw", "mae_pics", "mae_froid",
             "part_lineaire"]].round(2).to_string())

    os.makedirs("resultats", exist_ok=True)
    pd.DataFrame(lignes).to_csv("resultats/incertitude_lightgbm.csv", index=False)
    fig_gauss(t24["e"], oof["e"], "figures/lightgbm_14_residus_gauss.png")
    fig_double(t24, k, "figures/lightgbm_15_double_prediction.png")
    print("\nresultats/incertitude_lightgbm.csv, figures 14 et 15 écrits")


if __name__ == "__main__":
    main()
