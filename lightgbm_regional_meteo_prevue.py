"""LightGBM RÉGIONAL en météo PRÉVUE (même logique que METEO=tigge).

Pour chaque région (12 régions, France sans la Corse ; leur somme = conso
nationale de la base, écart moyen 1 MW) :
  - cible : conso de la région (donnees/conso_regionale, RTE éCO2mix) ;
  - variables : les mêmes que train_lightgbm.preparer (calendrier, ponts,
    evt_energie, retards de conso >= 48 h, températures lissées), calculées
    sur la conso et la météo DE LA RÉGION ;
  - météo : mesurée jusqu'en 2021 (donnees/conso_regionale/
    meteo_observee_regionale.parquet ; ses trous sont comblés par la moyenne
    des autres régions à la même heure), puis PRÉVUE la veille 2022-2024 :
    TIGGE (5 parts de l'équipe, donnees/meteo_prevue_tigge), trous comblés
    par Open-Meteo en 2024 (donnees/base/meteo_prevue_horaire.parquet) et
    par la mesurée avant (aucune prévision n'existe).
2025 n'est jamais lue (tout est coupé au 31/12/2024).

Deux architectures :
  global     : UN modèle pour les 12 régions, colonne « region »
               catégorielle ; cible et retards divisés par la conso moyenne
               de la région sur 2013-2021 (connue avant toute validation) ;
  par_region : un modèle par région, conso brute.
Arrêt anticipé sur l'année validée. Pli officiel : train <= 2023, arrêt et
scores sur 2024. prevision_j1_mw ne sert qu'à comparer.

Lancer :
  .venv/bin/python lightgbm_regional_meteo_prevue.py
  REGLAGE=lin_m1600_f31 .venv/bin/python lightgbm_regional_meteo_prevue.py
      (réglage de reglage_regional_meteo_prevue.py au lieu de tl.PARAMS)
  .venv/bin/python lightgbm_regional_meteo_prevue.py --lineaire m800_f31
      (arbres normaux / linéaires / moyenne des deux, à partir des
       prédictions enregistrées par reglage_regional_meteo_prevue.py)
Sorties :
  resultats/lightgbm_regional_scores_2024.csv      (par région + somme)
  resultats/lightgbm_regional_predictions_2024.parquet
  resultats/lightgbm_regional_gauss.csv
  resultats/lightgbm_regional_normaux_lineaires.csv (avec --lineaire)
  figures/lightgbm_regional_01_mape_regions.png, _02_gauss_somme.png,
          _03_gauss_regions.png
"""

import contextlib
import glob
import io
import math
import os
import time
import warnings

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statistics import NormalDist

import train_lightgbm as tl

warnings.filterwarnings("ignore")
REGIONS = ["ARA", "BFC", "BRE", "CVL", "GES", "HDF", "IDF", "NAQ", "NOR",
           "OCC", "PAC", "PDL"]
CACHE = os.environ.get("CACHE_BASE")
COLS = tl.COLS_METEO
ECHELLE_A_RENORMER = ["lag_48h", "lag_168h", "moy_7j_48h"]
N01 = NormalDist()


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ------------------------------------------------------------------ données
def charger_base():
    """Vue v_base_modele (Neon), ou sa copie locale CACHE_BASE ; <= 2024."""
    b = pd.read_pickle(CACHE) if CACHE and os.path.exists(CACHE) else tl.charger()
    b.index = pd.to_datetime(b.index, utc=True)
    return b[b.index.year <= 2024]


def _par_region(df):
    if not isinstance(df.index, pd.MultiIndex):
        df = df.set_index(["heure_utc", "code_region"])
    df = df.reset_index()
    df["heure_utc"] = pd.to_datetime(df["heure_utc"], utc=True)
    df = df[(df["heure_utc"].dt.year <= 2024)
            & df["code_region"].isin(REGIONS)]
    return df.drop_duplicates(["heure_utc", "code_region"]).set_index(
        ["heure_utc", "code_region"])[COLS].astype("float64")


def charger_regional():
    conso = pd.read_parquet(
        "donnees/conso_regionale/conso_regionale_horaire.parquet")["conso_mw"]
    conso = conso.unstack("code_region")[REGIONS]
    conso.index = pd.to_datetime(conso.index, utc=True)
    conso = conso[conso.index.year <= 2024]
    obs = _par_region(pd.read_parquet(
        "donnees/conso_regionale/meteo_observee_regionale.parquet"))
    # Trous de la météo MESURÉE (ex. Normandie : aucun rayonnement avant
    # 2022, pas d'ensoleillement en 2020-2021) : moyenne des autres régions
    # à la même heure. Sinon preparer retire ces lignes (la Normandie
    # n'aurait que 2022-2023 pour apprendre).
    for c in COLS:
        v = obs[c].unstack("code_region")
        obs[c] = v.T.fillna(v.mean(axis=1)).T.stack().reindex(obs.index)
    tigge = _par_region(pd.concat(
        pd.read_parquet(f) for f in sorted(glob.glob(
            "donnees/meteo_prevue_tigge/*_meteo_prevue_horaire.parquet"))))
    openm = _par_region(pd.read_parquet("donnees/base/meteo_prevue_horaire.parquet"))
    tigge, openm = tigge.dropna(), openm.dropna()
    prevue = tigge.combine_first(openm)          # TIGGE, Open-Meteo en secours
    return conso, obs, prevue


def table_region(base, conso, obs, prevue, r):
    """Variables de train_lightgbm.preparer pour la région r."""
    df = base.copy()
    df[tl.TARGET_COL] = conso[r].reindex(df.index)
    o = obs.xs(r, level="code_region").reindex(df.index)
    for c in COLS:
        df[c] = o[c].values
    p = prevue.xs(r, level="code_region")
    df = tl.avec_meteo_prevue(df, p, annees=(2022, 2023, 2024), combler=True)
    df["vraie_prevision"] = df.index.isin(p.index) & (df.index.year >= 2022)
    with contextlib.redirect_stdout(io.StringIO()):
        df, feats, cat = tl.preparer(df)
    df["region"] = r
    return df, [f for f in feats if f != "vraie_prevision"], cat


def construire(base=None):
    """Table longue des 12 régions + échelles (conso moyenne 2013-2021)."""
    base = charger_base() if base is None else base
    conso, obs, prevue = charger_regional()
    morceaux, feats, cat = [], None, None
    for r in REGIONS:
        d, feats, cat = table_region(base, conso, obs, prevue, r)
        morceaux.append(d)
    t = pd.concat(morceaux)
    t["region"] = pd.Categorical(t["region"], categories=REGIONS)
    ref = conso[(conso.index.year >= 2013) & (conso.index.year <= 2021)].mean()
    t["echelle"] = t["region"].map(ref.to_dict()).astype(float)
    log(f"Table régionale : {len(t)} lignes, {len(feats)} variables")
    return t, feats, cat, base


# ------------------------------------------------------------------ modèles
def _norm(t):
    """Cible et retards divisés par l'échelle de la région (modèle global)."""
    x = t.copy()
    for c in ECHELLE_A_RENORMER + [tl.TARGET_COL]:
        x[c] = x[c] / x["echelle"]
    return x


def predire_global(t, feats, cat, fin, an, params):
    """Un modèle pour les 12 régions ; renvoie (prédictions MW, nb arbres)."""
    x = _norm(t)
    f = feats + ["region"]
    c = cat + ["region"]
    tr, va = x[x.index.year <= fin], x[x.index.year == an]
    m = lgb.LGBMRegressor(**params)
    m.fit(tr[f], tr[tl.TARGET_COL], eval_set=[(va[f], va[tl.TARGET_COL])],
          categorical_feature=c,
          callbacks=[lgb.early_stopping(100, verbose=False)])
    p = pd.Series(m.predict(va[f]) * va["echelle"].values, index=va.index)
    return pd.DataFrame({"p": p, "region": va["region"].values}), \
        m.best_iteration_


def predire_par_region(t, feats, cat, fin, an, params):
    """Un modèle par région ; renvoie (prédictions MW, nb arbres moyen)."""
    out, arbres = [], []
    for r in REGIONS:
        x = t[t["region"] == r]
        tr, va = x[x.index.year <= fin], x[x.index.year == an]
        m = lgb.LGBMRegressor(**params)
        m.fit(tr[feats], tr[tl.TARGET_COL],
              eval_set=[(va[feats], va[tl.TARGET_COL])],
              categorical_feature=cat,
              callbacks=[lgb.early_stopping(100, verbose=False)])
        out.append(pd.DataFrame({"p": m.predict(va[feats]), "region": r},
                                index=va.index))
        arbres.append(m.best_iteration_)
    return pd.concat(out), float(np.mean(arbres))


def large(pred):
    """Prédictions longues -> une colonne par région."""
    return pred.reset_index().pivot_table(index="heure_utc", columns="region",
                                          values="p", observed=False)[REGIONS]


def heures_notees(t, base, an):
    """Heures de l'année an où les 12 régions ont une ligne, une vraie
    prévision météo, et où RTE J-1 existe (comparaison seulement)."""
    v = t[t.index.year == an]
    n = v.groupby(level=0)["vraie_prevision"].agg(["size", "all"])
    h = n.index[(n["size"] == len(REGIONS)) & n["all"]]
    rte = base["prevision_j1_mw"].reindex(h)
    return h[rte.notna().values]


# ------------------------------------------------------------------ scores
def indicateurs(y, p):
    e = (p - y).astype(float)
    jour = e.groupby(e.index.tz_convert("Europe/Paris").date).mean()
    return dict(mae=e.abs().mean(), rmse=math.sqrt((e ** 2).mean()),
                mape=(e.abs() / y).mean() * 100, biais=e.mean(),
                pire_heure=e.abs().max(), date_pire_heure=e.abs().idxmax(),
                pire_jour=jour.abs().max(), date_pire_jour=jour.abs().idxmax(),
                n=len(e))


def stats_gauss(e):
    """Repris de incertitude_lightgbm.stats_gauss (sans scipy)."""
    e = np.asarray(e, float)
    n, moy, s = len(e), e.mean(), e.std(ddof=1)
    c = e - moy
    asym = (c ** 3).mean() / c.var() ** 1.5
    kurt = (c ** 4).mean() / c.var() ** 2 - 3
    jb = n / 6 * (asym ** 2 + kurt ** 2 / 4)
    z = np.abs(c) / s
    return dict(n=n, moyenne=moy, ecart_type=s, asymetrie=asym,
                kurtosis_exces=kurt, jarque_bera=jb, p_valeur_jb=math.exp(-jb / 2),
                h_3s=int((z > 3).sum()), h_3s_normale=n * 2 * (1 - N01.cdf(3)),
                h_4s=int((z > 4).sum()), h_4s_normale=n * 2 * (1 - N01.cdf(4)))


def fig_gauss(e, chemin, titre):
    e = np.asarray(e, float)
    m, s = e.mean(), e.std(ddof=1)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.6))
    a1.hist(e, bins=80, density=True, color=tl.BLEU, alpha=0.6,
            label="erreurs 2024")
    x = np.linspace(e.min(), e.max(), 400)
    a1.plot(x, np.exp(-0.5 * ((x - m) / s) ** 2) / (s * math.sqrt(2 * math.pi)),
            color=tl.ORANGE, lw=2, label="loi normale (même moyenne, écart-type)")
    a1.set_xlabel("Erreur (MW), prédiction − réel")
    a1.set_ylabel("Densité")
    a1.set_title(titre)
    a1.legend(fontsize=9)
    srt = np.sort((e - m) / s)
    th = np.array([N01.inv_cdf((i + 0.5) / len(srt)) for i in range(len(srt))])
    a2.scatter(th, srt, s=3, color=tl.BLEU)
    a2.plot([-4.5, 4.5], [-4.5, 4.5], color=tl.ORANGE, lw=1.5)
    a2.set_xlabel("Quantiles d'une loi normale")
    a2.set_ylabel("Quantiles des erreurs (centrées réduites)")
    a2.set_title("QQ-plot")
    fig.tight_layout()
    fig.savefig(chemin)
    plt.close(fig)


# ------------------------------------------------------------------ main
def params_choisis():
    nom = os.environ.get("REGLAGE")
    if not nom:
        return tl.PARAMS, "PARAMS de train_lightgbm"
    from reglage_regional_meteo_prevue import reglages
    return {**tl.PARAMS, **reglages()[nom]}, nom


def main():
    params, nom_reglage = params_choisis()
    log(f"Réglage : {nom_reglage}")
    table = "resultats/reglage_regional_predictions/table.pkl"
    if os.path.exists(table):                 # écrite par construire()
        t, feats, cat, base = pd.read_pickle(table)
    else:
        t, feats, cat, base = construire()
        os.makedirs(os.path.dirname(table), exist_ok=True)
        pd.to_pickle((t, feats, cat, base), table)
    h = heures_notees(t, base, 2024)
    log(f"2024 : {len(h)} heures notées (12 régions, vraie prévision, RTE)")
    reel = t[t.index.year == 2024].reset_index().pivot_table(
        index="heure_utc", columns="region", values=tl.TARGET_COL,
        observed=False)[REGIONS].loc[h]
    y_fr = base.loc[h, tl.TARGET_COL]                 # conso nationale

    preds = {}
    for nom, fn in (("global", predire_global),
                    ("par_region", predire_par_region)):
        t0 = time.time()
        p, n = fn(t, feats, cat, 2023, 2024, params)
        preds[nom] = large(p).loc[h]
        log(f"{nom} : {n:.0f} arbres, {(time.time() - t0) / 60:.1f} min")

    # National (train_lightgbm METEO=tigge, mêmes PARAMS) : prédictions
    # enregistrées par comparaison_annee_meteo.py.
    nat = pd.read_parquet("resultats/predictions_annee_meteo.parquet")[
        "LightGBM T, météo TIGGE"].reindex(h)
    lignes = []
    for nom, p in preds.items():
        for r in REGIONS:
            lignes.append(dict(modele=nom, serie=r,
                               **indicateurs(reel[r], p[r])))
        lignes.append(dict(modele=nom, serie="Somme des régions",
                           **indicateurs(y_fr, p.sum(axis=1))))
    lignes.append(dict(modele="national (METEO=tigge)", serie="France",
                       **indicateurs(y_fr[nat.notna()], nat.dropna())))
    lignes.append(dict(modele="RTE J-1", serie="France", **indicateurs(
        y_fr, base.loc[h, "prevision_j1_mw"])))
    res = pd.DataFrame(lignes)
    res.to_csv("resultats/lightgbm_regional_scores_2024.csv", index=False)
    print(res[res.serie.isin(["Somme des régions", "France"])][
        ["modele", "serie", "mae", "rmse", "mape", "biais", "pire_heure",
         "pire_jour", "n"]].round(2).to_string(index=False))

    sortie = pd.concat({k: v for k, v in preds.items()}, axis=1)
    sortie.columns = [f"{a}_{b}" for a, b in sortie.columns]
    sortie = sortie.join(reel.add_prefix("reel_"))
    sortie["reel_france"] = y_fr
    sortie["national"] = nat
    sortie["rte_j1"] = base.loc[h, "prevision_j1_mw"]
    sortie.to_parquet("resultats/lightgbm_regional_predictions_2024.parquet")
    gaussianite(sortie)
    fig_regions(res)


def gaussianite(s, archi="par_region"):
    """Erreurs 2024 du modèle retenu : somme et chaque région."""
    lignes = []
    e_somme = s[[f"{archi}_{r}" for r in REGIONS]].sum(axis=1) - s["reel_france"]
    lignes.append(dict(serie="Somme des régions", **stats_gauss(e_somme)))
    for r in REGIONS:
        lignes.append(dict(serie=r, **stats_gauss(s[f"{archi}_{r}"] - s[f"reel_{r}"])))
    lignes.append(dict(serie="National (METEO=tigge)", **stats_gauss(
        (s["national"] - s["reel_france"]).dropna())))
    lignes.append(dict(serie="RTE J-1", **stats_gauss(s["rte_j1"] - s["reel_france"])))
    g = pd.DataFrame(lignes)
    g.to_csv("resultats/lightgbm_regional_gauss.csv", index=False)
    print("\nGaussianité des erreurs 2024 :")
    print(g.round(3).to_string(index=False))
    fig_gauss(e_somme, "figures/lightgbm_regional_02_gauss_somme.png",
              "Somme des régions : erreurs 2024 (météo prévue)")
    fig, axes = plt.subplots(3, 4, figsize=(14, 9))
    for ax, r in zip(axes.flat, REGIONS):
        e = (s[f"{archi}_{r}"] - s[f"reel_{r}"]).to_numpy(float)
        m, sd = e.mean(), e.std(ddof=1)
        ax.hist(e, bins=60, density=True, color=tl.BLEU, alpha=0.6)
        x = np.linspace(e.min(), e.max(), 300)
        ax.plot(x, np.exp(-0.5 * ((x - m) / sd) ** 2) / (sd * math.sqrt(2 * math.pi)),
                color=tl.ORANGE, lw=1.5)
        k = g.loc[g.serie == r, "kurtosis_exces"].iloc[0]
        ax.set_title(f"{r} · kurtosis {k:.1f}", fontsize=10)
        ax.tick_params(labelsize=8)
    fig.suptitle("Erreurs 2024 par région (bleu) et loi normale (orange)",
                 fontweight="bold")
    fig.tight_layout()
    fig.savefig("figures/lightgbm_regional_03_gauss_regions.png")
    plt.close(fig)


def fig_regions(res):
    d = res[res.serie.isin(REGIONS)].pivot(index="serie", columns="modele",
                                           values="mape").loc[REGIONS]
    fig, ax = plt.subplots(figsize=(11, 4.4))
    x = np.arange(len(REGIONS))
    ax.bar(x - 0.2, d["global"], 0.4, color=tl.GRIS, label="modèle global")
    ax.bar(x + 0.2, d["par_region"], 0.4, color=tl.BLEU, label="un modèle par région")
    fr = res[res.serie == "France"].set_index("modele")["mape"]
    ax.axhline(fr["RTE J-1"], color=tl.ORANGE, ls="--",
               label=f"RTE J-1, France ({fr['RTE J-1']:.2f} %)")
    ax.axhline(fr["national (METEO=tigge)"], color=tl.NOIR, ls=":",
               label=f"LightGBM national ({fr['national (METEO=tigge)']:.2f} %)")
    ax.set_xticks(x)
    ax.set_xticklabels(REGIONS)
    ax.set_ylabel("MAPE 2024 (%)")
    ax.set_title("Erreur relative par région · validation 2024, météo prévue")
    ax.legend(fontsize=9, ncol=2)
    fig.savefig("figures/lightgbm_regional_01_mape_regions.png")
    plt.close(fig)


def normaux_lineaires(suffixe, archi="par_region", graine=42):
    """Arbres normaux, linéaires, et moyenne des deux à chaque heure (pas de
    bascule). Plis 2022, 2023, 2024 (chacun : train < année, arrêt sur
    l'année). Lit les prédictions de reglage_regional_meteo_prevue.py."""
    from reglage_regional_meteo_prevue import DOSSIER
    base = charger_base()
    lignes = []
    for an in (2022, 2023, 2024):
        n = pd.read_parquet(f"{DOSSIER}/{archi}_norm_{suffixe}_g{graine}_{an}.parquet")["p"]
        l = pd.read_parquet(f"{DOSSIER}/{archi}_lin_{suffixe}_g{graine}_{an}.parquet")["p"]
        h = n.index.intersection(l.index)
        y = base.loc[h, tl.TARGET_COL]
        froid = base.loc[h, "temperature_c"] < 3      # météo mesurée, pour classer
        pic = y > 75000
        for nom, p in (("normaux", n[h]), ("linéaires", l[h]),
                       ("moyenne des deux", (n[h] + l[h]) / 2),
                       ("RTE J-1", base.loc[h, "prevision_j1_mw"])):
            e = (p - y).abs()
            lignes.append(dict(validation=an, prevision=nom, mae=e.mean(),
                               pire_heure=e.max(),
                               mae_pics_75gw=e[pic].mean() if pic.any() else np.nan,
                               h_pics=int(pic.sum()), mae_froid_3c=e[froid].mean(),
                               h_froid=int(froid.sum()), n=len(e)))
    r = pd.DataFrame(lignes)
    r.to_csv("resultats/lightgbm_regional_normaux_lineaires.csv", index=False)
    print(r.round(0).to_string(index=False))


if __name__ == "__main__":
    import sys
    if sys.argv[1:2] == ["--lineaire"]:
        normaux_lineaires(sys.argv[2])
    else:
        main()
