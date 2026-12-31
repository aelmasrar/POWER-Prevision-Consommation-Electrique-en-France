"""XGBoost hybride (33 variables + prévision AR à retards >= 48 h), selon les consignes communes
(journal/consignes_comparaison_equipe.md).

À mettre à la RACINE du dépôt (à côté de train_lightgbm.py) et à lancer d'ici, après « git pull » :
    python xgb_hybride_consignes.py                 # 3 graines (42, 123, 456), long
    python xgb_hybride_consignes.py --graines 42    # une seule graine, 3 fois plus rapide
Il faut : le fichier .env avec DATABASE_URL à la racine, les 5 parts TIGGE dans donnees/meteo_prevue_tigge/,
et pip install xgboost (en plus de code/requirements.txt).

Ce script ne recode PAS la préparation : il importe celle du LightGBM officiel (comme les consignes le demandent)
    charger() -> avec_meteo_prevue(df, meteo_tigge_comblee(), (2022, 2023, 2024), combler=True) -> preparer(df)
donc mêmes données, mêmes 33 variables, même météo (TIGGE, puis Open-Meteo, puis mesurée pour l'entraînement
seulement). 2025 n'est jamais lue : la base est coupée au 31/12/2024 dès le chargement.

Ce qui s'ajoute aux 33 variables : une variable, z(k) = d(k) + x_hat(k).
    d(k)     : régression SANS retards de conso (tendance, heure, jour, saison de Fourier, calendrier, météo) ;
    x(k)     = y(k) - d(k) : le reste, calculé avec la météo MESURÉE du passé (elle est connue) ;
    x_hat(k) = - somme_{i=48..p} a_i x(k-i) : AR à retards >= 48 h (Yule-Walker restreint), donc rien de
               plus récent que k-48 ;
    d(k) et les a_i sont ajustés UNIQUEMENT sur les années d'entraînement du modèle concerné (pas de fuite).

Deux XGBoost, mêmes paramètres, mêmes données, même arrêt anticipé :
    « XGBoost seul »    : les 33 variables ;
    « XGBoost hybride » : les 33 variables + z(k).

Deux façons de noter 2024 (les consignes en donnent deux) :
  A. « officiel » (§ 2) : entraînement <= 2023, arrêt anticipé sur 2024, note 2024. Le fichier commun vient d'ici.
     Un peu optimiste : 2024 choisit le nombre d'arbres.
  B. « emboîté » (§ 6) : pour A = 2022, 2023, 2024 : entraîner <= A-2, arrêt anticipé sur A-1 -> nombre d'arbres ;
     réentraîner <= A-1 avec ce nombre ; noter A. Aucune information de A ne sert au modèle.

Heures notées (§ 4) : source_meteo TIGGE ou Open-Meteo, réel + prévu + RTE présents, et présentes dans les
fichiers LightGBM et CatBoost du dépôt quand ils existent. Erreur = réel - prévision (§ 5) : biais > 0 = on
sous-estime. (Attention : dans mes anciens résultats le biais était prévu - réel, donc de signe opposé.)

Sorties :
    resultats/comparaison/xgboost_predictions_2024.parquet : format des consignes § 1 (modèle hybride par défaut,
        graine 42 ; --fichier-commun seul pour y mettre XGBoost seul)
    resultats/xgb_hybride/ : scores_2024.csv, emboite_par_annee.csv, comparaisons.csv, predictions_valid.parquet
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

import train_lightgbm as tl

D = 48                                    # aucun retard < 48 h
K_FOURIER = 10                            # paires cos/sin pour la saison annuelle
CIBLE, RTE = tl.TARGET_COL, "prevision_j1_mw"
# Réglage de départ : celui des deux autres modèles (pas 0,05, arrêt anticipé 100, plafond 8000 arbres).
# Pas encore réglé par validation emboîtée (consignes § 6) : voir --profondeur et --min-poids.
PARAMS = dict(n_estimators=8000, learning_rate=0.05, max_depth=7, min_child_weight=5, subsample=0.8,
              colsample_bytree=0.8, reg_lambda=1.0, tree_method="hist", early_stopping_rounds=100,
              n_jobs=-1, enable_categorical=True)
# Variables que d(k) n'a pas le droit d'utiliser : tout ce qui vient de la conso passée, et ce que les
# colonnes d'heure / jour / saison de Fourier de d(k) représentent déjà.
PAS_POUR_D = {"heure", "jour_annee", "mois", "jour_semaine"}
RACINE = Path(".")
SORTIE = RACINE / "resultats" / "xgb_hybride"
FICHIER_COMMUN = RACINE / "resultats" / "comparaison" / "xgboost_predictions_2024.parquet"


# ---------------------------------------------------------------- données communes
def source_meteo(index: pd.DatetimeIndex) -> pd.Series:
    """TIGGE / Open-Meteo / mesuree pour chaque heure, même règle que meteo_tigge_comblee()."""
    t = tl.charger_meteo_tigge()
    o = tl.charger_meteo_prevue()
    t_ok = t.notna().all(axis=1).reindex(index, fill_value=False)
    o_ok = o.notna().all(axis=1).reindex(index, fill_value=False)
    s = pd.Series("mesuree", index=index)
    a_remplacer = index.year.isin([2022, 2023, 2024])
    s[a_remplacer & o_ok.values] = "Open-Meteo"
    s[a_remplacer & t_ok.values] = "TIGGE"
    return s


def donnees(brut: pd.DataFrame | None = None):
    if brut is None:
        brut = tl.charger()
    brut = brut[brut.index < "2025-01-01"].copy()            # 2025 cachée jusqu'au test final
    src = source_meteo(brut.index)
    print("\n(préparation, météo MESURÉE : sert au reste x(k) du passé)")
    df_mes, _, _ = tl.preparer(brut.copy())
    print("\n(préparation, météo PRÉVUE TIGGE comblée : les données des modèles)")
    df = tl.avec_meteo_prevue(brut, tl.meteo_tigge_comblee(), annees=(2022, 2023, 2024), combler=True)
    df, features, cat = tl.preparer(df)
    assert len(features) == 33, f"{len(features)} variables au lieu de 33 : voir les consignes"
    df["source_meteo"] = src.reindex(df.index)
    return df_mes, df, features, cat


# ---------------------------------------------------------------- partie connue d(k)
def matrice_B(d: pd.DataFrame, t0: pd.Timestamp, colonnes: list[str]) -> pd.DataFrame:
    """Une ligne par heure, une colonne par fonction connue à l'avance (sans retard de conso)."""
    loc = pd.to_datetime(d["heure_locale"])
    c: dict[str, np.ndarray] = {"constante": np.ones(len(d))}
    c["tendance_annees"] = np.asarray((d.index - t0).total_seconds()) / 3600 / 8766
    h, j, doy = loc.dt.hour.to_numpy(), loc.dt.dayofweek.to_numpy(), loc.dt.dayofyear.to_numpy()
    for k in range(1, 24):
        c[f"heure_{k}"] = (h == k).astype(float)
    for k in range(1, 7):
        c[f"jour_{k}"] = (j == k).astype(float)
    angle = 2 * np.pi * (doy - 1) / 365.25
    for k in range(1, K_FOURIER + 1):
        c[f"cos_{k}"], c[f"sin_{k}"] = np.cos(k * angle), np.sin(k * angle)
    for nom in colonnes:
        c[nom] = d[nom].to_numpy(dtype="float64")
    if "temperature_c" in c:
        c["temperature_c_carre"] = c["temperature_c"] ** 2
    return pd.DataFrame(c, index=d.index)


# ---------------------------------------------------------------- AR à retards >= 48 h
def autocorrelation(x: np.ndarray, lag_max: int) -> np.ndarray:
    """gamma[m] = (1/N) sum_n x[n] x[n+m], m = 0..lag_max (estimateur biaisé du cours), par FFT."""
    n = len(x)
    f = np.fft.rfft(x, 2 * n)
    return np.fft.irfft(f * np.conj(f))[: lag_max + 1] / n


def yule_walker_restreint(gamma: np.ndarray, p: int) -> tuple[np.ndarray, float]:
    """a_i, i = D..p, et variance d'erreur gamma[0] + sum a_i gamma[i] (convention du cours)."""
    S = np.arange(D, p + 1)
    a = np.linalg.solve(gamma[np.abs(S[:, None] - S[None, :])], -gamma[S])
    return a, float(gamma[0] + a @ gamma[S])


def prevoir_reste(x: np.ndarray, a: np.ndarray, p: int) -> np.ndarray:
    """x_hat[n] = - sum_{i=D..p} a_i x[n-i]. N'utilise que des valeurs d'au moins D heures plus tôt."""
    xh = np.zeros(len(x))
    for i, ai in zip(range(D, p + 1), a):
        xh[i:] -= ai * x[:-i]
    return xh


def construire_z(fin: int, df_mes: pd.DataFrame, df: pd.DataFrame, colonnes: list[str],
                 t0: pd.Timestamp, p: int) -> pd.Series:
    """z(k) = d(k) + x_hat(k) pour toutes les lignes de df, avec d et l'AR ajustés sur les années <= fin."""
    B_m, B_p = matrice_B(df_mes, t0, colonnes), matrice_B(df, t0, colonnes)
    appr = df_mes.index.year <= fin
    constantes = [c for c in B_m.columns if c != "constante" and B_m.loc[appr, c].std() == 0]
    B_m, B_p = B_m.drop(columns=constantes), B_p.drop(columns=constantes)
    alpha, *_ = np.linalg.lstsq(B_m.to_numpy()[appr], df_mes[CIBLE].to_numpy()[appr], rcond=None)
    d_m = pd.Series(B_m.to_numpy() @ alpha, index=df_mes.index)
    d_p = pd.Series(B_p.to_numpy() @ alpha, index=df.index)
    grille = pd.date_range(df_mes.index.min(), df_mes.index.max(), freq="h", tz="UTC")
    xs = (df_mes[CIBLE] - d_m).reindex(grille).fillna(0.0).to_numpy()
    xt = xs[grille.year <= fin]
    coef, s2 = yule_walker_restreint(autocorrelation(xt - xt.mean(), p), p)
    xh = pd.Series(prevoir_reste(xs, coef, p), index=grille)
    print(f"  z(k) ajusté sur <= {fin} : d(k) {B_m.shape[1]} colonnes, AR {len(coef)} coefficients, "
          f"écart-type d'erreur de l'AR {np.sqrt(s2):,.0f} MW")
    return d_p + xh.reindex(df.index)


# ---------------------------------------------------------------- XGBoost
def ajuster(train, arret, cols, graine, args, arbres=None):
    """Avec `arret` : arrêt anticipé, renvoie (modèle, nombre d'arbres). Avec `arbres` : nombre fixé."""
    par = {**PARAMS, "max_depth": args.profondeur, "min_child_weight": args.min_poids,
           "random_state": graine}
    if arbres is None:
        m = XGBRegressor(**par)
        m.fit(train[cols], train[CIBLE], eval_set=[(arret[cols], arret[CIBLE])], verbose=False)
        return m, int(m.best_iteration) + 1
    par["n_estimators"] = arbres
    par.pop("early_stopping_rounds")
    m = XGBRegressor(**par)
    m.fit(train[cols], train[CIBLE], verbose=False)
    return m, arbres


def predire(m, X, arbres):
    return m.predict(X, iteration_range=(0, arbres))


# ---------------------------------------------------------------- scores (consignes § 5)
def indicateurs(reel: pd.Series, prevu) -> dict:
    s = tl.scores(reel, prevu)
    e = reel - pd.Series(np.asarray(prevu, dtype="float64"), index=reel.index)
    jour = e.groupby(e.index.tz_convert("Europe/Paris").date).mean()
    return {"mae": s["mae"], "rmse": s["rmse"], "mape_pct": s["mape"], "biais": s["biais"],
            "erreur_max": s["erreur_max"], "pire_jour": float(jour.abs().max()), "heures": s["n"]}


def diebold_mariano(e1: pd.Series, e2: pd.Series, h: int = 168) -> tuple[float, float]:
    """DM sur la perte absolue, variance HAC (Newey-West, h retards). Stat < 0 : modèle 1 meilleur."""
    from scipy.stats import norm
    d = (e1.abs() - e2.abs()).to_numpy()
    n, dm = len(d), d.mean()
    dc = d - dm
    v = dc @ dc / n
    for k in range(1, h + 1):
        v += 2 * (1 - k / (h + 1)) * (dc[k:] @ dc[:-k]) / n
    stat = dm / np.sqrt(v / n)
    return float(stat), float(2 * norm.sf(abs(stat)))


def bootstrap_blocs(e1, e2, bloc=168, n=2000, graine=0):
    """Écart de MAE (1 - 2) et intervalle 95 % par bootstrap par blocs de 168 h."""
    d = (e1.abs() - e2.abs()).to_numpy()
    rng = np.random.default_rng(graine)
    nb = int(np.ceil(len(d) / bloc))
    debuts = rng.integers(0, len(d) - bloc, size=(n, nb))
    moy = np.array([np.concatenate([d[s:s + bloc] for s in ligne])[:len(d)].mean() for ligne in debuts])
    return float(d.mean()), float(np.percentile(moy, 2.5)), float(np.percentile(moy, 97.5))


def lire_fichier_equipe(nom: str):
    """Prévision d'un autre modèle de l'équipe, si son fichier est dans le dépôt (sinon None)."""
    candidats = {"lightgbm": [RACINE / "resultats" / "comparaison" / "lightgbm_predictions_2024.parquet",
                              RACINE / "code" / "modeles" / "resultats" / "comparaison"
                              / "lightgbm_predictions_2024.parquet"],
                 "catboost": [RACINE / "resultats" / "comparaison" / "catboost_predictions_2024.parquet",
                              RACINE / "code" / "modeles" / "resultats" / "comparaison"
                              / "catboost_predictions_2024.parquet"]}[nom]
    for f in candidats:
        if f.exists():
            p = pd.read_parquet(f)
            if "heure_utc" in p.columns:
                p = p.set_index("heure_utc")
            p.index = pd.to_datetime(p.index, utc=True)
            return p["prevu_mw"].dropna()
    return None


# ---------------------------------------------------------------- programme
def main(brut: pd.DataFrame | None = None, argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--p", type=int, default=336, help="ordre de l'AR (retards 48..p), défaut 336")
    ap.add_argument("--graines", default="42,123,456", help="graines séparées par des virgules")
    ap.add_argument("--profondeur", type=int, default=7, help="max_depth de XGBoost")
    ap.add_argument("--min-poids", type=float, default=5, help="min_child_weight de XGBoost")
    ap.add_argument("--arbres-max", type=int, default=8000, help="plafond d'arbres (réduire pour tester)")
    ap.add_argument("--sans-emboite", action="store_true", help="saute la validation emboîtée (B)")
    ap.add_argument("--fichier-commun", choices=["hybride", "seul"], default="hybride",
                    help="modèle écrit dans resultats/comparaison/xgboost_predictions_2024.parquet")
    args = ap.parse_args(argv)
    if args.p < D:
        raise SystemExit(f"--p doit valoir au moins {D}.")
    graines = tuple(int(g) for g in args.graines.split(","))
    PARAMS["n_estimators"] = args.arbres_max
    t_debut = time.time()

    df_mes, df, features, cat = donnees(brut)
    an = df.index.year
    colonnes_d = [c for c in features if c not in cat and not c.startswith(("lag_", "moy_"))
                  and c not in PAS_POUR_D]
    t0 = df_mes.index[0]
    modeles = {"seul": list(features), "hybride": list(features) + ["ar_prevision"]}
    print(f"\n{len(features)} variables, catégorielles : {cat}")
    print(df[an >= 2022].groupby([df.index.year[an >= 2022], "source_meteo"]).size().to_string())

    # ---- A. officiel : <= 2023, arrêt anticipé sur 2024
    print("\n=== A. officiel : entraînement <= 2023, arrêt anticipé sur 2024 ===")
    dA = df.assign(ar_prevision=construire_z(2023, df_mes, df, colonnes_d, t0, args.p))
    train, valid = dA[an <= 2023], dA[an == 2024]
    pred_a: dict[tuple[str, int], pd.Series] = {}
    arbres_a: dict[tuple[str, int], int] = {}
    for g in graines:
        for nom, cols in modeles.items():
            m, nb = ajuster(train, valid, cols, g, args)
            pred_a[(nom, g)] = pd.Series(predire(m, valid[cols], nb), index=valid.index)
            arbres_a[(nom, g)] = nb
            print(f"A {nom:8s} graine {g} : arrêt à {nb} arbres ({time.time() - t_debut:.0f} s)", flush=True)
    g0 = 42 if 42 in graines else graines[0]

    # ---- fichier commun (consignes § 1) : toutes les heures 2024
    SORTIE.mkdir(parents=True, exist_ok=True)
    FICHIER_COMMUN.parent.mkdir(parents=True, exist_ok=True)
    commun = pd.DataFrame({"heure_utc": valid.index, "reel_mw": valid[CIBLE].to_numpy(),
                           "prevu_mw": pred_a[(args.fichier_commun, g0)].to_numpy(),
                           "rte_j1_mw": valid[RTE].to_numpy(),
                           "source_meteo": valid["source_meteo"].to_numpy()})
    commun.to_parquet(FICHIER_COMMUN, index=False)
    print(f"Fichier commun ({args.fichier_commun}, graine {g0}) : {FICHIER_COMMUN} ({len(commun)} heures)")

    # ---- B. emboîté (consignes § 6)
    lignes_b = []
    if not args.sans_emboite:
        print("\n=== B. emboîté : entraîner <= A-2, arrêt sur A-1, réentraîner <= A-1, noter A ===")
        for annee in (2022, 2023, 2024):
            d0 = df.assign(ar_prevision=construire_z(annee - 2, df_mes, df, colonnes_d, t0, args.p))
            d1 = df.assign(ar_prevision=construire_z(annee - 1, df_mes, df, colonnes_d, t0, args.p))
            v = d1[an == annee]
            note = v[v["source_meteo"].ne("mesuree") & v[RTE].notna()]
            for nom, cols in modeles.items():
                for g in graines:
                    m0, nb = ajuster(d0[an <= annee - 2], d0[an == annee - 1], cols, g, args)
                    m, nb = ajuster(d1[an <= annee - 1], None, cols, g, args, arbres=nb)
                    p = pd.Series(predire(m, note[cols], nb), index=note.index)
                    s = indicateurs(note[CIBLE], p)
                    lignes_b.append({"annee": annee, "modele": nom, "graine": g, "arbres": nb, **s})
                    print(f"B {annee} {nom:8s} graine {g} : {nb} arbres, MAE {s['mae']:.0f} MW "
                          f"({time.time() - t_debut:.0f} s)", flush=True)
            lignes_b.append({"annee": annee, "modele": "RTE J-1", "graine": "-", "arbres": 0,
                             **indicateurs(note[CIBLE], note[RTE])})
        tab_b = pd.DataFrame(lignes_b)
        tab_b.to_csv(SORTIE / "emboite_par_annee.csv", index=False)
        moy = (tab_b[tab_b["modele"] != "RTE J-1"].groupby(["modele", "annee"])[["mae", "rmse", "biais"]]
               .mean().round(0))
        print("\nValidation emboîtée, moyenne des graines :")
        print(moy.to_string())

    # ---- heures notées 2024 (§ 4)
    note = valid[valid["source_meteo"].ne("mesuree") & valid[RTE].notna()]
    autres = {nom: lire_fichier_equipe(nom) for nom in ("lightgbm", "catboost")}
    for nom, p in autres.items():
        if p is not None:
            note = note[note.index.isin(p.index)]
    y = note[CIBLE]
    print(f"\n=== Validation 2024 : {len(y)} heures notées "
          f"({(note['source_meteo'] == 'TIGGE').sum()} TIGGE, {(note['source_meteo'] == 'Open-Meteo').sum()} "
          f"Open-Meteo) ===")
    lignes = []
    for nom in modeles:
        for g in graines:
            lignes.append({"prevision": f"XGBoost {nom} A graine {g}",
                           **indicateurs(y, pred_a[(nom, g)][y.index])})
        moyenne = pd.concat([pred_a[(nom, g)] for g in graines], axis=1).mean(axis=1)
        lignes.append({"prevision": f"XGBoost {nom} A moyenne {len(graines)} graine(s)",
                       **indicateurs(y, moyenne[y.index])})
    lignes.append({"prevision": "AR seul : d(k) + AR retards 48..p", **indicateurs(y, valid.loc[y.index, "ar_prevision"])})
    for nom, p in autres.items():
        if p is not None:
            lignes.append({"prevision": f"{nom} (fichier du dépôt)", **indicateurs(y, p[y.index])})
    lignes.append({"prevision": "RTE J-1", **indicateurs(y, note[RTE])})
    lignes.append({"prevision": "Naïve 7 jours", **indicateurs(y, note["lag_168h"])})
    tab = pd.DataFrame(lignes)
    tab.to_csv(SORTIE / "scores_2024.csv", index=False)
    print(tab.round(2).to_string(index=False))
    print("erreur = réel - prévu : biais > 0 = sous-estimé. pire_jour = plus grande erreur moyenne sur un jour.")

    # ---- l'hybride est-il vraiment meilleur ? (Diebold-Mariano + bootstrap par blocs de 168 h)
    e_h = y - pred_a[("hybride", g0)][y.index]
    e_s = y - pred_a[("seul", g0)][y.index]
    paires = [("XGBoost hybride", e_h, "XGBoost seul", e_s), ("XGBoost hybride", e_h, "RTE J-1", y - note[RTE])]
    for nom, p in autres.items():
        if p is not None:
            paires.append(("XGBoost hybride", e_h, nom, y - p[y.index]))
    comp = []
    for a, e1, b, e2 in paires:
        dm, pv = diebold_mariano(e1, e2)
        ecart, bas, haut = bootstrap_blocs(e1, e2)
        comp.append({"modele": a, "contre": b, "ecart_MAE_MW": ecart, "IC95_bas": bas, "IC95_haut": haut,
                     "DM": dm, "p": pv})
    comp = pd.DataFrame(comp)
    comp.to_csv(SORTIE / "comparaisons.csv", index=False)
    print("\nÉcart de MAE (négatif = l'hybride fait mieux), IC 95 % par bootstrap de blocs de 168 h, test DM :")
    print(comp.round(3).to_string(index=False))

    # ---- toutes les prévisions A (graine g0), pour refaire des tests ou des figures
    out = pd.DataFrame({"reel": valid[CIBLE], "xgb_29": pred_a[("seul", g0)], "hybride": pred_a[("hybride", g0)],
                        "ar_seul": valid["ar_prevision"], "rte": valid[RTE],
                        "source_meteo": valid["source_meteo"]})
    out.index.name = "heure_utc"
    out.to_parquet(SORTIE / "predictions_valid.parquet")
    print(f"\nFichiers : {FICHIER_COMMUN} et {SORTIE}/ . Terminé en {(time.time() - t_debut) / 60:.0f} min")


if __name__ == "__main__":
    main()
