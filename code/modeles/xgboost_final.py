"""Prévision nationale à J-1 : XGBoost, pondération et correction des résidus."""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
import xgboost as xgb
from dotenv import load_dotenv

if __package__:
    from .residus_xgboost import RETARDS, preparer_residus, corriger_prevision, correlations_annuelles
else:
    from residus_xgboost import RETARDS, preparer_residus, corriger_prevision, correlations_annuelles

RACINE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RACINE))
ANNEES = (2022, 2023, 2024)
GRAINES = (42, 123, 456)
CIBLE = "conso_mw"
RTE = "prevision_j1_mw"
BASE = dict(objective="reg:squarederror", eval_metric="mae", tree_method="hist",
            max_depth=7, learning_rate=.03, min_child_weight=5, subsample=.8,
            colsample_bytree=.8, reg_alpha=0., reg_lambda=1., gamma=0.,
            seed=42, nthread=4, verbosity=0)
BETA = (0, .1, .3, .5, 1, 2, 3, 5, 10)
PLANCHERS = (0, .01, .05, .1, .25, .5)
INDICATEURS = ["MAE", "RMSE", "MAPE", "R2", "biais", "pire_heure", "pire_jour",
               "MAE_pics", "MAE_froid", "queue_4sigma", "kurtosis", "JB"]
optuna.logging.set_verbosity(optuna.logging.WARNING)


def journal(titre, objectif, fait, resultat, chiffres, suite):
    fichier = RACINE / "journal/amine.md"
    fichier.parent.mkdir(parents=True, exist_ok=True)
    with fichier.open("a", encoding="utf-8") as f:
        f.write(f"\n## {pd.Timestamp.now(tz='Europe/Paris').date()} : {titre}\n\n"
                f"- **Objectif** : {objectif}\n- **Ce qui a été fait** : {fait}\n"
                f"- **Résultat** : {resultat}\n- **Chiffres** : {chiffres}\n"
                f"- **Suite** : {suite}\n")
    print(titre, chiffres, flush=True)


def ecrire_json(path, valeur):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(valeur, ensure_ascii=False, indent=2, allow_nan=False),
                    encoding="utf-8")


def donnees(cache=None):
    """Réutilise les transformations et les sources météo communes."""
    import train_lightgbm as tl
    if cache:
        d = pd.read_parquet(cache / "donnees_neon/base_fr_2012_2024.parquet").set_index("heure_utc")
        o = pd.read_parquet(cache / "donnees_neon/open_meteo_fr_2024.parquet").set_index("heure_utc")
        tl.DOSSIER_TIGGE = str(cache / "donnees_meteo")
        tl.charger_meteo_prevue = lambda: o[tl.COLS_METEO]
    else:
        import os
        from sqlalchemy import create_engine, text
        load_dotenv(RACINE / ".env")
        # Ne pas charger les données du test 2025.
        with create_engine(os.environ["DATABASE_URL"]).connect() as con:
            d = pd.read_sql(text("SELECT * FROM v_base_modele WHERE heure_utc < '2025-01-01' ORDER BY heure_utc"), con)
        d = d.set_index("heure_utc")
        tl.DOSSIER_TIGGE = str(RACINE / "donnees/meteo_prevue_tigge")
    d.index = pd.to_datetime(d.index, utc=True)
    d = d.sort_index().loc[lambda x: x.index.year <= 2024].copy()
    if "code_region" in d:
        d = d[d.code_region.eq("FR")]
    assert d.index.is_unique
    t = tl.charger_meteo_tigge()
    o = tl.charger_meteo_prevue()
    t_ok = t.notna().all(axis=1).reindex(d.index, fill_value=False)
    o_ok = o.notna().all(axis=1).reindex(d.index, fill_value=False)
    source = pd.Series(np.select([t_ok, o_ok], ["TIGGE", "Open-Meteo"], default="mesuree"), index=d.index)
    temperature = d.temperature_c.copy()
    d = tl.avec_meteo_prevue(d, tl.meteo_tigge_comblee(), annees=ANNEES, combler=True)
    d, features, cat = tl.preparer(d)
    assert len(features) == 33 and set(cat) == {"saison", "nom_ferie"}, features
    assert not set(features) & {CIBLE, RTE, "prevision_j_mw"}
    for c in features:
        d[c] = d[c].astype(str) if c in cat else d[c].astype("float32")
    d["source_meteo"] = source.reindex(d.index)
    d["temperature_mesuree"] = temperature.reindex(d.index)
    d["note"] = d.source_meteo.ne("mesuree") & d[RTE].notna()
    return d, features, cat


def scores(d, pred):
    from scipy.stats import jarque_bera, kurtosis
    e = d[CIBLE].to_numpy(dtype=float) - np.asarray(pred, dtype=float)
    y = d[CIBLE].to_numpy(dtype=float)
    a = np.abs(e)
    es = pd.Series(e, index=d.index)
    jour = es.groupby(es.index.tz_convert("Europe/Paris").date).mean()
    s = np.std(e)
    pics = y > 75000
    froid = d.temperature_mesuree.to_numpy() < 3
    return dict(MAE=float(a.mean()), RMSE=float(np.sqrt((e**2).mean())),
                MAPE=float(100 * (a / y).mean()), R2=float(1 - (e**2).sum()/((y-y.mean())**2).sum()),
                biais=float(e.mean()), pire_heure=float(a.max()), pire_jour=float(jour.abs().max()),
                MAE_pics=float(a[pics].mean()) if pics.any() else None,
                MAE_froid=float(a[froid].mean()) if froid.any() else None,
                queue_4sigma=int((np.abs(e-e.mean()) > 4*s).sum()),
                kurtosis=float(kurtosis(e)), JB=float(jarque_bera(e).statistic), heures=len(d))


def matrice(train, valid, features, cat):
    a, b = train[features].copy(), valid[features].copy()
    for c in cat:
        niveaux = sorted(a[c].unique())
        dtype = pd.CategoricalDtype(niveaux + ["__inconnu__"])
        a[c] = a[c].astype(dtype)
        b[c] = b[c].where(b[c].isin(niveaux), "__inconnu__").astype(dtype)
    return (xgb.DMatrix(a, label=train[CIBLE], enable_categorical=True, nthread=4),
            xgb.DMatrix(b, label=valid[CIBLE], enable_categorical=True, nthread=4))


def limite(annee):
    return pd.Timestamp(f"{annee}-01-01", tz="UTC") - pd.Timedelta(hours=48)


def pli(d, annee, features, cat):
    an = d.index.year
    train1 = d[d.index < limite(annee-1)]
    val = d[(an == annee-1) & (d.index < limite(annee))]
    val = val[val.note] if annee-1 >= 2022 else val[val[RTE].notna()]
    train2 = d[d.index < limite(annee)]
    test = d[an == annee]
    a, b = matrice(train1, val, features, cat)
    c, e = matrice(train2, test, features, cat)
    return train1, train2, test, a, b, c, e


def poids(index, beta, plancher):
    age = (index.max()-index).total_seconds().to_numpy()/(365.25*86400)
    w = plancher + (1-plancher)*np.exp(-beta*age)
    return (w/w.mean()).astype("float32")


def entrainer(f, params, beta=0, plancher=0, shap=False):
    a, b, test, d1, dv, d2, dt = f
    for m, index in [(d1, a.index), (d2, b.index)]:
        m.set_weight(poids(index, beta, plancher) if beta else np.array([], dtype="float32"))
    m = xgb.train(params, d1, num_boost_round=8000, evals=[(dv, "validation")],
                  early_stopping_rounds=100, verbose_eval=False)
    n = m.best_iteration+1
    m = xgb.train(params, d2, num_boost_round=n, verbose_eval=False)
    pred = pd.Series(m.predict(dt).astype(float), index=test.index)
    note = test.note if test.index.year[0] >= 2022 else test[RTE].notna()
    s = scores(test[note], pred[note])
    s["arbres"] = n
    imp = None
    if shap:
        idx = np.linspace(0, len(pred)-1, min(800, len(pred)), dtype=int)
        phi = m.predict(dt.slice(idx), pred_contribs=True)
        assert np.allclose(phi.sum(axis=1), pred.iloc[idx], atol=.5, rtol=2e-5)
        imp = np.abs(phi[:, :-1]).mean(axis=0).tolist()
    return s, pred, imp


def moyenne(lignes):
    return {c: float(pd.DataFrame(lignes)[c].mean()) for c in INDICATEURS
            if pd.DataFrame(lignes)[c].notna().any()}


def bilan(lignes):
    m = moyenne(lignes)
    return f"MAE {m['MAE']:.2f} MW, RMSE {m['RMSE']:.2f} MW, MAPE {m['MAPE']:.4f} %"


def evaluer(plis, params, beta=0, p=0, shap=False):
    lignes, pred, imp = [], [], []
    for an, f in plis.items():
        s, pre, sv = entrainer(f, params, beta, p, shap)
        lignes.append({"annee": an, **s})
        pred.append(pre)
        if sv is not None:
            imp.append(sv)
    return lignes, pd.concat(pred).sort_index(), imp


def proposer(t):
    p = {**BASE, "learning_rate": t.suggest_float("learning_rate", .01, .15, log=True),
         "max_depth": t.suggest_int("max_depth", 3, 10),
         "min_child_weight": t.suggest_int("min_child_weight", 1, 100),
         "subsample": t.suggest_float("subsample", .6, 1),
         "colsample_bytree": t.suggest_float("colsample_bytree", .6, 1)}
    for k, lo, hi in (("reg_lambda", .01, 1000), ("reg_alpha", 1e-4, 100), ("gamma", 1e-4, 100)):
        p[k] = 0. if t.suggest_categorical(k+"_zero", [True, False]) else t.suggest_float(k+"_positive", lo, hi, log=True)
    return p


def optimiser(plis, ancien=None):
    if ancien:
        # Réutilisation des 30 essais déjà réalisés sur les mêmes plis et données.
        j = json.loads((ancien/"params_retenus.json").read_text())
        params = j["params"]
        journal("Optimisation Optuna (reprise vérifiée)", "Retenir un réglage stable",
                "30 essais Optuna du 28/12, 3 meilleurs confirmés avec les graines 42, 123, 456 ; paramètres repris.",
                "Marche", f"Essai {j['trial']}, MAE moyenne trois graines {j['confirmation']['mae_mw']:.2f} MW.",
                "Recalculer les prédictions optimisées et élargir la pondération.")
        return params, {"origine": "campagne du 28/12", "trial": j["trial"], "confirmation": j["confirmation"]}
    etude = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=42))
    etude.enqueue_trial(dict(learning_rate=.03, max_depth=7, min_child_weight=5,
                             subsample=.8, colsample_bytree=.8, reg_lambda_zero=False,
                             reg_lambda_positive=1., reg_alpha_zero=True, gamma_zero=True))
    def objectif(t):
        p = proposer(t)
        lignes, _, _ = evaluer(plis, p)
        t.set_user_attr("parametres", p)
        t.set_user_attr("scores", lignes)
        journal(f"Optuna, essai {t.number}", "Choix des hyperparamètres",
                str(p), "Marche", bilan(lignes), "Continuer la recherche.")
        return moyenne(lignes)["MAE"]
    etude.optimize(objectif, n_trials=30)
    confirm = []
    for t in sorted(etude.trials, key=lambda a: a.value)[:3]:
        lignes = t.user_attrs["scores"].copy()
        for g in GRAINES[1:]:
            r, _, _ = evaluer(plis, {**t.user_attrs["parametres"], "seed": g})
            lignes += r
            journal(f"Optuna, confirmation {t.number}, graine {g}", "Stabilité du réglage",
                    str(t.user_attrs["parametres"]), "Marche", bilan(r), "Comparer les trois graines.")
        confirm.append((moyenne(lignes)["MAE"], t.number, t.user_attrs["parametres"], moyenne(lignes)))
    best = min(confirm, key=lambda x: x[0])
    return best[2], {"origine": "nouvelle recherche", "trial": best[1], "confirmation": best[3]}


def table_du_pli(d, pred, historique, par_creneau=False):
    an = pred.index[0].year
    predictions = pd.concat([historique, pred])
    return preparer_residus(d[CIBLE], predictions, d.source_meteo, limite(an), par_creneau)


def corriger(d, pred, historique, degre, par_creneau=False):
    table = table_du_pli(d, pred, historique, par_creneau)
    return corriger_prevision(table, pred, limite(pred.index[0].year), degre)


def pearson(d, pred):
    e = (d[CIBLE]-pred).loc[pred.index]
    e = e.where(d.note.reindex(e.index))
    e = e.reindex(pd.date_range(e.index.min(), e.index.max(), freq="h", tz="UTC"))
    return {str(k): {str(a): float(e[e.index.year == a].corr(e.shift(k)[e.index.year == a]))
                     for a in ANNEES} for k in RETARDS}


def final_2024(d, features, cat, params, beta, p):
    tr, va = d[d.index.year <= 2023], d[d.index.year == 2024]
    a, b = matrice(tr, va, features, cat)
    if beta:
        a.set_weight(poids(tr.index, beta, p))
    m = xgb.train(params, a, num_boost_round=8000, evals=[(b, "validation")],
                  early_stopping_rounds=100, verbose_eval=False)
    n = m.best_iteration+1
    return pd.Series(m.predict(b, iteration_range=(0, n)).astype(float), index=va.index), n


def main(args):
    d, features, cat = donnees(args.cache)
    cov = d.groupby([d.index.year, "source_meteo"]).size().loc[2022:2024].to_dict()
    n = d.groupby(d.index.year).note.sum().loc[2022:2024].to_dict()
    journal("Préparation commune", "Même météo et 33 variables que LightGBM/CatBoost",
            "Fonctions de train_lightgbm.py, données avant 2025, TIGGE puis Open-Meteo.",
            "Marche", f"Heures notées : {n} ; sources : {cov}.", "Évaluer les modèles.")
    plis = {a: pli(d, a, features, cat) for a in ANNEES}
    ref, predref, imp = evaluer(plis, BASE, shap=True)
    journal("XGBoost de référence et SHAP", "Évaluer le modèle initial et expliquer ses prédictions",
            "33 variables, validation emboîtée, 100 itérations de patience, SHAP natif XGBoost.",
            "Marche", bilan(ref), "Optimisation Optuna.")
    if args.anciens_essais:
        if not args.cache:
            raise ValueError("La reprise Optuna exige les fichiers de la campagne précédente.")
        manifeste = json.loads((args.anciens_essais/"params_retenus.json").read_text())["data_sha256"]
        for chemin, attendu in manifeste.items():
            present = hashlib.sha256((args.cache/chemin).read_bytes()).hexdigest()
            if present != attendu:
                raise ValueError(f"Les données ont changé : {chemin}")
    params, recherche = optimiser(plis, args.anciens_essais)
    opt, predopt, _ = evaluer(plis, params)
    journal("XGBoost optimisé", "Vérifier le réglage choisi", str(params), "Marche", bilan(opt),
            "Évaluer les deux familles de pondération.")
    out = args.sortie
    out.mkdir(parents=True, exist_ok=True)
    s = pd.Series(np.mean(imp, axis=0), index=features).sort_values().tail(10)
    fig, ax = plt.subplots(figsize=(6, 3.2))
    s.plot.barh(ax=ax, color="#265d9b")
    ax.set_xlabel("Moyenne des |SHAP| (MW)")
    fig.tight_layout()
    fig.savefig(out/"shap.pdf")
    plt.close(fig)
    # Recherche en deux temps : tous les beta sans plancher, puis tous les planchers
    # pour les deux meilleurs beta et deux décroissances fortes.
    variantes = [(beta, 0) for beta in BETA if beta]
    poids_scores = [{"beta": 0, "p": 0, "scores": opt}]
    if args.reprendre_poids:
        poids_scores = json.loads((out/"ponderation.json").read_text())
        assert abs(moyenne(poids_scores[0]["scores"])["MAE"]-moyenne(opt)["MAE"]) < 1e-4
        journal("Reprise des scores de pondération", "Réutiliser les réglages déjà testés",
                "Même préparation, paramètres, découpage et résultats optimisés à l'identique.",
                "Marche", f"{len(poids_scores)} configurations retrouvées.", "Recalculer le correcteur.")
    predictions = {(0, 0): predopt}
    def tester(beta, p):
        if any(v["beta"]==beta and v["p"]==p for v in poids_scores):
            return
        r, pre, _ = evaluer(plis, params, beta, p)
        poids_scores.append({"beta": beta, "p": p, "scores": r})
        predictions[(beta, p)] = pre
        journal(f"Pondération beta={beta}, p={p}", "Évaluer la décroissance temporelle",
                "Poids normalisés, mêmes plis et paramètres.", "Marche", bilan(r), "Comparer les variantes.")
        ecrire_json(out/"ponderation.json", poids_scores)
    for beta, p in variantes:
        tester(beta, p)
    meilleurs = sorted(poids_scores[1:], key=lambda x: moyenne(x["scores"])["MAE"])[:2]
    betas = sorted({v["beta"] for v in meilleurs} | {5, 10})
    for beta in betas:
        for p in PLANCHERS[1:]:
            tester(beta, p)
    def admissible(r, base):
        m, b = moyenne(r), moyenne(base)
        return (m["MAE"] < b["MAE"] and m["RMSE"] <= 1.05*b["RMSE"] and
                m["pire_heure"] <= 1.05*b["pire_heure"] and
                sum(a["MAE"] < z["MAE"] for a,z in zip(r,base)) >= 2)
    elig = [v for v in poids_scores[1:] if admissible(v["scores"], opt)]
    w = min(elig, key=lambda v: moyenne(v["scores"])["MAE"]) if elig else poids_scores[0]
    beta, p = w["beta"], w["p"]
    if (beta,p) not in predictions:
        r, pre, _ = evaluer(plis, params, beta, p)
        assert abs(moyenne(r)["MAE"]-moyenne(w["scores"])["MAE"]) < 1e-4
        predictions[(beta,p)] = pre
    pw = predictions[(beta,p)]
    journal("Choix de la pondération", "Sélectionner un gain stable", f"beta={beta}, p={p}",
            "Marche", bilan(w["scores"]), "Tester les correcteurs.")
    corr = pearson(d, predopt)
    journal("Pearson descriptif du modèle optimisé sans pondération", "Mesurer la dépendance temporelle", "Retards 48, 72, 168 h ; grille UTC.",
            "Marche", str(corr), "Régression OLS linéaire et quadratique.")
    hist = {}
    for nom, (b, pl, dev) in {"opt": (0,0,predopt), "pond": (beta,p,pw)}.items():
        if nom == "pond" and beta == 0:
            hist[nom] = hist["opt"]
            continue
        parties = []
        for a in range(2016, 2022):
            r, pre, _ = entrainer(pli(d, a, features, cat), params, b, pl)
            parties.append(pre)
            journal(f"Résidus historiques {nom} {a}", "Apprendre OLS hors échantillon",
                    "Entraînement chronologique, météo mesurée avant 2022.", "Marche",
                    f"{len(pre)} prédictions, {r['arbres']} arbres.", "Conserver les résidus historiques.")
        hist[nom] = pd.concat(parties+[dev]).sort_index()
    configs = {"Référence": (ref,predref,0,0,0,"opt"), "Optimisé": (opt,predopt,0,0,0,"opt"),
               "Pondéré": (w["scores"],pw,beta,p,0,"pond")}
    for nom, dev, b, pl in [("opt", predopt,0,0), ("pond",pw,beta,p)]:
        for degre in (1,2):
            liste, preds = [], []
            label = ("Pondéré + " if nom=="pond" else "") + ("OLS linéaire" if degre==1 else "OLS quadratique")
            for an in ANNEES:
                v = dev[dev.index.year==an]
                pre, infos = corriger(d,v,hist[nom][hist[nom].index.year<an],degre)
                test = d.loc[v.index]
                r = scores(test[test.note],pre[test.note])
                liste.append({"annee":an,**r})
                preds.append(pre)
                journal(f"{label} {an}", "Corriger les erreurs passées",
                        f"OLS degré {degre}, retards {RETARDS}, {infos['n']} lignes historiques.",
                        "Marche", f"MAE {r['MAE']:.2f} MW, RMSE {r['RMSE']:.2f} MW ; correction {infos['disponible_pct']:.2f} %.",
                        "Comparer aux prédictions non corrigées.")
            configs[label]=(liste,pd.concat(preds),b,pl,degre,nom)
    noms_creneau = ("Pondéré + biais par créneau", "Pondéré + biais + OLS linéaire",
                    "Pondéré + biais + OLS quadratique")
    scores_creneau = {label: [] for label in noms_creneau}
    predictions_creneau = {label: [] for label in noms_creneau}
    diagnostic = {}
    for an in ANNEES:
        pre = pw[pw.index.year == an]
        passe = hist["pond"][hist["pond"].index.year < an]
        table = table_du_pli(d, pre, passe, par_creneau=True)
        diagnostic[an] = correlations_annuelles(table, d.note, an, len(ANNEES)*len(RETARDS))
        journal(f"Pearson du XGBoost pondéré {an}", "Isoler la dépendance après le biais par créneau",
                "Blocs de 14 et 28 jours, 20 000 tirages, Bonferroni sur neuf corrélations.",
                "Calcul terminé", str(diagnostic[an]), "Comparer les corrections sur les mêmes heures.")
        test = d.loc[pre.index]
        for degre, label in enumerate(noms_creneau):
            estimation, _ = corriger_prevision(table, pre, limite(an), degre)
            mesures = scores(test[test.note], estimation[test.note])
            scores_creneau[label].append({"annee": an, **mesures})
            predictions_creneau[label].append(estimation)
            journal(f"{label}, {an}", "Évaluer la correction sur le pli chronologique",
                    "Biais et coefficients ajustés uniquement sur les années précédentes.",
                    "Calcul terminé", bilan([mesures]), "Comparer les configurations.")
    for degre, label in enumerate(noms_creneau):
        configs[label] = (scores_creneau[label], pd.concat(predictions_creneau[label]), beta, p, degre, "pond")
    rte = [{"annee":a,**scores(d[(d.index.year==a)&d.note], d.loc[(d.index.year==a)&d.note,RTE])} for a in ANNEES]
    naive = [{"annee":a,**scores(d[(d.index.year==a)&d.note],d.loc[(d.index.year==a)&d.note,"lag_168h"])} for a in ANNEES]
    valides = [(nom, v) for nom,v in configs.items() if nom=="Optimisé" or (nom!="Référence" and admissible(v[0], opt))]
    nom, choix = min(valides, key=lambda x:moyenne(x[1][0])["MAE"])
    _, _, b, pl, degre, hnom = choix
    # Le fichier équipe correspond au montage officiel (arrêt anticipé sur 2024).
    pre, arbres = final_2024(d, features, cat, params, b, pl)
    if degre or nom in noms_creneau:
        pre, _ = corriger(d, pre, hist[hnom][hist[hnom].index.year < 2024], degre,
                          par_creneau=nom in noms_creneau)
    test = d.loc[pre.index]
    commun = pd.DataFrame({"heure_utc":test.index, "reel_mw":test[CIBLE].values,
                           "prevu_mw":pre.values, "rte_j1_mw":test[RTE].values,
                           "source_meteo":test.source_meteo.values})
    destination = RACINE/"resultats/comparaison/xgboost_predictions_2024.parquet"
    destination.parent.mkdir(parents=True, exist_ok=True)
    commun.to_parquet(destination,index=False)
    officiel = scores(test[test.note],pre[test.note])
    officiel_rte = scores(test[test.note],test.loc[test.note,RTE])
    resume = {"parametres":params,"optuna":recherche,"variables":features,"coverage":n,
              "shap":dict(zip(features,np.mean(imp,axis=0).tolist())), "pearson":corr,
              "diagnostic_residus_ponderes": diagnostic,
              "poids": {"beta":beta,"p":p}, "configurations":{k:v[0] for k,v in configs.items()},
              "RTE":rte,"naive":naive,"choix":nom,"officiel_2024":officiel,"RTE_2024":officiel_rte,
              "arbres_officiel":arbres}
    ecrire_json(out/"resultats.json",resume)
    journal("Comparaison finale", "Retenir la configuration de développement et exporter 2024",
            f"{nom}, arrêt anticipé sur 2024 pour le parquet collectif.", "Marche",
            f"MAE moyenne {moyenne(choix[0])['MAE']:.2f} MW ; MAE officielle 2024 {officiel['MAE']:.2f} MW.",
            "Vérifier les heures communes et refaire les essais après audit TIGGE ; 2025 non évaluée.")
    print("CAMPAGNE TERMINEE", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, help="Export local Neon/TIGGE, facultatif")
    parser.add_argument("--anciens-essais", type=Path, help="Reprendre les essais Optuna après vérification")
    parser.add_argument("--sortie", type=Path, default=RACINE/"resultats/xgboost")
    parser.add_argument("--reprendre-poids", action="store_true", help="Reprendre les scores de pondération vérifiés")
    args = parser.parse_args()
    try:
        main(args)
    except Exception as exc:
        journal("Interruption de la campagne", "Exécuter le protocole", type(exc).__name__,
                "Ne marche pas", "Voir le message d'erreur local.", "Corriger puis relancer.")
        raise
