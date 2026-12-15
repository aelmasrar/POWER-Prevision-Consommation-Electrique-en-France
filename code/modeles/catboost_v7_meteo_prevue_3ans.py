"""CatBoost v7 : validation 3 ans notée avec la météo PRÉVUE la veille (ECMWF, TIGGE).

Jusqu'à v6, seule l'année 2024 avait une météo prévue (Open-Meteo) : les plis 2022 et 2023
étaient notés avec la météo MESURÉE, donc trop optimistes. Le groupe a téléchargé la
prévision ECMWF de la veille (archive TIGGE, run 00 h UTC de J-1, échéances 24-48 h) pour
2022-2024 : les 3 plis peuvent enfin être notés comme en vrai.

Protocole (le même que v6, seule la météo des années notées change) :
  - 36 variables (v3 sans Tempo + est_pont), depth 6, l2 30, 3 graines (42, 7, 2025) ;
  - 3 plis : 2012-2021 -> 2022 ; 2012-2022 -> 2023 ; 2012-2023 -> 2024 ; on garde la MOYENNE ;
  - entraînement TOUJOURS sur la météo mesurée (on apprend sur le passé mesuré) ;
  - les moyennes de température 24 h / 72 h sont recalculées sur la série prévue ;
  - mêmes heures notées pour tous les essais (heures sans conso ou sans prévision retirées).
Essais :
  A. « météo mesurée »      : référence optimiste (la météo du lendemain serait connue) ;
  B. « météo prévue TIGGE » : le score honnête ;
  C. « prévue TIGGE corrigée du biais » : la prévision TIGGE est trop froide d'environ 0,6 °C
     (biais stable d'une année à l'autre, sans doute l'altitude des points de grille). On
     retire le biais moyen par mois x heure, ESTIMÉ SUR LES ANNÉES PRÉCÉDENTES SEULEMENT
     (2023 corrigée avec 2022, 2024 avec 2022-2023). Pas possible pour 2022 (aucune prévision
     avant) : C n'est noté que sur 2023 et 2024, à comparer à B sur ces deux années.
Le nombre d'arbres est choisi par arrêt anticipé sur l'année notée (comme v3-v6).
2025 n'est pas lue (TEST_FINAL = False dans commun.py).

Entrée en plus de la base : donnees/meteo_prevue_tigge/meteo_prevue_tigge_horaire.parquet
(fusion des 5 parts TIGGE du groupe, 2022-2024, 12 régions + FR, heure UTC).

Usage (Spyder, Exécuter, sans argument ; ~25 min sur 4 cœurs) :
    python code/modeles/catboost_v7_meteo_prevue_3ans.py
Sorties dans code/modeles/resultats/v7_meteo_prevue_3ans/ :
    par_pli.csv (1 ligne par essai x année x graine), resume.csv (moyennes),
    biais_tigge_mois_heure.csv, predictions_2022_2024.parquet (toutes les graines),
    indicateurs.csv (MAPE, MAE, RMSE, R2, biais, pire heure, pire jour ; CatBoost et RTE)
"""
from __future__ import annotations

import itertools
import time
from pathlib import Path

import numpy as np
import pandas as pd

import catboost_v3_meteo_prevue_cv as v3
from catboost_v5_ponts import ESSAIS, REGLAGE, scores_jours, verifier_ponts
from commun import CIBLE, RACINE, REFERENCE_RTE, ajouter_features_v0, charger_base, metriques

SORTIE = Path(__file__).resolve().parent / "resultats" / "v7_meteo_prevue_3ans"
FICHIERS_TIGGE = [RACINE / "donnees" / "meteo_prevue_tigge" / "meteo_prevue_tigge_horaire.parquet",
                  RACINE.parent / "POWER-github" / "donnees" / "base" / "meteo_prevue_tigge_horaire.parquet"]
METEO = v3.METEO
FEATURES = ESSAIS["avec est_pont"]
ANNEES = v3.ANNEES_CV                       # 2022, 2023, 2024
GRAINES = v3.GRAINES


def indicateurs(reel: pd.Series, prevu, prefixe: str = "") -> dict:
    """Indicateurs habituels du groupe (script commun de comparaison) + pires erreurs.
    erreur = prévu - réel (MW) ; pire jour = plus grosse erreur moyenne d'un jour (heure de Paris)."""
    e = pd.Series(np.asarray(prevu, dtype=float), index=reel.index) - reel
    ok = e.notna()
    e, r = e[ok], reel[ok]
    jour = e.groupby(e.index.tz_convert("Europe/Paris").date).mean()
    return {f"{prefixe}MAPE %": float((e.abs() / r).mean() * 100),
            f"{prefixe}MAE MW": float(e.abs().mean()),
            f"{prefixe}RMSE MW": float(np.sqrt((e ** 2).mean())),
            f"{prefixe}R2": float(1 - (e ** 2).sum() / ((r - r.mean()) ** 2).sum()),
            f"{prefixe}biais MW": float(e.mean()),
            f"{prefixe}pire heure MW": float(e.abs().max()),
            f"{prefixe}pire heure date": str(e.abs().idxmax().tz_convert("Europe/Paris")),
            f"{prefixe}pire jour MW": float(jour.abs().max()),
            f"{prefixe}pire jour date": str(jour.abs().idxmax())}


def lire_tigge(index: pd.DatetimeIndex) -> pd.DataFrame:
    f = next((f for f in FICHIERS_TIGGE if f.exists()), None)
    if f is None:
        raise SystemExit("Météo prévue TIGGE introuvable. Attendu : " + str(FICHIERS_TIGGE[0]))
    p = pd.read_parquet(f).xs("FR", level="code_region")[METEO].astype(float)
    p.index = pd.to_datetime(p.index, utc=True)
    if p.index.duplicated().any():
        raise SystemExit("Heures en double dans la météo prévue TIGGE")
    print(f"Météo prévue TIGGE : {f.name}, {len(p)} h du {p.index.min()} au {p.index.max()}, "
          f"{int(p['temperature_c'].isna().sum())} h sans température")
    return p.reindex(index)


def remplacer(brut: pd.DataFrame, meteo: pd.DataFrame) -> pd.DataFrame:
    """Base où la météo est remplacée là où `meteo` est complète, features recalculées."""
    ok = meteo.notna().all(axis=1)
    d = brut.copy()
    for c in METEO:
        d[c] = d[c].astype(float)
        d.loc[ok, c] = meteo.loc[ok, c]
    return ajouter_features_v0(d)


def biais_mois_heure(prevue: pd.DataFrame, mesuree: pd.DataFrame, annees: list[int]) -> pd.DataFrame:
    """Biais moyen (prévue - mesurée) par mois x heure UTC, sur les années données."""
    i = prevue.index[prevue.index.year.isin(annees)]
    e = (prevue.loc[i] - mesuree.loc[i, METEO].astype(float))
    return e.groupby([i.month, i.hour]).mean()


def corriger(prevue: pd.DataFrame, biais: pd.DataFrame, annee: int) -> pd.DataFrame:
    p = prevue[prevue.index.year == annee]
    cle = pd.MultiIndex.from_arrays([p.index.month, p.index.hour])
    b = biais.reindex(cle).to_numpy()
    c = p - b
    # mêmes bornes physiques que le nettoyage TIGGE
    c["humidite_pct"] = c["humidite_pct"].clip(0, 100)
    for n in ("vent_ms", "rayonnement_wm2", "ensoleillement_min", "precipitation_mm"):
        c[n] = c[n].clip(lower=0)
    c["ensoleillement_min"] = c["ensoleillement_min"].clip(upper=60)
    return c


def resumer(d: pd.DataFrame) -> pd.DataFrame:
    """Moyenne des graines par année, puis moyenne des années. Deux périodes : 3 ans
    (2022-2024) et 2023-2024 (seule période où l'essai C existe), pour comparer à égalité."""
    par_annee = d.groupby(["essai", "annee_valid"], sort=False).mean(numeric_only=True)
    lignes = {}
    for essai in d["essai"].unique():
        e = par_annee.xs(essai, level="essai")
        r = {f"MAPE {a}": e["MAPE valid"].get(a, np.nan) for a in ANNEES}
        for periode, ans in (("3 ans", list(ANNEES)), ("2023-2024", [2023, 2024])):
            ok = all(a in e.index for a in ans)
            for col, nom in (("MAPE valid", "MAPE"), ("RMSE valid", "RMSE MW"),
                             ("biais MW", "biais MW"), ("MAPE ponts", "MAPE ponts"),
                             ("MAPE RTE J-1", "MAPE RTE J-1")):
                r[f"{nom} {periode}"] = e.loc[ans, col].mean() if ok else np.nan
        r["arbres (moy.)"] = e["arbres"].mean()
        r["écart-type entre graines (moy.)"] = (d[d["essai"] == essai].groupby("annee_valid")
                                                ["MAPE valid"].std().mean())
        lignes[essai] = r
    return pd.DataFrame(lignes).T


def tableau_indicateurs(d: pd.DataFrame) -> pd.DataFrame:
    """Indicateurs par essai et par période. Moyenne des graines, puis : moyenne des années pour
    MAPE, MAE, RMSE, R2, biais ; la plus grande des années pour la pire heure et le pire jour."""
    moy = ["MAPE %", "MAE MW", "RMSE MW", "R2", "biais MW"]
    pires = ["pire heure MW", "pire jour MW"]
    lignes = []
    rte = d[d["essai"] == d["essai"].iloc[0]]
    blocs = [(e, d[d["essai"] == e], "") for e in d["essai"].unique()] + [("RTE J-1", rte, "RTE ")]
    for periode, ans in (("2022-2024", list(ANNEES)), ("2023-2024", [2023, 2024])):
        for nom, x, pre in blocs:
            x = x[x["annee_valid"].isin(ans)]
            if sorted(x["annee_valid"].unique()) != ans:
                continue
            a = x.groupby("annee_valid")[[pre + c for c in moy + pires]].mean()
            r = {"période": periode, "essai": nom}
            r.update({c: a[pre + c].mean() for c in moy})
            r.update({c: a[pre + c].max() for c in pires})
            for c in ("pire heure", "pire jour"):
                an = a[pre + c + " MW"].idxmax()
                g = x[x["annee_valid"] == an]
                r[c + " date"] = g.loc[g[pre + c + " MW"].idxmax(), pre + c + " date"]
            lignes.append(r)
    return pd.DataFrame(lignes)


def main() -> None:
    verifier_ponts()
    brut = charger_base()
    if "est_pont" not in brut.columns:
        raise SystemExit("La base n'a pas est_pont : relancer après 12_ajouter_ponts.py")
    tigge = lire_tigge(brut.index)
    dispo = tigge.notna().all(axis=1)
    SORTIE.mkdir(parents=True, exist_ok=True)

    base_mes = ajouter_features_v0(brut)
    base_prv = remplacer(brut, tigge)
    # Essai C : une base par année notée, biais estimé sur les années précédentes seulement
    base_cor, biais_tous = {}, []
    for a in ANNEES:
        avant = [y for y in ANNEES if y < a]
        if not avant:
            continue
        b = biais_mois_heure(tigge[dispo], brut, avant)
        biais_tous.append(b.assign(annee_corrigee=a))
        cor = tigge.copy()
        cor.loc[cor.index.year == a] = corriger(tigge, b, a)
        base_cor[a] = remplacer(brut, cor)
    pd.concat(biais_tous).rename_axis(["mois", "heure_utc"]).to_csv(SORTIE / "biais_tigge_mois_heure.csv")

    v3.FEATURES = FEATURES
    lignes, preds = [], {}
    essais = [("A. météo mesurée", base_mes), ("B. météo prévue TIGGE", base_prv),
              ("C. prévue TIGGE corrigée du biais", None)]
    for (nom, base), annee, graine in itertools.product(essais, ANNEES, GRAINES):
        if base is None:
            if annee not in base_cor:
                continue
            base = base_cor[annee]
        t0 = time.time()
        train = v3.annees(base_mes, 2012, annee - 1)
        valid = v3.annees(base, annee, annee)
        valid = valid[dispo.reindex(valid.index).to_numpy()]
        m = v3.entrainer(train, valid, REGLAGE, graine)
        p = v3.predire(m, valid)
        s = metriques(valid[CIBLE], p)
        res = {"essai": nom, "annee_valid": annee, "graine": graine,
               "arbres": m.get_best_iteration() + 1, "heures": s["n_heures"],
               "MAPE valid": s["MAPE_%"], "RMSE valid": s["RMSE_MW"],
               "biais MW": float(np.mean(p - valid[CIBLE].to_numpy()))}
        res.update(scores_jours(valid, p))
        res.update(indicateurs(valid[CIBLE], p))
        res.update(indicateurs(valid[CIBLE], valid[REFERENCE_RTE], "RTE "))
        res["MAPE RTE J-1"] = metriques(valid[CIBLE], valid[REFERENCE_RTE])["MAPE_%"]
        lignes.append(res)
        preds[(nom, annee, graine)] = pd.Series(p, index=valid.index)
        print(f"{nom:36s} {annee} graine {graine:4d} : {res['MAPE valid']:.3f} % "
              f"(RTE {res['MAPE RTE J-1']:.2f} %), biais {res['biais MW']:+.0f} MW, "
              f"{res['arbres']} arbres ({time.time() - t0:.0f} s)", flush=True)
        pd.DataFrame(lignes).to_csv(SORTIE / "par_pli.csv", index=False)

    d = pd.DataFrame(lignes)
    resume = resumer(d)
    resume.to_csv(SORTIE / "resume.csv")
    tableau_indicateurs(d).to_csv(SORTIE / "indicateurs.csv", index=False)
    pd.DataFrame({f"{k[0]} | {k[1]} | {k[2]}": v for k, v in preds.items()}).to_parquet(
        SORTIE / "predictions_2022_2024.parquet")
    print("\nMoyennes sur 3 graines :\n", resume.round(3).T.to_string())


if __name__ == "__main__":
    main()
