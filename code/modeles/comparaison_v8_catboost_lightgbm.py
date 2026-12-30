"""LightGBM officiel et CatBoost v8 notés de la même façon sur 2022, 2023 et 2024.

Complète catboost_v8_consignes_communes.py (à lancer avant) :
  - LightGBM (réglage officiel PARAMS de train_lightgbm.py) en validation emboîtée (consignes § 6) ;
  - les deux modèles avec l'arrêt anticipé sur l'année notée (protocole_commun.md § 8),
    pour mesurer l'optimisme de cette méthode.
Mêmes données, mêmes heures notées, 3 graines. Aucune lecture de 2025.

Usage (Spyder, Exécuter ; environ 12 min) : sortie resultats/v8_consignes/lightgbm_et_catboost_3ans.csv
"""
import lightgbm as lgb
import pandas as pd

import catboost_v8_consignes_communes as v8

tl = v8.tl


def lightgbm(train, arret, f, c, graine, arbres=None):
    p = {**tl.PARAMS, "random_state": graine}
    if arbres:
        m = lgb.LGBMRegressor(**{**p, "n_estimators": arbres})
        return m.fit(train[f], train[v8.CIBLE], categorical_feature=c)
    return lgb.LGBMRegressor(**p).fit(
        train[f], train[v8.CIBLE], eval_set=[(arret[f], arret[v8.CIBLE])], eval_metric="l2",
        categorical_feature=c, callbacks=[lgb.early_stopping(100, verbose=False)])


def main(df=None):
    d, f, c = v8.donnees(df)
    an, lignes = d.index.year, []

    def noter(modele, methode, annee, graine, arbres, m):
        v = d[(an == annee) & d["source_meteo"].ne("mesuree") & d[v8.RTE].notna()]
        s = v8.indicateurs(v[v8.CIBLE], pd.Series(m.predict(v[f]), index=v.index))
        lignes.append({"modele": modele, "methode": methode, "annee": annee,
                       "graine": graine, "arbres": arbres, **s})
        print(modele, methode, annee, graine, f"MAE {s['MAE']:.0f} MW", flush=True)

    for a in (2022, 2023, 2024):
        for g in v8.GRAINES:
            m = lightgbm(d[an <= a - 1], d[an == a], f, c, g)
            noter("LightGBM", "arret_sur_annee_notee", a, g, m.best_iteration_, m)
            n = lightgbm(d[an <= a - 2], d[an == a - 1], f, c, g).best_iteration_
            noter("LightGBM", "emboite", a, g, n, lightgbm(d[an <= a - 1], None, f, c, g, n))
            m = v8.entrainer(d[an <= a - 1], d[an == a], f, c, g)
            noter("CatBoost", "arret_sur_annee_notee", a, g, m.get_best_iteration() + 1, m)
    pd.DataFrame(lignes).to_csv(v8.SORTIE / "lightgbm_et_catboost_3ans.csv", index=False)


if __name__ == "__main__":
    main()
