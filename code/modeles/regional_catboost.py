"""
CatBoost : national contre régional, validation 2022-2024 sur météo prévue la veille.
Aucun script CatBoost n'était dans le dépôt : réglages standards de CatBoost pour une grosse
régression (profondeur 8, pas 0,06), arrêt anticipé sur 2021. La région est passée en
variable catégorielle, que CatBoost encode lui-même. Voir regional_commun.py pour la méthode.

Lancer (depuis le dossier du dépôt) :
    python code/modeles/regional_catboost.py            # complet
    python code/modeles/regional_catboost.py --rapide   # essai : 1 heure sur 3, sans réapprentissage
"""
import argparse

from catboost import CatBoostRegressor

from regional_commun import lancer

PARAMS = dict(iterations=8000, learning_rate=0.05, depth=6, l2_leaf_reg=30,
              loss_function="RMSE", random_seed=42, thread_count=-1, verbose=False,
              allow_writing_files=False)


def texte(X, cat):
    if not cat:
        return X
    X = X.copy()
    for c in cat:
        X[c] = X[c].astype(str)
    return X


class Modele:
    def __init__(self, m, n, cat):
        self.m, self.n_arbres, self.cat = m, n, cat

    def predict(self, X):
        return self.m.predict(texte(X, self.cat))

    def shap(self, X):
        """Valeurs SHAP (natives de CatBoost), une colonne par variable."""
        from catboost import Pool
        pool = Pool(texte(X, self.cat), cat_features=self.cat or None)
        return self.m.get_feature_importance(pool, type="ShapValues")[:, :-1]


def entrainer(X, y, X_arret, y_arret, cat, refit_sur=None, rapide=False):
    params = dict(PARAMS, learning_rate=0.15) if rapide else PARAMS
    m = CatBoostRegressor(**params, od_type="Iter", od_wait=200, use_best_model=True)
    m.fit(texte(X, cat), y, cat_features=cat or None, eval_set=(texte(X_arret, cat), y_arret))
    n = m.get_best_iteration() + 1
    if refit_sur is not None:
        m = CatBoostRegressor(**dict(params, iterations=n))
        m.fit(texte(refit_sur[0], cat), refit_sur[1], cat_features=cat or None)
    return Modele(m, n, cat)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rapide", action="store_true")
    r = p.parse_args().rapide
    lancer("catboost", lambda *x, **k: entrainer(*x, **k, rapide=r), rapide=r)
