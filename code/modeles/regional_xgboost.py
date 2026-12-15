"""
XGBoost : national contre régional, validation 2022-2024 sur météo prévue la veille.
Mêmes réglages que code/donnees/09_xgboost.py. Voir regional_commun.py pour la méthode.

Lancer (depuis le dossier du dépôt) :
    python code/modeles/regional_xgboost.py            # complet
    python code/modeles/regional_xgboost.py --rapide   # essai : 1 heure sur 3, sans réapprentissage
"""
import argparse

from xgboost import XGBRegressor

from regional_commun import lancer

PARAMS = dict(n_estimators=3000, learning_rate=0.03, max_depth=7, min_child_weight=5,
              subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0, tree_method="hist",
              enable_categorical=True, max_cat_to_onehot=1, random_state=0, n_jobs=-1)


class Modele:
    def __init__(self, m, n):
        self.m, self.n_arbres = m, n

    def predict(self, X):
        return self.m.predict(X)

    def shap(self, X):
        """Valeurs SHAP (TreeSHAP natif de XGBoost), une colonne par variable."""
        import xgboost as xgb
        d = xgb.DMatrix(X, enable_categorical=True)
        return self.m.get_booster().predict(d, pred_contribs=True)[:, :-1]


def entrainer(X, y, X_arret, y_arret, cat, refit_sur=None, rapide=False):
    params = dict(PARAMS, learning_rate=0.1) if rapide else PARAMS
    m = XGBRegressor(**params, early_stopping_rounds=100)
    m.fit(X, y, eval_set=[(X_arret, y_arret)], verbose=False)
    n = m.best_iteration + 1
    if refit_sur is not None:
        m = XGBRegressor(**dict(params, n_estimators=n))
        m.fit(*refit_sur, verbose=False)
    return Modele(m, n)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rapide", action="store_true")
    r = p.parse_args().rapide
    lancer("xgboost", lambda *x, **k: entrainer(*x, **k, rapide=r), rapide=r)
