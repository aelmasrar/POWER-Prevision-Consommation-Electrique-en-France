"""
LightGBM : national contre régional, validation 2022-2024 sur météo prévue la veille.
Mêmes réglages que train_lightgbm.py (Momo, choisis le 24/11/2026 par validation glissante).
Voir regional_commun.py pour la méthode.

Lancer (depuis le dossier du dépôt) :
    python code/modeles/regional_lightgbm.py            # complet
    python code/modeles/regional_lightgbm.py --rapide   # essai : 1 heure sur 3, sans réapprentissage
"""
import argparse
import warnings

import lightgbm as lgb

from regional_commun import lancer

warnings.filterwarnings("ignore", message=".*eval_set.*")

PARAMS = dict(n_estimators=8000, learning_rate=0.05, num_leaves=31,
              min_child_samples=400, subsample=0.8, subsample_freq=1,
              colsample_bytree=0.6, linear_tree=True, linear_lambda=100.0,
              random_state=42, verbose=-1)


class Modele:
    def __init__(self, m, n):
        self.m, self.n_arbres = m, n

    def predict(self, X):
        return self.m.predict(X)

    def shap(self, X):
        """Valeurs SHAP (TreeSHAP natif de LightGBM), une colonne par variable."""
        return self.m.predict(X, pred_contrib=True)[:, :-1]


def entrainer(X, y, X_arret, y_arret, cat, refit_sur=None, rapide=False):
    params = dict(PARAMS, learning_rate=0.1) if rapide else PARAMS
    m = lgb.LGBMRegressor(**params)
    m.fit(X, y, eval_set=[(X_arret, y_arret)], categorical_feature=cat or "auto",
          callbacks=[lgb.early_stopping(200, verbose=False)])
    n = m.best_iteration_ or params["n_estimators"]
    if refit_sur is not None:
        m = lgb.LGBMRegressor(**dict(params, n_estimators=n))
        m.fit(*refit_sur, categorical_feature=cat or "auto")
    return Modele(m, n)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rapide", action="store_true")
    r = p.parse_args().rapide
    lancer("lightgbm", lambda *x, **k: entrainer(*x, **k, rapide=r), rapide=r)
