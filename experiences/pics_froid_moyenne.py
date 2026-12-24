import sys; sys.path.insert(0, ".")
import numpy as np, lightgbm as lgb, pandas as pd
import evaluer_meteo_prevue as ev, train_lightgbm as base
from queues_erreurs_lightgbm import queues
T = base.TARGET_COL
d, f32, cat = base.preparer(ev.charger().copy())

def X_thermique(df):
    """Base linéaire de thermosensibilité : gradient de chauffage par heure."""
    h = df["heure"].values
    H = np.eye(24)[h]                                   # niveau par heure
    hdd24 = np.clip(15 - df["temp_moy_24h"].values, 0, None)
    hdd72 = np.clip(15 - df["temp_moy_72h"].values, 0, None)
    cdd = np.clip(df["temperature_c"].values - 22, 0, None)
    we = df["est_weekend"].values[:, None]
    return np.hstack([H, H * hdd24[:, None], hdd72[:, None], cdd[:, None], we, we * hdd24[:, None]])

def ajuster(tr, va, feats, ytr, yva, lin=False, g=42):
    m = lgb.LGBMRegressor(**{**base.PARAMS, "linear_tree": lin, "random_state": g})
    m.fit(tr[feats], ytr, eval_set=[(va[feats], yva)], categorical_feature=cat,
          callbacks=[lgb.early_stopping(100, verbose=False)])
    return m

rows = []
for annee in (2022, 2023, 2024):
    tr, va = d[d.index.year < annee].copy(), d[d.index.year == annee].copy()
    h = va.index[va.prevision_j1_mw.notna()]
    y = va.loc[h, T]
    pic, froid = y > 75000, va.loc[h, "temp_moy_24h"] < 3
    # base thermique ajustée sur le train seul
    beta, *_ = np.linalg.lstsq(X_thermique(tr), tr[T].values, rcond=None)
    b_tr, b_va = X_thermique(tr) @ beta, X_thermique(va) @ beta
    hdd = lambda df: np.clip(15 - df["temp_moy_24h"], 0, None)
    for df in (tr, va):
        df["hdd24"] = hdd(df); df["hdd72"] = np.clip(15 - df["temp_moy_72h"], 0, None)
        df["base_thermique"] = X_thermique(df) @ beta
    fdj = f32 + ["hdd24", "hdd72"]
    for g in (42, 1, 2):
        mA = ajuster(tr, va, fdj, tr[T], va[T], g=g)
        mB = ajuster(tr, va, fdj + ["base_thermique"], tr[T] - b_tr, va[T] - b_va, g=g)
        pA = mA.predict(va.loc[h, fdj])
        pB = mB.predict(va.loc[h, fdj + ["base_thermique"]]) + pd.Series(b_va, index=va.index).loc[h].values
        for nom, p, arb in (("dj", pA, mA.best_iteration_), ("résidu+dj", pB, mB.best_iteration_),
                            ("moyenne dj/résidu", (pA + pB) / 2, 0)):
            e = pd.Series(p, index=h) - y
            s = queues(e)
            s["mae_pics"] = float(e[pic].abs().mean()) if pic.any() else np.nan
            s["mae_froid"] = float(e[froid].abs().mean()) if froid.any() else np.nan
            rows.append(dict(annee=annee, piste=nom, graine=g, arbres=arb, **s))
            print(f"{annee} g{g:2d} {nom:18s} arbres {arb:5d} MAE {s['mae']:5.0f} inf {s['norme_inf']:6.0f} pics {s['mae_pics']:5.0f} froid {s['mae_froid']:5.0f}", flush=True)
r = pd.DataFrame(rows); r.to_csv(sys.argv[1], index=False)
print(r.pivot_table(index="piste", columns="annee", values=["mae", "mae_pics", "mae_froid", "norme_inf"], aggfunc="mean").round(0).to_string())
print(r.groupby("piste")[["mae", "rmse", "norme_inf", "mae_froid"]].mean().round(0).sort_values("mae").to_string())
