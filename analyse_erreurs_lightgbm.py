"""Où LightGBM se trompe-t-il ? Analyse des erreurs (projet POWER).

Modèle officiel (train_lightgbm.PARAMS) entraîné jusqu'en 2023, arrêt anticipé
sur 2024 mesurée, puis prédiction de 2024 avec la météo PRÉVUE la veille :
c'est le score honnête face à RTE. Mêmes heures pour LightGBM et RTE
(prévision RTE et météo prévue présentes, soit environ 8 300 heures).

Erreur = prédiction - réel : négative = on sous-estime.

Figures (dossier figures/) :
  lightgbm_07_distribution_erreurs.png  histogramme et part des heures sous un seuil
  lightgbm_08_carte_erreurs.png         erreur moyenne et biais, heure x mois
  lightgbm_09_situations.png            selon la température, la conso, le type de jour
  lightgbm_10_erreur_par_jour.png       erreur moyenne de chaque jour de 2024
  lightgbm_12_biais_par_annee.png       biais par mois, années validées 2022-2024

2025 n'est pas touchée.

Lancer :  python analyse_erreurs_lightgbm.py
"""

import os

import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm

import evaluer_meteo_prevue as ev
import train_lightgbm as base

CACHE = os.environ.get("CACHE_BASE")
MOIS = ["janv.", "févr.", "mars", "avr.", "mai", "juin", "juil.", "août",
        "sept.", "oct.", "nov.", "déc."]
B, O, N, G = base.BLEU, base.ORANGE, base.NOIR, base.GRIS


def charger():
    if CACHE and os.path.exists(CACHE):
        return pd.read_pickle(CACHE)
    return base.charger()


def ajuster(train, valid, feats, cat):
    m = lgb.LGBMRegressor(**base.PARAMS)
    m.fit(train[feats], train[base.TARGET_COL],
          eval_set=[(valid[feats], valid[base.TARGET_COL])],
          categorical_feature=cat,
          callbacks=[lgb.early_stopping(100, verbose=False)])
    return m


def type_de_jour(v):
    """Type de chaque heure : férié, pont, week-end, Noël, vacances, ouvré."""
    loc = v["heure_locale"]
    jour = pd.DataFrame({"date": loc.dt.date, "ferie": v["est_ferie"],
                         "we": v["est_weekend"]}).groupby("date").max()
    dates = pd.to_datetime(pd.Series(jour.index))
    ferie = dict(zip(jour.index, jour.ferie))
    we = dict(zip(jour.index, jour.we))
    pont = {}
    for d in dates:
        a, b = (d - pd.Timedelta(days=1)).date(), (d + pd.Timedelta(days=1)).date()
        dd = d.date()
        pont[dd] = (not ferie[dd] and not we[dd]
                    and ((ferie.get(a, 0) and (we.get(b, 0) or b.weekday() >= 5))
                         or (ferie.get(b, 0) and (we.get(a, 0) or a.weekday() >= 5))))
    jours = loc.dt.date
    t = np.select(
        [v["est_ferie"].astype(bool).values,
         jours.map(pont).fillna(False).astype(bool).values,
         v["est_weekend"].astype(bool).values,
         v["periode_noel"].astype(bool).values,
         (v["nb_zones_vacances"] > 0).values],
        ["férié", "pont", "week-end", "Noël", "vacances scolaires"],
        "jour ouvré hors vacances")
    return pd.Series(t, index=v.index)


def fig_distribution(err, err_rte, chemin):
    e, r = err / 1000, err_rte / 1000
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.6))
    bins = np.arange(-7, 5.01, 0.2)
    a1.hist(r.clip(-7, 5), bins=bins, color=O, alpha=0.35, label="RTE J-1")
    a1.hist(e.clip(-7, 5), bins=bins, color=B, alpha=0.75, label="LightGBM")
    a1.axvline(0, color=N, lw=1)
    for x, c in [(e.mean(), B), (r.mean(), O)]:
        a1.axvline(x, color=c, lw=1.6, ls="--")
    a1.set_xlabel("Erreur (GW) · négatif = sous-estimé")
    a1.set_ylabel("Nombre d'heures")
    a1.set_title("Répartition des erreurs, 2024", loc="left")
    a1.set_ylim(top=a1.get_ylim()[1] * 1.3)
    a1.legend(loc="center left")
    a1.text(0.98, 0.97,
            f"LightGBM : 90 % des heures entre {e.quantile(.05):+.1f} et "
            f"{e.quantile(.95):+.1f} GW\nRTE : entre {r.quantile(.05):+.1f} et "
            f"{r.quantile(.95):+.1f} GW\n(traits pointillés : biais moyen)",
            transform=a1.transAxes, ha="right", va="top", fontsize=8.5,
            color="#333", bbox=dict(facecolor="white", alpha=0.9, edgecolor="none"))

    xs = np.linspace(0, 5, 201)
    for x, c, nom in [(e.abs(), B, "LightGBM"), (r.abs(), O, "RTE J-1")]:
        a2.plot(xs, [(x <= s).mean() * 100 for s in xs], color=c, lw=2.2,
                label=nom)
    for s in (1, 2):
        pl, pr = (e.abs() <= s).mean() * 100, (r.abs() <= s).mean() * 100
        a2.axvline(s, color=G, lw=0.8, ls=":")
        a2.annotate(f"{pl:.0f} %", (s, pl), xytext=(6, -14),
                    textcoords="offset points", color=B, fontweight="bold")
        a2.annotate(f"{pr:.0f} %", (s, pr), xytext=(6, -14),
                    textcoords="offset points", color=O, fontweight="bold")
    a2.set_xlabel("Erreur absolue (GW)")
    a2.set_ylabel("Part des heures (%)")
    a2.set_title("Part des heures avec une erreur sous le seuil", loc="left")
    a2.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(chemin)
    plt.close(fig)


def carte(ax, tab, titre, cmap, norm=None, fmt="{:.0f}"):
    im = ax.imshow(tab.values, aspect="auto", cmap=cmap, norm=norm)
    ax.set_xticks(range(12), MOIS, rotation=45, ha="right", fontsize=9)
    ax.set_yticks(range(0, 24, 2), [f"{h} h" for h in range(0, 24, 2)],
                  fontsize=9)
    ax.set_title(titre, loc="left")
    ax.grid(False)
    return im


def fig_carte(t, chemin):
    mae = t.pivot_table(index="heure", columns="mois", values="abs",
                        aggfunc="mean").reindex(columns=range(1, 13))
    bia = t.pivot_table(index="heure", columns="mois", values="err",
                        aggfunc="mean").reindex(columns=range(1, 13))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5.6))
    im1 = carte(a1, mae, "Erreur moyenne (MW)", "Blues")
    fig.colorbar(im1, ax=a1, shrink=0.85)
    lim = np.nanmax(np.abs(bia.values))
    im2 = carte(a2, bia, "Biais (MW) · bleu = sous-estimé, rouge = surestimé",
                "RdBu_r", TwoSlopeNorm(0, -lim, lim))
    fig.colorbar(im2, ax=a2, shrink=0.85)
    a1.set_ylabel("Heure de Paris")
    fig.suptitle("Où LightGBM se trompe en 2024 (météo prévue la veille)",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(chemin)
    plt.close(fig)


def barres(ax, g, titre, xlabel, rot=0):
    x = np.arange(len(g))
    ax.bar(x - 0.2, g["mae"], 0.4, color=B, label="erreur moyenne")
    ax.bar(x + 0.2, g["biais"], 0.4, color=O, label="biais")
    ax.axhline(0, color=N, lw=0.8)
    ax.set_xticks(x, g.index, rotation=rot, ha="right" if rot else "center",
                  fontsize=9)
    ax.set_title(titre, loc="left")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("MW")


def fig_situations(t, chemin):
    agg = dict(mae=("abs", "mean"), biais=("err", "mean"), n=("err", "size"))
    t = t.copy()
    t["temp"] = pd.cut(t["temperature"], [-20, 0, 5, 10, 15, 20, 25, 45],
                       labels=["< 0", "0-5", "5-10", "10-15", "15-20",
                               "20-25", "> 25"])
    t["niveau"] = pd.cut(t["reel"] / 1000, [0, 40, 50, 60, 70, 75, 200],
                         labels=["< 40", "40-50", "50-60", "60-70", "70-75",
                                 "> 75"])
    g1 = t.groupby("temp", observed=True).agg(**agg)
    g2 = t.groupby("niveau", observed=True).agg(**agg)
    ordre = ["jour ouvré hors vacances", "vacances scolaires", "week-end",
             "Noël", "pont", "férié"]
    g3 = t.groupby("type").agg(**agg).reindex(ordre).dropna()
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    barres(axes[0], g1, "Selon la température prévue", "°C")
    barres(axes[1], g2, "Selon le niveau de consommation", "GW")
    barres(axes[2], g3, "Selon le type de jour", "", rot=30)
    axes[0].legend(loc="upper right")
    fig.suptitle("Erreur moyenne et biais de LightGBM, 2024 (météo prévue)",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(chemin)
    plt.close(fig)
    return g1, g2, g3


def fig_par_jour(t, chemin):
    j = t.groupby("date").agg(err=("err", "mean"), rte=("err_rte", "mean"))
    j.index = pd.to_datetime(j.index)
    fig, ax = plt.subplots(figsize=(14, 4.6))
    ax.bar(j.index, j.err / 1000, width=1.0,
           color=np.where(j.err < 0, B, "#C0392B"),
           label="LightGBM (bleu ou rouge)")
    ax.plot(j.index, j.rte / 1000, color=O, lw=0.9, alpha=0.8,
            label="RTE J-1")
    ax.axhline(0, color=N, lw=0.8)
    pires = j.err.abs().nlargest(6)
    for d in pires.index:
        ax.annotate(d.strftime("%d/%m"), (d, j.err[d] / 1000),
                    xytext=(0, -12 if j.err[d] < 0 else 6),
                    textcoords="offset points", ha="center", fontsize=8,
                    fontweight="bold")
    ax.set_ylabel("Erreur moyenne du jour (GW)")
    ax.set_title("Erreur jour par jour, 2024 (bleu = sous-estimé, rouge = "
                 "surestimé)", loc="left")
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(chemin)
    plt.close(fig)
    return j


def fig_biais_annees(par_annee, chemin):
    fig, ax = plt.subplots(figsize=(10, 4.6))
    couleurs = {2022: "#C0392B", 2023: base.VERT, 2024: B}
    for an, s in par_annee.items():
        ax.plot(range(1, 13), s.reindex(range(1, 13)).values, marker="o",
                ms=4, lw=2, color=couleurs[an], label=f"validation {an}")
    ax.axhline(0, color=N, lw=0.8)
    ax.axvspan(5.5, 8.5, color=G, alpha=0.12)
    ax.text(7, ax.get_ylim()[1] * 0.92, "été", ha="center", color="#555")
    ax.set_xticks(range(1, 13), MOIS)
    ax.set_ylabel("Biais (MW) · positif = surestimé")
    ax.set_title("Biais par mois : chaque année prévue par un modèle entraîné "
                 "sur les années d'avant", loc="left")
    ax.legend()
    fig.tight_layout()
    fig.savefig(chemin)
    plt.close(fig)


def main():
    brut = charger()
    d, feats, cat = base.preparer(brut.copy())
    prevue = (pd.read_parquet(ev.PREVUE).xs("FR", level="code_region")
              .sort_index())
    prevue.index = pd.to_datetime(prevue.index, utc=True)
    brut_pv, ok = ev.version_prevue(brut, prevue)
    d_pv, _, _ = base.preparer(brut_pv)

    # Biais par mois sur les 3 années validées (météo mesurée).
    par_annee, ete = {}, {}
    for fin, an in [(2021, 2022), (2022, 2023), (2023, 2024)]:
        tr, va = d[d.index.year <= fin], d[d.index.year == an]
        m = ajuster(tr, va, feats, cat)
        va = va[va["prevision_j1_mw"].notna()]
        e = pd.Series(m.predict(va[feats]), index=va.index) - va[base.TARGET_COL]
        mois = va["heure_locale"].dt.month
        par_annee[an] = e.groupby(mois.values).mean()
        ete[an] = (e.abs().groupby(mois.isin([6, 7, 8]).values).mean())
        print(f"{an} : biais {e.mean():+.0f} MW ; MAE été "
              f"{ete[an].get(True, np.nan):.0f} / reste "
              f"{ete[an].get(False, np.nan):.0f}", flush=True)
        if an == 2024:
            modele = m
    print("\nBiais par mois (MW) :")
    print(pd.DataFrame(par_annee).round(0).astype(int).T.to_string())
    fig_biais_annees(par_annee, "figures/lightgbm_12_biais_par_annee.png")

    # 2024, météo prévue, mêmes heures que RTE.
    v_mes = d[d.index.year == 2024]
    v_pv = d_pv[d_pv.index.year == 2024]
    h = (v_mes.index[v_mes["prevision_j1_mw"].notna()]
         .intersection(v_pv.index).intersection(ok.index[ok.values]))
    v = v_pv.loc[h]
    reel = v_mes.loc[h, base.TARGET_COL]
    err = pd.Series(modele.predict(v[feats]), index=h) - reel
    err_rte = v_mes.loc[h, "prevision_j1_mw"] - reel
    print(f"\n2024 météo prévue, {len(h)} h : MAE {err.abs().mean():.0f}, "
          f"biais {err.mean():+.0f} ; RTE MAE {err_rte.abs().mean():.0f}, "
          f"biais {err_rte.mean():+.0f}")
    q = err.quantile([.05, .25, .5, .75, .95])
    print("Quantiles de l'erreur (MW) : "
          + ", ".join(f"{int(k*100)} % {x:+.0f}" for k, x in q.items()))
    for s in (500, 1000, 2000, 3000):
        print(f"  |erreur| <= {s} MW : LightGBM {(err.abs() <= s).mean():.0%},"
              f" RTE {(err_rte.abs() <= s).mean():.0%}")

    t = pd.DataFrame({"err": err, "abs": err.abs(), "err_rte": err_rte,
                      "reel": reel, "temperature": v["temperature_c"],
                      "heure": v["heure"], "mois": v["heure_locale"].dt.month,
                      "date": v["heure_locale"].dt.date,
                      "type": type_de_jour(v)})
    fig_distribution(err, err_rte, "figures/lightgbm_07_distribution_erreurs.png")
    fig_carte(t, "figures/lightgbm_08_carte_erreurs.png")
    g1, g2, g3 = fig_situations(t, "figures/lightgbm_09_situations.png")
    j = fig_par_jour(t, "figures/lightgbm_10_erreur_par_jour.png")
    for nom, g in [("température", g1), ("niveau de conso", g2),
                   ("type de jour", g3)]:
        print(f"\nSelon {nom} :")
        print(g.round(0).to_string())
    print("\nPires jours (erreur moyenne du jour, MW) :")
    print(j.reindex(j.err.abs().nlargest(8).index).round(0).to_string())
    pires_cases = (t.groupby(["mois", "heure"])["abs"].mean().nlargest(5))
    print("\nPires cases mois x heure (MAE, MW) :")
    print(pires_cases.round(0).to_string())


if __name__ == "__main__":
    main()
