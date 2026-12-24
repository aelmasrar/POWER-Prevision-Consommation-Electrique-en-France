"""Figures et tableau détaillés : T+TIGGE, M+Open-Meteo, T+Open-Meteo, RTE.

Lit resultats/predictions_annee_meteo.parquet (écrit par
comparaison_annee_meteo.py) : aucune nouvelle prédiction, aucun
entraînement. Toute l'année 2024.

Lancer : .venv/bin/python figures_annee_meteo.py
Sorties : resultats/comparaison_annee_meteo_detail.csv et .md,
          figures/lightgbm_18 à 24.
"""

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import train_lightgbm as tl

P = "resultats/predictions_annee_meteo.parquet"
NOMS = {"LightGBM T, météo TIGGE": "T + TIGGE",
        "LightGBM M, météo Open-Meteo": "M + Open-Meteo",
        "LightGBM T, météo Open-Meteo": "T + Open-Meteo",
        "RTE J-1": "RTE J-1"}
COUL = {"T + TIGGE": tl.BLEU, "M + Open-Meteo": tl.GRIS,
        "T + Open-Meteo": tl.VERT, "RTE J-1": tl.ORANGE}
MOIS = ["janv.", "févr.", "mars", "avr.", "mai", "juin", "juil.", "août",
        "sept.", "oct.", "nov.", "déc."]
LGBM = ["T + TIGGE", "M + Open-Meteo", "T + Open-Meteo"]


def charger():
    d = pd.read_parquet(P).rename(columns=NOMS)
    loc = d.index.tz_convert("Europe/Paris")
    d["mois"], d["heure"], d["jsem"] = loc.month, loc.hour, loc.day_of_week
    d["saison"] = d["mois"].map(
        {12: "hiver", 1: "hiver", 2: "hiver", 3: "printemps", 4: "printemps",
         5: "printemps", 6: "été", 7: "été", 8: "été", 9: "automne",
         10: "automne", 11: "automne"})
    return d, loc


def stats(e, y):
    a = e.abs()
    return {"MAE": a.mean(), "RMSE": np.sqrt((e ** 2).mean()),
            "MAPE %": (a / y).mean() * 100, "Biais": e.mean(),
            "P95": a.quantile(0.95), "Max": a.max(),
            "h > 2 GW": int((a > 2000).sum())}


def tableau(d):
    modeles = list(NOMS.values())
    err = {m: d[m] - d["reel"] for m in modeles}
    blocs = []

    def bloc(nom, masque):
        for m in modeles:
            s = stats(err[m][masque], d["reel"][masque])
            blocs.append({"période": nom, "heures": int(masque.sum()),
                          "prévision": m, **s})

    tout = pd.Series(True, index=d.index)
    bloc("Année 2024", tout)
    for s in ("hiver", "printemps", "été", "automne"):
        bloc(f"Saison : {s}", d["saison"] == s)
    q90 = d["reel"].quantile(0.9)
    bloc(f"Conso haute (> {q90/1000:.0f} GW, 10 % des h)", d["reel"] > q90)
    froid = d["temp_mesuree"] < 3
    bloc("Froid (< 3 °C mesuré)", froid)
    bloc("Jours ouvrés", d["jsem"] < 5)
    bloc("Week-ends", d["jsem"] >= 5)
    ecart = (d["temp_openmeteo"] - d["temp_tigge"]).abs()
    bloc("TIGGE et Open-Meteo d'accord (< 0,5 °C)", ecart < 0.5)
    bloc("TIGGE et Open-Meteo en désaccord (> 1,5 °C)", ecart > 1.5)
    t = pd.DataFrame(blocs)

    # Qui gagne heure par heure, entre les trois LightGBM.
    a = pd.DataFrame({m: err[m].abs() for m in LGBM})
    gagne = a.idxmin(axis=1).value_counts(normalize=True) * 100
    duel = {
        "T+TIGGE meilleur que M+Open-Meteo (% des h)":
            (a["T + TIGGE"] < a["M + Open-Meteo"]).mean() * 100,
        "T+TIGGE meilleur que T+Open-Meteo (% des h)":
            (a["T + TIGGE"] < a["T + Open-Meteo"]).mean() * 100,
        "M+Open-Meteo meilleur que T+Open-Meteo (% des h)":
            (a["M + Open-Meteo"] < a["T + Open-Meteo"]).mean() * 100,
    }
    return t, gagne, duel, err


def md(t, gagne, duel):
    lignes = ["# Comparaison détaillée, toute l'année 2024 (MW)", ""]
    for per, g in t.groupby("période", sort=False):
        lignes += [f"## {per} ({g['heures'].iloc[0]} h)", "",
                   "| Prévision | MAE | RMSE | MAPE % | Biais | P95 | Max "
                   "| h > 2 GW |", "|---|---|---|---|---|---|---|---|"]
        best = g[g["prévision"].isin(LGBM)]["MAE"].min()
        for _, r in g.iterrows():
            n = r["prévision"]
            n = f"**{n}**" if r["MAE"] == best else n
            lignes.append(
                f"| {n} | {r.MAE:.0f} | {r.RMSE:.0f} | {r['MAPE %']:.2f} | "
                f"{r.Biais:+.0f} | {r.P95:.0f} | {r.Max:.0f} | "
                f"{r['h > 2 GW']} |")
        lignes.append("")
    lignes += ["## Qui gagne heure par heure (3 LightGBM)", ""]
    lignes += [f"- {k} : {v:.1f} % des heures" for k, v in gagne.items()]
    lignes += [f"- {k} : {v:.1f} %" for k, v in duel.items()]
    return "\n".join(lignes) + "\n"


def fig_par_heure(d, err):
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for m, e in err.items():
        v = e.abs().groupby(d["heure"]).mean()
        ax.plot(v.index, v.values, marker="o", ms=3, color=COUL[m], label=m,
                lw=2.2 if m == "T + TIGGE" else 1.5)
    ax.set_xticks(range(0, 24, 2))
    ax.set_xlabel("Heure (Paris)")
    ax.set_ylabel("Erreur absolue moyenne (MW)")
    ax.set_title("Erreur par heure de la journée · 2024, météo prévue")
    ax.legend()
    fig.savefig("figures/lightgbm_18_annee_meteo_par_heure.png")
    plt.close(fig)


def fig_biais_mois(d, err):
    fig, ax = plt.subplots(figsize=(11, 4.5))
    w = 0.2
    for j, (m, e) in enumerate(err.items()):
        v = e.groupby(d["mois"]).mean()
        ax.bar(v.index + (j - 1.5) * w, v.values, w, color=COUL[m], label=m)
    ax.axhline(0, color=tl.NOIR, lw=0.8)
    ax.set_xticks(range(1, 13))
    ax.set_xticklabels(MOIS)
    ax.set_ylabel("Biais moyen (MW)\n< 0 : sous-estime")
    ax.set_title("Biais par mois · 2024, météo prévue")
    ax.legend(ncol=4, fontsize=9, loc="lower center")
    fig.savefig("figures/lightgbm_19_annee_meteo_biais_mois.png")
    plt.close(fig)


def fig_distribution(err):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.5))
    bins = np.arange(-6000, 6001, 200)
    for m, e in err.items():
        a1.hist(e, bins=bins, histtype="step", lw=1.8, color=COUL[m],
                label=m, density=True)
        s = np.sort(e.abs().values)
        a2.plot(s, 100 * (1 - np.arange(len(s)) / len(s)), color=COUL[m],
                lw=2, label=m)
    a1.set_xlabel("Erreur (MW), prévision − réel")
    a1.set_ylabel("Densité")
    a1.set_title("Distribution des erreurs")
    a1.legend(fontsize=9)
    a2.set_yscale("log")
    a2.set_xlabel("Seuil d'erreur absolue (MW)")
    a2.set_ylabel("% des heures au-dessus")
    a2.set_title("Queue des erreurs")
    a2.set_xlim(0, 9500)
    fig.savefig("figures/lightgbm_20_annee_meteo_distribution.png")
    plt.close(fig)


def fig_semaines(d, loc):
    semaines = [("2024-01-08", "2024-01-15", "Semaine froide de janvier"),
                ("2024-03-04", "2024-03-11", "Mars (écart TIGGE / Open-Meteo)"),
                ("2024-07-22", "2024-07-29", "Semaine d'été")]
    fig, axes = plt.subplots(3, 1, figsize=(12, 10))
    for ax, (a, b, titre) in zip(axes, semaines):
        m = (loc >= pd.Timestamp(a, tz="Europe/Paris")) & \
            (loc < pd.Timestamp(b, tz="Europe/Paris"))
        x = loc[m]
        ax.plot(x, d["reel"][m] / 1000, color=tl.NOIR, lw=2.2, label="Réel")
        for c in NOMS.values():
            ax.plot(x, d[c][m] / 1000, color=COUL[c], lw=1.3, label=c,
                    ls="--" if c == "RTE J-1" else "-")
        ax.set_title(titre)
        ax.set_ylabel("GW")
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%a %d/%m",
                                                          tz=loc.tz))
    axes[0].legend(ncol=5, fontsize=9, loc="upper right")
    fig.tight_layout()
    fig.savefig("figures/lightgbm_21_annee_meteo_semaines.png")
    plt.close(fig)


def fig_ecart_meteo(d, err):
    """Pourquoi T+Open-Meteo perd : l'écart de température entre sources."""
    dt = d["temp_openmeteo"] - d["temp_tigge"]
    dp = d["T + Open-Meteo"] - d["T + TIGGE"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.5))
    a1.scatter(dt, dp / 1000, s=3, alpha=0.25, color=tl.VERT)
    a1.axhline(0, color=tl.NOIR, lw=0.8)
    a1.axvline(0, color=tl.NOIR, lw=0.8)
    a1.set_xlabel("Température Open-Meteo − TIGGE (°C)")
    a1.set_ylabel("Prédiction T+Open-Meteo − T+TIGGE (GW)")
    a1.set_title("Même modèle T, deux météos")
    jour = pd.DataFrame({"dt": dt, "dmae": err["T + Open-Meteo"].abs()
                         - err["T + TIGGE"].abs()}).resample("W").mean()
    a2.bar(jour.index, jour["dmae"], width=5,
           color=np.where(jour["dmae"] > 0, tl.VERT, tl.BLEU))
    a3 = a2.twinx()
    a3.plot(jour.index, jour["dt"], color=tl.NOIR, lw=1.5)
    a3.set_ylabel("Écart de température moyen (°C)")
    a3.grid(False)
    a2.set_ylabel("MAE T+Open-Meteo − MAE T+TIGGE (MW)")
    a2.set_title("Par semaine : surcoût d'Open-Meteo (barres), écart °C (trait)")
    a2.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    fig.tight_layout()
    fig.savefig("figures/lightgbm_22_annee_meteo_ecart_sources.png")
    plt.close(fig)


def fig_tableau(t):
    """Tableau en image (pour les slides) : MAE par période."""
    p = t.pivot_table(index="période", columns="prévision", values="MAE",
                      sort=False)[list(NOMS.values())]
    fig, ax = plt.subplots(figsize=(11, 0.32 * len(p) + 0.6))
    ax.axis("off")
    cell = [[f"{v:.0f}" for v in r] for r in p.values]
    tb = ax.table(cellText=cell, rowLabels=p.index, colLabels=p.columns,
                  loc="center", cellLoc="center")
    tb.auto_set_font_size(False)
    tb.set_fontsize(10)
    tb.scale(1, 1.45)
    for i, r in enumerate(p.values):
        j = int(np.argmin(r[:3]))
        tb[i + 1, j].set_facecolor("#DCE3F5")
        tb[i + 1, j].get_text().set_fontweight("bold")
    for j, c in enumerate(p.columns):
        tb[0, j].get_text().set_color(COUL[c])
        tb[0, j].get_text().set_fontweight("bold")
    ax.set_title("MAE (MW) par période · 2024, météo prévue "
                 "(en bleu : meilleur LightGBM)", pad=12)
    fig.savefig("figures/lightgbm_23_annee_meteo_tableau.png")
    plt.close(fig)


def main():
    d, loc = charger()
    t, gagne, duel, err = tableau(d)
    t.to_csv("resultats/comparaison_annee_meteo_detail.csv", index=False)
    texte = md(t, gagne, duel)
    open("resultats/comparaison_annee_meteo_detail.md", "w").write(texte)
    print(texte)
    fig_par_heure(d, err)
    fig_biais_mois(d, err)
    fig_distribution(err)
    fig_semaines(d, loc)
    fig_ecart_meteo(d, err)
    fig_tableau(t)


if __name__ == "__main__":
    main()
