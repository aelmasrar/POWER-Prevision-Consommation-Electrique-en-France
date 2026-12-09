"""
Compare national et régional pour les modèles déjà lancés (regional_lightgbm.py,
regional_xgboost.py, regional_catboost.py), sur les MÊMES heures de 2022-2024, météo prévue.

Sorties :
  resultats/regional/tableau_comparaison.md (+ .csv)  le tableau, aussi affiché à l'écran
  figures/regional/regional_01_gain_par_modele.png    erreur nationale / régionale par modèle
  figures/regional/regional_02_gain_selon_ecart.png   gain selon l'écart de température entre régions
  figures/regional/regional_03_par_temperature.png    erreur selon la température France
  figures/regional/regional_04_par_mois.png           erreur par mois
  figures/regional/regional_05_semaine.png            la semaine où le régional gagne le plus

Lancer (depuis le dossier du dépôt) :
    python code/modeles/comparer_regional.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RACINE = Path(__file__).resolve().parents[2]
RES = RACINE / "resultats" / "regional"
FIG = RACINE / "figures" / "regional"
TZ = "Europe/Paris"
NOMS = {"lightgbm": "LightGBM", "xgboost": "XGBoost", "catboost": "CatBoost"}

# Couleurs : régional en bleu (comme LightGBM dans les autres figures), national en orange
BLEU, ORANGE, NOIR, GRIS = "#3333B2", "#D9692B", "#1A1A1A", "#9A9AA8"
COUL_MODELE = {"lightgbm": "#3333B2", "xgboost": "#4B7B3A", "catboost": "#B23A6E"}
MOIS = ["janv.", "févr.", "mars", "avr.", "mai", "juin", "juil.", "août",
        "sept.", "oct.", "nov.", "déc."]

plt.rcParams.update({
    "figure.dpi": 130, "savefig.dpi": 160, "savefig.bbox": "tight", "font.size": 11,
    "axes.titlesize": 13, "axes.titleweight": "bold", "axes.labelsize": 11,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.alpha": 0.25, "grid.linewidth": 0.6, "legend.frameon": False,
})


def charger() -> tuple[dict, pd.Index]:
    preds = {}
    for nom in NOMS:
        f = RES / f"{nom}_predictions.parquet"
        if f.exists():
            preds[nom] = pd.read_parquet(f)
    if not preds:
        raise SystemExit("Aucun résultat dans resultats/regional/ : lancer d'abord regional_*.py")
    commun = None
    for d in preds.values():
        ok = d[["reel", "national_prevue", "regional_prevue", "national_mesuree",
                "regional_mesuree"]].notna().all(axis=1) & ~d["interpolee"].astype(bool)
        commun = ok[ok].index if commun is None else commun.intersection(ok[ok].index)
    return {k: v.loc[commun] for k, v in preds.items()}, commun


def mae(reel, pred):
    return float((pred - reel).abs().mean())


def tableau(preds: dict) -> pd.DataFrame:
    lignes = []
    for nom, d in preds.items():
        rapide = json.loads((RES / f"{nom}_scores.json").read_text()).get("rapide", False)
        for archi in ("national", "regional"):
            e = d[f"{archi}_prevue"] - d["reel"]
            lignes.append({
                "Modèle": NOMS[nom] + (" (rapide)" if rapide else ""),
                "Architecture": "national" if archi == "national" else "régional (somme des 12)",
                "MAE MW": e.abs().mean(), "RMSE MW": np.sqrt((e ** 2).mean()),
                "MAPE %": (e.abs() / d["reel"]).mean() * 100, "Biais MW": e.mean(),
                "MAE MW, météo mesurée": mae(d["reel"], d[f"{archi}_mesuree"]),
            })
    t = pd.DataFrame(lignes)
    nat = t[t["Architecture"] == "national"].set_index("Modèle")["MAE MW"]
    t["Gain MAE vs national"] = [
        "" if a == "national" else f"{(1 - v / nat[m]) * 100:+.1f} %"
        for m, a, v in zip(t["Modèle"], t["Architecture"], t["MAE MW"])]
    return t


def fig_gain_par_modele(preds, chemin):
    noms = list(preds)
    nat = [mae(preds[n]["reel"], preds[n]["national_prevue"]) for n in noms]
    reg = [mae(preds[n]["reel"], preds[n]["regional_prevue"]) for n in noms]
    nat_m = [mae(preds[n]["reel"], preds[n]["national_mesuree"]) for n in noms]
    reg_m = [mae(preds[n]["reel"], preds[n]["regional_mesuree"]) for n in noms]
    x = np.arange(len(noms))
    fig, ax = plt.subplots(figsize=(9, 5))
    b1 = ax.bar(x - 0.2, nat, 0.38, color=ORANGE, label="National (météo France pondérée)")
    b2 = ax.bar(x + 0.2, reg, 0.38, color=BLEU, label="Régional (12 modèles additionnés)")
    ax.scatter(x - 0.2, nat_m, marker="_", s=900, color=NOIR, zorder=3,
               label="Même modèle avec la météo mesurée")
    ax.scatter(x + 0.2, reg_m, marker="_", s=900, color=NOIR, zorder=3)
    for i in range(len(noms)):
        ax.text(x[i] + 0.2, reg[i] + max(nat) * 0.02, f"{(1 - reg[i] / nat[i]) * 100:+.0f} %",
                ha="center", fontweight="bold", color=BLEU)
        ax.text(x[i] - 0.2, nat[i] / 2, f"{nat[i]:.0f}", ha="center", color="white", fontsize=10)
        ax.text(x[i] + 0.2, reg[i] / 2, f"{reg[i]:.0f}", ha="center", color="white", fontsize=10)
    ax.set_xticks(x)
    ax.set_xticklabels([NOMS[n] for n in noms])
    ax.set_ylabel("Erreur absolue moyenne (MW)")
    ax.set_title("Prédire par région puis additionner : erreur sur 2022-2024 (météo prévue la veille)",
                 loc="left", fontsize=12)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2)
    fig.savefig(chemin)
    plt.close(fig)


def fig_gain_selon_ecart(preds, chemin):
    bornes = [0, 4, 6, 8, 10, 12, 40]
    noms_bins = ["< 4", "4-6", "6-8", "8-10", "10-12", "> 12"]
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(9, 6.5), height_ratios=[3, 1], sharex=True)
    for nom, d in preds.items():
        b = pd.cut(d["ecart_temp_regions"], bornes, labels=noms_bins)
        e_n = (d["national_prevue"] - d["reel"]).abs().groupby(b, observed=False).mean()
        e_r = (d["regional_prevue"] - d["reel"]).abs().groupby(b, observed=False).mean()
        ax.plot(noms_bins, (1 - e_r / e_n) * 100, marker="o", lw=2.2, color=COUL_MODELE[nom],
                label=NOMS[nom])
    n = pd.cut(next(iter(preds.values()))["ecart_temp_regions"], bornes, labels=noms_bins) \
        .value_counts().reindex(noms_bins)
    ax2.bar(noms_bins, n.values, color=GRIS)
    ax2.set_ylabel("heures")
    ax.axhline(0, color=NOIR, lw=0.8)
    ax.set_ylabel("Gain du régional (% de MAE)")
    ax.set_title("Plus les régions ont des températures différentes, plus le régional gagne",
                 loc="left", fontsize=12)
    ax.legend()
    ax2.set_xlabel("Écart de température entre la région la plus chaude et la plus froide (°C, prévue)")
    fig.tight_layout()
    fig.savefig(chemin)
    plt.close(fig)


def meilleur(preds):
    return min(preds, key=lambda n: mae(preds[n]["reel"], preds[n]["regional_prevue"]))


def fig_par_temperature(preds, chemin):
    nom = meilleur(preds)
    d = preds[nom]
    bornes = [-15, 0, 5, 10, 15, 20, 25, 40]
    noms_bins = ["< 0", "0-5", "5-10", "10-15", "15-20", "20-25", "> 25"]
    b = pd.cut(d["temp_fr_prevue"], bornes, labels=noms_bins)
    e_n = (d["national_prevue"] - d["reel"]).abs().groupby(b, observed=False).mean()
    e_r = (d["regional_prevue"] - d["reel"]).abs().groupby(b, observed=False).mean()
    x = np.arange(len(noms_bins))
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.bar(x - 0.2, e_n.values, 0.38, color=ORANGE, label="National")
    ax.bar(x + 0.2, e_r.values, 0.38, color=BLEU, label="Régional")
    ax.set_xticks(x)
    ax.set_xticklabels(noms_bins)
    ax.set_xlabel("Température France prévue (°C)")
    ax.set_ylabel("Erreur absolue moyenne (MW)")
    ax.set_title(f"Erreur selon la température · {NOMS[nom]}, 2022-2024", loc="left")
    ax.legend()
    fig.savefig(chemin)
    plt.close(fig)


def fig_par_mois(preds, chemin):
    nom = meilleur(preds)
    d = preds[nom]
    mois = d.index.tz_convert(TZ).month
    e_n = (d["national_prevue"] - d["reel"]).abs().groupby(mois).mean()
    e_r = (d["regional_prevue"] - d["reel"]).abs().groupby(mois).mean()
    x = np.arange(len(e_n))
    fig, ax = plt.subplots(figsize=(10, 4.6))
    ax.bar(x - 0.2, e_n.values, 0.38, color=ORANGE, label="National")
    ax.bar(x + 0.2, e_r.values, 0.38, color=BLEU, label="Régional")
    ax.set_xticks(x)
    ax.set_xticklabels([MOIS[i - 1] for i in e_n.index])
    ax.set_ylabel("Erreur absolue moyenne (MW)")
    ax.set_title(f"Erreur par mois · {NOMS[nom]}, 2022-2024 (mois disponibles en météo prévue)",
                 loc="left")
    ax.legend()
    fig.savefig(chemin)
    plt.close(fig)


def fig_semaine(preds, chemin):
    nom = meilleur(preds)
    d = preds[nom]
    gain = ((d["national_prevue"] - d["reel"]).abs() - (d["regional_prevue"] - d["reel"]).abs())
    jour = gain.groupby(d.index.tz_convert(TZ).normalize()).sum()
    semaine = jour.rolling(7).sum()
    fin = semaine.idxmax()
    debut = fin - pd.Timedelta(days=6)
    m = (d.index.tz_convert(TZ) >= debut) & (d.index.tz_convert(TZ) < fin + pd.Timedelta(days=1))
    s = d[m]
    x = s.index.tz_convert(TZ)
    fig, ax = plt.subplots(figsize=(11, 4.6))
    ax.plot(x, s["reel"] / 1000, color=NOIR, lw=1.8, label="Réel", zorder=3)
    ax.plot(x, s["national_prevue"] / 1000, color=ORANGE, lw=1.5, ls="--", label="National")
    ax.plot(x, s["regional_prevue"] / 1000, color=BLEU, lw=1.5, label="Régional")
    ax.set_ylabel("GW")
    ax.set_title(f"La semaine où le régional gagne le plus · {NOMS[nom]}, "
                 f"{debut:%d/%m/%Y} au {fin:%d/%m/%Y}", loc="left")
    ax.legend(ncol=3)
    fig.savefig(chemin)
    plt.close(fig)


def main():
    preds, commun = charger()
    FIG.mkdir(parents=True, exist_ok=True)
    t = tableau(preds)
    RES.mkdir(parents=True, exist_ok=True)
    t.to_csv(RES / "tableau_comparaison.csv", index=False)
    entete = (f"Validation 2022-2024, météo prévue la veille (ECMWF), {len(commun)} heures communes "
              f"aux {len(preds)} modèles. Cible : somme des 12 régions (France sans la Corse).\n")
    arrondi = t.round({"MAE MW": 0, "RMSE MW": 0, "MAPE %": 2, "Biais MW": 0,
                       "MAE MW, météo mesurée": 0})
    try:
        corps = arrondi.to_markdown(index=False)
    except ImportError:          # to_markdown a besoin de tabulate
        corps = arrondi.to_string(index=False)
    (RES / "tableau_comparaison.md").write_text(entete + "\n" + corps + "\n")
    print(entete)
    print(arrondi.to_string(index=False))

    fig_gain_par_modele(preds, FIG / "regional_01_gain_par_modele.png")
    fig_gain_selon_ecart(preds, FIG / "regional_02_gain_selon_ecart.png")
    fig_par_temperature(preds, FIG / "regional_03_par_temperature.png")
    fig_par_mois(preds, FIG / "regional_04_par_mois.png")
    fig_semaine(preds, FIG / "regional_05_semaine.png")
    print(f"\nFigures : {FIG.relative_to(RACINE)}/regional_0*.png")


if __name__ == "__main__":
    main()
