"""Analyse exploratoire (EDA) : quelles variables ont l'air utiles pour prévoir la conso ?

Toute l'analyse se fait sur l'ENTRAÎNEMENT seulement (2012-2023) : regarder 2024
(validation) ou 2025 (test) pour choisir des variables serait une fuite.

L'EDA donne des PISTES (liens visibles entre une variable et la conso) ; elle ne
mesure pas l'importance dans le modèle (c'est le rôle de SHAP, script g10). À la
fin, le script compare les deux classements (figure e07).

Figures (POWER/code/graphiques/figures/eda/) :
  e01_temperature_forme_en_u.png        conso selon la température brute / lissée 24 h / 72 h
  e02_calendrier_boxplots.png           dispersion de la conso par heure, jour, mois
  e03_jours_speciaux.png                type de jour, vacances, couleur Tempo
  e03b_tempo_a_temperature_egale.png    l'effet Tempo une fois le froid retiré
  e04_autocorrelation.png               pourquoi les retards 48 h et 7 jours
  e05_correlations_variables.png        redondances entre variables météo et retards
  e06_pearson_vs_info_mutuelle.png      lien linéaire contre lien quelconque
  e07_eda_vs_shap.png                   pistes EDA contre importance SHAP de CatBoost
  eda_scores_variables.csv              tous les chiffres, une ligne par variable

Usage : ouvrir dans Spyder, F5 (environ 1 à 2 minutes, surtout l'information mutuelle).
Paquets en plus de requirements.txt : matplotlib, scikit-learn.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, PercentFormatter

import outils_graphiques as og                          # style + chemins (ajoute modeles/ au path)
from commun import CIBLE, FEATURES_V0, ajouter_features_v0, charger_base, decouper

DOSSIER_EDA = og.FIGURES / "eda"
FICHIER_SHAP = og.RESULTATS / "shap" / "importances_comparees.csv"
ECHANTILLON_MI = 30_000          # heures tirées au hasard pour l'information mutuelle
GRAINE = 42

TEMPO = ["tempo_blanc", "tempo_rouge"]
EVT = ["evt_sanitaire", "evt_social", "evt_reglementaire", "evt_sport", "evt_meteo",
       "evt_choc_national", "evt_geopolitique", "evt_energie"]
VARIABLES = FEATURES_V0 + TEMPO + EVT          # les 37 variables de CatBoost v1 « v0 + tous »

FAMILLE = {**{v: "calendrier" for v in FEATURES_V0[:15]},
           **{v: "météo" for v in FEATURES_V0[15:23]},
           **{v: "passé de la conso" for v in FEATURES_V0[23:]},
           **{v: "Tempo et événements" for v in TEMPO + EVT}}
COULEUR_FAMILLE = {"calendrier": og.CATBOOST, "météo": og.RTE,
                   "passé de la conso": og.TROISIEME, "Tempo et événements": "#7a5a2e"}

NOMS = {
    "heure": "heure de la journée", "jour_semaine": "jour de la semaine",
    "jour_annee": "jour de l'année", "mois": "mois", "saison": "saison",
    "est_jour_ouvre": "jour ouvré", "est_weekend": "week-end", "est_ferie": "jour férié",
    "vacances_zone_a": "vacances zone A", "vacances_zone_b": "vacances zone B",
    "vacances_zone_c": "vacances zone C", "nb_zones_vacances": "nb de zones en vacances",
    "periode_noel": "période de Noël", "fin_annee": "fin d'année",
    "saison_chauffage": "saison de chauffage",
    "temperature_c": "température", "temp_moy_24h": "température moy. 24 h",
    "temp_moy_72h": "température moy. 72 h", "humidite_pct": "humidité", "vent_ms": "vent",
    "rayonnement_wm2": "rayonnement", "ensoleillement_min": "ensoleillement",
    "precipitation_mm": "pluie",
    "conso_lag_48h": "conso il y a 48 h", "conso_lag_168h": "conso il y a 7 j",
    "conso_lag_336h": "conso il y a 14 j", "conso_moy24_lag48h": "conso moy. 24 h (J-2)",
    "tempo_blanc": "jour Tempo blanc", "tempo_rouge": "jour Tempo rouge",
    "evt_sanitaire": "Covid", "evt_social": "grèves", "evt_reglementaire": "règlementaire",
    "evt_sport": "sport", "evt_meteo": "alerte météo", "evt_choc_national": "choc national",
    "evt_geopolitique": "guerre Ukraine (après 2022)",
    "evt_energie": "crise énergie (après 2022)",
}


def fr(x: float, d: int = 2) -> str:
    """0.873 -> '0,87' (virgule décimale)."""
    return f"{x:.{d}f}".replace(".", ",").replace("-", "−")


def enregistrer(fig, nom: str) -> None:
    DOSSIER_EDA.mkdir(parents=True, exist_ok=True)
    chemin = DOSSIER_EDA / f"{nom}.png"
    fig.savefig(chemin, facecolor="white")
    print(f"Figure enregistrée : {chemin.relative_to(og.RACINE)}")
    plt.show()


# ============================================================ données
def preparer() -> pd.DataFrame:
    """Base + features v0 (lags, températures lissées), puis entraînement seulement.
    Les features sont calculées AVANT de couper, pour que janvier 2012 ait ses lags
    autant que possible (ils restent vides les 2 premières semaines : pas de données avant)."""
    df = ajouter_features_v0(charger_base())
    df = decouper(df)["train"].copy()                  # même découpage que les modèles
    df["saison"] = df["saison"].astype("category").cat.codes      # pour les calculs numériques
    loc = pd.to_datetime(df["heure_locale"])
    df["date_locale"] = loc.dt.normalize()
    print(f"Entraînement : {og.nb(len(df))} heures, "
          f"du {loc.min():%d/%m/%Y} au {loc.max():%d/%m/%Y} (heure de Paris)")
    return df


def par_jour(df: pd.DataFrame) -> pd.DataFrame:
    """Moyennes journalières (heure de Paris) : conso, température, type de jour, Tempo."""
    return (df.groupby("date_locale")
              .agg(conso_mw=(CIBLE, "mean"), temperature_c=("temperature_c", "mean"),
                   jour_semaine=("jour_semaine", "first"), est_ferie=("est_ferie", "first"),
                   est_jour_ouvre=("est_jour_ouvre", "first"),
                   nb_zones_vacances=("nb_zones_vacances", "first"),
                   tempo_couleur=("tempo_couleur", "first"), mois=("mois", "first"),
                   n=(CIBLE, "size"))
              .query("n >= 23"))                     # jours complets (23 h au passage à l'heure d'été)


def eta2(x: pd.Series, y: pd.Series, nb_classes: int = 40) -> float:
    """Rapport de corrélation η² : part de la variance de y expliquée par la MOYENNE de y
    dans chaque classe de x. Contrairement à r², il capte une forme en U."""
    ok = x.notna() & y.notna()
    x, y = x[ok], y[ok]
    classes = pd.qcut(x, nb_classes, duplicates="drop") if x.nunique() > nb_classes else x
    moy = y.groupby(classes, observed=True).transform("mean")
    return float(((moy - y.mean()) ** 2).sum() / ((y - y.mean()) ** 2).sum())


# ============================================================ e01 température
def figure_temperature(df: pd.DataFrame) -> dict:
    fig, ax = plt.subplots()
    couleurs = {"temperature_c": og.GRIS, "temp_moy_24h": og.RTE, "temp_moy_72h": og.CATBOOST}
    res = {}
    for v, c in couleurs.items():
        d = df[[v, CIBLE]].dropna()
        classe = d[v].round()                                     # classes de 1 °C
        g = d.groupby(classe)[CIBLE].agg(["mean", "size", lambda s: s.quantile(.25),
                                          lambda s: s.quantile(.75)])
        g.columns = ["moy", "n", "q1", "q3"]
        g = g[g["n"] >= 50]
        r = d[v].corr(d[CIBLE])
        e = eta2(d[v], d[CIBLE])
        res[v] = (r, e)
        ax.plot(g.index, g["moy"], color=c, lw=2.5,
                label=f"{NOMS[v]} : r² = {fr(r * r)}, η² = {fr(e)}")
        if v == "temp_moy_24h":
            ax.fill_between(g.index, g["q1"], g["q3"], color=c, alpha=0.12, lw=0)
    ax.axvline(15, color=og.ENCRE_2, ls=":", lw=1.2)
    ax.text(15.3, ax.get_ylim()[0] + 0.03 * (ax.get_ylim()[1] - ax.get_ylim()[0]),
            "≈ 15 °C : fin du chauffage", fontsize=12, color=og.ENCRE_2, va="bottom")
    ax.yaxis.set_major_formatter(FuncFormatter(og.mw))
    ax.set_xlabel("Température en France (°C), par classes de 1 °C")
    ax.set_ylabel("Conso horaire moyenne")
    ax.set_title("La température lissée explique mieux la conso que la température de l'heure")
    ax.legend(loc="upper right", fontsize=12)
    og.source(fig, "Entraînement 2012-2023, une valeur par heure. r² = part expliquée par une "
                   "droite ; η² = part expliquée par la courbe (capte la forme en U). "
                   "Bande : 25-75 % des heures (moy. 24 h).")
    enregistrer(fig, "e01_temperature_forme_en_u")
    for v, (r, e) in res.items():
        print(f"  {v:15s} r = {r:+.3f}  r² = {r * r:.3f}  η² = {e:.3f}")
    return res


# ============================================================ e02 calendrier
def boites(ax, groupes: list, etiquettes: list, couleur: str) -> None:
    b = ax.boxplot(groupes, tick_labels=etiquettes, showfliers=False, patch_artist=True,
                   widths=0.6, medianprops={"color": og.ENCRE, "lw": 1.5},
                   whiskerprops={"color": og.GRIS}, capprops={"color": og.GRIS})
    for p in b["boxes"]:
        p.set(facecolor=couleur, alpha=0.55, edgecolor=couleur)
    ax.yaxis.set_major_formatter(FuncFormatter(og.mw))


def figure_calendrier(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 6.75), sharey=True,
                             gridspec_kw={"width_ratios": [2.4, 1.2, 1.6]})
    h = df["heure"]
    boites(axes[0], [df.loc[h == i, CIBLE] for i in range(24)],
           [str(i) if i % 3 == 0 else "" for i in range(24)], og.CATBOOST)
    axes[0].set_xlabel("Heure (Paris)")
    axes[0].set_title("Heure", fontsize=15)
    boites(axes[1], [df.loc[df["jour_semaine"] == j, CIBLE] for j in range(1, 8)],
           ["L", "M", "M", "J", "V", "S", "D"], og.CATBOOST)
    axes[1].set_title("Jour", fontsize=15)
    boites(axes[2], [df.loc[df["mois"] == m, CIBLE] for m in range(1, 13)],
           [m[0].upper() for m in og.MOIS], og.CATBOOST)
    axes[2].set_title("Mois", fontsize=15)
    axes[0].set_ylabel("Conso horaire")
    fig.suptitle("Le mois fait le plus varier la conso, puis l'heure, puis le jour",
                 x=0.01, ha="left", fontsize=18, fontweight="bold")
    og.source(fig, "Entraînement 2012-2023. Boîte : 50 % des heures ; trait : médiane ; "
                   "moustaches : 1,5 écart interquartile.")
    enregistrer(fig, "e02_calendrier_boxplots")
    # Écart entre médianes la plus haute et la plus basse, pour l'oral.
    for nom, cle in [("heure", "heure"), ("jour", "jour_semaine"), ("mois", "mois")]:
        med = df.groupby(cle)[CIBLE].median()
        print(f"  médiane par {nom:5s} : de {med.min() / 1000:.1f} à {med.max() / 1000:.1f} GW "
              f"(x{med.max() / med.min():.2f})")


# ============================================================ e03 jours spéciaux
def figure_jours_speciaux(j: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 6.75), sharey=True)
    # Type de jour (moyenne journalière).
    type_jour = np.select([j["est_ferie"].astype(bool) & (j["jour_semaine"] <= 5),
                           j["jour_semaine"] == 6, j["jour_semaine"] == 7],
                          ["férié\n(semaine)", "samedi", "dimanche"], "ouvré")
    ordre = ["ouvré", "samedi", "dimanche", "férié\n(semaine)"]
    boites(axes[0], [j.loc[type_jour == t, "conso_mw"] for t in ordre], ordre, og.CATBOOST)
    axes[0].set_title("Type de jour", fontsize=15)
    # Vacances : jours ouvrés seulement, hors Noël (sinon on mélange avec l'hiver).
    o = j[j["est_jour_ouvre"].astype(bool) & ~j["mois"].isin([12, 1])]
    boites(axes[1], [o.loc[o["nb_zones_vacances"] == k, "conso_mw"] for k in range(4)],
           ["0", "1", "2", "3"], og.TROISIEME)
    axes[1].set_title("Zones en vacances\n(jours ouvrés, hors déc.-janv.)", fontsize=15)
    # Tempo : seulement depuis septembre 2014 (vide avant).
    t = j[j["tempo_couleur"].notna()]
    coul = ["bleu", "blanc", "rouge"]
    boites(axes[2], [t.loc[t["tempo_couleur"] == c, "conso_mw"] for c in coul], coul, og.RTE)
    axes[2].set_title("Couleur Tempo\n(depuis sept. 2014)", fontsize=15)
    axes[0].set_ylabel("Conso moyenne du jour")
    fig.suptitle("Week-end, férié et Tempo séparent bien les jours ; pour les vacances, la saison brouille tout",
                 x=0.01, y=1.04, ha="left", fontsize=18, fontweight="bold")
    og.source(fig, "Entraînement 2012-2023, un point = un jour. Attention : un jour rouge est "
                   "d'abord un jour froid (voir e03b).")
    enregistrer(fig, "e03_jours_speciaux")
    med = pd.Series({k: j.loc[type_jour == k, "conso_mw"].median() for k in ordre})
    print("  médiane par type de jour (GW) :", (med / 1000).round(1).to_dict())


def figure_tempo_temperature(j: pd.DataFrame) -> pd.DataFrame:
    """Tempo à température égale : jours ouvrés de novembre à mars, classes de 2 °C."""
    d = j[j["tempo_couleur"].notna() & j["est_jour_ouvre"].astype(bool)
          & j["mois"].isin([11, 12, 1, 2, 3])].copy()
    d["classe"] = (d["temperature_c"] // 2) * 2 + 1
    g = d.groupby(["classe", "tempo_couleur"])["conso_mw"].agg(["mean", "size"]).reset_index()
    g = g[g["size"] >= 8]
    fig, ax = plt.subplots()
    styles = {"bleu": (og.CATBOOST, "o"), "blanc": (og.GRIS, "s"), "rouge": ("#c0392b", "D")}
    for c, (couleur, m) in styles.items():
        s = g[g["tempo_couleur"] == c]
        ax.plot(s["classe"], s["mean"], color=couleur, marker=m, ms=7, label=f"jours {c}s")
    ax.yaxis.set_major_formatter(FuncFormatter(og.mw))
    ax.set_xlabel("Température moyenne du jour (°C), classes de 2 °C")
    ax.set_ylabel("Conso moyenne du jour")
    ax.set_title("Même à température égale, un jour rouge consomme ≈ 4 GW de plus qu'un bleu")
    ax.legend(loc="upper right")
    og.source(fig, "Jours ouvrés de novembre à mars, sept. 2014 à 2023 ; classes d'au moins 8 jours.")
    enregistrer(fig, "e03b_tempo_a_temperature_egale")
    # Écart rouge - bleu moyen à température égale (classes où les deux existent).
    p = g.pivot(index="classe", columns="tempo_couleur", values="mean")
    ecart = (p["rouge"] - p["bleu"]).dropna()
    brut = d.groupby("tempo_couleur")["conso_mw"].mean()
    print(f"  rouge - bleu : brut {(brut['rouge'] - brut['bleu']) / 1000:+.1f} GW, "
          f"à température égale {ecart.mean() / 1000:+.1f} GW "
          f"(classes {', '.join(f'{c:.0f}' for c in ecart.index)} °C)")
    return p


# ============================================================ e04 autocorrélation
def figure_autocorrelation(df: pd.DataFrame) -> pd.Series:
    c = df[CIBLE]
    retards = np.arange(1, 24 * 21 + 1)                       # jusqu'à 3 semaines
    # Décalage en heures sur l'index horaire complet (les heures vides restent NaN).
    complet = c.reindex(pd.date_range(c.index[0], c.index[-1], freq="h", tz="UTC"))
    acf = pd.Series([complet.corr(complet.shift(k)) for k in retards], index=retards)

    fig, ax = plt.subplots()
    ax.axvspan(0, 48, color="#c0392b", alpha=0.08, lw=0)
    ax.text(1, 0.42, "interdit :\nconnu trop tard\npour prévoir\nla veille", fontsize=11,
            color="#c0392b", va="bottom")
    ax.plot(acf.index, acf.values, color=og.REEL, lw=1.6)
    for k, nom in [(24, "24 h"), (48, "48 h"), (168, "7 j"), (336, "14 j")]:
        ax.plot(k, acf[k], "o", color=og.CATBOOST if k >= 48 else "#c0392b", ms=8, zorder=3)
        ax.annotate(f"{nom} : {fr(acf[k])}", (k, acf[k]), xytext=(4, 10),
                    textcoords="offset points", fontsize=12, color=og.ENCRE)
    ax.set_xticks(np.arange(0, 24 * 21 + 1, 24 * 7))
    ax.set_xticks(np.arange(0, 24 * 21 + 1, 24), minor=True)
    ax.set_xticklabels(["0", "7 j", "14 j", "21 j"])
    ax.set_xlim(0, 24 * 21)
    ax.set_ylim(0.4, 1.0)
    ax.set_xlabel("Retard (pics chaque jour à la même heure, plus hauts chaque semaine)")
    ax.set_ylabel("Corrélation avec la conso de l'heure")
    ax.set_title("La conso d'il y a 7 jours ressemble plus à aujourd'hui que celle d'il y a 2 jours")
    og.source(fig, "Autocorrélation de la conso horaire, entraînement 2012-2023.")
    enregistrer(fig, "e04_autocorrelation")
    print("  autocorrélation :", {k: round(acf[k], 3) for k in (1, 24, 48, 72, 144, 168, 336)})
    return acf


# ============================================================ e05 redondances
def figure_correlations(df: pd.DataFrame) -> pd.DataFrame:
    vs = ["temperature_c", "temp_moy_24h", "temp_moy_72h", "humidite_pct", "vent_ms",
          "rayonnement_wm2", "ensoleillement_min", "precipitation_mm",
          "conso_lag_48h", "conso_lag_168h", "conso_lag_336h", "conso_moy24_lag48h", CIBLE]
    m = df[vs].astype(float).corr(method="spearman")
    noms = [NOMS.get(v, "conso (cible)") for v in vs]
    fig, ax = plt.subplots(figsize=(12, 10))
    im = ax.imshow(m.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(vs)), noms, rotation=55, ha="right", fontsize=12)
    ax.set_yticks(range(len(vs)), noms, fontsize=12)
    ax.grid(False)
    for i in range(len(vs)):
        for k in range(len(vs)):
            val = m.values[i, k]
            ax.text(k, i, fr(val, 2), ha="center", va="center", fontsize=9.5,
                    color="white" if abs(val) > 0.6 else og.ENCRE)
    fig.colorbar(im, ax=ax, shrink=0.75, label="corrélation de Spearman")
    ax.set_title("Les 3 températures et les 4 retards de conso disent presque la même chose")
    fig.text(0.01, -0.06, "Corrélation de rangs (Spearman : capte tout lien qui monte ou descend), "
             "entraînement 2012-2023, une valeur par heure.", fontsize=10, color=og.GRIS)
    enregistrer(fig, "e05_correlations_variables")
    # Paires très redondantes.
    paires = [(vs[i], vs[k], m.values[i, k]) for i in range(len(vs)) for k in range(i)
              if abs(m.values[i, k]) >= 0.8 and CIBLE not in (vs[i], vs[k])]
    for a, b, val in sorted(paires, key=lambda p: -abs(p[2])):
        print(f"  redondance {NOMS[a]} / {NOMS[b]} : {val:+.2f}")
    return m


# ============================================================ e06 info mutuelle
def scores_variables(df: pd.DataFrame) -> pd.DataFrame:
    """Pour chaque variable : Pearson, Spearman, η², information mutuelle avec la conso."""
    try:
        from sklearn.feature_selection import mutual_info_regression
    except ImportError:
        raise SystemExit("scikit-learn manque : taper  %pip install scikit-learn  dans la "
                         "console de Spyder, redémarrer le noyau, puis relancer (F5).")

    rng = np.random.default_rng(GRAINE)
    lignes = []
    for v in VARIABLES:
        d = df[[v, CIBLE]].dropna().astype(float)
        if d[v].nunique() < 2:                        # variable constante sur le train
            lignes.append({"variable": v, "n_heures": len(d)})
            continue
        ech = d.iloc[rng.choice(len(d), min(ECHANTILLON_MI, len(d)), replace=False)]
        discrete = d[v].nunique() <= 31               # 0/1, heure, jour, mois…
        x = ech[[v]].values
        if not discrete:                              # départage des valeurs égales (pluie = 0…)
            x = x + rng.normal(0, 1e-6 * (np.std(x) or 1), x.shape)
        mi = mutual_info_regression(x, ech[CIBLE].values, discrete_features=[discrete],
                                    n_neighbors=3, random_state=GRAINE)[0]
        lignes.append({"variable": v, "n_heures": len(d),
                       "pearson": d[v].corr(d[CIBLE]),
                       "spearman": d[v].corr(d[CIBLE], method="spearman"),
                       "eta2": eta2(d[v], d[CIBLE]),
                       "info_mutuelle": mi})
    s = pd.DataFrame(lignes).set_index("variable")
    s["famille"] = s.index.map(FAMILLE)
    s["info_mutuelle"] = s["info_mutuelle"].fillna(0)
    s["rang_info_mutuelle"] = s["info_mutuelle"].rank(ascending=False, method="min").astype(int)
    return s


def figure_info_mutuelle(s: pd.DataFrame) -> None:
    s = s.sort_values("info_mutuelle").tail(22)
    fig, axes = plt.subplots(1, 2, figsize=(15, 8.5), sharey=True)
    y = np.arange(len(s))
    coul = [COULEUR_FAMILLE[f] for f in s["famille"]]
    axes[0].barh(y, s["pearson"].abs(), color=coul, alpha=0.85)
    axes[0].set_title("|Pearson| : lien en ligne droite", fontsize=15)
    axes[0].set_xlim(0, 1)
    axes[1].barh(y, s["info_mutuelle"], color=coul, alpha=0.85)
    axes[1].set_title("Information mutuelle : lien de toute forme", fontsize=15)
    axes[0].set_yticks(y, [NOMS[v] for v in s.index], fontsize=12)
    axes[1].set_xlabel("en nats (0 = aucun lien)")
    from matplotlib.patches import Patch
    axes[1].legend(handles=[Patch(color=c, label=f) for f, c in COULEUR_FAMILLE.items()],
                   loc="lower right", fontsize=12)
    fig.suptitle("Le jour de l'année : presque aucun lien en ligne droite, mais beaucoup d'information",
                 x=0.01, ha="left", fontsize=18, fontweight="bold")
    og.source(fig, f"Entraînement 2012-2023 ; information mutuelle sur {og.nb(ECHANTILLON_MI)} "
                   "heures tirées au hasard (estimateur des k plus proches voisins). "
                   "22 premières variables sur 37.")
    enregistrer(fig, "e06_pearson_vs_info_mutuelle")


# ============================================================ e07 EDA contre SHAP
def figure_eda_vs_shap(s: pd.DataFrame) -> pd.DataFrame:
    if not FICHIER_SHAP.exists():
        print(f"  {FICHIER_SHAP.name} absent : lancer d'abord g10 (figure e07 sautée).")
        return s
    shap = pd.read_csv(FICHIER_SHAP, index_col="variable")
    s = s.join(shap[["shap_train", "shap_2024"]])
    s["part_shap_train_%"] = 100 * s["shap_train"] / s["shap_train"].sum()
    s["rang_shap_train"] = s["shap_train"].rank(ascending=False, method="min").astype(int)

    fig, ax = plt.subplots(figsize=(12, 8))
    for f, c in COULEUR_FAMILLE.items():
        d = s[s["famille"] == f]
        ax.scatter(d["rang_info_mutuelle"], d["rang_shap_train"], s=70, color=c, label=f,
                   edgecolors="white", zorder=3)
    ax.plot([1, len(s)], [1, len(s)], color=og.GRIS, ls="--", lw=1)
    ecart = (s["rang_info_mutuelle"] - s["rang_shap_train"]).abs()
    a_nommer = set(s.nsmallest(6, "rang_shap_train").index) | set(ecart.nlargest(7).index)
    for v in a_nommer:
        ax.annotate(NOMS[v], (s.at[v, "rang_info_mutuelle"], s.at[v, "rang_shap_train"]),
                    xytext=(6, 4), textcoords="offset points", fontsize=11, color=og.ENCRE)
    ax.set_xlim(0, len(s) + 1)
    ax.set_ylim(len(s) + 1, 0)                                  # rang 1 en haut
    ax.set_xlabel("Rang selon l'EDA (information mutuelle avec la conso)")
    ax.set_ylabel("Rang selon SHAP (CatBoost v1, 2012-2023)")
    ax.set_title("L'EDA repère température et passé de la conso, mais rate l'heure et le jour ouvré")
    ax.legend(loc="lower left", fontsize=12)
    rho = s["rang_info_mutuelle"].corr(s["rang_shap_train"], method="spearman")
    og.source(fig, f"Un point = une variable (37). Sur la diagonale : même rang. "
                   f"Corrélation des deux classements (Spearman) : {fr(rho)}.")
    enregistrer(fig, "e07_eda_vs_shap")
    print(f"  accord des classements EDA / SHAP (Spearman) : {rho:.2f}")
    return s


# ============================================================ lancement
if __name__ == "__main__":
    df = preparer()
    jours = par_jour(df)
    print("\ne01 température"); figure_temperature(df)
    print("\ne02 calendrier"); figure_calendrier(df)
    print("\ne03 jours spéciaux"); figure_jours_speciaux(jours); figure_tempo_temperature(jours)
    print("\ne04 autocorrélation"); figure_autocorrelation(df)
    print("\ne05 redondances"); figure_correlations(df)
    print("\ne06 information mutuelle (1 à 2 min)")
    scores = scores_variables(df)
    figure_info_mutuelle(scores)
    print("\ne07 EDA contre SHAP"); scores = figure_eda_vs_shap(scores)
    scores = scores.sort_values("info_mutuelle", ascending=False)
    DOSSIER_EDA.mkdir(parents=True, exist_ok=True)
    scores.round(4).to_csv(DOSSIER_EDA / "eda_scores_variables.csv")
    print(f"\nScores écrits dans {(DOSSIER_EDA / 'eda_scores_variables.csv').relative_to(og.RACINE)}")
    print(scores[["famille", "pearson", "eta2", "info_mutuelle", "rang_info_mutuelle"]
                 + [c for c in ("rang_shap_train", "part_shap_train_%") if c in scores]]
          .round(3).to_string())
