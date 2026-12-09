"""Figure 12 : où CatBoost se trompe, jour par jour, sur la validation 2024.

Même lecture que la diapo « L'erreur jour par jour » du deck du groupe (LightGBM),
pour pouvoir comparer les deux modèles sur la même année :
  - une barre par jour = erreur moyenne des 24 heures du jour, en GW ;
  - CONVENTION : erreur = prévu - réel.
      barre au-dessus de 0 (rouge) = le modèle a SURESTIMÉ la conso ;
      barre en dessous de 0 (bleu)  = le modèle a SOUS-ESTIMÉ la conso ;
  - courbe orange = même erreur pour la prévision RTE de la veille (J-1) ;
  - les pires jours sont annotés avec leur explication (férié, pont, vacances…).

Modèle : CatBoost du protocole commun (météo prévue sur 2024, réglage par
validation 3 ans, sans Tempo). La météo prévue commence le 19/01/2024 : les
18 premiers jours de janvier n'ont pas de prévision, ils sont laissés vides.

Utilisation : ouvrir dans Spyder, F5. La figure va dans figures/.
"""
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

import outils_graphiques as og

DOSSIER = og.RESULTATS / "v3_meteo_prevue_cv_sans_tempo"
COLONNE = "après : réglage 3 ans, météo prévue | valid 2024"
N_PIRES = 6
ROUGE = "#c0392b"     # surestimé
BLEU = "#1f4e9c"      # sous-estimé


def raison(d: pd.Timestamp, jours: pd.DataFrame, v: float) -> str:
    """Explication probable du jour d (heure de Paris), tirée du calendrier et de la
    météo de la base. Si aucune règle ne s'applique : « cause non évidente »."""
    j = jours.loc[d]
    if j["est_ferie"]:
        return str(j["nom_ferie"]).split(" (")[0]
    avant = d - pd.Timedelta(days=1)
    apres = d + pd.Timedelta(days=1)
    if (d.weekday() == 4 and jours.loc[avant, "est_ferie"]) or \
       (d.weekday() == 0 and jours.loc[apres, "est_ferie"]):
        return "pont"
    if j["periode_noel"] or j["fin_annee"]:
        return "fêtes de fin d'année"
    # changement brutal de température par rapport à la semaine d'avant :
    # le lag 7 jours et le lag 48 h « traînent » l'ancienne conso
    dt = j["temperature_c"] - jours.loc[d - pd.Timedelta(days=7), "temperature_c"]
    if dt >= 4 and v > 0:
        return f"redoux (+{dt:.0f} °C en 7 j)"
    if dt <= -4 and v < 0:
        return f"froid ({dt:.0f} °C en 7 j)"
    morceaux = []
    if d.weekday() >= 5:
        morceaux.append("week-end")
    if j["nb_zones_vacances"] >= 1:
        morceaux.append("vacances")
    return ", ".join(morceaux) if morceaux else "cause non évidente"


# ------------------------------------------------------------------ données
base = og.charger_base()
pred = pd.read_parquet(DOSSIER / "predictions_2024_2025.parquet")
pred.index = pd.to_datetime(pred.index, utc=True)

h = base.loc["2024-01-01":"2024-12-31 23:00", ["conso_mw", "prevision_j1_mw"]].join(
    pred[[COLONNE]].rename(columns={COLONNE: "catboost_mw"}))
h = h.dropna()          # heures avec réel + RTE + CatBoost
h.index = h.index.tz_convert("Europe/Paris")
print(f"Heures comparées : {og.nb(len(h))} (du {h.index[0]:%d/%m} au {h.index[-1]:%d/%m/%Y})")

err = pd.DataFrame({
    "catboost": h["catboost_mw"] - h["conso_mw"],      # prévu - réel
    "rte": h["prevision_j1_mw"] - h["conso_mw"],
})
jour = err.resample("D").mean() / 1000                    # GW
nb_h = err["catboost"].resample("D").count()
jour = jour[nb_h >= 20]          # on écarte les jours incomplets (19/01, 01/01/2025)
jour.index = jour.index.tz_localize(None)

# calendrier et température moyenne du jour (heure de Paris)
cal = base[["est_ferie", "nom_ferie", "periode_noel", "fin_annee",
            "nb_zones_vacances", "temperature_c"]].copy()
cal.index = cal.index.tz_convert("Europe/Paris").tz_localize(None)
cal_jour = cal.resample("D").agg({"est_ferie": "max", "nom_ferie": "first",
                                  "periode_noel": "max", "fin_annee": "max",
                                  "nb_zones_vacances": "max", "temperature_c": "mean"})

# ------------------------------------------------------------------ figure
fig, ax = plt.subplots(figsize=(14, 6.75))
couleurs = [ROUGE if v > 0 else BLEU for v in jour["catboost"]]
ax.bar(jour.index, jour["catboost"], width=1.0, color=couleurs, linewidth=0, zorder=2)
ax.plot(jour.index, jour["rte"], color=og.RTE, linewidth=1.1, alpha=0.75, zorder=3)
ax.axhline(0, color=og.ENCRE_2, linewidth=0.8, zorder=1)

BAS = min(jour.min().min(), -1) - 1.2
HAUT = max(jour["catboost"].max(), 1) + 1.6

# pires jours, espacés d'au moins 20 jours pour que les étiquettes restent lisibles
pires = []
for d in jour["catboost"].abs().sort_values(ascending=False).index:
    if all(abs((d - p).days) >= 20 for p in pires):
        pires.append(d)
    if len(pires) == N_PIRES:
        break
pires = sorted(pires)
for k, d in enumerate(pires):
    v = jour.loc[d, "catboost"]
    texte = f"{og.JOURS[d.weekday()]} {d:%d/%m}, {raison(d, cal_jour, v)}\n{v:+.1f} GW".replace(".", ",")
    # étiquettes en haut / en bas du cadre ; si une étiquette du même côté est
    # à moins de 70 jours, on descend (ou monte) d'un cran pour ne pas chevaucher
    voisins = [p for p in pires[:k] if (d - p).days < 70
               and (jour.loc[p, "catboost"] > 0) == (v > 0)]
    cran = 1.1 * len(voisins)
    y_texte = HAUT - 0.15 - cran if v > 0 else BAS + 0.15 + cran
    x_texte = min(max(d, pd.Timestamp("2024-02-12")), pd.Timestamp("2024-11-20"))
    ax.annotate(texte, (d, v), xytext=(x_texte, y_texte), textcoords="data",
                ha="center", va="top" if v > 0 else "bottom", fontsize=10.5,
                color=og.ENCRE, linespacing=1.15,
                bbox=dict(facecolor="white", edgecolor="none", alpha=1, pad=1),
                arrowprops=dict(arrowstyle="-", color=og.GRIS, linewidth=0.8), zorder=5)

ax.xaxis.set_major_locator(mdates.MonthLocator())
ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: og.MOIS[mdates.num2date(x).month - 1]))
ax.set_xlim(pd.Timestamp("2024-01-01"), pd.Timestamp("2025-01-01"))
ax.set_ylim(BAS, HAUT)
ax.set_ylabel("Erreur moyenne du jour (GW)\nprévu - réel")
ax.set_title("Où CatBoost se trompe : erreur jour par jour, validation 2024", pad=50)

# résumé chiffré
mae_cb = jour["catboost"].abs().mean()
mae_rte = jour["rte"].abs().mean()
biais_cb, biais_rte = jour["catboost"].mean(), jour["rte"].mean()
part = (jour["catboost"].abs() > 1).mean() * 100
mieux = (jour["catboost"].abs() < jour["rte"].abs()).mean() * 100
def fr(x: float, signe: bool = False) -> str:
    """-0.24 -> '-0,24' (virgule décimale)."""
    return (f"{x:+.2f}" if signe else f"{x:.2f}").replace(".", ",")


resume = (f"Biais moyen : CatBoost {fr(biais_cb, True)} GW, RTE J-1 {fr(biais_rte, True)} GW.   "
          f"Écart moyen par jour : CatBoost {fr(mae_cb)} GW, RTE J-1 {fr(mae_rte)} GW.\n"
          f"CatBoost se trompe de plus de 1 GW un jour sur {100 / part:.0f} ({part:.0f} %) "
          f"et fait mieux que RTE {mieux:.0f} % des jours.")
ax.text(0, 1.015, resume,
        transform=ax.transAxes, ha="left", va="bottom", fontsize=11, color=og.ENCRE_2)
ax.legend(handles=[Patch(color=ROUGE, label="CatBoost surestime (prévu > réel)"),
                   Patch(color=BLEU, label="CatBoost sous-estime (prévu < réel)"),
                   Line2D([], [], color=og.RTE, label="RTE J-1 (même calcul)")],
          loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=3, fontsize=11.5)
fig.text(0.01, -0.10, "Validation 2024, météo prévue (pas de prévision météo avant le 19/01). "
               "Barre = moyenne des 24 erreurs horaires du jour (heure de Paris).",
         fontsize=10, color=og.GRIS, ha="left", va="top")

print("\nPires jours CatBoost (prévu - réel, GW) :")
for d in pires:
    print(f"  {og.JOURS[d.weekday()]} {d:%d/%m}  CatBoost {jour.loc[d, 'catboost']:+.2f}"
          f"  RTE {jour.loc[d, 'rte']:+.2f}  ({raison(d, cal_jour, jour.loc[d, 'catboost'])})")
print("\n" + resume)
og.enregistrer(fig, "g12_erreur_signee_jour_par_jour_2024")
