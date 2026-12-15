"""Outils communs aux scripts de graphiques (style, chemins, lecture des données).

Tous les scripts de ce dossier s'utilisent pareil : ouvrir le fichier dans Spyder
et cliquer sur Exécuter (F5). Chaque figure est :
  - enregistrée en PNG (haute définition, format 16:9 pour les diapos) dans
    POWER/code/graphiques/figures/
  - affichée dans le panneau « Graphes » de Spyder.

Données lues :
  - la base : copie locale POWER/donnees/base/v_base_modele.parquet ; si elle
    n'existe pas encore, elle est créée en lisant Neon une seule fois (adresse lue
    dans POWER/.env par commun.py, jamais affichée) ;
  - les résultats CatBoost v0 : POWER/code/modeles/resultats/.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ICI = Path(__file__).resolve().parent                 # POWER/code/graphiques
RACINE = ICI.parents[1]                               # POWER
MODELES = RACINE / "code" / "modeles"
RESULTATS = MODELES / "resultats"
FIGURES = ICI / "figures"

sys.path.insert(0, str(MODELES))                      # pour importer commun.py

# Couleurs fixes : une couleur = une série, la même dans toutes les figures.
REEL = "#3a3a38"        # consommation réelle (gris foncé)
CATBOOST = "#2a78d6"    # CatBoost v0 (bleu)
RTE = "#eb6834"         # prévision RTE de la veille (orange)
TROISIEME = "#1baf7a"   # 3e catégorie (vert d'eau)
GRIS = "#9a9893"
ENCRE = "#0b0b0b"
ENCRE_2 = "#52514e"

JOURS = ["lun", "mar", "mer", "jeu", "ven", "sam", "dim"]
MOIS = ["janv", "févr", "mars", "avr", "mai", "juin",
        "juil", "août", "sept", "oct", "nov", "déc"]

plt.rcParams.update({
    "figure.figsize": (12, 6.75),     # 16:9
    "figure.dpi": 100,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
    "font.size": 14,
    "axes.titlesize": 18,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.labelsize": 14,
    "axes.labelcolor": ENCRE_2,
    "axes.edgecolor": "#c9c7c1",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": "#e6e4df",
    "grid.linewidth": 0.8,
    "xtick.color": ENCRE_2,
    "ytick.color": ENCRE_2,
    "legend.frameon": False,
    "legend.fontsize": 13,
    "lines.linewidth": 2,
})


def mw(x, _pos=None) -> str:
    """Format d'axe : 52000 -> '52 GW'."""
    return f"{x / 1000:.0f} GW"


def charger_base(voir_2025: bool = False) -> pd.DataFrame:
    """Vue v_base_modele (copie locale, sinon lecture Neon une fois).
    Sans TEST_FINAL, s'arrête fin 2024 ; voir_2025=True seulement pour décrire les données (g01-g04)."""
    from commun import charger_base as _charger
    return _charger(voir_2025=voir_2025)


def bloquer_sans_test_final(nom: str) -> None:
    """Pour les figures qui montrent un score ou une prévision de 2025."""
    from commun import bloquer_sans_test_final as _bloquer
    _bloquer(nom)


def charger_predictions() -> pd.DataFrame:
    """Prédictions horaires 2024 (valid) et 2025 (test) : réel, CatBoost v0, RTE J-1.
    Ajoute l'heure de Paris pour les graphiques."""
    p = pd.read_parquet(RESULTATS / "catboost_v0_predictions.parquet")
    p.index = pd.to_datetime(p.index, utc=True)
    p["heure_paris"] = p.index.tz_convert("Europe/Paris")
    from commun import TEST_FINAL
    if not TEST_FINAL:
        p = p[p["partie"] != "test"]                    # 2025 caché avant le test final
    return p


def nb(n) -> str:
    """122736 -> '122 736' (séparateur de milliers à la française)."""
    return f"{n:,.0f}".replace(",", " ")


def source(fig, texte: str) -> None:
    """Petite ligne de source en bas à gauche de la figure."""
    fig.text(0.01, -0.02, texte, fontsize=10, color=GRIS, ha="left", va="top")


def enregistrer(fig, nom: str) -> Path:
    FIGURES.mkdir(exist_ok=True)
    chemin = FIGURES / f"{nom}.png"
    fig.savefig(chemin, facecolor="white")
    print(f"Figure enregistrée : {chemin.relative_to(RACINE)}")
    plt.show()
    return chemin
