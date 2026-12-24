"""Figures de la recherche de paramètres en météo prévue (3 plis, graines).

Lit resultats/reglage_meteo_prevue.csv (13 réglages, graine 42) et
resultats/reglage_meteo_prevue_graines.csv (4 réglages, graines 0, 1, 2).
Lancer : .venv/bin/python figure_reglage_meteo_prevue.py
Sorties : figures/lightgbm_24_reglage_meteo_prevue.png,
          figures/lightgbm_25_reglage_graines.png
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import train_lightgbm as tl

RTE = {2022: 1025, 2023: 1366, 2024: 1428}
COUL_AN = {2022: "#9A9AA8", 2023: "#6F7FC0", 2024: tl.BLEU}


def fig_13_reglages():
    r = pd.read_csv("resultats/reglage_meteo_prevue.csv")
    t = r.pivot(index="reglage", columns="validation", values="mae")
    t["moyenne"] = t.mean(axis=1)
    t = t.sort_values("moyenne")
    fig, ax = plt.subplots(figsize=(11, 5.5))
    y = np.arange(len(t))
    for j, an in enumerate((2022, 2023, 2024)):
        ax.barh(y + (j - 1) * 0.27, t[an], 0.27, color=COUL_AN[an],
                label=str(an))
    ax.scatter(t["moyenne"], y, color=tl.NOIR, zorder=3, s=25,
               label="moyenne 3 ans")
    for i, v in enumerate(t["moyenne"]):
        ax.text(v + 30, i, f"{v:.0f}", va="center", fontsize=9,
                bbox=dict(fc="white", ec="none", pad=1, alpha=0.85))
    ax.axvline(np.mean(list(RTE.values())), color=tl.ORANGE, ls="--",
               label="RTE J-1, moyenne 3 ans (1 273)")
    ax.set_yticks(y)
    ax.set_yticklabels(t.index)
    ax.invert_yaxis()
    ax.set_xlabel("MAE (MW)")
    ax.set_title("Recherche de paramètres en météo prévue · 3 plis, graine 42")
    ax.legend(fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.1),
              ncol=5, frameon=False)
    fig.savefig("figures/lightgbm_24_reglage_meteo_prevue.png")
    plt.close(fig)


def fig_graines():
    a = pd.read_csv("resultats/reglage_meteo_prevue.csv")
    a["graine"] = 42
    b = pd.read_csv("resultats/reglage_meteo_prevue_graines.csv")
    noms = ["reference", "lambda_30", "min_800", "lambda_30_min_800"]
    r = pd.concat([a[a.reglage.isin(noms)], b])
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6), sharey=False)
    for ax, an in zip(axes, (2022, 2023, 2024)):
        d = r[r.validation == an]
        for i, n in enumerate(noms):
            v = d[d.reglage == n]["mae"]
            c = tl.BLEU if n == "min_800" else tl.GRIS
            ax.scatter([i] * len(v), v, color=c, s=40, alpha=0.8)
            ax.hlines(v.mean(), i - 0.25, i + 0.25, color=c, lw=3)
            ax.text(i + 0.28, v.mean(), f"{v.mean():.0f}", va="center",
                    fontsize=9)
        ax.axhline(RTE[an], color=tl.ORANGE, ls="--")
        ax.text(3.4, RTE[an], "RTE", color=tl.ORANGE, va="bottom",
                ha="right", fontsize=9)
        ax.set_xticks(range(len(noms)))
        ax.set_xticklabels(["actuel\n(400)", "lambda 30", "min 800",
                            "lambda 30\n+ min 800"], fontsize=9)
        ax.set_xlim(-0.5, 3.6)
        ax.set_title(f"Validation {an}")
    axes[0].set_ylabel("MAE (MW), un point par graine")
    fig.suptitle("Stabilité selon la graine (4 graines) · trait = moyenne",
                 fontweight="bold")
    fig.tight_layout()
    fig.savefig("figures/lightgbm_25_reglage_graines.png")
    plt.close(fig)


if __name__ == "__main__":
    fig_13_reglages()
    fig_graines()
