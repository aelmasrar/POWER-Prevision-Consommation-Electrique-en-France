"""Gantt de la séance (planning à jour + vacances), écrit en TikZ dans gantt.tex.
Données : ../copil/generateur/dates_planning.py (mêmes dates que le COPIL).
    python gantt_vacances.py
"""
from datetime import date
from pathlib import Path

ici = Path(__file__).parent
exec((ici / "../copil/generateur/dates_planning.py").read_text().split("COPIL = ")[0])  # D0, d(), P

FIN = d("01-24")
LX, RX = 3.7, 14.6                      # début et fin de l'axe du temps (cm)
K = (RX - LX) / (FIN - D0).days
def X(md): return LX + (d(md) - D0).days * K
RH = 0.255
def y(r): return -(0.25 + r * RH)
COL = {"fait": "ganttFait", "cours": "ganttCours", "venir": "ganttVenir"}
# vacances scolaires (calendrier national 2026-2027) : premier et dernier jour sans cours
VACANCES = [("10-17", "11-01", "Toussaint"), ("12-19", "01-03", "Noël")]

fond, g, haut = [], [], []
row = 0
for nom, b, h1, h2, T in P:
    yy = y(row)
    g.append(rf"\node[anchor=west,inner sep=0,text=bleuPOWER,font=\tiny\bfseries] at (0,{yy:.3f}) {{{nom}}};")
    single = len(T) == 1 and T[0][0] == nom
    if single:
        g.append(rf"\fill[ganttBase] ({X(b[0]):.3f},{yy+0.03:.3f}) rectangle ({X(b[1]):.3f},{yy+0.085:.3f});")
        t = T[0]
        g.append(rf"\fill[{COL[t[3]]}] ({X(t[1]):.3f},{yy-0.095:.3f}) rectangle ({X(t[2]):.3f},{yy-0.005:.3f});")
        row += 1
        continue
    g.append(rf"\fill[ganttBase] ({X(b[0]):.3f},{yy-0.03:.3f}) rectangle ({X(b[1]):.3f},{yy+0.03:.3f});")
    row += 1
    for tn, s, e, st in T:
        yy = y(row)
        g.append(rf"\node[anchor=west,inner sep=0,text=grisTexte,font=\tiny] at (0.15,{yy:.3f}) {{{tn}}};")
        g.append(rf"\fill[{COL[st]}] ({X(s):.3f},{yy-0.075:.3f}) rectangle ({X(e):.3f},{yy+0.075:.3f});")
        row += 1
yy = y(row)
g.append(rf"\node[anchor=west,inner sep=0,text=bleuPOWER,font=\tiny\bfseries] at (0,{yy:.3f}) {{Jalons}};")
for md, lab in (("12-09", "COPIL, 9 déc."), ("01-20", "soutenance, 20 janv.")):
    g.append(rf"\fill[ganttJalon] ({X(md):.3f},{yy:.3f}) +(0,0.1) -- +(0.08,0) -- +(0,-0.1) -- +(-0.08,0) -- cycle;")
    anc, dx = ("east", -0.1) if md == "01-20" else ("west", 0.1)
    haut.append(rf"\node[anchor={anc},inner sep=1pt,fill=white,font=\tiny\bfseries,text=ganttJalon] at ({X(md)+dx:.3f},{yy:.3f}) {{{lab}}};")
row += 1
ybot = y(row) + RH / 2

# vacances : bandes en fond, sur toute la hauteur
for a, b, lab in VACANCES:
    x0, x1 = X(a), X(b) + K
    fond.append(rf"\fill[vacances] ({x0:.3f},0.42) rectangle ({x1:.3f},{ybot:.3f});")
    fond.append(rf"\node[font=\tiny\bfseries,text=vacancesTexte,inner sep=0] at ({(x0+x1)/2:.3f},0.27) {{{lab}}};")
# mois
for m, md in (("oct.", "10-01"), ("nov.", "11-01"), ("déc.", "12-01"), ("janv.", "01-01")):
    fond.append(rf"\draw[black!10] ({X(md):.3f},0.42) -- ({X(md):.3f},{ybot:.3f});")
    fond.append(rf"\node[anchor=south west,text=grisTexte,inner sep=1pt,font=\tiny] at ({X(md):.3f},0.42) {{{m}}};")
fond.append(rf"\draw[bleuPOWER] (0,0.08) -- ({RX},0.08);")
haut.append(rf"\draw[orangeRTE,thick,dashed] ({X('12-09'):.3f},0.08) -- ({X('12-09'):.3f},{ybot:.3f});")
haut.append(rf"\draw[black,semithick] (0,{ybot:.3f}) -- ({RX},{ybot:.3f});")
# légende
yl = ybot - 0.3
x = 0
for col, h, lab in [("ganttBase", 0.06, "planning de base"), ("ganttFait", 0.15, "terminé"),
                    ("ganttCours", 0.15, "en cours"), ("ganttVenir", 0.15, "à venir"), ("vacances", 0.22, "vacances")]:
    haut.append(rf"\fill[{col}] ({x},{yl-h/2:.3f}) rectangle ({x+0.35},{yl+h/2:.3f}); \node[anchor=west,inner sep=1pt,font=\tiny,text=grisTexte] at ({x+0.38},{yl:.3f}) {{{lab}}};")
    x += 0.38 + 0.12 * len(lab) + 0.3
haut.append(rf"\fill[ganttJalon] ({x+0.07},{yl:.3f}) +(0,0.1) -- +(0.08,0) -- +(0,-0.1) -- +(-0.08,0) -- cycle; \node[anchor=west,inner sep=1pt,font=\tiny,text=grisTexte] at ({x+0.2},{yl:.3f}) {{jalon}};")
x += 1.2
haut.append(rf"\draw[orangeRTE,thick,dashed] ({x},{yl:.3f}) -- ({x+0.35},{yl:.3f}); \node[anchor=west,inner sep=1pt,font=\tiny,text=grisTexte] at ({x+0.38},{yl:.3f}) {{état au 9 décembre}};")

(ici / "gantt.tex").write_text("% généré par gantt_vacances.py, ne pas modifier à la main\n"
                               + "\n".join(fond + g + haut) + "\n")
print("lignes", row, "bas", round(yl, 2))
