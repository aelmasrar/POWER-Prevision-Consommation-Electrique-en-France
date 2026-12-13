import sys
from datetime import date
exec(open("dates_planning.py").read().split("COPIL = ")[0])  # D0, d(), P
OUT = sys.argv[1]
K, GX = 4.1 / 115, 3.6
def X(md): return GX + (d(md) - D0).days * K
RH = 0.23
COL = {"fait": "ganttFait", "cours": "ganttCours", "venir": "ganttVenir"}
CH1, CH2, CEH, CFP, CFR, CDF = 8.35, 8.9, 9.55, 10.25, 10.95, 11.75

g = []
a = g.append
for m, md in (("oct.", "10-01"), ("nov.", "11-01"), ("déc.", "12-01"), ("janv.", "01-01")):
    a(rf"\node[anchor=south west,text=grisTexte,inner sep=1pt] at ({X(md):.3f},0.02) {{{m}}};")
for lab, x in (("h\\\\initial", CH1), ("h\\\\révisé", CH2), ("écart\\\\heures", CEH), ("fin\\\\prévue", CFP), ("fin\\\\révisée", CFR), ("décalage\\\\de fin", CDF)):
    a(rf"\node[anchor=south east,align=right,text=grisTexte,inner sep=1pt,font=\fontsize{{5}}{{5.5}}\selectfont] at ({x},0.02) {{{lab}}};")
row = 0
def y(r): return -(0.2 + r * RH)
ylines = []
for nom, b, h1, h2, T in P:
    fin = max(d(t[2]) for t in T)
    dec = (fin - d(b[1])).days
    dtxt = "0 j" if dec == 0 else (f"+{dec} j" if dec > 0 else rf"\textminus{{}}{-dec} j")
    fp, fr = d(b[1]).strftime("%d/%m"), fin.strftime("%d/%m")
    ehtxt = "0" if h2 == h1 else f"{h2-h1:+d}".replace("-", r"\textminus{}")
    yy = y(row)
    if row: ylines.append(yy + RH / 2)
    a(rf"\node[anchor=west,inner sep=0,text=bleuPOWER,font=\tiny\bfseries] at (0,{yy:.3f}) {{{nom}}};")
    single = len(T) == 1 and T[0][0] == nom
    if single:
        a(rf"\fill[ganttBase] ({X(b[0]):.3f},{yy+0.03:.3f}) rectangle ({X(b[1]):.3f},{yy+0.085:.3f});")
        t = T[0]
        a(rf"\fill[{COL[t[3]]}] ({X(t[1]):.3f},{yy-0.095:.3f}) rectangle ({X(t[2]):.3f},{yy-0.005:.3f});")
    else:
        a(rf"\fill[ganttBase] ({X(b[0]):.3f},{yy-0.03:.3f}) rectangle ({X(b[1]):.3f},{yy+0.03:.3f});")
    bold = r"\bfseries"
    a(rf"\node[anchor=east,inner sep=0,text=grisTexte,font=\tiny{bold}] at ({CH1},{yy:.3f}) {{{h1}}};")
    a(rf"\node[anchor=east,inner sep=0,font=\tiny{bold}] at ({CH2},{yy:.3f}) {{{h2}}};")
    a(rf"\node[anchor=east,inner sep=0,font=\tiny{bold},text={'rougeMal' if h2>h1 else 'grisTexte'}] at ({CEH},{yy:.3f}) {{{ehtxt}}};")
    a(rf"\node[anchor=east,inner sep=0,font=\tiny,text=grisTexte] at ({CFP},{yy:.3f}) {{{fp}}};")
    a(rf"\node[anchor=east,inner sep=0,font=\tiny] at ({CFR},{yy:.3f}) {{{fr}}};")
    a(rf"\node[anchor=east,inner sep=0,font=\tiny{bold},text={'rougeMal' if dec>0 else 'grisTexte'}] at ({CDF},{yy:.3f}) {{{dtxt}}};")
    row += 1
    if single: continue
    for tn, s, e, st in T:
        yy = y(row)
        a(rf"\node[anchor=west,inner sep=0,text=grisTexte,font=\tiny] at (0.15,{yy:.3f}) {{{tn}}};")
        a(rf"\fill[{COL[st]}] ({X(s):.3f},{yy-0.065:.3f}) rectangle ({X(e):.3f},{yy+0.065:.3f});")
        row += 1
# jalons
jal = []
yy = y(row); ylines.append(yy + RH / 2)
a(rf"\node[anchor=west,inner sep=0,text=bleuPOWER,font=\tiny\bfseries] at (0,{yy:.3f}) {{Jalons}};")
for md, lab in (("12-09", "COPIL, 9 déc."), ("01-20", "soutenance, 20 janv.")):
    a(rf"\fill[ganttJalon] ({X(md):.3f},{yy:.3f}) +(0,0.09) -- +(0.07,0) -- +(0,-0.09) -- +(-0.07,0) -- cycle;")
    jal.append(rf"\node[anchor=west,inner sep=1pt,fill=white,font=\tiny\bfseries,text=ganttJalon] at ({X(md)+0.09:.3f},{yy:.3f}) {{{lab}}};")
row += 1
ybot = y(row) + RH / 2
for yl in ylines:
    a(rf"\draw[black!12] (0,{yl:.3f}) -- ({CDF},{yl:.3f});")
for md in ("10-01", "11-01", "12-01", "01-01"):
    a(rf"\draw[black!10] ({X(md):.3f},0) -- ({X(md):.3f},{ybot:.3f});")
a(rf"\draw[orangeRTE,thick,dashed] ({X('12-09'):.3f},0) -- ({X('12-09'):.3f},{ybot+0.1:.3f});")
a(rf"\draw[bleuPOWER] (0,0) -- ({CDF},0);")
g.extend(jal)
a(rf"\draw[black,semithick] (0,{ybot:.3f}) -- ({CDF},{ybot:.3f});")
yt = ybot - 0.17
a(rf"\node[anchor=west,inner sep=0,font=\tiny\bfseries] at (0,{yt:.3f}) {{Total}};")
for x, v, c in ((CH1, "650", "grisTexte"), (CH2, "770", "black"), (CEH, "+120", "rougeMal"), (CFP, "20/01", "grisTexte"), (CFR, "20/01", "black"), (CDF, "0 j", "grisTexte")):
    a(rf"\node[anchor=east,inner sep=0,font=\tiny\bfseries,text={c}] at ({x},{yt:.3f}) {{{v}}};")
yl = yt - 0.36
legend = [("ganttBase", 0.06, "planning de base"), ("ganttFait", 0.13, "terminé"), ("ganttCours", 0.13, "en cours"), ("ganttVenir", 0.13, "à venir")]
x = 0
for col, h, lab in legend:
    a(rf"\fill[{col}] ({x},{yl-h/2:.3f}) rectangle ({x+0.35},{yl+h/2:.3f}); \node[anchor=west,inner sep=1pt,font=\tiny,text=grisTexte] at ({x+0.38},{yl:.3f}) {{{lab}}};")
    x += 0.38 + 0.12 * len(lab) + 0.25
a(rf"\fill[ganttJalon] ({x+0.07},{yl:.3f}) +(0,0.09) -- +(0.07,0) -- +(0,-0.09) -- +(-0.07,0) -- cycle; \node[anchor=west,inner sep=1pt,font=\tiny,text=grisTexte] at ({x+0.18},{yl:.3f}) {{jalon}};")
GANTT = "\n    ".join(g)

tex = open("copil_modele.tex").read().replace("%%GANTT%%", GANTT)
open(OUT, "w").write(tex)
print("rows", row, "bas", round(yl, 2))
