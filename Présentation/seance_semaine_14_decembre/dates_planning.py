from datetime import date
D0 = date(2026, 10, 1)
def d(md):
    m, j = map(int, md.split("-")); return date(2026 if m >= 10 else 2027, m, j)
P = [
 ("Données et qualité", ("10-01","11-02"), 150, 270, [
   ("Base, météo, calendrier", "10-01","11-13","fait"),
   ("Features historiques", "11-09","11-23","fait"),
   ("Tempo (testé, retiré)", "11-16","11-20","fait"),
   ("Météo prévue Open-Meteo", "11-16","11-25","fait"),
   ("Météo prévue ECMWF", "11-23","12-15","fait")]),
 ("Modèles et ablation", ("11-01","12-15"), 250, 250, [
   ("EDA face à SHAP", "11-16","11-25","fait"),
   ("Corrélations (Pearson)", "11-25","12-01","fait"),
   ("3 modèles", "11-09","11-25","fait"),
   ("Sélection (SHAP, Pearson)", "11-19","12-01","fait"),
   ("Réglage sur 3 années", "11-19","12-15","fait"),
   ("Incertitude (test gaussien)", "11-16","12-15","fait"),
   ("Distribution des erreurs", "11-26","12-06","fait"),
   ("Variable \\og pont\\fg{}", "11-26","12-06","fait"),
   ("Valeurs extrêmes", "12-01","12-15","fait"),
   ("AR 48 h puis hybride", "11-25","12-15","fait")]),
 ("Optimisation, test 2025", ("12-14","01-04"), 50, 50, [
   ("Régional en météo prévue", "12-16","01-04","cours"),
   ("Validation en météo prévue", "12-14","01-04","cours"),
   ("Test final 2025", "01-05","01-08","venir")]),
 ("Tableau de bord", ("11-08","01-19"), 100, 100, [("Tableau de bord", "11-09","01-15","cours")]),
 ("Rapport et soutenance", ("12-28","01-20"), 100, 100, [("Rapport et soutenance", "12-28","01-20","venir")]),
]
COPIL = d("12-09")
for nom, b, h1, h2, T in P:
    fin = max(d(t[2]) for t in T); deb = min(d(t[1]) for t in T)
    print(f"{nom:28s} base {b[0]}→{b[1]}  révisé {deb:%m-%d}→{fin:%m-%d}  décalage fin {(fin-d(b[1])).days:+d} j  h {h1}→{h2} ({h2-h1:+d})")
    for t in T:
        s, e = d(t[1]), d(t[2])
        ok = {"fait": e <= COPIL, "cours": s <= COPIL < e, "venir": s > COPIL}[t[3]]
        if not ok: print("   INCOHÉRENT", t)
print("total h", sum(p[2] for p in P), sum(p[3] for p in P))
