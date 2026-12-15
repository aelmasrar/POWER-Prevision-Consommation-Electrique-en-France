"""
Étape 12 : ajouter les ponts à la base (vue v_ponts + colonne est_pont de v_base_modele).

Pourquoi : les plus grosses erreurs de CatBoost en 2024-2025 sont des ponts (10/05/2024 :
+4,1 GW en moyenne sur la journée ; 02/05/2025 : +3,5 GW ; 10/11/2025 : +3,2 GW). Le modèle
voit « jour ouvré » et prévoit une journée de travail normale, alors que beaucoup de gens
ne travaillent pas. Le calendrier d'Amine n'a pas de colonne « pont ».

Définition : un pont est un jour ouvré (ni week-end ni férié) dont la veille ET le lendemain
sont chômés (week-end ou férié). Exemples : vendredi après le jeudi de l'Ascension, lundi
avant un mardi 11 novembre, mercredi 09/05/2018 entre le 8 mai et l'Ascension.
Les ponts de 2 jours ne sont pas comptés (voir le commentaire dans schema_power.sql).

Rien n'est stocké : v_ponts est une VUE calculée à partir de la table calendrier (fenêtre
lag/lead sur les jours). Si Amine change son calendrier et qu'on relance 06, les ponts
suivent tout seuls. Le script :
  1. exécute donnees/schema_power.sql (qui crée v_ponts et recrée v_base_modele avec est_pont) ;
  2. recalcule les ponts en Python à partir de la table calendrier et vérifie que la vue
     donne exactement les mêmes jours ;
  3. vérifie que v_base_modele a toujours 122 736 heures, toutes avec est_pont renseigné ;
  4. affiche la liste des ponts.
Tout se fait dans une seule transaction : si une vérification échoue, rien n'est gardé.
Il peut être relancé autant de fois qu'on veut (aucune donnée n'est ajoutée ni effacée).

Connexion : comme l'étape 3, DATABASE_URL ou le fichier POWER/.env.

Usage (depuis le dossier POWER) :
    python code/donnees/12_ajouter_ponts.py
"""

import datetime as dt
import importlib.util
from pathlib import Path

import pandas as pd
import psycopg

RACINE = Path(__file__).resolve().parents[2]
SCHEMA = RACINE / "donnees" / "schema_power.sql"
NB_HEURES = 122_736                      # heures de la base 2012-2025 (France)
JOURS = ["lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche"]

# Même lecture de DATABASE_URL que l'étape 3.
_spec = importlib.util.spec_from_file_location(
    "etape3", Path(__file__).with_name("03_charger_postgres.py"))
_etape3 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_etape3)


def ponts_en_python(cal: pd.DataFrame) -> set:
    """Même règle que la vue, écrite autrement, pour contrôler la vue."""
    chome = {r.date_locale: bool(r.est_weekend or r.est_ferie) for r in cal.itertuples()}

    def est_chome(jour: dt.date) -> bool:
        if jour in chome:
            return chome[jour]
        return jour.isoweekday() >= 6 or (jour.month, jour.day) == (1, 1)

    un_jour = dt.timedelta(days=1)
    return {j for j, c in chome.items()
            if not c and est_chome(j - un_jour) and est_chome(j + un_jour)}


def main() -> None:
    with psycopg.connect(_etape3.adresse_base()) as conn, conn.cursor() as cur:
        # Crée v_ponts et recrée v_base_modele (avec est_pont).
        cur.execute(SCHEMA.read_text(encoding="utf-8"))

        cur.execute("SELECT date_locale, est_weekend, est_ferie, nom_ferie FROM calendrier "
                    "ORDER BY date_locale")
        cal = pd.DataFrame(cur.fetchall(), columns=["date_locale", "est_weekend",
                                                    "est_ferie", "nom_ferie"])
        if cal.empty:
            raise SystemExit("Table calendrier vide : lancer d'abord 06_charger_calendrier.py.")
        trous = pd.date_range(cal["date_locale"].min(), cal["date_locale"].max()).size - len(cal)
        if trous:
            raise SystemExit(f"Calendrier : {trous} jours manquants, la règle veille/lendemain "
                             "serait fausse. Rien n'est enregistré.")

        cur.execute("SELECT date_locale, est_pont FROM v_ponts")
        vue = dict(cur.fetchall())
        if len(vue) != len(cal) or any(v is None for v in vue.values()):
            raise SystemExit("v_ponts n'a pas une valeur par jour du calendrier : rien n'est "
                             "enregistré.")
        ponts_vue = {j for j, p in vue.items() if p}
        ponts_py = ponts_en_python(cal)
        if ponts_vue != ponts_py:
            raise SystemExit(f"v_ponts et le calcul Python diffèrent : {sorted(ponts_vue ^ ponts_py)}"
                             " : rien n'est enregistré.")

        cur.execute("SELECT count(*), count(est_pont), count(*) FILTER (WHERE est_pont) "
                    "FROM v_base_modele WHERE code_region = 'FR'")
        n_vue, avec_pont, heures_pont = cur.fetchone()
        if n_vue != NB_HEURES:
            raise SystemExit(f"v_base_modele : {n_vue} heures au lieu de {NB_HEURES} (une jointure "
                             "a dupliqué ou perdu des lignes) : rien n'est enregistré.")
        if avec_pont != n_vue:
            raise SystemExit(f"v_base_modele : {n_vue - avec_pont} heures sans est_pont : rien "
                             "n'est enregistré.")
        # Fin du bloc : la transaction est validée seulement si on arrive ici.

    # ------------------------------------------------------------------ résumé
    feries = cal.set_index("date_locale")["nom_ferie"]
    un_jour = dt.timedelta(days=1)
    print(f"v_ponts : {len(ponts_vue)} ponts sur {len(cal)} jours "
          f"({cal['date_locale'].min():%d/%m/%Y} -> {cal['date_locale'].max():%d/%m/%Y})")
    print(f"v_base_modele : {n_vue} heures, est_pont vrai sur {heures_pont} heures")
    annee = None
    for j in sorted(ponts_vue):
        if j.year != annee:
            annee = j.year
            n = sum(1 for p in ponts_vue if p.year == annee)
            print(f"  {annee} ({n}) :")
        motif = [f"{q} {feries[k]}" for q, k in (("après", j - un_jour), ("avant", j + un_jour))
                 if isinstance(feries.get(k), str)]
        print(f"    {JOURS[j.weekday()]:<9} {j:%d/%m/%Y}  ({', '.join(motif)})")
    print("Penser à relire la base dans les scripts de modèle : charger_base(rafraichir=True),")
    print("puis ajouter 'est_pont' à la liste des variables du modèle.")


if __name__ == "__main__":
    main()
