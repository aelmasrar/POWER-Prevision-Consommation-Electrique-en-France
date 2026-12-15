"""
Étape 7 : charger la couleur Tempo et les événements dans PostgreSQL.

Entrées (dossier donnees/base/tempo_evenements/ par défaut) :
  - tempo_jours.parquet          : une ligne par jour Tempo (date, couleur, source)
  - evenements_periodes.parquet  : une ligne par événement (catégorie, type, début, fin,
                                   intensité, connu_la_veille...)
  - tempo_horaire.parquet et evenements_horaire.parquet : versions horaires des mêmes
    données, NON chargées, servent seulement à vérifier la vue à la fin.
Sortie : tables tempo_jour (une ligne par jour) et evenement (une ligne par période) ;
         la vue v_base_modele en déduit les colonnes horaires tempo_* et evt_*.

Pourquoi charger les jours et les périodes plutôt que les fichiers horaires :
  - c'est la même règle que le calendrier (on stocke la source, la vue fait le passage
    à l'heure) ;
  - les fichiers horaires couvrent 2012-01-01 00 h -> 2025-12-31 23 h UTC alors que la base
    couvre 2011-12-31 23 h -> 2025-12-31 22 h UTC (années de Paris) : une heure manquerait.

Deux choix faits ici (voir le journal du 16/11/2026) :
  1. Tempo avant le 01/09/2014 : le fichier met TOUS les jours en bleu de sept. 2011 à
     août 2014, ce qui est faux (22 jours rouges et 43 blancs par hiver depuis les années
     1990). On charge donc NULL (couleur inconnue) avant cette date. Option
     --garder-tempo-avant-2014 pour charger le fichier tel quel.
  2. Événements imprévisibles (connu_la_veille = 0, les attentats) : chargés dans la table
     mais exclus des colonnes evt_<catégorie> de la vue (sinon fuite d'information) ;
     ils n'apparaissent que dans evt_imprevisible, à ne pas donner au modèle.

Le script remplace tout le contenu des deux tables : il peut être relancé sans doublon.
Tout se fait dans une seule transaction : si une vérification échoue, rien n'est gardé.
Il ne touche ni à la conso, ni à la météo, ni au calendrier.

Connexion : comme l'étape 3, DATABASE_URL ou le fichier POWER/.env.

Usage (depuis le dossier du dépôt) :
    python code/donnees/07_charger_tempo_evenements.py
    python code/donnees/07_charger_tempo_evenements.py --dossier chemin/vers/les/parquet
"""

import argparse
import datetime as dt
import importlib.util
from pathlib import Path

import pandas as pd
import psycopg

RACINE = Path(__file__).resolve().parents[2]
DOSSIER = RACINE / "donnees" / "base" / "tempo_evenements"
SCHEMA = RACINE / "donnees" / "schema_power.sql"
NB_HEURES = 122_736                      # heures de la base 2012-2025 (France)
TEMPO_FIABLE = dt.date(2014, 9, 1)       # avant : tout bleu dans le fichier, donc faux
COULEURS = {"bleu", "blanc", "rouge"}
CATEGORIES = ["sanitaire", "energie", "geopolitique", "social", "reglementaire",
              "sport", "meteo", "choc_national"]   # une colonne evt_<catégorie> dans la vue
COLONNES_EVT = ["id", "categorie", "type", "debut_utc", "fin_utc", "code_region",
                "description", "intensite", "connu_la_veille", "verifie"]

# Même lecture de DATABASE_URL que l'étape 3.
_spec = importlib.util.spec_from_file_location(
    "etape3", Path(__file__).with_name("03_charger_postgres.py"))
_etape3 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_etape3)


def nul_si_vide(x):
    return None if pd.isna(x) else x


# ------------------------------------------------------------------ lecture et contrôles
def lire_tempo(fichier: Path, garder_avant_2014: bool) -> pd.DataFrame:
    t = pd.read_parquet(fichier)
    t["date"] = pd.to_datetime(t["date"]).dt.date
    if t["date"].duplicated().any():
        raise SystemExit("Tempo : dates en double, à corriger avant de charger.")
    if not set(t["couleur"]) <= COULEURS:
        raise SystemExit(f"Tempo : couleurs inconnues {set(t['couleur']) - COULEURS}")
    attendu = pd.date_range(t["date"].min(), t["date"].max(), freq="D").date
    if len(attendu) != len(t):
        raise SystemExit(f"Tempo : {len(attendu) - len(t)} jours manquants")
    # La 1re heure de la base (01/01/2012 0 h Paris) appartient au jour Tempo du 31/12/2011.
    if t["date"].min() > dt.date(2011, 12, 31) or t["date"].max() < dt.date(2025, 12, 31):
        raise SystemExit("Tempo : le fichier doit couvrir du 31/12/2011 au 31/12/2025")

    t = t.sort_values("date").reset_index(drop=True)
    avant = t["date"] < TEMPO_FIABLE
    if not garder_avant_2014:
        n_faux = int(avant.sum())
        t.loc[avant, "couleur"] = None
        print(f"Tempo : {n_faux} jours avant le {TEMPO_FIABLE:%d/%m/%Y} mis à NULL "
              "(tous bleus dans le fichier)")
    return t


def lire_evenements(fichier: Path) -> pd.DataFrame:
    e = pd.read_parquet(fichier)
    manquantes = set(COLONNES_EVT) - set(e.columns)
    if manquantes:
        raise SystemExit(f"Événements : colonnes absentes {sorted(manquantes)}")
    e = e[COLONNES_EVT].copy()
    if e["id"].duplicated().any():
        raise SystemExit("Événements : identifiants en double")
    inconnues = set(e["categorie"]) - set(CATEGORIES)
    if inconnues:
        raise SystemExit(f"Événements : catégories sans colonne dans la vue {inconnues} "
                         "(ajouter une colonne evt_<catégorie> dans schema_power.sql)")
    for col in ["debut_utc", "fin_utc"]:
        if e[col].dt.tz is None:
            raise SystemExit(f"Événements : {col} sans fuseau horaire (attendu : UTC)")
    if (e["fin_utc"] <= e["debut_utc"]).any():
        raise SystemExit("Événements : une période finit avant de commencer")
    if not e["intensite"].between(1, 3).all():
        raise SystemExit("Événements : intensité hors de 1 à 3")
    for col in ["connu_la_veille", "verifie"]:
        if not e[col].isin([0, 1]).all():
            raise SystemExit(f"Événements : {col} contient autre chose que 0/1")
    return e.sort_values("id").reset_index(drop=True)


# ------------------------------------------------------------------ vérification finale
def comparer_aux_fichiers_horaires(vue: pd.DataFrame, dossier: Path) -> None:
    """Compare la vue aux fichiers horaires reçus, sur les heures communes."""
    f_tempo = dossier / "tempo_horaire.parquet"
    f_evt = dossier / "evenements_horaire.parquet"
    if f_tempo.exists():
        th = pd.read_parquet(f_tempo)
        commun = vue.index.intersection(th.index)
        v = vue.loc[commun]
        connu = v["tempo_couleur"].notna()
        h = th.loc[commun].set_axis(commun)
        ecarts = sum(int((v.loc[connu, c] != h.loc[connu, c]).sum())
                     for c in ["tempo_bleu", "tempo_blanc", "tempo_rouge"])
        print(f"Contrôle Tempo : {ecarts} écart(s) avec tempo_horaire sur "
              f"{int(connu.sum())} heures de couleur connue")
        if ecarts:
            raise SystemExit("La vue ne redonne pas tempo_horaire : rien n'est enregistré.")
    if f_evt.exists():
        eh = pd.read_parquet(f_evt)
        commun = vue.index.intersection(eh.index)
        v, h = vue.loc[commun], eh.loc[commun].set_axis(commun)
        for c in eh.columns:
            ecart = v[c] != h[c]
            if c == "evt_choc_national":   # attendu : la vue retire les attentats
                attendu = ecart & (h["evt_imprevisible"] == 1)
                print(f"Contrôle {c} : {int(attendu.sum())} heures d'attentats retirées "
                      "(voulu), autres écarts : " f"{int((ecart & ~attendu).sum())}")
                ecart = ecart & ~attendu
            if ecart.any():
                raise SystemExit(f"La vue ne redonne pas {c} ({int(ecart.sum())} écarts) : "
                                 "rien n'est enregistré.")
        print("Contrôle événements : la vue redonne evenements_horaire sur "
              f"{len(commun)} heures communes")


# ------------------------------------------------------------------ chargement
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dossier", type=Path, default=DOSSIER)
    p.add_argument("--garder-tempo-avant-2014", action="store_true",
                   help="charger les couleurs d'avant le 01/09/2014 telles quelles")
    a = p.parse_args()

    tempo = lire_tempo(a.dossier / "tempo_jours.parquet", a.garder_tempo_avant_2014)
    evt = lire_evenements(a.dossier / "evenements_periodes.parquet")

    with psycopg.connect(_etape3.adresse_base()) as conn, conn.cursor() as cur:
        # Crée tempo_jour, ajoute les colonnes d'evenement et recrée la vue.
        cur.execute(SCHEMA.read_text(encoding="utf-8"))

        cur.execute("DELETE FROM tempo_jour")
        with cur.copy("COPY tempo_jour (date_tempo, couleur, source) FROM STDIN") as copie:
            for ligne in tempo.itertuples(index=False):
                copie.write_row([ligne.date, nul_si_vide(ligne.couleur), ligne.source])

        cur.execute("DELETE FROM evenement")
        with cur.copy(f"COPY evenement ({', '.join(COLONNES_EVT)}) FROM STDIN") as copie:
            for r in evt.itertuples(index=False):
                copie.write_row([
                    int(r.id), r.categorie, r.type,
                    r.debut_utc.to_pydatetime(), r.fin_utc.to_pydatetime(),
                    nul_si_vide(r.code_region), r.description, int(r.intensite),
                    bool(r.connu_la_veille), bool(r.verifie)])
        # Les id viennent du fichier : on recale le compteur pour de futurs ajouts à la main.
        cur.execute("SELECT setval(pg_get_serial_sequence('evenement', 'id'), "
                    "(SELECT max(id) FROM evenement))")

        cur.execute("SELECT * FROM v_base_modele WHERE code_region = 'FR' ORDER BY heure_utc")
        noms = [d.name for d in cur.description]
        vue = pd.DataFrame(cur.fetchall(), columns=noms)
        vue["heure_utc"] = pd.to_datetime(vue["heure_utc"], utc=True)
        vue = vue.set_index("heure_utc")

        if len(vue) != NB_HEURES:
            raise SystemExit(f"v_base_modele : {len(vue)} heures au lieu de {NB_HEURES} "
                             "(une jointure a dupliqué ou perdu des lignes) : rien n'est enregistré.")
        sans_tempo = vue["tempo_couleur"].isna()
        if (sans_tempo & (vue.index >= pd.Timestamp("2014-09-01 04:00", tz="UTC"))).any():
            raise SystemExit("Des heures après le 01/09/2014 n'ont pas de couleur Tempo.")
        comparer_aux_fichiers_horaires(vue, a.dossier)
        # Fin du bloc : la transaction est validée seulement si on arrive ici.

    print(f"tempo_jour : {len(tempo)} jours du {tempo['date'].min():%d/%m/%Y} au "
          f"{tempo['date'].max():%d/%m/%Y}, dont {int(tempo['couleur'].isna().sum())} "
          "sans couleur")
    print(f"evenement : {len(evt)} périodes, dont "
          f"{int((evt['connu_la_veille'] == 0).sum())} imprévisibles")
    print(f"v_base_modele : {len(vue)} heures ; Tempo connu sur {int((~sans_tempo).sum())} "
          f"(rouge : {int(vue['tempo_rouge'].sum())} h, blanc : {int(vue['tempo_blanc'].sum())} h)")
    for c in CATEGORIES + ["imprevisible"]:
        print(f"  evt_{c:<14} : {int((vue['evt_' + c] > 0).sum()):>6} heures non nulles")
    print("Penser à relire la base dans les scripts de modèle : charger_base(rafraichir=True).")


if __name__ == "__main__":
    main()
