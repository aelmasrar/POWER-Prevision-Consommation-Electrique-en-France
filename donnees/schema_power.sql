-- Schéma de la base POWER (PostgreSQL)
-- Règle : une table par source de données, toutes reliées par (heure_utc, code_region).
-- Période : 2012-2025 (train 2012-2023, valid 2024, test 2025). Tout est au pas horaire :
-- heure_utc = début de l'heure (07:00 = de 07:00 à 08:00 UTC).
-- Chaque membre n'écrit que dans ses tables ; la vue v_base_modele assemble le tout.
--   maxou        : region, conso_rte, production_filiere, conso_region
--   Yassine      : conso_nettoyee
--   Amine        : calendrier (une ligne par jour) ; v_ponts en est déduite
--   Hugo         : meteo
--   Amine / Hugo : evenement, tempo_jour (fichiers reçus le 16/11/2026)

-- Migration depuis le premier schéma : les vues sont recréées en fin de fichier ; l'ancienne
-- table calendrier horaire (jamais remplie) est retirée SEULEMENT si elle est vide (on
-- n'efface jamais le travail de quelqu'un).
-- meteo_prevue n'est plus touchée ici (06/12/2026) : depuis fin novembre c'est la table de
-- météo PRÉVUE 2024-2025 créée et remplie par code/donnees/11_charger_meteo_prevue.py du
-- dépôt du groupe. L'ancien bloc qui la supprimait faisait échouer tout le schéma.
DROP VIEW IF EXISTS v_base_modele;
DO $$
BEGIN
    IF EXISTS (SELECT 1 FROM information_schema.columns
               WHERE table_name = 'calendrier' AND column_name = 'heure_utc') THEN
        IF EXISTS (SELECT 1 FROM calendrier) THEN
            RAISE EXCEPTION 'Ancienne table calendrier (horaire) non vide : voir avec Amine';
        END IF;
        DROP TABLE calendrier;
    END IF;
END $$;

-- Référentiel des zones : 'FR' = France entière, puis les 12 régions métropolitaines.
CREATE TABLE IF NOT EXISTS region (
    code_region     TEXT PRIMARY KEY,          -- 'FR', 'IDF', 'ARA', ...
    nom             TEXT NOT NULL,             -- 'France', 'Île-de-France', ...
    zone_vacances   CHAR(1),                   -- 'A', 'B' ou 'C' (NULL pour 'FR')
    population      INTEGER                    -- pour pondérer la météo
);

-- [maxou] Consommation RTE éCO2mix, horaire, NON corrigée.
CREATE TABLE IF NOT EXISTS conso_rte (
    heure_utc           TIMESTAMPTZ NOT NULL,  -- toujours en UTC, début de l'heure
    code_region         TEXT NOT NULL REFERENCES region,
    conso_mw            REAL,                  -- cible (NULL si RTE n'a rien publié)
    prevision_j1_mw     REAL,                  -- prévision RTE de la veille : score à battre
    prevision_j_mw      REAL,                  -- prévision RTE du jour même
    nature              TEXT,                  -- 'définitive', 'consolidée', 'temps réel'
    nb_points           SMALLINT,              -- nb de pas de 15/30 min moyennés dans l'heure
    PRIMARY KEY (heure_utc, code_region)
);

-- [maxou] Consommation RTE éCO2mix RÉGIONALE, horaire, NON corrigée : 12 régions de
-- métropole (pas de Corse), du 01/01/2013 00:00 heure de Paris au 31/12/2025 (RTE ne publie
-- rien de régional avant 2013). Chargée par code/donnees/08b_charger_conso_regions.py.
-- Table à part (et pas dans conso_rte) pour que v_base_modele reste 1 ligne par heure.
-- Sert au dashboard (choix d'une région) ; pas de prévision RTE J-1 régionale.
CREATE TABLE IF NOT EXISTS conso_region (
    heure_utc           TIMESTAMPTZ NOT NULL,
    code_region         TEXT NOT NULL REFERENCES region,   -- 'IDF', 'ARA', ... (pas 'FR')
    conso_mw            REAL,                  -- NULL si RTE n'a rien publié
    nb_points           SMALLINT,              -- nb de pas de 30 min moyennés (2 en temps normal)
    PRIMARY KEY (heure_utc, code_region),
    CHECK (code_region <> 'FR')
);

-- [maxou] Production par filière (même fichier RTE), une colonne par filière.
-- (Format « large » : 10 fois moins de lignes qu'une ligne par filière, pour tenir
-- dans les 0,5 Go gratuits de Neon.)
-- Sert au dashboard, PAS aux modèles (inconnue la veille).
-- echanges_physiques_mw (solde import/export) et pompage_mw (conso des STEP) ne sont
-- pas de la production : à afficher à part.
CREATE TABLE IF NOT EXISTS production_filiere (
    heure_utc               TIMESTAMPTZ NOT NULL,
    code_region             TEXT NOT NULL REFERENCES region,
    nucleaire_mw            REAL,
    eolien_mw               REAL,
    solaire_mw              REAL,
    hydraulique_mw          REAL,
    gaz_mw                  REAL,
    charbon_mw              REAL,
    fioul_mw                REAL,
    bioenergies_mw          REAL,
    pompage_mw              REAL,
    echanges_physiques_mw   REAL,
    PRIMARY KEY (heure_utc, code_region)
);

-- [Yassine] Conso après nettoyage (trous, doublons, valeurs aberrantes).
CREATE TABLE IF NOT EXISTS conso_nettoyee (
    heure_utc           TIMESTAMPTZ NOT NULL,
    code_region         TEXT NOT NULL,
    conso_mw            REAL,
    methode             TEXT,                  -- 'aucune', 'interpolation', 'imputation', ...
    est_aberrante       BOOLEAN,
    PRIMARY KEY (heure_utc, code_region),
    FOREIGN KEY (heure_utc, code_region) REFERENCES conso_rte
);

-- [Amine] Calendrier : UNE LIGNE PAR JOUR, en heure de Paris (fériés et vacances sont des
-- infos journalières). Identique pour toutes les régions. La vue recopie chaque jour sur
-- ses 23, 24 ou 25 heures. Chargé par code/donnees/06_charger_calendrier.py depuis
-- calendrier_2012_2025.csv. jour_semaine : 1 = lundi ... 7 = dimanche (norme ISO).
CREATE TABLE IF NOT EXISTS calendrier (
    date_locale             DATE PRIMARY KEY,
    annee                   SMALLINT,
    mois                    SMALLINT,
    jour_du_mois            SMALLINT,
    jour_semaine            SMALLINT,
    semaine_iso             SMALLINT,
    saison                  TEXT,          -- 'Hiver', 'Printemps', 'Été', 'Automne'
    est_weekend             BOOLEAN,
    est_ferie               BOOLEAN,
    nom_ferie               TEXT,
    est_jour_ouvre          BOOLEAN,
    vacances_zone_a         BOOLEAN,
    vacances_zone_b         BOOLEAN,
    vacances_zone_c         BOOLEAN,
    type_vacances_a         TEXT,          -- 'Noël', 'Hiver', 'Printemps', 'Été', 'Toussaint', 'Aucune'
    type_vacances_b         TEXT,
    type_vacances_c         TEXT,
    nb_zones_vacances       SMALLINT,      -- 0 à 3
    periode_noel            BOOLEAN,       -- du 20 au 26 décembre
    fin_annee               BOOLEAN,       -- du 15 au 31 décembre
    debut_mois              BOOLEAN,
    fin_mois                BOOLEAN,
    saison_chauffage        BOOLEAN        -- octobre à mars
);

-- [Hugo] Météo horaire Météo-France, par région ; 'FR' = moyenne pondérée par la population.
-- Ce sont des mesures (météo OBSERVÉE) : Météo-France n'archive pas ses prévisions
-- (voir donnees/meteo.md). Chargée par code/donnees/05_charger_meteo.py.
CREATE TABLE IF NOT EXISTS meteo (
    heure_utc           TIMESTAMPTZ NOT NULL,
    code_region         TEXT NOT NULL REFERENCES region,
    temperature_c       REAL,
    humidite_pct        REAL,
    vent_ms             REAL,
    rayonnement_wm2     REAL,
    ensoleillement_min  REAL,
    precipitation_mm    REAL,
    PRIMARY KEY (heure_utc, code_region)
);

-- [Amine / Hugo] Événements et ruptures de série, stockés comme des PÉRIODES
-- (un confinement = 1 ligne, pas 1 300 lignes horaires). Chargée par 07_charger_tempo_evenements.py.
-- Une période couvre les heures h telles que debut_utc <= h < fin_utc.
CREATE TABLE IF NOT EXISTS evenement (
    id              SERIAL PRIMARY KEY,
    type            TEXT NOT NULL,             -- 'confinement', 'sobriete', 'greve', 'vague_froid', ...
    debut_utc       TIMESTAMPTZ NOT NULL,
    fin_utc         TIMESTAMPTZ NOT NULL,
    code_region     TEXT REFERENCES region,    -- NULL = toute la France
    description     TEXT
);
-- Colonnes ajoutées le 16/11/2026 avec le fichier evenements_periodes (sans effet si déjà là).
ALTER TABLE evenement ADD COLUMN IF NOT EXISTS categorie       TEXT;     -- sanitaire, energie, sport, ...
ALTER TABLE evenement ADD COLUMN IF NOT EXISTS intensite       SMALLINT; -- 1 faible, 2 fort, 3 très fort
ALTER TABLE evenement ADD COLUMN IF NOT EXISTS connu_la_veille BOOLEAN;  -- FAUX = imprévisible (attentats)
ALTER TABLE evenement ADD COLUMN IF NOT EXISTS verifie         BOOLEAN;

-- Couleur Tempo (EDF / RTE), UNE LIGNE PAR JOUR TEMPO. Un jour Tempo va de 6 h à 6 h
-- (heure de Paris) : la couleur du 15/01 vaut du 15/01 6 h au 16/01 6 h. Elle est annoncée
-- la veille vers 11 h, donc connue au moment d'une prévision J-1.
-- NULL = couleur inconnue (avant le 01/09/2014, voir 07_charger_tempo_evenements.py).
CREATE TABLE IF NOT EXISTS tempo_jour (
    date_tempo      DATE PRIMARY KEY,
    couleur         TEXT CHECK (couleur IN ('bleu', 'blanc', 'rouge')),
    source          TEXT
);

-- Ponts (ajouté le 06/12/2026, code/donnees/12_ajouter_ponts.py) : UNE LIGNE PAR JOUR,
-- calculée à partir de calendrier, donc toujours à jour si Amine change son calendrier.
-- Pont = jour ouvré (ni week-end ni férié) coincé entre deux jours chômés (week-end ou
-- férié), par ex. le vendredi après l'Ascension ou le lundi avant un mardi 11 novembre.
-- Les « ponts de 2 jours » (jeudi + vendredi après un mercredi férié) ne sont PAS comptés :
-- en 2024-2025, CatBoost surestime les ponts d'un jour de +2,4 GW en moyenne, mais ces
-- jours-là de seulement +0,3 GW (et ce sont surtout des jours de fin d'année).
-- Aux deux bouts (31/12/2011 et 01/01/2026, absents du calendrier) on recalcule le voisin.
DROP VIEW IF EXISTS v_ponts;
CREATE VIEW v_ponts AS
WITH j AS (
    SELECT date_locale,
           (est_weekend OR est_ferie) AS chome,
           COALESCE(lag(est_weekend OR est_ferie)  OVER w,
                    extract(isodow FROM date_locale - 1) >= 6)          AS veille_chomee,
           COALESCE(lead(est_weekend OR est_ferie) OVER w,
                    extract(isodow FROM date_locale + 1) >= 6
                    OR to_char(date_locale + 1, 'MM-DD') = '01-01')     AS lendemain_chomee
    FROM calendrier
    WINDOW w AS (ORDER BY date_locale)
)
SELECT date_locale,
       (NOT chome AND veille_chomee AND lendemain_chomee) AS est_pont,
       veille_chomee, lendemain_chomee
FROM j;

-- Table finale lue par CatBoost, LightGBM et XGBoost : une ligne par heure.
-- Rien n'y est stocké : elle est recalculée à chaque lecture, donc toujours à jour.
-- DROP puis CREATE : PostgreSQL refuse de modifier les colonnes d'une vue existante.
-- Événements : evt_<catégorie> = intensité maximale des événements de la catégorie en cours
-- à cette heure (0 = aucun), en ne gardant QUE les événements connus la veille. Les événements
-- imprévisibles (attentats) sont seulement signalés par evt_imprevisible : c'est un repère
-- pour analyser les erreurs, PAS une variable à donner au modèle (fuite d'information).
DROP VIEW IF EXISTS v_base_modele;
CREATE VIEW v_base_modele AS
SELECT
    c.heure_utc,
    c.code_region,
    COALESCE(n.conso_mw, c.conso_mw)    AS conso_mw,
    c.prevision_j1_mw,
    (c.heure_utc AT TIME ZONE 'Europe/Paris') AS heure_locale,
    k.jour_semaine, k.mois, k.saison, k.est_weekend, k.est_ferie, k.nom_ferie,
    k.est_jour_ouvre, p.est_pont, k.vacances_zone_a, k.vacances_zone_b, k.vacances_zone_c,
    k.nb_zones_vacances, k.periode_noel, k.fin_annee, k.saison_chauffage,
    m.temperature_c, m.humidite_pct, m.vent_ms, m.rayonnement_wm2,
    m.ensoleillement_min, m.precipitation_mm,
    EXISTS (SELECT 1 FROM evenement e
            WHERE c.heure_utc >= e.debut_utc AND c.heure_utc < e.fin_utc
              AND (e.code_region IS NULL OR e.code_region = c.code_region)
              AND e.type = 'confinement')  AS en_confinement,
    t.couleur                                   AS tempo_couleur,
    (t.couleur = 'bleu')::int                   AS tempo_bleu,
    (t.couleur = 'blanc')::int                  AS tempo_blanc,
    (t.couleur = 'rouge')::int                  AS tempo_rouge,
    ev.evt_sanitaire, ev.evt_energie, ev.evt_geopolitique, ev.evt_social,
    ev.evt_reglementaire, ev.evt_sport, ev.evt_meteo, ev.evt_choc_national,
    ev.evt_imprevisible
FROM conso_rte c
LEFT JOIN conso_nettoyee n USING (heure_utc, code_region)
LEFT JOIN calendrier     k ON k.date_locale = (c.heure_utc AT TIME ZONE 'Europe/Paris')::date
LEFT JOIN v_ponts        p ON p.date_locale = k.date_locale
LEFT JOIN meteo          m ON m.heure_utc = c.heure_utc
                          AND m.code_region = c.code_region
LEFT JOIN tempo_jour     t ON t.date_tempo =
                              ((c.heure_utc AT TIME ZONE 'Europe/Paris') - INTERVAL '6 hours')::date
CROSS JOIN LATERAL (
    SELECT
        COALESCE(max(e.intensite) FILTER (WHERE e.connu_la_veille AND e.categorie = 'sanitaire'), 0)     AS evt_sanitaire,
        COALESCE(max(e.intensite) FILTER (WHERE e.connu_la_veille AND e.categorie = 'energie'), 0)       AS evt_energie,
        COALESCE(max(e.intensite) FILTER (WHERE e.connu_la_veille AND e.categorie = 'geopolitique'), 0)  AS evt_geopolitique,
        COALESCE(max(e.intensite) FILTER (WHERE e.connu_la_veille AND e.categorie = 'social'), 0)        AS evt_social,
        COALESCE(max(e.intensite) FILTER (WHERE e.connu_la_veille AND e.categorie = 'reglementaire'), 0) AS evt_reglementaire,
        COALESCE(max(e.intensite) FILTER (WHERE e.connu_la_veille AND e.categorie = 'sport'), 0)         AS evt_sport,
        COALESCE(max(e.intensite) FILTER (WHERE e.connu_la_veille AND e.categorie = 'meteo'), 0)         AS evt_meteo,
        COALESCE(max(e.intensite) FILTER (WHERE e.connu_la_veille AND e.categorie = 'choc_national'), 0) AS evt_choc_national,
        COALESCE(bool_or(NOT e.connu_la_veille), FALSE)::int                                            AS evt_imprevisible
    FROM evenement e
    WHERE c.heure_utc >= e.debut_utc AND c.heure_utc < e.fin_utc
      AND (e.code_region IS NULL OR e.code_region = c.code_region)
) ev;


-- Vue pour le dashboard : la conso de la France ET des 12 régions, même format.
-- 'FR' vient de conso_rte (2012-2025), les régions de conso_region (2013-2025).
DROP VIEW IF EXISTS v_conso_zones;
CREATE VIEW v_conso_zones AS
SELECT c.heure_utc, c.code_region, r.nom, c.conso_mw,
       (c.heure_utc AT TIME ZONE 'Europe/Paris') AS heure_locale
FROM conso_rte c JOIN region r USING (code_region)
WHERE c.code_region = 'FR'
UNION ALL
SELECT c.heure_utc, c.code_region, r.nom, c.conso_mw,
       (c.heure_utc AT TIME ZONE 'Europe/Paris') AS heure_locale
FROM conso_region c JOIN region r USING (code_region);
