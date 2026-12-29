# Journal de bord : maxou

## 2026-11-07 : préparation de la mise à jour de la base (calendrier d'Amine, météo v2 de Hugo)

- **Objectif** : charger dans Neon le calendrier 2012-2025 d'Amine et la météo 2012-2025 de Hugo.
- **Ce qui a été fait** : branche locale `maj-base-calendrier-meteo` (depuis main 51e3182). Nouveaux fichiers `code/donnees/05_charger_meteo.py` et `code/donnees/06_charger_calendrier.py`, et `donnees/schema_power.sql` mis à jour : calendrier à une ligne par jour (clé `date_locale`), table `meteo` à la place de `meteo_prevue`, vue `v_base_modele` qui joint les deux. Météo v2 copiée dans `donnees/base/meteo_hugo_v2/` (ignoré par git). Contrôles en lecture seule, sans écrire dans Neon.
- **Résultat** : Partiel. Les fichiers sont prêts et contrôlés, mais le chargement dans Neon n'est pas encore fait. Un premier lancement de 06 dans Spyder n'a rien écrit (aucune connexion ouverte côté Neon, `calendrier` toujours vide). Le lancement par Claude a été refusé par sa sécurité (écriture sur une base partagée).
- **Chiffres** : calendrier 5 114 jours (2012-01-01 → 2025-12-31), 154 jours fériés, 0 doublon, 0 jour manquant, 2 jours avec un type de vacances vide. Météo v2 : 1 599 624 lignes, 13 zones, du 2011-12-20 au 2026-01-01 23:00 UTC, 0 doublon ; France 122 736 heures sur 122 736 de la base, 0 valeur vide. Neon avant chargement : `calendrier` 0 ligne, `meteo` 61 680 lignes (ancienne version 2018-2026), `conso_rte` 122 736 lignes.
- **Suite** : lancer 06 puis 05 depuis un terminal (pas Spyder), puis vérifier Neon. Signaler à Amine les 2 jours au type de vacances vide.

## 2026-11-07 : diagnostic des plantages de Spyder

- **Objectif** : comprendre pourquoi la console et le noyau de Spyder plantent souvent.
- **Ce qui a été fait** : lecture des versions installées, de la configuration de Spyder et des journaux Windows. Aucune modification.
- **Résultat** : Partiel. Première hypothèse fausse : le noyau spyder-kernels 3.2.0a1 (préversion) a été installé exprès par la mise à jour officielle de Spyder 6.1.7 le 29/09 ; revenir à 3.1.x est refusé par conda (incompatible avec ipykernel 7.2). Rien n'a été changé. Piste la plus probable : gels de python.exe pendant des calculs longs avec les graphiques en fenêtres séparées (backend Qt) et peu de mémoire libre.
- **Chiffres** : 2 gels de python.exe dans le journal Windows (05/11 à 09:37, 06/11 à 15:17), 1 alerte de consommation mémoire anormale (02/11), 2,5 Go de RAM libres sur 16 Go, 2 consoles Spyder ouvertes.
- **Suite** : passer les graphiques en « En ligne », une seule console, lancer les scripts longs et ceux qui écrivent dans Neon depuis un terminal ; noter l'heure si un plantage se reproduit.

## 2026-11-07 : chargement du calendrier et de la météo v2 dans Neon

- **Objectif** : mettre la base Neon à jour avec le calendrier d'Amine et la météo 2012-2025 de Hugo.
- **Ce qui a été fait** : 06_charger_calendrier.py lancé par maxou (Spyder). 05_charger_meteo.py lancé une première fois avec le bouton Run de Spyder, sans `--fichier` : échec `FileNotFoundError` (fichier absent de l'emplacement par défaut), rien écrit. La météo v2 a été copiée à l'emplacement par défaut `donnees/base/meteo_observee_horaire.parquet`, puis 05 relancé. Vérification de Neon en lecture seule.
- **Résultat** : Marche. Les trois sources sont dans la vue `v_base_modele`, sans heure manquante.
- **Chiffres** : `calendrier` 5 114 jours (2012-01-01 → 2025-12-31), 154 fériés. `meteo` 123 048 heures France (2011-12-20 → 2026-01-01 23:00 UTC), 0 température vide. `v_base_modele` : 122 736 heures, 122 722 avec conso, 122 736 avec calendrier, 122 736 avec température et rayonnement. Contrôle du 27/10/2024 (passage à l'heure d'hiver) : 25 heures, toutes avec calendrier. Taille de la base : 121 Mo sur 500. `conso_nettoyee` et `evenement` vides.
- **Suite** : nettoyage et encodage par Yassine (message préparé). Commit des scripts 05/06, du schéma et du journal quand maxou le décide.

## 2026-11-09 : accès Neon pour Yassine

- **Objectif** : donner à Yassine un accès direct à la base Neon pour le nettoyage.
- **Ce qui a été fait** : création d'un rôle PostgreSQL `yassine` sur la branche `production` du projet Neon POWER (base `neondb`), avec les droits admin (membre de `neon_superuser`), à la demande de maxou. Connexion testée avec ce rôle. Les identifiants sont dans un fichier local hors Git, transmis à Yassine en privé.
- **Résultat** : Marche. Le rôle se connecte, lit `conso_rte` et a les droits d'écriture.
- **Chiffres** : `conso_rte` 122 736 lignes lues avec le rôle `yassine`.
- **Suite** : Yassine peut aussi supprimer des tables. En cas de besoin, retirer l'accès en supprimant le rôle ou en changeant son mot de passe dans la console Neon.


## 2026-12-04 : météo prévue TIGGE, part de maxou (lancement)

- **Objectif** : télécharger ma part de la météo prévue la veille (ECMWF TIGGE) demandée par Hugo : runs du 01/08/2023 au 30/04/2024.
- **Ce qui a été fait** : git pull de main, clé ECDS dans `~\.cdsapirc`, `.venv` (Python 3.12 de Spyder) avec pandas, pyarrow, numpy, ecmwf-datastores-client 0.6.0, cfgrib 0.9.15.1, eccodes 2.50.1, xarray. `maxou_get_forecast.py` lancé en tâche de fond (lanceur `donnees/brut/tigge/lancer_maxou.ps1`, log `donnees/brut/tigge/maxou_log.txt`, veille bloquée pendant l'exécution).
- **Résultat** : En cours. Requête 1 (2023-08 → 2023-12) acceptée par le serveur à 11:18, pas d'erreur 403. Sous Windows, cfgrib/eccodes marchent avec la roue pip `eccodes` (vérifié sur un GRIB d'exemple). Premier log en UTF-16 à cause de `*>>` de PowerShell 5.1 : relancé avec redirection `cmd.exe`, la requête en file a été reprise.
- **Chiffres** : 9 mois, 2 requêtes, environ 30 h estimées par le script.
- **Suite** : à la fin, vérifier `etat_maxou.txt` et le parquet horaire, puis pousser `donnees/meteo_prevue_tigge`.

## 2026-12-06 : météo prévue TIGGE, attente de la file ECMWF

- **Objectif** : suivre la requête 1 (runs 2023-08 → 2023-12) de ma part TIGGE.
- **Ce qui a été fait** : script relancé après les arrêts du PC (04/12 13:46, 05/12 00:42), désormais sans fenêtre via `donnees/brut/tigge/lancer_maxou.pyw` (pythonw). Statut de la requête lu sur l'API ECDS.
- **Résultat** : Partiel. La requête reprise à chaque relance (pas renvoyée), toujours `accepted` 2,1 jours après l'envoi. Cause côté serveur : TIGGE limite à 30 requêtes traitées en même temps, 721 en file au 06/12 vers 13 h.
- **Chiffres** : 0/9 mois reçus ; attente de 2,1 jours pour la requête 1, au-delà des 7-24 h prévus.
- **Suite** : laisser tourner, ne pas renvoyer (on perdrait la place dans la file). Prévenir Hugo que l'estimation de 1 à 2 jours ne tient pas.

## 2026-12-08 : météo prévue TIGGE, part de maxou terminée et poussée

- **Objectif** : finir ma part TIGGE (runs 01/08/2023 → 30/04/2024) et la pousser pour la fusion de Hugo.
- **Ce qui a été fait** : script relancé le 08/12 à 17:48 (arrêté depuis le 06/12 23:34, PC éteint). La requête 2 était déjà prête sur le serveur : téléchargée, extraite, passage à l'heure. Commit `Météo prévue TIGGE : part de maxou` (`donnees/meteo_prevue_tigge` seulement), `git pull --rebase --autostash`, push sur main.
- **Résultat** : Marche. 9/9 mois, tous les runs présents (274 jours). `maxou_meteo_prevue_horaire.parquet` : 85 488 lignes (6 576 heures × 12 régions + FR), du 02/08/2023 au 01/05/2024.
- **Chiffres** : requête 1 (2023-08 → 12) : 28,3 Mo, 2,3 jours d'attente ; requête 2 (2024-01 → 04) : 22,4 Mo, prête après environ 7 h de file (récupérée 2 jours après l'envoi, PC éteint). Couverture FR 99,9 à 100 % ; 5 heures sans température, le 01/05/2024 en fin de période (bord de l'interpolation, comblé à la fusion avec mai). Aucune valeur impossible. Écart prévue − mesurée en France (erreur moyenne | biais) : température 0,75 | −0,60 °C, humidité 3,16 | +0,73 %, vent 0,43 | −0,07 m/s, rayonnement 15,24 | +8,86 W/m², ensoleillement 6,04 | +4,21 min, pluie 0,08 | +0,02 mm.
- **Suite** : Hugo lance la fusion quand les 5 parts sont poussées (celles de Hugo et Momo le sont déjà).
## 2026-12-09 : mise en commun du travail CatBoost sur le dépôt

- **Objectif** : rendre tout le travail CatBoost disponible au groupe (il n'y avait encore aucun script CatBoost sur main).
- **Ce qui a été fait** : ajout de `code/modeles/` (commun.py et catboost_v0 à v6b), des résultats légers (`code/modeles/resultats/`, CSV et JSON seulement) et de `code/graphiques/` (scripts g01 à g14, comparaison commune, EDA, et leurs figures). Exclus : modèles `.cbm`, prédictions `.parquet`, `catboost_info/` (ajouté au `.gitignore`), `__pycache__`. Les chemins des scripts sont relatifs à la racine du dépôt (`.env` et `donnees/base/` restent hors Git). Scripts poussés tels quels, sans modification.
- **Résultat** : Marche. 110 fichiers (13 scripts de modèles, 18 scripts de graphiques, 34 figures, 45 fichiers de résultats), environ 11 Mo.
- **Chiffres** : aucun nouveau calcul. Rappel des derniers scores : CatBoost avec est_pont, validation sur 3 ans (2022-2024) dans `resultats/v6_ponts_validation_3ans/resume.csv`.
- **Suite** : les scripts v2 à v5 calculent encore un score sur 2025, à retirer avant le test final de janvier. Les scripts de base 05, 06, 07, 12 et `schema_power.sql` ne sont pas dans ce commit.

## 2026-12-09 : 2025 cachée jusqu'au test final

- **Objectif** : ne plus regarder 2025 pendant les réglages, pour garder un test final honnête.
- **Ce qui a été fait** : `TEST_FINAL = False` dans `code/modeles/commun.py`. `charger_base` coupe la base au 31/12/2024 et `decouper` ne renvoie plus de partie « test ». Les scripts qui ne servent qu'à noter 2025 (v0, v1, v2, g05, g07, g09, g11) s'arrêtent avec un message ; v3, v4, v5 sautent 2025 ; g01 à g04 gardent 2025 pour la description des données (`voir_2025=True`).
- **Résultat** : Marche. Aucun score 2025 n'est recalculé tant que le drapeau vaut False.
- **Suite** : passer `TEST_FINAL = True` UNE seule fois en janvier pour le test final. LightGBM et XGBoost ne sont pas couverts par ce drapeau.

## 2026-12-14 : CatBoost noté avec la météo prévue TIGGE (v7)

- **Objectif** : mesurer ce que coûte le passage de la météo mesurée à la météo prévue la veille (ECMWF TIGGE).
- **Ce qui a été fait** : fusion des 5 parts TIGGE refaite (`hugo_get_forecast.py --fusion`), car le fichier fusionné du dépôt s'arrête au 12/11/2024. `code/modeles/catboost_v7_meteo_prevue_3ans.py` : 36 variables avec est_pont, apprentissage sur météo mesurée, 3 graines, plis 2022, 2023, 2024. Trois essais : A mesurée, B prévue TIGGE, C prévue corrigée du biais (biais mois × heure estimé sur les années passées). Figures `g15` et `g16`.
- **Résultat** : Partiel. Sur 2024 seule, CatBoost avec météo prévue bat RTE J-1 ; sur la moyenne des 3 ans, non.
- **Chiffres** : MAPE 2022 / 2023 / 2024 (moyenne) : A mesurée 2,59 / 2,42 / 1,47 (2,16 %) ; B TIGGE 3,23 / 3,19 / 1,84 (2,75 %) ; RTE J-1 1,98 / 2,73 / 2,86 (2,52 %). C corrigée : 2023 2,47 %, 2024 1,66 %. Biais TIGGE en température : −0,62 °C (trop froid), stable selon les années.
- **Problème** : 2022 et 2023 sont mal prévues (rupture de la sobriété énergétique, biais d'environ +1,4 GW). Le fichier TIGGE fusionné (9 Mo, parquet) n'est pas dans Git : le refaire avec `hugo_get_forecast.py --fusion` et le placer dans `donnees/meteo_prevue_tigge/meteo_prevue_tigge_horaire.parquet`.
- **Suite** : décision du groupe (15/12) : validation sur 2024 seule, comme le LightGBM. La limite sur 3 ans sera écrite dans le rapport.

## 2026-12-15 : mise à jour du dépôt

- **Ce qui a été fait** : ajout de v7 et de ses résultats légers (CSV), de g15, des scripts de base 05 (France + 12 régions par défaut), 06, 07, 08a, 08b, 12, de `schema_power.sql` à jour, de `catboost` dans `code/requirements.txt`, et des scripts modifiés le 09/12 (2025 cachée). Toujours sans `.cbm` ni `.parquet`.

## 2026-12-28 : CatBoost v8, selon les consignes communes du 25/12

- **Objectif** : noter CatBoost exactement comme LightGBM (`journal/consignes_comparaison_equipe.md`, `protocole_commun.md`).
- **Ce qui a été fait** : `code/modeles/catboost_v8_consignes_communes.py` importe la préparation de `train_lightgbm.py` (33 variables, TIGGE + Open-Meteo, entraînement ≤ 2023) ; `saison` et `nom_ferie` en `cat_features`. Réglage par validation emboîtée (§ 6), 6 réglages : `depth` 6, `l2_leaf_reg` 3, pas 0,05, retenu avec 3 graines (`catboost_v8_reglage.py`). LightGBM relancé de la même façon (`comparaison_v8_catboost_lightgbm.py`). 2025 non lue.
- **Résultat** : Marche. Sur 2024, CatBoost et LightGBM sont à égalité. Sur la moyenne des 3 ans, aucun ne bat RTE en MAE.
- **Chiffres** : 2024, 8 783 h, arrêt anticipé sur 2024 (§ 2) : CatBoost MAE 795 MW, RMSE 1 039, MAPE 1,58 % ; LightGBM 786 / 1 022 / 1,57 % ; RTE 1 428 / 1 766 / 2,86 %. Écart +10 MW, IC 95 % [−36 ; +57], Diebold-Mariano p = 0,68. Moyenne des deux modèles : 753 MW, 1,50 % (p = 0,008 contre LightGBM). Validation emboîtée, MAE 2022 / 2023 / 2024 / moyenne : CatBoost 1 636 / 1 401 / 816 / 1 285 ; LightGBM 1 935 / 1 109 / 797 / 1 280 ; RTE 1 025 / 1 366 / 1 428 / 1 273.
- **Fichiers** : prédictions au format commun dans `resultats/comparaison/catboost_predictions_2024.parquet` (graine 42) ; tableaux dans `code/modeles/resultats/v8_consignes/`.
- **Points à trancher ensemble** : le § 2 (arrêt anticipé sur 2024, puis note sur 2024) contredit le § 6 ; le texte dit erreur = réel − prévision alors que `scores()` calcule l'inverse ; MAE dans les consignes, RMSE dans le protocole v2 ; `pont` et `est_pont` sont identiques.
- **Suite** : ajouter le fichier XGBoost au même format, et récupérer TIGGE 2025 avant le test final.

## 2026-12-29 : journal détaillé ajouté pour le rapport

- **Ce qui a été fait** : ajout de `rapport/journal-essais-et-problemes.md`, le journal détaillé de la base de données et de CatBoost depuis fin octobre (essais, chiffres, problèmes, solutions), pour écrire le rapport. Ajout des paquets nécessaires dans `code/requirements.txt`.
- **À savoir** : les essais v0 à v5 y donnent des scores 2025 et souvent la météo mesurée. Pour les résultats du rapport, prendre v8.
