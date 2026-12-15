# Journal de bord : Hugo

## 2026-10-30 : script météo Météo-France

- **Objectif** : récupérer une météo horaire par région et pour la France, alignée sur la base RTE (UTC, pas horaire).
- **Ce qui a été fait** : écriture de `code/donnees/04_meteo_meteofrance.py`, avec une station par région (`donnees/stations_meteo.csv`) et une moyenne France pondérée par la population. Nettoyage : codes douteux, valeurs hors bornes, pics de température, doublons, trous de 3 h au plus bouchés.
- **Résultat** : Marche. 36 fichiers téléchargés, les 12 stations trouvées.
- **Chiffres** : période 2018-12-20 → 2026-01-01 (61 680 h), aucune heure sans température pour la France, rayonnement moyen à midi en juin de 691 W/m².
- **Suite** : nébulosité inutilisable (voir l'entrée suivante).

## 2026-10-30 : nébulosité et stations de secours

- **Objectif** : comprendre une nébulosité France moyenne de 95 % et des trous de rayonnement.
- **Ce qui a été fait** : lecture des fichiers bruts. Les stations automatiques ne notent la nébulosité que par temps nuageux (6, 7 ou 8 octas), et laissent la case vide par ciel clair. Ajout d'une station de secours par région.
- **Résultat** : Partiel. Nébulosité retirée. Lille : Valenciennes en secours, le rayonnement passe de 100 % vide à 56 h vides. Normandie : aucune station du 76 ne mesure le rayonnement avant 2022, le secours Le Havre a été retiré.
- **Chiffres** : Lille 61 680 h vides → 56 h vides.
- **Suite** : ajouter éventuellement une station du Calvados en secours pour la Normandie.

## 2026-10-30 : bug pandas 3 sur la station de secours

- **Objectif** : lancer le script sur le Mac.
- **Ce qui a été fait** : le script plantait (`'float' object has no attribute 'zfill'`) : avec pandas 3, une case vide est lue comme NaN. Correction avec `pd.notna`.
- **Résultat** : Marche après correction.
- **Chiffres** : aucun.
- **Suite** : ne plus pousser le code sans l'avoir lancé.

## 2026-11-02 : météo étendue à 2012

- **Objectif** : aligner la météo sur la base, passée à 2012-2025.
- **Ce qui a été fait** : début par défaut du script changé en 2011-12-20, `donnees/meteo.md` mis à jour.
- **Résultat** : à vérifier, le traitement sur 2012-2025 n'a pas encore été lancé.
- **Chiffres** : aucun.
- **Suite** : lancer le script et vérifier `etat_meteo.txt` avant de pousser.

## 2026-11-04 : présentation

- **Objectif** : finaliser la présentation du groupe.
- **Ce qui a été fait** : affichage progressif sur toutes les slides, slides XGBoost d'Amine remises au style commun, slides LightGBM et base de données allégées, nouvelles slides d'encodage, frise retirée de la comparaison, point 5 ajouté au sommaire.
- **Résultat** : Marche. `Présentation/POWER_presentation_complete.pdf`, 48 pages.
- **Chiffres** : aucun.
- **Suite** : sans les `.tex` d'origine, les étapes sont faites en masquant le PDF ; repartir des sources pour les modifications lourdes.

## 2026-11-09 : feature événements exceptionnels

- **Objectif** : marquer les événements qui font sortir la conso de la normale (crises, grèves, compétitions, météo extrême), sous une forme facile à encoder.
- **Ce qui a été fait** : liste de 73 événements 2012-2025 dans `donnees/evenements.csv` (une ligne par période, heure de Paris, intensité 1 à 3, colonnes `connu_la_veille` et `verifie`), et script `code/donnees/07_evenements.py` qui produit `donnees/base/evenements_horaire.parquet` et `.csv` (une colonne `evt_<categorie>` par catégorie, entiers 0 à 3) et `evenements_periodes.parquet` au format de la table `evenement` du schéma.
- **Résultat** : Marche. 8 catégories : sanitaire, energie, geopolitique, social, reglementaire, sport, meteo, choc_national.
- **Chiffres** : 122 736 heures ; 14 événements à vérifier (surtout les dates des canicules) ; 148 h marquées imprévisibles (attentats, à exclure des variables de prédiction).
- **Suite** : vérifier les dates des canicules sur Météo-France ; mesurer l'apport de chaque catégorie par ablation.

## 2026-11-09 : vérification des dates des événements

- **Objectif** : sourcer les 14 événements marqués « à vérifier » et retirer ceux qu'on ne peut pas confirmer.
- **Ce qui a été fait** : recherche dans les bilans climatiques Météo-France (étés 2015, 2019, 2022, 2023, 2025, année 2017), Santé publique France (2018), Enedis (tempête Ciarán), RTE (bilan électrique 2024) et INSEE (confinement 2020).
- **Résultat** : Marche. 13 événements confirmés, avec dates corrigées de 1 à 2 jours pour certaines canicules. Froid de février 2021 retiré : pas une vague de froid nationale, dates discordantes selon les sources. Ajout de la 2e vague de chaleur de 2015 (15-22 juillet).
- **Chiffres** : 73 événements, 0 à vérifier. Confinement 1 : conso environ 14 % sous la normale (RTE). Conso 2024 environ 6 % sous la moyenne 2014-2019 (RTE).
- **Suite** : slides de présentation de la feature ; ablation par catégorie.

## 2026-11-09 : feature jours Tempo

- **Objectif** : ajouter la couleur Tempo du jour (bleu, blanc, rouge) comme indicateur, et savoir si elle varie selon la région.
- **Ce qui a été fait** : script `code/donnees/08_tempo.py`. Il télécharge le calendrier Tempo de RTE éCO2mix par saison (secours : jourtempo.fr, depuis 2014), puis écrit `donnees/base/tempo_jours.parquet/.csv` et `tempo_horaire.parquet/.csv` (colonnes `tempo_bleu`, `tempo_blanc`, `tempo_rouge` en 0/1, jour Tempo de 6 h à 6 h, heure de Paris convertie en UTC) et `etat_tempo.txt`. Testé seulement sur des données fictives : le réseau était bloqué depuis la session Claude.
- **Résultat** : Partiel. Tempo est national (une couleur pour toute la France) : pas de colonne région. Téléchargement réel pas encore lancé.
- **Chiffres** : aucun pour l'instant (attendu par saison : 22 rouges, 43 blancs).
- **Suite** : lancer le script, vérifier `etat_tempo.txt`. La couleur est choisie par RTE d'après sa prévision de conso : à tester par ablation, et seulement pour prévoir J+1.

## 2026-11-09 : PDF séparé événements et Tempo

- **Objectif** : présenter les deux nouveaux indicateurs sans toucher à la présentation existante.
- **Ce qui a été fait** : `Présentation/POWER_features_evenements_tempo.pdf` (titre + slides, même DA, affichage progressif) : méthode événements, catégories, frise 2012-2025, principe Tempo. Slides événements retirées de `POWER_presentation_complete.pdf`, remise à la version du dépôt.
- **Résultat** : Marche. 17 pages avec les étapes, puis slide « Tempo : comment on l'a construit » retirée à la demande : 13 pages, 4 slides + titre.
- **Chiffres** : aucun.
- **Suite** : ajouter un calendrier Tempo réel une fois le script lancé.

## 2026-11-17 : Tempo, faux jours bleus avant septembre 2014

- **Objectif** : comprendre pourquoi les jours Tempo 2012-2014 n'avaient que du bleu.
- **Ce qui a été fait** : lecture des fichiers RTE éCO2mix des saisons 2011-2012 à 2013-2014 : 100 % BLEU. Avant le 1er septembre 2014, c'est EDF qui choisissait les couleurs, RTE n'a pas cet historique (délibération CRE du 30/10/2014, citée dans le fichier). Recherche d'une autre source ouverte : aucune avant 2014. Script `08_tempo.py` corrigé : une saison sans jour blanc ni rouge est rejetée, ses heures ont les trois colonnes à 0 (couleur inconnue). Relancé avec `--sans-telechargement`.
- **Résultat** : Marche. Tempo connu du 2014-09-01 6 h (heure de Paris) au 2025-12-31.
- **Chiffres** : 23 380 heures inconnues (2012-01-01 -> 2014-09-01 03:00 UTC) ; 12 saisons à 300/43/22 environ, sauf 2019-2020 : 47 blancs, 18 rouges.
- **Suite** : pour l'apprentissage, soit garder les 0/0/0 (le modèle à arbres les traite comme « inconnu »), soit n'utiliser Tempo que sur les modèles entraînés à partir de septembre 2014. À comparer.

## 2026-11-17 : Tempo retiré des variables

- **Objectif** : décider si on garde les jours Tempo comme variable.
- **Ce qui a été fait** : comparaison du modèle retenu sans Tempo, avec Tempo décalé de 48 h (respecte la règle de prévision) et avec Tempo du jour (triche, pour comparer). Slide dans `Présentation/POWER_tempo_meteo.pdf` (page 1).
- **Résultat** : Ne marche pas (gain négligeable). Tempo retiré : historique absent avant septembre 2014, couleur choisie par RTE surtout d'après la température (déjà dans le modèle), annoncée seulement la veille donc peu d'effet sur la conso.
- **Chiffres** : sans Tempo MAPE 1,87 %, MAE 952 MW ; Tempo décalé 48 h 1,85 %, 938 MW, part de Tempo dans les décisions 0,0 % ; Tempo du jour 1,82 %, 922 MW, part 0,7 %.
- **Suite** : script `08_tempo.py` et fichiers gardés, non utilisés par le modèle.

## 2026-11-17 : Tempo mis à la poubelle

- **Objectif** : sortir du projet ce qui ne sert plus.
- **Ce qui a été fait** : `code/donnees/08_tempo.py` déplacé dans `poubelle/`, fichiers `tempo_*` et `etat_tempo.txt` de `donnees/base/` et téléchargements de `donnees/brut/tempo/` déplacés dans `poubelle/donnees/` (ajouté au `.gitignore`).
- **Résultat** : Marche.
- **Chiffres** : aucun.
- **Suite** : supprimer `poubelle/` si personne n'en a besoin d'ici la fin du projet.

## 2026-11-17 : météo prévue pour la validation et le test

- **Objectif** : évaluer le modèle avec la météo qu'on aurait vraiment eue (la prévision de la veille), pas la météo mesurée.
- **Ce qui a été fait** : recherche d'archives de prévisions. Météo-France ne publie pas les siennes ; archive gratuite des prévisions J-1 seulement depuis 2024 (Open-Meteo, API des runs précédents) ; avant, archive ECMWF TIGGE réservée à la recherche et très lourde. Décision : train 2012-2023 sur la météo mesurée, validation 2024 et test 2025 sur la météo prévue la veille. Script `code/donnees/10_meteo_prevue.py` (12 stations, mêmes colonnes et même moyenne France que la météo mesurée), testé sur une réponse fictive (réseau bloqué depuis la session Claude). Slide dans `Présentation/POWER_tempo_meteo.pdf` (page 2).
- **Résultat** : Partiel. Script prêt, pas encore lancé sur les vraies données.
- **Chiffres** : aucun pour l'instant (`etat_meteo_prevue.txt` donnera la couverture et l'erreur de la prévision météo).
- **Suite** : lancer le script, vérifier la couverture 2024-2025, puis brancher la météo prévue sur valid et test dans `09_xgboost.py`.

## 2026-11-24 : météo prévue la veille sur 2014-2025 (ECMWF, archive TIGGE)

- **Objectif** : avoir la vraie prévision météo de la veille sur toute la période d'entraînement, pas seulement 2024-2025.
- **Ce qui a été fait** : audit des sources. NCAR (ECMWF HRES 2016+) écarté : seulement les échéances 6 et 12 h, rien à 24-48 h. Météo-France : pas d'archive au-delà de 14 jours. Archive officielle ECMWF : payante, sauf exonération recherche non garantie. Retenu : TIGGE sur le portail ECDS (gratuit recherche/enseignement), prévision haute résolution ECMWF puis contrôle après le 12/11/2024, run 00 h UTC de J-1, échéances 24-48 h, zone France uniquement. Compte ECMWF créé, licences acceptées. Test de l'interpolation 6 h -> 1 h sur la météo observée 2024-2025 (France) : température linéaire MAE 0,50 °C, linéaire + profil journalier moyen 0,23 °C (moyenne journalière 0,07 °C) ; rayonnement réparti à plat 109 W/m², selon la hauteur du soleil 21 W/m² (moyenne de jour 264). Script `code/donnees/11_meteo_tigge.py` écrit, traitement testé sur données fictives.
- **Résultat** : Partiel. Script prêt, téléchargement pas encore lancé.
- **Chiffres** : volume estimé moins de 1 Go pour 2014-2025 ; durée inconnue avant le test d'un mois.
- **Suite** : lancer `--test`, puis tout ; appliquer la même interpolation 6 h -> 1 h à la météo Open-Meteo pour garder un traitement identique.

## 2026-11-24 : test TIGGE sur janvier 2023 et script complet avec reprise

- **Objectif** : vérifier que TIGGE donne bien la prévision de la veille, et préparer un téléchargement de 2014-2025 qui survive aux arrêts du Mac.
- **Ce qui a été fait** : premier essai refusé (licence TIGGE pas encore acceptée côté API : erreur 403 « required licences not accepted »), puis test réussi sur janvier 2023. Script `code/donnees/11_meteo_tigge.py` réécrit : 146 lots (un par mois, novembre 2024 coupé en deux au passage haute résolution -> contrôle), 4 requêtes en parallèle, reprise automatique (requêtes en cours gardées dans `donnees/brut/tigge/requetes.json`, mois finis repérés par leur parquet dans `donnees/brut/tigge/points/`), puis automatiquement passage à l'heure, nettoyage, moyenne France et fichiers finaux. Testé sur le vrai fichier de janvier 2023 et sur une reprise simulée après arrêt.
- **Résultat** : Marche sur le test.
- **Chiffres** : janvier 2023 : 5,7 Mo, environ 42 min (surtout de l'attente côté serveur), 31 jours, 7 variables, 61 x 39 points. Écart prévue J-1 / mesurée sur la France en janvier 2023 : température 0,68 °C, humidité 2,8 %, vent 0,42 m/s, rayonnement 9 W/m². Estimation du total : environ 100 h une requête à la fois, environ 25 h avec 4 en parallèle.
- **Suite** : lancer `caffeinate -dis python code/donnees/11_meteo_tigge.py` et le relancer après chaque arrêt ; puis brancher `meteo_prevue_tigge_horaire.parquet` dans le modèle à la place de la météo mesurée.

## 2026-11-26 : audit du téléchargement TIGGE

- **Objectif** : vérifier que `meteo_prevue_tigge_horaire.parquet` est prêt à l'emploi.
- **Ce qui a été fait** : lecture de `etat_meteo_tigge.txt`, des parquets par mois et de l'historique des requêtes sur le portail ECDS.
- **Résultat** : Ne marche pas. 4 mois sur 146 seulement (2022-06, 2022-08, 2023-01, 2024-05), 2,8 % des heures. Cause : le script envoyait 4 requêtes en parallèle ; le serveur refuse au-delà d'une requête en attente (« Maximum number queued requests for this dataset has been reached ») et le script a compté ces refus comme des échecs puis abandonné les mois. 575 requêtes refusées en tout. Les requêtes acceptées ont mis 7 h, 17 h et 24 h (le test du 24/11 : 42 min). Script corrigé : une requête à la fois, un refus pour file pleine n'est plus compté comme un échec.
- **Chiffres** : sur les 4 mois reçus, aucune valeur manquante ni impossible ; forme horaire de la température corrélée à 0,99 avec la mesure ; pas de saut au changement de run à 00 h ; rayonnement nul la nuit ; écart température prévue / mesurée 0,7 à 0,9 °C avec un biais froid de -0,6 à -0,9 °C.
- **Suite** : à ce rythme (une requête à la fois, plusieurs heures chacune), 2014-2025 est irréalisable avant la fin du projet : choisir entre une période réduite, des requêtes plus grosses ou revenir à « mesurée pour l'entraînement, prévue (Open-Meteo 2024-2025) pour la validation et le test ».

## 2026-11-26 : météo prévue limitée à la validation 2022-2024

- **Objectif** : passer à 3 années de validation (2022-2024) notées avec la météo prévue la veille, l'entraînement restant sur la météo mesurée (2012-2021).
- **Ce qui a été fait** : `code/donnees/11_meteo_tigge.py` réécrit. Période par défaut du 01/01/2022 au 31/12/2024 (38 requêtes, dont décembre 2021 pour la prévision du 1er janvier, et novembre 2024 coupé en deux au passage haute résolution -> contrôle). Une requête à la fois ; refus « file pleine » non compté comme un échec ; reprise de la requête en cours après un arrêt ; journal dans le Terminal (mois en cours, temps d'attente, pourcentage, temps restant estimé). Passage à l'heure : température, humidité et vent avec le profil journalier de la station ; rayonnement et ensoleillement selon la hauteur du soleil ; pluie selon son profil horaire moyen. Tous les profils sont appris sur la météo mesurée 2012-2021 seulement. Rayonnement net -> global avec un albédo fixe de 0,15, plutôt qu'un facteur appris sur les années de validation. Nettoyage dans la foulée. Testé avec un faux serveur et sur les 4 vrais mois déjà reçus.
- **Résultat** : Marche sur le test (4 mois réutilisés, 34 restent à télécharger).
- **Chiffres** : sur les 4 mois : forme horaire du rayonnement corrélée à 1,00 avec la mesure, ensoleillement 0,95, pluie 0,61 ; écart température 0,7-0,9 °C. Durée estimée : environ 10 jours au rythme constaté (7,5 h par mois), entre 1 et 13 jours selon la charge du serveur.
- **Suite** : lancer et relancer `caffeinate -dis python code/donnees/11_meteo_tigge.py` jusqu'au bout, puis auditer `etat_meteo_tigge.txt`.

## 2026-11-30 : TIGGE, plusieurs mois par requête

- **Objectif** : accélérer le téléchargement de la météo prévue 2022-2024.
- **Ce qui a été fait** : constat sur 10 h de téléchargement : décembre 2021 (1 jour) en 4 min, janvier 2022 en 9,7 h, presque tout en file d'attente côté serveur. Coupures réseau du Mac encaissées par la librairie. Estimation du temps restant faussée par le petit lot de décembre 2021. Script modifié : jusqu'à 6 mois consécutifs de la même année par requête (le serveur croise année x mois x jour), découpage du fichier reçu en un parquet par mois, requête refusée pour taille coupée en deux automatiquement, requête en cours d'un lancement précédent reprise (ancien format compris), estimation du temps restant sur la médiane des vraies durées sans compter les petits lots. Testé avec un faux serveur et sur un fichier réel de deux mois concaténés.
- **Résultat** : Marche sur le test. Pas encore vérifié que le vrai serveur accepte 6 mois par requête.
- **Chiffres** : 33 mois restants -> 10 requêtes au lieu de 33. Si l'attente reste d'environ 10 h par requête : environ 4 jours au lieu de 14.
- **Suite** : arrêter l'ancien processus, relancer, vérifier que la première requête de plusieurs mois est acceptée.

## 2026-12-01 : plan B Open-Meteo pour la validation 2024

- **Objectif** : avoir une météo prévue utilisable tout de suite, le téléchargement TIGGE étant bloqué (février 2022 en file depuis 24 h, 5 mois sur 36 reçus).
- **Ce qui a été fait** : audit de `meteo_prevue_horaire.parquet` (Open-Meteo, prévision de la veille, modèle best_match, 2024-2025, téléchargé le 17/11). Ajout d'un nettoyage dans `code/donnees/10_meteo_prevue.py` : rayonnement et ensoleillement mis à 0 quand le soleil est sous l'horizon toute l'heure, valeurs hors bornes physiques mises à vide. Relancé avec `--sans-telechargement`.
- **Résultat** : Marche. Fichier utilisable pour la validation 2024 et le test 2025.
- **Chiffres** : 97,5 % des heures couvertes ; manque du 01/01/2024 au 19/01/2024 11 h (444 h, l'archive Open-Meteo commence là). Nettoyage : 135 heures de rayonnement de nuit mises à 0 (dont 236 W/m² le 10/11/2024 à 0 h UTC), 14 valeurs de rayonnement et 1 de pluie hors bornes. Écart prévue / mesurée (France) : température 0,47 °C (biais -0,02), humidité 2,7 %, vent 0,60 m/s, rayonnement 14 W/m², ensoleillement 6,2 min (biais +5,7 min, Open-Meteo plus ensoleillé). Forme horaire de la température corrélée à 0,999 avec la mesure.
- **Suite** : valider sur 2024 avec ce fichier en attendant TIGGE ; ne pas mélanger les deux sources dans une même validation (TIGGE pour 2022-2024 s'il finit, sinon Open-Meteo pour 2024).

## 2026-12-01 : téléchargement TIGGE partagé à 5

- **Objectif** : finir la météo prévue 2022-2024 plus vite. Le serveur n'accepte qu'une requête en attente par compte et chaque requête attend 7 à 24 h : avec 5 comptes, 5 files en parallèle.
- **Ce qui a été fait** : dossier `code/donnees/meteo_prevue_tigge/` avec un module commun (`tigge_commun.py`), un script par personne (`hugo_`, `momo_`, `yassine_`, `maxou_`, `amine_get_forecast.py`) et un `LISEZMOI.md` (compte ECMWF, licence, clé, environnement, commandes, push). Partage des runs : Hugo févr.-juil. 2022 ; Momo sept.-déc. 2022 et 1-11 nov. 2024 ; Yassine févr.-juil. 2023 et 12 nov.-déc. 2024 ; Maxou août 2023-avr. 2024 ; Amine juin-oct. 2024. Chaque script télécharge sa part (jusqu'à 6 mois par requête, reprise après arrêt), passe à l'heure, nettoie et écrit `donnees/meteo_prevue_tigge/<prenom>_meteo_prevue_horaire.parquet`. `--fusion` (Hugo) assemble 2022-2024 dans `donnees/base/meteo_prevue_tigge_horaire.parquet`. Profils horaires calculés sur la météo mesurée 2012-2021 et rangés dans `donnees/meteo_prevue_tigge/profils_stations.parquet` (les autres n'ont pas la météo mesurée). Mois déjà reçus copiés dans `donnees/meteo_prevue_tigge/points/`, requête de février 2022 reprise dans `requetes_hugo.json`. `11_meteo_tigge.py` déplacé dans `poubelle/`.
- **Résultat** : Marche sur les tests (faux serveur pour 2 parts ; `--fusion` sur les 6 mois déjà reçus).
- **Chiffres** : 1 à 2 requêtes par personne ; aucun jour de 2022-2024 oublié dans le partage. Sur les mois reçus : erreur température 0,7 à 0,9 °C, forme horaire corrélée à 0,97-0,999 avec la mesure.
- **Suite** : chacun lance son script puis pousse sa part ; Hugo lance `--fusion` quand tout est poussé.

## 2026-12-01 : part de Hugo de la météo prévue TIGGE terminée

- **Objectif** : télécharger et traiter la part de Hugo (runs de février à juillet 2022).
- **Ce qui a été fait** : `caffeinate -dis python code/donnees/meteo_prevue_tigge/hugo_get_forecast.py`. Février 2022 (requête reprise de l'ancien script), puis mars à juillet 2022 en une seule requête de 5 mois. Passage à l'heure, nettoyage et moyenne France faits par le script.
- **Résultat** : Marche. `donnees/meteo_prevue_tigge/hugo_meteo_prevue_horaire.parquet`, jours du 02/02/2022 au 01/08/2022.
- **Chiffres** : requête de 5 mois : 28,3 Mo, servie en 10,8 h, autant d'attente qu'une requête d'un mois, donc regrouper les mois marche. Couverture 99,9 % (5 h vides le 01/08/2022, comblées à l'assemblage par le run du 31/07). Aucune valeur impossible. Écart prévue / mesurée (France) : température 0,91 °C (biais -0,79), humidité 4,4 % (biais +3,1), vent 0,49 m/s, rayonnement 22 W/m², ensoleillement 6,6 min, pluie 0,06 mm.
- **Suite** : pousser la part ; attendre les parts de Momo, Yassine, Maxou et Amine, puis lancer `--fusion`.

## 2026-12-08 : script de la conso par région (2013-2025)

- **Objectif** : changer l'archi. Au lieu de pondérer la météo des 12 régions puis de prédire la France, prédire chaque région avec sa propre météo puis additionner les 12 prédictions, car la relation météo-conso n'est pas linéaire. Il faut pour cela la conso de chaque région comme cible.
- **Ce qui a été fait** : écriture de `code/donnees/12_conso_regionale.py`. Il télécharge le jeu ODRÉ `eco2mix-regional-cons-def` année par année (reprise si arrêt), le passe à l'heure en UTC (lignes fictives de l'heure d'été retirées) et nettoie chaque région comme l'étape 5 (trous ≤ 3 h interpolés, bornes relatives à la médiane de la région, pics isolés marqués sans être modifiés). Il compare ensuite la somme des 12 régions à la France. Sorties : `donnees/conso_regionale/conso_regionale_horaire.parquet` + `etat_conso_regionale.txt` (à pousser), et `donnees/base/base_regionale_horaire.parquet` (conso + météo observée de la région, split train 2013-2021 / valid 2022-2024 / test 2025). Testé hors ligne sur des données fabriquées (2 ans, 12 régions).
- **Résultat** : Partiel. Le script marche sur les données de test ; le téléchargement réel reste à lancer sur le Mac (le serveur de Claude n'a pas accès à ODRÉ).
- **Chiffres** : test : 1 367 424 lignes heure × région, 1 valeur fausse injectée bien marquée suspecte. Aucun chiffre réel pour l'instant.
- **Suite** : lancer le script, pousser `donnees/conso_regionale/`, charger en base ; demain : entraîner le modèle par région et additionner.

## 2026-12-09 : script de chargement de la conso et de la météo régionales dans Neon

- **Objectif** : mettre dans la base Neon la conso des 12 régions et la météo de chaque région, sans casser le modèle national actuel (pour pouvoir comparer).
- **Ce qui a été fait** : écriture de `code/donnees/13_charger_regional.py`. `--preparer` copie la météo observée (2013-2025) et la météo prévue TIGGE (2022-2024) des 12 régions dans `donnees/conso_regionale/` pour les pousser ; sans option, le script charge trois tables : `region` (+ les 12 régions, zone de vacances, population), `conso_regionale` et `meteo_regionale` (colonne type : observee / prevue_tigge). Tables à part et non `conso_rte` : la vue `v_base_modele` ne filtre pas la région, donc `train_lightgbm.py` lirait 13 fois plus de lignes. Il contrôle la taille de la base avant d'écrire (Neon gratuit : 0,5 Go) et se relance sans doublon. Testé sur un PostgreSQL 16 local avec des données fabriquées.
- **Résultat** : Marche en test. Une relance réécrivait toutes les lignes et doublait la taille de la base (114 → 220 Mo) ; corrigé : une ligne inchangée n'est plus réécrite (relance : 0 ligne, taille stable à 113 Mo).
- **Chiffres** : test : 1 367 424 lignes de conso, environ 80 octets par ligne en base (114 Mo pour la conso des 12 régions sur 13 ans).
- **Suite** : quand le téléchargement de la conso régionale est fini, lancer `--preparer`, pousser, puis quelqu'un qui a le `.env` lance le chargement.

## 2026-12-09 : comparaison national / régional avec LightGBM, XGBoost et CatBoost

- **Objectif** : mesurer ce que rapporte le passage au régional (prédire chaque région avec sa météo puis additionner) par rapport au national (météo France pondérée par la population), pour les trois algorithmes, en validation sur météo prévue.
- **Ce qui a été fait** : nouveaux scripts dans `code/modeles/` : `regional_commun.py` (données locales, variables, découpage, scores), `regional_lightgbm.py` (réglages de `train_lightgbm.py`), `regional_xgboost.py` (réglages de `09_xgboost.py`), `regional_catboost.py` (aucun script CatBoost dans le dépôt : profondeur 8, pas 0,06) et `comparer_regional.py` (tableau + 5 figures). Même cible pour les deux architectures : somme des 12 régions. Variables : calendrier (fériés, ponts, vacances, Noël), evt_energie, evt_sanitaire, retards 48 h / 168 h, moyenne 7 j, 6 variables météo, températures lissées 24 h / 72 h ; en régional, en plus la région et les vacances de sa zone. Apprentissage 2013-2020 sur météo mesurée, nombre d'arbres réglé sur 2021, réapprentissage sur 2013-2021 ; validation 2022-2024 sur météo prévue TIGGE (65 % des heures disponibles : parts de Yassine et Amine manquantes). Les anciens scripts ne sont pas modifiés.
- **Résultat** : Partiel. Essai rapide seulement (1 heure sur 3 en apprentissage, pas de réapprentissage, pas 0,1), sur le serveur de Claude ; le calcul complet reste à lancer sur le Mac.
- **Chiffres** : essai rapide, 17 100 heures communes, MAE en MW (météo prévue) : LightGBM national 2 182 / régional 1 995 (+9 %), XGBoost 2 280 / 1 917 (+16 %), CatBoost 2 464 / 1 924 (+22 %). Le gain monte avec l'écart de température entre régions (jusqu'à +23 à +25 % quand il dépasse 10 °C). Tous les modèles surestiment 2022-2024 d'environ +1,7 à +2,3 GW (baisse de la conso après la crise de l'énergie, absente de 2013-2021). Variante essayée : cible relative au niveau de la semaine passée, LightGBM national 2 018 / régional 1 890 (+6 %), biais encore +1,6 GW. Gardée en option (`CIBLE=relative`), pas par défaut. D'un essai rapide à l'autre, le gain LightGBM a varié de 8,6 à 11,5 % (hasard de l'essai rapide).
- **Suite** : lancer les trois modèles en complet sur le Mac ; relancer quand TIGGE sera complet ; traiter le biais de 2022-2024.

## 2026-12-09 : regional_catboost.py aligné sur les scripts CatBoost de Maxime

- **Objectif** : utiliser le même réglage CatBoost que l'équipe.
- **Ce qui a été fait** : Maxime a poussé `code/modeles/catboost_v0` à `v6` le même jour (commit 7bb56e5). `regional_catboost.py` reprend maintenant son réglage retenu (depth 6, l2_leaf_reg 30, learning_rate 0,05, arrêt anticipé après 200 arbres sans progrès) au lieu de depth 8 / pas 0,06.
- **Résultat** : Marche (le script se compile). Les chiffres CatBoost de l'entrée précédente ont été obtenus avec l'ancien réglage.
- **Chiffres** : aucun.
- **Suite** : lancer en complet.

## 2026-12-09 : correction du rayonnement France dans le modèle national, et top 3 des variables météo

- **Objectif** : trouver les variables météo les plus utiles après la température, et voir si le gain du régional dépend aussi des écarts de rayonnement et d'ensoleillement entre régions.
- **Ce qui a été fait** : importance des variables (gain pour LightGBM et XGBoost, importance native pour CatBoost) sur les modèles de l'essai rapide. En chemin, un défaut trouvé dans `regional_commun.py` : la station de Rouen (NOR) n'a pas de rayonnement avant 2022, et le script vidait alors toute l'heure de la moyenne France, donc le modèle national n'avait aucun rayonnement pour apprendre (importance 0). Corrigé : moyenne repondérée sur les régions disponibles, comme la série FR de `04_meteo_meteofrance.py`. Les trois essais rapides ont été relancés. Slides `Présentation/POWER_regional.pdf` mises à jour (3 slides) et renvoyées à Momo.
- **Résultat** : Marche. Top 3 météo (modèle régional, moyenne des 3 algorithmes, part de l'importance météo) : température avec ses moyennes lissées 91,4 %, rayonnement 3,0 %, ensoleillement 1,9 %, puis vent 1,8 %, humidité 1,7 %, pluie 0,3 %. Les écarts de rayonnement et d'ensoleillement entre régions ne montrent pas de tendance claire ; l'écart de température, si (pour LightGBM et XGBoost).
- **Chiffres** : essai rapide après correction, MAE météo prévue, national / régional : LightGBM 2 106 / 1 995 MW (5 %), XGBoost 2 120 / 1 899 MW (10 %), CatBoost 2 422 / 1 924 MW (21 %). Avant correction : 9 %, 16 %, 24 % (biaisés en faveur du régional). CatBoost national est nettement moins bon que LightGBM et XGBoost national, d'où un gain élevé et identique à tous les écarts de température.
- **Suite** : calcul complet sur le Mac.

## 2026-12-15 : dashboard final (carte des régions)

- **Objectif** : livrable demandé par le prof : une carte des régions colorée selon la tension sur la conso pour une période choisie, avec les métriques de chaque modèle, tout réglable, avec un design soigné. Le dashboard d'Amine (3 pages) n'était pas assez lisible.
- **Ce qui a été fait** : `code/dashboard/construire_dashboard.py` fabrique `dashboard/index.html`, une seule page qui s'ouvre sans serveur ni internet (d3 7.8.5 et données compressées dans la page, 2,6 Mo). Page modèle : `code/dashboard/modele.html` ; contours des régions : `donnees/geo/regions_france.geojson` (data.gouv.fr, IGN Admin Express, simplifiés). Contenu : réglages (modèle, couleur de la carte, jours ouvrés ou non, plage d'heures), frise 2022-2024 où l'on glisse pour choisir la période, avec des périodes toutes prêtes (années, hiver, été, vague de froid de décembre 2022, canicule d'août 2023) ; carte colorée par tension (conso par rapport à la normale 2013-2021 aux mêmes mois, heures et types de jour), erreur (MAPE) ou biais du modèle ; au survol, les métriques des 3 modèles ; au clic, le détail de la région (MAE, RMSE, MAPE, biais, R² des 3 modèles, courbe réel / prévu, erreur selon l'heure) ; trois petites cartes côte à côte (erreur de chaque modèle) ; national contre régional sur la France. Testé dans Chromium (ordinateur et téléphone, aucune erreur).
- **Résultat** : Marche, avec les résultats de l'essai rapide (65 % des heures 2022-2024 ont une météo prévue).
- **Chiffres** : sur 2022-2024, la conso des 12 régions est entre 3 et 9 % sous la normale 2013-2021 (sobriété après la crise de l'énergie).
- **Suite** : après le calcul complet des 3 modèles et les parts TIGGE de Yassine et Amine, relancer `python code/dashboard/construire_dashboard.py`.

## 2026-12-15 : dashboard refait en application web (carte plein écran, Firebase)

- **Objectif** : rendu plus pro, demandé dans la soirée : une application en localhost à héberger ensuite sur Firebase, avec la carte en écran principal (fond en dégradés, lumière, texture), des couleurs du vert (conso faible) au jaune puis au rouge (conso forte), un zoom sur la région cliquée, des animations, et des graphiques en surimpression qu'on fait défiler horizontalement.
- **Ce qui a été fait** : `dashboard/public/` (index.html, style.css, app.js, d3 7.8.5 en local) et `dashboard/firebase.json` ; données produites par `code/dashboard/construire_dashboard.py` dans `dashboard/public/data/` (meta.json + series.txt, 2,3 Mo). Carte d3 avec relief (ombre portée, épaisseur, éclairage en dégradé, grain), couleurs vert → jaune → rouge selon trois modes (écart à la normale, conso par habitant, erreur du modèle), zoom animé au clic (Échap pour revenir), chiffres qui défilent, journée type animée heure par heure (bouton lecture), 7 graphiques en verre translucide qui défilent (réel et prévu, erreur par heure, 3 modèles, national contre régional, classement des régions, erreur par région et par modèle, frise 2022-2024 où l'on choisit la période). Lancement : `python3 -m http.server 8080 -d dashboard/public`. La version d'avant (une seule page HTML) est rangée dans `poubelle/dashboard_v1/`. Testé dans Chromium (ordinateur et téléphone, aucune erreur).
- **Résultat** : Marche, avec les résultats de l'essai rapide.
- **Chiffres** : vague de froid du 8 au 18/12/2022 : conso France 10,5 % au-dessus de la normale, jusqu'à +32 % en Pays de la Loire, −1,5 % en PACA.
- **Suite** : relancer `construire_dashboard.py` après le calcul complet ; créer le projet Firebase et `firebase deploy` (voir `dashboard/LISEZMOI.md`).

## 2026-12-15 : dashboard, couleur par niveau de conso

- **Objectif** : pouvoir colorer la carte directement par niveau de conso (conso élevée = rouge), et pas seulement par l'écart à la normale ou par l'erreur.
- **Ce qui a été fait** : nouveau choix « Conso » (conso moyenne de la région en MW sur la période ou à l'heure choisie), mis par défaut, dans `dashboard/public/` (index.html, app.js, style.css). Les choix « Par habitant », « Vs normale » et « Erreur » restent.
- **Résultat** : Marche (testé dans Chromium, aucune erreur).
- **Chiffres** : 2022-2024 : de 1 992 MW (Centre-Val de Loire, vert) à 7 392 MW (Île-de-France, rouge).
- **Suite** : aucune.

## 2026-12-15 : dashboard épuré

- **Objectif** : l'écran était trop chargé (réglages, légende, 7 graphiques et chiffres affichés en même temps) ; garder tout accessible, mais n'afficher d'emblée que l'essentiel, comme un dashboard pro.
- **Ce qui a été fait** : dans `dashboard/public/`, à l'ouverture il ne reste que la carte, le nom de la zone avec 3 chiffres, le choix de la couleur (Conso, Par habitant, Vs normale, Erreur), une légende fine et la journée type. Modèle, période et jours sont rangés dans un bouton « Filtres » qui résume le choix en cours (ex. « LightGBM · 2022 à 2024 ») et ouvre un panneau. Les 7 graphiques sont repliés derrière un bouton « Analyses ». Version téléphone revue (filtres en haut, couleur et journée type en bas).
- **Résultat** : Marche (Chromium, ordinateur et téléphone, aucune erreur).
- **Chiffres** : aucun.
- **Suite** : aucune.

## 2026-12-16 : dashboard, métriques du modèle national affichées

- **Objectif** : afficher aussi les erreurs du modèle national (MAE, RMSE, MAPE, biais, R²), recalculées selon la période, les heures et les jours choisis.
- **Ce qui a été fait** : dans `dashboard/public/app.js`, pour la France : tableau « Les trois modèles » avec une ligne régionale et une ligne nationale par modèle (le meilleur en vert pour chaque mesure) ; carte « National ou régional ? » avec un choix de mesure (MAE, RMSE, MAPE, biais) et le gain du régional ; courbe nationale en pointillés dans « Erreur selon l'heure » ; erreur nationale à côté de l'erreur régionale dans les chiffres du haut (aussi à l'heure choisie de la journée type). En région, une note rappelle que le modèle national ne prévoit que la France. Le projet Firebase s'appelle `power-dashboard-34132` (`dashboard/.firebaserc`).
- **Résultat** : Marche (Chromium, aucune erreur).
- **Chiffres** : essai rapide, 2022-2024, MAPE France national / régional : LightGBM 4,08 / 3,76 %, XGBoost 4,03 / 3,58 %, CatBoost 4,60 / 3,64 %.
- **Suite** : `firebase deploy --only hosting` depuis `dashboard/`.

## 2026-12-16 : dashboard, zoom plus fluide et panneaux façon « Liquid Glass »

- **Objectif** : le zoom sur une région saccadait ; donner aux capsules et panneaux un aspect proche du Liquid Glass d'Apple.
- **Ce qui a été fait** : dans `dashboard/public/app.js`, le halo et l'ombre portée de la France ne sont plus des filtres SVG (recalculés à chaque image du zoom) mais une image calculée une seule fois au chargement et au redimensionnement ; découpe inutile de l'éclairage retirée. Rendu identique à l'œil (comparaison côte à côte). Dans `style.css`, verre plus clair et plus translucide, flou plus fort, bord lumineux et reflet en haut, capsules et boutons entièrement arrondis, bouton actif en « lentille » brillante. Le vrai Liquid Glass (réfraction) n'existe pas pour le web ; c'est une imitation en CSS.
- **Résultat** : Marche (Chromium, aucune erreur).
- **Chiffres** : pendant le zoom (1,2 s, rendu sans carte graphique) : 11 images et pire pause de 250 ms avant, 37 images et pire pause de 67 ms après (28 images après l'ajout du verre plus flou).
- **Suite** : aucune.

## 2026-12-16 : dashboard, deuxième design à comparer (v2)

- **Objectif** : proposer un design plus sobre, plus mystérieux et plus « pro », à comparer en local avec la version actuelle avant de choisir (rien n'est mis en ligne).
- **Ce qui a été fait** : `dashboard/public/v2/` (index.html, style.css, app.js ; mêmes données que la v1). Fond presque noir avec trame de points, nappe de lumière qui dérive lentement et vignettage ; régions lumineuses (vert → jaune → rouge) avec un halo sans filtre (zoom fluide) et un pouls sur la région choisie ; titre très fin, chiffres clés en colonne à droite sans cadre ; onglets soulignés au lieu de capsules ; frise de la période toujours visible en bas ; analyses dans un panneau latéral qui s'ouvre à droite. Mêmes fonctions que la v1. Ouverture : `http://localhost:8080/v2/`, la v1 reste sur `http://localhost:8080/`.
- **Résultat** : Marche (Chromium, ordinateur et téléphone, aucune erreur).
- **Chiffres** : aucun.
- **Suite** : choisir entre v1 et v2 ; garder la gagnante à la racine de `dashboard/public/` avant de déployer.

## 2026-12-16 : dashboard v2, chiffres de la carte en noir

- **Objectif** : les chiffres blancs avec une ombre sur la carte étaient peu lisibles et peu esthétiques.
- **Ce qui a été fait** : dans `dashboard/public/v2/style.css`, chiffres en noir très gras (Inter Tight 800), sans ombre ni contour ; noms des régions en noir plus léger au-dessus.
- **Résultat** : Marche.
- **Chiffres** : aucun.
- **Suite** : aucune.

## 2026-12-16 : importance des variables (SHAP) dans les modèles régionaux et le dashboard

- **Objectif** : montrer quelles variables pèsent le plus dans les prévisions, pour le modèle régional et le national.
- **Ce qui a été fait** : `regional_commun.py` calcule maintenant les valeurs SHAP (TreeSHAP natif de chaque bibliothèque) sur 4 000 heures tirées au hasard dans 2022-2024 (météo prévue), en MW, et le sens de chaque variable (corrélation entre la variable et son effet), pour le national et le régional ; ajout d'une méthode `shap` dans `regional_xgboost.py`, `regional_catboost.py` et `regional_lightgbm.py`. `construire_dashboard.py` les met dans `meta.json`. Nouvelle carte « Ce qui pèse le plus dans les prévisions (SHAP) » dans les analyses de `dashboard/public/v2/` : part de chaque variable, couleur par famille (passé de la conso, météo, calendrier, région, événements), flèche ↑/↓ pour le sens, choix du modèle et régional / national. Essais rapides relancés pour avoir les SHAP.
- **Résultat** : Partiel. Marche pour XGBoost et CatBoost. Pas de SHAP pour LightGBM : ses arbres linéaires (`linear_tree=True`) ne le permettent pas (erreur LightGBM « not implemented for linear trees ») ; la carte l'indique.
- **Chiffres** : essai rapide, régional, top 5 : XGBoost conso il y a 7 jours 19,3 %, conso il y a 48 h 12,1 %, température lissée 24 h 11,6 %, heure 11,1 %, week-end 7,6 % ; CatBoost conso il y a 48 h 16,8 %, température lissée 24 h 13,5 %, heure 12,1 %, conso il y a 7 jours 12,1 %, jour de la semaine 8,0 %. Par famille (XGBoost régional) : passé de la conso 38 %, calendrier 31 %, météo 25 %, région 5 %, événements 1 %.
- **Suite** : pour LightGBM, SHAP possible seulement avec des arbres normaux ; à voir avec Momo.

## 2026-12-16 : v2 du dashboard choisie comme version finale

- **Objectif** : garder le design v2 (sombre, épuré) comme dashboard final et le mettre en ligne.
- **Ce qui a été fait** : les fichiers de `dashboard/public/v2/` passent à la racine de `dashboard/public/` (chemins vers `data/` et `lib/` corrigés) ; l'ancienne version est rangée dans `poubelle/dashboard_v1b/`. Le dossier `v2/` vide reste (suppression non autorisée), sans effet. Testé en local : aucune erreur.
- **Résultat** : Marche en local ; mise en ligne par `firebase deploy --only hosting` depuis `dashboard/`.
- **Chiffres** : aucun.
- **Suite** : après le calcul complet et le test 2025, relancer `construire_dashboard.py` puis redéployer.
