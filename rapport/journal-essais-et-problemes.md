# Journal des essais et des problèmes rencontrés (maxou)

Ce fichier sert au rapport et à la soutenance. Pour chaque tâche, on note ce qui a été
testé, les chiffres obtenus, les problèmes liés au projet et la solution retenue.
Les soucis de poste (Spyder, installation...) n'y figurent pas.
Il complète `journal/maxou.md` du dépôt du groupe, il ne le remplace pas.

---

## Historique de la base (29 au 31 octobre 2026)

### Choix du pas de temps : 30 min puis 1 h
- **Essai :** première version de la base au pas de 30 min, car RTE (eCO2mix) publie
  la consommation au quart d'heure / à la demi-heure.
- **Problème :** la météo est horaire, et le calendrier est journalier. Au pas de
  30 min, une ligne sur deux n'aurait pas de météo propre (il faudrait la recopier ou
  l'interpoler), et le fichier double de taille (245 472 lignes au lieu de 122 736).
- **Décision (31/10) :** base **horaire**. On agrège la consommation RTE à l'heure.
- **Problème au passage :** après la nouvelle version, Neon contenait encore les lignes à
  :30 de l'ancienne base (l'ancien script de chargement ne supprimait que les heures qu'il
  réécrivait). **Solution :** le script 03 supprime maintenant les lignes qui ne sont pas
  sur une heure pile ; vérifié dans Neon : 122 736 heures, aucune ligne à :30.

### 14 heures vides au changement d'heure d'automne
- **Constat :** sur 2012-2025, il y a 122 736 heures UTC mais 14 sont vides de consommation.
- **Cause :** le dernier dimanche d'octobre, l'heure 2 h-3 h existe deux fois en heure
  de Paris. RTE ne publie qu'une seule des deux. Une par an, 14 ans, donc 14 heures.
- **Solution :** on garde la base en **UTC** (aucune heure en double ni manquante) et on
  laisse ces 14 heures vides plutôt que d'inventer une valeur. Les modèles à arbres
  (XGBoost, LightGBM, CatBoost) gèrent les valeurs manquantes dans les variables ; pour la
  cible, ces 14 lignes sont simplement exclues de l'entraînement.

### Pas de données RTE avant 2012
- **Essai :** on voulait commencer en décembre 2011 pour avoir une marge pour les
  décalages (conso d'il y a 48 h, d'il y a 7 jours).
- **Constat :** RTE n'a aucune donnée avant le 1er janvier 2012 (heure de Paris), soit
  2011-12-31 23:00 UTC.
- **Conséquence :** les premiers jours de 2012 n'ont pas de décalage de consommation
  (vides), ce qui est sans gravité pour les arbres. La météo, elle, commence le
  2011-12-20 (marge de 12 jours).

### Découpage chronologique
- train 2012-2023 (105 192 h), validation 2024 (8 784 h, année bissextile), test 2025 (8 760 h).
- Découpage par date et non aléatoire, pour ne pas « voir le futur » pendant l'entraînement.

### Production par filière au format large
- Une colonne par filière (nucléaire, éolien, solaire...) au lieu d'une ligne par
  filière et par heure : une ligne par heure partout, la jointure avec la conso est directe.

### Vue qui ne se mettait pas à jour
- **Problème :** `CREATE OR REPLACE VIEW` échoue dans PostgreSQL quand on change les
  colonnes d'une vue (ajout ou renommage).
- **Solution :** le schéma fait `DROP VIEW IF EXISTS v_base_modele` puis `CREATE VIEW`.

### Place sur Neon
- Offre gratuite : 0,5 Go. Base mesurée : environ 101 Mo. La météo régionale complète
  (13 zones) prendrait environ 150 à 200 Mo, ce qui reste dans la limite ; on ne charge
  que la France par défaut.

---

## Météo mesurée, version 1 puis 2 (31 octobre et 4 novembre 2026)

- **v1 (31/10) :** chargée dans Neon, mais elle ne couvrait que 2019-2025 :
  61 655 heures France sur 122 736, donc la moitié de l'entraînement sans météo.
- **v2 (04/11) :** 2011-12-20 au 2026-01-01, 13 zones (12 régions + France),
  1 599 624 lignes, aucun doublon, en UTC. France complète : 122 736 / 122 736 heures.
  Le script `05_charger_meteo.py` l'accepte sans modification.
- **Problème restant :** Normandie (Rouen-Boos), rayonnement vide de 2012 à 2022
  (88 187 heures). Effet sur la moyenne France négligeable (environ 2 W/m² sur 144 W/m²,
  car les poids de population sont renormalisés), mais un modèle **régional** Normandie
  n'aurait pas de rayonnement. Solution possible : station de secours Caen-Carpiquet (14137001).
- **Limite assumée :** c'est de la météo **observée**, pas prévue. En vrai, pour prévoir
  demain, on n'aurait que la prévision météo. Les scores seront donc un peu optimistes ;
  à dire dans le rapport.

---

## Mise à jour du 7 novembre 2026 : calendrier + météo v2

### Ce qui a été fait
- Nouveau script `code/donnees/06_charger_calendrier.py` pour charger
  `calendrier_2012_2025.csv` (sur le dépôt depuis le 06/11) dans la table `calendrier`.
- Schéma `schema_power.sql` modifié (table `calendrier` journalière, nouvelle vue).
- Rechargement de la météo avec la v2 (`05_charger_meteo.py --fichier .../meteo_hugo_v2/...`).
- Testé en local avant Neon : 5 114 jours, 154 jours fériés, 122 736 heures de la vue
  avec le calendrier (0 sans).

### Problèmes rencontrés et solutions
1. **Noms de colonnes accentués** dans le CSV du calendrier (`Jour_férié`, `Jour_ouvré`,
   `Période_Noël_20_26_dec`, `Saison_chauffage_oct_mars`...). Les accents et majuscules
   compliquent le SQL (guillemets obligatoires, risques d'encodage sous Windows).
   **Solution :** le script 06 renomme en minuscules sans accent (`est_ferie`,
   `est_jour_ouvre`, `periode_noel`, `saison_chauffage`...) au chargement ; le fichier
   d'origine n'est pas modifié. Lecture en `utf-8-sig` (le fichier a un BOM).
2. **Table horaire remplacée par une table journalière.** Le squelette prévoyait un
   calendrier avec une ligne par heure, mais le calendrier livré a une ligne par jour (ce qui est
   plus logique : un jour férié dure toute la journée). **Solution :** table `calendrier`
   avec une ligne par jour (clé `date_locale`) ; c'est la vue `v_base_modele` qui
   l'étale sur les 24 heures. Le schéma supprime l'ancienne table horaire seulement si elle
   est vide, sinon il s'arrête avec une erreur (pour ne rien perdre par accident).
3. **Heure de Paris contre UTC.** La base est en UTC mais les jours du calendrier sont des
   jours français. Joindre sur la date UTC décalerait les fêtes d'une ou deux heures
   (ex. : le 25 décembre commence à 23:00 UTC le 24). **Solution :** la vue joint sur
   `(heure_utc AT TIME ZONE 'Europe/Paris')::date`. Vérifié : Noël 2024 commence bien à
   2024-12-24 23:00 UTC.
4. **Météo v2 absente du PC.** Le fichier n'était pas dans le dossier du dépôt
   sur le PC. **Solution :** fichier renvoyé, vérifié par empreinte SHA-256, rangé dans
   `donnees/base/meteo_hugo_v2/` (ignoré par git, trop gros).
5. **Pas de colonne « pont »** dans le calendrier (les ponts, comme le vendredi
   après l'Ascension, font baisser la conso) ; seul le « Pont de l'Ascension » apparaît,
   comme type de vacances scolaires. Ajoutée plus tard (6/12). Aussi : 2 valeurs vides
   dans les colonnes `type_vacances`.

### Résultat dans Neon (vérifié le 7/11 à 13 h 35)
- `calendrier` : 5 114 jours, 154 jours fériés (11 fériés × 14 ans).
- `meteo` : 123 048 heures France, du 2011-12-20 00:00 au 2026-01-01 23:00 UTC (remplace la v1).
- `v_base_modele` : 122 736 heures, toutes avec le calendrier et les 6 variables météo
  (0 trou). Avant la mise à jour : 0 heure avec calendrier et 61 655 avec météo.
- Contrôles : aucune heure en double ; Noël 2024 commence à 2024-12-24 23:00 UTC
  (= minuit à Paris) ; 14 juillet 2025 bien férié ; température moyenne 13,2 °C.
- Ancienne table `meteo_prevue` (vide) supprimée. Taille de la base : 121 Mo sur 500.
- Reste vide : `conso_nettoyee` et `evenement`.

## CatBoost v0 : premier essai sur la base actuelle (9 novembre 2026)

### Ce qui a été fait
- Inventaire des colonnes de `v_base_modele` : conso, prévision RTE J-1, calendrier
  (jour, mois, saison, week-end, férié, jour ouvré, vacances A/B/C, Noël, fin d'année,
  saison de chauffage), 6 variables météo mesurées, `en_confinement`.
- Manquant dans la base : lags de conso, heure de la journée en colonne, températures
  lissées / degrés de chauffe, ponts, changement d'heure, confinement (colonne à 0 partout car
  `evenement` est vide), conso nettoyée, données régionales.
- Code : `code/modeles/commun.py` (lecture de la vue avec copie locale en parquet, features
  provisoires, découpage, métriques, comparaison avec RTE J-1 sur les mêmes heures ; prévu pour
  être réutilisé par LightGBM et XGBoost) et `code/modeles/catboost_v0.py`.
- Features v0 (27) : calendrier + météo + `heure`, `jour_annee`, lags conso 48 h, 168 h,
  336 h, moyenne des 24 h finissant 48 h avant, température moyenne 24 h et 72 h.
  Aucune conso de moins de 48 h n'est utilisée (pas de fuite).
- CatBoost : RMSE, depth 8, learning rate 0,05, `has_time=True`, arrêt anticipé sur 2024
  (meilleure itération 4 637), 90 s sur 4 cœurs. Les 14 heures vides sont retirées.

### Chiffres
| Partie | Heures | CatBoost v0 MAPE | RMSE | MAE | RTE J-1 MAPE |
|---|---|---|---|---|---|
| Train 2012-2023 | 105 180 | 2,04 % | 1 417 MW | 1 131 MW | 1,70 % |
| Valid 2024 | 8 783 | 1,63 % | 1 111 MW | 830 MW | 2,86 % |
| Test 2025 | 8 758 | 1,67 % | 1 139 MW | 856 MW | 2,81 % |

Importance : lag 168 h 22 %, température moyenne 24 h 20 %, heure 13 %, lag 48 h 11 %,
jour ouvré 11 %.

### Problèmes et points d'attention
1. **Comparaison avec RTE trop flatteuse.** Notre météo est *mesurée* alors que RTE prévoit
   avec une météo *prévue* la veille. Le gain (1,67 % contre 2,81 %) est donc surestimé.
   Pour une comparaison honnête il faudrait une météo prévue.
2. **RTE J-1 se dégrade depuis 2022** (≈ 1,5 % de 2012 à 2021, 2,7-2,9 % de 2023 à 2025,
   sobriété après la crise de l'énergie). Une partie de notre avance vient de là.
3. **Erreur du train très inégale selon l'année** : 2,6 % en 2012, 0,5 % en 2023. Le modèle
   s'ajuste surtout aux années récentes (l'arrêt anticipé sur 2024 favorise ce régime). Le
   train ne doit donc pas servir à juger le modèle ; seuls valid et test comptent. À creuser.
4. **Covid 2020 non signalé** au modèle (`evenement` vide) : bruit dans le train.
5. Test réalisé dans le cloud sur une copie de la vue reconstruite depuis les fichiers du PC,
   vérifiée identique à Neon (même nombre de lignes et mêmes sommes de conso, température,
   fériés, vacances).

## Graphiques pour la présentation du 10 novembre (9 novembre 2026)

### Ce qui a été fait
- 9 scripts de graphiques dans `code/graphiques/` (`g01` à `g09`, outils communs dans
  `outils_graphiques.py`, `tout_tracer.py` lance tout). Ils lisent la copie locale de la vue
  (`donnees/base/v_base_modele.parquet`, créée depuis Neon au premier lancement) et les résultats
  de CatBoost v0. Sorties PNG 16:9 dans `code/graphiques/figures/`.
- Figures : conso 2012-2025 et découpage, profils jour/semaine/année, conso selon la température,
  complétude de la base, une semaine d'hiver et une d'été 2025, importance des variables, scores,
  erreur par heure et par mois, erreur jour par jour 2025.
- Plan de la présentation : `rapport/presentation-10-novembre.md`.

### Chiffres obtenus
- Thermosensibilité (jours ouvrés, sous 15 °C) : ≈ 2 190 MW de plus par degré en moins.
- Importance par famille : passé de la conso 35 %, calendrier 34 %, météo 30 %.
- Semaine du 13/01/2025 : CatBoost 1,29 %, RTE J-1 1,88 % ; semaine du 7/07/2025 : 1,76 % contre 2,40 %.
- Erreur 2025 par heure : pire à 17 h (1,99 %), meilleure à 23 h (1,47 %) ; par mois : pire en
  janvier (2,17 %), meilleure en octobre (1,19 %). CatBoost meilleur que RTE 84 % des jours.

### Problèmes et constats
1. **Les pires jours de CatBoost en 2025 sont des ponts** : ven 2/05 (7,9 %), ven 30/05 (6,5 %),
   lun 10/11 (6,3 %), plus sam 22/11 (6,5 %). Confirme le manque d'une variable « pont ».
2. **Biais de la prévision RTE J-1** : elle sous-estime la conso d'environ 1 GW depuis 2023
   (biais moyen −1 131 / −1 146 / −973 MW en 2023 / 2024 / 2025 contre −115 à −470 MW de 2012
   à 2021), surtout vers 0 h et 13-15 h (≈ −2 100 MW). Explique que son erreur passe de ≈ 1,5 %
   à ≈ 2,8 %. Cause non vérifiée. La comparaison CatBoost contre RTE doit être nuancée.
3. Bords de la moyenne glissante sur 1 an : une première version faisait une fausse baisse fin
   2025 (moyenne sur une demi-année seulement) ; corrigé en exigeant 365 jours complets.
4. Test dans le cloud sur une copie de la vue reconstruite à partir des fichiers du PC (mêmes
   comptes d'heures et de valeurs vides que Neon : 122 736 h, 14 h sans conso).
5. Diapos Beamer (même style que les diapos base de données) réduites à 4 à la demande de
   maxou : `rapport/diapos-base-et-catboost-10-novembre.tex` et `.pdf`.
6. Diapos réduites à 3 (diapo « Limites et suite » retirée, ses points restent dans
   `rapport/presentation-10-novembre.md` pour l'oral) et prénoms retirés des diapos et des
   graphiques g03/g04 : le travail est présenté comme celui du groupe.
7. Diapo « base complète » remplacée par « Ce que montrent les données » (conso selon la
   température : ≈ 2 200 MW par degré sous 15 °C ; week-end −11 % ; janvier ×1,6 par rapport à
   août), la base ayant déjà été présentée le 4 novembre.

## Tempo et événements : vérification et chargement (16 novembre 2026)

### Ce qui a été fait
- Reçu 4 fichiers : couleur Tempo par jour et par heure, événements par période (73) et par
  heure (9 colonnes `evt_*`). La table `evenement` de la base était vide jusqu'ici.
- Vérifiés (doublons, trous, fuseau, couverture, cohérence avec la base, fuite d'information) :
  détail dans `donnees/verification-tempo-evenements.md`.
- Nouveau script `code/donnees/07_charger_tempo_evenements.py` : charge les JOURS Tempo
  (table `tempo_jour`) et les PÉRIODES d'événements (table `evenement`, 4 colonnes ajoutées) ;
  la vue `v_base_modele` en déduit les colonnes horaires `tempo_couleur`, `tempo_bleu/blanc/rouge`
  et `evt_*`. Schéma mis à jour dans `donnees/schema_power.sql`. Une seule transaction : si un
  contrôle échoue, rien n'est enregistré.

### Chiffres obtenus (test sur une copie PostgreSQL locale du schéma)
- Vue : 122 736 heures, aucune perdue ni dupliquée ; relance sans doublon.
- Tempo depuis l'hiver 2014-2015 : 22 rouges / 43 blancs par saison ; règle 6 h - 6 h (heure
  de Paris) respectée à 100 %. Couleur connue sur 99 355 h (5 754 h rouges, 11 736 h blanches).
- La vue redonne exactement les fichiers horaires reçus, sauf 148 h d'attentats retirées de
  `evt_choc_national` (voulu).

### Problèmes et constats
1. **Tempo tout bleu de septembre 2011 à août 2014** (1 096 jours) : faux, Tempo a 22 jours
   rouges par hiver depuis les années 1990 (les données RTE commencent en septembre 2014).
   Résolu : couleur NULL avant le 01/09/2014.
2. **Décalage d'une heure** : fichiers horaires en années UTC, base en années de Paris (la
   1re heure de la base serait restée vide). Résolu : la vue calcule les heures à partir des
   jours et des périodes.
3. **Fuite d'information** : `evt_choc_national` contenait les attentats (imprévisibles).
   Résolu : la vue ne garde que les événements connus la veille ; les attentats ne sont que
   dans `evt_imprevisible`, à ne pas utiliser comme variable.
4. Constats non corrigés (choix de modélisation, à discuter avec le groupe) : guerre en Ukraine
   et sobriété valent 1 sur toute la validation et le test (indicateur « après 2022 »), hausses
   de tarif codées sur un seul jour, liste d'événements incomplète avant 2019.

## CatBoost avec Tempo et événements (16 novembre 2026)

### Ce qui a été fait
- Script `code/modeles/catboost_v1_tempo_evenements.py` : même CatBoost que v0 (mêmes réglages,
  train 2012-2023, arrêt sur 2024, test 2025), seules les variables changent. 5 essais, chacun
  relancé avec 3 graines aléatoires pour vérifier que les écarts ne sont pas du hasard.
- Base reconstruite dans le cloud à partir des fichiers du PC + étape 07 ; sommes de contrôle
  identiques à Neon (conso, prévision J-1, température, fériés, Tempo, événements).

### Chiffres obtenus (MAPE moyenne sur 3 graines ; valid 2024 / test 2025)
| Essai | Valid 2024 | Test 2025 |
|---|---|---|
| v0 (sans Tempo ni événements) | 1,67 % | 1,70 % |
| v0 + Tempo | 1,61 % | 1,66 % |
| v0 + événements | 1,49 % | 1,51 % |
| v0 + Tempo + événements | 1,50 % | 1,49 % |
| v0 + Tempo + événements sans guerre/sobriété | 1,60 % | 1,65 % |
| Prévision RTE J-1 | 2,86 % | 2,81 % |
- Jours rouges 2025 : 2,32 % (v0) -> 1,26 % (tout).

### Problèmes et constats
1. v0 relancé donne 1,70 % au lieu de 1,67 % le 9/11 : la base a changé entre-temps (14 heures
   d'octobre remplies dans conso_nettoyee) et la graine aléatoire fait varier de ±0,01-0,02 pt.
   Toutes les comparaisons sont donc faites sur la même base, le même jour.
2. Le gain des événements vient presque entièrement de `evt_geopolitique` et `evt_energie`
   (guerre en Ukraine, sobriété), qui valent 1 sur tout 2024-2025 : c'est un indicateur
   « après 2022 » qui corrige la baisse durable de la conso, pas l'effet d'événements ponctuels.
   Sans eux, les autres événements n'apportent rien de mesurable par rapport à Tempo seul.
3. Tempo apporte un petit gain (−0,04 pt), présent avec les 3 graines.
4. Toujours la météo mesurée : scores optimistes par rapport à RTE.

## Figures et métriques communes de comparaison des 3 modèles (16 novembre 2026)

### Ce qui a été fait
- Règle du groupe : XGBoost, LightGBM et CatBoost présentés avec les mêmes 6 figures et les
  mêmes 5 métriques (MAE, RMSE, MAPE, R², biais), sur la validation 2024 uniquement et sur les
  mêmes heures (conso réelle et prévision RTE de la veille disponibles : 8 783 heures, une heure
  de 2024 n'a pas de prévision RTE). 2025 n'est pas touché.
- Script commun `code/graphiques/comparaison_modeles.py` : chacun exporte 3 fichiers
  (prédictions horaires 2024, importances SHAP, historique RMSE par arbre) avec `exporter()`,
  puis le script trace les 6 figures et écrit le tableau des métriques.
- CatBoost : `code/modeles/catboost_v1_export_comparaison.py` réentraîne l'essai « v0 + tous »
  (Tempo + événements), mêmes réglages ; figures dans `code/graphiques/figures/comparaison/`.

### Chiffres obtenus (validation 2024, 8 783 heures)
| | MAE | RMSE | MAPE | R² | Biais |
|---|---|---|---|---|---|
| CatBoost v1 | 740 MW | 968 MW | 1,49 % | 0,991 | −0,26 GW |
| RTE veille | 1 428 MW | 1 766 MW | 2,86 % | 0,969 | −1,15 GW |
- Arrêt anticipé à 3 106 arbres. Pire mois : mai (2,1 %, ponts). Erreur stable selon l'heure
  (1,3 à 1,8 %), alors que RTE monte à 4-5 % à 0 h et 13-16 h.
- Importance SHAP par famille : calendrier 37 %, météo 31 %, passé de la conso 21 %,
  Tempo et événements 10 % (dont 9,4 % pour `evt_energie` + `evt_geopolitique`).

### Problèmes et constats
1. L'importance native n'a pas la même définition selon la librairie (gain, split,
   PredictionValuesChange) : les pourcentages ne sont pas comparables. Choix : moyenne de
   |SHAP| sur 2024 pour les trois modèles.
2. 2024 sert aussi à l'arrêt anticipé : les scores 2024 sont un peu optimistes. Acceptable
   pour comparer les 3 modèles s'ils font tous pareil ; le score final reste 2025.
3. `evt_energie` et `evt_geopolitique` valent 1 sur tout 2024 : leur importance mesure le
   décalage de niveau « après 2022 », pas des événements ponctuels.
4. Les gros écarts de RTE à 0 h et 13-16 h viennent du biais de la prévision J-1 de la base
   (−1,15 GW en 2024), déjà vu le 9/11 : « battre RTE » doit être nuancé à l'oral.
5. Sur-apprentissage (figure 5) : à l'arrêt, RMSE validation 968 MW contre 426 MW en
   entraînement (2,3 fois plus). De 1 035 à 3 106 arbres, l'entraînement baisse de 39 % mais la
   validation de 3 % seulement, sans jamais remonter : le modèle apprend le passé par cœur, sans
   que cela abîme 2024. Verdict chiffré ajouté sur la figure, calculé de la même façon pour les 3 modèles.
6. Premier tracé : semaine d'été vide (axe vertical partagé avec l'hiver, 30-55 GW hors
   cadre) et étiquette de la courbe d'apprentissage mal placée : corrigé.

## 2026-11-16 · Diapos SHAP contre importance native de CatBoost

### Ce qui a été fait
- Script `code/graphiques/g10_shap_vs_importance_native.py` : réentraîne CatBoost v1
  (« v0 + tous », 37 variables, arrêt à 3 106 arbres comme l'export de comparaison), puis
  calcule l'importance native (PredictionValuesChange), la moyenne de |SHAP| sur 2012-2023 et
  sur 2024. Résultats dans `code/modeles/resultats/shap/`, figures g10a (une heure décomposée)
  et g10b (classement natif contre SHAP).
- 2 diapos Beamer `rapport/diapos-shap.tex/.pdf` + texte d'oral `rapport/diapos-shap-oral.md`.

### Chiffres
- Heure d'exemple : 10/01/2024 à 19 h (0,6 °C). Moyenne du modèle 53,4 GW ; température 24 h
  +8,0 GW, conso il y a 48 h +5,5, température +5,3, heure +3,9, température 72 h +3,1 ;
  prévision 83,9 GW pour 85,3 GW réels. Le froid (3 variables de température) : +16,4 GW.
- Parts (natif train / SHAP train / SHAP 2024) : conso il y a 7 j 20,0 / 8,1 / 7,4 % ;
  température moy. 24 h 18,6 / 14,9 / 13,9 ; température 3,4 / 7,8 / 7,2 ;
  evt_energie 0,7 / 1,3 / 5,6 ; evt_geopolitique 0,4 / 1,1 / 3,8. Haut du classement stable
  (heure, température 24 h, jour ouvré, conso 48 h).

### Problèmes et constats
1. Les écarts natif / SHAP ont deux causes qu'on a séparées en calculant SHAP aussi sur
   l'entraînement : la **méthode** (lag 7 j : 20 % → 8 % même sur 2012-2023, mérite partagé avec
   le lag 48 h et la température) et les **données** (evt_energie : 1,3 % sur le train → 5,6 % sur
   2024, car il vaut 1 toute l'année 2024 ; part SHAP de −0,95 GW en moyenne à chaque heure).
2. SHAP explique le modèle, pas la physique : la « conso il y a 48 h » pèse +5,5 GW le 10/01
   parce qu'il faisait déjà ~0 °C le 08/01. À dire à l'oral.

## 2026-11-20 · Analyse exploratoire (EDA) des variables

### Ce qui a été fait
- Script `code/graphiques/eda_features.py` (Spyder, F5) : 8 figures dans
  `code/graphiques/figures/eda/` (e01 à e07) et le tableau `eda_scores_variables.csv`
  (Pearson, Spearman, η², information mutuelle et rang SHAP pour les 37 variables de CatBoost v1).
- Analyse sur l'entraînement **seulement** (2012-2023, 105 192 h, même découpage que
  `commun.decouper`) : regarder 2024 ou 2025 pour choisir les variables serait une fuite.
- Note `rapport/eda-pistes-et-shap.md` : les pistes de l'EDA confrontées à l'importance SHAP.

### Chiffres
- Température : r² 0,41 pour la température de l'heure, contre 0,61 pour la moyenne sur 24 h et 0,62 sur 72 h ;
  η² (part expliquée par la courbe) 0,55 / 0,71 / 0,71. Courbe en L, coude vers 15 °C.
- Autocorrélation : 24 h 0,93 (interdit), 48 h 0,86, 7 j 0,91, 14 j 0,85, ce qui justifie les retards 48 h et 7 j.
- Médiane d'un jour ouvré 51,5 GW, d'un dimanche ou d'un jour férié 44,0 GW. Tempo rouge − bleu :
  +12,3 GW en brut, +3,9 GW à température égale.
- Redondances (Spearman) : températures 24 h et 72 h 0,98 ; rayonnement et ensoleillement 0,95 ; conso 7 j et 14 j 0,92.
- Classement EDA (information mutuelle) contre SHAP (train) : corrélation de Spearman 0,70.
  L'EDA rate l'heure (12e contre 2e) et le jour ouvré (17e contre 4e), qui jouent par interaction ;
  elle surestime le mois (8e contre 25e) et les retards en double.

### Problèmes et constats
1. Pearson ne voit pas les relations en U : le jour de l'année a |r| = 0,24, mais une information
   mutuelle de 0,55 (6e sur 37). D'où l'information mutuelle et η² en plus de Pearson.
2. Les boîtes « vacances » montent avec 1 ou 2 zones et baissent avec 3 : c'est la saison
   (février contre été), pas l'effet des vacances. Un effet brut de l'EDA peut tromper.
3. L'écart Tempo vient surtout du froid : à température égale, il passe de 12,3 à 3,9 GW. C'est une corrélation, pas une cause.
4. L'ordinateur n'étant pas joignable, la vue a été relue depuis Neon (122 736 h, mêmes totaux
   que dans Neon) pour lancer le script dans le cloud. Les chiffres doivent être identiques sur le PC.

## 2026-11-24 · CatBoost v2 : incertitude, réglage Optuna, robustesse météo, options

### Ce qui a été fait
- 4 scripts dans `code/modeles/` (`catboost_v2_incertitude.py`, `catboost_v2_optuna.py`,
  `catboost_v2_robustesse_meteo.py`, `catboost_v2_options.py`), résultats dans
  `code/modeles/resultats/{incertitude,optuna,robustesse,options}/`, figures dans
  `code/graphiques/figures/incertitude/` (i1 à i4) et `g11_fourchette_semaine_ascension_2025.png`.
- Note de synthèse `rapport/catboost-v2-incertitude-reglage.md`.
- 2 diapos pour le 25/11 : `rapport/diapos-eda-shap-incertitude.tex/.pdf` + texte d'oral `.md`.
- Mêmes 37 variables que v1, même découpage (train 2012-2023, valid 2024, test 2025).

### Chiffres
- Fourchette 10-90 % (MultiQuantile, profondeur 6, l2 10) : brute 56,7 % des heures de 2025 dedans
  (objectif 80 %) ; calibrée sur 2024 (q10 − 193 MW, q90 + 589 MW) : **79,8 %**, largeur moyenne 2,3 GW.
  Médiane q50 : MAPE 2025 1,53 %. Ponts 24 % dedans, jours ouvrés froids 47 %, fériés 59 %.
- Optuna, 64 essais sur 2024 : RMSE 2024 960 MW contre 973 pour v1, mais en 2025 1,52 % contre 1,50 %
  (3 graines) : aucun gain réel. **Réentraîner sur 2012-2024** : 1,50 % → **1,34 %** (v1), 1,33 % (Optuna).
- Bruit sur la température de 2025 : erreur moyenne 0,4 / 0,8 / 1,2 / 1,6 °C → MAPE 1,60 / 1,83 / 2,17 / 2,49 %
  (RTE 2,81 %). +1 °C en hiver : −1,45 GW prévus en moyenne.
- Options (3 graines) : v1 1,50 % ; has_time=False 1,51 % ; heure/jour/mois catégoriels 1,67 % ;
  poids des années récentes (demi-vie 6 ans / 3 ans) 1,53 % / 1,56 %.
- Ponts 2025 : 1,1 % des heures, 3,5 % de l'erreur, MAPE 5,5 % contre 2,5 % pour RTE.

### Problèmes et constats
1. **Fourchette brute trop étroite** : sur l'entraînement elle tient 78 %, sur 2024 et 2025 seulement 57 %.
   Le modèle fait trop peu d'erreurs sur ses années d'apprentissage (MAPE 1,05 %), donc il apprend une
   fourchette trop étroite. Résolu par une calibration sur 2024 (conformal quantile regression), avec deux
   marges car les erreurs ne sont pas symétriques (en 2025 le réel dépasse q90 32 % du temps, passe sous
   q10 11 % du temps : le modèle sous-estime un peu).
2. Une fourchette apprise sur des erreurs « hors échantillon » (années laissées de côté) n'a pas fait mieux :
   le modèle n'arrive pas à prévoir quand il va se tromper. Ce qui manque, c'est une variable « pont ».
3. **Optuna sur-ajuste l'année de validation** : 64 essais sur la seule année 2024 trouvent le réglage qui
   colle à 2024, pas un meilleur modèle. Réglages v1 gardés.
4. Réentraîner sur 2012-2024 change beaucoup le score de 2025 : il faut que le groupe décide d'un protocole
   commun pour la comparaison des 3 modèles.
5. Bugs de script corrigés en route (sans effet sur les chiffres) : colonne température en float32 qui
   refusait le bruit (convertie en float64), poids CatBoost passés en Index pandas (convertis en tableau).

## 2026-11-25 · CatBoost v3 : protocole commun (météo prévue + réglage validé sur 3 ans)

### Ce qui a été fait
- Règle du groupe pour comparer les 3 modèles à égalité : prévoir avec la **météo prévue**
  (fichier du groupe `donnees/meteo_prevue/meteo_prevue_horaire.parquet`) et choisir les réglages par
  **validation sur 3 années** (2022, 2023, 2024 : entraîné sur les années d'avant, moyenne des 3 erreurs).
- Script `code/modeles/catboost_v3_meteo_prevue_cv.py`, résultats dans `code/modeles/resultats/v3_meteo_prevue_cv/`.
- Grille de 9 réglages (profondeur 4/6/8 × l2 3/10/30) × 3 années = 27 entraînements, puis avant/après
  avec 3 graines. Mêmes 37 variables que v1.

### Chiffres
- Météo prévue contre mesurée (2024-2025, France) : température erreur moyenne 0,47 °C (corrélation 0,996),
  rayonnement 14 W/m², vent 0,6 m/s (biais −0,57), précipitations corrélation 0,5 seulement.
- Validation sur 3 ans : tous les réglages entre **2,20 et 2,28 %** de MAPE moyenne (2022 : 2,5-2,8 % ;
  2023 : 2,2-2,5 % ; 2024 : 1,6-1,7 %). Retenu : profondeur 8, l2 10 (2,198 %), presque v1 (profondeur 8,
  l2 3 : 2,207 %). L'écart est du bruit.
- Moyenne 3 graines, entraîné 2012-2023 :

| | MAPE train | MAPE valid 2024 | MAPE test 2025 | RMSE train / valid | ratio |
|---|---|---|---|---|---|
| Avant (v1, météo mesurée) | 0,84 % | 1,50 % | 1,50 % | 582 / 955 MW | 1,64 |
| v1, météo prévue | 0,87 % | 1,58 % | 1,68 % | 603 / 1 010 MW | 1,68 |
| Après (réglage 3 ans, météo prévue) | 0,88 % | 1,58 % | 1,68 % | 609 / 1 014 MW | 1,67 |
| RTE J-1 | | 2,84 % | 2,81 % | 1 717 MW (valid) | |

- Réentraîné sur 2012-2024 puis testé sur 2025 : 1,34 % (mesurée) → 1,52 % (prévue), avec ou sans nouveau réglage.

### Problèmes et constats
1. **La météo prévue n'existe que pour 2024-2025** (et rien avant le 19/01/2024 11 h UTC : 444 heures vides).
   L'entraînement reste donc sur la météo mesurée ; seules les prévisions 2024-2025 utilisent la prévue.
   Les plis 2022 et 2023 sont notés avec la mesurée. Les 444 heures vides sont retirées des scores 2024
   (tous les modèles notés sur les mêmes 8 339 heures).
2. Avec la météo prévue l'erreur **monte** (1,50 → 1,58 % en 2024, 1,50 → 1,68 % en 2025) : c'est attendu,
   l'ancien score était optimiste. C'est le chiffre honnête, toujours bien meilleur que RTE J-1 (2,8 %).
3. Le réglage sur 3 ans **ne change rien** ni à l'erreur ni au surapprentissage (écart RMSE valid − train
   405 MW contre 408 avec v1). Les arbres moins profonds réduisent l'écart (ratio 1,70 en profondeur 4
   contre 2,24 en 8 sur la moyenne des 3 ans) mais n'améliorent pas l'erreur de validation : l'écart vient
   surtout du changement d'une année à l'autre (crise de 2022, sobriété), pas d'un modèle trop complexe.
4. Le pli 2022 est le plus dur (2,5-2,8 %) : les variables `evt_energie` et `evt_geopolitique` valent 0
   partout avant 2022, le modèle ne peut pas les apprendre pour ce pli.
5. 2024 sert à la fois de pli de réglage et de validation finale (et d'arrêt anticipé) : son score est un peu
   optimiste. Le test 2025, jamais regardé, est le chiffre à comparer entre les 3 modèles.

## 2026-11-25 (suite) · CatBoost v3 sans Tempo (choix du groupe)

### Ce qui a été fait
- Le groupe a convenu de retirer Tempo (déjà retiré de LightGBM). Même protocole que ci-dessus, relancé
  avec `catboost_v3_meteo_prevue_cv.py --sans-tempo` (35 variables), résultats dans
  `code/modeles/resultats/v3_meteo_prevue_cv_sans_tempo/`.
- Précision demandée : la validation est 2024 (réglage sur 2022-2024 puis validation finale 2024) ; 2025 est un
  test à part qui n'a servi à aucun choix.

### Chiffres (moyenne 3 graines, entraîné 2012-2023)
- Réglage sur 3 ans : 9 réglages entre 2,20 et 2,31 % ; retenu profondeur 6, l2 30.
- Avant (mesurée, v1) : valid 2024 1,49 %, test 2025 1,53 %, RMSE train/valid 611 / 956 MW.
- Météo prévue, v1 : valid 1,59 %, test 1,71 %, RMSE 686 / 1 024 MW (écart 338).
- Après (prévue + réglage 3 ans) : valid **1,63 %**, test 1,70 %, RMSE 749 / 1 034 MW (écart **284**, ratio 1,38).
- Réentraîné 2012-2024, test 2025 : 1,55 %. RTE J-1 : 2,84 % / 2,81 %.

### Constats
1. Le surapprentissage (écart train/valid) baisse de 338 à 284 MW, mais seulement parce que l'erreur
   d'entraînement monte : l'erreur de validation ne baisse pas (1,59 → 1,63 %, de l'ordre du bruit).
2. Retirer Tempo coûte environ 0,03 à 0,05 point de MAPE.
3. Précision : la validation n'a pas été faite sur 2025, qui n'est qu'un test rapporté à part.

## 2026-11-29 · Consommation régionale dans la base (12 régions)

### Ce qui a été fait
- But : permettre au dashboard de choisir une région ou la France (demandé par le sujet).
- Source : ODRÉ, jeu `eco2mix-regional-cons-def` (RTE), 12 régions de métropole, Corse non couverte.
- Scripts : `code/donnees/08a_construire_conso_regions.py` (téléchargement, pas horaire, vérification)
  et `08b_charger_conso_regions.py` (chargement Neon, relançable sans doublon).
- Nouvelle table `conso_region` (heure_utc, code_region, conso_mw, nb_points) et vue `v_conso_zones`
  (France + 12 régions, même format) pour le dashboard. Codes région = ceux de la météo (IDF, ARA...).
- Testé sur une base PostgreSQL locale : 1 367 424 lignes, 2e lancement = 0 ligne réécrite, `v_base_modele`
  inchangée (122 736 h).

### Chiffres
- Les données régionales commencent le **1er janvier 2013** (00:00 heure de Paris) : rien pour 2012.
  Base régionale = 2013-2025, 113 952 h × 12 régions = 1 367 424 lignes.
- Somme des 12 régions comparée à la conso France (113 925 heures) : écart moyen **0,00 %**, 99 % des
  heures entre −0,03 % et +0,004 %, pire heure −0,39 % (2016). 2013 un peu à part (−0,02 % en moyenne).
- Trous : 13 heures vides dans toutes les régions (passage à l'heure d'hiver, comme pour la France) ;
  la toute première demi-heure (01/01/2013 00:00, heure de Paris) est vide partout : la première heure ne vaut que la valeur de 00:30 (nb_points = 1, environ 1,3 % sous la France à cette heure).
- Taille : environ 110 Mo de plus dans Neon (134 Mo aujourd'hui, limite gratuite 500 Mo).

### Problèmes et constats
1. **Pas de 2012** au niveau régional : un modèle régional perdrait un hiver d'entraînement.
2. L'écart attendu de 1-2 % (pertes réseau) **n'existe pas** : RTE calcule la conso France comme la somme
   des régions. La vérification sert donc surtout à repérer des erreurs de chargement.
3. Même piège qu'au niveau national au passage à l'heure d'été : RTE ajoute des lignes fictives (02:00 et
   02:30 heure de Paris) avec des valeurs recopiées ; elles sont retirées (même code que l'étape 2).
4. Régions dans une **table à part** plutôt que dans `conso_rte` (prévu au départ par le schéma) : sinon
   `v_base_modele` aurait 13 fois plus de lignes pour quiconque la lit sans filtrer `code_region = 'FR'`.
5. Pas de prévision RTE J-1 régionale dans ce jeu : rien à battre au niveau régional.
6. La météo régionale **existe déjà** dans le fichier v2 (12 régions), mais seule la France est chargée
   dans Neon (`05_charger_meteo.py --toutes-regions` la chargerait, ~+100 Mo).

## 2026-11-29 · CatBoost : sélection de variables par SHAP (même méthode que XGBoost)

### Ce qui a été fait
- But : refaire pour CatBoost la sélection par SHAP présentée pour XGBoost et produire le même tableau.
- Script `code/modeles/catboost_v4_selection_shap.py`, résultats `code/modeles/resultats/v4_selection_shap/`,
  diapo `rapport/diapo-catboost-selection-shap.tex/.pdf`.
- Protocole commun v3 sans Tempo : 35 variables, depth 6, l2_leaf_reg 30, entraînement 2012-2023 (météo mesurée),
  arrêt anticipé et score sur 2024 avec météo prévue (8 340 h), 3 graines (42, 7, 2025).
- Classement : |SHAP| moyen sur les heures d'entraînement 2012-2023, moyenné sur les 3 modèles complets.
  SHAP-X = plus petit nombre de variables dont la part cumulée atteint X %. Réentraînement avec ces variables.

### Chiffres (moyenne de 3 graines, validation 2024, MW)
| Modèle | Var. | RMSE entr. | RMSE valid. | MAE valid. | MAPE valid. | Entraînement |
|---|---|---|---|---|---|---|
| Toutes | 35 | 749 | 1 034 | 796 | 1,62 % | 39 s |
| SHAP-80 | 8 | 1 242 | 1 798 | 1 252 | 2,43 % | 16 s |
| SHAP-85 | 10 | 1 091 | 1 724 | 1 279 | 2,51 % | 9 s |
| SHAP-90 | 13 | 860 | 1 133 | 844 | 1,72 % | 14 s |
- SHAP-90 : −62,9 % de variables, entraînement 63 % plus rapide, RMSE validation +9,6 %. Test 2025 : 1,77 % contre 1,70 %.
- Top 5 SHAP : temp_moy_24h 15,6 %, heure 14,2 %, conso_lag_48h 12,1 %, est_jour_ouvre 11,1 %, conso_lag_168h 10,9 %.

### Problèmes et constats
1. SHAP-85 est **moins bon** que SHAP-80 en MAPE (2,51 contre 2,43 %) : ajouter 2 variables ne garantit pas de gagner.
2. Le saut 85 → 90 vient de `evt_energie` (indicateur « après 2022 », 11e variable). Contrôle (graine 42) :
   SHAP-85 + evt_energie = 1,74 % ; SHAP-90 sans evt_energie = 2,41 %. Sans lui, le modèle ne voit pas la baisse
   de niveau de la conso depuis 2022.
3. Comparaison avec XGBoost à nuancer : 35 variables chez CatBoost contre 29 chez XGBoost (listes différentes),
   donc 80/85/90 % ne tombent pas sur le même nombre de variables. La diapo XGBoost ne dit pas sur quelle
   période le |SHAP| est calculé ni la règle exacte du seuil (≥ X % supposé).
4. Temps d'entraînement bruité : avec l'arrêt anticipé, le nombre d'arbres change d'un modèle à l'autre
   (1 654 à 3 282). Par arbre : 15,9 ms avec 35 variables contre ~5-6 ms avec 8-13.

## 2026-12-01 · Graphe « où CatBoost se trompe » (erreur jour par jour, validation 2024)

### Ce qui a été fait
- But : l'équivalent, pour CatBoost, de la diapo « L'erreur jour par jour » du deck du groupe (LightGBM, 2024),
  pour comparer les deux modèles sur la même année.
- Script `code/graphiques/g12_erreur_signee_jour_par_jour_2024.py`, figure
  `code/graphiques/figures/g12_erreur_signee_jour_par_jour_2024.png`.
- Modèle : CatBoost protocole commun v3 sans Tempo (35 variables, météo prévue sur 2024), prédictions
  `resultats/v3_meteo_prevue_cv_sans_tempo/`. 8 339 h du 19/01 au 31/12/2024 (pas de météo prévue avant).
  Jours incomplets (< 20 h) écartés.
- Convention : erreur = prévu − réel. Rouge au-dessus de 0 = surestimé, bleu en dessous = sous-estimé.
  Vérifié sur la diapo LightGBM : même convention (pont du 10/05 à +3,2 GW = surestimé, RTE J-1 négatif = sous-estime).
- Les 6 pires jours (espacés d'au moins 20 jours) sont annotés avec une cause tirée de la base
  (férié, pont, fêtes, redoux/froid si la température a bougé de 4 °C ou plus en 7 jours, week-end, vacances).

### Chiffres (moyennes journalières, GW)
- Biais : CatBoost −0,24, RTE J-1 −1,12. Écart moyen par jour : CatBoost 0,63, RTE 1,16.
- CatBoost à plus de 1 GW d'erreur 20 % des jours ; meilleur que RTE 74 % des jours.
- Pires jours : 10/05 pont de l'Ascension +3,74 (RTE −0,90) ; 23/12 fêtes −2,74 ; 23/01 redoux +2,47 ;
  03/04 −2,20 ; 03/11 dim. fin des vacances de la Toussaint −1,74 ; 25/11 redoux +1,71. Lundi de Pâques 01/04 −2,11
  (non annoté, trop proche du 03/04).

### Problèmes et constats
1. Le pire jour est le même que LightGBM (pont du 10/05, +3,7 contre +3,2 GW) : pas de variable « pont » dans la base.
2. Redoux brutaux (23/01 : +8 °C en 7 jours) : les lags 48 h et 7 jours « traînent » la conso froide, le modèle
   surestime. Le 23/01, l'erreur double avec la météo prévue (+1,23 GW en météo mesurée, +2,47 en prévue) :
   une partie vient de la prévision météo.
3. Printemps et été : petit biais négatif régulier (sous-estimation de 0,5 à 1 GW), hiver : surestimation.
4. 03/04 : aucune cause trouvée dans la base (lendemain de la semaine de Pâques ?), étiqueté « cause non évidente ».
5. Mise en page : les étiquettes se chevauchaient (avril, nov-déc) → pires jours espacés et étiquettes décalées.


## 2026-12-04 · Météo prévue ECMWF TIGGE : part de maxou (août 2023 → avril 2024)

### Ce qui a été fait
- Organisation du groupe : chacun télécharge une part de la météo prévue la veille (archive TIGGE, ECMWF), car le
  serveur n'accepte qu'une requête à la fois par compte (7 à 24 h d'attente chacune). Part de maxou :
  runs du 01/08/2023 au 30/04/2024, 9 mois, 2 requêtes (maxou_get_forecast.py).
- Dépôt de groupe mis à jour (main avancée de 10 commits). Le travail non commité de maxou
  (schema_power.sql modifié, scripts 05-07 de chargement, journal/maxou.md) a été gardé tel quel.
- Clé API ECDS dans %USERPROFILE%\.cdsapirc (hors dépôt).
- .venv créé dans le dépôt avec le Python de Spyder (3.12) : pandas, pyarrow, numpy,
  ecmwf-datastores-client 0.6.0, cfgrib 0.9.15.1, eccodes 2.50.1, xarray.
- Lancé en tâche de fond détachée (donnees/brut/tigge/lancer_maxou.ps1, log maxou_log.txt), avec
  une demande « pas de mise en veille » tant que le script tourne.

### Chiffres
- Requête 1 (août → déc. 2023) envoyée le 04/12 à 11:18, acceptée (pas d'erreur 403 : licence déjà acceptée).
- Estimation du script : 2 requêtes, environ 30 h au total.

### Problèmes et solutions
1. python nu = alias Microsoft Store cassé → venv créé à partir du Python de Spyder.
2. cfgrib/eccodes sous Windows : la roue pip eccodes 2.50 embarque la bibliothèque, aucune installation
   en plus ; vérifié en relisant un GRIB d'exemple avec cfgrib.
3. Log illisible au premier lancement : la redirection *>> de PowerShell 5.1 écrit en UTF-16.
   Relancé avec une redirection par cmd.exe (UTF-8). La requête déjà en file a été reprise, pas renvoyée.
4. Veille Windows réglée à 10 min sur secteur : le lanceur bloque la veille automatique tant qu'il tourne
   (fermer le capot ou éteindre l'arrêterait quand même ; relancer lancer_maxou.ps1 reprend où il en était).

### Suite
- À compléter quand la part sera finie (fichier horaire, état, push sur le dépôt).
## 2026-12-06 · Ponts dans la base (vue v_ponts, colonne est_pont)

### Ce qui a été fait
- Constat de départ : les pires journées de CatBoost en 2024-2025 sont des ponts (10/05/2024, 02/05/2025,
  10/11/2025...) et le calendrier n'a pas de colonne « pont ».
- Définition retenue : pont = jour ouvré (ni week-end ni férié) dont la veille ET le lendemain sont chômés
  (week-end ou férié). Exemples : vendredi de l'Ascension, lundi avant un mardi 11 novembre, mercredi
  09/05/2018 coincé entre le 8 mai et l'Ascension.
- Rien n'est stocké : nouvelle VUE v_ponts (une ligne par jour) calculée depuis la table calendrier
  (lag/lead sur les jours), jointe dans v_base_modele → nouvelle colonne est_pont (booléen).
  Si le calendrier change (relance de 06), les ponts suivent tout seuls.
- Script code/donnees/12_ajouter_ponts.py (numéro 12 car le dépôt du groupe a déjà 09_xgboost, 10 et 11) :
  exécute schema_power.sql, recalcule les ponts en Python et vérifie que la vue donne les mêmes jours,
  vérifie 122 736 heures toutes renseignées, une seule transaction, relançable sans effet de bord.
- Testé sur un PostgreSQL local rempli avec la base (122 736 h, 5 114 jours) ; la règle a aussi été
  vérifiée en lecture sur Neon (46 ponts).

### Chiffres
- 46 ponts sur 2012-2025 (2 à 7 par an ; 39 dans le train 2012-2023, 2 en 2024, 5 en 2025), 1 104 heures.
- Erreur journalière moyenne de CatBoost (v2, météo mesurée, prévu − réel), 2024-2025 :
  ponts d'un jour (7 jours) +2,43 GW ; jours ouvrés normaux 0,53 GW d'écart moyen (biais −0,21 GW).
  RTE J-1 sur ces mêmes ponts : −0,60 GW. Le modèle prévoit une journée de travail normale.
- Ponts « de 2 jours » (ex. jeudi + vendredi après un mercredi férié) : biais seulement +0,28 GW, surtout
  des jours de fin d'année → pas comptés comme ponts.

### Problèmes et solutions
1. Le schéma ne passait plus du tout : Neon contient maintenant une table meteo_prevue NON vide
   (17 101 lignes, chargée par 11_charger_meteo_prevue.py du dépôt), et le début de schema_power.sql
   faisait RAISE EXCEPTION si meteo_prevue n'était pas vide (reste de la migration d'octobre).
   Conséquence : 05, 06, 07, 08b et 12 plantaient tous. Corrigé : le schéma ne touche plus meteo_prevue.
2. Bords de la période : le 31/12/2011 et le 01/01/2026 ne sont pas dans le calendrier ; le voisin
   manquant est recalculé (samedi/dimanche ou 1er janvier) au lieu de valoir NULL.
3. Une colonne de plus dans la vue ne casse pas les modèles (listes de variables écrites en dur) :
   il faut ajouter est_pont à la liste et relire la base (charger_base(rafraichir=True)).

### Suite
- maxou lance 12_ajouter_ponts.py sur son PC (python de Spyder), depuis le dossier POWER.
- Réentraîner CatBoost avec est_pont et mesurer le gain sur 2024 (ponts surtout).

## 2026-12-06 · Création du journal des risques et opportunités

### Ce qui a été fait
- Nouveau fichier `rapport/journal-risques-et-opportunites.md` : tableau des risques (probabilité, impact,
  parade, statut), tableau des opportunités (gain attendu, action, statut) et historique daté. Mis à jour à
  chaque tâche à partir de maintenant.
- Rempli à partir de ce journal et de vérifications du jour : 17 risques, 8 opportunités.

### Chiffres vérifiés
- Neon : 134 Mo sur 500 ; table `conso_region` et vue `v_ponts` absentes (pas encore chargées).
- TIGGE : 721 requêtes en attente pour 30 traitées à la fois, requête 1 de maxou en attente depuis 2,1 jours.

### Constats
- Risques les plus urgents : conso régionale pas chargée (dashboard), comparaison des 3 modèles pas encore
  à égalité (variables, protocole final), retard TIGGE.

## 2026-12-06 · Chargement dans Neon : conso régionale, météo des 12 régions, ponts

- Problème : `05_charger_meteo.py` lancé avec Run (sans arguments) cherchait le fichier météo dans
  `POWER\donnees\base\`, absent, et n'aurait chargé que la France. Corrigé : fichier v2 copié à ce chemin,
  et le script charge par défaut la France + 12 régions (`--france-seule` pour l'ancien comportement).
- Autre blocage : une table `meteo_prevue` ajoutée entre-temps faisait échouer le schéma ; corrigé
  (voir le fil ponts).
- Vérifié dans Neon après les scripts 05, 08a, 08b, 12 : `conso_region` 1 367 424 lignes (12 régions,
  2013-2025, 156 vides = 13 heures × 12), somme des régions / France 0,003 % d'écart moyen ; `meteo`
  1 599 624 lignes (13 zones) ; `v_base_modele` 122 736 h, toutes avec température ; 46 jours de pont
  (`est_pont`) ; `meteo_prevue` intacte.
- **Base à 407 Mo sur 500** (conso_region 116 Mo, meteo 176 Mo) : il reste peu de marge.

## 2026-12-06 (suite) · CatBoost avec est_pont : est-ce que ça améliore ?

### Ce qui a été fait
- Vérifié dans Neon que le script 12 a bien été lancé (est_pont vrai sur 1 104 heures).
- Script code/modeles/catboost_v5_ponts.py : protocole commun v3 sans Tempo (35 variables, depth 6,
  l2 30, entraînement 2012-2023 météo mesurée, valid 2024 et test 2025 météo prévue, 3 graines).
  Seule différence : + est_pont (36 variables). Résultats dans code/modeles/resultats/v5_ponts/.
- Le « sans » redonne bien les chiffres de v3 sans Tempo (1,62 / 1,70 / 1,55 %) : comparaison fiable.

### Chiffres (moyenne de 3 graines, MAPE)
| | sans est_pont | avec est_pont | RTE J-1 |
|---|---|---|---|
| valid 2024 | 1,63 % | 1,57 % | 2,84 % |
| test 2025 | 1,70 % | 1,65 % | 2,81 % |
| test 2025 réentraîné 2012-2024 | 1,55 % | 1,49 % | |
| ponts 2024 (2 jours) | 6,85 % | 1,69 % | |
| ponts 2025 (5 jours) | 4,93 % | 2,00 % | |
| autres jours ouvrés 2024 / 2025 | 1,53 / 1,56 % | 1,49 / 1,54 % | |
- Biais sur les ponts : 2024 +2,71 → +0,24 GW ; 2025 +1,89 → −0,49 GW.
- Par jour : 10/05/2024 +3,76 → +0,89 GW ; 02/05/2025 +3,15 → +0,49 ; 10/11/2025 +3,01 → +0,35.
- Le gain est le même pour les 3 graines (aucune graine « avec » n'est moins bonne qu'une graine « sans »).

### Problèmes et limites
1. Seulement 7 jours de pont en 2024-2025 : le gain sur les ponts est net, mais le chiffre est fragile.
2. Le 26/12/2025 (lendemain de Noël) est moins bien prévu avec est_pont (−0,34 → −1,66 GW) : ce pont-là
   ressemble aux fêtes de fin d'année, pas à un pont de mai.
3. Le modèle « avec » utilise plus d'arbres (3 407 contre 2 430, arrêt sur 2024) : une petite partie du
   gain sur les autres jours vient peut-être de là, pas seulement des ponts.
4. Calculé dans le cloud avec le cache de la base, où est_pont a été ajouté à partir des 46 dates de Neon
   (le cloud ne se connecte pas directement à Neon). Sur le PC, le script relit Neon si le cache n'a pas la colonne.

### Suite
- Proposer au groupe d'ajouter est_pont à LightGBM et XGBoost (même colonne de la vue) pour rester à égalité.

## 2026-12-06 (soir) · Diapos « conso régionale + ponts »

### Ce qui a été fait
- 4 diapos Beamer (même style que les diapos base de données) : `rapport/diapos-regions-et-ponts.tex/.pdf`
  + texte à dire `rapport/diapos-regions-et-ponts-oral.md`.
- 2 nouvelles figures : `g13_conso_par_region_2025.png` (script `g13_conso_par_region.py`, lit
  `code/modeles/resultats/regions/conso_par_region_2025.csv`, sinon la vue `v_conso_zones` de Neon) et
  `g14_ponts_avec_sans_est_pont.png` (script `g14_ponts_avec_sans.py`, lit `v5_ponts/ponts_par_jour.csv`).

### Chiffres nouveaux
- Conso moyenne 2025 : France 50,7 GW = somme des 12 régions. Île-de-France 7,5 GW (15 %), Auvergne-Rhône-Alpes
  7,1 GW (14 %), Centre-Val de Loire 2,0 GW (4 %).
- Rapport hiver (janv.-févr.) / été (juil.-août) : Île-de-France ×1,74, Bretagne ×1,70, Provence ×1,20,
  Occitanie ×1,32 : le chauffage électrique pèse beaucoup plus au nord.
- Ponts, erreur RTE J-1 (prévu − réel, moyenne du jour) : 10/05/24 −0,90 GW, 16/08/24 +0,35, 02/05/25 −0,38,
  09/05/25 −1,56, 30/05/25 −0,58, 10/11/25 +0,70, 26/12/25 −1,82. RTE gère déjà les ponts : CatBoost sans
  `est_pont` faisait pire que RTE sur 5 des 7 ponts.
- Avec `est_pont`, l'erreur baisse sur 5 ponts sur 7 ; le 09/05/2025 passe de +1,09 à −1,22 GW (même
  ampleur, signe inversé) et le 26/12/2025 se dégrade (−0,34 → −1,66 GW).

### Problèmes
- Le cloud ne se connecte pas à Neon en direct : les moyennes régionales ont été lues par le connecteur Neon
  (lecture seule) et gardées dans un petit CSV pour que la figure se refasse sans Neon.
- Retouches (18 h 20, demandées par maxou) : diapo « ponts + figure g14 » supprimée (définition du pont reportée
  dans le sous-titre de la diapo résultats) ; plus de référence au sujet comme justification (« pour pouvoir
  montrer la France ou une région dans le tableau de bord ») ; figure g13 refaite en deux barres hiver / été
  par région avec « hiver = été × k » (l'ancien trait noir été → hiver n'était pas lisible). 3 diapos au lieu de 4.

## 2026-12-06 (soir, 2) · est_pont jugé par la validation sur 3 ans

### Ce qui a été fait
- maxou rappelle la règle du groupe : toute validation se fait sur 3 ans (plis 2022, 2023, 2024), pas sur 2024 seule.
- Script `code/modeles/catboost_v6_ponts_validation_3ans.py` (réutilise v3 et v5) : sans / avec `est_pont`,
  réglage fixe depth 6 l2 30, 3 plis × 3 graines = 18 entraînements (~13 min sur 4 cœurs). Entraînement sur la
  météo mesurée ; 2022-2023 notés avec la mesurée, 2024 avec la prévue (8 339 h). Résultats dans
  `code/modeles/resultats/v6_ponts_validation_3ans/` (par_pli.csv, resume.csv).

### Chiffres (MAPE, moyenne de 3 graines)
| | sans | avec |
|---|---|---|
| validation 3 ans (moyenne) | 2,199 % | 2,196 % |
| 2022 / 2023 / 2024 | 2,61 / 2,36 / 1,63 % | 2,59 / 2,42 / 1,57 % |
| ponts (7 jours : 3 en 2022, 2 en 2023, 2 en 2024) | 7,92 % | 3,02 % |
| autres jours ouvrés | 2,17 % | 2,20 % |
| biais ponts | +3,23 GW | +0,86 GW |
| RTE J-1 (moyenne 3 ans) | 2,52 % | |

### Conclusion et problème
- **Le gain global de 2024 (1,63 → 1,57 %) ne tient pas sur 3 ans** : 2,20 % dans les deux cas, 2023 est même
  un peu moins bon (+0,06 point). Juger sur 2024 seule donnait une conclusion trop optimiste : c'est exactement
  pour ça que le groupe valide sur 3 ans.
- Le gain sur les ponts, lui, est solide sur les 3 années (9,1 → 3,9 ; 7,8 → 3,5 ; 6,9 → 1,7 %).
- Diapo 3 et texte oral corrigés avec ces chiffres.
- Retouche (20 h 55, maxou) : diapo 3 simplifiée à l'essentiel (tableau 3 lignes : validation 3 ans, ponts, test 2025 ;
  2 chiffres clés). Détail par année, biais et limites déplacés dans le texte oral (« si on te demande »).

## 2026-12-06 (soir, 3) · Où sont les erreurs du modèle avec est_pont ? (validation 3 ans)

### Ce qui a été fait
- Script `code/modeles/catboost_v6b_ou_sont_les_erreurs.py` : modèle avec `est_pont`, plis 2022/2023/2024,
  moyenne de 3 graines, prévisions horaires gardées (`resultats/v6_ponts_validation_3ans/predictions_2022_2024.parquet`)
  + tableaux par type de jour, mois, heure, pires jours. MAPE 3 ans : 2,19 %.

### Chiffres
- Par année : 2022 2,57 % (biais +1,05 GW), 2023 2,41 % (+1,05 GW), 2024 1,55 % (−0,26 GW).
  Biais mensuel 2022 : +1,7 GW en octobre, +2,6 en novembre, +3,8 en décembre (début de la sobriété).
- Par type de jour (MAPE CatBoost / RTE J-1, part de l'erreur / part des heures) :
  jour ouvré normal 2,08 / 2,24 % (62 % / 62 %) ; week-end 2,10 / 2,92 % (25 % / 28 %) ;
  fêtes de fin d'année ouvrées 3,69 / 2,63 % (5,1 % / 2,6 %) ; veille ou lendemain de férié 3,19 / 2,46 % (4,4 % / 3,2 %) ;
  férié 2,68 / 4,24 % ; pont 3,11 / 2,71 %.
- Par mois : décembre 3,21 % (15 % de l'erreur), novembre 2,78, avril 2,76 ; juillet 1,38 %.
- Les 5 % de pires jours = 16 % de l'erreur. Les 25 pires jours : surtout décembre 2022 (fêtes + sobriété, +4 à +6 GW)
  et mars 2023 (grèves contre la réforme des retraites ?, +4 GW ; cause non vérifiée).

### Conclusion
1. Le plus gros morceau est la rupture de 2022-2023 (sobriété) : surestimation de +1 GW en moyenne ces deux années ;
   un modèle entraîné avant ne l'a jamais vue. Limite déjà connue (R14), pas un défaut corrigeable par une variable calendrier.
2. Jours autour des fériés et semaine de Noël : seuls types de jour où CatBoost est moins bon que RTE (piste comme `est_pont`).
3. Le reste (87 % de l'erreur) est diffus : jours ouvrés et week-ends ordinaires, surtout en hiver.
- Retouche diapo 2 : ligne « 15 % + 14 % » retirée (la figure ne montre plus les parts).

## 2026-12-09 · Travail CatBoost poussé sur le dépôt du groupe

### Ce qui a été fait
- Demande annulée d'abord : retirer le score 2025 des scripts CatBoost (drapeau unique avant le test final de janvier).
  Arrêtée par maxou avant toute modification ; les scripts sont restés tels quels.
- État de main avant : aucun script CatBoost (pas de `code/modeles/` ni `code/graphiques/`).
- Un seul commit sur main, `7bb56e5` « CatBoost : scripts v0 à v6, résultats légers et graphiques » (auteur maximevds) :
  13 scripts de modèles (`commun.py`, `catboost_v0` à `v6b`), 18 scripts de graphiques, 34 figures,
  45 fichiers de résultats CSV/JSON, `.gitignore` (+ `catboost_info/`), `journal/maxou.md` (entrée du jour ajoutée, règle du groupe).
- Exclus volontairement : modèles `.cbm` (jusqu'à 19 Mo), prédictions `.parquet`, `catboost_info/`, `__pycache__` (tout se régénère).

### Problèmes rencontrés
- Le PC n'avait qu'une partie des scripts (v2 et v3 absents, alors que v4, v5 et v6 importent v3) : la source
  complète était le dossier partagé. Les fichiers manquants ont aussi été copiés dans `POWER\code\` sur le PC (sans écraser l'existant).
- Quelqu'un a poussé entre-temps (`01befb2`, conso et météo régionales) : commit replacé par-dessus (rebase), aucun conflit.

### Reste
- Non commités, comme demandé : `code/donnees/05`, `06`, `07`, `12_ajouter_ponts.py` et `donnees/schema_power.sql` modifié.
- Les scripts v2 à v5 calculent toujours un score sur 2025 (à neutraliser avant le test final).

## 2026-12-09 (suite) · 2025 caché à tous les scripts jusqu'au test final

### Pourquoi
- L'année 2025 (test) a été regardée plusieurs fois par habitude (v0 à v5 affichaient un score 2025 à chaque lancement).
  Aucun choix n'a été fait dessus, mais plus on la regarde, moins le test final de janvier est honnête.

### Ce qui a été fait
- Interrupteur unique `TEST_FINAL = False` dans `code/modeles/commun.py`. Tant qu'il vaut False :
  `charger_base()` coupe la base au 31/12/2024 (113 977 h au lieu de 122 736 ; le cache garde tout),
  `decouper()` ne renvoie plus de partie « test ».
- v3, v4, v5 : tournent sans 2025 (plus de score test ni de réentraînement 2012-2024 noté sur 2025).
- v0, v1, v2 (incertitude, options, Optuna, robustesse) : n'ont de sens que sur 2025, ils s'arrêtent avec un message.
- v6 et v6b (validation 3 ans) : inchangés, ils n'utilisaient déjà pas 2025.
- Graphiques : g05, g07, g09, g11 bloqués ; g08 passé sur 2024 ; g01 à g04 (description de la conso, pas de score)
  gardent 2025 via `voir_2025=True` ; `tout_tracer.py` continue quand une figure est bloquée.

### Vérification (copie de travail, réglages réduits)
- Sans test final : v3, v4, v5 tournent, 0 ligne affichée contenant 2025 ; v0 s'arrête avec le message.
- Avec `TEST_FINAL = True` : v3, v4, v5 recalculent bien 2025 comme avant.
- `tout_tracer.py` : g05, g07, g09 sautés avec le message, les autres figures produites.

### Limite (franchise)
- Ce n'est pas un coffre-fort : le cache parquet contient toujours 2025 et les anciens CSV de résultats aussi.
  L'interrupteur évite de le regarder par réflexe, il ne remplace pas la discipline du groupe.
- Les scripts LightGBM et XGBoost ne passent pas par `commun.py` : non protégés.

## 2026-12-14 · CatBoost noté avec la météo prévue ECMWF (TIGGE) sur les 3 années de validation (v7)

### Données
- Les 5 parts TIGGE du groupe sont sur le dépôt. Fusion refaite avec le script du groupe
  (`hugo_get_forecast.py --fusion`, 38 mois de runs, rien ne manque) : 01/01/2022 → 31/12/2024, 26 304 h,
  12 régions + France, heure UTC. Seules 5 h vides (31/12/2024 soir, faute du run du lendemain).
  Fichier : `donnees/meteo_prevue_tigge/meteo_prevue_tigge_horaire.parquet` (+ `etat_meteo_tigge.txt`).
- Contrôle de l'heure : l'écart à la mesurée est minimal sans décalage (0,79 °C ; 1,08 °C décalé d'1 h) → UTC correct.
- **Biais froid** : prévue − mesurée = −0,62 °C en moyenne, stable (−0,59 / −0,65 / −0,63 en 2022/2023/2024),
  plus fort vers 18 h UTC (−1,0 °C) et au printemps (−0,9 °C). Sur 2024, TIGGE fait 0,81 °C d'erreur contre 0,48 °C pour Open-Meteo.
- Dans Neon, `meteo_prevue` ne contient toujours que l'Open-Meteo 2024-2025 (table pas touchée).

### Protocole (script `code/modeles/catboost_v7_meteo_prevue_3ans.py`)
- Même chose que v6 : 36 variables (avec `est_pont`), depth 6, l2 30, plis 2022 / 2023 / 2024, 3 graines, moyenne.
- Entraînement sur la météo mesurée ; seule la météo des années notées change. Mêmes heures pour tous les essais.
- Essai C : biais moyen par mois × heure retiré, estimé sur les années précédentes seulement (2023 ← 2022, 2024 ← 2022-2023) ;
  impossible pour 2022, donc C est comparé sur 2023-2024.

### Résultats (MAPE, moyenne de 3 graines ; écart entre graines ≈ 0,04 point)
| Essai | 2022 | 2023 | 2024 | Moyenne 3 ans | Moyenne 2023-2024 |
|---|---|---|---|---|---|
| A. météo mesurée (optimiste) | 2,59 | 2,42 | 1,47 | 2,16 | 1,95 |
| B. météo prévue TIGGE | 3,23 | 3,19 | 1,84 | **2,75** | 2,51 |
| C. prévue TIGGE corrigée du biais | – | 2,47 | 1,66 | – | **2,06** |
| RTE J-1 | 1,98 | 2,73 | 2,86 | 2,52 | 2,79 |
- Biais moyen de CatBoost (prévu − réel) : A +0,61 GW, B +1,00 GW sur 3 ans ; C +0,34 GW sur 2023-2024 (A +0,40, B +0,77).
- Ponts 2023-2024 : A 2,57 %, B 3,40 %, C 2,74 %.

### Lecture
- La météo mesurée rendait le score trop beau de 0,6 point. Avec la météo prévue brute, CatBoost est **moins bon que RTE**
  sur la moyenne 3 ans (2,75 contre 2,52) ; il ne bat RTE qu'en 2024.
- Une grosse partie de la perte vient du biais froid de TIGGE, pas du hasard de la prévision : en le retirant (sans regarder
  l'année notée), on revient à 0,1 point de la météo mesurée et on bat RTE en 2023 et en 2024.
- 2022 reste l'année difficile (sobriété, +1 GW même avec la mesurée) et ne peut pas être corrigée.

### Problèmes rencontrés
- La fusion TIGGE présente sur le dépôt (`donnees/conso_regionale/meteo_prevue_tigge_regionale.parquet`, 09/12) s'arrête
  au 12/11/2024 : faite avant les deux dernières parts. Refaite au complet.
- Limite déjà présente depuis v3 : le nombre d'arbres est choisi par arrêt anticipé sur l'année notée (léger optimisme, identique pour tous les essais).
- Run fait dans le cloud (le cache parquet n'a pas `est_pont` : ajouté depuis les 46 dates de ponts de Neon).

## 2026-12-15 · Diapos « CatBoost noté avec la météo prévue » + indicateurs complets

- 2 diapos Beamer `rapport/diapos-meteo-prevue.tex/.pdf` + texte d'oral `diapos-meteo-prevue-oral.md`.
  Figures `code/graphiques/g15_meteo_prevue_tigge.py` : g15 (MAPE par année, 4 barres) et g16 (biais de la température prévue par mois et par heure).
- v7 relancé (mêmes réglages, mêmes résultats au millième) pour calculer tous les indicateurs habituels, CatBoost et RTE :
  `resultats/v7_meteo_prevue_3ans/indicateurs.csv` (MAPE, MAE, RMSE, R², biais, pire heure, pire jour) ; prédictions des 3 graines gardées.

| 2022-2024 | MAPE | MAE | RMSE | R² | Biais | Pire heure | Pire jour |
|---|---|---|---|---|---|---|---|
| CatBoost, météo mesurée | 2,16 % | 1,10 GW | 1,45 GW | 0,981 | +0,61 GW | 8,7 GW | 5,9 GW |
| CatBoost, météo prévue | 2,75 % | 1,42 GW | 1,87 GW | 0,968 | +1,00 GW | 9,7 GW | 6,2 GW |
| RTE J-1 | 2,52 % | 1,26 GW | 1,60 GW | 0,976 | −0,95 GW | 8,8 GW | 5,1 GW |

| 2023-2024 | MAPE | MAE | RMSE | R² | Biais | Pire heure | Pire jour |
|---|---|---|---|---|---|---|---|
| CatBoost, météo mesurée | 1,95 % | 0,98 GW | 1,27 GW | 0,984 | +0,40 GW | 6,4 GW | 4,3 GW |
| CatBoost, météo prévue | 2,51 % | 1,29 GW | 1,70 GW | 0,970 | +0,77 GW | 9,3 GW | 5,8 GW |
| CatBoost, prévue corrigée | 2,06 % | 1,05 GW | 1,37 GW | 0,981 | +0,34 GW | 6,7 GW | 4,2 GW |
| RTE J-1 | 2,79 % | 1,38 GW | 1,72 GW | 0,971 | −1,14 GW | 8,2 GW | 5,0 GW |

- Pire heure / pire jour : la plus grande des années (moyenne des 3 graines). Pire jour CatBoost 2022-2024 : 19/12/2022 (vague de froid + sobriété).
- Point à vérifier : la pire heure de RTE (8,8 GW, 03/06/2022 4 h) ressemble à une valeur aberrante de la prévision RTE.
- Retouches demandées par maxou (15/12) : R² et biais retirés des tableaux des diapos, phrases sous les tableaux retirées,
  en-têtes « météo mesurée / météo prévue ».
- Objection de maxou : « un écart de 0,6 °C ne règle que la moyenne, pas chaque jour ». Vérifié : la correction n'est pas
  une constante (une valeur par mois × heure, 288 valeurs), mais elle ne corrige que la partie systématique. Sur la
  température France : biais −0,64 → −0,03 °C ; erreur moyenne d'une heure 0,80 → 0,54 °C ; erreur moyenne d'un jour
  0,69 → 0,35 °C ; jours à plus de 1 °C d'erreur : 157 → 21 sur 2023-2024. L'écart-type jour à jour (≈ 0,45 °C), qui
  vient de l'erreur propre à chaque prévision, ne bouge pas : c'est la limite, maintenant écrite sur la diapo 2.


## 2026-12-15 · Comparaison des protocoles de validation LightGBM et CatBoost

- Lu `train_lightgbm.py`, mode `METEO=tigge` (version du 15/12).
- Ce qu'il fait : entraînement ≤ 2023 avec la météo prévue TIGGE en 2022-2023 (mesurée avant) ; **validation sur 2024 seule**,
  arrêt anticipé sur 2024 (la même année que celle notée) ; trous TIGGE comblés par Open-Meteo (2024) ou par la **mesurée**
  (01/2022, 08/2022, 01/2023). Réglage des hyperparamètres fait le 24/11 en validation sur 3 ans, mais en météo mesurée.
- Chiffres affichés : 2024 seule, MAE 808 MW contre RTE 1 428 MW. Pas de MAPE, pas de moyenne 3 ans en TIGGE.
- Point d'attention commun : avec CatBoost, 2024 est l'année la plus favorable (TIGGE 1,84 % contre RTE 2,84 %) alors que sur 3 ans
  CatBoost TIGGE fait 2,75 % contre RTE 2,52 %. Montrer 2024 seule renverse la conclusion face à RTE.
- Autre écart avec CatBoost v7 : LightGBM s'entraîne sur la prévue (2022-2023), CatBoost sur la mesurée.

## 2026-12-15 (soir) · Diapo « météo prévue, validation 2024 »

- 1 diapo `rapport/diapo-meteo-prevue-2024.tex/.pdf` + oral `diapo-meteo-prevue-2024-oral.md`, demandée sur 2024 seule.
  Aucun nouveau calcul : chiffres de v7 (année 2024, 3 graines, 8 779 h).
- 2024 : prévue brute 1,84 % / MAE 0,92 GW / RMSE 1,20 GW / pire heure 5,4 GW / pire jour 2,9 GW ;
  prévue corrigée 1,66 % / 0,83 / 1,08 / 4,7 / 3,4 GW ; RTE J-1 2,86 % / 1,43 / 1,77 / 8,2 / 5,0 GW.
- La correction améliore tout sauf le pire jour (23/12/2024 : 2,9 → 3,4 GW) : écrit sur la diapo.
- Note discrète en bas de diapo : sur 2022-2024 avec la prévision brute, CatBoost 2,75 % contre RTE 2,52 %.


## 2026-12-28 · CatBoost v8 : consignes communes de comparaison des trois modèles

- **Demande :** appliquer à CatBoost les consignes du dépôt (`journal/consignes_comparaison_equipe.md`, 25/12) et dire si elles sont justes.
  Détail et avis : `rapport/consignes-comparaison-avis-et-resultats.md`.
- **Fait :** `catboost_v8_consignes_communes.py` importe la préparation du LightGBM officiel (33 variables, TIGGE + Open-Meteo,
  entraînement compris). Heures retrouvées à l'identique : 7 243 / 8 016 / 8 025 h TIGGE, 759 h Open-Meteo, 8 783 h notées en 2024.
  Contrôle : LightGBM relancé redonne ses scores publiés. 2025 non lue.
- **2024, arrêt anticipé sur 2024 (§ 2) :** CatBoost MAE 795 MW, RMSE 1 039, MAPE 1,58 % ; LightGBM 786 / 1 022 / 1,57 % ;
  RTE 1 428 / 1 766 / 2,86 %. Écart CatBoost − LightGBM +10 MW, IC 95 % [−36 ; +57], Diebold-Mariano p = 0,68 : égalité.
- **Moyenne des deux modèles :** 753 MW, 1,50 %, mieux que LightGBM seul (p = 0,008).
- **Trois ans, validation emboîtée (§ 6), MAE 2022 / 2023 / 2024 / moyenne :** CatBoost 1 636 / 1 401 / 816 / 1 285 ;
  LightGBM 1 935 / 1 109 / 797 / 1 280 ; RTE 1 025 / 1 366 / 1 428 / 1 273. Aucun ne bat RTE en moyenne sur 3 ans.
- **Réglage (§ 6), 6 réglages essayés :** l2 = 3 au lieu de 30 retenu (1 306 → 1 285 MW, gagne avec les 3 graines).
  Sans effet ou moins bons : depth 4, depth 8, l2 100, rsm 0,6. À noter : avec l2 = 30, la graine 42 donnait 776 MW sur 2024,
  mais les deux autres 800 et 805. C'était de la chance, d'où l'intérêt de plusieurs graines.
- **Problèmes trouvés dans les consignes :** § 2 et § 6 contradictoires (arrêt anticipé sur l'année notée : LightGBM 2023 passe de
  967 à 1 109 MW en emboîté) ; signe du biais inversé entre le texte et `scores()` ; MAE ou RMSE selon le document ;
  `pont` = `est_pont` (doublon) ; `evt_energie` définie avec le bilan RTE 2024 ; TIGGE 2025 pas encore téléchargée.
- **Problème rencontré :** le nom de fichier demandé est aussi celui de l'export de novembre (`resultats/comparaison/`), qui a été
  écrasé pendant l'essai. Reconstruit depuis `catboost_v1_predictions.parquet` (MAE 740,26 MW retrouvée) ; v8 a son propre dossier.
- **Limite :** pas de comparaison à trois, XGBoost n'a pas encore rendu de fichier au format commun.


## 2026-12-30 · Ce journal mis sur le dépôt du groupe

- **Fait :** ce journal est ajouté au dépôt (`rapport/journal-essais-et-problemes.md`) pour servir à écrire le rapport.
- **Attention pour le rapport :** les essais de novembre à début décembre (v0 à v5) donnent des scores 2025 et souvent la météo
  mesurée. Ils racontent la démarche mais ne se comparent pas à v8. Pour les résultats, prendre l'entrée du 28/12.
- **À savoir :** les scripts v8 cités le 28/12 ne sont pas encore sur le dépôt.
- **Reste :** fichier XGBoost au format commun, TIGGE 2025 pour le test final, trois points des consignes à trancher (voir 28/12).
