# Journal de bord : Momo

## 2026-11-17 : LightGBM relancé sur la base mise à jour (événements + Tempo)

- **Objectif** : recharger `v_base_modele` après l'ajout des événements exceptionnels et des jours Tempo, adapter l'encodage des catégories, relancer LightGBM et refaire les 6 figures.
- **Ce qui a été fait** :
  - Base rechargée : 122 736 lignes, 39 colonnes, 2012 → 2025. Nouvelles colonnes : `tempo_couleur` (texte) + `tempo_bleu/blanc/rouge` (0/1), et 9 colonnes `evt_*` (entiers 0 à 3 : sanitaire, énergie, géopolitique, social, réglementaire, sport, météo, choc national, imprévisible).
  - Constats : Tempo vide de 2012 à septembre 2014 (19 % des lignes) ; `conso_mw` n'a plus de valeur vide (14 avant) ; `prevision_j1_mw` a toujours 14 vides. Avec pandas 3, les textes arrivent en dtype `str`, que LightGBM refuse.
  - `train_lightgbm.py` modifié : toute colonne texte → `fillna("aucun")` → `category` sur tout le DataFrame avant le découpage (pas de one-hot) ; assert qu'aucune colonne texte ne reste ; `tempo_bleu/blanc/rouge` exclues (doublons de `tempo_couleur`) ; `prevision_j_mw` exclue.
  - Exclues par la règle des 48 h : `tempo_couleur` (publiée vers 10 h 30 la veille, et choisie d'après une prévision de conso) et `evt_imprevisible` (attentats). Variante `VARIANTE=avec_tempo` pour les tester quand même.
  - Ajout du R² et du biais ; scores et figures sur les seules heures où conso et prévision RTE existent (8 783 h) ; figures renommées `lightgbm_01_semaines.png` … `lightgbm_06_erreurs.png`, ordre de la convention (02 = par mois, 03 = par heure).
  - Mêmes paramètres qu'avant. Trois entraînements : version retenue, contrôle sans `evt_*` ni Tempo, variante avec Tempo.
- **Résultat** : Marche. Les colonnes d'événements font passer la MAPE de 2,39 % à 1,87 % et corrigent le biais (+782 → −144 MW). LightGBM bat RTE tous les mois de 2024, hiver compris. Mais l'arrêt anticipé ne se déclenche plus (3 000 arbres atteints) et l'écart train / validation grandit (RMSE 497 contre 1 251 MW).
- **Chiffres** (validation 2024, 8 783 h) :
  - Retenu (34 variables) : MAE 952 MW, RMSE 1 251 MW, R² 0,9843, MAPE 1,87 %, biais −144 MW, 3 000 arbres (pas d'arrêt), RMSE train 497 MW.
  - Contrôle sans `evt_*` ni Tempo (26 variables) : MAE 1 232 MW, RMSE 1 675 MW, R² 0,9718, MAPE 2,39 %, biais +782 MW, arrêt à 1 454 arbres, RMSE train 741 MW.
  - Avec Tempo et `evt_imprevisible` (hors règle) : MAE 913 MW, RMSE 1 194 MW, R² 0,9857, MAPE 1,80 %, biais −128 MW, 3 000 arbres.
  - RTE J-1 : MAE 1 428 MW, RMSE 1 766 MW, R² 0,9687, MAPE 2,86 %, biais −1 146 MW. Naïve 7 j : MAPE 6,09 %.
  - Importance (gain), version retenue : lag_168h 59 %, lag_48h 23 %, temperature_c 6 %, heure 3 %, est_jour_ouvre 3 %. Les `evt_*` ont un gain faible (< 0,3 %) alors qu'ils changent nettement le score.
  - Durée : environ 12 min par entraînement, 9 min pour lire la base sur Neon.
- **Suite** :
  - Le gain vient sans doute de `evt_energie` et `evt_geopolitique`, à 1 en continu depuis 2022 : ils jouent le rôle d'un indicateur « après 2022 », ce qui corrige le biais. À confirmer en les retirant un par un.
  - Tempo n'apporte que 0,07 point de MAPE et viole la règle des 48 h : on le laisse de côté.
  - Monter `n_estimators` ou le learning_rate pour retrouver un arrêt anticipé, puis tester num_leaves 31 / min_child_samples 100 contre le sur-apprentissage.
  - Vérifier avec l'équipe comment `evt_meteo` a été daté (vigilance annoncée à l'avance, ou périodes constatées après coup ?).

## 2026-11-17 : quelle colonne evt_* fait gagner LightGBM ?

- **Objectif** : savoir d'où vient le gain de MAPE (2,39 % → 1,87 %) obtenu en ajoutant les colonnes `evt_*`.
- **Ce qui a été fait** : même préparation et mêmes paramètres que `train_lightgbm.py`, early stopping sur 2024. Un modèle de base sans aucun `evt_*`, puis la base + un seul `evt_*` à la fois (8 essais, `evt_imprevisible` toujours exclu), puis la base + `evt_energie` et `evt_geopolitique` ensemble. Scores sur les 8 783 heures communes avec RTE. Pour aller vite, pas d'évaluation sur le train pendant l'entraînement.
- **Résultat** : Marche. Tout le gain vient de `evt_energie` ou de `evt_geopolitique` : chacun seul suffit, et les deux ensemble n'apportent rien de plus. Ces deux colonnes valent 1 sans interruption depuis 2022 (fév. 2022 pour la géopolitique, oct. 2022 pour l'énergie), donc pendant toute la validation 2024 : elles servent d'indicateur « période après 2022 » et corrigent le biais dû à la baisse de la conso. Les autres `evt_*` ne changent rien ; `evt_sport` et `evt_choc_national` ne sont même jamais utilisés (scores identiques à la base) ; `evt_sanitaire` dégrade légèrement.
- **Chiffres** (validation 2024) :

  | Ajout à la base | MAE (MW) | RMSE (MW) | R² | MAPE | Biais (MW) | Arbres |
  |---|---|---|---|---|---|---|
  | aucun | 1 232 | 1 675 | 0,9718 | 2,39 % | +782 | 1 454 |
  | evt_sanitaire | 1 258 | 1 716 | 0,9704 | 2,43 % | +824 | 763 |
  | evt_energie | 928 | 1 217 | 0,9851 | 1,83 % | −194 | 2 436 |
  | evt_geopolitique | 936 | 1 245 | 0,9844 | 1,85 % | −100 | 1 597 |
  | evt_social | 1 231 | 1 674 | 0,9719 | 2,38 % | +789 | 1 018 |
  | evt_reglementaire | 1 229 | 1 670 | 0,9720 | 2,38 % | +778 | 1 039 |
  | evt_sport | 1 232 | 1 675 | 0,9718 | 2,39 % | +782 | 1 454 |
  | evt_meteo | 1 236 | 1 680 | 0,9716 | 2,39 % | +787 | 1 312 |
  | evt_choc_national | 1 232 | 1 675 | 0,9718 | 2,39 % | +782 | 1 454 |
  | energie + geopolitique | 932 | 1 227 | 0,9849 | 1,84 % | −179 | 2 740 |

  Durée : 11 à 31 s par entraînement sans évaluation sur le train, contre environ 12 min avec : c'est le suivi du RMSE train à chaque arbre qui coûtait le temps.
- **Suite** :
  - Le gain est légitime (la crise énergétique et la guerre sont connues à l'avance), mais il faut le présenter honnêtement : c'est un **indicateur de régime**, appris sur seulement 2 ans (2022-2023), et non l'effet d'un événement précis. Il suppose que 2025 reste dans le même régime.
  - Garder un seul des deux (`evt_energie` donne le meilleur score) pour simplifier ; retirer `evt_sport`, `evt_choc_national` et `evt_sanitaire`, qui n'apportent rien.
  - Comparer avec l'autre piste prévue contre le biais : `sample_weight` sur les années récentes, sans `evt_*`.
  - Dans `train_lightgbm.py`, calculer la courbe RMSE train après coup (prédictions par paliers d'arbres) au lieu de l'évaluer à chaque itération, pour passer de 12 min à moins d'une minute.
  - Prévenir l'équipe (XGBoost, CatBoost) : sans `evt_energie` ou `evt_geopolitique`, la comparaison entre modèles ne sera pas équitable.

## 2026-11-17 : chercher les couleurs Tempo manquantes (2012 → août 2014)

- **Objectif** : remplir les 19 % de lignes où Tempo est vide dans `v_base_modele` (du 31/12/2011 au 31/08/2014).
- **Ce qui a été fait** :
  - Lu `code/donnees/08_tempo.py` : il prend d'abord le calendrier Tempo d'éCO2mix (RTE), saison par saison, et se rabat sur jourtempo.fr (historique depuis le 01/09/2014 seulement).
  - Retéléchargé à la main les fichiers éCO2mix des saisons 2011-2012, 2012-2013, 2013-2014 et 2014-2015 (`downloadCalendrierTempo?season=aa-bb`) : réponses correctes, un .xls tabulé par saison.
  - Compté les couleurs par saison et comparé la saison 2014-2015 à la base (jour Tempo de 6 h à 6 h, heure de Paris).
  - Recherche web d'une autre source (data.gouv.fr, jourtempo, sites de comparateurs, forums).
- **Résultat** : Ne marche pas. Les fichiers éCO2mix d'avant septembre 2014 sont complets en dates mais contiennent **uniquement des jours BLEU** (0 blanc, 0 rouge), ce qui est impossible : une saison compte 22 rouges et 43 blancs. Ce sont des fichiers vides de sens, à ne surtout pas utiliser. Explication probable : avant le 1er septembre 2014, c'est EDF qui fixait les couleurs ; RTE ne les publie que depuis. Aucune source ouverte trouvée pour les vraies couleurs de 2012 à 2014.
- **Chiffres** :
  - éCO2mix : 2011-2012 = 366 bleus, 2012-2013 = 365 bleus, 2013-2014 = 365 bleus ; 2014-2015 = 300 bleus, 43 blancs, 22 rouges, aucun rouge le week-end.
  - Saison 2014-2015 : 365 jours communs avec la base, 0 désaccord (la base est juste à partir de là).
- **Suite** :
  - Laisser Tempo vide avant septembre 2014 (catégorie « aucun » dans LightGBM), ou n'entraîner la variante Tempo qu'à partir de 2015.
  - De toute façon, `tempo_couleur` est exclue du modèle retenu (règle des 48 h) : ce manque ne change rien au modèle principal.
  - Prévenir le collègue qui a écrit `08_tempo.py` : son test « moins de 300 jours » laisserait passer ces fichiers tout bleus. Vérifier comment la base a fini vide sur cette période (filtre ajouté à la main ?).
  - Seule piste restante pour les vraies couleurs : demander les archives à EDF ou à la CRE.

## 2026-11-17 : Tempo décalé de 48 h

- **Objectif** : voir si une couleur Tempo qui respecte la règle des 48 h (couleur d'il y a 2 jours) aide le modèle.
- **Ce qui a été fait** : nouvelle variable `tempo_lag_48h` = `tempo_couleur` décalée de 48 h sur la grille horaire complète, en catégorie. Trois entraînements avec les paramètres de `train_lightgbm.py` (early stopping 2024) : modèle retenu sans Tempo, + Tempo décalé, + Tempo du jour (hors règle, pour référence). Scores sur les 8 783 h communes avec RTE.
- **Résultat** : Ne marche pas vraiment. Tempo décalé fait gagner 0,02 point de MAPE, mais le modèle ne s'en sert presque pas (gain d'importance arrondi à 0,0 %) : la petite différence vient sans doute du hasard de l'entraînement (sous-échantillonnage des lignes et colonnes), pas de Tempo. Même la couleur du jour, qui triche, ne fait gagner que 0,05 point.
- **Chiffres** (validation 2024) :
  - Sans Tempo : MAE 952 MW, RMSE 1 251 MW, R² 0,9843, MAPE 1,87 %, biais −144 MW, 2 999 arbres.
  - + Tempo décalé 48 h : MAE 938 MW, RMSE 1 233 MW, R² 0,9847, MAPE 1,85 %, biais −159 MW, 2 453 arbres, part du gain de Tempo 0,0 %.
  - + Tempo du jour (hors règle) : MAE 922 MW, RMSE 1 206 MW, R² 0,9854, MAPE 1,82 %, biais −144 MW, 2 985 arbres, part du gain de Tempo 0,7 %.
- **Suite** : Tempo abandonné, sous les deux formes. `lag_48h` et la température portent déjà l'information.

## 2026-11-17 : piste à voir, pondérer les années récentes (sample_weight)

- **Objectif** : corriger le biais dû à la baisse de la conso depuis 2022 sans passer par une étiquette posée à la main (`evt_energie` / `evt_geopolitique`).
- **Ce qui a été fait** : rien encore, piste notée. Constat de départ : en 2024, `evt_energie` et `evt_geopolitique` sont constants toute l'année ; ils ne disent au modèle que « on est après 2022 », ce qui baisse son niveau d'environ 0,8 GW.
- **Résultat** : non testé.
- **Chiffres** : aucun. Repères à battre : sans `evt_*` MAPE 2,39 % (biais +782 MW) ; avec `evt_energie` 1,83 % (biais −194 MW).
- **Suite** :
  - Donner plus de poids aux années récentes via `sample_weight` dans `fit` (par exemple un poids qui croît avec l'année, ou plus fort à partir de 2022), sans mettre l'année en variable (les arbres n'extrapolent pas).
  - Comparer trois versions : `sample_weight` seul, `evt_energie` seul, les deux ensemble.
  - Si `sample_weight` fait aussi bien, le préférer : il ne suppose pas que 2025 reste dans le même « régime » étiqueté.

## 2026-11-17 : LightGBM final (evt_energie seul) et lecture des 6 figures

- **Objectif** : refaire les figures avec les choix retenus (Tempo exclu, une seule colonne d'événement) et comprendre ce que dit chaque graphique.
- **Ce qui a été fait** :
  - `train_lightgbm.py` : ajout de `EVT_GARDES = {"evt_energie"}`, toutes les autres `evt_*` sont exclues ; Tempo reste exclu (règle des 48 h). 27 variables, mêmes paramètres.
  - Relance complète, 6 figures `figures/lightgbm_01` à `06` régénérées, plus des tableaux par mois, par heure, l'importance complète, les pires jours.
  - Analyse à part de l'erreur de la prévision RTE par année et par heure (2011 → 2025).
- **Résultat** : Marche. Le modèle garde le score de la version avec toutes les `evt_*`, avec 7 variables de moins.
- **Chiffres** (validation 2024, 8 783 h) :
  - LightGBM : MAE 949 MW, RMSE 1 252 MW, R² 0,9843, MAPE 1,87 %, biais −189 MW ; arrêt à 2 747 arbres ; RMSE train 542 MW.
  - RTE J-1 : MAE 1 428 MW, MAPE 2,86 %, biais −1 146 MW. Naïve 7 j : MAPE 6,09 %.
  - Importance (gain) : lag_168h 54,1 %, lag_48h 26,5 %, temperature_c 6,3 %, heure 3,6 %, est_jour_ouvre 3,1 %, moy_7j_48h 2,0 %, jour_semaine 2,0 %, jour_annee 0,9 % ; les 19 autres variables font moins de 0,25 % chacune (fin_annee 0,00 %, vacances_zone_a/b/c ≤ 0,02 %, est_weekend 0,03 %, mois 0,03 %). evt_energie : 0,16 % de gain alors qu'elle fait gagner 0,5 point de MAPE.
  - Par mois (MAE LightGBM / RTE, MW) : janv. 1 652 / 1 959, févr. 984 / 1 660, mars 988 / 1 353, avr. 1 190 / 1 611, mai 1 011 / 1 696, juin 557 / 1 302, juil. 534 / 1 257, août 706 / 912, sept. 662 / 1 256, oct. 687 / 1 117, nov. 1 187 / 1 373, déc. 1 228 / 1 652. LightGBM meilleur tous les mois ; ses pires mois : janvier, décembre, avril, novembre.
  - Par heure : LightGBM stable entre 805 (23 h) et 1 095 MW (7 h et 13 h). RTE très irrégulier : 2 411 MW à 0 h, 2 210 à 13 h, 2 008 à 20 h, 748 à 5 h. RTE est meilleur que LightGBM de 5 h à 9 h (ex. 868 contre 1 089 MW à 8 h).
  - Semaine 8-15 janv. : MAE LightGBM 1 978 / RTE 2 132 MW, biais −1 801 / −1 846 MW (vague de froid, les deux sous-estiment). Semaine 8-15 juil. : 396 / 1 350 MW.
  - Erreurs LightGBM : médiane −234 MW, 90 % entre −2 171 et +1 943 MW, 241 heures au-delà de 3 GW. Pires jours : 25/11/2024 (4 397 MW en moyenne), 09/01 (3 511), 18/01 (3 371), 10/05 (2 920).
  - RTE par année : MAPE autour de 1,5 % de 2012 à 2021, puis 1,98 % (2022), 2,73 % (2023), 2,86 % (2024), 2,81 % (2025) ; biais de −115 à −468 MW avant 2022, puis −1 131 MW (2023) et −1 146 MW (2024). Biais RTE à 0 h : −1 372 MW (2015) → −2 408 MW (2024) ; à 13 h : −487 → −2 167 MW.
  - RTE 2024 corrigé de son biais moyen : MAE 1 039 MW. Corrigé du biais propre à chaque heure : MAE 849 MW, MAPE 1,69 %, soit mieux que LightGBM.
- **Suite** :
  - Ne pas dire « LightGBM bat RTE » sans nuance : RTE a un biais systématique, par heure, qui a grossi depuis 2022 (0 h, 13-15 h, 20-21 h). Une fois ce biais retiré, RTE repasse devant. Ce n'est pas un simple décalage horaire (le problème 4 est à reformuler) : chercher avec l'équipe si la conso réelle et la prévision J-1 ont le même périmètre, ou si un changement d'usage (heures creuses, ballons d'eau chaude) explique ces heures.
  - Variables à retirer pour simplifier (gain quasi nul) : fin_annee, vacances_zone_a/b/c (garder nb_zones_vacances), est_weekend, mois ; puis vérifier que le score ne bouge pas.
  - Sur-apprentissage : RMSE train 542 contre 1 252 MW en validation, et la validation est presque plate dès ~1 000 arbres → tester num_leaves 31 et min_child_samples 100.
  - Grands froids (janvier) et pics au-dessus de 75 GW sous-estimés : enrichir la météo (température moyenne sur 24 h / 72 h, écart à la normale).
  - Regarder ce qui s'est passé le 25/11/2024.

## 2026-11-17 : biais horaire de la prévision RTE J-1, depuis quand ?

- **Objectif** : vérifier l'affirmation « RTE a un biais horaire depuis 2022, une fois retiré RTE descend à 1,69 % ».
- **Ce qui a été fait** : sur `v_base_modele` (heures où `prevision_j1_mw` existe), erreur = prévision RTE − réel, moyenne par heure de Paris et par année (2012-2025). Puis correction de la MAPE RTE 2024 en retirant ce biais heure par heure, estimé de deux façons : sur 2022-2023 (honnête) et sur 2024 lui-même (connaît les réponses).
- **Résultat** : Partiel. « Depuis 2022 » est à nuancer :
  - le motif selon l'heure existe depuis 2012 (RTE sous-estime la nuit et l'après-midi, surestime un peu vers 22 h) ;
  - ce qui change : tout le biais descend à partir de 2022, et fortement en 2023, surtout entre 13 h et 15 h ;
  - en 2024, l'écart entre les heures grandit aussi.
  Le 1,69 % est retrouvé, mais il corrige 2024 avec les erreurs de 2024 : ce n'est pas utilisable. La version honnête donne 1,81 %, un peu meilleure que notre LightGBM (1,87 %).
- **Chiffres** :
  - Biais moyen RTE par an (MW) : 2012 −240, 2013 −470, 2014 −450, 2015 −280, 2016 −190, 2017 −130, 2018 −400, 2019 −230, 2020 −120, 2021 −230, 2022 −570, 2023 −1 130, 2024 −1 150, 2025 −970.
  - Biais à 0 h : −1 280 MW (2012), −1 100 (2021), −1 870 (2023), −2 410 (2024). À 13 h : −290 (2012), −620 (2021), −1 720 (2023), −2 170 (2024).
  - Écart-type du biais selon l'heure : environ 380-490 MW de 2012 à 2023, 770 MW en 2024, 810 MW en 2025.
  - MAPE RTE 2024 : brute 2,86 % ; corrigée avec le biais 2022-2023 : 1,81 % ; corrigée avec le biais 2024 : 1,69 %.
- **Suite** :
  - Dans la présentation, remplacer 1,69 % par 1,81 % et dire qu'une bonne part de l'avance de LightGBM sur RTE vient de ce biais de RTE.
  - Chercher la cause du creusement à 13-15 h (hypothèse : solaire, autoconsommation) ; reste lié à la suspicion de décalage horaire dans `prevision_j1_mw` (problème ouvert n°4), à voir avec l'équipe.
  - Prévenir l'équipe pour que les 3 modèles comparent au même RTE.

## 2026-11-17 : comparaison avec les graphiques CatBoost et liste des pistes

- **Objectif** : comparer les 6 figures CatBoost du collègue aux figures LightGBM, et rassembler toutes les pistes d'amélioration dans un document.
- **Ce qui a été fait** : lecture des 6 figures CatBoost (semaines, MAPE par mois, MAPE par heure, importance SHAP, courbe d'apprentissage, erreurs) ; comparaison point par point avec LightGBM ; rédaction de `journal/pistes_et_comparaison.md` (pistes météo mesurée, froid, sur-apprentissage, biais RTE, comparaison, conventions à harmoniser, questions pour l'équipe).
- **Résultat** : Marche. Les deux modèles concordent sur RTE (biais −1,15 GW, mêmes pics à 0 h, 13-16 h, 20-21 h), sur le sur-apprentissage et sur la sous-estimation des pics. CatBoost est nettement meilleur et ne souffre pas en janvier, probablement grâce à ses températures lissées.
- **Chiffres** (lus sur les figures CatBoost) : RMSE validation 968 MW (LightGBM 1 252), entraînement 426 MW, arrêt à 3 106 arbres, biais −0,26 GW ; MAPE semaine de janvier 1,68 %, de juillet 1,08 % (RTE 2,87 % et 2,97 %) ; pire mois CatBoost mai (≈ 2,1 %), janvier ≈ 1,5 % ; importance SHAP : heure 14,4 %, temp_moy_24h 13,9 %, est_jour_ouvre 11,3 %, conso_lag_48h 10,7 %, conso_lag_168h 7,4 %, temperature_c 7,2 %, temp_moy_72h 6,1 %, evt_energie 5,6 %, evt_geopolitique 3,8 % ; familles : passé 21 %, météo 31 %, calendrier 37 %, Tempo et événements 10 %.
- **Suite** :
  - Ajouter à LightGBM `temp_moy_24h`, `temp_moy_72h`, `lag_336h`, puis la régularisation.
  - Passer l'importance de LightGBM en SHAP (le gain n'est pas comparable).
  - Harmoniser avec l'équipe : MAE en MW ou MAPE en %, couleurs par modèle (LightGBM et CatBoost sont tous deux en bleu), couleurs des familles, bornes des semaines, mêmes `evt_*`, Tempo exclu (règle des 48 h).
  - Demander au collègue ses variables exactes et son score global.

## 2026-11-17 : températures lissées 24 h / 72 h et importance SHAP

- **Objectif** : reprendre dans LightGBM les températures lissées qui marchent chez CatBoost, et mesurer l'importance avec SHAP comme lui pour pouvoir comparer.
- **Ce qui a été fait** :
  - `train_lightgbm.py` : ajout de `temp_moy_24h` et `temp_moy_72h` (moyenne glissante de `temperature_c` sur les 24 h / 72 h précédentes, heure courante incluse, sur la grille horaire complète, au moins 75 % d'heures présentes). 29 variables, mêmes paramètres.
  - Importance SHAP : `model.predict(X, pred_contrib=True)` (TreeSHAP natif de LightGBM, même méthode que le paquet `shap`), moyenne des |SHAP| sur la validation 2024, en % du total ; figure 04 refaite avec le total par famille. Le gain reste affiché dans la console.
- **Résultat** : Marche, gros gain. Mais l'arrêt anticipé ne se déclenche plus (3 000 arbres atteints) et la semaine de juillet se dégrade.
- **Chiffres** (validation 2024, 8 783 h) :
  - Avant / après : MAE 949 → 800 MW, RMSE 1 252 → 1 065 MW, R² 0,9843 → 0,9886, MAPE 1,87 → 1,58 %, biais −189 → −127 MW ; RMSE train 542 → 402 MW.
  - Par mois (MAE, MW) : janv. 1 652 → 1 350, déc. 1 228 → 1 093, nov. 1 187 → 918, avr. 1 190 → 881, juin 557 → 460 ; août 706 → 751 (seul mois en recul). MAPE par mois : janv. 2,09 %, mai 1,99 %, avr. 1,80 %, déc. 1,78 %, juil. 1,07 %.
  - Heures froides (< 5 °C, 739 h) : MAE LightGBM 1 322 MW, RTE 1 931 MW.
  - Semaine 8-15 janv. : MAE 1 978 → 1 506 MW, MAPE 2,05 % (CatBoost 1,68 %, RTE 2,87 %). Semaine 8-15 juil. : MAE 396 → 534 MW, MAPE 1,20 % (CatBoost 1,08 %, RTE 2,97 %).
  - Erreurs : 90 % entre −1 679 et +1 701 MW ; 149 heures au-delà de 3 GW (contre 241). Pires jours : 10/05 (3 480 MW), 09/01 (3 217), 28/01, 28/03.
  - SHAP (% du total) : lag_168h 20,5, lag_48h 14,3, temp_moy_24h 13,6, heure 10,7, evt_energie 8,6, est_jour_ouvre 7,4, temperature_c 5,3, jour_semaine 4,9, temp_moy_72h 3,5. Par famille : passé de la conso 35,8 %, calendrier 29,2 %, météo 26,2 %, événements 8,9 %. Avec le gain, les décalages faisaient 72 % : le gain exagère leur poids.
  - Contrôle : la MAPE de RTE par mois et par heure est identique à celle des figures CatBoost (ex. 4,91 % à 0 h, 3,95 % en mai) → les deux modèles sont bien évalués sur les mêmes heures.
- **Suite** :
  - Limite à signaler : `temp_moy_24h` / `72h` sont calculées sur la température **mesurée**, y compris les heures du lendemain qu'on cherche à prévoir. En conditions réelles, une partie de la fenêtre serait une prévision météo. Même réserve que pour `temperature_c`, en plus fort.
  - Retrouver un arrêt anticipé (plus d'arbres ou learning_rate plus haut) et tester la régularisation.
  - Comprendre pourquoi août et la semaine de juillet se dégradent.
  - Écart restant avec CatBoost (RMSE 968 contre 1 065 MW) : il a aussi `lag_336h` et `evt_geopolitique` ; à tester.

## 2026-11-17 : présentation commune LightGBM / CatBoost (Beamer)

- **Objectif** : une présentation qui compare LightGBM et CatBoost (ce qui est identique, ce qui diffère, hypothèses), explique pourquoi on bat RTE et liste les pistes.
- **Ce qui a été fait** : `Présentation/comparaison_modeles/comparaison_lightgbm_catboost.tex` (Beamer 16:9, style des présentations du groupe : bandeau gris, titre sur fond bleu), 17 diapos, avec `figures/` (6 figures LightGBM + 6 figures CatBoost converties en PNG). Installation de Tectonic (Homebrew) pour compiler en local ; vérification visuelle de chaque page.
- **Résultat** : Marche. PDF de 17 pages sans erreur. Corrigé en route : police trop grande (11 → 10 pt), figures trop hautes, guillemets, « °C » et « œ » mal rendus par Tectonic.
- **Chiffres** : aucun nouveau (reprend les entrées précédentes).
- **Suite** : compléter la MAE, le R² et la MAPE globales de CatBoost (marqués n. c.) ; ajouter XGBoost quand ses figures seront prêtes ; harmoniser MW / % et les couleurs entre modèles.

## 2026-11-18 : présentation courte à trois modèles (XGBoost, LightGBM, CatBoost) et tableau de bord

**Objectif** : raccourcir la présentation, y intégrer les résultats XGBoost et la présentation du tableau de bord, avec des apparitions progressives.

**Ce qui a été fait**
- Figures XGBoost extraites du PDF reçu (semaines, MAE par heure, importance, apprentissage) dans `Présentation/comparaison_modeles/figures/xgboost_*.png`.
- Nouveau fichier `comparaison_trois_modeles.tex` : 12 diapos (53 étapes d'apparition), style Beamer de l'équipe. Comparaison seulement sur les indicateurs communiqués ; R² retiré.
- Dashboard repris en 2 diapos (architecture, trois pages).
- Notes détaillées complétées dans `journal/pistes_et_comparaison.md` (sections 8 à 10).

**Résultat** : PDF compilé avec tectonic, dernière étape de chaque diapo vérifiée visuellement.

**Chiffres (validation 2024)** : XGBoost MAE 1 254 MW, MAPE 2,43 %, biais +838 MW ; LightGBM MAE 800 MW, MAPE 1,58 % ; CatBoost RMSE 968 MW ; RTE MAE 1 428 MW, MAPE 2,86 %.

**Suite** : vérifier la « météo prévue » annoncée par XGBoost ; ajouter `evt_energie` et températures lissées à XGBoost ; importance SHAP pour XGBoost.

## 2026-11-18 : ajout des diapos SHAP, Tempo et météo à la présentation

**Objectif** : intégrer les diapos reçues (SHAP sur CatBoost, Tempo retiré, météo mesurée / prévue) à la présentation à trois modèles.

**Ce qui a été fait** : figures SHAP extraites du PDF (`figures/shap_cascade_10janvier.png`, `figures/shap_natif_vs_shap.png`) ; 4 diapos ajoutées dans `comparaison_trois_modeles.tex` (Tempo après le cadre, SHAP avant et après l'importance, météo après « Pourquoi on fait mieux que RTE »), avec apparitions progressives ; encadré XGBoost « météo prévue » relié à la diapo météo.

**Résultat** : 16 diapos (70 étapes), compilées, nouvelles diapos vérifiées visuellement. Reste un débordement de 3 pt sur la diapo SHAP, invisible.

**Chiffres** : aucun nouveau.

**Suite** : évaluer LightGBM sur la météo prévue 2024 (Open-Meteo) pour une comparaison équitable avec RTE.

## 2026-11-18 : planning, difficultés et répartition des rôles dans la présentation

**Objectif** : ajouter à la présentation le diagramme de Gantt mis à jour, une diapo sur les difficultés et une diapo « qui a fait quoi ».

**Ce qui a été fait**
- Diapo « Qui a fait quoi » (2e) : Hugo météo → Momo LightGBM, Maxime CatBoost + SHAP, Yassine XGBoost → Amine tableau de bord.
- Diapo « Les difficultés rencontrées » : données (prévisions météo archivées payantes en grande quantité, archive ECMWF à télécharger pendant des semaines, Tempo absent avant 2014, base modifiée en cours de route), LightGBM (colonnes texte, 12 min d'entraînement, surestimation post-2022, gain trompeur, pas d'arrêt avant 3 000 arbres), comparaison (conventions, indicateurs manquants, météo mesurée).
- Planning repris en TikZ, couleurs plus visibles (vert terminé, bleu en cours, gris à venir, losange rouge jalon, trait orange « aujourd'hui »). Mis à jour au 18/11 : features historiques et Tempo terminés ; SHAP et analyse des erreurs commencés dès la semaine 2 ; ajout de « Météo prévue (Open-Meteo) » et « Test final 2025 (une fois) ».

**Résultat** : 19 diapos (82 étapes), compilées et vérifiées visuellement.

**Chiffres** : aucun nouveau.

**Suite** : faire valider le planning par l'équipe (dates de la météo prévue et du test final proposées, pas décidées).

## 2026-11-18 : retouches de la présentation

**Objectif** : alléger la diapo des difficultés et finir sur le planning.

**Ce qui a été fait** : colonne « La comparaison » retirée de « Les difficultés rencontrées » (restent données et LightGBM, sur deux colonnes) ; planning déplacé en dernière diapo, après « À retenir ».

**Résultat** : 19 diapos (81 étapes), compilées et vérifiées visuellement.

**Chiffres** : aucun.

**Suite** : rien.

## 2026-11-24 : plan d'amélioration de LightGBM et validation glissante

- **Objectif** : décider de la suite des essais LightGBM, et d'une méthode pour ne pas sur-régler sur la seule année 2024.
- **Ce qui a été fait** : décision de mettre en place une validation glissante sur trois plis (entraînement jusqu'en 2021 / validation 2022, jusqu'en 2022 / validation 2023, jusqu'en 2023 / validation 2024), avec arrêt anticipé sur l'année de validation de chaque pli. Un réglage n'est gardé que s'il améliore la moyenne et, si possible, chacune des trois années. 2025 reste intouchée. Essais prévus, dans l'ordre :
  1. `lag_336h` et `evt_geopolitique` (utilisés par CatBoost) ;
  2. retrouver un arrêt anticipé (plus d'arbres ou `learning_rate` plus haut) ;
  3. régularisation : `num_leaves` 31, `min_child_samples` 100 à 200, `reg_lambda` 1 à 10, `colsample_bytree` 0,6 ;
  4. retrait des variables au gain quasi nul (`fin_annee`, `vacances_zone_a/b/c`, `est_weekend`, `mois`) ;
  5. comprendre la dégradation d'août et de la semaine de juillet depuis les températures lissées ;
  6. `sample_weight` pour donner plus de poids aux années récentes (biais depuis 2022) ;
  7. pics au-dessus de 75 GW : `linear_tree=True` et degrés-jours de chauffage `max(0, 15 − T)`.
- **Résultat** : plan décidé, rien d'entraîné à ce stade. L'évaluation de 2024 sur la météo prévue attend la base avec la météo prévue, qui doit être fournie.
- **Chiffres** : point de départ, validation 2024 : MAE 800 MW, RMSE 1 065 MW, MAPE 1,58 %, biais −127 MW.
- **Suite** : ajouter la validation glissante au script, mesurer la référence sur les trois plis, puis faire les essais 1 à 7.

## 2026-11-24 : validation glissante, référence et premier tour d'essais

- **Objectif** : mesurer la référence LightGBM sur trois années de validation, puis tester un à un les essais 1 à 7 du plan.
- **Ce qui a été fait** : nouveau script `experiences_lightgbm.py` (réutilise `charger`, `preparer`, `scores` et `PARAMS` de `train_lightgbm.py`). Plis : ≤ 2021 / 2022, ≤ 2022 / 2023, ≤ 2023 / 2024, arrêt anticipé (100 arbres) sur l'année validée, scores sur les heures où la prévision RTE existe. Résultats dans `resultats/experiences_lightgbm.csv`. Base copiée en local (pickle dans le dossier temporaire) pour ne pas relire Neon à chaque essai. Sans le suivi de l'entraînement à chaque arbre, un pli prend moins d'une minute (au lieu d'une douzaine).
- **Résultat** : Partiel. Le pli 2024 redonne exactement les chiffres de `train_lightgbm.py` (800 / 1 065 MW). 2022 est de loin l'année la plus dure : biais +881 MW, arrêt à 280 arbres (la baisse de 2022 n'est pas dans l'entraînement). Deux réglages gagnent : `colsample_bytree` 0,6 (gagne sur les trois années) et `num_leaves` 31 + `min_child_samples` 200 (gagne 2023 et 2024, perd 6 MW sur 2022). Tout le reste est neutre ou pire.
- **Chiffres** (MAE en MW, 2022 / 2023 / 2024 / moyenne ; RMSE moyenne) :
  - référence : 1 412 / 934 / 800 / 1 049 ; RMSE 1 408
  - `colsample_bytree` 0,6 : 1 397 / 901 / 797 / 1 032 ; RMSE 1 381
  - `num_leaves` 31, `min_child_samples` 200 : 1 418 / 924 / 762 / 1 035 ; RMSE 1 378 (2024 : RMSE 997, MAPE 1,5 %)
  - `num_leaves` 31, `min_child_samples` 100 : 1 425 / 940 / 774 / 1 046
  - `learning_rate` 0,06 (6 000 arbres max) : 1 407 / 934 / 802 / 1 048 ; arrêt retrouvé (151 / 1 818 / 1 826 arbres)
  - degrés-jours de chauffage : 1 391 / 951 / 807 / 1 050
  - `reg_lambda` 5 : 1 406 / 954 / 801 / 1 054
  - `sample_weight` ×2 dès 2022 : 1 412 / 961 / 802 / 1 058 ; biais 2024 −96 au lieu de −127, mais MAE moins bonne
  - retrait de `fin_annee`, `vacances_zone_a/b/c`, `est_weekend`, `mois` : 1 428 / 950 / 817 / 1 065 → ces variables servent, on les garde
  - `lag_336h` : 1 361 / 1 007 / 839 / 1 069 → aide 2022, dégrade 2023 et 2024
  - `evt_geopolitique` : 1 412 / 1 066 / 807 / 1 095 → dégrade, comme le 17/11
  - `lag_336h` + `evt_geopolitique` : 1 361 / 1 034 / 842 / 1 079
  - `linear_tree` : 1 383 / 2 008 / 837 / 1 409 → arrêt à 70 arbres en 2023, inutilisable en l'état
  - Pics > 75 GW en 2024 : référence 1 660 MW, `num_leaves` 31 + 200 → 1 429, degrés-jours 1 603, `linear_tree` 1 529.
- **Suite** : combiner `colsample_bytree` 0,6 et `num_leaves` 31 + `min_child_samples` 200 (variantes 400, 15 feuilles, `learning_rate` 0,05) ; essai sans `temp_moy_24h` / `72h` pour l'été. Abandonnés : `lag_336h`, `evt_geopolitique`, retrait des variables, `linear_tree`, `reg_lambda`, `sample_weight` simple.

## 2026-11-24 : deuxième tour, combinaison des réglages gagnants et été

- **Objectif** : combiner `colsample_bytree` 0,6 et des arbres plus simples ; voir si les températures lissées expliquent la dégradation de l'été.
- **Ce qui a été fait** : `experiences_lightgbm.py combo combo_400 combo_15 combo_lr005 sans_temp_lisse`, mêmes trois plis.
- **Résultat** : Marche. `num_leaves` 31 + `min_child_samples` 400 + `colsample_bytree` 0,6 est le meilleur : il gagne 2023 et 2024 et égale 2022. Les arbres à 15 feuilles sont moins bons. Sans températures lissées, l'été est meilleur en moyenne des trois années mais tout le reste est bien pire : on les garde.
- **Chiffres** (MAE en MW, 2022 / 2023 / 2024 / moyenne ; RMSE moyenne) :
  - référence : 1 412 / 934 / 800 / 1 049 ; RMSE 1 408
  - `combo_400` (31 feuilles, 400, col 0,6) : 1 413 / 898 / 751 / 1 021 ; RMSE 1 358. En 2024 : RMSE 987, MAPE 1,50 %, biais −195 MW, pics > 75 GW 1 530 MW. Arbres 636 / 2 982 / 2 999 (toujours au plafond en 2023-2024).
  - `combo_lr005` (31, 200, col 0,6, pas 0,05) : 1 404 / 934 / 751 / 1 030 ; arrêt retrouvé (283 / 2 538 / 2 608)
  - `combo` (31, 200, col 0,6) : 1 425 / 923 / 756 / 1 035
  - `combo_15` (15 feuilles) : 1 427 / 934 / 766 / 1 042
  - `sans_temp_lisse` : 1 365 / 962 / 949 / 1 092. MAE juillet-août moyenne sur les trois années 697 contre 743 pour la référence, mais 620 contre 612 en 2024 ; hiver 1 516 contre 1 449.
- **Suite** : troisième tour autour de `combo_400` (`min_child_samples` 800, pas 0,05, degrés-jours lissés à la place des températures lissées pour ne lisser que le froid).

## 2026-11-24 : troisième tour et choix du nouveau réglage

- **Objectif** : affiner autour de `combo_400` et choisir le réglage à garder dans `train_lightgbm.py`.
- **Ce qui a été fait** : `experiences_lightgbm.py combo_800 combo_400_lr005 combo_400_dj`. Puis `PARAMS` de `train_lightgbm.py` remplacé par `combo_400_lr005` : `n_estimators` 8000, `learning_rate` 0,05, `num_leaves` 31, `min_child_samples` 400, `colsample_bytree` 0,6 (le reste inchangé). Commentaire ajouté dans `experiences_lightgbm.py` : l'essai `reference` désigne désormais ce nouveau réglage.
- **Résultat** : Marche. `combo_400` (pas 0,03) et `combo_400_lr005` font la même moyenne ; choix du pas 0,05 parce qu'il retrouve un vrai arrêt anticipé (point 2 du plan) sans perdre en moyenne. Le choix n'a pas été fait sur 2024 seule, où le pas 0,03 est un peu meilleur (751 contre 764 MW). `min_child_samples` 800 est trop. Les degrés-jours lissés à la place des températures lissées améliorent l'été (697 contre 758 MW en moyenne) mais dégradent 2024 : non retenus.
- **Chiffres** (MAE en MW, 2022 / 2023 / 2024 / moyenne ; RMSE moyenne ; arbres) :
  - ancienne référence : 1 412 / 934 / 800 / 1 049 ; RMSE 1 408 ; 280 / 2 808 / 3 000
  - `combo_400` : 1 413 / 898 / 751 / 1 021 ; RMSE 1 358 ; 636 / 2 982 / 2 999
  - `combo_400_lr005` (retenu) : 1 390 / 905 / 764 / 1 020 ; RMSE 1 358 ; 869 / 2 227 / 1 895 sur 8 000. En 2024 : RMSE 1 000, MAPE 1,52 %, biais −206 MW, pics > 75 GW 1 524 MW.
  - `combo_800` : 1 429 / 891 / 769 / 1 030
  - `combo_400_dj` : 1 396 / 886 / 781 / 1 021 ; été 697
- **Suite** : relancer `train_lightgbm.py` pour les figures avec le nouveau réglage. Points ouverts : le biais 2024 est passé de −127 à −206 MW (plus de sous-estimation) ; 2022 reste à +900 MW de biais quel que soit le réglage ; été toujours meilleur sans lissage. Météo prévue 2024 : en attente de la base.

## 2026-11-24 : réentraînement de train_lightgbm.py avec le nouveau réglage

- **Objectif** : vérifier le nouveau réglage dans le script officiel et régénérer les figures.
- **Ce qui a été fait** : `train_lightgbm.main()` sur la base locale (même contenu que Neon), entraînement ≤ 2023, validation 2024, six figures réécrites dans `figures/lightgbm_*.png`.
- **Résultat** : Marche. Mêmes chiffres que le pli 2024 de la validation glissante. Arrêt anticipé retrouvé à 1 895 arbres. L'écart entraînement / validation passe de 2,3 fois à 1,5 fois.
- **Chiffres** (validation 2024, 8 783 heures communes) : LightGBM MAE 764 MW, RMSE 1 000 MW, R² 0,9900, MAPE 1,52 %, biais −206 MW (avant : 800 / 1 065 / 1,58 % / −127). RTE J-1 : 1 428 / 1 766 / 2,86 % / −1 146. RMSE sur l'entraînement 646 MW (avant 542). SHAP par famille : passé 31,5 %, calendrier 30,4 %, météo 28,3 %, événements 9,7 %.
- **Suite** : mettre à jour la présentation si besoin ; creuser le biais négatif 2024 et le biais positif 2022 ; évaluation sur météo prévue quand la base sera fournie.

## 2026-11-24 : recherche de la météo prévue 2024 dans la base

- **Objectif** : vérifier si la météo prévue la veille pour 2024 a été ajoutée à la base Neon, pour évaluer LightGBM dessus.
- **Ce qui a été fait** : liste des tables et des colonnes de la base (schéma `public`), couverture de la table `meteo` par année, définition de la vue `v_base_modele`, recherche de fichiers locaux et des derniers commits.
- **Résultat** : Ne marche pas : la météo prévue n'est pas dans la base. Tables : `calendrier`, `conso_nettoyee`, `conso_rte`, `evenement`, `meteo`, `production_filiere`, `region`, `tempo_jour` et la vue `v_base_modele`. `meteo` n'a qu'une série (`code_region` = FR, une ligne par heure, sans colonne de source) et la vue la joint comme météo mesurée. Le script de Hugo `code/donnees/10_meteo_prevue.py` (commit 4d0d921 du 17/11) télécharge la prévision de la veille depuis Open-Meteo pour 2024-2025, mais écrit dans `donnees/base/meteo_prevue_horaire.parquet` et `meteo_prevue_fr_horaire.csv` (hors Git), pas dans la base. Ces fichiers n'existent pas sur mon poste.
- **Chiffres** : `meteo` : 8 784 lignes en 2024, 8 760 en 2025, aucune table de prévision.
- **Suite** : demander à Hugo ses fichiers `donnees/base/meteo_prevue_*`, ou lancer `10_meteo_prevue.py` en local (téléchargement Open-Meteo gratuit).

## 2026-11-24 : le sur-apprentissage a-t-il baissé, et grâce à quoi ?

- **Objectif** : vérifier que le nouveau réglage réduit bien le sur-apprentissage, et clarifier le rôle de la validation sur 3 années.
- **Ce qui a été fait** : relecture des chiffres déjà notés (entrées du 17/11 et du 24/11), aucun nouvel entraînement.
- **Résultat** : Marche. Le sur-apprentissage a baissé. Précision importante : ce ne sont **pas les 3 années de validation qui le réduisent directement**. Ce sont les **réglages** (arbres de 31 feuilles, au moins 400 lignes par feuille, 60 % des variables par arbre). La validation glissante sur 2022, 2023 et 2024 sert à **choisir ces réglages de façon fiable**, en évitant un réglage qui ne serait bon que sur 2024 par chance (cas du pas 0,03, un peu meilleur sur 2024 seule mais pas en moyenne).
- **Chiffres** :
  - Ancien réglage : RMSE entraînement 402 MW, validation 2024 1 065 MW, écart ×2,6 ; pas d'arrêt anticipé (3 000 arbres sur 3 000).
  - Nouveau réglage : RMSE entraînement 646 MW, validation 2024 1 000 MW, écart ×1,5 ; arrêt anticipé à 1 895 arbres.
  - MAE moyenne sur les 3 années de validation : 1 049 → 1 020 MW.
  - L'entrée précédente parle d'un écart de « 2,3 fois » avant ; avec 402 / 1 065 MW on trouve plutôt ×2,6.
- **Suite** : un écart de ×1,5 reste normal ; régler plus fort (`min_child_samples` 800) dégrade déjà le score, donc pas de régularisation supplémentaire pour l'instant.

## 2026-11-24 : sur-apprentissage sur les 3 années de validation (figure 05b)

- **Objectif** : vérifier sur les 3 années de validation, et pas seulement sur 2024, que le nouveau réglage réduit le sur-apprentissage.
- **Ce qui a été fait** : pour chaque pli de la validation glissante (≤ 2021 → 2022, ≤ 2022 → 2023, ≤ 2023 → 2024), entraînement avec l'ancien réglage (3000 arbres, pas 0,03, 63 feuilles, 50 lignes, colsample 0,8) et le nouveau (`PARAMS` actuel), mêmes 29 variables, early stopping sur l'année de validation. RMSE validation suivie à chaque arbre ; RMSE entraînement calculée après coup tous les 50 arbres sur 20 000 heures tirées au hasard (pour aller vite). Figure `figures/lightgbm_05b_apprentissage_3ans.png` (en plus de la figure 05 officielle, qui reste sur 2024) ; tableau `resultats/sur_apprentissage_3ans.csv`. Script dans le scratchpad de la session, pas dans le dépôt.
- **Résultat** : Partiel. Le sur-apprentissage baisse nettement en 2023 et 2024, mais pas en 2022.
  - 2023 et 2024 : avec le nouveau réglage, la courbe d'entraînement descend moins, la validation est plus basse, et l'arrêt anticipé se déclenche avant le maximum.
  - 2022 : les deux réglages font pareil en validation (≈ 1 890 MW) ; l'écart augmente même (×1,91 → ×2,39), car l'ancien réglage s'arrêtait très tôt (280 arbres). Le problème de 2022 n'est pas du sur-apprentissage : c'est le changement de régime (crise de l'énergie) que le modèle ne peut pas connaître avec un entraînement ≤ 2021 (biais +900 MW).
- **Chiffres** (RMSE en MW, au point d'arrêt ; écart = validation / entraînement) :
  - 2022 : ancien 998 / 1 905, ×1,91, 280 arbres ; nouveau 789 / 1 885, ×2,39, 869 arbres.
  - 2023 : ancien 403 / 1 255, ×3,12, 2 808 arbres ; nouveau 612 / 1 189, ×1,94, 2 227 arbres.
  - 2024 : ancien 403 / 1 065, ×2,64, 3 000 arbres (pas d'arrêt) ; nouveau 644 / 1 000, ×1,55, 1 895 arbres.
  - Confirme le ×2,6 (et non ×2,3) pour l'ancien réglage en 2024.
- **Suite** : présenter le sur-apprentissage avec 2023 et 2024 ; traiter 2022 à part, comme un problème de changement de régime (lien avec la piste `sample_weight` et `evt_energie`), pas de réglage.

## 2026-11-24 : sample_weight et linear_tree retestés sur le nouveau réglage

- **Objectif** : trancher `sample_weight` et `linear_tree`, testés jusqu'ici seulement avec l'ancien réglage.
- **Ce qui a été fait** : `experiences_lightgbm.py v2_reference v2_poids15 v2_poids2 v2_linear10 v2_linear100`, puis `v2_linear1000`, tous par-dessus le `PARAMS` retenu (31 feuilles, 400 lignes, colsample 0,6, pas 0,05). `poids()` prend maintenant un facteur (années ≥ 2022 pèsent 1,5 ou 2 fois). Puis `linear_tree=True, linear_lambda=100` ajouté à `PARAMS` dans `train_lightgbm.py` et script relancé. Erreur au premier lancement : « Predicting SHAP feature contributions is not implemented for linear trees ». Correction : SHAP calculé sur un jumeau entraîné avec les mêmes réglages sans `linear_tree` (approximation, signalée à l'écran).
- **Résultat** : Marche pour `linear_tree` (λ 100), qui gagne les trois années et surtout les pics. Ne marche pas pour `sample_weight` : neutre (1,5) ou pire (2) en moyenne → abandonné. Avec λ 1 000, 2023 se dégrade fortement : 100 est le bon compromis. Contreparties de `linear_tree` : été moins bon (793 contre 730 MW en moyenne), écart entraînement / validation remonté à 1,9 fois (503 contre 948 MW), et SHAP seulement approché.
- **Chiffres** (MAE en MW, 2022 / 2023 / 2024 / moyenne ; RMSE moyenne ; pics > 75 GW 2024) :
  - `v2_reference` : 1 390 / 905 / 764 / 1 020 ; 1 358 ; 1 524
  - `v2_poids15` : 1 390 / 907 / 766 / 1 021 ; 1 367 ; 1 584
  - `v2_poids2` : 1 390 / 928 / 760 / 1 026 ; 1 376 ; 1 555
  - `v2_linear10` : 1 369 / 868 / 744 / 994 ; 1 318 ; 1 007
  - `v2_linear100` (retenu) : 1 383 / 841 / 727 / 984 ; 1 302 ; 999. Arbres 141 / 893 / 1 832.
  - `v2_linear1000` : 1 402 / 975 / 738 / 1 038 ; 1 359 ; 1 024
  - `train_lightgbm.py`, validation 2024 : MAE 727 MW, RMSE 948 MW, R² 0,9910, MAPE 1,45 %, biais −182 MW, arrêt à 1 832 arbres. SHAP (jumeau) par famille : passé 31,5 %, calendrier 30,4 %, météo 28,3 %, événements 9,7 %.
- **Suite** : décider avec l'équipe si un SHAP approché (jumeau) est acceptable pour la comparaison commune. Été à surveiller. Météo prévue : demandée à Hugo.

## 2026-11-24 : SHAP impossible avec linear_tree, que vaut le « jumeau » ?

- **Objectif** : mesurer l'erreur de l'approximation SHAP par un modèle jumeau (mêmes réglages sans `linear_tree`), puisque LightGBM ne calcule pas SHAP sur un modèle `linear_tree`. Garder un comparatif LightGBM avec et sans `linear_tree`.
- **Difficulté rencontrée** : passer à `linear_tree` a fait **perdre SHAP**. LightGBM renvoie « Predicting SHAP feature contributions is not implemented for linear trees » : chaque feuille contient une petite régression, et le calcul rapide TreeSHAP ne sait pas la répartir entre les variables. Contournement : SHAP sur un jumeau sans `linear_tree` (approximation).
- **Ce qui a été fait** : sur la validation 2024 (8 783 h), entraînement du vrai modèle (`PARAMS` actuel, avec `linear_tree`, λ 100) et du jumeau. Comparaison de trois importances en % du total : SHAP du jumeau, permutation sur le jumeau, permutation sur le vrai modèle (on mélange une variable au hasard, 3 fois, et on mesure la hausse de la MAE). La permutation marche sur n'importe quel modèle, donc sur le vrai.
- **Résultat** : Partiel. L'ordre des variables est presque le même entre jumeau et vrai modèle (corrélation des rangs 0,97). Mais les parts diffèrent : avec `linear_tree`, la **météo pèse plus** et `lag_168h` beaucoup moins. C'est logique : les formules des feuilles utilisent surtout la température. Le jumeau sous-estime donc la météo et surestime le passé de la conso.
  - Limite de la permutation : `evt_energie` vaut 1 toute l'année 2024, le mélanger ne change rien, donc elle reçoit 0 % alors qu'elle compte (SHAP du jumeau lui donne 9,7 %).
- **Chiffres** :
  - Par famille (SHAP jumeau / permutation jumeau / permutation vrai modèle, %) : passé de la conso 31,5 / 33,8 / **27,7** ; calendrier 30,4 / 35,9 / 36,6 ; météo 28,3 / 30,3 / **35,7** ; événements 9,7 / 0 / 0.
  - Par variable (permutation jumeau → vrai, %) : temp_moy_24h 15,0 → 18,7 ; temperature_c 8,6 → 10,5 ; lag_168h 14,8 → 7,9 ; heure 18,3 → 17,7 ; lag_48h 17,8 → 17,5.
  - Comparatif à garder dans les tableaux, validation 2024 : LightGBM sans `linear_tree` MAPE 1,52 %, MAE 764 MW, RMSE 1 000 MW, pics > 75 GW 1 524 MW ; avec `linear_tree` MAPE 1,45 %, MAE 727 MW, RMSE 948 MW, pics 999 MW. `linear_tree` est propre à LightGBM (pas d'équivalent direct dans XGBoost ni CatBoost ; `gblinear` de XGBoost est autre chose).
- **Suite** : dans la présentation, montrer les deux lignes LightGBM et dire que `linear_tree` est une option propre à LightGBM. Pour l'importance : présenter le SHAP du jumeau en le signalant comme approché, et ajouter la permutation du vrai modèle (qui montre que la météo pèse en réalité davantage). Option si besoin : SHAP générique (`shap.PermutationExplainer`) sur ~2 000 h pour un SHAP exact du vrai modèle.

## 2026-11-24 : LightGBM évalué sur 2024 avec la météo prévue la veille

- **Objectif** : comparer LightGBM à RTE à armes égales, avec la météo prévue la veille au lieu de la météo mesurée.
- **Ce qui a été fait** : fichier de Hugo `meteo_prevue_horaire.parquet` (Open-Meteo, prévision de la veille, 2024-2025, régions + FR) copié dans `donnees/base/` (ignoré par Git). `pyarrow` installé dans le venv pour lire le parquet. Nouveau script `evaluer_meteo_prevue.py` : entraînement ≤ 2023 sur météo mesurée (réglage actuel, arbres linéaires), puis validation 2024 avec les six variables météo remplacées par la prévue (série FR) ; `temp_moy_24h` / `72h` recalculées sur la série mesurée jusqu'à fin 2023 puis prévue. Modèle A : arrêt anticipé sur 2024 mesurée ; modèle B : arrêt anticipé sur 2024 prévue. Scores sur les mêmes heures pour tous.
- **Résultat** : Marche. Passer à la météo prévue coûte 50 MW de MAE, et LightGBM reste presque deux fois meilleur que RTE. L'arrêt anticipé sur la prévue (B) ne change rien. Limite importante : la météo prévue manque du 1er au 19 janvier 2024 à midi (444 h), c'est-à-dire la vague de froid du 8-15 janvier, notre pire période : l'hiver est donc évalué sans elle.
- **Chiffres** :
  - Erreur de la prévision météo (France 2024, MAE / biais) : température 0,48 °C / −0,10 (hiver 0,56 °C), humidité 2,54 % / −0,74, vent 0,63 m/s / −0,61, rayonnement 14,9 W/m² / +5,9, ensoleillement 6,6 min / +6,0, précipitations 0,08 mm.
  - Validation 2024, 8 286 heures communes : A météo mesurée MAE 711 / RMSE 930 / MAPE 1,45 % / biais −210 ; A météo prévue 761 / 997 / 1,55 % / −171 ; B météo prévue 761 / 999 / 1,55 % / −170 (arrêt 1 530 arbres contre 1 832) ; RTE J-1 1 382 / 1 703 / 2,84 % / −1 109.
  - MAE par saison (A, mesurée / prévue / RTE) : hiver 960 / 964 / 1 632 ; printemps 754 / 844 / 1 553 ; été 569 / 586 / 1 155 ; automne 619 / 697 / 1 247.
- **Suite** : utiliser « A, météo prévue » comme score honnête face à RTE dans la présentation. Demander à Hugo si le trou du 1er au 19 janvier 2024 peut être comblé (autre modèle Open-Meteo). Faire la même évaluation pour CatBoost et XGBoost.

## 2026-11-24 : diapos « LightGBM : moins de sur-apprentissage »

- **Objectif** : préparer la présentation du 25/11 sur la validation glissante, le réglage de LightGBM et le score en météo prévue.
- **Ce qui a été fait** : `Présentation/reglage_lightgbm/reglage_lightgbm.tex` (Beamer, même style que la présentation à trois modèles, apparitions progressives), compilé avec tectonic. 9 diapos : titre ; le problème ; la validation glissante (schéma des trois plis) ; le réglage pas à pas ; les autres pistes ; les arbres linéaires ; résultat 2024 ; le score en météo prévue face à RTE ; à retenir et la suite. Chiffres repris de `journal/pistes_et_comparaison.md`, section 12.
- **Résultat** : Marche. 9 diapos (46 étapes), vérifiées visuellement ; débordements corrigés (tableau du réglage, diapo des arbres linéaires, signe degré). Reste un débordement de 2 pt invisible.
- **Chiffres** : aucun nouveau.
- **Suite** : présenter le 25/11 ; commit à décider.

## 2026-11-24 : présentation raccourcie, récap du projet et problèmes de chacun

- **Objectif** : réduire la présentation à l'essentiel (quatre autres personnes présentent aussi) et ajouter un récap du projet et un bilan des problèmes.
- **Ce qui a été fait** : `Présentation/reglage_lightgbm/reglage_lightgbm.tex` réécrit, de 9 à 6 diapos : titre ; « Le projet en un schéma » (sources → base PostgreSQL → LightGBM Momo, CatBoost Maxime, XGBoost Yassine → tableau de bord Amine, météo prévue Open-Meteo pour évaluer les trois modèles, règles communes) ; « Les problèmes rencontrés » (tableau qui / problème / ce qu'on a fait / état réglé, en partie, ouvert) ; LightGBM sur trois années ; ce qui a été testé ; LightGBM face à RTE en météo prévue. Problèmes repris de `journal/hugo.md`, de ce journal et des diapos du 18/11 ; lignes Maxime et Yassine marquées « à confirmer par eux ». Amine n'a pas de ligne (aucun problème connu).
- **Résultat** : Marche. 6 diapos (24 étapes), compilées et vérifiées visuellement.
- **Chiffres** : aucun nouveau.
- **Suite** : faire confirmer ou compléter les lignes de Maxime, Yassine et Amine avant la présentation.

## 2026-11-25 : diapos des collègues intégrées à la présentation

- **Objectif** : ajouter les diapos de Yassine (série temporelle, XGBoost, hybride), Maxime (EDA contre SHAP, fourchette d'incertitude CatBoost) et Hugo (météo prévue, interpolation 6 h) avant la partie LightGBM, dans un ordre logique.
- **Ce qui a été fait** : PDF reçus copiés dans `Présentation/reglage_lightgbm/collegues/` ; chaque page incluse en pleine page par une macro `\diapo` (ancien numéro « n / N » masqué, numéro du deck ajouté). Ordre : titre ; schéma du projet ; le problème (série temporelle) ; les variables (EDA contre SHAP) ; la météo prévue (sources, interpolation 6 h) ; les modèles (XGBoost contre régression, hybride, fourchette CatBoost, puis les 3 diapos LightGBM) ; bilan des problèmes, déplacé en dernière diapo. Schéma : source « Open-Meteo, TIGGE », mention que la météo prévue servira bientôt aussi à l'entraînement. Tableau des problèmes mis à jour d'après leurs diapos : Hugo (TIGGE depuis 2006, en cours), Maxime (fourchette 57 % → 79,8 %, ponts 24 %, en partie), Yassine (hybride, biais +838 → −142 MW, réglé).
- **Résultat** : Marche. 13 diapos (31 étapes), compilées et vérifiées visuellement. Deux points à signaler à l'équipe : la diapo d'incertitude CatBoost donne des scores sur le test 2025 (règle : 2025 une seule fois, à la toute fin) ; la nouvelle stratégie de Hugo (météo prévue aussi à l'entraînement, 2014-2025) changera les scores LightGBM, aujourd'hui entraînés sur la météo mesurée.
- **Chiffres** : aucun nouveau.
- **Suite** : faire confirmer les lignes du tableau des problèmes par Hugo, Maxime et Yassine ; relancer LightGBM quand la météo prévue TIGGE sera dans la base.

## 2026-11-25 : météo prévue chargée dans la base Neon

- **Objectif** : mettre dans la base commune la météo prévue la veille utilisée pour évaluer LightGBM, pour que toute l'équipe utilise la même.
- **Ce qui a été fait** : nouvelle table `meteo_prevue` (`heure_utc`, `code_region` avec clé étrangère vers `region`, les six colonnes météo de `meteo`, `source`, clé primaire `heure_utc, code_region`, commentaire de table). Chargement depuis `donnees/base/meteo_prevue_horaire.parquet` (fichier de Hugo, Open-Meteo, prévision de la veille), série France seulement (la table `region` ne contient que FR), heures entièrement vides retirées. Script : `code/donnees/11_charger_meteo_prevue.py`. Aucune autre table ni la vue `v_base_modele` n'ont été modifiées.
- **Résultat** : Marche.
- **Chiffres** : 17 101 lignes, du 2024-01-19 11:00 UTC au 2025-12-31 23:00 UTC (8 341 en 2024, 8 760 en 2025) ; une heure sans température ; erreur moyenne de température contre `meteo` en 2024 : 0,48 °C (même valeur que dans `evaluer_meteo_prevue.py`).
- **Suite** : prévenir l'équipe ; `evaluer_meteo_prevue.py` lit encore le fichier parquet, il pourra lire la table ; la météo TIGGE de Hugo (2014-2025) pourra aller dans la même table avec une autre `source`.

## 2026-11-25 : présentation réorganisée autour des trois modèles

- **Objectif** : présenter l'avancée des trois modèles (et pas seulement LightGBM) maintenant que tous ont la météo prévue, et deux le réglage sur 3 années.
- **Ce qui a été fait** : documents reçus (CatBoost « météo prévue et réglage sur 3 ans » de Maxime, deux PDF XGBoost de Yassine) copiés dans `Présentation/reglage_lightgbm/collegues/`. `reglage_lightgbm.tex` réorganisé, 16 diapos (52 étapes) : titre ; schéma ; le problème et les données (série temporelle, EDA contre SHAP, météo prévue ×2) ; la démarche commune (tableau des trois étapes par modèle : variables harmonisées, météo prévue, réglage sur 3 années) ; étape 2 (coût de la météo prévue) ; étape 3 (réglage sur 3 années) ; résultats 2024 en météo prévue ; ce que chaque modèle apporte (XGBoost contre régression et hybride, fourchette CatBoost, arbres linéaires LightGBM) ; bilan des problèmes ; la suite. Les 3 diapos centrées LightGBM ont été retirées ou fondues dans les diapos communes.
- **Résultat** : Marche, compilé et vérifié visuellement. Points à signaler : XGBoost n'a pas encore fait le réglage sur 3 années (plan seulement, 3 000 arbres sans arrêt) ; le document CatBoost donne encore un score sur le test 2025 et garde Tempo dans ses 37 variables ; les heures comparées diffèrent de quelques dizaines selon le modèle (8 286 LightGBM, 8 339 CatBoost, non précisé pour XGBoost) ; XGBoost valide sur 2021-2023, LightGBM et CatBoost sur 2022-2024.
- **Chiffres** (repris des documents, validation 2024) :
  - RMSE météo mesurée → prévue : XGBoost 1 043 → 1 112 MW (+6,6 %) ; LightGBM 930 → 997 (+7,2 %) ; CatBoost 955 → 1 010 (+5,8 %, réglages v1).
  - Météo prévue : XGBoost MAE 832, RMSE 1 112, MAPE 1,68 % ; CatBoost (réglage retenu) RMSE 1 014, MAPE 1,58 % ; LightGBM MAE 761, RMSE 997, MAPE 1,55 % ; RTE MAE 1 382, RMSE 1 703, MAPE 2,84 %. Gain de RMSE sur RTE : 35 % (XGBoost) à 41 % (LightGBM).
  - Réglage sur 3 années : LightGBM MAE moyenne 1 049 → 984 MW ; CatBoost 9 réglages entre 2,20 et 2,28 % de MAPE (bruit).
  - XGBoost harmonisé (29 variables, météo mesurée) : MAE 1 248 → 821 MW, biais +824 → −173 MW.
- **Suite** : faire valider les chiffres par Maxime et Yassine ; aligner heures, années de validation et indicateurs pour la comparaison finale ; test 2025 une seule fois à la fin.

## 2026-11-25 : diapo « La semaine prochaine », hybride et statut XGBoost

- **Objectif** : ajouter le programme de la semaine prochaine et corriger deux points signalés par Yassine.
- **Ce qui a été fait** : diapo « La suite » remplacée par « La semaine prochaine » (tableau par personne : Hugo TIGGE 2014-2025 pour l'entraînement ; Yassine résultats du réglage de la profondeur sur 3 années, hybride tendance + XGBoost, sélection des variables ; Maxime fourchette sur les ponts ; Momo biais 2022 et été, relance avec météo prévue à l'entraînement ; Amine tableau de bord avec fourchette ; tous : mêmes conditions de comparaison, test 2025 une seule fois). Diapo « Pourquoi l'hybride » de Yassine retirée (l'hybride est une idée pour la semaine prochaine, d'après lui). Statut XGBoost du réglage sur 3 années : « prévu » remplacé par « protocole prêt (2021-2023), résultats à venir » dans le tableau de la démarche, l'étape 3, les résultats et le bilan : sa diapo 7 décrit le protocole (plis 2021-2023, profondeur 3 à 10) mais ne donne pas de résultat.
- **Résultat** : Marche. 15 diapos (53 étapes), compilées et vérifiées.
- **Chiffres** : aucun nouveau.
- **Suite** : ajouter les résultats du réglage XGBoost si Yassine les a.

## 2026-11-25 : diapo « Étape 3 » dans une seule unité

- **Objectif** : rendre comparables les résultats du réglage sur 3 années (LightGBM était en MAE, CatBoost en MAPE).
- **Ce qui a été fait** : colonne « Résultat » de la diapo « Étape 3 » passée en RMSE moyenne sur les 3 années, en MW, pour les deux modèles. LightGBM : 1 408 → 1 302 MW (référence → arbres linéaires λ 100, `resultats/experiences_lightgbm.csv`). CatBoost : 9 réglages entre 1 465 et 1 507 MW (colonne « RMSE valid » du document de Maxime).
- **Résultat** : Marche, compilé.
- **Chiffres** : LightGBM −8 % de RMSE moyenne ; CatBoost écart de 42 MW entre le meilleur et le moins bon réglage.
- **Suite** : rien.

## 2026-11-25 : diapos, XGBoost attribué à Amine

**Objectif :** attribuer à Amine le travail XGBoost de cette semaine dans la présentation.

**Ce qui a été fait :** dans `Présentation/reglage_lightgbm/reglage_lightgbm.tex` :
- schéma : XGBoost noté « Yassine, Amine » ;
- tableau « Trois modèles, la même démarche » : XGBoost (Amine) ;
- bilan des problèmes : lignes XGBoost au nom d'Amine ;
- semaine prochaine : Amine (réglage de la profondeur sur 3 années, sélection des variables, tableau de bord) et Yassine (hybride tendance + XGBoost).

**Résultat :** PDF recompilé, 15 diapos et 52 étapes. Pas de débordement visible.

**Chiffres :** aucun nouveau chiffre.

**Suite :** présentation de demain ; commit à décider.

## 2026-11-25 : diapos, variables d'entrée et SHAP d'Amine

**Objectif :** retirer l'incertitude CatBoost, ajouter un récapitulatif des variables et donner une place aux diapos SHAP d'Amine.

**Ce qui a été fait :** dans `Présentation/reglage_lightgbm/reglage_lightgbm.tex` :
- diapo « Les variables d'entrée » ajoutée après le schéma. Elle liste les 29 variables de LightGBM par famille (passé de la conso 3, météo 8, calendrier 16, événements 2) et précise : XGBoost 29, CatBoost 37 avec Tempo, jamais la prévision RTE ;
- diapo d'incertitude de CatBoost (page 2 de son PDF) retirée. La ligne correspondante sort du bilan et devient un travail de la semaine prochaine pour Maxime ;
- PDF d'Amine copié dans `collegues/xgboost_shap_amine.pdf`. On garde ses pages 2, 4 et 5 (importance SHAP, protocole, résultats), titres réécrits sans numéro, avec une nouvelle macro `\diapoA`. Elles sont placées après la diapo XGBoost de Yassine ;
- pages retirées car déjà dites dans la présentation : 1 (17 → 29 variables), 3 (météo prévue), 8 (validation sur 3 années) ;
- pages 6 (corrélation de Pearson) et 7 (RFE) : déplacées dans la semaine prochaine d'Amine.

**Résultat :** PDF recompilé, 18 diapos et 59 étapes. Pas de débordement visible.

**Chiffres :** sélection SHAP d'Amine (validation 2024, météo prévue) : Full 29 variables RMSE 1 112 MW ; SHAP-90 10 variables RMSE 1 216 MW.

**Suite :** présentation de demain ; commit à décider.

## 2026-11-25 : diapos, toutes les diapos d'Amine, nouvelles diapos de Yassine, planning

**Objectif :** intégrer toutes les diapos d'Amine au style de la présentation, corriger les variables de CatBoost, remplacer les diapos de Yassine et ajouter le planning à jour.

**Ce qui a été fait :** dans `Présentation/reglage_lightgbm/reglage_lightgbm.tex` :
- les 8 diapos XGBoost d'Amine sont refaites en LaTeX, au style de l'équipe, avec ses chiffres :
  - de 17 à 29 variables ;
  - importance SHAP ;
  - météo prévue ;
  - protocole de sélection par SHAP ;
  - résultats de la sélection ;
  - corrélation de Pearson ;
  - RFE ;
  - profondeur sur 3 années.
  Elles suivent la diapo XGBoost de Yassine. La macro `\diapoA` est supprimée ;
- CatBoost utilise les mêmes 29 variables que les autres : la mention « 37 variables, plus Tempo » est corrigée sur la diapo des variables et dans le tableau de la démarche ;
- diapo des variables : « inertie des bâtiments » remplacé par « moyennes sur 24 h et 72 h » ;
- diapos de Yassine remplacées par `positionnement_serie_temporelle_POWER.pdf`, enregistré sous `collegues/xgboost_serie_temporelle.pdf`. L'hybride n'y figure plus ;
- planning (Gantt) ajouté en dernière diapo, mis à jour au 25/11 :
  - terminés : Open-Meteo, EDA face à SHAP, trois modèles avec les mêmes variables ;
  - en cours : TIGGE, réglage sur 3 années, sélection des variables, incertitude ;
  - à venir : Pearson, hybride, entraînement en météo prévue, test final 2025.

**Résultat :** PDF recompilé, 24 diapos et 69 étapes, vérifié visuellement.

**Chiffres :** aucun nouveau.

**Suite :** faire valider les dates du planning par l'équipe ; commit à décider.

## 2026-11-25 : diapos, encadré « Limite » retiré

**Objectif :** alléger la diapo 15 (XGBoost : la météo prévue).

**Ce qui a été fait :** encadré orange « Limite » retiré, à la demande de Momo (il parlait de l'horizon 24-47 h des prévisions).

**Résultat :** PDF recompilé, 24 diapos.

**Chiffres :** aucun.

**Suite :** rien.
