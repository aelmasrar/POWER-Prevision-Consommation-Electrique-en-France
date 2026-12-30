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

## 2026-11-29 : plan de la semaine (sélection des variables, RFE, analyse des erreurs)

**Objectif :** faire pour LightGBM ce qui est prévu à la diapo « La semaine prochaine », plus les deux méthodes de sélection d'Amine.

**Ce qui a été fait :** plan décidé.
1. **Sélection par SHAP (comme Amine)** : garder les variables qui portent 80, 85, 90 ou 95 % de l'importance SHAP. Différence avec Amine : l'importance est calculée, pour chaque pli de la validation glissante, sur l'année qui précède l'année validée. L'année validée ne sert donc jamais au choix.
2. **Élimination pas à pas (RFE)** : retirer une à une la variable la moins importante (SHAP), de 29 à 1. Validation interne sur 2022 et 2023 ; on garde le nombre de variables qui minimise la RMSE moyenne, puis on évalue sur 2024 (météo mesurée et prévue).
3. **Graphes d'erreur** sur 2024 avec la météo prévue la veille : distribution, carte heure × mois, erreur selon la température, le niveau de conso et le type de jour (férié, pont, vacances), erreur jour par jour.
4. **Biais de 2022 et été** : biais par mois pour chaque année validée.
5. **Entraînement sur la météo prévue** : en attente de TIGGE (Hugo).

**Résultat :** à venir.

**Chiffres :** aucun.

**Suite :** lancer les scripts `selection_variables_lightgbm.py` et `analyse_erreurs_lightgbm.py`.

## 2026-11-29 : sélection des variables (SHAP, RFE) et analyse des erreurs de LightGBM

**Objectif :** tester pour LightGBM les deux méthodes de sélection d'Amine (garder les variables qui portent 80 à 95 % de l'importance SHAP, et l'élimination pas à pas), et voir précisément où le modèle se trompe.

**Ce qui a été fait :**
- `selection_variables_lightgbm.py` (nouveau), méthode `shap` : pour chaque pli, importance SHAP du « jumeau » (sans arbres linéaires) calculée sur l'année qui précède l'année validée. Ensembles SHAP-80 / 85 / 90 / 95 entraînés avec le vrai réglage. 2024 est aussi évaluée en météo prévue. Sortie : `resultats/selection_shap.csv`.
- Même script, méthode `rfe` : de 29 à 1 variable, retrait à chaque tour de la moins importante (SHAP moyen sur 2022 et 2023) ; RMSE interne = moyenne 2022 et 2023 ; nombre retenu p* évalué sur 2024. Sorties : `resultats/selection_rfe.csv`, `figures/lightgbm_11_rfe.png`.
- `analyse_erreurs_lightgbm.py` (nouveau) : modèle officiel, 2024 en météo prévue, mêmes 8 286 heures que RTE. Figures `lightgbm_07` (distribution), `08` (carte heure × mois), `09` (température, niveau de conso, type de jour), `10` (erreur jour par jour), `12` (biais par mois des années validées 2022-2024).

**Résultat :** Ne marche pas pour la sélection : garder les 29 variables reste le meilleur réglage, avec les deux méthodes. L'analyse des erreurs montre trois points faibles nets : les ponts, les pics de froid au-dessus de 75 GW, et l'automne 2022.
- **SHAP :** calculée avant 2022, l'importance de `evt_energie` est presque nulle (la crise n'a pas encore eu lieu). Les petits ensembles la retirent, et le biais de 2023 monte à environ +1 300 MW. En 2024, SHAP-90 (11 variables) fait +14 % de RMSE en météo prévue (Amine trouvait +9 % pour XGBoost).
- **RFE :** en interne (2022-2023), p* = 19 variables, à peine mieux que 29 (1 501 contre 1 537 MW). Sur 2024, ces 19 variables font moins bien que les 29. Les variables retirées (`fin_annee`, `periode_noel`, vacances par zone, `mois`, `nom_ferie`…) n'aidaient pas en 2022-2023 mais aident en 2024.
- **Ponts :** les 2 ponts de 2024 (48 heures) sont surestimés de 2,5 GW en moyenne ; le modèle les traite comme des jours ouvrés. Le pire jour de l'année est le 10 mai (pont de l'Ascension) : +3,2 GW.
- **Pics :** au-dessus de 75 GW, sous-estimation de 1,25 GW (10 heures seulement).
- **Heures :** pires cases janvier 7 h et 18 h, avril et novembre 13 h.
- **2022 :** biais qui grandit d'août (+770 MW) à décembre (+3 700 MW). C'est la baisse de la conso de l'automne 2022 (crise de l'énergie, sobriété). Un modèle entraîné jusqu'en 2021 n'a jamais vu `evt_energie` = 1 et ne peut pas en apprendre l'effet. Aucun réglage ne corrige cela.
- **Été :** en 2024, l'été n'est pas moins bien prévu en MW (MAE 569 contre 780 le reste de l'année, météo mesurée). En 2023, l'été est sous-estimé (biais −580 à −670 MW en juin-juillet).

**Chiffres :**
- Sélection par SHAP, RMSE en MW (2022 / 2023 / 2024 mesurée / 2024 prévue) :
  - toutes (29) : 1 860 / 1 097 / 930 / 997 ;
  - SHAP-80 : 1 706 / 2 325 / 1 655 / 1 625 ;
  - SHAP-85 : 1 789 / 1 878 / 1 303 / 1 294 ;
  - SHAP-90 : 1 889 / 2 097 / 1 097 / 1 139 ;
  - SHAP-95 : 1 975 / 2 187 / 1 057 / 1 089.
- RFE sur 2024 (RMSE mesurée / prévue ; MAPE prévue) : 29 variables 930 / 997 (1,55 %) ; 19 variables 1 013 / 1 074 (1,60 %) ; 17 variables 1 003 / 1 073 (1,62 %).
- Erreurs 2024 en météo prévue :
  - MAE 761 MW, biais −171 MW (RTE : 1 382 et −1 109) ;
  - 90 % des heures entre −1,7 et +1,5 GW (RTE : −3,2 à +1,0) ;
  - part des heures à moins de 1 GW d'erreur : 72 % (RTE 41 %) ; à moins de 2 GW : 95 % (RTE 76 %).
- MAE par type de jour (MW) : ouvré 696, vacances 802, week-end 760, Noël 1 165, férié 816 (biais −409), pont 2 530 (biais +2 530).
- Pires jours (erreur moyenne du jour) : 10/05 +3 222 MW ; 28/03 −2 556 ; 23/02 −2 253 ; 13/08 +2 032 ; 23/01 +2 013 ; 25/11 +1 972.
- Limite : la météo prévue manque du 1er au 19 janvier 2024, donc la vague de froid du 8 au 15 janvier n'est pas dans ces chiffres.

**Suite :**
- Garder les 29 variables ; ne pas reprendre SHAP-90 pour LightGBM.
- Ajouter une variable « pont » (jour ouvré coincé entre un férié et un week-end), calculable à l'avance, puis la tester sur les 3 années.
- Regarder 28/03 et 23/02 (sous-estimés aussi par RTE) et 13/08.
- 2022 : à présenter comme une limite (changement de régime non appris), pas comme un défaut de réglage.
- Entraînement sur la météo prévue : en attente de TIGGE.

## 2026-11-29 : bilan de la sélection des variables et lecture des graphes d'erreur (07 et 10)

**Objectif :** décider si réduire le nombre de variables vaut le coût en erreur, et lire les figures `lightgbm_07_distribution_erreurs.png` et `lightgbm_10_erreur_par_jour.png`.

**Ce qui a été fait :** lecture de `resultats/selection_shap.csv`, `resultats/selection_rfe.csv` et des deux figures. Pas de nouveau calcul.

**Résultat :**
- **Sélection : pas rentable, on garde les 29 variables.**
  - Avec 15 variables (SHAP-95), l'erreur augmente de 9 % en 2024 (météo prévue). Amine trouvait aussi environ +9 % avec XGBoost, donc la sélection ne marche pour aucun des deux modèles.
  - Le +9 % est le cas favorable : sur 2023, SHAP-95 double la RMSE, parce que l'importance calculée sur 2022 a fait retirer `evt_energie` (biais d'environ +1 350 MW). La méthode est instable.
  - Les variables retirées ne coûtent rien (calendrier ou météo déjà dans la base, connues à l'avance), et le temps d'entraînement ne change presque pas. Le seul gain serait la lisibilité, faible puisqu'on explique déjà le modèle par familles.
  - Le boosting ignore déjà de lui-même les variables inutiles. Une sélection risque surtout de retirer des variables qui servent rarement mais beaucoup (Noël, fin d'année, `evt_energie`).
- **Distribution des erreurs (figure 07) :**
  - Les erreurs de LightGBM ont une forme en cloche presque centrée sur 0 (biais −0,17 GW), plus étroite que celle de RTE.
  - RTE est décalé vers la sous-estimation (biais −1,1 GW) et a une longue queue à gauche (jusqu'à −6 GW).
  - LightGBM a une petite queue à droite (surestimations jusqu'à +3 GW, une heure à +5 GW). Ce sont surtout les ponts.
- **Erreur jour par jour (figure 10) :**
  - L'erreur de LightGBM est le plus souvent entre −1 et +1 GW. Celle de RTE est presque toujours négative, autour de −1 à −2 GW.
  - Les erreurs viennent par périodes de plusieurs jours de même signe : surestimation fin janvier, autour du 13 août (creux du 15 août) et fin novembre à décembre ; sous-estimation de fin février à avril et en septembre.
  - Il y a un pic isolé au 10 mai (pont de l'Ascension, +3,2 GW). Ce jour-là, RTE se trompe aussi fortement, mais dans l'autre sens (environ −5 GW).
  - Les 23/02, 27-28/03 sont sous-estimés par les deux modèles, ce qui fait penser à un effet que ni la météo ni le calendrier n'expliquent.

**Chiffres :**
- RMSE 2024 en météo prévue (MW) : 29 variables 997, 15 variables (SHAP-95) 1 089 (+9 %). MAE 761 contre 806. MAPE 1,55 % contre 1,63 %.
- RMSE 2023 : 29 variables 1 097, SHAP-95 2 187.
- Distribution 2024 : 90 % des heures entre −1,7 et +1,5 GW (RTE : −3,2 à +1,0). Part des heures avec moins de 1 GW d'erreur : 72 % (RTE 41 %). Moins de 2 GW : 95 % (RTE 76 %).

**Suite :**
- Dans les slides : « la sélection ne marche pas (+9 %, instable) », avec la figure 07 (cloche resserrée et centrée) et la figure 10 (périodes de même signe, pont du 10 mai).
- Variable « pont » à tester sur les 3 années.

## 2026-11-29 : variable « pont » et instabilité du pli 2023

**Objectif :** corriger la surestimation des ponts (+2,5 GW en 2024) avec une variable connue à l'avance. Noter aussi la nouvelle de TIGGE.

**Ce qui a été fait :**
- `experiences_lightgbm.py` : trois variables ajoutées dans `variables_en_plus`, toutes connues des mois à l'avance (règle des 48 h respectée) :
  - `pont` : jour ouvré non férié coincé entre un férié et un week-end ;
  - `veille_ferie` ;
  - `lendemain_ferie`.
- Erreur et biais sur les heures de pont ajoutés aux résultats (colonnes `mae_ponts`, `biais_ponts`, `heures_ponts`). Le fichier `resultats/experiences_lightgbm.csv` a été réparé : les anciennes lignes ont ces colonnes vides.
- 46 jours de pont repérés de 2012 à 2025, dont 2 à 7 par an. En 2024 : le 10 mai et le 16 août.
- Essais `pont` et `pont_veille_lendemain`, chacun avec 3 graines (42, 1, 2), ainsi que la référence.
- TIGGE : d'après Hugo, la météo prévue pourrait être disponible de 2020 à 2024, et pas sur 2014-2025.

**Résultat :** Marche pour les ponts : leur erreur est divisée par 2 à 4, sur chaque année et pour chaque graine (sauf 2 graines du pli 2023, voir plus bas). Sur l'ensemble des heures, aucun gain net : la différence reste dans le bruit des graines. Constat important : le pli 2023 est instable. Selon la graine, l'arrêt anticipé s'arrête entre 50 et 1 231 arbres, et la MAE de la référence varie de 841 à 1 085 MW. Les décisions prises sur une seule graine (graine 42) pour 2023 sont donc moins solides qu'on le pensait.

**Chiffres :** MAE en MW, moyenne des 3 graines (2022 / 2023 / 2024) :
- référence : 1 391 / 989 / 736. Ponts : 3 851 / 2 898 / 2 497.
- `pont` : 1 397 / 1 545 / 737. Ponts : 1 583 / 3 171 / 1 065. En 2023, deux graines s'arrêtent à 50 arbres (MAE 1 866 et 1 874).
- `pont_veille_lendemain` : 1 384 / 1 028 / 722. Ponts : 1 595 / 711 / 1 014.
- Écarts dus à la graine seule, pour la référence : 2023 de 841 à 1 085 ; 2024 de 723 à 759.

**Suite :**
- Proposer `pont_veille_lendemain` dans `train_lightgbm.py` : erreur des ponts divisée par 2,5 à 4, et MAE 2024 inchangée ou un peu meilleure (722 contre 736 MW en moyenne sur 3 graines).
- Rendre le pli 2023 plus stable avant les prochains choix : patience de l'arrêt anticipé plus longue (300 arbres au lieu de 100), ou moyenne sur 3 graines pour chaque essai.
- TIGGE sur 2020-2024 seulement : entraîner sur la météo mesurée jusqu'en 2019, puis sur la météo prévue de 2020 à 2023, et valider sur 2024 prévue. À comparer avec l'entraînement actuel (tout en mesurée).

## 2026-11-30 : pont, veille et lendemain de férié intégrés au modèle officiel

**Objectif :** mettre dans `train_lightgbm.py` les trois variables testées le 29/11.

**Ce qui a été fait :**
- Nouvelle fonction `ponts_et_feries` dans `train_lightgbm.py`, appelée par `preparer`. Elle ajoute `pont`, `veille_ferie` et `lendemain_ferie` (0/1, en heure de Paris), ce qui fait passer le modèle à 32 variables. Les autres scripts (`evaluer_meteo_prevue.py`, `experiences_lightgbm.py`, `selection_variables_lightgbm.py`, `analyse_erreurs_lightgbm.py`) les reçoivent par `preparer`.
- `experiences_lightgbm.py` : ces variables ne sont plus calculées dans `variables_en_plus`. L'essai `reference` les contient désormais.
- Relance de `train_lightgbm.py` (figures 01 à 06 régénérées) et de `evaluer_meteo_prevue.py`.

**Résultat :** Marche : le modèle est meilleur sur 2024, en météo mesurée comme en météo prévue.

**Chiffres :** validation 2024, avant → après.
- Modèle officiel, météo mesurée (8 783 h) : MAE 727 → 713 MW, RMSE 948 → 921, MAPE 1,45 → 1,42 %, biais −182 → −200 ; arrêt à 2 023 arbres (avant 1 832).
- Météo prévue (8 286 h) : MAE 761 → 744 MW, RMSE 997 → 972, MAPE 1,55 → 1,51 %, biais −171 → −187. RTE J-1 : 1 382 / 1 703 / 2,84 %.
- Importance SHAP de `pont` : 0,17 % (peu d'heures concernées, mais une grosse erreur évitée sur ces heures).

**Suite :**
- Mettre à jour la présentation : 32 variables, nouveaux scores LightGBM.
- Dire à Amine et Maxime que la variable pont aide, pour qu'ils la testent sur XGBoost et CatBoost (même jeu de variables pour les trois modèles).
- Stabiliser le pli 2023 (patience plus longue ou 3 graines).

## 2026-11-30 : variable pont retirée du modèle officiel, reportée à la semaine prochaine

**Objectif :** garder pour la présentation du 1er décembre le modèle déjà présenté (29 variables), et repousser le pont à la semaine prochaine.

**Ce qui a été fait :**
- `train_lightgbm.py` : `preparer` n'appelle plus `ponts_et_feries`. La fonction reste dans le fichier.
- `experiences_lightgbm.py` : les trois variables sont de nouveau calculées dans `variables_en_plus` (essais `pont` et `pont_veille_lendemain`). La référence revient à 29 variables.
- `train_lightgbm.py` relancé : figures 01 à 06 régénérées avec 29 variables.

**Résultat :** Marche : on retrouve exactement les chiffres d'avant, avec 29 variables.

**Chiffres :** validation 2024, météo mesurée : MAE 727 MW, RMSE 948 MW, MAPE 1,45 %, biais −182 MW, arrêt à 1 832 arbres. Météo prévue : 761 / 997 / 1,55 % (inchangé).

**Suite (semaine prochaine) :**
- Intégrer `pont`, `veille_ferie` et `lendemain_ferie` (ajout d'une ligne dans `preparer`). Gain mesuré le 30/11 : MAE 2024 en météo prévue 761 → 744 MW ; erreur des ponts divisée par 2,5 à 4.
- Le proposer à Amine et Maxime pour XGBoost et CatBoost.
- Stabiliser le pli 2023 (patience 300 ou 3 graines).
- Entraînement sur la météo prévue avec TIGGE 2020-2024, si Hugo l'obtient.

## 2026-11-30 : diapos de la séance du 1er décembre

**Objectif** : présenter la sélection des variables et l'analyse des erreurs de LightGBM.

**Ce qui a été fait** : nouvelle présentation `Présentation/selection_erreurs_lightgbm/selection_erreurs_lightgbm.tex` (10 diapos, même style que celle du 26/11) : méthode SHAP-80 à 95, tableau des résultats, RFE (figure 11), distribution des erreurs (07), carte heure × mois (08), situations (09), erreur jour par jour (10), biais par année (12), bilan et semaine prochaine.

**Résultat** : PDF compilé, sans débordement. La variable pont est présentée comme testée et prévue pour la semaine prochaine, pas comme intégrée.

**Chiffres** : ceux des entrées du 29 et du 30/11 (SHAP-90 +14 % sur 2024 prévue, RFE p* = 19, MAE 2024 prévue 761 MW contre 1 382 pour RTE, ponts +2,5 GW).

**Suite** : présenter le 1er décembre.

## 2026-11-30 : diapos du 1er décembre raccourcies

**Objectif** : alléger la présentation.

**Ce qui a été fait** : passage de 10 à 5 diapos : titre, SHAP, RFE, distribution des erreurs (figure 07), carte heure × mois (figure 08). Retirés : biais 2022, situations, erreur jour par jour, bilan.

**Résultat** : on garde les 29 variables. SHAP-95 (15 variables) a été discuté et écarté.

**Chiffres** : SHAP-95 sur 2024 prévue : MAE 806 contre 761 MW, RMSE 1 089 contre 997 MW. Sur 2023 : RMSE 2 187 contre 1 097 MW. Les variables retirées sont surtout du calendrier (fériés, vacances, Noël), donc gratuites à calculer.

**Suite** : présenter le 1er décembre.

## 2026-12-01 : diapos d'équipe (difficultés, semaine prochaine, planning)

**Objectif** : ajouter le point d'équipe à la présentation, à partir des diapos de Hugo, Maxime, Amine et Yassine.

**Ce qui a été fait** : trois diapos ajoutées à la fin de `selection_erreurs_lightgbm.tex` : difficultés par personne, tâches de la semaine prochaine, Gantt mis à jour au 1er décembre.

**Résultat** : la semaine prochaine, tout le monde fait la distribution des erreurs de son modèle (comme LightGBM). Dans le Gantt, la sélection et Pearson passent en terminé ; la météo prévue ECMWF 2022-24, la distribution des erreurs, la variable pont et l'AR 48 h passent en cours.

**Chiffres** : ECMWF 5 mois sur 36 reçus au 30/11 ; incertitude CatBoost 79,8 % en 2025 (ponts 24 %) ; AR 48 h MAE 1 405 contre 1 254 pour XGBoost.

**Suite** : présenter le 1er décembre.

## 2026-12-01 : diapos de l'équipe ajoutées

**Objectif** : réunir les diapos de chacun dans la présentation du 1er décembre.

**Ce qui a été fait** : diapos de Hugo (2), Maxime (2) et Yassine (1) insérées telles quelles depuis leurs PDF (`Présentation/selection_erreurs_lightgbm/equipe/`) ; les 3 diapos d'Amine refaites au style commun.

**Résultat** : 17 diapos. Ordre : Hugo (météo prévue), LightGBM, XGBoost, CatBoost, AR 48 h, puis difficultés, semaine prochaine et planning.

**Chiffres** : aucun nouveau.

**Suite** : présenter le 1er décembre.

## 2026-12-01 : présentation mise à jour (schéma, Amine, Yassine)

**Objectif** : intégrer les nouvelles versions des diapos d'Amine et Yassine.

**Ce qui a été fait** : « Momo » remplacé par « Mohamed » dans les diapos ; schéma du projet ajouté après le titre (sources, base Neon, modèles, tableau de bord) ; 4 nouvelles diapos d'Amine refaites au style commun (protocole, huit essais, pondération des années récentes, Optuna) ; nouvelle diapo de Yassine (AR 48 h, p = 336 choisi par l'AIC).

**Résultat** : 19 diapos.

**Chiffres** : aucun nouveau.

**Suite** : présenter le 1er décembre.

## 2026-12-01 : diapos de Hugo remplacées, diapo « qui a fait quoi »

**Objectif** : mettre à jour la partie météo prévue et montrer la charge de chacun.

**Ce qui a été fait** : nouvelle version des 2 diapos de Hugo (avancement au 01/12, un compte ECMWF par membre) ; ligne de Hugo mise à jour dans les difficultés ; diapo « Qui a fait quoi cette semaine » ajoutée avant les difficultés.

**Résultat** : 20 diapos.

**Chiffres** : heures estimées, à corriger par chacun : Hugo 8 h, Amine 10 h, Maxime 9 h, Yassine 7 h, Mohamed 12 h, soit 46 h au total. ECMWF : 2 à 3 jours au lieu de 8 à 10.

**Suite** : présenter le 1er décembre.

## 2026-12-01 : heures de la diapo « qui a fait quoi » divisées par 2

**Objectif** : corriger les heures estimées.

**Ce qui a été fait** : heures divisées par 2 à la demande de Mohamed.

**Résultat** : Hugo 4 h, Amine 5 h, Maxime 4,5 h, Yassine 3,5 h, Mohamed 6 h, soit 23 h au total.

**Chiffres** : voir Résultat.

**Suite** : présenter le 1er décembre.

## 2026-12-01 : présentation dynamique

**Objectif** : faire apparaître le contenu des diapos au fil de la présentation.

**Ce qui a été fait** : apparitions progressives sur les diapos en LaTeX : schéma (sources, base, modèles, météo prévue, tableau de bord, règles), SHAP (une ligne à la fois puis la conclusion), RFE, distribution, carte, biais 2022, les 4 diapos d'Amine, les tableaux d'équipe (une personne à la fois) et le Gantt (un groupe à la fois, puis « aujourd'hui »). Les diapos reprises des PDF (Hugo, Maxime, Yassine) restent fixes. Phrase « Heures estimées, à corriger » retirée.

**Résultat** : 20 diapos, 66 étapes dans le PDF.

**Chiffres** : aucun nouveau.

**Suite** : présenter le 1er décembre.

## 2026-12-01 : diapo RFE retirée, présentation dynamique partout

**Objectif** : retirer la RFE de la présentation et animer toutes les diapos.

**Ce qui a été fait** : diapo RFE supprimée, et RFE retirée du sous-titre, de « Qui a fait quoi », des difficultés et du Gantt. Les diapos reprises des PDF de Hugo, Maxime et Yassine sont maintenant dévoilées par étapes : des caches blancs disparaissent à chaque clic.

**Résultat** : 19 diapos, 74 étapes dans le PDF.

**Chiffres** : aucun nouveau.

**Suite** : présenter le 1er décembre.

## 2026-12-01 : diapo du biais 2022 retirée

**Objectif** : alléger la partie LightGBM.

**Ce qui a été fait** : diapo « Le biais de 2022 : un changement de régime » supprimée. Aucune autre mention dans la présentation.

**Résultat** : 18 diapos, 70 étapes dans le PDF.

**Chiffres** : aucun nouveau.

**Suite** : présenter le 1er décembre.

## 2026-12-01 : titre de la présentation sur tout le projet

**Objectif** : que la page de titre couvre tout le projet, pas seulement LightGBM.

**Ce qui a été fait** : titre « Projet POWER : point d'avancement » ; sous-titre « Météo prévue, sélection des variables, erreurs, incertitude, AR 48 h » ; auteurs : Hugo, Amine, Maxime, Yassine, Mohamed.

**Résultat** : 18 diapos.

**Chiffres** : aucun nouveau.

**Suite** : présenter le 1er décembre.

## 2026-12-06 : variable pont intégrée au modèle officiel

**Objectif :** faire la tâche de la semaine : mettre `pont`, `veille_ferie` et `lendemain_ferie` dans le modèle officiel de LightGBM.

**Ce qui a été fait :**
- `train_lightgbm.py` : `preparer` appelle de nouveau `ponts_et_feries`. Le modèle passe de 29 à 32 variables. Les autres scripts (`evaluer_meteo_prevue.py`, `experiences_lightgbm.py`, `selection_variables_lightgbm.py`, `analyse_erreurs_lightgbm.py`) les reçoivent par `preparer`.
- `experiences_lightgbm.py` : les trois variables ne sont plus calculées dans `variables_en_plus`. La référence les contient, donc les essais `pont*` sont maintenant identiques à la référence.
- Relance de `train_lightgbm.py` (figures 01 à 06 régénérées avec 32 variables) et de `evaluer_meteo_prevue.py`. Référence à 29 variables relancée dans les mêmes conditions, sans écrire de fichier.

**Résultat :** Marche : le modèle est meilleur sur 2024, en météo mesurée comme en météo prévue.

**Chiffres :** validation 2024, 29 → 32 variables.
- Modèle officiel, météo mesurée (8 783 h) : MAE 727 → 703 MW, RMSE 948 → 921, MAPE 1,45 → 1,40 %, biais −182 → −131 ; arrêt à 1 236 arbres (avant 1 832).
- Météo prévue (8 286 h) : MAE 761 → 744 MW, RMSE 997 → 978, MAPE 1,55 → 1,51 %, biais −171 → −142. RTE J-1 : 1 382 / 1 703 / 2,84 %.
- Importance SHAP : `lendemain_ferie` 0,31 %, `pont` 0,17 %, `veille_ferie` 0,14 %.
- Sur les heures de pont (essais du 29/11, 3 graines) : erreur divisée par 2,5 à 4 sur 2022-2024.
- Les chiffres en météo mesurée diffèrent un peu de l'essai du 30/11 (713 MW, 2 023 arbres) : l'arrêt anticipé tombe ailleurs. Le gain reste net.

**Suite :**
- Proposer les trois variables à Amine (XGBoost) et Maxime (CatBoost), avec la fonction `ponts_et_feries`, pour garder le même jeu de variables dans les trois modèles.
- Mettre à jour les diapos : 32 variables, nouveaux scores.
- Stabiliser le pli 2023 (patience 300 ou 3 graines).

## 2026-12-06 : norme infinie et queues de la distribution des erreurs

**Objectif :** suivre la remarque de l'encadrant : regarder les queues de la distribution des erreurs (norme infinie, grosses erreurs), pas seulement la MAE et la RMSE.

**Ce qui a été fait :**
- Nouveau script `queues_erreurs_lightgbm.py`. Indicateurs : norme infinie (max |erreur|), plus forte sur- et sous-estimation, quantiles 0,1 % / 1 % / 99 % / 99,9 %, heures au-delà de 2 et 3 GW, et les 10 pires heures avec leur type de jour. Comparaison 32 variables (avec pont), 29 variables et RTE J-1, sur les mêmes heures, en validation glissante 2022, 2023, 2024 (météo mesurée) et sur 2024 en météo prévue.
- Sorties : `resultats/queues_erreurs_lightgbm.csv` et `figures/lightgbm_13_queues_erreurs.png`.
- Le pli 2023 à 32 variables donnait une MAE de 1 837 MW. Recherche de la cause : patience 300, courbe sans arrêt anticipé, une variable à la fois, 3 graines, linear_lambda 1 000, sans arbres linéaires. Résultats dans `resultats/arbres_lineaires_3graines.csv`.

**Résultat :** Marche pour 2024 : le pont réduit nettement la plus grosse erreur. Constat important : ce sont les arbres linéaires qui rendent le pli 2023 instable, pas le pont.

**Chiffres :**
- 2024, météo prévue (8 286 h) : norme infinie 6 358 → 4 742 MW avec le pont, quantile 99,9 % +3 675 → +3 497, heures > 2 GW 441 → 426. RTE J-1 : norme infinie 8 170 MW, 1 986 heures > 2 GW.
- 2024, météo mesurée : norme infinie 6 200 → 4 585 MW. Les pires heures restent autour de Noël (26/12 : +4,6 GW) et du pont de l'Ascension (10/05 : +3,7 GW).
- 2022 : norme infinie 9 255 MW (18-19/12/2022, crise de l'énergie). RTE : 8 812 MW.
- Pli 2023, arbres linéaires : selon la graine, l'arrêt tombe à environ 50 arbres (MAE environ 1 870 MW), avec 29 variables + pont, + veille ou + lendemain. Sans arbres linéaires, les 3 graines sont stables : 32 variables MAE 830 à 880, norme infinie 4,8 à 5,6 GW ; 29 variables MAE 885 à 917, norme infinie 7,5 à 8,0 GW.
- 32 variables, moyenne de 3 graines, avec / sans arbres linéaires : 2022 MAE 1 387 / 1 369 ; 2023 1 395 / 863 ; 2024 700 / 725 (pics > 75 GW : 1 046 / 1 362). Moyenne des 3 années : MAE 1 161 / 986, norme infinie 7 627 / 6 802 MW.

**Suite :**
- Décider si on garde les arbres linéaires : meilleurs sur 2024 et sur les pics, mais instables sur 2023.
- Modèle par région : la base Neon n'a la conso et la météo que pour la France. Il faut télécharger la conso régionale (RTE éCO2mix, ODRÉ) et la météo par région.
- Tableau des risques (fréquence, impact) pour la diapo de la semaine prochaine.

## 2026-12-06 : autre piste pour les pics de froid, sans arbres linéaires

**Objectif :** trouver une façon de mieux prévoir les pics de froid avec des arbres normaux (stables), pour ne plus dépendre des arbres linéaires (instables sur 2023).

**Ce qui a été fait :**
- Validation glissante 2022, 2023, 2024 en météo mesurée, 32 variables, arbres normaux.
- Pistes testées (graine 42) : degrés-jours de chauffage (`hdd24 = max(0, 15 - temp_moy_24h)`, `hdd72`), cible = écart à `moy_7j_48h`, cible = résidu d'une base thermique linéaire (gradient de chauffage par heure, ajusté sur le train seul).
- Puis 3 graines pour les deux meilleures et leur moyenne (50/50).
- Scripts : `experiences/pics_froid_pistes.py`, `experiences/pics_froid_moyenne.py`. Résultats : `resultats/pics_froid_pistes.csv`, `resultats/pics_froid_moyenne_3graines.csv`.

**Résultat :** la moyenne « arbres normaux + degrés-jours » et « résidu thermique + degrés-jours » bat les arbres linéaires en moyenne sur 3 ans et sur les heures froides, et reste stable selon la graine. Elle reste moins bonne que les arbres linéaires sur les pics > 75 GW de 2024.

**Chiffres (moyenne de 3 graines, MAE en MW) :**
| | 2022 | 2023 | 2024 | Moyenne | Norme inf. moy. | Pics > 75 GW 2024 |
|---|---|---|---|---|---|---|
| Arbres linéaires (officiel) | 1 387 | 1 395 | 700 | 1 161 | 7 627 | 1 046 |
| Arbres normaux | 1 369 | 863 | 725 | 986 | 6 802 | 1 362 |
| Normaux + degrés-jours | 1 375 | 888 | 735 | 999 | 6 660 | 1 381 |
| Moyenne dj / résidu thermique | 1 402 | 831 | 714 | 982 | 6 655 | 1 181 |

- Heures froides (temp_moy_24h < 3 °C) en 2024 : 1 109 MW pour la moyenne, 1 234 MW pour les degrés-jours seuls.
- L'écart à `moy_7j_48h` dégrade tout (pics 2024 : 1 938 MW).
- Les arbres linéaires changent encore d'une exécution à l'autre : 2023 à 1 031 MW ici, 1 837 MW lors d'un essai précédent.

**Suite :**
- Décider si on remplace les arbres linéaires par la moyenne dj / résidu thermique dans `train_lightgbm.py`.

## 2026-12-06 : arbres linéaires pour les pics, moyenne dj / résidu pour le reste

**Objectif :** tester l'idée de prendre le modèle à arbres linéaires seulement pour les pics de froid et la moyenne dj / résidu thermique ailleurs.

**Ce qui a été fait :**
- Mêmes plis (2022, 2023, 2024, météo mesurée) et mêmes 3 graines (42, 1, 2).
- Le choix du modèle se fait avec une information connue la veille : la prévision de la moyenne (seuil 70 ou 75 GW), la température lissée (seuil 3 ou 5 °C), ou une bascule douce (poids du linéaire qui passe de 0 à 1 entre 65 et 80 GW prévus). Variante testée en plus : moyenne simple des 3 modèles.
- Script : `experiences/pics_froid_aiguillage.py`. Résultats : `resultats/pics_froid_aiguillage.csv`.

**Résultat :** l'aiguillage marche. La bascule douce reprend les pics des arbres linéaires et garde la stabilité de la moyenne ailleurs. La moyenne des 3 modèles a la meilleure MAE, mais elle est moins bonne sur les pics.

**Chiffres (moyenne de 3 graines, MAE en MW) :**
| | 2022 | 2023 | 2024 | Moy. | Norme inf. moy. | Froid moy. | Pics > 75 GW 2024 |
|---|---|---|---|---|---|---|---|
| Arbres linéaires seuls | 1 342 | 1 119 | 740 | 1 067 | 7 136 | 1 633 | 1 070 |
| Moyenne dj / résidu | 1 402 | 831 | 714 | 982 | 6 655 | 1 577 | 1 181 |
| Bascule douce 65-80 GW | 1 387 | 841 | 714 | 981 | 6 327 | 1 540 | 1 097 |
| Linéaire si prévu > 75 GW | 1 390 | 835 | 714 | 980 | 6 182 | 1 543 | 1 144 |
| Moyenne des 3 | 1 350 | 865 | 702 | 972 | 6 594 | 1 563 | 1 119 |

- Les écarts de MAE entre ces variantes (environ 10 MW) sont du même ordre que l'écart d'une graine à l'autre.

**Suite :**
- Choisir entre la bascule douce et la moyenne des 3, puis l'intégrer dans `train_lightgbm.py`. Valider ensuite sur 2024 en météo prévue.

## 2026-12-06 : diapos du comité de pilotage (COPIL)

**Objectif :** préparer les 3 diapos du COPIL (7 min, 2 orateurs) : projet, équipe et livrables (1 min) ; planning révisé contre initial, avec les heures globales et par tâche, les décalages et leur solution (3 min) ; indicateurs de suivi (3 min).

**Ce qui a été fait :**
- `Présentation/copil/POWER_COPIL.pptx`, au style du comité d'organisation v6. Généré par `Présentation/copil/construire_copil.js` (pptxgenjs).
- Diapo 1 : objectif, rôles des 5 membres, 6 livrables avec leur état.
- Diapo 2 : Gantt initial / révisé de 10 tâches, heures initiales et révisées par tâche (650 h → 700 h), écarts. Trois décalages avec leur solution : données +1 semaine, météo prévue ajoutée, test 2025 +3 semaines.
- Diapo 3 : LightGBM face à RTE sur 2024 en météo prévue (MAE 744 contre 1 382 MW, norme infinie 4,7 contre 8,2 GW, 426 contre 1 986 h au-dessus de 2 GW, MAE par saison). Suivi du projet : +7,7 % d'heures, 3 décalages, 1 part TIGGE sur 5 reçue, 33 commits et 90 entrées de journal.
- Le texte à dire est dans les notes de chaque diapo.

**Résultat :** le fichier passe la validation. Rendu vérifié pour les diapos 1 et 2. Le graphique de la diapo 3 n'a pas pu être vu : l'aperçu macOS n'affiche pas les graphiques.

**Chiffres :** heures par tâche estimées (total 650 h et 700 h repris de la v6), à recaler sur le Google Doc des heures.

**Suite :** vérifier les heures par tâche et la date du COPIL (mise au 15/12), puis choisir les 2 orateurs.

## 2026-12-06 : COPIL, planning refait à partir du planning de base

**Objectif :** reprendre la diapo planning du COPIL à partir du planning de base (comité d'organisation v6) et du planning présenté le 25/11, et corriger les livrables.

**Ce qui a été fait :**
- Les phases du planning de base sont en gras, avec leur barre grise et leurs heures initiales. Les tâches du planning du 25/11, mises à jour au 06/12, sont dessous avec leurs heures révisées.
- Test final 2025 remis du 18 au 24 janvier, comme sur le planning du 25/11.
- Ligne « Gestion de projet » retirée ; les heures des phases sont recalculées (total toujours 650 h → 700 h).
- Livrable « Rapport et soutenance, au fil de l'eau » remplacé par « Document de suivi » (journaux, comptes rendus, heures, difficultés).

**Résultat :** le fichier passe la validation. Rendu des diapos 1 et 2 vérifié.

**Chiffres :** les heures par phase et par tâche restent des estimations, à recaler sur le Google Doc.

**Suite :** vérifier les heures et la date du COPIL.

## 2026-12-06 : COPIL, Gantt repris du planning du 1er décembre

**Objectif :** aligner la diapo planning du COPIL sur le dernier Gantt (1er décembre), mis à jour au 6 décembre.

**Ce qui a été fait :**
- Les 20 tâches du Gantt du 1er décembre sont reprises, avec les mêmes dates, et rangées sous les 5 phases du planning de base (barre grise).
- État mis à jour au 6 décembre :
  - distribution des erreurs et variable « pont » passées à terminé ;
  - valeurs extrêmes passées en cours ;
  - météo prévue ECMWF prolongée jusqu'au 21/12 (file d'attente du serveur) ;
  - validation sur 3 ans en météo prévue décalée au 14/12 → 04/01.
- Heures données par phase seulement : pas d'heures par sous-tâche.
- Jalons : COPIL le 14/12, soutenance le 01/02. Ligne « aujourd'hui, 6 déc. ».
- Colonne de droite « Décalages et solutions » : données +1 semaine, ECMWF +11 jours, test 2025 +3 semaines, tâches ajoutées.

**Résultat :** le fichier passe la validation. Rendu de la diapo 2 vérifié.

**Chiffres :** heures par phase estimées (650 h → 700 h au total).

**Suite :** recaler les heures sur le Google Doc des heures.

## 2026-12-06 : COPIL du 9 décembre refait en LaTeX, écarts recalculés

**Objectif :** refaire les 3 diapos du COPIL du 9 décembre en LaTeX, au style bleu des présentations précédentes, avec des écarts qui collent aux barres du Gantt.

**Ce qui a été fait :**
- `Présentation/copil/copil.tex` et `copil.pdf` (Beamer, préambule repris de `reglage_lightgbm.tex`). Le PowerPoint est supprimé.
- Le Gantt est calculé à partir des dates par `Présentation/copil/generateur/construire_copil.py`, qui lit `dates_planning.py` et `copil_modele.tex`.
- Décalage de fin = fin révisée (dernière tâche de la phase) moins fin du planning de base. État des tâches au 9 décembre, vérifié par le script : terminé si la tâche finit avant, en cours si elle chevauche cette date, à venir si elle commence après.
- Rapport et soutenance : début au 28 décembre. COPIL au 9 décembre (jalon), plus de ligne « aujourd'hui ».
- Réglage sur 3 années et incertitude prolongés au 14/12 (encore en cours le 9/12). Validation en météo prévue décalée au 21/12 → 04/01, après la fin de l'archive ECMWF.

**Résultat :** compilé avec tectonic, les 3 pages vérifiées à l'écran, aucun chevauchement.

**Chiffres (par phase) :**
| Phase | Fin prévue | Fin révisée | Décalage | Heures |
|---|---|---|---|---|
| Données et qualité | 02/11 | 21/12 | +49 j | 150 → 270 |
| Modèles et ablation | 15/12 | 14/12 | à l'heure | 250 → 250 |
| Optimisation, test 2025 | 04/01 | 25/01 | +21 j | 50 → 40 |
| Tableau de bord | 19/01 | 25/01 | +6 j | 100 → 50 |
| Rapport et soutenance | 31/01 | 31/01 | à l'heure | 100 → 90 |
| Total | | | | 650 → 700 (+50 h, +7,7 %) |

- Les heures par phase restent des estimations.

**Suite :** recaler les heures sur le Google Doc ; confirmer avec Maxime la fin de l'incertitude.

## 2026-12-06 : COPIL recalé sur la soutenance du 20 janvier

**Objectif :** caler le planning du COPIL sur la soutenance du 20 janvier, ne plus prévoir de baisse d'heures pour les phases à venir, et rendre le décalage de fin lisible.

**Ce qui a été fait :**
- Test final 2025 du 5 au 8 janvier, juste après la validation en météo prévue (21/12 → 04/01). Tableau de bord jusqu'au 15/01. Rapport et soutenance du 28/12 au 20/01 (fin du planning de base aussi mise au 20/01).
- Heures : les phases en cours ou à venir gardent leur budget initial. Seules les données dépassent (+120 h). Total 650 → 770 h (+18,5 %).
- Nouvelles colonnes « fin prévue » et « fin révisée » à côté du décalage, avec la définition sous le Gantt : décalage = fin révisée (dernière tâche de la phase) − fin prévue au planning de base ; négatif = en avance.

**Résultat :** compilé, les 3 pages vérifiées à l'écran.

**Chiffres :**
| Phase | Fin prévue | Fin révisée | Décalage | Heures |
|---|---|---|---|---|
| Données et qualité | 02/11 | 21/12 | +49 j | 150 → 270 |
| Modèles et ablation | 15/12 | 14/12 | −1 j | 250 → 250 |
| Optimisation, test 2025 | 04/01 | 08/01 | +4 j | 50 → 50 |
| Tableau de bord | 19/01 | 15/01 | −4 j | 100 → 100 |
| Rapport et soutenance | 20/01 | 20/01 | 0 j | 100 → 100 |
| Total | | | | 650 → 770 |

**Suite :** remplacer les +120 h estimées des données par les heures réelles du Google Doc.

## 2026-12-06 : COPIL, diapos allégées

**Objectif :** alléger les diapos du COPIL.

**Ce qui a été fait :**
- Diapo 1 : « Mohamed (Momo) » devient « Mohamed » ; « (sprints d'une semaine, Notion et Git) » retiré.
- Diapo 2 : la colonne « Décalages et solutions » est réduite à des mots-clés, une cause et une solution par décalage (données, optimisation, heures) ; la phrase qui définit le décalage de fin est retirée.

**Résultat :** compilé, diapos 1 et 2 vérifiées à l'écran.

**Chiffres :** aucun nouveau.

**Suite :** recaler les heures sur le Google Doc.

## 2026-12-06 : COPIL, rôles élargis

**Objectif :** donner dans la diapo 1 des rôles qui couvrent tout le projet, pas seulement la tâche en cours.

**Ce qui a été fait :** rôles de la diapo 1 :
- Mohamed : chef de projet, LightGBM ;
- Hugo : LightGBM, données météo mesurée et prévue ;
- Amine : XGBoost, tableau de bord ;
- Maxime : base de données, CatBoost, incertitude ;
- Yassine : XGBoost, séries temporelles, hybride.

**Résultat :** compilé, diapo vérifiée à l'écran.

**Chiffres :** aucun nouveau.

**Suite :** faire valider les rôles par l'équipe.

## 2026-12-06 : COPIL, diapos moins denses

**Objectif :** rendre les 3 diapos du COPIL moins denses.

**Ce qui a été fait :**
- Diapo 1 : objectif en une phrase ; une ligne courte par livrable ; cartes moins hautes.
- Diapo 2 : noms de tâches raccourcis (sans les années ni les parenthèses) ; « Total » au lieu de « Total équipe (5 membres) » ; décalages en trois blocs (titre, cause, → solution).
- Diapo 3 : sous-titre raccourci ; MAPE retirée ; libellés des 4 indicateurs de suivi raccourcis.

**Résultat :** compilé, les 3 pages vérifiées à l'écran.

**Chiffres :** aucun nouveau.

**Suite :** recaler les heures sur le Google Doc.

## 2026-12-08 : diapos LightGBM de la semaine (pont, erreurs extrêmes, pics de froid)

**Objectif :** préparer la partie LightGBM de la séance de la semaine.

**Ce qui a été fait :** nouvelle présentation `Présentation/pont_queues_pics_lightgbm/pont_queues_pics_lightgbm.tex`, même style bleu que celle du 1er décembre. Une page de titre et 4 diapos dévoilées au fil des clics :
- variable pont : 29 → 32 variables, tableau 2024 en météo prévue face à RTE, erreur sur les ponts ;
- erreurs extrêmes : figure 13, plus grosse erreur, heures au-delà de 2 et 3 GW ;
- instabilité des arbres linéaires : barres 2022 / 2023 / 2024 / pics 2024, arbres linéaires face aux arbres normaux ;
- piste de la bascule entre 65 et 80 GW prévus, présentée comme piste et pas comme modèle officiel.

**Résultat :** PDF compilé ; les 5 pages ont été vérifiées à l'écran, sans débordement.

**Chiffres :** ceux des entrées du 29/11 et du 06/12.
- 2024 en météo prévue : MAE 761 → 744 MW (RTE : 1 382), plus grosse erreur 6 358 → 4 742 MW (RTE : 8 170).
- Heures au-delà de 2 GW : 426 (RTE : 1 986). Au-delà de 3 GW : 63 (RTE : 565).
- Bascule : MAE 981, pics 2024 : 1 097 MW.

**Suite :** présenter. Choisir entre la bascule et la moyenne des 3 modèles, puis valider sur 2024 en météo prévue. Transmettre la variable pont à Amine et Maxime.

## 2026-12-08 : texte de l'oral du COPIL

**Objectif :** écrire ce qu'on dit à l'oral au comité de pilotage du 9 décembre (7 minutes, 3 diapos).

**Ce qui a été fait :**
- `Présentation/copil/oral_copil.md` : le texte de chaque diapo (1, 3 et 3 minutes), avec les gestes à faire, puis les questions probables du jury et leurs réponses.
- Diapo 3 du COPIL : « 1 sur 5 » parts ECMWF reçues passe à « 2 sur 5 », car la part de Momo est poussée depuis le 07/12. Corrigé dans `copil.tex` et `generateur/copil_modele.tex`, puis PDF recompilé.

**Résultat :** le texte fait environ 850 mots, soit à peu près 7 minutes.

**Chiffres :** aucun nouveau (ceux des diapos du COPIL).

**Suite :** choisir les 2 personnes qui présentent, et répéter avec un chronomètre.

## 2026-12-09 : présentation de la séance (Momo + Maxime, problèmes, Gantt avec vacances)

**Objectif :** préparer la présentation de la semaine avec mes diapos, celles de Maxime, la présentation du sujet, les problèmes rencontrés et le Gantt, en y faisant apparaître les vacances.

**Ce qui a été fait :**
- Nouvelle présentation `Présentation/seance_semaine_7_decembre/seance_semaine_7_decembre.tex`, dans le même style bleu. Ordre des diapos :
  - titre ;
  - le projet en un schéma (repris du 1er décembre) ;
  - intercalaire Mohamed, puis mes 4 diapos (pont, erreurs extrêmes, arbres linéaires, bascule) ;
  - intercalaire Maxime, puis ses 3 diapos telles quelles (conso par région, régions face au froid, CatBoost avec les ponts), copiées dans `equipe/maxime_regions_ponts.pdf` ;
  - les problèmes rencontrés (Mohamed, Hugo, Maxime), avec leur état ;
  - le Gantt.
- Gantt généré par `gantt_vacances.py` à partir des dates du COPIL (`copil/generateur/dates_planning.py`). Les vacances (Toussaint du 17/10 au 01/11, Noël du 19/12 au 03/01) y apparaissent en bandes orange clair.

**Résultat :** PDF compilé, 13 diapos (28 pages avec les étapes). Chaque diapo vérifiée à l'écran.

**Chiffres :** ceux des entrées du 29/11, du 06/12 et du 08/12, et des diapos de Maxime : 1 367 424 lignes régionales ; 407 Mo utilisés sur 500 dans Neon ; MAPE des ponts dans CatBoost 7,9 % → 3,0 %.

**Suite :** vérifier les dates de vacances avec le calendrier de l'école (j'ai pris le calendrier national). Ajouter les diapos de Hugo, Amine et Yassine s'ils en envoient.

## 2026-12-09 : présentation de la séance, ajout des diapos d'Amine et de Hugo

**Objectif** : compléter la présentation de la semaine avec les diapos reçues d'Amine et de Hugo.

**Ce qui a été fait** :
- PDF copiés dans `Présentation/seance_semaine_7_decembre/equipe/` : `amine_xgboost_ponderation.pdf` (6 pages), `hugo_regional.pdf` (3 pages).
- Ordre : Mohamed, Amine (après les erreurs extrêmes LightGBM), Maxime, Hugo (après la conso par région de Maxime), problèmes, Gantt.
- Tableau des problèmes : une ligne Amine (erreurs extrêmes, pondération temporelle) et une ligne Hugo (passage au régional).
- Sous-titre de la page de titre mis à jour.

**Résultat** : 39 pages, 24 diapos, chaque nouvelle page vérifiée à l'écran.

**Chiffres repris des diapos** :
- Amine : pire erreur 13 250,6 MW, 7,44 fois le RMSE (1 779,9 MW) ; pondération temporelle RMSE 1 684,2 → 1 619,4 MW (−3,85 % en CV).
- Hugo : MAE national → régional, validation 2022-2024 en météo prévue : LightGBM 2 106 → 1 995 MW, XGBoost 2 120 → 1 899, CatBoost 2 422 → 1 924.

**Suite** : manque Yassine ; dates de vacances à confirmer avec le calendrier de l'école.

## 2026-12-13 : test gaussien des erreurs, double prédiction (conso + σ), bascule sans fuite

**Objectif** : consignes de la séance du 9 décembre. (1) tester si les erreurs de LightGBM sont gaussiennes ; (2) moyenne et variance non biaisées, densité de probabilité ; (3) prédire un écart-type σ en plus de la conso, pour détecter les anomalies, et décider quand utiliser les arbres linéaires avec ce qu'on connaît la veille, sans savoir à l'avance qu'il y aura une valeur extrême.

**Ce qui a été fait** :
- Nouveau script `incertitude_lightgbm.py`. LightGBM, matplotlib, pyarrow, python-dotenv, sqlalchemy et psycopg installés dans le `.venv` du projet (ils n'y étaient pas).
- Prédictions hors échantillon 2016-2023 : pour chaque année Y, entraînement jusqu'à Y-2, arrêt anticipé sur Y-1, prédiction de Y. Arbres normaux (N) et arbres linéaires (L), 32 variables.
- Modèle σ : LightGBM sur |erreur hors échantillon − médiane de l'année| (sans retirer le biais annuel, le biais de la crise 2022 était appris comme de l'incertitude : σ 2,4 fois trop grand). σ = √(π/2) · E|erreur|.
- Bascules testées : poids des arbres linéaires selon la conso prévue, le σ prévu ou la température prévue. Seuils choisis sur 2022-2023, testés sur 2024 en météo prévue ; puis en croisé (choix sur 2022, test 2023, et l'inverse). Référence « triche » : linéaire si la vraie conso > 75 GW.
- Figures `lightgbm_14_residus_gauss.png` (densité + loi normale + QQ-plot) et `lightgbm_15_double_prediction.png` (bande ± 1,96 σ, σ prévu contre erreur réelle). Résultats dans `resultats/incertitude_lightgbm.csv`.

**Résultat** :
- Les erreurs ne sont pas gaussiennes : queues épaisses, surtout côté surestimation. Divisées par le σ prévu, elles s'en rapprochent (kurtosis 1,16 → 0,42) : une partie des queues vient de ce que l'incertitude change d'une heure à l'autre.
- Le σ prévu classe les heures risquées, mais faiblement (corrélation 0,28 avec |erreur|), et il est encore trop large en 2024 (erreur / σ a un écart-type de 0,66 au lieu de 1). Le seuil d'anomalie calé sur 2022-2023 (k = 4,2) ne signale aucune heure de 2024.
- Aucune bascule n'est stable d'une année à l'autre. Même en trichant (en sachant quand la conso dépasse 75 GW), la bascule ne gagne rien : sur 2023 les arbres linéaires sont moins bons sur les pics (2 916 contre 2 756 MW).
- La moyenne simple des deux modèles (moitié-moitié), sans aucun seuil donc sans fuite possible, est la meilleure ou presque partout.

**Chiffres** :
- Erreurs 2024, météo prévue (8 286 h) : moyenne −178 MW, écart-type (n−1) 1 002 MW, asymétrie 0,20, kurtosis en excès 1,16, Jarque-Bera 517 (p ≈ 1e-113). Au-delà de 3σ : 80 h (22 attendues pour une normale) ; au-delà de 4σ : 5 h (0,5 attendue).
- Erreurs 2016-2023 hors échantillon (70 130 h) : moyenne +735 MW, écart-type 1 547 MW, asymétrie 1,07, kurtosis 3,6, au-delà de 4σ : 315 h (4,4 attendues).
- σ : les 10 % d'heures au σ le plus haut contiennent 106 des 491 heures à plus de 2 GW d'erreur (22 %, contre 10 % au hasard). Couverture de ± 1,96 σ : 99,3 % (95 % visé).
- 2024 météo prévue, MAE / RMSE / norme infinie (MW) : normaux 776 / 1 018 / 4 775 ; linéaires 755 / 988 / 4 748 ; moitié-moitié 750 / 982 / 4 393 ; ancienne bascule 65-80 GW 775 / 1 016 / 4 775. 2024 n'a que 10 h au-dessus de 75 GW.
- Croisé, test 2023 : MAE normaux 1 935, linéaires 1 882, moitié-moitié 1 890, bascule σ 1 878. Test 2022 : normaux 1 427, linéaires 1 423, moitié-moitié 1 372 (meilleure), bascule σ 1 409.

**Suite** :
- Remplacer la bascule 65-80 GW par la moyenne normaux + linéaires dans `train_lightgbm.py`, puis valider sur 2024 en météo prévue.
- Recaler l'échelle de σ (le modèle σ sur-estime) : par exemple calibrer σ sur l'année la plus récente, ou passer à une régression quantile.
- À montrer en séance : figure 14 (pas gaussien) et le tableau des bascules.

## 2026-12-15 : LightGBM validé en météo prévue lue dans Neon

**Objectif** : utiliser la météo prévue maintenant chargée dans Neon (table `meteo_prevue`) pour l'entraînement LightGBM.

**Ce qui a été fait** :
- Table `meteo_prevue` de Neon : prévision Open-Meteo de la veille (« previous runs, day1 »), France seulement, du 19/01/2024 au 31/12/2025. Rien avant 2024, donc pas de quoi entraîner sur de la météo prévue : l'entraînement reste en météo mesurée (≤ 2023).
- Option `METEO=prevue` ajoutée à `train_lightgbm.py` : la météo de 2024 est remplacée par la prévue lue dans Neon (requête limitée à 2024 ; 2025, le test, n'est pas lue). Températures lissées 24 h / 72 h recalculées sur la prévue. Arrêt anticipé et scores sur les heures où la prévision est complète. Le même modèle est aussi scoré en météo mesurée sur les mêmes heures.
- Figures à part : `figures/lightgbm_prevue_01` à `06` (les figures officielles ne bougent pas). Semaine de janvier décalée au 22-29/01 (la prévue commence le 19/01).
- Lancer : `METEO=prevue .venv/bin/python train_lightgbm.py`.

**Résultat** : en météo prévue, LightGBM reste deux fois meilleur que RTE J-1. La prévision météo coûte 46 MW de MAE par rapport à la météo mesurée.

**Chiffres** (validation 2024, 8 286 h communes, arbres linéaires, arrêt à 1 807 arbres) :
- LightGBM, météo prévue : MAE 755 MW, RMSE 988, MAPE 1,53 %, biais −208.
- Même modèle, météo mesurée : MAE 709, RMSE 918, MAPE 1,44 %, biais −243.
- RTE J-1 : MAE 1 382, RMSE 1 703, MAPE 2,84 %, biais −1 109.
- Naïve 7 jours : MAE 2 912.
- SHAP par famille : calendrier 32 %, passé de la conso 31 %, météo 27 %, événements 10 %.

**Suite** :
- Pour entraîner sur de la météo prévue, il faudrait l'archive TIGGE (2022-2024, les 5 parts sont maintenant sur GitHub) chargée dans Neon ou fusionnée.
- 2025 est dans `meteo_prevue` : prête pour le test final, à n'utiliser qu'une fois.

## 2026-12-15 : LightGBM entraîné sur la météo prévue TIGGE (2022-2024)

**Objectif** : entraîner LightGBM sur de la météo prévue, pas seulement valider avec. Neon n'a que la prévision Open-Meteo (19/01/2024 -> 2025), mais les 5 parts TIGGE de l'équipe couvrent 02/2022 -> 12/2024.

**Ce qui a été fait** :
- `train_lightgbm.py` : nouveau mode `METEO=tigge`. Il fusionne les 5 parquets de `donnees/meteo_prevue_tigge/` (code_region FR) et remplace la météo de 2022, 2023 et 2024 ; 2016-2021 restent en mesurée. Les heures sans prévision sont retirées (trous : 01/2022, 08/2022, 01/2023, 05/2024). Figures `lightgbm_tigge_*`.
- `meteo_prevue_lightgbm.py` : modèle M (entraîné en mesurée) contre modèle T (entraîné avec TIGGE 2022-23). Chacun est scoré sur 2024 en météo mesurée, TIGGE et Open-Meteo, sur les mêmes 7 474 h. Arrêt anticipé sur 2024 TIGGE.

**Résultat** :
- Entraîner sur la même source que celle de la prédiction compte : M en TIGGE fait 823 MW, T en TIGGE fait 752 MW.
- Les deux combinaisons cohérentes se valent : M + Open-Meteo fait 749 MW, T + TIGGE fait 752 MW.
- TIGGE est 0,6 °C plus froid que la météo mesurée, chaque année (écart absolu 0,8 °C). Open-Meteo est presque sans biais (−0,1 °C, écart absolu 0,48 °C).
- TIGGE s'arrête au 01/01/2025, donc pour le test 2025 seule la prévision Open-Meteo de Neon est disponible.

**Chiffres** (MAE / RMSE en MW, 2024, 7 474 h) :

| Modèle | Mesurée | TIGGE | Open-Meteo |
|---|---|---|---|
| M (train mesurée) | 707 / 917 | 823 / 1 061 | 749 / 986 |
| T (train TIGGE 22-23) | 809 / 1 057 | 752 / 975 | 837 / 1 101 |

- RTE J-1 : 1 349 / 1 663 ; naïve 7 jours : 2 948.
- Run officiel `METEO=tigge` (7 971 h) : LightGBM 774 / 1 008 ; même modèle en mesurée 836 ; RTE 1 402.

**Suite** :
- Pour le test 2025, garder le modèle M avec Open-Meteo, sauf si TIGGE 2025 est téléchargé.
- Corriger le biais de −0,6 °C de TIGGE (points de grille contre stations ?) avant de l'utiliser.

## 2026-12-15 : météo prévue TIGGE, trous comblés au lieu de retirés

**Objectif** : ne plus retirer les heures sans prévision TIGGE ; les combler avec l'autre source.

**Ce qui a été fait** :
- `train_lightgbm.py` : nouvelle fonction `meteo_tigge_comblee()` (TIGGE, puis Open-Meteo de Neon là où TIGGE manque) et option `avec_meteo_prevue(..., combler=True)`.
- Mai 2024 est comblé par Open-Meteo. Janvier 2022, août 2022 et janvier 2023 sont comblés en météo mesurée (aucune prévision n'existe avant 2024 hors TIGGE) : 1 517 h en 2022 et 744 h en 2023.
- Aucune heure retirée : 105 025 h d'entraînement pour les deux modèles. Comparaison sur 8 286 h de 2024.

**Résultat** :
- Le modèle entraîné avec TIGGE (T) fait moins bien que le modèle entraîné en mesurée (M) : 784 MW en TIGGE contre 754 MW pour M en Open-Meteo.
- Le meilleur montage réaliste devient M + Open-Meteo, qui est aussi le seul disponible pour 2025.
- T s'arrête plus tôt (1 749 arbres au lieu de 2 470 dans l'essai précédent).

**Chiffres** (MAE / RMSE en MW, 2024, 8 286 h) :

| Modèle | Mesurée | TIGGE | Open-Meteo |
|---|---|---|---|
| M (train mesurée) | 709 / 917 | 820 / 1 054 | 754 / 987 |
| T (train TIGGE, trous comblés) | 818 / 1 065 | 784 / 1 014 | 857 / 1 124 |

- RTE J-1 : 1 382 / 1 703.
- Run officiel `METEO=tigge` (8 783 h) : 808 / 1 051 ; RTE 1 428.

**Suite** : garder M avec Open-Meteo pour le test 2025 ; corriger le biais de −0,6 °C de TIGGE avant de le réutiliser.

## 2026-12-15 : erreurs sur toute l'année 2024, météo prévue TIGGE / Open-Meteo / RTE

**Objectif** : comparer les erreurs de prédiction sur toute l'année 2024, en météo prévue (TIGGE ou Open-Meteo), avec RTE J-1.

**Ce qui a été fait** :
- Nouveau script `comparaison_annee_meteo.py`, sur 8 783 h (01/01 -> 31/12/2024).
- Modèle T (entraîné en TIGGE, trous comblés) et modèle M (entraîné en mesurée), arrêt anticipé sur 2024.
- Météo 2024 complétée dans les deux sens : TIGGE avec Open-Meteo en mai, Open-Meteo avec TIGGE du 1er au 18 janvier.

**Résultat** :
- T avec TIGGE bat RTE de 620 MW de MAE.
- Donner Open-Meteo à T le dégrade (880 MW, erreur maximale 9,3 GW) : la source de prévision doit être la même à l'entraînement et à la prédiction.
- M avec Open-Meteo reste légèrement devant (788 MW).

**Chiffres** (MW) :

| Prévision | MAE | RMSE | MAPE | Biais | Erreur max | P95 | h > 2 GW |
|---|---|---|---|---|---|---|---|
| LightGBM T, TIGGE | 808 | 1 051 | 1,61 % | −234 | 5 159 | 2 125 | 549 |
| LightGBM T, Open-Meteo | 880 | 1 154 | 1,74 % | −322 | 9 257 | 2 365 | 783 |
| LightGBM M, Open-Meteo | 788 | 1 036 | 1,56 % | −152 | 5 235 | 2 124 | 543 |
| RTE J-1 | 1 428 | 1 766 | 2,86 % | −1 146 | 8 170 | 3 352 | 2 238 |

Figure : `figures/lightgbm_17_annee_meteo_par_mois.png`.

**Suite** : T avec TIGGE reste le modèle retenu (décision : météo prévue à l'entraînement aussi). Il faudra TIGGE 2025 pour le test.

## 2026-12-15 : comparaison complète 2024, modèles T et M avec chaque météo, et RTE

**Objectif** : compléter le tableau précédent, qui ne testait pas M avec TIGGE ni les deux modèles en météo mesurée.

**Ce qui a été fait** :
- Nouveau script `comparaison_complete_meteo.py` : mêmes modèles T et M et mêmes heures que `comparaison_annee_meteo.py` (8 783 h de 2024), chaque modèle reçoit les 3 météos de 2024 (TIGGE, Open-Meteo, mesurée).
- Indicateurs ajoutés : P99, heures > 3 GW, MAE sur les pics (> 75 GW, 136 h), MAE par grand froid (< 3 °C, 371 h), MAE par saison. Résultats : `resultats/comparaison_complete_meteo.csv`.

**Résultat** :
- Les 3 lignes déjà connues sont retrouvées à l'identique (808, 880, 788 MW).
- Combinaison M + TIGGE retirée du tableau (non retenue).
- Sur les pics, tous les LightGBM font entre 1 089 et 1 172 MW ; T avec TIGGE est le meilleur (1 089). RTE : 2 424.
- Les deux modèles en météo mesurée (728 et 833 MW) ne sont qu'une référence : cette météo n'est pas connue la veille.

**Chiffres** (MAE / RMSE / erreur max / h > 3 GW / pics, en MW) :
- T + TIGGE : 808 / 1 051 / 5 159 / 86 / 1 089
- T + Open-Meteo : 880 / 1 154 / 9 257 / 133 / 1 145
- T + mesurée : 833 / 1 080 / 4 237 / 74 / 1 150
- M + Open-Meteo : 788 / 1 036 / 5 235 / 76 / 1 172
- M + mesurée : 728 / 939 / 4 847 / 29 / 1 137
- RTE J-1 : 1 428 / 1 766 / 8 170 / 692 / 2 424

**Suite** : rien de nouveau ; le choix T + TIGGE (ou M + Open-Meteo si TIGGE 2025 manque) tient.

## 2026-12-15 : comparaison détaillée T+TIGGE / M+Open-Meteo / T+Open-Meteo / RTE

**Objectif** : voir précisément la différence entre les trois montages LightGBM en météo prévue, sur toute l'année 2024.

**Ce qui a été fait** :
- `comparaison_annee_meteo.py` enregistre les prédictions dans `resultats/predictions_annee_meteo.parquet`.
- `figures_annee_meteo.py` en tire les figures 18 à 23 (erreur par heure, biais par mois, distribution et queue, semaines types, écart entre sources, tableau) et le tableau `resultats/comparaison_annee_meteo_detail.md`.

**Résultat** :
- M + Open-Meteo est le meilleur LightGBM sur l'année (788 MW), au printemps, en été et en jours ouvrés.
- T + TIGGE est le meilleur en hiver (1 072 MW), en automne (650), par froid < 3 °C (1 084) et le week-end (829).
- T + Open-Meteo est le moins bon : le modèle T n'a pas appris le calage d'Open-Meteo.
- Erreur maximale de T + Open-Meteo (9,3 GW, le 10/11/2024 à 00 h UTC) : Open-Meteo Neon donne un rayonnement de 236 W/m² en pleine nuit, une valeur aberrante que les arbres linéaires extrapolent.

**Chiffres** (MAE en MW) :

| Période | T+TIGGE | M+Open-Meteo | T+Open-Meteo | RTE |
|---|---|---|---|---|
| Année 2024 | 808 | 788 | 880 | 1 428 |
| Hiver | 1 072 | 1 076 | 1 140 | 1 759 |
| Printemps | 909 | 842 | 1 122 | 1 553 |
| Été | 604 | 549 | 559 | 1 155 |
| Automne | 650 | 685 | 703 | 1 247 |
| Conso > 64 GW | 1 094 | 1 094 | 1 184 | 1 854 |
| Froid < 3 °C | 1 084 | 1 134 | 1 105 | 2 152 |

- Heure par heure : M+Open-Meteo est le meilleur des trois LightGBM sur 38,6 % des heures, T+TIGGE sur 35,9 %, T+Open-Meteo sur 25,6 %.

**Suite** : signaler à Maxime les rayonnements nocturnes aberrants de `meteo_prevue` dans Neon.

## 2026-12-15 : validation glissante sur 3 ans en météo prévue TIGGE

**Objectif** : refaire la validation glissante (2022, 2023, 2024) avec la météo prévue, pas seulement sur 2024.

**Ce qui a été fait** :
- `glissante_meteo_prevue.py` : mêmes plis que `experiences_lightgbm.py`, mêmes PARAMS.
- Modèle T (TIGGE dans l'entraînement dès 2022, trous comblés) et modèle M (entraînement en mesurée).
- Validation en TIGGE (Open-Meteo en mai 2024), scores sur les heures avec une vraie prévision et RTE. Au pli 1, T = M (pas de prévision avant 2022).

**Résultat** :
- En moyenne sur 3 ans, LightGBM en météo prévue fait moins bien que RTE.
- 2022 est très mauvais : surestimation de 1,5 GW en moyenne (biais +1 548 MW), arrêt à 146 arbres. En météo mesurée, la référence avait déjà +841 MW en 2022 (crise de l'énergie). L'écart supplémentaire vient probablement du biais froid de TIGGE (−0,6 °C), qui fait prévoir plus de chauffage.
- En 2023, M bat RTE mais T non.
- T ne bat M qu'en 2024 : le choix de T n'est pas stable sur 3 ans.

**Chiffres** (MAE / biais en MW) :

| | 2022 | 2023 | 2024 | Moyenne |
|---|---|---|---|---|
| T (train prévue) | 1 910 / +1 548 | 1 473 / +513 | 808 / −234 | 1 397 |
| M (train mesurée) | 1 910 / +1 548 | 1 312 / +436 | 848 / +54 | 1 357 |
| RTE J-1 | 1 025 / −597 | 1 366 / −1 199 | 1 428 / −1 146 | 1 273 |

- Référence en météo mesurée (`experiences_lightgbm.csv`, reference_g2) : 1 394 / 1 085 / 723.

**Suite** : corriger le biais de −0,6 °C de TIGGE (par station ou par mois, calculé sur les années d'entraînement), puis relancer les 3 plis.

## 2026-12-15 : recherche de paramètres en météo prévue, validation glissante 3 ans

**Objectif** : chercher les meilleurs paramètres LightGBM en météo prévue. Les PARAMS actuels ont été choisis en météo mesurée le 24/11.

**Ce qui a été fait** :
- `reglage_meteo_prevue.py` : modèle T (TIGGE dans l'entraînement dès 2022, trous comblés), 3 plis (2022, 2023, 2024), arrêt anticipé sur l'année validée.
- 13 réglages appliqués par-dessus PARAMS, scores sur les heures avec une vraie prévision et RTE. Sortie : `resultats/reglage_meteo_prevue.csv`.

**Résultat** :
- lambda_30 (linear_lambda 30 au lieu de 100) a la meilleure moyenne : 1 195 MW, contre 1 397 pour la référence et 1 273 pour RTE. Il est meilleur ou égal à la référence sur les trois années.
- 2022 : tous les réglages sont entre 1 827 et 1 982 MW (biais +1,5 GW). Aucun paramètre ne corrige 2022 : le modèle n'a ni prévision ni crise de l'énergie dans son entraînement.
- 2023 : pli très instable. 5 réglages s'arrêtent avant 100 arbres avec un biais de +1,5 à +1,8 GW (MAE 1 900 à 2 260), les autres font 894 à 1 179 MW. Le classement moyen dépend surtout de ce pli.
- 2024 : écarts faibles entre réglages (786 à 855 MW).

**Chiffres** (MAE en MW) :

| Réglage | 2022 | 2023 | 2024 | Moyenne |
|---|---|---|---|---|
| lambda_30 | 1 890 | 894 | 801 | 1 195 |
| feuilles_63 | 1 856 | 974 | 815 | 1 215 |
| min_800 | 1 919 | 974 | 786 | 1 226 |
| sans_lineaire | 1 929 | 974 | 841 | 1 248 |
| RTE J-1 | 1 025 | 1 366 | 1 428 | 1 273 |
| reference (PARAMS) | 1 910 | 1 473 | 808 | 1 397 |
| col_08 | 1 827 | 2 259 | 855 | 1 647 |

**Suite** :
- Vérifier lambda_30 avec plusieurs graines (instabilité du pli 2023) avant de changer PARAMS.
- Essayer lambda_30 + min_800.

## 2026-12-15 : vérification des réglages en météo prévue avec plusieurs graines

**Objectif** : vérifier que lambda_30 n'a pas gagné par chance sur le pli 2023, instable.

**Ce qui a été fait** :
- `reglage_meteo_prevue.py --graines 0 1 2` sur reference, lambda_30, min_800 et lambda_30_min_800, 3 plis, météo prévue (modèle T).
- 36 entraînements. Sortie : `resultats/reglage_meteo_prevue_graines.csv`.
- Moyennes ci-dessous sur 4 graines (0, 1, 2 et 42, celle du premier passage).

**Résultat** :
- lambda_30 avait gagné par chance : 894 MW en 2023 avec la graine 42, mais 946 à 1 216 MW avec les autres graines. Sa moyenne sur 4 graines (1 250) est à peine meilleure que la référence.
- min_800 (min_child_samples 800 au lieu de 400) est le meilleur et le plus stable.
  - Avec chacune des 4 graines, il bat la référence en 2024.
  - En 2023, il est meilleur en moyenne, et 3 graines sur 4 battent toutes les graines de la référence.
  - Il perd 18 MW en moyenne sur 2022, une année qu'aucun réglage ne sauve.
- Le pli 2023 reste dispersé selon la graine : écart de 100 à 450 MW entre graines.

**Chiffres** (MAE en MW, moyenne sur 4 graines, [min - max]) :

| Réglage | 2022 | 2023 | 2024 | Moyenne |
|---|---|---|---|---|
| min_800 | 1 895 | 965 [879 - 1 027] | 794 [786 - 806] | 1 218 |
| lambda_30_min_800 (3 graines) | 1 885 | 1 027 | 798 | 1 237 |
| lambda_30 | 1 879 | 1 052 [894 - 1 216] | 819 | 1 250 |
| reference (PARAMS) | 1 877 | 1 169 [1 024 - 1 473] | 819 [808 - 842] | 1 288 |
| RTE J-1 | 1 025 | 1 366 | 1 428 | 1 273 |

**Suite** : passer min_child_samples à 800 dans PARAMS pour la météo prévue (en attente de l'accord de Mohamed).

## 2026-12-15 : min_child_samples = 800 adopté dans PARAMS

**Objectif** : adopter le réglage min_800, retenu en météo prévue sur 3 ans et 4 graines.

**Ce qui a été fait** :
- `train_lightgbm.py` : `min_child_samples` passe de 400 à 800 dans PARAMS, avec un commentaire qui renvoie à `reglage_meteo_prevue.py`.
- Relance du modèle officiel `METEO=tigge`. Les figures `lightgbm_tigge_*` sont mises à jour.

**Résultat** : le modèle officiel en météo prévue gagne 22 MW de MAE sur 2024 (808 -> 786 MW) et s'arrête plus tôt (1 749 -> 1 394 arbres).

**Chiffres** (validation 2024, 8 783 h) :

| | MAE | RMSE | MAPE | Biais |
|---|---|---|---|---|
| LightGBM (TIGGE, min_800) | 786 | 1 022 | 1,57 % | −253 |
| Même modèle, météo mesurée | 806 | 1 048 | 1,60 % | −352 |
| RTE J-1 | 1 428 | 1 766 | 2,86 % | −1 146 |

- SHAP par famille : calendrier 32,2, passé de la conso 31,2, météo 26,6, événements 10,1.

**Suite** :
- Le mode météo mesurée utilise aussi PARAMS : ses chiffres officiels (figures `lightgbm_*`) n'ont pas été relancés.
- Prévenir Maxou du changement de paramètre.

## 2026-12-15 : comparaison 2024 refaite avec min_800, figures 24-25

**Objectif** : remettre à jour les figures et le tableau de comparaison avec le nouveau réglage (min_child_samples 800).

**Ce qui a été fait** :
- `comparaison_annee_meteo.py` puis `figures_annee_meteo.py` relancés : figures 17 à 23 et `resultats/comparaison_annee_meteo_detail.md`.
- Nouveau script `figure_reglage_meteo_prevue.py` : figure 24 (13 réglages, 3 plis) et figure 25 (stabilité selon 4 graines).

**Résultat** :
- Le nouveau réglage améliore les trois montages. Le gain le plus net est en hiver et par froid (T + TIGGE : 1 072 -> 1 008 MW en hiver, 1 084 -> 976 MW par froid).
- T + Open-Meteo atteint une erreur maximale de 15,5 GW, causée par le rayonnement nocturne aberrant d'Open-Meteo dans Neon.

**Chiffres** (MAE en MW, toute l'année 2024, 8 783 h) :

| | MAE | RMSE | P95 | Max | h > 2 GW |
|---|---|---|---|---|---|
| T + TIGGE | 786 | 1 022 | 2 073 | 4 962 | 491 |
| M + Open-Meteo | 773 | 1 019 | 2 105 | 5 126 | 519 |
| T + Open-Meteo | 851 | 1 125 | 2 269 | 15 492 | 694 |
| RTE J-1 | 1 428 | 1 766 | 3 352 | 8 170 | 2 238 |

## 2026-12-15 : tableau final 2024, nouveau modèle / ancien modèle / RTE

**Objectif** : comparer MAE, RMSE, MAPE et norme infinie du nouveau modèle, de l'ancien modèle et de RTE J-1, sur les mêmes heures.

**Ce qui a été fait** :
- `tableau_nouveau_ancien.py` : l'ancien modèle (min_child_samples 400, entraîné en mesurée, arrêt sur 2024 en mesurée) est réentraîné, car ses prédictions n'avaient pas été enregistrées. Avec la graine 42, c'est le même modèle.
- Toute l'année 2024, 8 783 h. Sortie : `resultats/tableau_nouveau_ancien.csv`.

**Chiffres** (MW) :

| Modèle | MAE | RMSE | MAPE | Norme infinie |
|---|---|---|---|---|
| Nouveau (min 800), TIGGE | 786 | 1 022 | 1,57 % | 4 962 |
| Ancien (min 400), mesurée | 729 | 941 | 1,45 % | 4 860 |
| Ancien (min 400), Open-Meteo | 789 | 1 038 | 1,56 % | 5 249 |
| RTE J-1 | 1 428 | 1 766 | 2,86 % | 8 170 |

**Résultat** :
- En météo prévue, le nouveau modèle et l'ancien se valent (786 contre 789 MW).
- Le nouveau a un RMSE plus bas (1 022 contre 1 038) et une erreur maximale plus faible (4,96 contre 5,25 GW).

## 2026-12-15 : nouveau modèle noté aussi en Open-Meteo et en météo mesurée

**Objectif** : comparer le nouveau modèle (min 800, train TIGGE) et l'ancien (min 400, train mesurée) avec les mêmes météos d'entrée.

**Ce qui a été fait** : `tableau_nouveau_ancien.py` réentraîne le nouveau modèle (contrôle : même MAE TIGGE 785,5) et le note en Open-Meteo et en mesurée. Mêmes 8 783 h de 2024.

**Résultat / Chiffres** (MAE / RMSE / MAPE / max) :
- Nouveau + TIGGE : 786 / 1 022 / 1,57 % / 4 962
- Nouveau + Open-Meteo : 851 / 1 125 / 1,69 % / 15 492 (23/10 3 h)
- Nouveau + mesurée : 806 / 1 048 / 1,60 % / 4 992
- Ancien + Open-Meteo : 789 / 1 038 / 1,56 % / 5 249
- Ancien + mesurée : 729 / 941 / 1,45 % / 4 860
- RTE J-1 : 1 428 / 1 766 / 2,86 % / 8 170
- L'erreur de 15,5 GW vient d'un rayonnement Open-Meteo de 747 W/m² le 23/10 à 3 h UTC (donnée fausse, nuit).

**Suite** : corriger ou filtrer ce rayonnement de nuit dans Open-Meteo.

## 2026-12-15 : diaporama « LightGBM en météo prévue, ancien et nouveau modèle »

**Objectif** : présenter les résultats du nouveau modèle (météo prévue, min_child_samples 800) face à l'ancien et à RTE.

**Ce qui a été fait** :
- `Présentation/lightgbm_meteo_prevue/` : 17 diapos Beamer, style bleu du projet.
- Contenu : synthèse, changements de paramètres, données de météo prévue, tableau MAE / RMSE / MAPE / norme infinie, erreur par mois, grosses erreurs, choix des paramètres (validation glissante, 4 graines), cas 2022, détail par période, limites.
- `tableau_nouveau_ancien.py` enregistre les prédictions et trace les figures 26 (MAE par mois) et 27 (queue des erreurs).

**Résultat** :
- Grandes erreurs : 491 h au-dessus de 2 GW pour le nouveau modèle, 551 pour l'ancien en Open-Meteo, 2 238 pour RTE.
- Par grand froid (< 3 °C) : 976 MW pour le nouveau, 1 147 pour l'ancien en Open-Meteo.
- Par mois : le nouveau est devant en janvier (−245 MW), février, avril, septembre et novembre ; l'ancien est devant en mars, mai, juillet, août, octobre et décembre (juin à égalité).

## 2026-12-16 : LightGBM régional en météo prévue

**Objectif** : prévoir la conso des 12 régions en météo prévue (même logique que METEO=tigge) et comparer la somme au modèle national et à RTE J-1.

**Ce qui a été fait** :
- `lightgbm_regional_meteo_prevue.py`. Cible : conso régionale RTE. Variables : celles de `train_lightgbm.preparer`. Météo : mesurée régionale jusqu'en 2021 (trous comblés par la moyenne des autres régions, la Normandie n'a pas de rayonnement avant 2022), puis TIGGE régional 2022-2024 (5 parts), trous comblés par Open-Meteo en 2024 et par la mesurée avant.
- Deux architectures testées : un modèle global (région catégorielle, cible divisée par la conso moyenne 2013-2021 de la région) et un modèle par région.
- `reglage_regional_meteo_prevue.py` : validation glissante sur 3 plis (2022, 2023, 2024). Grille : min 400/800/1600 × feuilles 31/63 × linéaire oui/non, graine 42, puis les 3 meilleurs réglages avec 3 graines.
- Gaussianité des erreurs 2024 (`stats_gauss`), puis arbres normaux / linéaires / moyenne des deux.
- 2025 n'est jamais lue. prevision_j1_mw sert uniquement à comparer.

**Résultat** : Marche. Le modèle par région bat le modèle national en 2024.

**Chiffres** (validation 2024, 8 783 h, météo prévue) :
- MAE en MW : somme des modèles par région 745 (RMSE 978, MAPE 1,47 %, pire heure 4 680) ; modèle global 785 ; national T 786 ; RTE 1 428.
- Le modèle global est meilleur région par région mais moins bon une fois sommé : ses erreurs vont dans le même sens d'une région à l'autre.
- Validation glissante, moyenne de 3 graines (2022 / 2023 / 2024 / moyenne) :
  - lin_m800_f31 : 1 627 / 900 / 744 / 1 091. C'est le meilleur réglage, et ce sont les PARAMS actuels : on les garde.
  - lin_m800_f63 : 1 093.
  - lin_m400_f31 : 1 099.
  - Avec min 1600, 2023 se dégrade (1 225).
  - Les arbres normaux font moins bien chaque année.
- Gaussianité de la somme : kurtosis 1,28 ; Jarque-Bera 648 (p ≈ 0) ; 8 h au-delà de 4σ contre 0,56 attendue pour une loi normale.
  - Le national donne 1,35 et 13 h, RTE 0,79 et 8 h.
  - Régions à queues lourdes : HDF 80, ARA 35, NOR 29. Cela vient en partie d'un transfert de conso entre régions dans les données RTE le 13/04/2024 (HDF +3 GW, ARA −3 GW, somme inchangée).
- Normaux / linéaires / moyenne des deux, MAE en MW :
  - 2022 : 1 674 / 1 633 / 1 650 ;
  - 2023 : 930 pour les linéaires, 924 pour la moyenne ;
  - 2024 : 791 / 745 / 763.
  - Sur les pics de 2024 (> 75 GW) : linéaires 1 066, normaux 1 512.
  - La moyenne n'apporte rien de net.

**Suite** : enregistrer les prédictions régionales pour Maxime, signaler l'anomalie du 13/04/2024, test 2025 quand TIGGE 2025 sera là.

## 2026-12-25 : réglage LightGBM en validation emboîtée, erreur réel − prédiction

**Objectif** : appliquer les remarques de l'équipe : arrêt anticipé sur l'année d'avant, pire heure comme garde-fou, convention d'erreur commune.

**Ce qui a été fait** :
- `train_lightgbm.scores()` : erreur = réel − prédiction (biais positif = sous-estimé) ; ajout de `erreur_max` (pire heure).
- `reglage_meteo_prevue.py` en validation emboîtée : arrêt anticipé sur A−1 (train ≤ A−2), réentraînement ≤ A−1 avec ce nombre d'arbres, note sur A. Ajout de min_400 et min_1600. Une graine (42). Sortie `resultats/reglage_meteo_prevue_emboitee.csv`.
- Heures notées : seulement celles avec une vraie prévision météo et une prévision RTE (2022 : 1 517 h sans prévision exclues, 2023 : 744, 2024 : 0).

**Résultat / Chiffres** (moyenne 2022-2024, MW) :
- Référence (800 lignes / feuille) : MAE 1 258, RMSE 1 604, pire heure moyenne 6 594 ; 2024 : MAE 786, pire heure 4 920 (même MAE 2024 qu'avant l'emboîtement).
- 63 feuilles : MAE 1 219, RMSE 1 578, pire heure 6 808 ; gagne surtout 2023 (917 contre 1 054), perd un peu 2022 et 2024 (795).
- 400 lignes / feuille : MAE 1 499 (2023 instable : 1 811).
- RTE J-1 : MAE 1 273, RMSE 1 621. En 2022, LightGBM (1 932) est très loin de RTE (1 025) ; il ne bat RTE en moyenne que de 15 MW.

**Suite** : répéter référence et 63 feuilles avec plusieurs graines avant de changer ; audit de l'heure d'émission (lag_48h connu à l'heure d'émission ?).

## 2026-12-25 : LightGBM conforme aux consignes communes de comparaison

- **Objectif** : appliquer nous-mêmes `journal/consignes_comparaison_equipe.md` (fichier commun de prévisions 2024, heures notées, signe de l'erreur).
- **Ce qui a été fait** :
  - `code/graphiques/comparaison_modeles.py` : `exporter()` prend un argument facultatif `source_meteo` (TIGGE / Open-Meteo / mesuree) ; `lire()` ne note jamais les heures `mesuree` ; `metriques()` et la figure 6 passent à erreur = réel − prévu (biais positif = sous-estime). CatBoost reste compatible (argument facultatif).
  - `export_comparaison_lightgbm.py` (nouveau) : réentraîne le modèle officiel (`PARAMS`, ≤ 2023, météo TIGGE comblée, arrêt sur 2024) et écrit les 3 fichiers dans `code/modeles/resultats/comparaison/`. SHAP calculé sur le jumeau sans `linear_tree`.
- **Résultat** : Marche. Scores identiques au modèle officiel ; lu sans erreur par `comparaison_modeles.lire()`.
- **Chiffres** :
  - 2024 : 8 784 h exportées, 8 025 TIGGE, 759 Open-Meteo, 0 mesurée ; 8 783 h notées (pas de RTE le 27/10 à 00 h UTC).
  - Arrêt à 1 394 itérations.
  - LightGBM : MAE 786 / RMSE 1 022 / MAPE 1,57 % / biais +253 MW / pire heure 4 962 MW.
  - RTE J-1 : MAE 1 428 / RMSE 1 766 / MAPE 2,86 % / biais +1 146 MW.
- **Suite** : attendre les fichiers XGBoost et CatBoost au même format, puis moyenne des 3 modèles et Diebold-Mariano. Réglage 800 contre 63 feuilles à confirmer sur plusieurs graines.

## 2026-12-30 : présentation complète pour la séance du 6 janvier

- **Objectif** : présentation demandée par l'encadrant pour la venue de l'intervenant en analyse de séries temporelles : contexte, chaîne de traitement, base de données, méthodes, résultats et interprétation, pas un simple point d'avancement.
- **Ce qui a été fait** : `Présentation/seance_6_janvier/seance_6_janvier.tex` (Beamer, style bleu habituel), 37 diapos en 6 parties. Diapos nouvelles : contexte, problématique (frise J-2 / J-1 / J), chaîne de traitement, sources et base, météo mesurée ou prévue, principe du gradient boosting, trois implémentations, protocole (schéma de la validation emboîtée), LightGBM contre RTE, rupture de 2022, national contre régional, SHAP, sensibilité aux données. Reprises telles quelles dans `equipe/` : Yassine (série temporelle ×2, AR 48 h, hybride), Maxime (régions ×2, EDA contre SHAP, fourchette, CatBoost en météo prévue), Hugo (interpolation 6 h). Diapos d'Amine (autocorrélation des résidus, correction) fondues en une.
- **Résultat** : Marche. Compilé avec tectonic, chaque diapo vérifiée en image ; corrigés : titre trop long, symbole degré et guillemets mal rendus, frise et schéma qui débordaient.
- **Chiffres** : RTE 2023 en validation emboîtée déduit de la moyenne (3 × 1 273 − 1 025 − 1 428 = 1 366 MW), à confirmer.
- **Suite** : relecture par l'équipe ; les diapos des collègues gardent l'ancien signe du biais (prévu − réel), signalé à l'oral.

## 2026-12-30 : présentation du 6 janvier mise à jour avec CatBoost v8 (Maxime)

- **Objectif** : intégrer les résultats CatBoost v8 poussés par Maxime (notés selon les consignes communes, mêmes 8 783 h).
- **Ce qui a été fait** : lecture de `origin/main` sans tirer (`git show`) : `code/modeles/resultats/v8_consignes/*.csv`, `journal/maxou.md`. Dans `seance_6_janvier.tex` : ancienne diapo CatBoost (entraînée en météo mesurée) remplacée par « LightGBM et CatBoost sur les mêmes heures » avec Diebold-Mariano ; tableau des trois modèles, diapo sur 3 ans (3 graines), sensibilité (ligne graines) et conclusion mis à jour.
- **Résultat** : Marche, recompilé et vérifié en image (37 diapos).
- **Chiffres** :
  - 2024, 8 783 h : CatBoost 795 / 1 039 / 1,58 % ; LightGBM 786 / 1 022 / 1,57 % ; moyenne des deux 753 / 977 / 1,50 % ; RTE 1 428 / 1 766 / 2,86 %.
  - Diebold-Mariano : CatBoost − LightGBM +10 MW, IC 95 % [−36 ; +57], p = 0,68 ; moyenne − LightGBM −32 MW, p = 0,008. Corrélation des erreurs 0,79.
  - Validation emboîtée, 3 graines, MAE 2022 / 2023 / 2024 / moyenne : LightGBM 1 935 / 1 109 / 797 / 1 280 ; CatBoost 1 636 / 1 401 / 816 / 1 285 ; RTE 1 025 / 1 366 / 1 428 / 1 273. RTE 2023 = 1 366 confirmé.
  - LightGBM 2023 selon la graine : 1 054 à 1 214.
- **Suite** : Maxime signale que `scores()` sur GitHub calcule encore prévu − réel (notre correction n'est pas poussée), que les § 2 et § 6 des consignes se contredisent sur l'arrêt anticipé, et que `pont` et `est_pont` sont identiques. Fichier XGBoost au format commun toujours attendu.
