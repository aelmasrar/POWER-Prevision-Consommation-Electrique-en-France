# Journal de bord — Amine Elmasrar

**Projet POWER — Prévision de la consommation électrique nationale à J-1 avec XGBoost**

Travaux des 28, 30 et 31 décembre 2026. L'objectif est de suivre les différentes étapes de l'étude, les essais réalisés, les résultats obtenus et les décisions prises. Les scores correspondent aux expérimentations réalisées sur les années 2022, 2023 et 2024.

**Dernier résultat (31 décembre).** L’OLS quadratique sur les erreurs centrées par créneau obtient 1 012,67 MW de MAE moyenne sur les plis 2022–2024. Les intervalles de corrélation à 48 et 72 h excluent zéro les trois années. Le détail figure dans l’entrée du 31 décembre.

## Bilan au 30 décembre

Le modèle retenu pour la suite est un XGBoost optimisé avec Optuna, pondéré dans le temps ($\beta=0{,}5$, plancher $p=0{,}01$), puis corrigé par une régression quadratique des résidus. Les retards utilisés pour cette correction sont 48, 72 et 168 h.

| Configuration | MAE moyenne (MW) | RMSE moyenne (MW) | MAPE moyenne (%) |
| --- | ---: | ---: | ---: |
| Référence | 1 520,72 | 1 982,48 | 2,9926 |
| Optimisé | 1 487,49 | 1 931,47 | 2,9128 |
| Pondéré | 1 403,22 | 1 830,77 | 2,7617 |
| Pondéré + OLS quadratique | 1 026,17 | 1 388,76 | 2,0283 |
| RTE J-1 | 1 273,05 | 1 620,83 | 2,5664 |

Le gain de MAE moyenne atteint **32,52 %** par rapport au XGBoost initial et **19,39 %** par rapport à RTE sur les trois plis. Le fichier destiné à la comparaison collective contient 8 784 heures de 2024, dont 8 783 notées sur notre masque. Sa MAE est de 850,29 MW, avec un arrêt anticipé sur 2024. Ce résultat n'est pas le score 2024 du pli emboîté. L'année 2025 n'a pas été utilisée.

## 28/12/2026 — Récupération et contrôle des données

### Objectif

Récupérer les données nationales de consommation et les prévisions météo nécessaires à l'entraînement. Vérifier la compatibilité des données avec le protocole de l'équipe avant de comparer les modèles.

### Travail effectué

- Export de la vue `v_base_modele` dans Neon et de la météo prévue Open-Meteo (table `meteo_prevue`, région FR).
- Le premier export a échoué. Le diagnostic effectué depuis le Terminal a ensuite confirmé la résolution DNS, l'authentification Neon et le mode lecture seule. La cause exacte du premier échec de connexion n'est pas établie.
- Contrôle de l'index UTC, des doublons, des valeurs manquantes et de la période couverte.
- Récupération des cinq fichiers de météo prévue TIGGE de l'équipe.

### Résultats de l'export

| Source | Lignes | Vérifications |
| --- | ---: | ---: |
| Consommation nationale 2012–2024 | 113 976 | Grille horaire complète ; 0 doublon ; cible renseignée |
| Open-Meteo 2024 | 8 341 | 8 340 lignes avec les six variables météo complètes |
| RTE J-1 | 13 heures manquantes | Une heure par année de 2012 à 2024 |

La base couvre le 01/01/2012 à 00 h jusqu'au 31/12/2024 à 23 h UTC. L'export est réalisé sans données de 2025 et sans inscrire les identifiants de connexion dans le dépôt.

**Décision :** conserver une copie des données de travail pour reproduire les essais. L'interpolation TIGGE reste provisoire : la provenance des échéances et leur disponibilité au moment de la prévision devront être vérifiées.

## 30/12/2026 — Phase 1 : cadre commun et modèle de référence

### Protocole retenu

Les deux documents du dépôt consultés sont [protocole_commun.md](../protocole_commun.md) et [consignes_comparaison_equipe.md](consignes_comparaison_equipe.md). Le deuxième précise notamment le format du parquet, le masque commun, la convention de signe de l'erreur et la validation emboîtée. La météo et les variables sont préparées avec les fonctions de `train_lightgbm.py`. Elles ne sont pas redéfinies dans le modèle XGBoost. L’environnement local ne disposait pas de LightGBM ; pour exécuter la campagne, seules les fonctions de préparation du module commun ont été chargées, sans son import LightGBM.

La cible est la consommation nationale réelle en MW. RTE J-1 est une référence de comparaison et n'intervient jamais dans les entrées. Les 33 variables sont conservées dans le même ordre que le modèle commun.

### Préparation météo

La météo prévue TIGGE (run ECMWF annoncé à 00 h UTC de J-1) est prioritaire. Open-Meteo complète TIGGE en 2024. Avant 2022, la météo mesurée est utilisée faute de prévisions historiques. En 2022 et 2023, elle comble les trous pour l'entraînement uniquement ; ces heures sont exclues des scores.

Les six variables météo d'origine et les températures moyennes sur 24 h et 72 h sont utilisées. Les moyennes sont recalculées après remplacement de la météo. Les heures où RTE J-1 est absente ne sont pas notées.

| Année | TIGGE (h) | Open-Meteo (h) | Mesurée (h) | Heures notées |
| --- | ---: | ---: | ---: | ---: |
| 2022 | 7 243 | 0 | 1 517 | 7 242 |
| 2023 | 8 016 | 0 | 744 | 8 015 |
| 2024 | 8 025 | 759 | 0 | 8 783 |

Après préparation, il reste 113 808 observations, les 168 premières heures étant nécessaires à la construction du retard hebdomadaire. En 2024 la météo est prévue pour toutes les heures exportées.

### Variables explicatives

- **Calendrier (20)** : `jour_semaine`, `mois`, `saison`, `est_weekend`, `est_ferie`, `nom_ferie`, `est_jour_ouvre`, `est_pont`, `vacances_zone_a`, `vacances_zone_b`, `vacances_zone_c`, `nb_zones_vacances`, `periode_noel`, `fin_annee`, `saison_chauffage`, `heure`, `jour_annee`, `pont`, `veille_ferie`, `lendemain_ferie`.
- **Météo (8)** : `temperature_c`, `humidite_pct`, `vent_ms`, `rayonnement_wm2`, `ensoleillement_min`, `precipitation_mm`, `temp_moy_24h`, `temp_moy_72h`.
- **Consommation passée (3)** : `lag_48h`, `lag_168h`, `moy_7j_48h`. Aucun retard de 24 h.
- **Événements (2)** : `en_confinement`, `evt_energie`.

Les variables `saison` et `nom_ferie` sont traitées comme des catégories natives dans XGBoost (`enable_categorical=True`). Les niveaux sont déterminés sur l'ensemble d'entraînement ; les catégories inconnues sont traitées à part. La redondance entre `pont` et `est_pont` a été repérée lors de l'audit, mais les deux colonnes sont conservées pour respecter le protocole commun.

### Découpage chronologique

Le réglage repose sur trois plis. Pour noter une année A, le nombre d'arbres est choisi sur A−1, puis le modèle est réentraîné sur les données antérieures à A avec ce nombre d'arbres.

| Année notée | Entraînement initial | Arrêt anticipé | Réentraînement | Heures notées |
| --- | ---: | ---: | ---: | ---: |
| 2022 | 2012–2020 | 2021 | 2012–2021 | 7 242 |
| 2023 | 2012–2021 | 2022 | 2012–2022 | 8 015 |
| 2024 | 2012–2022 | 2023 | 2012–2023 | 8 783 |

Une purge de 48 h est appliquée aux frontières des plis de développement. La patience est de 100 itérations et le maximum est fixé à 8 000 arbres. L'objectif d'entraînement est l'erreur quadratique ; l'arrêt anticipé est calculé sur la MAE. Il s'agit du réglage XGBoost effectivement exécuté : le texte du protocole commun plus ancien évoque un critère L2.

Pour le fichier final destiné à l'équipe, le modèle est entraîné sur 2012–2023 puis arrêté sur 2024 sans réentraînement ultérieur. **2025 reste réservée au test final.**

### Critères d'évaluation

Pour le résidu $e_t=y_t-\widehat y_t$ :

$$
\mathrm{MAE}=\frac{1}{N}\sum_t|e_t|,\qquad
\mathrm{RMSE}=\sqrt{\frac{1}{N}\sum_t e_t^2},\qquad
\mathrm{MAPE}=\frac{100}{N}\sum_t\frac{|e_t|}{y_t}
$$

Le score de développement est la moyenne arithmétique des trois scores annuels, et non le score calculé sur toutes les heures concaténées. Je conserve également le biais, le coefficient $R^2$, la pire heure, la pire journée et les indicateurs sur les pics et le froid. Le biais positif indique une sous-estimation, conformément aux dernières consignes d'équipe.

### XGBoost sans optimisation

La référence est un modèle sans pondération ni correction de résidus. Ses paramètres sont comparés plus bas aux paramètres obtenus par Optuna.

| Année | Arbres | MAE (MW) | RMSE (MW) | MAPE (%) |
| --- | ---: | ---: | ---: | ---: |
| 2022 | 1625 | 1 865,83 | 2 364,86 | 3,5978 |
| 2023 | 149 | 1 781,97 | 2 356,66 | 3,5933 |
| 2024 | 1396 | 914,36 | 1 225,91 | 1,7868 |
| Moyenne | — | 1 520,72 | 1 982,48 | 2,9926 |

En 2022 et 2023, la MAE est supérieure à 1 700 MW. Le score de 2024 est nettement meilleur. Cette différence justifie l'utilisation de plusieurs années de développement plutôt que le réglage sur une seule année.

**Suite :** expliquer les prédictions du modèle, puis optimiser les hyperparamètres.

## 30/12/2026 — Phase 2 : analyse des variables avec SHAP

### Méthode

Les contributions SHAP natives de XGBoost sont calculées sur 800 heures régulièrement espacées par pli (2 400 observations au total). Pour chaque observation, la somme des contributions et de la valeur de base doit retrouver la prédiction du modèle. L'importance d'une variable correspond à la moyenne des valeurs absolues de ses contributions, en MW, puis à la moyenne sur les trois plis.

### Résultats : dix variables les plus importantes

| Rang | Variable | Moyenne des valeurs absolues SHAP (MW) |
| --- | ---: | ---: |
| 1 | `lag_168h` | 3 957,4 |
| 2 | `temp_moy_24h` | 2 143,8 |
| 3 | `lag_48h` | 2 034,7 |
| 4 | `heure` | 1 463,9 |
| 5 | `est_jour_ouvre` | 1 364,3 |
| 6 | `temp_moy_72h` | 807,2 |
| 7 | `temperature_c` | 719,5 |
| 8 | `jour_semaine` | 636,1 |
| 9 | `evt_energie` | 523,3 |
| 10 | `jour_annee` | 331,2 |

[Figure SHAP de la campagne](../rapport/shap.pdf)

Le retard de 168 h domine, suivi de la température moyenne sur 24 h et du retard de 48 h. Le modèle exploite donc fortement les habitudes hebdomadaires de consommation, l'évolution de la température et les consommations passées. L'heure et le caractère ouvré de la journée jouent aussi un rôle important. Les valeurs SHAP mesurent la contribution aux prédictions et ne prouvent pas un lien de causalité.

**Décision :** conserver les 33 variables communes, même lorsque certaines ont une faible importance, pour ne pas modifier la base de comparaison.

## 28 et 30/12/2026 — Phase 3 : optimisation Optuna

### Méthode

La recherche Optuna du 28/12 comprend 30 essais (numéros 0 à 29), dont l'essai de référence. Elle utilise l'échantillonneur TPE, avec la graine 42. Chaque essai est évalué sur les trois plis. Les trois meilleures configurations sont ensuite confirmées avec les graines 42, 123 et 456.

Le 30/12, les index, les 33 colonnes, leurs valeurs, les masques de notation et les empreintes des sept fichiers sources ont été vérifiés. Les données et le découpage étant identiques, les essais Optuna ont été repris. La référence et les prédictions optimisées ont été recalculées.

### Espace de recherche et paramètres retenus

| Hyperparamètre | Espace de recherche | Référence | Retenu |
| --- | ---: | ---: | ---: |
| `learning_rate` | 0,01 à 0,15 (log) | 0,03000 | 0,05580 |
| `max_depth` | 3 à 10 | 7 | 7 |
| `min_child_weight` | 1 à 100 | 5 | 72 |
| `subsample` | 0,6 à 1 | 0,80000 | 0,63361 |
| `colsample_bytree` | 0,6 à 1 | 0,80000 | 0,88463 |
| `reg_alpha` | 0 ou 0,0001 à 100 (log) | 0,00000 | 0,00000 |
| `reg_lambda` | 0 ou 0,01 à 1 000 (log) | 1,00000 | 188,06965 |
| `gamma` | 0 ou 0,0001 à 100 (log) | 0,00000 | 0,19133 |

Les paramètres fixes sont `objective=reg:squarederror`, `eval_metric=mae` et `tree_method=hist`.

### Résultats des 30 essais (graine 42)

Les scores présentés sont les moyennes des trois années. Les valeurs exactes de chaque hyperparamètre sont disponibles dans `resultats/xgboost/optuna_30_essais.json`.

| Essai | MAE (MW) | RMSE (MW) | MAPE (%) |
| --- | ---: | ---: | ---: |
| 0 (référence) | 1 520,72 | 1 982,48 | 2,9926 |
| 1 | 1 531,57 | 1 998,25 | 3,0076 |
| 2 | 1 576,67 | 2 076,50 | 3,0834 |
| 3 | 1 559,02 | 2 005,48 | 3,0603 |
| 4 | 1 506,24 | 1 967,10 | 2,9646 |
| 5 | 1 535,71 | 2 012,00 | 3,0182 |
| 6 | 1 534,04 | 1 982,83 | 3,0064 |
| 7 | 1 534,50 | 1 999,42 | 3,0077 |
| 8 | 1 512,99 | 1 960,38 | 2,9707 |
| 9 | 1 542,89 | 2 001,70 | 3,0343 |
| 10 | 1 510,33 | 1 951,04 | 2,9577 |
| 11 | 1 494,41 | 1 927,01 | 2,9324 |
| 12 | 1 501,21 | 1 968,53 | 2,9429 |
| 13 | 1 487,87 | 1 920,38 | 2,9081 |
| 14 | 1 502,17 | 1 927,92 | 2,9482 |
| 15 | 1 500,14 | 1 945,41 | 2,9352 |
| 16 | 1 496,18 | 1 940,97 | 2,9302 |
| 17 | 1 553,36 | 2 005,23 | 3,0677 |
| 18 | 1 507,90 | 1 945,54 | 2,9546 |
| 19 | 1 538,32 | 1 990,83 | 3,0331 |
| 20 | 1 489,47 | 1 927,77 | 2,9173 |
| 21 | 1 496,45 | 1 936,10 | 2,9313 |
| 22 | 1 495,37 | 1 928,54 | 2,9306 |
| 23 | 1 499,29 | 1 951,34 | 2,9523 |
| 24 (retenu) | 1 487,49 | 1 931,47 | 2,9128 |
| 25 | 1 529,53 | 1 992,41 | 3,0111 |
| 26 | 1 496,13 | 1 940,30 | 2,9321 |
| 27 | 1 515,14 | 1 984,48 | 2,9807 |
| 28 | 1 499,75 | 1 942,00 | 2,9394 |
| 29 | 1 532,22 | 1 992,68 | 3,0206 |

### Confirmation sur trois graines

Les trois meilleures configurations de la première recherche sont les essais 24, 13 et 20. La confirmation compare la moyenne des trois années et des trois graines.

| Essai | MAE graine 42 | MAE graine 123 | MAE graine 456 | MAE confirmée | RMSE confirmée | MAPE confirmée (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 24 | 1 487,49 | 1 480,29 | 1 491,32 | 1 486,37 | 1 927,37 | 2,9094 |
| 20 | 1 489,47 | 1 476,98 | 1 494,23 | 1 486,89 | 1 925,34 | 2,9112 |
| 13 | 1 487,87 | 1 474,49 | 1 512,75 | 1 491,70 | 1 922,43 | 2,9201 |

L'essai 24 présente la meilleure MAE moyenne confirmée (1 486,37 MW). L'écart avec l'essai 20 est faible : il ne faut pas l'interpréter comme un gain statistiquement significatif. Le réglage 24 est retenu pour poursuivre les essais, avec la graine de déploiement 42.

### Résultats du modèle optimisé

| Année | Arbres | MAE (MW) | RMSE (MW) | MAPE (%) |
| --- | ---: | ---: | ---: | ---: |
| 2022 | 1099 | 1 858,30 | 2 365,28 | 3,5733 |
| 2023 | 219 | 1 731,03 | 2 281,72 | 3,4452 |
| 2024 | 1078 | 873,15 | 1 147,39 | 1,7200 |
| Moyenne | — | 1 487,49 | 1 931,47 | 2,9128 |

Par rapport à la référence, l'optimisation réduit la MAE moyenne de 2,19 %. Les trois années sont améliorées pour cette métrique, mais l'effet reste limité. L'étape suivante porte sur l'importance des données anciennes dans l'apprentissage.

## 30/12/2026 — Phase 4 : pondération temporelle

### Objectif et formules testées

Le régime de consommation peut évoluer au cours des années. L'objectif est de réduire l'influence des observations anciennes en testant deux familles de poids. L'ancienneté $\Delta t_i$ est mesurée en années relativement à la dernière observation du jeu d'entraînement.

Sans plancher :

$$
w_i=\mathrm e^{-\beta\Delta t_i}
$$

Avec plancher $p$ :

$$
w_i=p+(1-p)\mathrm e^{-\beta\Delta t_i}
$$

Les poids sont ensuite normalisés pour garder une moyenne égale à 1, soit $\widetilde w_i=Nw_i/\sum_j w_j$. Pour $\beta=0$, toutes les observations ont le même poids. Plus $\beta$ augmente, plus le passé est pénalisé. Le plancher évite que les observations très anciennes deviennent presque négligeables avant normalisation.

Les hyperparamètres précédents restent fixes. Neuf valeurs de $\beta$ sont testées sans plancher, entre 0 et 10. Cinq planchers sont ensuite étudiés pour les deux meilleurs $\beta$ non nuls (0,3 et 0,5), ainsi que pour 5 et 10. Au total, 29 configurations sont évaluées (modèle optimisé non pondéré inclus).

### Tous les résultats de la pondération

La MAE annuelle permet de vérifier si le gain est réparti sur plusieurs années. Les trois dernières colonnes correspondent aux moyennes de développement.

| β | p | MAE 2022 | MAE 2023 | MAE 2024 | MAE moy. (MW) | RMSE moy. (MW) | MAPE moy. (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 1 858,30 | 1 731,03 | 873,15 | 1 487,49 | 1 931,47 | 2,9128 |
| 0,1 | 0 | 1 852,29 | 1 642,66 | 905,00 | 1 466,65 | 1 906,37 | 2,8762 |
| 0,3 | 0 | 1 787,00 | 1 514,13 | 937,76 | 1 412,96 | 1 837,32 | 2,7745 |
| 0,5 | 0 | 1 791,76 | 1 454,46 | 974,92 | 1 407,05 | 1 840,63 | 2,7664 |
| 1 | 0 | 1 797,36 | 1 431,44 | 1 026,10 | 1 418,30 | 1 860,60 | 2,8023 |
| 2 | 0 | 1 796,22 | 1 515,97 | 1 087,81 | 1 466,67 | 1 919,25 | 2,9173 |
| 3 | 0 | 1 834,25 | 1 570,13 | 1 220,41 | 1 541,60 | 2 040,87 | 3,0579 |
| 5 | 0 | 1 771,30 | 1 598,31 | 1 405,80 | 1 591,80 | 2 129,08 | 3,1699 |
| 10 | 0 | 1 827,59 | 1 825,81 | 1 723,27 | 1 792,22 | 2 546,71 | 3,5327 |
| 0,3 | 0,01 | 1 811,26 | 1 527,83 | 956,35 | 1 431,82 | 1 864,20 | 2,8115 |
| 0,3 | 0,05 | 1 804,62 | 1 548,80 | 922,60 | 1 425,34 | 1 854,80 | 2,7940 |
| 0,3 | 0,1 | 1 827,51 | 1 578,26 | 950,28 | 1 452,02 | 1 883,33 | 2,8534 |
| 0,3 | 0,25 | 1 833,61 | 1 595,55 | 896,34 | 1 441,83 | 1 870,79 | 2,8266 |
| 0,3 | 0,5 | 1 852,38 | 1 646,67 | 901,19 | 1 466,75 | 1 904,20 | 2,8751 |
| 0,5 | 0,01 | 1 790,00 | 1 471,10 | 948,56 | 1 403,22 | 1 830,77 | 2,7617 |
| 0,5 | 0,05 | 1 798,48 | 1 493,83 | 956,63 | 1 416,31 | 1 839,26 | 2,7856 |
| 0,5 | 0,1 | 1 803,96 | 1 554,87 | 955,65 | 1 438,16 | 1 881,82 | 2,8243 |
| 0,5 | 0,25 | 1 831,14 | 1 572,22 | 882,33 | 1 428,56 | 1 859,57 | 2,8016 |
| 0,5 | 0,5 | 1 854,47 | 1 663,56 | 899,39 | 1 472,47 | 1 910,79 | 2,8892 |
| 5 | 0,01 | 1 847,11 | 1 609,12 | 1 016,81 | 1 491,02 | 1 946,88 | 2,9374 |
| 5 | 0,05 | 1 850,97 | 1 596,84 | 970,03 | 1 472,61 | 1 921,95 | 2,8875 |
| 5 | 0,1 | 1 843,99 | 1 640,73 | 898,66 | 1 461,13 | 1 899,57 | 2,8639 |
| 5 | 0,25 | 1 873,94 | 1 694,56 | 887,91 | 1 485,47 | 1 921,92 | 2,9132 |
| 5 | 0,5 | 1 870,12 | 1 694,40 | 873,14 | 1 479,22 | 1 917,94 | 2,8965 |
| 10 | 0,01 | 1 860,63 | 1 643,85 | 971,72 | 1 492,07 | 1 949,02 | 2,9247 |
| 10 | 0,05 | 1 850,77 | 1 676,89 | 899,67 | 1 475,78 | 1 917,33 | 2,8987 |
| 10 | 0,1 | 1 872,94 | 1 686,75 | 932,23 | 1 497,31 | 1 941,36 | 2,9374 |
| 10 | 0,25 | 1 867,20 | 1 694,64 | 886,55 | 1 482,80 | 1 919,78 | 2,9095 |
| 10 | 0,5 | 1 868,13 | 1 710,02 | 894,40 | 1 490,85 | 1 929,00 | 2,9205 |

### Interprétation et décision

- Sans plancher, le meilleur résultat en MAE est obtenu pour $\beta=0{,}5$ : 1 407,05 MW. Pour $\beta=10$, la MAE remonte à 1 792,22 MW. Un oubli trop rapide des anciennes observations dégrade donc les performances.
- Avec plancher, le couple $(\beta,p)=(0{,}5;0{,}01)$ donne 1 403,22 MW de MAE, 1 830,77 MW de RMSE et 2,7617 % de MAPE.
- Ce couple réduit la MAE moyenne du modèle optimisé de 5,67 %. Le gain porte sur 2022 et 2023 ; la MAE augmente en 2024 (873,15 à 948,56 MW).

Pour retenir un réglage, je demande une amélioration de la MAE moyenne et d'au moins deux années sur trois, sans augmentation de plus de 5 % de la RMSE moyenne ni de la pire heure moyenne par rapport au modèle optimisé. Le seuil de 5 % est une convention choisie pour cette étude, pas une valeur imposée par l'équipe. Le couple retenu respecte ces conditions.

## 30/12/2026 — Phase 5 : dépendance et correction des résidus

### Analyse de Pearson

Le résidu est $e_t=y_t-\widehat y_t^{\mathrm{XGB}}$. Si les erreurs passées contiennent une information sur l'erreur actuelle, une correction peut améliorer les prédictions. Je calcule le coefficient de Pearson entre $e_t$ et $e_{t-k}$ pour les retards $k=48,72,168$ heures.

$$
r_k=\mathrm{Corr}(e_t,e_{t-k})
$$

Les calculs sont effectués sur les résidus du modèle optimisé, sur une grille horaire UTC complète, uniquement à partir de paires disponibles. Les trous ne sont pas recollés.

### Résultats de Pearson

| Retard | 2022 | 2023 | 2024 |
| --- | ---: | ---: | ---: |
| 48 h | 0,655 | 0,500 | 0,214 |
| 72 h | 0,592 | 0,402 | 0,202 |
| 168 h | 0,521 | 0,288 | 0,103 |

Les coefficients sont positifs pour les trois retards. La dépendance est plus marquée en 2022 et diminue en 2024. Par exemple, à 48 h, le coefficient passe de 0,655 à 0,214. Cela motive le test d'un correcteur. Il s'agit d'une analyse descriptive, et non d'un test de stationnarité ou d'un test de significativité : un coefficient positif ne suffit pas à démontrer l'intérêt du correcteur hors échantillon.

### Construction des résidus historiques

Les coefficients OLS sont calculés sur des erreurs de prévision hors échantillon, obtenues par réentraînement chronologique depuis 2016. Pour l'année A, les coefficients, les moyennes et les écarts-types de standardisation sont estimés uniquement sur les lignes antérieures à A, avec purge de 48 h.

À partir de 2022, les résidus associés à une météo mesurée sont exclus, y compris lorsqu'ils apparaissent comme une entrée retardée. Les 15 configurations de pondération déjà calculées lors de l'interruption ont été récupérées, puis les essais restants ont été réalisés avec ce contrôle des résidus. Un essai préliminaire du correcteur quadratique sur l'archive optimisée du 28/12 a produit des MAE de 1 061,01 / 1 169,38 / 866,04 MW (2022 / 2023 / 2024), confirmées lors du recalcul final.

Le nombre d'arbres ayant servi à construire les résidus historiques de 2016 à 2021 est indiqué ci-dessous.

| Année | Prévisions historiques | XGB optimisé : arbres | XGB pondéré : arbres |
| --- | ---: | ---: | ---: |
| 2016 | 8784 | 2952 | 5394 |
| 2017 | 8760 | 3559 | 3812 |
| 2018 | 8760 | 2428 | 4186 |
| 2019 | 8760 | 3286 | 3397 |
| 2020 | 8784 | 2702 | 2688 |
| 2021 | 8760 | 139 | 193 |

Lorsque l'un des trois retards n'est pas disponible, la correction est fixée à zéro. L'heure reste dans le masque de notation si elle satisfait les conditions communes. La proportion ci-dessous est calculée sur l'ensemble des heures prédites, pas seulement sur les heures notées.

| Année corrigée | Lignes historiques pour OLS | Correction disponible (%) |
| --- | ---: | ---: |
| 2022 | 52 392 | 79,94 |
| 2023 | 59 299 | 90,14 |
| 2024 | 67 147 | 100,00 |

### Correction linéaire et quadratique par moindres carrés

On définit le vecteur standardisé $z_t=(z_{t,1},z_{t,2},z_{t,3})$ à partir des résidus retardés de 48, 72 et 168 h.

Le correcteur linéaire comporte quatre coefficients :

$$
\widehat e_t^{\mathrm{lin}}=a_0+\sum_{i=1}^{3}a_i z_{t,i}
$$

Le correcteur quadratique comporte dix coefficients (constante, termes linéaires, carrés et produits croisés) :

$$
\widehat e_t^{\mathrm{quad}}=a_0+\sum_{i=1}^{3}a_i z_{t,i}+\sum_{i=1}^{3}b_i z_{t,i}^2+\sum_{i<j}c_{ij}z_{t,i}z_{t,j}
$$

Les coefficients sont estimés en minimisant $\sum_{t\in\mathrm{historique}}(e_t-\widehat e_t)^2$. Comme le résidu est défini par réel moins prévision, la correction est ajoutée au modèle :

$$
\widehat y_t^{\mathrm{corr}}=\widehat y_t^{\mathrm{XGB}}+\widehat e_t
$$

Les deux correcteurs sont appliqués au modèle optimisé sans pondération, puis au modèle pondéré.

### Résultats annuels des correcteurs

| Modèle | Année | MAE (MW) | RMSE (MW) | MAPE (%) |
| --- | ---: | ---: | ---: | ---: |
| OLS linéaire | 2022 | 1 058,82 | 1 421,40 | 2,0487 |
| OLS linéaire | 2023 | 1 156,41 | 1 591,01 | 2,3212 |
| OLS linéaire | 2024 | 871,42 | 1 173,33 | 1,7180 |
| OLS quadratique | 2022 | 1 061,01 | 1 423,61 | 2,0590 |
| OLS quadratique | 2023 | 1 169,38 | 1 616,77 | 2,3443 |
| OLS quadratique | 2024 | 866,04 | 1 160,25 | 1,7084 |
| Pondéré + OLS linéaire | 2022 | 1 064,41 | 1 409,88 | 2,0695 |
| Pondéré + OLS linéaire | 2023 | 1 065,32 | 1 458,36 | 2,1458 |
| Pondéré + OLS linéaire | 2024 | 961,08 | 1 311,17 | 1,8847 |
| Pondéré + OLS quadratique | 2022 | 1 057,63 | 1 402,80 | 2,0640 |
| Pondéré + OLS quadratique | 2023 | 1 076,59 | 1 477,31 | 2,1668 |
| Pondéré + OLS quadratique | 2024 | 944,30 | 1 286,16 | 1,8542 |

La correction apporte le gain le plus important de l'étude. Par exemple, pour le modèle pondéré avec correction quadratique, la MAE passe de 1 790,00 à 1 057,63 MW en 2022. Sans pondération, le correcteur linéaire donne une meilleure moyenne que le correcteur quadratique. L'association de la pondération et de la correction quadratique donne toutefois la meilleure MAE moyenne de toutes les configurations. L'écart avec la correction linéaire est faible ; il faudra vérifier sa stabilité hors échantillon.

**Point de vigilance :** le calcul suppose l'émission J-1 à 12 h UTC et la publication des consommations deux heures après l'heure mesurée. La disponibilité réelle des résidus à ces instants et la provenance temporelle des interpolations TIGGE doivent être confirmées.

## 30/12/2026 — Phase 6 : comparaison finale et préparation du parquet collectif

### Résultats sur les trois plis de développement

| Configuration | MAE (MW) | RMSE (MW) | MAPE (%) | R² moyen | Biais (MW) | Pire heure moy. (MW) | Pire jour moy. (MW) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Référence | 1 520,72 | 1 982,48 | 2,9926 | 0,9553 | -944,41 | 8 454,05 | 5 681,05 |
| Optimisé | 1 487,49 | 1 931,47 | 2,9128 | 0,9572 | -932,17 | 8 130,66 | 5 091,88 |
| Pondéré | 1 403,22 | 1 830,77 | 2,7617 | 0,9628 | -819,51 | 7 926,72 | 5 126,76 |
| OLS linéaire | 1 028,88 | 1 395,25 | 2,0293 | 0,9791 | -165,22 | 7 446,46 | 4 590,23 |
| OLS quadratique | 1 032,15 | 1 400,21 | 2,0372 | 0,9789 | -147,54 | 7 486,98 | 4 296,42 |
| Pondéré + OLS linéaire | 1 030,27 | 1 393,14 | 2,0333 | 0,9796 | -149,58 | 7 585,88 | 4 725,99 |
| Pondéré + OLS quadratique | 1 026,17 | 1 388,76 | 2,0283 | 0,9797 | -137,78 | 7 774,32 | 4 638,73 |
| RTE J-1 | 1 273,05 | 1 620,83 | 2,5664 | 0,9721 | 980,60 | 7 769,50 | 4 914,26 |
| Naïve 7 jours | 3 295,77 | 4 951,88 | 6,2912 | 0,7436 | -225,42 | 27 597,00 | 21 201,92 |

### MAE annuelle par configuration

Les valeurs sont calculées sur les mêmes heures à l'intérieur de chaque année. La référence naïve correspond à la consommation de la même heure sept jours auparavant.

| Configuration | 2022 (MW) | 2023 (MW) | 2024 (MW) | Moyenne (MW) |
| --- | ---: | ---: | ---: | ---: |
| Référence | 1 865,83 | 1 781,97 | 914,36 | 1 520,72 |
| Optimisé | 1 858,30 | 1 731,03 | 873,15 | 1 487,49 |
| Pondéré | 1 790,00 | 1 471,10 | 948,56 | 1 403,22 |
| OLS linéaire | 1 058,82 | 1 156,41 | 871,42 | 1 028,88 |
| OLS quadratique | 1 061,01 | 1 169,38 | 866,04 | 1 032,15 |
| Pondéré + OLS linéaire | 1 064,41 | 1 065,32 | 961,08 | 1 030,27 |
| Pondéré + OLS quadratique | 1 057,63 | 1 076,59 | 944,30 | 1 026,17 |
| RTE J-1 | 1 024,53 | 1 366,37 | 1 428,23 | 1 273,05 |
| Naïve 7 jours | 3 411,51 | 3 228,49 | 3 247,32 | 3 295,77 |

### Choix du modèle

La configuration retenue est **Pondéré + OLS quadratique**. Par rapport au XGBoost initial, les améliorations de MAE, RMSE et MAPE moyennes sont respectivement de 32,52 %, 29,95 % et 32,22 %. Par rapport à RTE, le gain de MAE moyenne est de 19,39 %. La configuration retenue n'améliore pas toutes les années : sur 2024 emboîtée, le modèle de référence obtient 914,36 MW, contre 944,30 MW pour le modèle retenu. Face à RTE, la combinaison est meilleure en 2023 et 2024, mais pas en 2022.

Le développement a servi au choix des paramètres et de la correction. Les scores des trois plis ne constituent donc pas une évaluation indépendante de la configuration finale.

### Validation officielle 2024 (arrêt anticipé sur 2024)

Le modèle retenu est entraîné sur 2012–2023, avec la pondération sélectionnée. L'arrêt anticipé en 2024 retient **3893 arbres**. Le correcteur quadratique est appris sur les résidus historiques antérieurs à 2024. Cette procédure correspond au montage du fichier destiné à l'équipe, distinct du pli emboîté. Les scores sont calculés sur 8 783 heures.

| Indicateur | XGBoost final | RTE J-1 |
| --- | ---: | ---: |
| MAE (MW) | 850,29 | 1 428,23 |
| RMSE (MW) | 1 129,79 | 1 765,78 |
| MAPE (%) | 1,6754 | 2,8599 |
| R² | 0,9872 | 0,9687 |
| Biais (MW) | 281,40 | 1 146,20 |
| Pire heure (MW) | 6 741,61 | 8 170,00 |
| Pire jour (MW) | 3 799,53 | 4 978,88 |
| MAE pics > 75 GW (MW) | 1 963,54 | 2 423,57 |
| MAE froid < 3 °C (MW) | 1 572,84 | 2 151,81 |
| Heures au-delà de 4σ | 27 | 8 |
| Excès de kurtosis | 2,016 | 0,788 |
| Jarque-Bera (statistique) | 1 513,98 | 264,29 |
| Heures notées | 8 783 | 8 783 |

La MAE du XGBoost final est inférieure de 40,47 % à celle de RTE sur notre masque 2024. Le biais reste positif, donc le modèle sous-estime en moyenne la consommation. Les erreurs sur les pics et le froid sont réduites, mais le nombre d'erreurs dépassant quatre écarts-types est plus élevé que pour RTE. La pire heure est moins élevée en valeur absolue. Ces indicateurs décrivent les résidus ; ils ne supposent pas que les résidus soient gaussiens.

La pire journée est le maximum de la valeur absolue du biais journalier moyen, calculée selon les jours en heure de Paris. Les pics sont définis à partir de la consommation réelle et le froid à partir de la température mesurée, de façon à conserver les mêmes sous-ensembles pour XGBoost et RTE. Pour les queues, le seuil est centré sur l'erreur moyenne.

### Contrôle du livrable collectif

Le fichier `resultats/comparaison/xgboost_predictions_2024.parquet` contient les cinq colonnes attendues par les consignes :

| Colonne | Description |
| --- | ---: |
| `heure_utc` | Horodatage UTC |
| `reel_mw` | Consommation nationale réelle (MW) |
| `prevu_mw` | Prévision XGBoost corrigée (MW) |
| `rte_j1_mw` | Prévision RTE J-1 (MW) |
| `source_meteo` | TIGGE ou Open-Meteo en 2024 |

Le contrôle effectué sur le parquet confirme :

- 8 784 lignes, une par heure de 2024, sans doublon UTC ;
- 8 783 heures notées : 8 024 TIGGE et 759 Open-Meteo ;
- l'heure du 27/10/2024 à 00 h UTC est conservée dans le fichier mais non notée, car RTE J-1 manque dans notre export ;
- la MAE recalculée sur le parquet correspond à 850,2887 MW.

La répartition notée diffère d'une heure de celle du journal des consignes (8 025 TIGGE et 758 Open-Meteo). Le masque de comparaison définitif devra être obtenu en intersectant les trois fichiers des modèles et en vérifiant leurs sources météo. Tant que ce contrôle n'est pas effectué, ces chiffres sont ceux de notre campagne XGBoost, pas ceux d'une comparaison collective définitive.

### Suite du travail

1. Vérifier la provenance des échéances TIGGE et la chronologie de disponibilité des résidus, puis refaire les calculs si la préparation commune est corrigée.
2. Intégrer le code, le journal et le parquet au dépôt POWER.
3. Construire le masque d'heures commun aux trois modèles ; comparer XGBoost, LightGBM, CatBoost et RTE selon les mêmes indicateurs.
4. Tester la moyenne des trois modèles et préparer les comparaisons statistiques communes prévues dans les consignes (bootstrap par blocs et test de Diebold-Mariano).
5. Évaluer 2025 une seule fois après choix final des configurations.

## 31/12/2026 — Corrélations du XGBoost pondéré et contrôle du biais

### Question étudiée

Une erreur déjà connue à l'émission J-1 aide-t-elle à prévoir la prochaine erreur, une fois retiré le biais habituel du créneau ? Le tableau du 30 décembre portait sur le XGBoost optimisé sans pondération. Cette fois, j'utilise le XGBoost pondéré retenu, avec β = 0,5 et un plancher de 0,01. J'ai retrouvé les MAE annuelles du modèle pondéré et de ses deux correcteurs historiques à moins de 0,000001 MW près avant de comparer les nouvelles variantes.

### Construction et incertitude

1. Pour le pli de l'année A, j'utilise les erreurs de prévision chronologiques depuis 2016. L'erreur vaut $e_t=y_t-\widehat y_t$. Sur l'historique antérieur au 1er janvier de A, avec une purge de 48 h, j'estime un biais moyen par jour de semaine et heure de Paris. Les 168 créneaux distinguent, par exemple, le lundi à 18 h du dimanche à 18 h. Je fige ces moyennes pour tout le pli.
2. J'enlève de chaque erreur la moyenne de son propre créneau. J'appelle $u_t$ le résultat. Je calcule Pearson entre $u_t$ et $u_{t-k}$ pour 48, 72 et 168 h. Les retards suivent une grille UTC complète. La cible doit être une heure notée. Le retard doit avoir une consommation connue, une prévision admissible et une date de publication antérieure ou égale à l'émission simulée (midi UTC en J-1, disponibilité supposée à +2 h). Les erreurs simulées avant 2022 avec de la météo mesurée servent au calage historique. Elles sont écartées comme retards pour les premières prévisions de 2022.
3. Je tire 20 000 échantillons par année et par longueur de bloc. Chaque bloc contient 14 jours UTC consécutifs de **paires déjà formées**. Les tirages sont circulaires dans l'année. Chaque jour a ainsi la même chance d'être tiré. Les heures manquantes gardent leur place et chaque échantillon a la longueur du pli. Je répète le calcul avec des blocs de 28 jours. Je prends les quantiles 0,05/18 et 1 − 0,05/18. La correction de Bonferroni porte sur les trois retards des trois années, pour chaque longueur étudiée. La seconde longueur sert au contrôle de sensibilité du diagnostic principal.
4. Ces intervalles supposent une dépendance qui décroît et un comportement suffisamment stable dans chaque pli annuel. La sélection des hyperparamètres et de la pondération s'est faite sur les années de développement. Les conclusions sont conditionnelles à ce modèle et à ces heures.

Le rééchantillonnage temporel s'appuie sur les travaux de Künsch (1989) et sur l'étude des autocorrélations de Romano et Thombs (1996). Les longueurs des blocs et les trois retards sont des choix propres au projet. [Künsch, *The Annals of Statistics*](https://doi.org/10.1214/aos/1176347265) · [Romano et Thombs, *Journal of the American Statistical Association*](https://doi.org/10.1080/01621459.1996.10476928)

### Résultats de Pearson après retrait du biais

| Année | Retard | Paires | Pearson | IC avec blocs de 14 j | IC avec blocs de 28 j |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2022 | 48 h | 7 146 | 0,670 | [0,442 à 0,800] | [0,389 à 0,823] |
| 2022 | 72 h | 7 098 | 0,606 | [0,328 à 0,765] | [0,262 à 0,791] |
| 2022 | 168 h | 6 906 | 0,518 | [0,142 à 0,736] | [0,066 à 0,771] |
| 2023 | 48 h | 7 967 | 0,430 | [0,311 à 0,515] | [0,275 à 0,515] |
| 2023 | 72 h | 7 943 | 0,348 | [0,205 à 0,455] | [0,188 à 0,448] |
| 2023 | 168 h | 7 847 | 0,182 | [-0,069 à 0,375] | [-0,061 à 0,379] |
| 2024 | 48 h | 8 783 | 0,171 | [0,028 à 0,343] | [0,035 à 0,344] |
| 2024 | 72 h | 8 783 | 0,156 | [0,027 à 0,303] | [0,035 à 0,291] |
| 2024 | 168 h | 8 783 | 0,058 | [-0,089 à 0,197] | [-0,044 à 0,176] |

Les intervalles restent du côté positif à 48 et 72 h pour les trois années. À 168 h, les deux intervalles excluent zéro en 2022 et le contiennent en 2023 et 2024. Le lien faiblit au fil des plis. À 48 h, le coefficient passe de 0,670 à 0,171. Ces résultats motivent l'essai d'une correction linéaire. Pour un seul retard avec constante, la pente qui minimise l'erreur quadratique vaut $\operatorname{Cov}(u_t,u_{t-k})/\operatorname{Var}(u_{t-k})$. La forme quadratique est une variante comparée sur ses scores.

### Gain prédictif sur les mêmes heures

J'ai comparé le XGBoost pondéré seul, le même modèle avec le biais par créneau, puis l'ajout d'une OLS linéaire ou quadratique. L'OLS prédit $u_t$ à partir des trois erreurs centrées et retardées. Les coefficients et la standardisation utilisent uniquement l'historique du pli. La correction totale est le biais du créneau plus la sortie de l'OLS. Si un retard manque, le modèle utilise le biais seul. Le tableau porte sur 7 242, 8 015 et 8 783 heures en 2022, 2023 et 2024.

| Configuration pondérée | MAE 2022 | MAE 2023 | MAE 2024 | MAE moyenne | RMSE moyenne | MAPE moyenne |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Seule | 1 790,00 | 1 471,10 | 948,56 | 1 403,22 | 1 830,77 | 2,7617 % |
| Biais par créneau | 1 605,10 | 1 231,14 | 1 152,72 | 1 329,65 | 1 737,66 | 2,6232 % |
| Biais + OLS linéaire | 1 046,77 | 1 042,96 | 958,87 | 1 016,20 | 1 376,43 | 2,0079 % |
| Biais + OLS quadratique | 1 038,79 | 1 055,05 | 944,17 | 1 012,67 | 1 370,97 | 2,0047 % |

Les MAE et RMSE sont exprimées en MW. La moyenne donne le même poids à chaque année. L'ajout des retards au biais réduit la MAE moyenne de 313,45 MW avec l'OLS linéaire et de 316,98 MW avec l'OLS quadratique. Le quadratique a la MAE moyenne la plus basse. Il devance le linéaire de 3,53 MW et le précédent correcteur quadratique sur erreurs brutes de 13,50 MW. En 2024 emboîtée, le gain face au modèle pondéré seul est de 4,39 MW (948,56 à 944,17). Le bénéfice varie donc beaucoup selon l'année.

La candidate retenue sur le développement est **XGBoost pondéré + biais par créneau + OLS quadratique**. La validation officielle du parquet diffusé le 30 décembre (850,29 MW de MAE) correspond au correcteur quadratique sur erreurs brutes. Elle constitue une autre expérience, avec arrêt anticipé sur 2024. Le test collectif de 2025 reste réservé à la fin de la comparaison des trois modèles.

## Fichiers associés

- `code/modeles/residus_xgboost.py` : biais par créneau, régression des erreurs et bootstrap temporel.
- `code/modeles/xgboost_final.py` : préparation, validation emboîtée, optimisation, pondération et correcteurs.
- `resultats/xgboost/resultats.json` : scores annuels détaillés, SHAP, Pearson, paramètres et validation 2024.
- `resultats/xgboost/optuna_30_essais.json` : résultats et hyperparamètres des 30 essais et confirmations.
- `resultats/xgboost/ponderation.json` : scores détaillés des 29 configurations.
- `resultats/xgboost/params_retenus.json` : paramètres retenus et empreintes des données.
- `resultats/comparaison/xgboost_predictions_2024.parquet` : prévisions à transmettre à l'équipe.
- `rapport/rapport_xgboost_3pages.pdf` : synthèse expérimentale.
- `rapport/rapport_gradient_boosting.pdf` : développements théoriques du gradient boosting et de XGBoost.

Les résultats numériques de ce journal sont arrondis pour faciliter la lecture. Le parquet est publié pour la comparaison collective. Les fichiers JSON détaillés sont conservés dans l'archive de travail et ne sont pas publiés dans le dépôt.
