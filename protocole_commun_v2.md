# POWER — Proposition de protocole commun v2

**Proposition d'Amine Elmasrar — 24 décembre 2026 — à valider collectivement.**

Ce document complète le [protocole initial](protocole_commun.md) de Mohamed sans le remplacer avant accord de l'équipe. Les [expérimentations historiques XGBoost](historique_xgboost.md) restent distinctes du nouveau benchmark.

## 1. Objectif et données

Comparer LightGBM, XGBoost et CatBoost pour la prévision horaire nationale à J-1, puis mesurer les gains des mêmes améliorations sur les trois algorithmes et leur complémentarité.

- Base Neon : v_base_modele, cible conso_mw, index heure_utc unique, grille UTC complète ; calendrier en heure de Paris.
- Reprendre les 33 variables du protocole initial comme référence, après audit de leur disponibilité. Mutualiser la préparation dans un module indépendant des modèles. Figer les données, le schéma et les masques d'évaluation.
- Fixer une heure quotidienne d'émission J-1 après disponibilité effective du run ECMWF 00 UTC ; prévoir les 24 heures UTC du lendemain. Vérifier la disponibilité de RTE J-1 pour la comparaison. Les retards de consommation de 48 h et 168 h sont conservés ; la règle des 48 h ne s'applique pas indistinctement à la météo prévue. Toute entrée doit être disponible à l'émission, y compris les événements, les données révisées et les moyennes glissantes.
- Exclure les prévisions RTE des entrées. Auditer evt_energie, en_confinement et les éventuels doublons de ponts. Catégories natives autorisées pour chaque modèle ; vocabulaire appris sur le train, inconnues gérées explicitement.
- Entraînement : météo observée 2012–2021 ; météo prévue à partir de 2022 lorsqu'elle existe, météo observée en remplacement uniquement pour l'apprentissage selon une règle commune tracée.
- Évaluation principale : TIGGE réellement disponible à l'émission ; Open-Meteo seulement si son archive correspond à une prévision émise avant le cutoff. Aucun remplacement par météo observée future. Recalculer les moyennes météo à partir des informations accessibles à chaque émission, sans runs futurs.
- Couverture TIGGE annoncée : 7 243 h en 2022, 8 016 h en 2023, 8 025 h en 2024 ; 759 h Open-Meteo en 2024 à vérifier. La couverture admissible définitive dépend de l'audit, notamment des variables dérivées.
- Fixer avant entraînement les mêmes heures notées pour tous, avec cible, référence RTE et entrées admissibles. Rapporter les exclusions et la couverture. La météo observée en validation ne constitue qu'un diagnostic séparé.
- Ne pas consulter les cibles 2025 pendant le développement.

## 2. Validation et critères

| Pli | Apprentissage interne | Early stopping | Réentraînement | Validation externe |
|---|---|---|---|---|
| 1 | 2012–2020 | 2021 | 2012–2021 | 2022 |
| 2 | 2012–2021 | 2022 | 2012–2022 | 2023 |
| 3 | 2012–2022 | 2023 | 2012–2023 | 2024 |

Déterminer le nombre d'arbres sur la validation interne (patience 100), puis réentraîner sur toute la période antérieure au pli externe avec ce nombre fixé. En 2021, l'arrêt anticipé utilise la météo observée faute d'archives prévues : limite à signaler. Les plis externes servent au développement et ne constituent pas un test indépendant.

Critère proposé : J = (RMSE_2022 + RMSE_2023 + RMSE_2024)/3. MAE secondaire obligatoire. Objectif quadratique et early stopping RMSE communs. Si le cahier des charges impose la MAE comme critère de sélection, la choisir collectivement avant les essais et l'utiliser aussi pour l'arrêt anticipé. Rapporter chaque année séparément.

## 3. Six axes expérimentaux

### E1 — Pearson, SHAP et sélection des variables

Sur les données antérieures à chaque pli externe :
- Calculer la matrice de corrélation de Pearson entre variables numériques et leur corrélation avec la cible ; examiner les redondances (|r| >= 0,95 comme seuil indicatif). Ne pas traiter les codes arbitraires de catégories comme des quantités numériques.
- Calculer les valeurs SHAP de chaque modèle sur des prédictions de validation interne hors échantillon, en MW, avec un échantillon temporel commun et une méthode d'explication documentée. Rapporter les importances moyennes absolues, les graphiques de dépendance et la stabilité annuelle des classements.
- Comparer les classements des trois modèles. Pearson mesure une dépendance linéaire ; SHAP explique les prédictions d'un modèle, sans démontrer de causalité ni d'inutilité d'une variable.
- Limiter la sélection à une variante commune : retirer les redondances confirmées et les variables faiblement utiles aux trois modèles, selon une règle fixée avant l'évaluation externe. Comparer ce sous-ensemble aux 33 variables complètes avec les mêmes paramètres et heures. Si aucun retrait n'est justifié, conserver les 33 variables.
- Ne jamais calculer une sélection à partir des cibles du pli externe ou de 2025. Les SHAP externes peuvent être présentés a posteriori à titre descriptif.

### E2 — Benchmark et optimisation

Comparer les trois modèles nationaux à 33 variables, sans pondération ni correcteur, avec arbres à feuilles constantes. La variante sélectionnée E1 est comparée à cette référence ; ne pas multiplier les seuils SHAP. LightGBM linear_tree=True peut être rapporté séparément comme extension spécifique, pas comme référence classique.

| Paramètre | LightGBM | XGBoost | CatBoost |
|---|---|---|---|
| Arbres maximum | 8000 | 8000 | 8000 |
| Learning rate (log) | 0.01–0.15 | 0.01–0.15 | 0.01–0.15 |
| Complexité | num_leaves 15–127 ; max_depth 3–10 ou -1 | max_depth 3–10 | depth 4–10 |
| L2 | 0–1000 | 0–1000 | 0.1–100 |
| Taille minimale | min_child_samples 50–1600 | min_child_weight 1–100 | selon stratégie compatible |
| Sous-échantillonnage | 0.6–1 | 0.6–1 | selon bootstrap compatible |

Plages proposées, non optimales a priori. Respecter les contraintes de chaque bibliothèque. Optuna : 30 configurations par modèle, graine 42, trois plis ; confirmer les trois meilleures avec les graines 42, 123, 456. Les anciens réglages compatibles peuvent être inclus dans ce budget. Même matériel et nombre de threads lorsque possible ; mesurer temps et mémoire. Ne pas sélectionner la meilleure graine. Fixer la règle de déploiement (graine 42 ou moyenne des trois, identique pour tous) avant le test.

### E3 — Pondération temporelle

Tester sur la référence E2 : w_i = p + (1-p) exp(-beta * delta_t_i), delta_t_i en années depuis la fin du train. Normaliser les poids à une moyenne de 1 sur chaque train.

Grille limitée : (beta,p) = (0,0), (0.1,0), (0.3,0), (1,0.1). Même grille pour tous. Comparer à E2 sur les mêmes heures et graines. La normalisation limite mais n'annule pas les effets sur la régularisation. Réoptimisation éventuelle seulement avec un budget supplémentaire commun.

### E4 — Analyse et correction des résidus

Convention r_t = y_t - prediction_t ; prediction_corrigee = prediction_t + correction_t.

Analyser biais, ACF/PACF, autocorrélations à 48, 72 et 168 h, erreurs par année et heure. Tester seulement correction constante du biais, OLS linéaire et Ridge (alpha : 0.1, 1, 10, 100 après standardisation sur le train). Variables candidates communes : résidus à 48, 72 et 168 h, heure et température prévue, sous réserve de disponibilité à l'émission.

Produire les résidus d'apprentissage par prédictions chronologiques hors échantillon, par exemple à partir de 2016, avec entraînement antérieur et arrêt anticipé interne. Documenter le décalage météo observée/prévue. Ajuster les coefficients et choisir alpha uniquement sur des périodes antérieures au pli externe. Pendant l'évaluation, les résidus passés sont utilisables seulement après publication de la consommation réelle et à partir de prédictions archivées. Aucun ajustement des coefficients sur le pli évalué. Si un retard est indisponible, appliquer une correction nulle prédéfinie sans retirer l'heure du score.

Les gains historiques ne sont pas acquis tant que la causalité n'a pas été vérifiée. GLS abandonné ; pas de correcteurs complexes dans cette campagne.

### E5 — National et régional

Comparer pour chaque algorithme un modèle national direct et douze modèles régionaux indépendants dont les prédictions sont sommées. Même découpage, sources, familles de variables et masques nationaux. Réutiliser les réglages nationaux pour limiter le coût ; signaler que ce choix ne garantit pas l'optimum régional. Vérifier la disponibilité des données régionales et la cohérence de la somme des cibles. Analyser les corrélations entre erreurs régionales et leur compensation. Ne pas confondre gain d'architecture et gain algorithmique.

### E6 — Comparaison globale et combinaison

Comparer les trois modèles bruts puis les trois systèmes améliorés. Tester deux ensembles seulement :
1. Moyenne arithmétique des trois prédictions.
2. Combinaison convexe : poids positifs ou nuls, somme égale à 1, minimisant l'erreur quadratique sur des prédictions historiques hors échantillon.

Pour chaque pli externe, estimer les poids uniquement sur des prédictions hors échantillon antérieures à ce pli, jamais sur le pli évalué. Si l'historique disponible est insuffisant, conserver la moyenne simple. Analyser Pearson entre les erreurs des trois modèles sur les mêmes timestamps, ainsi que leurs biais et moments croisés. Une forte corrélation peut limiter le gain de combinaison. Comparer l'ensemble au meilleur modèle individuel et à RTE.

## 4. Règle de décision et limitation du nombre d'essais

E2 constitue la référence commune. Évaluer E1 (sélection), E3, E4 et E5 isolément par rapport à cette référence avant de combiner uniquement les améliorations retenues. Pas de produit cartésien de toutes les variantes. Pour chaque piste, publier le RMSE et la MAE par année, la moyenne, le gain relatif et la stabilité entre graines. Gain RMSE (%) = 100 * (RMSE_ref - RMSE_variante) / RMSE_ref ; positif = amélioration, négatif = dégradation. Si les gains sont instables ou faibles, préférer la variante simple ; documenter les arbitrages. E6 intervient après la sélection des systèmes individuels.

## 5. Évaluation commune et reproductibilité

- RMSE, MAE, MAPE, R², biais (réel moins prédiction), quantiles 95/99 % et maximum absolu ; MAE des pics > 75 GW et périodes froides < 3 °C (température observée uniquement pour classer les heures).
- Pire biais journalier absolu et pire MAE journalière, séparément ; scores par année et heure.
- Références RTE J-1 et naïve lag_168h sur exactement les mêmes heures ; gain relatif contre chaque référence.
- Comparaisons appariées : bootstrap par blocs de 168 h, 2 000 réplications, sensibilité à la longueur des blocs ; test Diebold-Mariano avec variance HAC et correction de Holm pour les trois comparaisons principales si les hypothèses sont raisonnables. Ne pas traiter les heures autocorrélées comme indépendantes. Les résultats de développement restent exploratoires.
- Sauvegarder configuration, hyperparamètres, nombre d'arbres, graines, versions des bibliothèques, commit Git, version des données, masques, durée et mémoire.
- Parquet par expérience : heure_utc, instant_emission, prediction, cible, prevision_j1_mw, source_meteo, identifiant d'expérience, pli et graine. Conserver le format de prédictions du protocole initial pour la comparaison.

## 6. Test final 2025

Après validation collective des choix, figer les variables, paramètres, correcteurs, poids d'ensemble et règles de disponibilité. Déterminer le nombre d'arbres exclusivement sur les données antérieures à 2025, puis réentraîner sur 2012–2024. Les correcteurs et poids sont appris sur les prédictions historiques hors échantillon. Évaluer simultanément les trois modèles et l'ensemble sur le masque 2025 prédéfini lorsque les archives météo admissibles sont disponibles. Les retards de consommation et résidus 2025 ne sont utilisés qu'en simulation chronologique, après leur disponibilité réelle, sans ajustement des paramètres. Aucun retour à l'optimisation après ouverture du test.

## 7. Points à valider avant lancement

Heure exacte d'émission, disponibilité des archives météo et RTE, audit des 33 variables, métrique principale, budget informatique et règle de sélection finale. Ce document est une proposition méthodologique ; aucun nouveau résultat expérimental n'est revendiqué. Les résultats historiques ne sont pas directement comparables.
