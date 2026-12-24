# POWER — Expérimentations XGBoost

> Historique des campagnes antérieures au protocole commun du 24 décembre 2026. Pour les comparaisons officielles entre modèles, se référer à [protocole_commun.md](protocole_commun.md) (33 variables).

## 1. Objectif et protocole

Prévision horaire de la consommation électrique (MW). Les expérimentations visent à améliorer XGBoost par sélection de variables, pondération temporelle, correction des résidus et modélisation de leur covariance.

La configuration récente comporte **36 variables**, contre 29 initialement. L'historique commence en 2012. La météo observée est utilisée en entraînement et la météo prévisionnelle TIGGE/ECMWF en validation. L'année 2025 est réservée au test final et n'intervient pas dans la sélection des modèles. Les données Neon sont consultées en lecture seule.

| Fold | Entraînement | Validation |
|---|---|---|
| 1 | 2012–2021 | 2022 |
| 2 | 2012–2022 | 2023 |
| 3 | 2012–2023 | 2024 |

Le critère de sélection est la moyenne arithmétique des trois RMSE annuels : `J = (RMSE_2022 + RMSE_2023 + RMSE_2024)/3`. Une baisse du RMSE constitue une amélioration. Les années de validation ne sont pas des années de test indépendant.

### Hyperparamètres documentés

| Paramètre | Ancienne configuration (29 variables) |
|---|---:|
| n_estimators (maximum) | 3000 |
| max_depth | 7 |
| learning_rate | 0.03 |
| min_child_weight | 5 |
| subsample | 0.8 |
| colsample_bytree | 0.8 |
| early_stopping_rounds | 100 |
| eval_metric | RMSE |

Les valeurs finales des hyperparamètres du modèle à 36 variables, l'espace de recherche et les scores de chaque essai ne sont pas retrouvés. Les paramètres ci-dessus ne doivent donc pas être attribués à ce dernier modèle.

## 2. Synthèse des pistes

| Piste | Résultat | Conclusion |
|---|---|---|
| Sélection SHAP (29 variables) | RMSE 1111,84 → 1215,73 à 2160,72 MW | Dégradation |
| Passage à 36 variables | Comparaison contrôlée non retrouvée | Gain non établi |
| Pondération temporelle (29 variables) | 1684,2 → 1619,4 MW en CV | Amélioration en CV, généralisation non établie |
| Pondération temporelle (36 variables) | 1902 → 1856 MW | Amélioration de 2,42 % |
| Correction OLS linéaire | 1930 → 1314 MW | Amélioration de 31,92 % |
| Correction OLS quadratique | 1930 → 1309 MW | Amélioration de 32,18 % |
| Second XGBoost sur les résidus | 1930 → 1340 MW | Amélioration de 30,57 %, inférieure à OLS |
| GLS avec covariance AR(1) | Résultats insatisfaisants | Dégradation qualitative |
| GLS avec covariance empirique | RMSE 2022 supérieur de 247,4 % à la référence | Dégradation malgré un progrès par rapport à GLS AR(1) |

Les références diffèrent entre campagnes : les gains ne sont comparables qu'à l'intérieur d'une même campagne.

## 3. Sélection des variables par SHAP (ancienne campagne)

Script : `train_xgboost_meteo_prevue_shap.py`.

Entraînement pour SHAP sur 2012–2022, calcul des importances sur 2023, sélection par importance absolue cumulée, puis réentraînement sur 2012–2023 (105 025 observations) et validation sur 2024 (8 287 observations). 2025 reste intacte.

| Configuration | Variables | RMSE (MW) | MAE (MW) | MAPE | Variation RMSE |
|---|---:|---:|---:|---:|---:|
| Full | 29 | 1111,84 | 831,84 | 1,678 % | Référence |
| SHAP-90 | 10 | 1215,73 | 886,24 | 1,796 % | +9,34 % |
| SHAP-85 | 8 | 1835,15 | — | — | +65,06 % |
| SHAP-80 | 7 | 2160,72 | — | — | +94,34 % |

**Conclusion :** toutes les réductions de variables dégradent le RMSE. Le modèle complet est conservé dans cette campagne.

## 4. Pondération temporelle

Poids exponentiels : `w_i = exp(-β Δt_i)`, où Δt est l'ancienneté en années. Une variante avec plancher p a également été étudiée ; sa formule exacte reste à confirmer.

### Campagne à 29 variables

Neuf valeurs de β ont été explorées entre 0,025 et 1 an⁻¹ ; β = 0,30 a été retenu. La grille complète n'est pas retrouvée.

| Configuration | Approche | RMSE CV (MW) | Gain CV | RMSE 2024 (MW) | Effet 2024 vs A |
|---|---|---:|---:|---:|---|
| A | Référence | 1684,2 | — | 1274,1 | Référence |
| B | Poids normalisés | 1646,2 | 2,26 % | 1339,3 | Dégradation |
| C | Régularisation seule | 1659,0 | 1,50 % | 1198,4 | Amélioration |
| D | Poids bruts | 1625,2 | 3,50 % | 1279,0 | Dégradation |
| E | Configuration optimisée (définition exacte non retrouvée) | 1619,4 | 3,85 % | — | Non établi |

La pondération modifie aussi l'échelle effective de la régularisation de XGBoost. L'équivalence attendue entre D et E n'a pas été vérifiée : écart de prédiction rapporté de 152 MW et 2372/2375 arbres respectivement. Les gains CV ne se confirment pas systématiquement en 2024.

### Campagne à 36 variables

| Configuration | RMSE moyen (MW) | Gain |
|---|---:|---:|
| Sans pondération | 1902 | — |
| β = 0,30 ; p = 0 | 1856 | 2,42 % |
| β = 1,00 ; p = 0,10 | 1856 | 2,42 % |

**Conclusion :** amélioration modérée, identique à la précision des scores disponibles.

## 5. Diagnostic des résidus

Résidu : `e_t = y_t - ŷ_t`. Les diagnostics étudiés incluent ACF/PACF, biais, variance glissante, RMSE par heure/saison/année et concentration des erreurs quadratiques.

Dans la campagne à 29 variables, l'ACF au retard 1 h était proche de 0,924 et celle à 24 h de 0,612. À 48 h :

| Année | A (référence) | D (pondération brute) |
|---|---:|---:|
| 2022 | 0,62 | 0,61 |
| 2023 | 0,38 | 0,36 |
| 2024 | 0,21 | 0,18 |

Les 1 % de résidus les plus élevés en valeur absolue représentaient 10,7–15,5 % de la somme des carrés ; les 5 % représentaient 31,4–42,2 %. Des biais et longues séquences d'erreurs ont été observés, sans preuve que les observations soient aberrantes.

**Conclusion :** la dépendance temporelle motive la correction des résidus ; sa variabilité annuelle limite la généralisation. Ce diagnostic ne constitue pas à lui seul un gain de performance.

## 6. Correction des résidus

Prédiction finale : `ŷ_final(t) = ŷ_XGB(t) + ê(t)`. Trois correcteurs ont été comparés : OLS linéaire, OLS quadratique et second XGBoost. Les résidus d'apprentissage doivent être hors échantillon et les entrées du correcteur disponibles à l'instant de prévision. Les retards exacts, coefficients et fenêtres d'apprentissage des correcteurs ne sont pas retrouvés ; leur conformité à l'horizon de prévision reste à vérifier.

### Résultats moyens rapportés pour la campagne récente

| Modèle | RMSE moyen (MW) | Gain vs référence |
|---|---:|---:|
| XGBoost | 1930 | — |
| XGBoost + OLS linéaire | 1314 | 31,92 % |
| XGBoost + OLS quadratique | 1309 | 32,18 % |
| XGBoost + second XGBoost | 1340 | 30,57 % |

**Conclusion :** les trois correcteurs améliorent le RMSE ; OLS quadratique est le meilleur sur cette campagne, avec seulement 5 MW d'écart sur OLS linéaire.

### Ancienne étude : généralisation annuelle

| Année | XGBoost (MW) | OLS linéaire (MW) | Gain | OLS quadratique (MW) | Gain |
|---|---:|---:|---:|---:|---:|
| 2022 | 1882,07 | 1184,78 | 37,05 % | 1153,90 | 38,69 % |
| 2023 | 1979,00 | 1378,69 | 30,33 % | 1416,29 | 28,43 % |
| 2024 | 1198,32 | 1196,73 | 0,13 % | 1174,10 | 2,02 % |

**Conclusion :** gains importants en 2022–2023, faibles en 2024. Ces résultats ne correspondent pas aux moyennes de la campagne récente. La diminution de l'autocorrélation est une hypothèse explicative, pas une causalité démontrée.

## 7. Fonction objectif GLS

Remplacement du critère quadratique classique `eᵀe` par `eᵀΣ⁻¹e` pour tenir compte de la covariance temporelle des erreurs pendant l'entraînement.

### Covariance AR(1)

Coefficient estimé φ = 0,93030. La covariance théorique suit `Σ_ij = σ² φ^|i-j|`. À 48 h, l'ACF théorique vaut environ 0,031, contre 0,366 empiriquement sur les résidus historiques étudiés.

**Conclusion :** AR(1) sous-estime la dépendance à long terme ; performances insatisfaisantes. Le score exact n'est pas retrouvé.

### Covariance empirique

Résidus hors échantillon de 2016 à 2021, centrés, autocovariances moyennées aux retards 0–167 h, matrice de Toeplitz `Σ_ij = γ(|i-j|)`, blocs hebdomadaires de 168 h, régularisation `Σ_reg = Σ + λI`.

| Paramètre | Valeur |
|---|---:|
| Dimension | 168 × 168 |
| λ (MW²) | 1 426 646 |
| Variance initiale (MW²) | 2 081 069 |
| Variance régularisée (MW²) | 3 507 715 |
| Conditionnement initial | 2936,33 |
| Conditionnement régularisé | 100 |

En 2022, le RMSE reste supérieur de 247,4 % à celui du XGBoost classique. La convergence n'est pas établie après 3000 arbres.

**Conclusion :** amélioration par rapport à GLS AR(1), mais forte dégradation par rapport à XGBoost classique. La covariance empirique ne suffit pas à rendre l'objectif performant. Le traitement de la Hessienne non diagonale dans XGBoost reste à documenter.

## 8. Données météorologiques prévisionnelles

Fichier étudié : `amine_meteo_prevue_horaire.parquet` (3672 heures, juin–octobre 2024). Des échéances de 24 à 47 h ont été étudiées. Aucun gain isolé et contrôlé attribuable à cette piste n'est retrouvé. Vérifier la couverture et l'identité des timestamps avant toute comparaison de scores.

## 9. Bilan et limites de traçabilité

La correction OLS quadratique fournit le meilleur gain relatif retrouvé dans la campagne récente ; la correction linéaire est presque équivalente. La pondération temporelle apporte un gain plus modeste. La sélection SHAP et les objectifs GLS testés ne sont pas retenus au vu de leurs résultats.

Ce README synthétise les échanges historiques disponibles, et non une réexécution des scripts. Restent à récupérer : liste des 36 variables, hyperparamètres finaux et grille de recherche, définition exacte de E et du plancher p, paramètres des correcteurs, scores manquants, dates et couverture exactes de chaque campagne. Le gain du passage de 29 à 36 variables n'est pas démontré par une comparaison contrôlée disponible. Aucun score de test 2025 n'est rapporté. Les valeurs arrondies peuvent induire de faibles écarts dans les pourcentages.