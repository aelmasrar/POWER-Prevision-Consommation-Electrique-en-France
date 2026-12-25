# Consignes communes : comparer LightGBM, XGBoost et CatBoost

But : les trois modèles notés exactement de la même façon, sur les mêmes heures, pour pouvoir les comparer et en faire la moyenne.

## 1. Le fichier à rendre

Un fichier par modèle : `resultats/comparaison/<modele>_predictions_2024.parquet` (`lightgbm`, `xgboost`, `catboost`).

Une ligne par heure de 2024, colonnes :

| Colonne | Contenu |
|---|---|
| `heure_utc` | heure en UTC (pas l'heure de Paris) |
| `reel_mw` | consommation réelle |
| `prevu_mw` | prévision du modèle |
| `rte_j1_mw` | prévision RTE J-1 (comparaison seulement) |
| `source_meteo` | `TIGGE`, `Open-Meteo` ou `mesuree` |

Exemple (LightGBM) :

```
                heure_utc  reel_mw  prevu_mw  rte_j1_mw source_meteo
2024-01-01 00:00:00+00:00  53174.0   51727.0    52837.5        TIGGE
2024-01-01 01:00:00+00:00  53082.0   51171.0    51550.0        TIGGE
2024-01-01 02:00:00+00:00  50892.0   48708.0    48950.0        TIGGE
2024-05-02 22:00:00+00:00  49178.0   48041.0    45625.0   Open-Meteo
2024-05-02 23:00:00+00:00  45764.0   44629.0    43287.5   Open-Meteo
```

Mettre **toutes** les heures qu'on a, même celles qu'on ne note pas : le tri se fait ensuite, pareil pour tout le monde.

## 2. Données et découpage

- Entraînement ≤ 2023, validation 2024, test 2025.
- 2025 ne sert qu'une fois, à la toute fin. Ne pas le noter maintenant.
- Arrêt anticipé (early stopping) sur 2024 uniquement pour le modèle final.
- `prevision_j1_mw` et `prevision_j_mw` (RTE) jamais en variable d'entrée.
- Décalages : `lag_48h` minimum, jamais `lag_24h`.

## 3. Météo

- Entraînement et validation en météo **prévue** : TIGGE (ECMWF, run 00 h de la veille).
- Là où TIGGE manque en 2024 (surtout mai) : prévision Open-Meteo (`meteo_prevue` dans Neon).
- Là où il n'y a aucune prévision (2022 : 1 517 h, 2023 : 744 h) : météo mesurée pour l'**entraînement**, mais l'heure n'est **pas notée**.
- Code commun : `meteo_tigge_comblee()` et `avec_meteo_prevue(..., combler=True)` dans `train_lightgbm.py`.

## 4. Heures notées

Une heure est notée si :
1. `source_meteo` vaut `TIGGE` ou `Open-Meteo` (jamais `mesuree`) ;
2. `reel_mw`, `prevu_mw` et `rte_j1_mw` sont présents ;
3. elle est présente dans **les trois fichiers**.

LightGBM : 8 783 h en 2024 (manque seulement le 27/10 à 00 h UTC, absente de la base), dont 8 025 TIGGE et 758 Open-Meteo.

Décidé : Open-Meteo compte comme une vraie prévision quand TIGGE manque. Comparaison sur ≈ 8 783 h.

## 5. Scores

- Erreur = réel − prévision (biais positif = on sous-estime).
- Tableau : MAE, RMSE, MAPE, biais, pire heure (`erreur_max`), pire jour, avec RTE à côté.
- Fonction commune : `scores()` de `train_lightgbm.py`.

## 6. Réglage des paramètres (validation emboîtée)

Pour noter l'année A (2022, 2023, 2024) :
1. entraîner sur ≤ A−2, arrêt anticipé sur A−1 → nombre d'arbres ;
2. réentraîner sur ≤ A−1 avec ce nombre d'arbres ;
3. noter A (heures notées seulement, point 4).

Score d'un réglage = moyenne des 3 années, si possible sur plusieurs graines.
Choix : la **MAE** décide ; la RMSE et la pire heure ne doivent pas se dégrader nettement.

## 7. Ensuite

- Moyenne des trois modèles, heure par heure, sur les heures communes.
- Bootstrap par blocs + test de Diebold-Mariano pour savoir si un écart entre deux modèles est réel.
