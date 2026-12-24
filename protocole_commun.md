# Protocole commun LightGBM / XGBoost / CatBoost

Ce protocole est celui du LightGBM officiel (`train_lightgbm.py`, `METEO=tigge`), écrit par Mohamed le 24/12/2026.
Pour comparer les trois modèles sans biais, chacun suit exactement les mêmes points :
- les mêmes données ;
- les mêmes variables ;
- le même découpage ;
- la même météo ;
- les mêmes heures notées ;
- les mêmes indicateurs.

Si on change un point, on le change pour les trois.

## 1. Tâche

Prévoir la consommation électrique horaire de la France métropolitaine (`conso_mw`, en MW) un jour à l'avance (J-1).
Aucune donnée connue moins de 48 h avant l'heure prédite ne sert en entrée.

## 2. Données

| Élément | Source |
|---|---|
| Base | vue `v_base_modele` sur Neon (connexion par `DATABASE_URL` dans `.env`, jamais commité, jamais affiché) |
| Index | `heure_utc` (UTC), une ligne par heure |
| Cible | `conso_mw` (conso nationale réalisée RTE) |
| Référence RTE | `prevision_j1_mw` : **jamais en entrée**, sert seulement à comparer. Idem `prevision_j_mw` |
| Météo prévue TIGGE | `donnees/meteo_prevue_tigge/{amine,hugo,maxou,momo,yassine}_meteo_prevue_horaire.parquet`. On garde `code_region == "FR"`. C'est la prévision ECMWF du run de 00 h UTC de J-1, échéances 24 à 48 h |
| Météo prévue Open-Meteo | table `meteo_prevue` de Neon, `FR`. Elle commence le 19/01/2024 et ne sert qu'à combler les trous de TIGGE en 2024 |

Fonctions à réutiliser (ne pas les recoder, pour être sûr d'avoir la même chose) :
- `train_lightgbm.charger()` ;
- `charger_meteo_tigge()` ;
- `meteo_tigge_comblee()` ;
- `avec_meteo_prevue()` ;
- `preparer()`.

## 3. Découpage

| Jeu | Période (UTC) | Heures | Usage |
|---|---|---|---|
| Entraînement | 07/01/2012 → 31/12/2023 | 105 025 | apprentissage |
| Validation | 01/01/2024 → 31/12/2024 | 8 784 lignes, **8 783 notées** | arrêt anticipé + scores + choix des réglages |
| Test | 2025 | — | **NE PAS TOUCHER.** Une seule fois, tout à la fin, pour les 3 modèles en même temps, quand TIGGE 2025 sera disponible |

- L'entraînement commence le 07/01/2012 parce que les retards de 48 h et 168 h sont vides avant.
- **Arrêt anticipé** sur la validation 2024 uniquement, patience **100** itérations, critère L2.
- On note le modèle arrêté sur 2024, sans le réentraîner ensuite.
- Le score 2024 est donc un peu optimiste, de la même façon pour les trois modèles.
- **Heures notées** : celles où `conso_mw` et `prevision_j1_mw` existent toutes les deux, soit 8 783 h en 2024. Tous les indicateurs se calculent sur ces heures-là.

## 4. Météo : **prévue** (réaliste)

La météo d'entrée est celle qu'on aurait eue la veille. On l'utilise aussi à l'entraînement, pour que le modèle apprenne le biais de la prévision. TIGGE est en moyenne 0,6 °C plus froid que la mesure, et **on ne corrige pas ce biais à la main**.

| Années | Météo des 6 colonnes |
|---|---|
| 2012 → 2021 | mesurée (aucune prévision n'existe) |
| 2022 | TIGGE pour 7 243 h. Les **1 517 h** restantes (trous de janvier et d'août) gardent la mesurée |
| 2023 | TIGGE pour 8 016 h. Les **744 h** restantes (trou de janvier) gardent la mesurée |
| 2024 | TIGGE pour 8 025 h, et Open-Meteo pour les **759 h** restantes (trou de mai). 100 % prévue |

En code : `avec_meteo_prevue(df, meteo_tigge_comblee(), annees=(2022, 2023, 2024), combler=True)`.

- Les 6 colonnes météo sont : `temperature_c`, `humidite_pct`, `vent_ms`, `rayonnement_wm2`, `ensoleillement_min`, `precipitation_mm`.
- Les températures lissées (`temp_moy_24h`, `temp_moy_72h`) sont recalculées **après** ce remplacement, donc sur la météo prévue.
- Toujours préciser la météo d'un résultat : mesurée (optimiste) ou prévue (réaliste). Les scores du rapport sont en **prévue**.

## 5. Variables d'entrée (33)

Elles sont fabriquées par `train_lightgbm.preparer()`. On garde cette liste exacte, dans cet ordre.

| # | Variable | Origine | Note |
|---|---|---|---|
| 1 | `jour_semaine` | vue | |
| 2 | `mois` | vue | |
| 3 | `saison` | vue | **catégorielle** |
| 4 | `est_weekend` | vue | booléen → 0/1 |
| 5 | `est_ferie` | vue | |
| 6 | `nom_ferie` | vue | **catégorielle**, « aucun » hors jours fériés |
| 7 | `est_jour_ouvre` | vue | |
| 8 | `est_pont` | vue | |
| 9 | `vacances_zone_a` | vue | |
| 10 | `vacances_zone_b` | vue | |
| 11 | `vacances_zone_c` | vue | |
| 12 | `nb_zones_vacances` | vue | |
| 13 | `periode_noel` | vue | |
| 14 | `fin_annee` | vue | |
| 15 | `saison_chauffage` | vue | |
| 16 | `temperature_c` | météo prévue (§ 4) | |
| 17 | `humidite_pct` | météo prévue | |
| 18 | `vent_ms` | météo prévue | |
| 19 | `rayonnement_wm2` | météo prévue | |
| 20 | `ensoleillement_min` | météo prévue | |
| 21 | `precipitation_mm` | météo prévue | |
| 22 | `en_confinement` | vue | |
| 23 | `evt_energie` | vue | seul événement gardé (crise de l'énergie, connue à l'avance) |
| 24 | `heure` | fabriquée | heure de Paris (`heure_locale.hour`) |
| 25 | `jour_annee` | fabriquée | jour de l'année, heure de Paris |
| 26 | `pont` | fabriquée | jour ouvré coincé entre un férié et un week-end |
| 27 | `veille_ferie` | fabriquée | |
| 28 | `lendemain_ferie` | fabriquée | |
| 29 | `lag_48h` | fabriquée | conso de t − 48 h (grille horaire complète) |
| 30 | `lag_168h` | fabriquée | conso de t − 168 h |
| 31 | `moy_7j_48h` | fabriquée | moyenne de la conso sur 168 h, décalée de 48 h (au moins 120 h présentes) |
| 32 | `temp_moy_24h` | fabriquée | moyenne de la température sur les 24 h précédentes, heure courante incluse (au moins 18 h présentes) |
| 33 | `temp_moy_72h` | fabriquée | moyenne sur 72 h (au moins 54 h présentes) |

**Colonnes exclues** (jamais en entrée) :

| Colonnes | Raison |
|---|---|
| `conso_mw` | c'est la cible |
| `prevision_j1_mw`, `prevision_j_mw` | prévisions RTE, comparaison seulement |
| `code_region` | inutile au niveau national |
| `heure_locale` | remplacée par `heure` et `jour_annee` |
| `mois_num` | doublon de `mois` |
| `tempo_couleur`, `tempo_bleu`, `tempo_blanc`, `tempo_rouge` | annoncées la veille vers 11 h : fuite de moins de 48 h |
| `evt_imprevisible` | fuite de moins de 48 h |
| `evt_sanitaire`, `evt_geopolitique`, `evt_social`, `evt_reglementaire`, `evt_sport`, `evt_meteo`, `evt_choc_national` | retirés par la sélection de variables |

**Nettoyage** :
- les booléens deviennent 0/1 ;
- les colonnes texte deviennent des catégories, les vides valant « aucun ». La conversion se fait sur tout le tableau avant le découpage, pour que l'entraînement et la validation aient les mêmes codes ;
- on retire les lignes où il manque la cible ou une variable.

Pour XGBoost et CatBoost, on passe `saison` et `nom_ferie` en catégorielles natives : `enable_categorical=True` pour XGBoost, `cat_features` pour CatBoost. Sinon, on les encode, mais on le signale.

## 6. Réglages LightGBM retenus

```python
PARAMS = dict(n_estimators=8000, learning_rate=0.05, num_leaves=31,
              min_child_samples=800, subsample=0.8, subsample_freq=1,
              colsample_bytree=0.6, linear_tree=True, linear_lambda=100.0,
              random_state=42, verbose=-1)
# + early_stopping(100) sur 2024
```

- `min_child_samples=800` a été choisi en météo prévue par la validation glissante (§ 8), avec 4 graines.
- Sur les 3 plis, la MAE moyenne passe de 1 288 à 1 218 MW par rapport à 400.

Les autres modèles choisissent leurs réglages **avec la même procédure** (§ 8), jamais sur 2025.

## 7. Indicateurs (sur les 8 783 heures notées de 2024)

Erreur `e = prédiction − réel`, en MW.

| Indicateur | Définition |
|---|---|
| MAE | moyenne de \|e\| |
| RMSE | racine de la moyenne de e² |
| MAPE | moyenne de \|e\| / réel × 100 |
| R² | 1 − SSE / SST |
| Biais | moyenne de e (positif = surestime) |
| Pire heure (norme infinie) | max de \|e\| |
| Pire jour | max sur les jours (heure de Paris) de \|moyenne journalière de e\| |
| MAE pics | MAE sur les heures où le réel dépasse 75 GW |
| MAE froid | MAE sur les heures où la température **mesurée** est sous 3 °C (même classement pour tous) |
| Queues | heures au-delà de 4σ, comparées à ce que donne une loi normale (0,56 h sur 8 783), kurtosis, Jarque-Bera (`stats_gauss` de `incertitude_lightgbm.py`) |

Sur ces mêmes heures, on donne toujours **RTE J-1** et la **naïve 7 jours** (`lag_168h`).

## 8. Choix des réglages : validation glissante

| Pli | Entraînement | Arrêt anticipé et score |
|---|---|---|
| 1 | ≤ 2021 | 2022 |
| 2 | ≤ 2022 | 2023 |
| 3 | ≤ 2023 | 2024 |

- La météo est la même qu'au § 4 : prévue en 2022-2024, mesurée avant.
- Chaque réglage est testé avec **au moins 3 graines**, et on regarde la MAE moyenne sur les graines.
- On garde un réglage s'il améliore la MAE moyenne des 3 ans et, si possible, chaque année.
- 2022 reste mauvaise pour tous les modèles (crise de l'énergie, aucune prévision météo dans l'entraînement avant 2022). Il ne faut pas choisir un réglage uniquement parce qu'il « répare » 2022.
- Script modèle : `reglage_meteo_prevue.py`.

## 9. Ce que chacun rend pour la comparaison

Un parquet `resultats/predictions_2024_<modele>.parquet` :
- index `heure_utc` (UTC) ;
- une colonne `prediction` en MW ;
- au moins les 8 783 heures notées de 2024.

La comparaison se fait sur ces 8 783 heures, avec les indicateurs du § 7, la même référence RTE et la même météo prévue.

Exemple : `resultats/predictions_2024_lightgbm.parquet` (LightGBM national, météo prévue, MAE 786 MW).

## 10. Résultats LightGBM de référence (validation 2024, météo prévue)

| Prévision | MAE | RMSE | MAPE | Biais | Pire heure | Pire jour |
|---|---|---|---|---|---|---|
| LightGBM national | 786 | 1 022 | 1,57 % | −253 | 4 962 | 2 781 |
| LightGBM, somme des 12 modèles régionaux | 745 | 978 | 1,47 % | −261 | 4 680 | 2 423 |
| RTE J-1 | 1 428 | 1 766 | 2,86 % | −1 146 | 8 170 | 4 979 |

Validation glissante, MAE en MW (2022 / 2023 / 2024 / moyenne) :

| Prévision | 2022 | 2023 | 2024 | Moyenne |
|---|---|---|---|---|
| LightGBM national (4 graines) | 1 895 | 965 | 794 | 1 218 |
| LightGBM régional, somme (3 graines) | 1 627 | 900 | 744 | 1 091 |
| RTE | 1 025 | 1 366 | 1 428 | 1 273 |

## 11. Variante régionale

Script : `lightgbm_regional_meteo_prevue.py`.
- Un modèle par région (les 12 régions, sans la Corse), avec les mêmes 33 variables, calculées sur la conso et la météo de la région.
- Conso régionale : `donnees/conso_regionale/conso_regionale_horaire.parquet`.
- Météo : la mesurée régionale (`donnees/conso_regionale/meteo_observee_regionale.parquet`), dont les trous sont comblés par la moyenne des autres régions à la même heure. Puis TIGGE régional en 2022-2024, comblé de la même façon qu'au § 4.
- Mêmes paramètres et même découpage.
- On note la somme des 12 régions contre la conso nationale. L'écart entre la somme régionale réelle et la conso nationale est de 1 MW en moyenne.
- Attention : le 13/04/2024, les données RTE transfèrent environ 3 GW des Hauts-de-France vers l'Auvergne-Rhône-Alpes. Ça touche les scores par région, pas la somme.

## 12. Relancer

```bash
METEO=tigge .venv/bin/python train_lightgbm.py              # modèle officiel
.venv/bin/python reglage_meteo_prevue.py                    # validation glissante
.venv/bin/python lightgbm_regional_meteo_prevue.py          # régional
.venv/bin/python reglage_regional_meteo_prevue.py --archi par_region
```

Sans `METEO=tigge`, `train_lightgbm.py` tourne en météo **mesurée** : c'est une version optimiste, qui ne sert qu'à comparer.
