# Journal de bord : yassine

Essais faits avec Claude sur POWER (série temporelle, AR à 48 h, Kalman, XGBoost hybride, météo prévue TIGGE).
Les dates marquées « environ » sont reconstituées : la date exacte n'a pas été notée sur le moment.
L'adresse de la base Neon n'est volontairement écrite nulle part ici ni dans le dépôt (elle est dans `.env`, non commité).

## 2026-11-25 (travail du 22 au 25 novembre, environ) : positionner le problème en série temporelle

- **Objectif** : répondre au prof, qui demande d'aborder POWER aussi en série temporelle « classique » et de se positionner par rapport aux choix faits (22/11), puis avec une vision traitement du signal (25/11).
- **Ce qui a été fait** : slides sur la régression linéaire (pourquoi on commence par elle, comment elle prend en compte la tendance), sur la différence entre XGBoost et régression linéaire, sur les processus ARMA/ARIMA et sur l'idée d'un modèle autorégressif. Réduit à une seule slide à la demande de Yassine. Présentation au prof faite le 25/11.
- **Résultat** : Partiel. Les slides existent, mais Yassine a signalé plusieurs fois ne pas avoir compris les explications (tendance, pourquoi la régression est meilleure sur le biais que XGBoost) ; reprises pas à pas ensuite.
- **Chiffres** : aucun repris dans ce journal.
- **Suite** : le prof demande un AR adapté à la contrainte de 48 h, traité comme en filtrage optimal (voir l'entrée suivante).

## 2026-11-30 (jusqu'au 1er décembre, environ) : AR à retards >= 48 h (`14_ar_48h.py`)

- **Objectif** : modéliser la consommation par un AR adapté à la règle des 48 h, comme le demande le prof (30/11), en s'appuyant sur le cours de Grivel et le projet de filtrage optimal (I2SC).
- **Ce qui a été fait** : décomposition y(k) = d(k) + x(k), où d(k) est une régression sans retards (tendance, heure, jour, saison de Fourier, calendrier, météo) et x(k) le reste. AR sur le reste avec les coefficients a_1..a_47 annulés (Yule-Walker restreint), retards 48 à p. Ordre p = 336 (289 coefficients) choisi par AIC (FPE proposé d'abord, remplacé par AIC à la demande de Yassine). Slide « AR à 48 h » avec la justification théorique de chaque partie d'après le cours de Grivel, puis QCM de révision.
- **Résultat** : Marche. Sur 2024 (protocole de l'époque avec météo mesurée), l'AR bat RTE J-1 mais pas XGBoost.
- **Chiffres** : AR MAE 1 405, RMSE 1 853 ; RTE J-1 MAE 1 428 ; XGBoost (ancien, 19 variables) MAE 1 254.
- **Suite** : traduire cet AR en filtre de Kalman (entrée suivante), puis l'utiliser comme variable de XGBoost.

## 2026-12-02 : Kalman sur l'AR (`16_kalman_ar.py`)

- **Objectif** : écrire l'AR à 48 h comme un filtre de Kalman (forme d'état, mesures manquantes, 48 prédictions sans mise à jour), pour répondre à « filtrage optimal ».
- **Ce qui a été fait** : état ξ = (x(k), ..., x(k-p+1)), matrice compagnon, prédiction x̂(k|k-48) sans mise à jour, variance d'erreur propagée, gain en régime permanent par équation de Riccati, sensibilité au bruit de mesure R. Testé sur un AR simulé (R = 0 égal à la récurrence AR, écart de l'ordre de 1e-14), puis lancé par Yassine sur la vraie base.
- **Résultat** : Marche, sans gain de précision : le Kalman donne la même prévision que l'AR direct.
- **Chiffres** : MAE AR direct 1 405, Kalman R = 0 1 412, R = 0,05 γ0 1 417, R = 0,2 γ0 1 427 (R > 0 dégrade : la conso est mesurée, il n'y a pas de bruit de mesure). Écart-type d'erreur annoncé 1 984 MW pour 1 857 MW réels (calibré à 7 %). Rayon spectral 0,9997 (presque une racine unité).
- **Suite** : le Kalman sert à montrer le traitement en filtrage optimal et à donner une incertitude, pas à gagner en précision. Pour gagner, il faut une partie non linéaire : XGBoost.

## 2026-12-03 : éviter l'hypothèse de stationnarité, KalmanNet (idées, rien de codé)

- **Objectif** : voir comment le Kalman peut s'affranchir de la stationnarité de l'AR et si KalmanNet peut battre ou approcher XGBoost.
- **Ce qui a été fait** : discussion seulement. Constat : dans `16_kalman_ar.py`, F est fixe donc le modèle reste stationnaire. Deux options décrites : A, un niveau local lent μ(k+1) = μ(k) + w dans l'état (observation H = (1, 1, 0, ..., 0)) ; B, les coefficients de l'AR dans l'état (équivalent d'un RLS). KalmanNet n'a de sens que sur l'option A (état caché).
- **Résultat** : Ne marche pas (rien d'implémenté). Un modèle linéaire, KalmanNet compris, ne rattrape pas l'écart de 150 MW avec XGBoost (effets non linéaires comme la température selon l'heure).
- **Chiffres** : aucun.
- **Suite** : décision de s'arrêter à une seule étape, le XGBoost hybride. Option A reprise le 16/12 (voir plus bas), puis laissée de côté.

## 2026-12-07 : XGBoost hybride, première version (`15_xgb_ar.py`)

- **Objectif** : donner à XGBoost la prévision de l'AR (retards >= 48 h) comme variable supplémentaire et voir si l'erreur baisse.
- **Ce qui a été fait** : deux variantes. A : variables habituelles + ar_prevision, cible y. B : cible y - d, sans retards bruts, avec le reste prévu. Testé sur des données simulées, puis lancé par Yassine sur la vraie base (météo mesurée, 8 783 heures de 2024), avec l'ancien XGBoost à 17-19 variables comme référence.
- **Résultat** : Partiel. A fait nettement mieux que l'ancien XGBoost, B non. Mais l'annonce « -25 % » comparait à l'ancien XGBoost, pas à celui de l'équipe (corrigé le 14/12).
- **Chiffres** (biais = prévu - réel) : A MAE 937, RMSE 1 255, biais +194 ; B MAE 1 242 ; ancien XGBoost MAE 1 254, RMSE 1 695, biais +838 ; AR MAE 1 405 ; RTE J-1 MAE 1 428, RMSE 1 766, biais -1 146. Arrêt à 1 184 arbres.
- **Suite** : comparer au XGBoost à 29 variables de l'équipe (entrée du 14/12). Début du cours théorique par blocs avec QCM (ce que reçoit XGBoost, pourquoi XGBoost seul était biaisé de +838).

## 2026-12-12 : météo prévue TIGGE, part de yassine

- **Objectif** : télécharger ma part de la météo prévue la veille (ECMWF TIGGE) : runs du 01/02/2023 au 31/07/2023 et du 12/11/2024 au 31/12/2024.
- **Ce qui a été fait** : compte ECMWF, clé dans `~/.cdsapirc`, `.venv` (Python 3.9), `yassine_get_forecast.py` lancé le 12/12 vers 01 h 11, avec 2 requêtes envoyées l'une après l'autre (environ 30 h annoncées). Le 13/12, `git push` refusé (commits des autres à récupérer et `tigge_commun.py` modifié en local) : `git checkout -- code/donnees/meteo_prevue_tigge/tigge_commun.py`, `git pull --rebase`, `git push`.
- **Résultat** : Marche, après trois erreurs : 403 (licence TIGGE non acceptée, corrigé en acceptant les conditions sur la page du jeu de données), `TypeError` sur `str | None` (Python 3.9, corrigé en local avec `from __future__ import annotations` dans `tigge_commun.py`, non commité puis annulé), push rejeté (voir ci-dessus).
- **Chiffres** : `yassine_meteo_prevue_horaire.parquet`, 72 072 lignes (5 544 heures x 13), du 02/02/2023 au 01/01/2025. Poussé sur main (commit « Météo prévue TIGGE : part de yassine »). Les 5 parts de l'équipe sont sur GitHub le 14/12.
- **Suite** : Hugo assemble les parts ; mois encore absents des cinq fichiers au 14/12 : août 2022, janvier 2023, mai 2024.

## 2026-12-14 : XGBoost hybride sur les 29 variables de l'équipe (`xgb_hybride_ar.py`)

- **Objectif** : voir si la prévision de l'AR à retards >= 48 h améliore le XGBoost à 29 variables de l'équipe, en météo prévue sur 2024.
- **Ce qui a été fait** : script `xgb_hybride_ar.py` (racine du dépôt) qui importe `train_lightgbm` et `evaluer_meteo_prevue`, même protocole que `evaluer_meteo_prevue.py` : entraînement <= 2023 en météo mesurée, arrêt anticipé sur 2024 mesurée, notation sur 2024 en météo prévue Open-Meteo sur les mêmes heures que RTE. AR à retards 48..336 (289 coefficients), d(k) par régression sans retards (65 colonnes). Deux XGBoost, mêmes paramètres (3 000 arbres max, pas 0,03, profondeur 7). Mise en route sur le Mac de Yassine : script rangé au mauvais endroit (déplacé à la racine), `xgboost` absent du `.venv`, `libomp` manquante (Homebrew installé), `.env` absent (adresse de la base demandée à l'équipe, fichier créé, non commité).
- **Résultat** : Marche. L'hybride fait mieux que le XGBoost à 29 variables, surtout en hiver, moins bien en juin et juillet. Correction d'une annonce précédente : le gain réel est de 6,5 % de MAE, pas 25 %.
- **Chiffres** (8 286 heures communes, biais = prévu - réel) : XGBoost 29 variables MAE 809, RMSE 1 087, MAPE 1,62 %, biais -96 ; hybride MAE 756, RMSE 983, MAPE 1,54 %, biais -196 ; AR seul MAE 1 363, RMSE 1 757 ; RTE J-1 MAE 1 382, RMSE 1 703, biais -1 109. Gain : -6,5 % MAE et -9,6 % RMSE contre XGBoost, -45 % MAE contre RTE. Arrêt à 2 998 et 2 950 arbres (plafond 3 000). Part du gain de ar_prevision : 76,9 %. Météo prévue absente du 1er au 19 janvier (444 h). MAE par mois XGBoost / hybride : janvier 2 092 / 1 445, décembre 1 098 / 921, juin 481 / 594, juillet 445 / 534.
- **Suite** : tester d'autres plafonds d'arbres, comprendre la dégradation en été, TIGGE à l'entraînement quand Hugo aura assemblé les parts, test de significativité, test 2025 une seule fois à la fin.

## 2026-12-15 : slides de l'hybride et lecture des résultats

- **Objectif** : présenter l'hybride et comprendre les résultats.
- **Ce qui a été fait** : slide « XGBoost hybride » (3 colonnes : principe, tableau, gain par mois), puis version au même style que la slide CatBoost d'un camarade (tableau, gros chiffres, « À retenir »). Explication des métriques par blocs avec QCM (MAE, RMSE, biais, RMSE² = biais² + variance). Comparaison avec la slide CatBoost du camarade.
- **Résultat** : Partiel. Slides livrées ; seul le bloc 1 de l'explication des résultats est fait. Comparaison avec CatBoost non valable : sa slide porte sur 8 779 h avec la météo ECMWF et une correction du biais par mois et par heure, la mienne sur 8 286 h avec Open-Meteo.
- **Chiffres** : part du biais dans le RMSE² : XGBoost 0,8 %, hybride 4,0 %, RTE J-1 42,4 %. Slide du camarade (CatBoost corrigé) : MAE 0,83 GW, RMSE 1,08 GW, MAPE 1,66 %, contre RTE 1,43 GW, 1,77 GW, 2,86 %. La MAE de RTE passe de 1 382 (mes heures) à 1 430 MW (les siennes) : les 19 premiers jours de janvier que j'exclus sont difficiles.
- **Suite** : comparer sur exactement les mêmes heures (voir 31/12).

## 2026-12-16 : théorie de l'hybride, pistes, présentation et test de significativité

- **Objectif** : comprendre l'hybride, préparer l'oral, savoir si les 6,5 % sont significatifs.
- **Ce qui a été fait** : explication théorique (bloc 1 : le meilleur prédicteur est l'espérance conditionnelle, l'AR en est une approximation linéaire, XGBoost une approximation non linéaire) avec QCM ; texte d'oral de la slide et 12 questions possibles du prof avec réponses ; liste de 6 pistes (AR hors échantillon par blocs d'années, correction de biais par mois et heure, entraînement avec TIGGE, plusieurs variables AR, niveau local de Kalman, réglages XGBoost) ; début de l'option A (niveau local, bloc A1) puis abandon pour se concentrer sur la présentation du jour. Test proposé : Diebold-Mariano sur les différences d'erreur agrégées par jour, plus bootstrap par jours ; script testé sur données simulées.
- **Résultat** : Partiel. Le test de significativité n'a pas encore été lancé sur les vraies prédictions : le gain de 6,5 % reste observé, pas démontré. Le niveau local de Kalman (option A) n'est pas implémenté.
- **Chiffres** : aucun nouveau.
- **Suite** : lancer le test sur les prédictions réelles ; il est maintenant intégré au script du 31/12.

## 2026-12-18 : cadrage du projet pour le CV et le portefeuille quant

- **Objectif** : rendre POWER présentable comme un vrai projet (CV, portefeuille finance quant).
- **Ce qui a été fait** : fil proposé (approcher E[y(k) | information disponible] sous la contrainte J-1, valider rigoureusement, quantifier l'incertitude) en 6 piliers : protocole, diagnostics du signal (ADF, KPSS, Ljung-Box), comparaison de modèles (Diebold-Mariano, bootstrap), ML poussé (Optuna, AR hors échantillon, ablation), intervalles de prédiction, filtrage. Brouillon de puces de CV. Reprise de zéro par blocs avec QCM : bloc 1 « le problème vu comme un quant » (contrainte J-1, comparaison sur les mêmes heures, coût asymétrique du signe de l'erreur) ; plan prévu : blocs 2 à 6 (décomposition y = d + x, AR et contrainte 48 h, XGBoost et hybride, validation et incertitude, valeur économique avec les prix).
- **Résultat** : Partiel. Plan et bloc 1 faits ; les blocs 2 à 6 ne sont pas faits. Une confusion « CC » contre « CV » a été levée : il s'agit du CV.
- **Chiffres** : aucun.
- **Suite** : blocs 2 à 6 ; piliers 2 à 5 à réaliser sur la vraie base.

## 2026-12-31 : mise en conformité avec les consignes communes (`xgb_hybride_consignes.py`)

- **Objectif** : rendre la part XGBoost (hybride AR) au format commun de `journal/consignes_comparaison_equipe.md`, pour comparer et moyenner avec LightGBM et CatBoost.
- **Ce qui a été fait** : nouveau script à la racine du dépôt, qui importe la préparation de `train_lightgbm.py` (charger, avec_meteo_prevue(..., combler=True) avec meteo_tigge_comblee(), preparer : 33 variables). Ce qui change par rapport au 14/12 : 33 variables au lieu de 29 ; météo prévue TIGGE puis Open-Meteo puis mesurée pour l'entraînement seulement, au lieu d'Open-Meteo seule ; heures notées = TIGGE ou Open-Meteo, avec la prévision RTE, communes aux fichiers LightGBM et CatBoost ; erreur = réel - prévu (le signe du biais est inversé par rapport à mes anciens chiffres) ; d(k) et l'AR ajustés uniquement sur les années d'entraînement de chaque modèle ; arrêt anticipé sur 2024 (version officielle) et validation emboîtée 2022, 2023, 2024 (consignes § 6) ; XGBoost seul et hybride, 3 graines ; test de Diebold-Mariano et bootstrap par blocs de 168 h entre l'hybride et XGBoost seul, RTE, LightGBM. Écrit `resultats/comparaison/xgboost_predictions_2024.parquet` (colonnes heure_utc, reel_mw, prevu_mw, rte_j1_mw, source_meteo ; hybride par défaut, graine 42).
- **Résultat** : Partiel. Testé de bout en bout sur des données simulées seulement (format du fichier, 33 variables, nombre d'heures, absence de fuite par construction) ; pas encore lancé sur la vraie base.
- **Chiffres** : aucun (les chiffres des simulations n'ont pas de sens).
- **Suite** : `git pull`, lancer `python xgb_hybride_consignes.py`, vérifier environ 8 783 heures notées et les 3 sources de météo, régler la profondeur et min_child_weight par validation emboîtée (consignes § 6, options `--profondeur` et `--min-poids`), faire confirmer avec Amine lequel des deux XGBoost (seul ou hybride) entre dans la moyenne des trois modèles. Test 2025 une seule fois, à la fin.
