# XGBoost — prévision horaire nationale à J-1

## Lancement

Depuis la racine du dépôt POWER, après avoir récupéré les données et le code commun :

```bash
python -m pip install -r code/requirements.txt xgboost==3.4.1 optuna
python code/modeles/xgboost_final.py
```

Campagne exécutée avec XGBoost 3.4.1 ; vérifier la compatibilité des dépendances du dépôt. Dépendances utilisées : numpy, pandas, pyarrow, matplotlib, scipy, xgboost, optuna, python-dotenv, sqlalchemy, le pilote PostgreSQL et lightgbm (import du module partagé). Le fichier .env reste local. La requête nationale est bornée avant 2025.

Pour travailler depuis un export en lecture seule de Neon et les cinq fichiers TIGGE, utiliser `--cache <dossier>`. Ce dossier contient `donnees_neon/base_fr_2012_2024.parquet`, `donnees_neon/open_meteo_fr_2024.parquet` et les cinq fichiers d'équipe dans `donnees_meteo/`. L'option `--anciens-essais <dossier>` permet de reprendre des résultats Optuna antérieurs **uniquement après vérification des données et du protocole** (fichier params_retenus.json). Le lancement par défaut refait les 30 configurations et les confirmations.

## Méthode

- 33 variables provenant de train_lightgbm.py, avec météo TIGGE prioritaire et Open-Meteo en 2024. Météo mesurée uniquement pour l'entraînement lorsqu'aucune prévision n'existe.
- Validation emboîtée 2022–2024 : années antérieures, arrêt anticipé sur A-1, réentraînement et notation sur A. Purge de 48 h aux frontières (choix conservateur du précédent protocole XGBoost). Objectif quadratique, arrêt anticipé sur MAE (patience 100, plafond 8000 arbres).
- Optuna 30 configurations et confirmation des trois meilleures sur trois graines. Déploiement graine 42.
- Pondération : beta 0, 0.1, 0.3, 0.5, 1, 2, 3, 5, 10 sans plancher ; puis planchers 0.01, 0.05, 0.1, 0.25, 0.5 sur les deux meilleurs beta hors zéro et beta 5, 10. Normalisation à poids moyen 1.
- Pearson descriptif aux retards 48, 72 et 168 h ; OLS linéaire et quadratique sur ces trois retards fixés, avec résidus historiques issus de prévisions hors échantillon de 2016 à 2023. Pas de test de stationnarité. À partir de 2022, les résidus correspondant à une météo mesurée ne sont pas utilisés, même comme retards. Pas de suppression d'heure si correction indisponible.
- Sélection : MAE moyenne des trois années, gain au moins deux années, RMSE et erreur maximale moyennes au plus 5 % plus grandes que le modèle optimisé. Ce seuil est une convention de cette étude, pas une consigne d'équipe.
- Export final 2024 avec arrêt anticipé sur 2024 pour le modèle retenu, distinct du score 2024 emboîté. L'année 2025 reste réservée au test final.

## Sorties

Les JSON détaillés et les fichiers intermédiaires sont produits localement lors de la campagne ; ils ne sont pas publiés dans le dépôt. Le parquet de comparaison 2024, le journal et les rapports sont fournis.

Le script ajoute les essais et décisions au journal `journal/amine.md` et écrit :
- `resultats/xgboost/resultats.json` : scores annuels, métriques 2024, paramètres, Pearson et choix final.
- `resultats/xgboost/ponderation.json` : scores des poids testés, checkpoint après chaque configuration.
- `resultats/xgboost/shap.pdf` : importance des dix premières variables.
- `resultats/comparaison/xgboost_predictions_2024.parquet` : les cinq colonnes demandées, toutes les heures prévisibles.

Les scores restent des résultats de développement. La provenance temporelle TIGGE et l'hypothèse de disponibilité des résidus (émission J-1 à 12 h UTC, publication +2 h) doivent être vérifiées avant de revendiquer une performance opérationnelle. La comparaison collective doit intersecter les timestamps des trois parquets. Ne pas utiliser 2025 pour régler le modèle.

## Rapports

- `rapport/rapport_xgboost_3pages.pdf` : synthèse expérimentale actualisée.
- `rapport/rapport_gradient_boosting.pdf` : présentation théorique du gradient boosting et de XGBoost.
- Les deux fichiers LaTeX et la figure SHAP sont fournis dans le dossier `rapport/`.

Pour reconstruire la figure de comparaison des prévisions, exécuter `python rapport/tracer_previsions.py` depuis la racine du dépôt. Le script utilise le parquet 2024 publié.

Pour compiler les rapports, depuis ce dossier :

```bash
pdflatex rapport_xgboost_3pages.tex
pdflatex rapport_gradient_boosting.tex
```
