# Météo prévue la veille (ECMWF, TIGGE) : téléchargement à 5

Pour noter le modèle de façon honnête sur la validation 2022-2024, on utilise la météo
**prévue la veille** par l'ECMWF, et non la météo mesurée. Le serveur n'accepte qu'une
requête à la fois par compte, avec 7 à 24 h d'attente chacune : on se partage donc les
mois, un compte ECMWF par personne.

| Personne | Script | Runs à télécharger | Requêtes |
|---|---|---|---|
| Hugo | `hugo_get_forecast.py` | févr. → juil. 2022 | 1 (+ février déjà en file) |
| Momo | `momo_get_forecast.py` | sept. → déc. 2022, 1er → 11 nov. 2024 | 2 |
| Yassine | `yassine_get_forecast.py` | févr. → juil. 2023, 12 nov. → déc. 2024 | 2 |
| Maxou | `maxou_get_forecast.py` | août → déc. 2023, janv. → avr. 2024 | 2 |
| Amine | `amine_get_forecast.py` | juin → oct. 2024 | 1 |

Déjà reçus par Hugo : 31/12/2021, janv. 2022, juin 2022, août 2022, janv. 2023, mai 2024.

## 1. Une seule fois : compte ECMWF et clé

1. Créer un compte : https://www.ecmwf.int/user/login puis « Register new user ».
2. Aller sur https://ecds.ecmwf.int/datasets/tigge-forecasts?tab=download, se connecter,
   descendre en bas du formulaire et cliquer sur **« Accept terms »** (licence TIGGE).
   Sans ça, le script est refusé (erreur 403 « required licences not accepted »).
3. Copier son **API token** : https://ecds.ecmwf.int/profile
4. Créer le fichier de clé (remplacer `TON_TOKEN`, ne jamais le mettre sur GitHub) :
   - Mac / Linux :
     ```
     printf 'url: https://ecds.ecmwf.int/api\nkey: TON_TOKEN\n' > ~/.cdsapirc
     ```
   - Windows (PowerShell) :
     ```
     "url: https://ecds.ecmwf.int/api`nkey: TON_TOKEN" | Out-File -Encoding ascii $HOME\.cdsapirc
     ```

## 2. Une seule fois : environnement Python

Depuis le dossier du dépôt :
```
git pull
python3 -m venv .venv
source .venv/bin/activate          # Windows : .venv\Scripts\activate
pip install pandas pyarrow numpy ecmwf-datastores-client cfgrib eccodes xarray
```
(Si le `.venv` existe déjà : seulement `source .venv/bin/activate` puis la ligne `pip install`.)

## 3. Lancer son script

Depuis le dossier du dépôt, `.venv` activé (exemple pour Momo) :
- Mac (empêche la mise en veille) :
  ```
  caffeinate -dis python code/donnees/meteo_prevue_tigge/momo_get_forecast.py
  ```
- Linux / Windows : laisser l'ordinateur branché et sans veille, puis
  ```
  python code/donnees/meteo_prevue_tigge/momo_get_forecast.py
  ```

Le script écrit l'heure et ce qu'il fait : requête envoyée, en attente, téléchargée, mois
extraits, et toutes les 10 min une ligne « Avancement ». Il peut rester des heures sur
`accepted` : c'est la file d'attente du serveur, c'est normal.
Les messages « Recovering from connection error » sont des coupures réseau : il réessaie seul.

**Si l'ordinateur s'éteint ou si le Terminal se ferme : relancer exactement la même commande.**
La requête déjà envoyée au serveur est reprise (on ne refait pas la file), les mois déjà
reçus ne sont pas retéléchargés.

À la fin, le script passe les données à l'heure (profils du jour, soleil), les nettoie et écrit
`donnees/meteo_prevue_tigge/<prenom>_meteo_prevue_horaire.parquet` et `etat_<prenom>.txt`.

## 4. Pousser sa part

```
git add donnees/meteo_prevue_tigge
git commit -m "Météo prévue TIGGE : part de momo"
git pull --rebase
git push
```

## 5. Hugo : assembler 2022-2024

Quand les 5 parts sont poussées :
```
git pull
python code/donnees/meteo_prevue_tigge/hugo_get_forecast.py --fusion
```
Résultat : `donnees/base/meteo_prevue_tigge_horaire.parquet` (12 régions + `FR`, mêmes colonnes
que `meteo_observee_horaire.parquet`), `meteo_prevue_tigge_fr_horaire.csv` et `etat_meteo_tigge.txt`.

## Ce que contient le dossier `donnees/meteo_prevue_tigge/`

- `points/` : valeurs brutes aux 12 stations, un fichier par mois de runs (petits fichiers).
- `profils_stations.parquet` : forme moyenne d'une journée par station, mois et heure, calculée
  sur la météo **mesurée 2012-2021** (années d'entraînement). Sert à passer de 6 h à 1 h.
- `<prenom>_meteo_prevue_horaire.parquet` : la part propre de chacun, heure par heure.

Source : ECMWF, archive TIGGE (licence CC BY-NC 4.0), à citer dans le rapport.
