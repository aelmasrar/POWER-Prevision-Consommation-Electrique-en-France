# Dashboard POWER

Application web statique : une carte de France plein écran (12 régions, du vert au rouge),
des graphiques en verre qui défilent par-dessus, zoom sur une région au clic, journée type animée.

```
dashboard/
  public/              le site (ce que Firebase met en ligne)
    index.html, style.css, app.js
    lib/d3-7.8.5.min.js
    data/meta.json     régions, contours, normales 2013-2021, calendrier
    data/series.txt    conso réelle et prévisions heure par heure (gzip + base64)
  firebase.json        configuration Firebase Hosting
```

## Mettre à jour les données

Après les modèles (`code/modeles/regional_*.py`) :

```
python code/dashboard/construire_dashboard.py
```

## Lancer en local (localhost)

La page lit ses données avec `fetch` : il faut un petit serveur, un double-clic sur
`index.html` ne suffit pas.

```
python3 -m http.server 8080 -d dashboard/public
```

puis ouvrir http://localhost:8080 (Ctrl+C pour arrêter).

## Mettre en ligne avec Firebase Hosting

Une seule fois :

```
npm install -g firebase-tools
firebase login
```

Puis, depuis le dossier `dashboard/` :

```
firebase use --add            # choisir le projet Firebase du groupe (créé sur console.firebase.google.com)
firebase emulators:start --only hosting   # aperçu local façon Firebase, http://localhost:5000
firebase deploy --only hosting
```

L'adresse publique s'affiche à la fin (`https://<projet>.web.app`).

## Ce que montre la page

- Couleur de la carte : écart à la normale 2013-2021 (mêmes mois, heures, types de jour),
  conso par habitant, ou erreur (MAPE) du modèle choisi. Vert = faible, jaune = moyen,
  rouge = fort ; l'échelle va de la valeur la plus basse à la plus haute affichée
  (écart à la normale : jaune = normal).
- Réglages : modèle (LightGBM, XGBoost, CatBoost), période (toute prête, dates, ou glisser sur
  la frise du dernier graphique), jours ouvrés ou non, heure de la journée type (bouton lecture).
- Clic sur une région : zoom, chiffres et graphiques de la région. Échap ou ← : retour France.
- Graphiques (flèches, glisser ou flèches du clavier) : réel et prévu, erreur selon l'heure,
  métriques des 3 modèles, national contre régional, classement des régions, erreur par région
  et par modèle, frise 2022-2024.

Données : validation 2022-2024, modèles entraînés sur 2013-2021 en météo mesurée, notés en météo
prévue la veille (ECMWF, TIGGE). Contours : data.gouv.fr (IGN Admin Express).
