# Oral du comité de pilotage (9 décembre), 7 minutes

À dire à voix haute, environ 130 mots par minute. Les passages entre crochets sont des gestes, pas du texte à dire.

---

## Diapo 1 : le projet, l'équipe, les livrables (1 minute)

Bonjour. Le projet POWER, c'est prévoir la veille la consommation électrique de la France, heure par heure, et faire mieux que la prévision officielle de RTE.

Nous sommes cinq. Je suis chef de projet et je m'occupe de LightGBM. Hugo travaille aussi sur LightGBM et sur la météo, mesurée et prévue. Amine fait XGBoost et le tableau de bord. Maxime a construit la base de données, fait CatBoost et l'incertitude. Yassine fait XGBoost et les séries temporelles, pour le modèle hybride.

[montrer les cartes] Nous avons six livrables. La base de données est terminée : consommation, météo et calendrier de 2012 à 2025. La météo prévue la veille est prête pour 2024 ; le reste, de 2022 à 2024, est en cours. Les trois modèles sont en réglage. L'hybride et l'incertitude sont en cours. Le tableau de bord existe en version simplifiée. Enfin, le document de suivi est tenu au fil du projet.

---

## Diapo 2 : le planning (3 minutes)

[montrer une ligne en bleu gras] Pour lire le planning : chaque ligne en bleu, c'est une phase du planning de base, et sa fine barre grise montre les dates prévues au départ. En dessous, les tâches réelles, mises à jour depuis le planning du 1er décembre : en vert ce qui est fini, en bleu ce qui est en cours, en gris ce qui est à venir.

[montrer la colonne « décalage de fin »] Le décalage de fin, c'est la date de fin réelle de la phase moins la date prévue au départ.

La phase **données** a 49 jours de retard. La raison : la météo prévue d'ECMWF. Le serveur ne traite qu'une demande à la fois par compte, et chaque demande attend entre 7 et 24 heures. [montrer la colonne de droite] Notre solution : on s'est partagé le téléchargement à cinq, un compte chacun. Hugo et moi avons déjà reçu nos parts. Et nous avons un plan B : la météo prévue d'Open-Meteo, déjà prête pour 2024, qui nous sert à valider dès maintenant.

La phase **modèles** est à l'heure : fin prévue le 14 décembre, contre le 15 au départ. Les variables, la sélection, la variable « pont » et la distribution des erreurs sont terminées. Le réglage, l'incertitude et l'hybride se finissent cette semaine.

La phase **optimisation et test 2025** a 4 jours de retard. Elle dépend de l'archive ECMWF. Le test final sur 2025 aura lieu du 5 au 8 janvier, et on ne le fera qu'une seule fois, comme le veut la règle.

Le **tableau de bord** est en avance de 4 jours. Le **rapport** commence fin décembre, pour la soutenance du 20 janvier.

[montrer la ligne « Total »] **Côté heures** : nous avions prévu 650 heures, nous en sommes à 770, soit 120 heures de plus. Tout vient des données : le nettoyage et la météo prévue ont pris plus de temps que prévu. Cela fait 24 heures de plus par membre. Les phases qui n'ont pas commencé gardent leur budget de départ.

Malgré ces deux retards, **la soutenance du 20 janvier est tenue.**

---

## Diapo 3 : les indicateurs (3 minutes)

Les chiffres viennent de la validation sur 2024, avec la **météo prévue la veille**. C'est important, parce que c'est la même information que celle qu'a RTE quand il fait sa prévision : la comparaison est donc équitable.

[montrer 744 MW] En moyenne, LightGBM se trompe de **744 mégawatts par heure**. RTE se trompe de 1 382. Cela fait **46 % d'erreur en moins**.

[montrer 4,7 GW] Mais une moyenne ne suffit pas : ce qui coûte cher au réseau, ce sont les grosses erreurs. Notre plus grosse erreur de l'année est de 4,7 gigawatts, contre 8,2 pour RTE.

[montrer 426 h] Sur l'année, nous avons 426 heures avec plus de 2 gigawatts d'erreur, soit 5 % des heures. RTE en a près de 2 000, soit un quart des heures.

[montrer les barres] Notre avance se retrouve à chaque saison. L'hiver reste la saison la plus difficile, avec 958 mégawatts contre 1 632 pour RTE, à cause des pics de froid. C'est là-dessus que nous travaillons en ce moment.

[montrer la ligne du bas] Pour le suivi du projet : 18,5 % d'heures en plus que prévu, deux phases en retard, données et optimisation, et 2 parts ECMWF sur 5 reçues. Le travail est tracé dans le dépôt avec 33 commits et 90 entrées de journal de bord.

En résumé : un modèle déjà nettement meilleur que RTE, un retard sur les données qui est identifié et compensé, et une soutenance du 20 janvier qui reste tenue. Merci, nous prenons vos questions.

---

## Questions probables du jury

**Pourquoi 49 jours de retard sur les données sans décaler la fin ?**
Le retard porte sur la météo ECMWF. Elle ne bloque pas le reste : on valide déjà avec Open-Meteo pour 2024. Les modèles ont avancé en parallèle.

**Et si ECMWF n'arrive pas à temps ?**
Plan B : Open-Meteo, déjà dans la base pour 2024. Le test 2025 se fait du 5 au 8 janvier, ce qui laisse plus de 10 jours de marge avant la soutenance.

**La comparaison à RTE est-elle juste ?**
Oui pour ces chiffres, qui sont calculés avec la météo prévue la veille, comme RTE. La prévision de RTE n'est jamais utilisée comme variable d'entrée : elle sert seulement à comparer. Et rien de ce qu'on utilise n'est connu moins de 48 heures avant.

**Pourquoi 2025 n'est-il pas encore testé ?**
2025 est l'année de test. On ne la regarde qu'une seule fois, à la fin, sinon on choisirait le modèle sur le test.

**D'où viennent les 120 heures en plus ?**
Du nettoyage des données et de la météo prévue : téléchargement, file d'attente, passage de 6 h à 1 h. Ça fait 24 heures de plus par membre.

**Quel est le point faible du modèle ?**
Les pics de froid en hiver et les jours particuliers (Noël, les ponts). Les ponts sont réglés depuis cette semaine : l'erreur sur ces jours est divisée par 2,5 à 4. Pour les pics de froid, une piste est en test.
