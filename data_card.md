# Data card : PS4 Games Sales

## Identification de la source

| Champ | Valeur |
|---|---|
| Jeu de données | « Video Games Sales Dataset » (Kaggle) |
| URL exacte | https://www.kaggle.com/datasets/sidtwr/videogames-sales-dataset |
| Auteur ou organisme | Utilisateur Kaggle `sidtwr` (nom complet non affiché dans la page lue) |
| Fichier utilisé | `PS4_GamesSales.csv` |
| Source originale | Site VGChartz (vgchartz.com), collecte par scraping selon la description de la page Kaggle |
| Version ou révision | **À compléter par l'équipe** : numéro de version affiché sur la page Kaggle |
| Date de récupération | **À compléter par l'équipe** : date de téléchargement du fichier |
| Licence | **À compléter par l'équipe** : champ « License » de l'onglet Metadata de la page Kaggle (non lisible automatiquement : la page est dynamique) |
| Empreinte SHA-256 du fichier | `6763ecaae915764d3db490c0328e58dc672445c7564d9ef1e910ff640ec8e625` |

Remarques de provenance :

- Le titre, l'URL et la description de la page ont été vérifiés. Le rattachement du fichier `PS4_GamesSales.csv` à ce jeu de données repose sur des ressources tierces qui le citent comme venant de Kaggle (par exemple un tutoriel Towards Data Science sur les « PS4 Games Sales ») : **à confirmer sur la page Kaggle** en vérifiant la liste des fichiers.
- Les chiffres de ventes sont des **estimations de VGChartz**, pas des ventes officielles des éditeurs.
- Si la licence n'autorise pas la redistribution, supprimer `data/raw/` du dépôt et suivre la procédure d'accès ci-dessous.

## Procédure d'accès et de reconstruction

1. Télécharger le jeu de données depuis l'URL ci-dessus (compte Kaggle gratuit).
2. Extraire `PS4_GamesSales.csv` et le placer dans `data/raw/`.
3. Vérifier l'empreinte : `sha256sum data/raw/PS4_GamesSales.csv` doit donner la valeur ci-dessus (le notebook le vérifie et s'arrête sinon).
4. Lancer le notebook (voir `README.md`). Aucun jeton d'accès n'est utilisé ni stocké.

## Contenu

- **Ligne d'observation** : un jeu PS4 (un titre, une année de sortie). 1 034 lignes et 9 colonnes dans le fichier brut ; 824 jeux après nettoyage.
- **Population représentée** : jeux PS4 suivis par VGChartz avec une année et un éditeur renseignés ; années 2013 à 2020, dont l'essentiel de 2014 à 2017 (voir constat F5 de l'audit).
- **Encodage** : Mac Roman (et non UTF-8 ni Latin-1), à lire avec `encoding="mac_roman"`.
- **Unité des ventes** : millions d'exemplaires, hypothèse fondée sur les ordres de grandeur du fichier (aucune métadonnée d'unité dans le CSV). Les ventes sont arrondies à 0,01.
- **Cible construite** : `Success = 1` si `Global >= 0,5` million.
- **Moment de prédiction** : à l'annonce du jeu (genre, éditeur, année, titre connus). Les ventes par région ne sont pas disponibles à ce moment et sont exclues (elles composent la cible).

## Biais et limites connus

Voir `data/audit.md` (constats F1 à F9) : biais de sélection par suppression des lignes sans suivi, ventes estimées, censure à droite (ventes cumulées à la date de collecte), couverture temporelle inégale, longue traîne des éditeurs.
