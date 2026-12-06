# Audit des données

Fichier brut : `data/raw/PS4_GamesSales.csv` (SHA-256 dans `data/raw/SHA256SUMS.txt`, lecture seule). Toutes les corrections sont appliquées en mémoire par `src/ps4ml.py` (fonction `clean`) et tracées ci-dessous. Les tableaux sont générés par `notebooks/projet_ml3.ipynb`.

Les contrôles de cette section sont structurels (schéma, manquants, doublons, encodage, cohérence interne) et ont été faits avant le découpage. Les chiffres des constats F2 à F7 qui portent sur des taux de succès ou des effectifs par modalité sont calculés sur le développement (659 jeux) après le découpage.

## 1. Fiabilité : tableau avant et après nettoyage

| index | Avant nettoyage | Après nettoyage |
|---|---|---|
| Lignes | 1034 | 824 |
| Colonnes | 10 | 12 |
| Year manquante | 209 | 0 |
| Publisher manquant | 209 | 0 |
| Game / Genre / Global manquants | 0 | 0 |
| Doublons sur Game | 3 | 0 |
| Valeurs avec espace insécable (Game, Publisher) | 11 | 0 |
| Modalités d'éditeur | 152 | 139 |
| Éditeur 'Unknown' | 12 | 12 |
| Genres distincts | 17 | 17 |
| Année min - max | 2013 - 2020 | 2013 - 2020 |
| Ventes négatives (toutes colonnes) | 0 | 0 |
| Lignes où /somme des régions - Global/ > 0,02 M | 0 | 0 |
| Lignes avec Global = 0 | 322 | 115 |

## 2. Journal des transformations (règle et nombre de lignes concernées)

| regle | description | lignes_ou_valeurs_concernees | lignes_avant | lignes_apres |
|---|---|---|---|---|
| R1 | Suppression des espaces insécables parasites (Game: 9, Publisher: 2 valeurs) | 11 | 1034 | 1034 |
| R2 | Suppression des lignes sans Year ou Publisher (entrées sans suivi de ventes) | 209 | 1034 | 825 |
| R3 | Suppression des doublons de Game (première occurrence conservée) | 1 | 825 | 824 |
| R4 | Harmonisation de 13 variantes d'éditeurs (152 -> 139 modalités) | 147 | 824 | 824 |

Le détail des 13 variantes d'éditeurs fusionnées par R4 est dans `src/ps4ml.py` (`PUBLISHER_MAP`). Les lignes exclues sont identifiables : toute ligne du fichier brut dont `game_id` (position dans le fichier brut, à partir de 0) est absent de `results/splits/split_indices.csv` a été supprimée par R2 ou R3.

## 3. Constats d'audit (risque, décision, conséquence)

| Constat | Risque observé (chiffres) | Décision | Conséquence |
|---|---|---|---|
| F1 Fuite de cible | Les 4 ventes régionales sont les composantes de Global (écart max 0.02 M) : les utiliser donnerait la réponse. | Exclues des variables explicatives (assertion dans le code). | Évite un score artificiel ; aucune information sur la répartition géographique n'est utilisée. |
| F2 Biais de sélection | 209 lignes sans année ni éditeur supprimées (R2) ; 98.6% d'entre elles ont des ventes nulles. | Suppression documentée ; population redéfinie : jeux avec année et éditeur renseignés. | La prévalence de succès est surestimée par rapport à tous les jeux PS4 ; le modèle ne s'applique pas aux jeux hors suivi VGChartz. |
| F3 Qualité des labels | Ventes estimées par VGChartz (non officielles), arrondies à 0,01 M ; 93 jeux du développement ont Global = 0 ; 41 jeux ont des ventes entre 0,4 et 0,6 M, autour du seuil. | Seuil de 0,5 M choisi bien au-dessus du bruit d'arrondi. | Erreurs quasi irréductibles pour les jeux proches du seuil ; une erreur de 0,1 M change la classe de ces jeux. |
| F4 Censure à droite (exposition) | Ventes cumulées à la date de collecte : taux de succès 34.0% pour 2013-2015 contre 26.7% pour 2018 et après (n=45). | Year conservée comme variable, avec interprétation prudente. | Year capte en partie la durée d'exposition et la couverture du suivi, pas un effet causal de l'année. |
| F5 Représentativité temporelle | Répartition par année très inégale : 2013: 16, 2014: 82, 2015: 137, 2016: 178, 2017: 201, 2018: 32, 2019: 8, 2020: 5. | Aucune pondération ; limite explicitée. | Prédictions peu fiables hors 2013-2017 ; un test temporel serait plus exigeant. |
| F6 Longue traîne des éditeurs | 125 éditeurs dans le développement, dont 63 avec un seul jeu. | Target encoding lissé avec validation croisée interne, dans le pipeline. | Peu fiable pour un éditeur inconnu ou à un seul jeu ; l'éditeur est un proxy de la puissance de marque. |
| F7 Dépendance entre lignes (franchises) | 216 jeux du développement partagent une franchise (deux premiers mots du titre) avec un autre jeu. | Découpage aléatoire par jeu (cas d'usage : nouveau jeu d'une franchise connue) + sensibilité par groupes (section 8). | Le score peut être légèrement optimiste si la franchise est apprise de ses autres épisodes. |
| F8 Encodage et espaces parasites | Fichier en Mac Roman ; 9 noms de jeux et 2 noms d'éditeurs avec une espace insécable finale. | Lecture en mac_roman et règle R1. | Évite de fausses modalités d'éditeur et des caractères corrompus (Sébastien Loeb). |
| F9 Doublons de nom | 3 noms dupliqués dans le fichier brut ; 1 subsiste après R2 (Biomutant, années 2018 et 2019). | Première occurrence conservée (R3). | Un même jeu ne peut plus se trouver à la fois dans l'apprentissage et dans le test. |

## 4. Cible et déséquilibre

Cible : `Success = 1` si `Global >= 0.5` million d'unités (seuil fixé a priori). Prévalence : 26.7% dans le développement (659 jeux), 26.7% dans le test (165 jeux), obtenue par séparation stratifiée.

## 5. Splits figés

`results/splits/split_indices.csv` : pour chacun des 824 jeux conservés, `game_id`, l'ensemble (`dev` ou `test`) et, pour le développement, le numéro du pli de validation croisée (0 à 4). Séparation : `train_test_split(test_size=0.2, stratify=Success, random_state=42)` ; plis : `StratifiedKFold(5, shuffle=True, random_state=42)`.
