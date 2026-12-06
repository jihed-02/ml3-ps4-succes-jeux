# Dictionnaire des variables

## Colonnes du fichier brut

| Colonne | Type | Unité / valeurs | Description | Rôle dans le projet | Disponible à la prédiction |
|---|---|---|---|---|---|
| `Game` | texte | titre | Nom du jeu | Variable (via variables du titre et franchise) | Oui |
| `Year` | décimal puis entier | 2013 à 2020 | Année de sortie | Variable | Oui |
| `Genre` | catégorie | 17 modalités | Genre du jeu | Variable (one-hot) | Oui |
| `Publisher` | catégorie | 152 modalités brutes | Éditeur | Variable (target encoding, nom brut `Publisher_raw` retenu) | Oui |
| `North America` | décimal | millions d'exemplaires | Ventes Amérique du Nord | **Exclue** (composante de la cible) | Non |
| `Europe` | décimal | millions d'exemplaires | Ventes Europe | **Exclue** | Non |
| `Japan` | décimal | millions d'exemplaires | Ventes Japon | **Exclue** | Non |
| `Rest of World` | décimal | millions d'exemplaires | Ventes reste du monde | **Exclue** | Non |
| `Global` | décimal | millions d'exemplaires | Ventes mondiales cumulées (somme des quatre régions à 0,02 près) | Sert uniquement à construire la cible | Non |

## Colonnes ajoutées

| Colonne | Définition | Utilisée par le modèle final |
|---|---|---|
| `game_id` | Position de la ligne dans le fichier brut (à partir de 0) | Non (identifiant, traçabilité) |
| `Publisher_raw` | Éditeur après suppression des espaces insécables | Oui |
| `Publisher` | Éditeur après harmonisation de 13 variantes (E1) | Non (E1 écartée) |
| `Success` | 1 si `Global >= 0,5` | Cible |
| `name_len` | Nombre de caractères du titre | Oui |
| `n_words` | Nombre de mots du titre | Oui |
| `has_digit` | 1 si le titre contient un chiffre | Oui |
| `has_roman` | 1 si le titre contient un chiffre romain (II à X) | Oui |
| `has_subtitle` | 1 si le titre contient `:` ou un tiret | Oui |
| `has_edition_kw` | 1 si le titre contient un mot-clé d'édition (remaster, collection, definitive...) | Oui |
| `is_sequel_like` | 1 si `has_digit` ou `has_roman` | Oui |
| `publisher_n_games`, `publisher_log_n`, `franchise_size` | Agrégats de catalogue appris dans chaque pli (E3) | Non (E3 écartée) |
