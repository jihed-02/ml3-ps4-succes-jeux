# Décision d'enrichissement

## Pistes et décisions

| Piste | Type | Décision |
|---|---|---|
| E1 Harmonisation des éditeurs (13 variantes) | amélioration de la qualité | écartée (gain non retenu par la règle) |
| E2 Variables du titre (7) | création de variables | **retenue** |
| E3 Agrégats de catalogue (3) | création de variables | écartée (gain non retenu par la règle) |
| E4 Jointure avec les notes Metacritic (même auteur Kaggle, fichier `Video_Games_Sales_as_at_22_Dec_2016.csv`) | source externe | écartée |
| E5 Intérêt Google Trends avant la sortie | source externe | écartée |

Pourquoi E4 et E5 sont écartées : E4 couvre seulement les jeux jusqu'à 2016 alors que le développement contient des jeux de 2017 à 2020, se joint sur le nom du jeu (homonymes, graphies différentes, taux de correspondance incertain qui réduirait l'échantillon) et apporte une note de presse qui n'existe pas encore au moment de la prédiction retenue (l'annonce du jeu). E5 demande une API en ligne, difficilement reproductible, et des requêtes sur des titres ambigus. Ces pistes sont des perspectives.

## Règle de décision (fixée avant l'expérience)

Un bloc de variables est retenu si, avec le même modèle de référence (Random Forest, réglages par défaut), les mêmes 5 plis et les mêmes observations, le gain moyen d'average precision est d'au moins +0,01 et positif dans au moins 3 plis sur 5. La régression logistique sert de contrôle non décisionnel.

## Résultats de la comparaison (développement, mêmes plis)

| etape | RF_AP | RF_dAP | RF_plis_positifs | LR_AP | LR_dAP | nb_colonnes | temps_fit_s | decision |
|---|---|---|---|---|---|---|---|---|
| A0 initial (Publisher brut, Genre, Year) | 0.632 |  | - | 0.681 |  | 19 | 0.367 | référence |
| + E1 harmonisation des éditeurs | 0.619 | -0.014 | 3/5 | 0.694 | 0.012 | 19 | 0.335 | écarté |
| + E2 variables du titre | 0.695 | 0.063 | 4/5 | 0.696 | 0.014 | 26 | 0.353 | RETENU |
| + E3 agrégats de catalogue | 0.684 | -0.012 | 2/5 | 0.714 | 0.018 | 29 | 0.344 | écarté |

`RF_dAP` : gain par rapport à l'étape retenue juste avant. Nombre de lignes : 824 avant et après chaque étape (aucune jointure, donc aucun effet de réduction d'échantillon).

## Journal d'enrichissement (preuves de provenance)

| Variable ajoutée | Colonnes | Source ou formule | Date / version | Clé de jointure | Contrôles | Taux de correspondance | Disponibilité à la prédiction | Décision (règle fixée a priori) |
|---|---|---|---|---|---|---|---|---|
| E1 Harmonisation des éditeurs | Publisher | dictionnaire de 13 variantes (src/ps4ml.py, PUBLISHER_MAP) | 2026-12 / v1 | Publisher (texte exact) | 824 lignes avant et après ; 147 lignes modifiées ; 152 -> 139 modalités | 147/824 lignes concernées | Oui : connu à l'annonce | écarté |
| E2 Variables du titre (7) | name_len, n_words, has_digit, has_roman, has_subtitle, has_edition_kw, is_sequel_like | fonctions du seul titre (add_name_features) | 2026-12 / v1 | aucune (ligne par ligne) | 824 lignes avant et après ; aucune valeur manquante créée | 824/824 | Oui : le titre est connu à l'annonce | RETENU |
| E3 Agrégats de catalogue (3) | publisher_n_games, publisher_log_n, franchise_size | comptages appris sur l'apprentissage de chaque pli (CatalogueFeatures) | 2026-12 / v1 | Publisher, deux premiers mots du titre | 824 lignes avant et après ; valeur +1 pour le jeu à prédire (cohérence avec l'apprentissage) | toujours définies (0 + 1 si inconnu) | Oui : catalogue connu avant la sortie ; jamais calculé avec les plis de validation ni le test | écarté |
