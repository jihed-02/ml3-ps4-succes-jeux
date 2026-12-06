# Mini-projet final ML3 : prédire le succès commercial d'un jeu PS4

IA Institut, ML3 (Kheireddin Kadri). Du dataset audité au modèle expliqué.

Auteurs : Jihed et [nom du binôme à compléter].

## Question

À l'annonce d'un jeu PS4 (genre, éditeur, année, titre), dépassera-t-il **500 000 exemplaires** de ventes mondiales cumulées ? Décision éclairée : budget marketing et volume de tirage initial. Métrique principale : average precision (classe positive minoritaire, environ 27 %).

## Résultats principaux

| | Baseline (Dummy) | Gradient Boosting réglé |
|---|---|---|
| Average precision (test) | 0,267 | **0,726** (IC 95 % [0,605 ; 0,846]) |
| AUC (test) | 0,500 | **0,882** [0,825 ; 0,931] |
| F1 classe succès (test, seuil 0,40) | 0,000 | 0,690 |
| Macro-F1 (test) | 0,423 | 0,792 |

Le test (165 jeux) n'a servi qu'à l'évaluation finale. Le signal vient surtout de l'éditeur (SHAP) ; les variables du titre apportent +0,06 d'average precision ; l'harmonisation des éditeurs et les agrégats de catalogue n'apportent rien et sont écartés. Détails et limites dans le rapport `report/rapport_ML3.pdf`.

## Structure du dépôt

```
README.md, requirements.txt
src/ps4ml.py                    fonctions : nettoyage, variables, transformateur de catalogue, pipelines
notebooks/projet_ml3.ipynb      exécution de bout en bout (graine 42, chemins relatifs)
data/raw/                       fichier brut en lecture seule + SHA256SUMS.txt
data/processed/ps4_clean.csv    données nettoyées + cible + variables du titre
data/data_card.md               source, licence, version, procédure d'accès
data/data_dictionary.md         dictionnaire des variables
data/audit.md                   audit chiffré avant/après, journal, 9 constats
data/transformations_log.csv    règles de nettoyage et lignes concernées
data/enrichment_decision.md     pistes, règle de décision, comparaison, journal d'enrichissement
data/enrichment_log.csv, audit_findings.csv
results/results.csv             résultats consolidés (validation, réglage, test)
results/search/                 une ligne par configuration testée (paramètres, score, écart-type, temps)
results/splits/split_indices.csv  identifiants des jeux, ensemble et pli
results/figures/                figures du rapport
results/pipeline_final.joblib   pipeline gelé ; results/config_final.json (seuil, paramètres)
results/*.csv, summary.json     autres tableaux (comparaison, réglage, SHAP, test, erreurs)
report/rapport_ML3.pdf          rapport (6 à 8 pages hors annexes) ; report/build_report.py le reconstruit
```

## Installation et exécution

Python 3.12 ; versions testées dans `requirements.txt`.

```
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cd notebooks
jupyter nbconvert --to notebook --execute --inplace projet_ml3.ipynb   # environ 3 minutes
cd .. && python report/build_report.py                                  # reconstruit le rapport PDF
```

Ordre : (1) accès aux données (voir `data/data_card.md`), (2) notebook, (3) rapport. Le notebook vérifie l'empreinte du fichier brut, régénère tous les fichiers de `results/` et `data/` (sauf les documents rédigés à la main : `data_card.md`, `data_dictionary.md`, `audit.md`, `enrichment_decision.md`). Les graines sont fixées (42) ; une relance depuis une copie propre a redonné exactement les mêmes métriques, seuil, hyperparamètres et variables dominantes.

Recharger le modèle : depuis la racine du dépôt, `joblib.load("results/pipeline_final.joblib")` après `from src import ps4ml` (le pipeline contient une classe de `src/`). Il attend un DataFrame avec les colonnes listées dans `results/config_final.json` (`features`).

## Respect de l'énoncé : liste de vérification

- Cible et moment de prédiction définis (notebook, section d'introduction).
- Sources et versions : `data/data_card.md` (version, date de récupération et licence à compléter par l'équipe).
- Audit chiffré avant/après, 9 constats, décision d'enrichissement justifiée : `data/audit.md`, `data/enrichment_decision.md`.
- Test réservé (20 %), prétraitement et encodage dans le `Pipeline` à chaque pli.
- Baseline `DummyClassifier` et familles : linéaire, à distance (k-NN), arbres (arbre, Random Forest), boosting.
- Réglage de 4 modèles (`RandomizedSearchCV`, 20 configurations, 5 plis), résultats conservés.
- SHAP : global (|SHAP| moyen, beeswarm, dépendance), 3 cas locaux, reconstruction numérique, robustesse (deux moitiés et permutation).
- Code relancé depuis une copie propre : mêmes résultats.
- À faire par l'équipe : compléter version, date et licence, les noms et contributions ci-dessous, relire le code et le rapport avant dépôt.

## Déclaration d'usage d'assistants IA

Outil : Claude (Anthropic), via claude.ai. Usages : cadrage du protocole, écriture du code Python (module `src/ps4ml.py`, notebook), exécution des expériences, rédaction du notebook, des documents de données, du rapport et de ce README. Ressources reprises : documentation scikit-learn (grille de recherche, pièges courants) et SHAP (voir les références du rapport). Aucun notebook public n'a été repris. Chaque membre doit pouvoir expliquer le code, les choix de validation et une prédiction SHAP : la vérification du travail relève de l'équipe.

## Contributions du binôme

À compléter : [membre 1 : tâches] ; [membre 2 : tâches].
