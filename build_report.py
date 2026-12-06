"""Construit report/rapport_ML3.pdf à partir des résultats produits par le notebook.

Usage (depuis la racine du dépôt) : python report/build_report.py
Les chiffres des tableaux sont lus dans results/ et data/ ; le texte commente ces chiffres.
"""
import json
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle)
from PIL import Image as PILImage

ROOT = Path(__file__).resolve().parent.parent
RES, DATA, FIG = ROOT / "results", ROOT / "data", ROOT / "results" / "figures"
S = json.load(open(RES / "summary.json"))

ss = getSampleStyleSheet()
BASE = ParagraphStyle("base", parent=ss["Normal"], fontName="Helvetica", fontSize=9, leading=11.6, alignment=TA_JUSTIFY, spaceAfter=4)
H1 = ParagraphStyle("h1", parent=BASE, fontName="Helvetica-Bold", fontSize=12.5, leading=15, spaceBefore=8, spaceAfter=4, alignment=0, textColor=colors.HexColor("#1f3a5f"))
H2 = ParagraphStyle("h2", parent=BASE, fontName="Helvetica-Bold", fontSize=10, leading=12.5, spaceBefore=5, spaceAfter=2, alignment=0)
CAP = ParagraphStyle("cap", parent=BASE, fontName="Helvetica-Oblique", fontSize=8, leading=10, alignment=0, spaceAfter=6, textColor=colors.HexColor("#333333"))
TITLE = ParagraphStyle("title", parent=BASE, fontName="Helvetica-Bold", fontSize=17, leading=21, alignment=0, spaceAfter=2, textColor=colors.HexColor("#1f3a5f"))
SUB = ParagraphStyle("sub", parent=BASE, fontSize=10, leading=13, alignment=0, spaceAfter=2)
CELL = ParagraphStyle("cell", parent=BASE, fontSize=7.4, leading=9, alignment=0, spaceAfter=0)
CELLB = ParagraphStyle("cellb", parent=CELL, fontName="Helvetica-Bold")
BUL = ParagraphStyle("bul", parent=BASE, leftIndent=10, bulletIndent=0, spaceAfter=2)
W = A4[0] - 3.6 * cm


def P(t, st=BASE): return Paragraph(t, st)
def bullets(items): return [Paragraph(t, BUL, bulletText="-") for t in items]


def img(name, width_cm):
    path = FIG / name
    w, h = PILImage.open(path).size
    return Image(str(path), width=width_cm * cm, height=width_cm * cm * h / w)


def table(rows, widths, header=True, zebra=True, fs=None):
    data = [[Paragraph(str(c), CELLB if (header and i == 0) else CELL) for c in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=[w * cm for w in widths], repeatRows=1 if header else 0)
    st = [("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#999999")), ("VALIGN", (0, 0), (-1, -1), "TOP"),
          ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3), ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2)]
    if header: st.append(("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dde6f0")))
    if zebra:
        for i in range(2, len(rows), 2): st.append(("BACKGROUND", (0, i), (-1, i), colors.HexColor("#f5f7fa")))
    t.setStyle(TableStyle(st)); return t


def f3(x): return f"{x:.3f}".replace(".", ",")


# ------------------------------------------------------------------ données
ba = pd.read_csv(RES / "audit_before_after.csv", index_col=0)
log = pd.read_csv(DATA / "transformations_log.csv")
ab = pd.read_csv(RES / "ablation_enrichment.csv")
cmpd = pd.read_csv(RES / "comparison_default.csv", index_col=0)
tun = pd.read_csv(RES / "tuning_before_after.csv", index_col=0)
tm = pd.read_csv(RES / "test_metrics.csv", index_col=0)
rob = pd.read_csv(RES / "shap_robustness.csv", index_col=0)
rec = pd.read_csv(RES / "shap_reconstruction.csv")
errs = pd.read_csv(RES / "test_errors.csv")
tmod = [c for c in tm.columns if "réglé" in c][0]

story = []
# ------------------------------------------------------------------ titre
story += [P("Mini-projet final ML3 : prédire le succès commercial d'un jeu PS4", TITLE),
          P("Du dataset audité au modèle expliqué", SUB),
          P("IA Institut, ML3 (Kheireddin Kadri), 2026-2027. Auteurs : Jihed et [nom du binôme à compléter]. Dépôt : voir README.md.", SUB), Spacer(1, 4)]

# ------------------------------------------------------------------ 1
story += [P("1. Problème et dataset", H1),
          P("<b>Question opérationnelle.</b> À l'annonce d'un jeu PS4, un éditeur ou un distributeur doit décider quel budget marketing et quel volume de tirage initial lui consacrer. "
            "Le modèle estime si le jeu dépassera <b>500 000 exemplaires</b> de ventes mondiales cumulées. Les entrées sont celles connues à l'annonce : genre, éditeur, année de sortie et titre. "
            "Les ventes par région, qui composent la cible, sont exclues."),
          P("<b>Données.</b> Fichier <i>PS4_GamesSales.csv</i> du jeu de données Kaggle « Video Games Sales Dataset » "
            "(kaggle.com/datasets/sidtwr/videogames-sales-dataset), issu d'un scraping de VGChartz. Une ligne est un jeu PS4 ; 1 034 lignes et 9 colonnes brutes (Game, Year, Genre, Publisher, quatre ventes régionales, Global), "
            "824 jeux après nettoyage, années 2013 à 2020. Les ventes sont des estimations de VGChartz, arrondies à 0,01 million. Version, date de récupération et licence : voir data/data_card.md. "
            "Empreinte SHA-256 du fichier brut conservée ; le fichier est lu avec l'encodage Mac Roman."),
          P("<b>Cible et métrique.</b> Success = 1 si Global >= 0,5 million, seuil rond fixé a priori (indépendant des données, donc sans lien avec le test). "
            "Prévalence : 26,7 % de succès. Métrique principale, choisie avant l'optimisation : <b>average precision</b> (aire sous la courbe précision-rappel), adaptée à la classe minoritaire et indépendante du seuil. "
            "Métriques secondaires : AUC, matrice de confusion, précision, rappel et F1 par classe, macro-F1, balanced accuracy."),
          P(f"<b>Résultat en une phrase.</b> Sur 165 jeux de test jamais utilisés, le modèle retenu (Gradient Boosting réglé) atteint une average precision de {f3(S['test_metrics']['AP'])} et une AUC de {f3(S['test_metrics']['AUC'])} "
            f"(baseline : {f3(S['test_baseline']['AP'])} et 0,500). Le signal vient presque entièrement de la marque de l'éditeur.")]

# ------------------------------------------------------------------ 2
story += [P("2. Audit et enrichissement", H1), P("2.1 Fiabilité : avant et après nettoyage", H2)]
sel = ["Lignes", "Year manquante", "Publisher manquant", "Doublons sur Game", "Valeurs avec espace insécable (Game, Publisher)", "Modalités d'éditeur", "Lignes avec Global = 0",
       "Lignes où |somme des régions - Global| > 0,02 M", "Ventes négatives (toutes colonnes)"]
rows = [["Indicateur", "Avant", "Après"]] + [[i, ba.loc[i, "Avant nettoyage"], ba.loc[i, "Après nettoyage"]] for i in sel]
story += [table(rows, [9.5, 3, 3]), P("Tableau 1. Contrôles de fiabilité sur le fichier brut et sur le fichier nettoyé.", CAP),
          P("Règles appliquées (data/transformations_log.csv) : <b>R1</b> suppression des espaces insécables parasites (11 valeurs, artefact d'encodage) ; <b>R2</b> suppression de 209 lignes sans année ni éditeur "
            "(1 034 à 825 lignes) ; <b>R3</b> suppression du doublon Biomutant (825 à 824) ; <b>R4</b> harmonisation de 13 variantes d'éditeurs (147 lignes modifiées, 152 à 139 modalités). "
            "Le fichier brut reste intact et en lecture seule.")]
story += [P("2.2 Constats d'audit (risque, décision, conséquence)", H2)]
f = [["Constat", "Risque observé (chiffres)", "Décision et conséquence"],
     ["F1 Fuite de cible", "Les 4 ventes régionales somment à Global (écart max 0,02 M).", "Exclues des variables ; évite un score artificiel."],
     ["F2 Biais de sélection", "209 lignes sans année ni éditeur retirées, 98,6 % à ventes nulles.", "Population = jeux suivis par VGChartz ; prévalence surestimée, pas d'usage hors suivi."],
     ["F3 Qualité des labels", "Ventes estimées, arrondies à 0,01 M ; 93 jeux à 0 ; 41 jeux entre 0,4 et 0,6 M.", "Seuil de 0,5 M au-dessus du bruit d'arrondi ; erreurs quasi irréductibles près du seuil."],
     ["F4 Censure à droite", "Ventes cumulées à la date de collecte : succès 34,0 % en 2013-2015, 26,7 % en 2018 et après (n = 45).", "Year conservée, lue comme proxy d'exposition, non causal."],
     ["F5 Couverture temporelle", "Jeux par année : 2013 : 16, 2014 : 82, 2015 : 137, 2016 : 178, 2017 : 201, 2018 : 32, 2019 : 8, 2020 : 5.", "Pas de pondération ; prédictions fiables surtout pour 2014-2017."],
     ["F6 Longue traîne d'éditeurs", "125 éditeurs dans le développement, dont 63 avec un seul jeu.", "Target encoding lissé et validé en croisé ; peu fiable pour un éditeur inconnu."],
     ["F7 Dépendance entre lignes", "216 jeux partagent une franchise avec un autre jeu.", "Découpage par jeu (cas d'usage) et sensibilité par groupes : AP de 0,733 à 0,693."],
     ["F8 Encodage", "Fichier en Mac Roman ; 11 valeurs avec espace insécable.", "Lecture en mac_roman et règle R1."],
     ["F9 Doublons de nom", "3 noms dupliqués dans le brut, 1 après R2 (Biomutant).", "Première occurrence conservée (R3)."]]
story += [table(f, [3.3, 7.3, 6.7]), P("Tableau 2. Neuf constats d'audit chiffrés ; les chiffres de F2 à F7 sont calculés sur le développement après découpage.", CAP)]

story += [P("2.3 Enrichissement : décision et preuves", H2),
          P("Cinq pistes ont été étudiées. <b>E1</b> harmonisation des éditeurs ; <b>E2</b> sept variables tirées du titre (longueur, nombre de mots, chiffre, chiffre romain, sous-titre, mot-clé d'édition, suite probable) ; "
            "<b>E3</b> agrégats de catalogue (taille du catalogue de l'éditeur, taille de la franchise), appris dans chaque pli ; <b>E4</b> jointure avec les notes Metacritic du même auteur Kaggle ; <b>E5</b> intérêt Google Trends. "
            "E4 et E5 sont <b>écartées</b> : E4 ne couvre que 2016 et avant (le développement va jusqu'à 2020), se joint sur le nom du jeu avec un taux de correspondance incertain qui réduirait l'échantillon, "
            "et apporte une note qui n'existe pas encore à l'annonce du jeu ; E5 demande une API en ligne peu reproductible."),
          P("<b>Règle fixée avant l'expérience :</b> un bloc est retenu si, avec le même modèle de référence (Random Forest par défaut), les mêmes 5 plis et les mêmes lignes, le gain moyen d'average precision est d'au moins +0,01 et positif dans au moins 3 plis sur 5. "
            "La régression logistique sert de contrôle. Aucune jointure : 824 lignes avant et après, donc aucun effet d'échantillon.")]
rows = [["Étape", "RF : AP", "RF : gain", "Plis +", "LR : AP", "LR : gain", "Colonnes", "Temps fit (s)", "Décision"]]
for _, r in ab.iterrows():
    rows.append([r["etape"], f3(r["RF_AP"]), "" if pd.isna(r["RF_dAP"]) else f"{r['RF_dAP']:+.3f}".replace(".", ","), r["RF_plis_positifs"], f3(r["LR_AP"]),
                 "" if pd.isna(r["LR_dAP"]) else f"{r['LR_dAP']:+.3f}".replace(".", ","), int(r["nb_colonnes"]), f"{r['temps_fit_s']:.2f}".replace(".", ","), r["decision"]])
story += [table(rows, [4.8, 1.4, 1.5, 1.2, 1.4, 1.5, 1.6, 1.8, 2.1]), P("Tableau 3. Effet de chaque bloc de variables (validation croisée à 5 plis, développement). RF = Random Forest de référence, LR = régression logistique de contrôle.", CAP),
          P("<b>Décision :</b> seules les variables du titre (E2) sont retenues (+0,063 d'average precision, 4 plis sur 5, +7 colonnes, coût de calcul quasi nul). E1 et E3 sont écartées par la règle ; "
            "la régression logistique les juge légèrement favorables (+0,012 et +0,018), ce qui montre que ces effets sont faibles et dépendent du modèle. Un enrichissement sans gain est un résultat recevable.")]

# ------------------------------------------------------------------ 3
story += [P("3. Protocole et modèles", H1),
          P("<b>Séparation.</b> 20 % des jeux (165) forment un test stratifié sur la cible, réservé à l'évaluation finale ; 80 % (659, dont 176 succès) forment le développement. "
            "Plis : validation croisée stratifiée à 5 plis, mêmes plis pour toutes les comparaisons (graine 42). Les indices sont dans results/splits/split_indices.csv. "
            "Les analyses guidant les choix se font sur le développement uniquement."),
          P("<b>Pipeline sans fuite.</b> Tout ce qui s'ajuste sur des données est dans un Pipeline scikit-learn, donc réajusté dans chaque pli : encodage one-hot du genre (vocabulaire fermé de 17 genres), "
            "<i>target encoding</i> de l'éditeur avec validation croisée interne (le jeu encodé ne voit jamais sa propre cible), standardisation pour la régression logistique et le k-NN. "
            "Les variables du titre sont calculées ligne par ligne, sans ajustement. Aucun rééchantillonnage n'est utilisé. Les ventes régionales et Global sont absentes des variables (vérifié par assertion)."),
          P("<b>Baseline et familles.</b> La baseline <i>DummyClassifier(strategy=prior)</i> prédit la fréquence des succès et toujours « non-succès » : c'est l'éditeur qui parierait que rien ne dépasse 0,5 M. "
            "Quatre familles sont comparées, aux réglages par défaut.")]
fam = [["Famille", "Modèle", "Principe", "Adéquation aux données", "AP", "AUC"],
       ["Naïve", "Baseline (Dummy)", "Prédit la fréquence de la classe positive.", "Référence : AP égale à la prévalence.", f3(cmpd.loc["Baseline (Dummy)", "AP"]), f3(cmpd.loc["Baseline (Dummy)", "AUC"])],
       ["Linéaire", "Régression logistique", "Probabilité par une combinaison linéaire régularisée des variables.", "Bonne : signal surtout additif, peu de lignes.", f3(cmpd.loc["Régression logistique", "AP"]), f3(cmpd.loc["Régression logistique", "AUC"])],
       ["À distance", "k-NN", "Vote des voisins les plus proches.", "Faible : colonnes mixtes, peu de voisins utiles.", f3(cmpd.loc["k-NN", "AP"]), f3(cmpd.loc["k-NN", "AUC"])],
       ["Arbres", "Arbre de décision", "Découpages successifs de l'espace.", "Variance élevée, surapprend.", f3(cmpd.loc["Arbre de décision", "AP"]), f3(cmpd.loc["Arbre de décision", "AUC"])],
       ["Arbres", "Random Forest", "Moyenne de 300 arbres sur sous-échantillons.", "Robuste, capte des interactions.", f3(cmpd.loc["Random Forest", "AP"]), f3(cmpd.loc["Random Forest", "AUC"])],
       ["Boosting", "Gradient Boosting", "Arbres courts ajoutés pour corriger les erreurs précédentes.", "Souple ; ici proche du linéaire.", f3(cmpd.loc["Gradient Boosting", "AP"]), f3(cmpd.loc["Gradient Boosting", "AUC"])]]
story += [table(fam, [1.8, 2.8, 4.9, 4.6, 1.6, 1.6]), P("Tableau 4. Comparaison aux réglages par défaut (5 plis, développement ; AP = average precision moyenne). L'arbre et la forêt comptent comme une seule famille pour le minimum de trois.", CAP),
          P("Les trois modèles régularisés sont indiscernables (AP 0,694 à 0,696) et très au-dessus de la baseline (0,267). Le k-NN et l'arbre seul sont nettement plus faibles. "
            "Le signal est simple (éditeur, genre, titre) et un modèle plus complexe apporte peu.")]

# ------------------------------------------------------------------ 4
story += [P("4. Optimisation et résultats", H1),
          P("<b>Réglage.</b> Quatre modèles sont réglés avec <i>RandomizedSearchCV</i> : 20 configurations, les mêmes 5 plis, average precision comme score. Régression logistique : C (log-uniforme 1e-3 à 1e2), pénalité l1 ou l2, class_weight ; "
            "k-NN : nombre de voisins (3 à 39), pondération, distance de Manhattan ou euclidienne ; Random Forest : max_features, min_samples_leaf (1 à 14), max_depth, class_weight ; "
            "Gradient Boosting : n_estimators (50 à 399), learning_rate (0,01 à 0,3), max_depth (1 à 4), subsample (0,6 à 1), min_samples_leaf. Ces plages couvrent le compromis biais-variance sur environ 527 lignes d'apprentissage par pli. "
            "Chaque configuration (paramètres, score, écart-type, temps) est conservée dans results/search/.")]
rows = [["Modèle", "AP défaut", "AP réglé", "Gain", "AP défaut (nouveaux plis)", "AP réglé (nouveaux plis)", "Gain réel"]]
for m, r in tun.iterrows():
    rows.append([m, f3(r.iloc[0]), f3(r.iloc[1]), f"{r.iloc[2]:+.3f}".replace(".", ","), f3(r.iloc[3]), f3(r.iloc[4]), f"{r.iloc[5]:+.3f}".replace(".", ",")])
story += [table(rows, [3.6, 1.8, 1.8, 1.6, 3.0, 3.0, 2.0]), P("Tableau 5. Avant et après réglage, sur les mêmes plis (colonnes 2 à 4), puis sur de nouveaux plis (graine différente, 3 répétitions) pour limiter l'optimisme de sélection.", CAP),
          P("Le réglage aide le k-NN (+0,10 sur de nouveaux plis, sans le rapprocher des autres), le Gradient Boosting (+0,03) et le Random Forest (+0,02), et n'apporte rien à la régression logistique. "
            "Une partie du gain du Gradient Boosting sur les plis de recherche (+0,039) est de l'optimisme de sélection."),
          P(f"<b>Sélection et seuil.</b> Règle fixée a priori : meilleur average precision en validation croisée après réglage. C'est le <b>Gradient Boosting</b> ({f3(S['cv_ap_best'])}), avec 323 arbres de profondeur 1 : un modèle additif. "
            "Sur de nouveaux plis il est toutefois indiscernable du Random Forest (0,691 chacun) : le choix repose sur un écart qui n'est pas robuste. "
            f"Le seuil de décision ({S['threshold']:.2f}) maximise le F1 de la classe succès sur les prédictions hors pli du développement (F1 hors pli {f3(S['oof_f1'])}), sans le test. "
            f"Sensibilité : en validation croisée par groupes de franchises, l'AP passe de {f3(S['ap_random_cv'])} à {f3(S['ap_group_cv'])}, écart dans le bruit mais de sens attendu.")]
trows = [["Mesure", "Baseline (Dummy)", "Gradient Boosting réglé", "IC 95 % bootstrap"]]
for k, r in tm.iterrows():
    v = lambda x: f3(x)
    trows.append([k, v(r.iloc[0]), v(r.iloc[1]), "" if pd.isna(r.iloc[2]) else r.iloc[2]])
story += [table(trows, [4.6, 3.4, 4.0, 4.0]), P("Tableau 6. Évaluation finale sur le test (165 jeux, 44 succès), pipeline gelé, seuil 0,40. IC calculé par 2 000 rééchantillonnages du test.", CAP),
          img("test_evaluation.png", 17.0), P("Figure 1. Courbe précision-rappel et matrices de confusion du modèle et de la baseline sur le test.", CAP),
          P("<b>Lecture.</b> Sur le test, l'AP est de 0,726 (IC 95 % 0,605 à 0,846) et l'AUC de 0,882 (0,825 à 0,931), cohérentes avec la validation croisée : pas d'effondrement à l'évaluation finale. "
            "Au seuil de 0,40, la classe succès a une précision de 0,725 et un rappel de 0,659 (F1 0,690) ; la classe non-succès un F1 de 0,894 ; macro-F1 0,792 ; balanced accuracy 0,784. "
            "La matrice compte 110 vrais négatifs, 11 faux positifs, 15 faux négatifs et 29 vrais positifs. La baseline n'identifie aucun succès (F1 nul sur cette classe), malgré une accuracy de 73 %. "
            "Les intervalles sont larges (44 succès) : le résultat établit que le modèle bat nettement le hasard, pas sa précision au centième.")]

# ------------------------------------------------------------------ 5
story += [P("5. Explications globales et locales (SHAP)", H1),
          P("<b>Principe.</b> La valeur de Shapley d'une variable est sa contribution marginale à la sortie du modèle, moyennée sur toutes les coalitions possibles des autres variables. "
            "SHAP estime cette quantité en remplaçant les variables absentes par des valeurs d'un échantillon de référence. Pour une observation x : sortie(x) = valeur de référence + somme des contributions."),
          P("<b>Choix techniques.</b> Modèle d'arbres : <i>TreeExplainer</i> en mode interventional, sortie expliquée = <b>probabilité de la classe succès</b> (les valeurs sont des points de probabilité). "
            "Échantillon de référence : 100 lignes tirées dans la partie apprentissage (du pli, ou du développement pour le modèle gelé), graine 42. Les 17 colonnes indicatrices du genre sont additionnées en une seule variable Genre ; "
            "l'éditeur (target encoding) est une colonne. Analyses globales : prédictions <b>hors pli</b> (chaque jeu du développement expliqué par un modèle qui ne l'a pas vu). Cas locaux : test, après gel, à titre de diagnostic.")]
story += [Table([[img("shap_global_bar.png", 7.6), img("shap_beeswarm.png", 9.4)]], colWidths=[8.0 * cm, 9.6 * cm]),
          P("Figure 2. Gauche : importance globale (|SHAP| moyen, variables regroupées). Droite : SHAP signé par observation (couleur = valeur de la variable ; Publisher est la valeur encodée de l'éditeur).", CAP),
          Table([[img("shap_dependence.png", 8.3), img("shap_vs_permutation.png", 8.3)]], colWidths=[8.8 * cm, 8.8 * cm]),
          P("Figure 3. Gauche : dépendance SHAP de l'éditeur (valeur encodée). Droite : SHAP et importance par permutation (normalisées).", CAP),
          P("<b>Variables dominantes et sens.</b> L'éditeur domine (|SHAP| moyen 0,194, environ quatre fois la suivante), puis le genre (0,046), la longueur du titre (0,044), l'année (0,029) et le caractère de suite (0,028). "
            "Un éditeur au fort historique de succès augmente la probabilité de plusieurs dizaines de points, par paliers ; un titre court et un titre de suite poussent vers le succès ; Shooter, Fighting et Action-Adventure aussi, "
            "tandis que Misc et Music la réduisent ; les années 2018 et après ont une contribution fortement négative."),
          P("<b>Variables suspectes et proxys.</b> L'éditeur est un proxy de la puissance de marque et du budget, l'année de la durée d'exposition et de la couverture du suivi (F4, F5), la longueur du titre de la notoriété d'une franchise. "
            "Aucune n'est une cause : raccourcir un titre n'en ferait pas un succès. Il n'y a pas de fuite de cible : l'encodage de l'éditeur est validé en croisé. "
            "Les variables du titre sont corrélées entre elles (longueur, nombre de mots, sous-titre) : SHAP répartit leur crédit de façon arbitraire, et le mode interventional peut évaluer des combinaisons irréalistes. "
            "La valeur de référence (0,21 à 0,28 selon le pli) dépend de l'échantillon tiré, mais pas les écarts entre jeux. SHAP explique le modèle, pas le monde : aucune lecture causale.")]
rr = [["Variable", "|SHAP| moyen", "Rang SHAP", "Permutation (baisse d'AP)", "Rang perm.", "SHAP moitié 1", "SHAP moitié 2"]]
for v, r in rob.head(7).iterrows():
    rr.append([v, f3(r.iloc[0]), int(r.iloc[1]), f3(r.iloc[2]), int(r.iloc[3]), f3(r.iloc[4]), f3(r.iloc[5])])
story += [table(rr, [3.2, 2.2, 1.8, 3.4, 1.8, 2.4, 2.4]), P("Tableau 7. Robustesse : deux moitiés aléatoires de la validation, et comparaison avec l'importance par permutation (20 permutations par pli).", CAP),
          P(f"<b>Robustesse.</b> Les deux moitiés donnent le même classement (Spearman {S['rho_halves']:.2f}, mêmes trois premières variables : Publisher, Genre, name_len). Face à la permutation, le Spearman est de {S['rho_perm']:.2f} avec les mêmes trois premières. "
            "Divergences : la permutation attribue une part encore plus forte à l'éditeur (baisse d'AP de 0,353) ; has_roman est 8e pour SHAP et 6e pour la permutation ; les variables à contribution quasi nulle (has_digit, has_edition_kw) sont interchangeables. "
            "Les deux moitiés viennent des mêmes prédictions hors pli : l'accord teste la stabilité d'échantillonnage, pas l'indépendance. Les deux méthodes mesurent des choses différentes (contribution à la sortie contre perte de performance).")]
cs = S["cases"]
story += [P("<b>Cas locaux (test, modèle gelé).</b> Trois jeux distincts : une prédiction correcte, l'erreur la plus confiante, un cas proche du seuil (0,40). Valeur de référence 0,218.")]
cap_txt = {"correct": f"Figure 4a. Prédiction correcte : {cs['correct']['game']} (Ubisoft, {cs['correct']['year']}, {cs['correct']['global']:.2f} M, probabilité {cs['correct']['proba']:.2f}). Éditeur +0,217, titre court +0,153, année +0,094.",
           "erreur": f"Figure 4b. Erreur (faux négatif) : {cs['erreur']['game']} (505 Games, {cs['erreur']['year']}, {cs['erreur']['global']:.2f} M, probabilité {cs['erreur']['proba']:.2f}). L'éditeur retire 0,117 et rien ne compense.",
           "proche_seuil": f"Figure 4c. Cas proche du seuil : {cs['proche_seuil']['game']} (Square Enix, {cs['proche_seuil']['year']}, {cs['proche_seuil']['global']:.2f} M, probabilité {cs['proche_seuil']['proba']:.3f}). Éditeur +0,173, titre long -0,056, suite +0,052."}
for tag, fn in [("correct", "waterfall_correct.png"), ("erreur", "waterfall_erreur.png"), ("proche_seuil", "waterfall_proche_seuil.png")]:
    story += [KeepTogether([img(fn, 11.6), P(cap_txt[tag], CAP)])]
rv = rec.set_index("Élément")["Valeur"]
rrows = [["Élément (cas correct : The Crew)", "Valeur"], ["Valeur de référence", f"{rv.iloc[0]:.4f}"], ["Somme des contributions", f"{rv.iloc[1]:.4f}"], ["Valeur reconstruite", f"{rv.iloc[2]:.4f}"],
         ["Probabilité prédite par le modèle", f"{rv.iloc[3]:.4f}"], ["Écart résiduel", f"{rv.iloc[4]:.1e}"]]
story += [table(rrows, [8.0, 3.0]), P("Tableau 8. Vérification numérique de l'additivité : référence + contributions = sortie. Sur les 165 jeux du test, l'écart maximal est de 3,6e-9.", CAP),
          P("<b>Lecture des cas et des erreurs.</b> The Crew illustre un raisonnement de marque : gros éditeur, titre court, début de vie de la console. Rocket League est un succès atypique d'un petit éditeur : aucune variable disponible (budget, distribution, visibilité) ne permet de l'anticiper, "
            "c'est une limite de données et non un défaut du code. Kingdom Hearts 1.5 + 2.5 Remix tombe pile sur le seuil : l'éditeur pousse vers le succès, le titre long en retire une partie, la suite en rajoute ; la classe dépend de quelques millièmes, d'où l'intérêt de livrer une probabilité. "
            f"Sur le test, {len(errs)} erreurs (15 faux négatifs, 11 faux positifs). Les faux négatifs les plus nets sont des succès de petits éditeurs ou de licences (Rocket League, Disney Infinity 3.0, No Man's Sky, Yakuza Zero) ; "
            "les faux positifs les plus nets sont des jeux de gros éditeurs aux ventes faibles (NBA Live 14, Cars 3). Le modèle surestime les marques puissantes et sous-estime les surprises ; les segments mal représentés sont les petits éditeurs (63 des 125 éditeurs du développement n'ont qu'un jeu) et les années 2018 et après.")]

# ------------------------------------------------------------------ 6
story += [P("6. Limites, conclusion et pistes réalistes", H1),
          P("<b>Conclusion.</b> Un modèle additif d'arbres courts prédit si un jeu PS4 dépassera 500 000 exemplaires avec une average precision de 0,73 et une AUC de 0,88 sur un test réservé (baseline : 0,27 et 0,50). "
            "Le gain vient presque entièrement de l'éditeur ; les variables du titre apportent un gain mesuré (+0,06 d'AP) ; l'harmonisation des éditeurs et les agrégats de catalogue n'en apportent pas, et ce résultat négatif est documenté."),
          P("<b>Limites.</b>")] + bullets([
              "<b>Petit échantillon</b> : 824 jeux, 44 succès au test ; intervalles larges, écarts entre modèles réglés non significatifs.",
              "<b>Population et labels</b> : jeux suivis par VGChartz, ventes estimées et cumulées à la date de collecte, période dominante 2014-2017.",
              "<b>Information absente</b> : budget, notes de presse, mode de distribution, historique de franchise. Le modèle exprime surtout la puissance de marque.",
              "<b>Protocole</b> : découpage aléatoire par jeu, pas chronologique ; dépendance par franchises (écart de 0,04 d'AP en validation par groupes). Le dataset avait été exploré globalement lors d'une phase préliminaire du projet, hors de ce protocole ; le test n'a servi à aucun choix du protocole final.",
              "<b>Interprétation</b> : SHAP n'établit pas de causalité ; variables corrélées et proxys (éditeur, année, longueur du titre) discutés plus haut.",
              "<b>Éthique</b> : pas de données personnelles ; risque d'enfermer les petits éditeurs dans une prédiction défavorable (effet de marque auto-réalisateur)."]) + [
          P("<b>Pistes réalistes.</b> Joindre des notes de presse si la prédiction est faite après le lancement (avec taux de correspondance et comparaison sur les mêmes lignes) ; valider par un découpage temporel ; calibrer les probabilités ; collecter des variables de budget ou de visibilité."),
          P("Références", H2)] + bullets([
              "[1] scikit-learn, Tuning the hyper-parameters of an estimator : scikit-learn.org/stable/modules/grid_search.html",
              "[2] scikit-learn, Common pitfalls and recommended practices : scikit-learn.org/stable/common_pitfalls.html",
              "[3] SHAP, documentation et exemples : shap.readthedocs.io/en/latest/",
              "[4] SHAP, Be careful when interpreting predictive models in search of causal insights (documentation SHAP, rubrique Examples).",
              "[5] Données : kaggle.com/datasets/sidtwr/videogames-sales-dataset ; source originale vgchartz.com."])

# ------------------------------------------------------------------ annexes
story += [PageBreak(), P("Annexes", H1), P("A. Exploration du développement", H2), img("eda_overview.png", 14.5),
          P("Figure A1. Distribution des ventes, taux de succès par genre, par année et pour les éditeurs les plus fréquents (développement, 659 jeux).", CAP),
          P("B. Journal des transformations", H2)]
lr = [["Règle", "Description", "Concernées", "Lignes avant", "Lignes après"]] + [[r["regle"], r["description"], r["lignes_ou_valeurs_concernees"], r["lignes_avant"], r["lignes_apres"]] for _, r in log.iterrows()]
story += [table(lr, [1.3, 9.2, 2.0, 2.4, 2.4]), P("Tableau A1. Chaque suppression ou correction avec sa règle et le nombre de lignes concernées.", CAP), P("C. Meilleures configurations des recherches (top 3 par modèle)", H2)]
sr = [["Modèle", "Rang", "AP moyen", "Écart-type", "Paramètres", "Temps fit (s)"]]
for fpath in sorted((RES / "search").glob("search_*.csv")):
    d = pd.read_csv(fpath).head(3); name = fpath.stem.replace("search_", "").replace("_", " ")
    for _, r in d.iterrows():
        prm = str(r["params"]).replace("np.float64(", "").replace(")", "").replace("clf__", "")
        sr.append([name, int(r["rank_test_score"]), f3(r["mean_test_score"]), f3(r["std_test_score"]), prm, f"{r['mean_fit_time']:.2f}".replace(".", ",")])
story += [table(sr, [2.8, 1.0, 1.6, 1.6, 9.0, 1.6]), P("Tableau A2. Les 20 configurations de chaque modèle sont dans results/search/.", CAP),
          P("D. Fichiers de traçabilité", H2),
          P("README.md, requirements.txt ; src/ps4ml.py ; notebooks/projet_ml3.ipynb ; data/data_card.md, data_dictionary.md, audit.md, enrichment_decision.md, transformations_log.csv, enrichment_log.csv, audit_findings.csv ; "
            "results/results.csv, comparison_default.csv, tuning_before_after.csv, ablation_enrichment.csv, test_metrics.csv, test_predictions.csv, test_errors.csv, shap_*.csv, summary.json, config_final.json, pipeline_final.joblib, environment.json ; "
            "results/splits/split_indices.csv ; results/figures/."),
          P("E. Déclaration d'usage d'assistants IA et contributions", H2),
          P("Outil : Claude (Anthropic), via claude.ai. Usages : cadrage du protocole, écriture du code (src/ps4ml.py, notebook), exécution des expériences, rédaction des documents de données, du README et de ce rapport. "
            "Ressources reprises : documentation scikit-learn et SHAP ([1] à [4]) ; aucun notebook public repris. Le code a été relancé depuis une copie propre avec des résultats identiques. "
            "Chaque membre doit pouvoir expliquer le code, les choix de validation et une prédiction SHAP. Contributions du binôme : [membre 1 : à compléter] ; [membre 2 : à compléter].")]


def footer(c, d):
    c.saveState(); c.setFont("Helvetica", 7.5); c.setFillColor(colors.grey)
    c.drawString(1.8 * cm, 1.0 * cm, "IA Institut - ML3 - Mini-projet final : prédire le succès d'un jeu PS4")
    c.drawRightString(A4[0] - 1.8 * cm, 1.0 * cm, f"Page {d.page}"); c.restoreState()


out = ROOT / "report" / "rapport_ML3.pdf"
doc = SimpleDocTemplate(str(out), pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm, topMargin=1.6 * cm, bottomMargin=1.7 * cm,
                        title="Mini-projet final ML3 : prédire le succès commercial d'un jeu PS4", author="Jihed et binôme")
doc.build(story, onFirstPage=footer, onLaterPages=footer)
print("écrit :", out)
