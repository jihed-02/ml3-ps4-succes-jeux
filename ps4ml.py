"""Fonctions du mini-projet ML3 : prédire le succès commercial d'un jeu PS4.

Tout ce qui doit être ajusté sur des données (comptages de catalogue, encodage de
l'éditeur, mise à l'échelle) vit dans un Pipeline scikit-learn, donc réajusté
dans chaque pli de validation croisée. Rien ici n'utilise la cible hors pipeline.
"""
from __future__ import annotations

import hashlib
import re

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder
from sklearn.tree import DecisionTreeClassifier

SEED = 42
SUCCESS_THRESHOLD = 0.5  # millions d'exemplaires (ventes mondiales cumulées), fixé a priori
RAW_ENCODING = "mac_roman"  # le CSV est encodé en Mac Roman (vérifié : "Sébastien", NBSP finaux)

# Variantes orthographiques / renommages d'un même éditeur -> nom canonique.
# Les labels de marque (EA Sports, 2K Sports) ne sont volontairement PAS fusionnés.
PUBLISHER_MAP = {
    "Bandai Namco Games": "Bandai Namco Entertainment",
    "Namco Bandai Games": "Bandai Namco Entertainment",
    "Sony Computer Entertainment": "Sony Interactive Entertainment",
    "Tecmo Koei": "Koei Tecmo",
    "Bigben Interactive": "Big Ben Interactive",
    "GameMill": "GameMill Entertainment",
    "Milestone": "Milestone S.r.l.",
    "Milestone S.r.l": "Milestone S.r.l.",
    "Rebellion Developments": "Rebellion",
    "Team17 Software": "Team17 Digital Ltd",
    "Warner Bros. Interactive": "Warner Bros. Interactive Entertainment",
    "Nordic Games": "THQ Nordic",
    "Gunho Online Entertainment": "GungHo",
}

GENRES = ["Action", "Action-Adventure", "Adventure", "Fighting", "MMO", "Misc", "Music", "Party", "Platform",
          "Puzzle", "Racing", "Role-Playing", "Shooter", "Simulation", "Sports", "Strategy", "Visual Novel"]
REGION_COLS = ["North America", "Europe", "Japan", "Rest of World"]
ROMAN = re.compile(r"\b(II|III|IV|V|VI|VII|VIII|IX|X)\b")
EDITION_KW = ["edition", "remaster", "collection", "hd", "complete", "definitive", "deluxe",
              "anniversary", "bundle", "trilogy", "legacy", "ultimate", "goty", "game of the year"]
NAME_FEATURES = ["name_len", "n_words", "has_digit", "has_roman", "has_subtitle",
                 "has_edition_kw", "is_sequel_like"]
CATALOGUE_FEATURES = ["publisher_n_games", "publisher_log_n", "franchise_size"]


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def read_raw(path) -> pd.DataFrame:
    """Lecture brute, sans aucune correction (sauf le bon encodage)."""
    df = pd.read_csv(path, encoding=RAW_ENCODING)
    df.insert(0, "game_id", np.arange(len(df)))  # identifiant = position dans le fichier brut
    return df


# --------------------------------------------------------------------------- nettoyage
def clean(raw: pd.DataFrame):
    """Applique les règles de nettoyage structurelles (indépendantes de la cible).

    Retourne (df_propre, journal) ; le journal donne, pour chaque règle, le nombre de
    lignes ou de valeurs concernées.
    """
    log = []
    df = raw.copy()

    def add(rule, desc, concerned, before, after):
        log.append({"regle": rule, "description": desc, "lignes_ou_valeurs_concernees": int(concerned),
                    "lignes_avant": int(before), "lignes_apres": int(after)})

    # R1 : espaces insécables parasites (artefact d'encodage) dans Game / Publisher
    nb_game = df["Game"].astype("string").str.contains("\u00a0", na=False).sum()
    nb_pub = df["Publisher"].astype("string").str.contains("\u00a0", na=False).sum()
    for c in ["Game", "Publisher"]:
        df[c] = df[c].astype("string").str.replace("\u00a0", "", regex=False).str.strip()
    add("R1", "Suppression des espaces insécables parasites (Game: %d, Publisher: %d valeurs)" % (nb_game, nb_pub),
        nb_game + nb_pub, len(df), len(df))

    # R2 : lignes sans Year ni Publisher (plus de 98 % ont des ventes nulles)
    mask = df["Year"].isna() | df["Publisher"].isna()
    n0 = len(df)
    df = df.loc[~mask].copy()
    add("R2", "Suppression des lignes sans Year ou Publisher (entrées sans suivi de ventes)", mask.sum(), n0, len(df))

    # R3 : doublons sur le nom du jeu (on garde la première occurrence)
    dup = df.duplicated(subset="Game", keep="first")
    n0 = len(df)
    df = df.loc[~dup].copy()
    add("R3", "Suppression des doublons de Game (première occurrence conservée)", dup.sum(), n0, len(df))

    # R4 : harmonisation des éditeurs (variantes orthographiques / renommages)
    df["Publisher_raw"] = df["Publisher"].astype(str)
    df["Publisher"] = df["Publisher_raw"].replace(PUBLISHER_MAP)
    changed = (df["Publisher"] != df["Publisher_raw"]).sum()
    add("R4", "Harmonisation de %d variantes d'éditeurs (%d -> %d modalités)" % (
        len(PUBLISHER_MAP), df["Publisher_raw"].nunique(), df["Publisher"].nunique()), changed, len(df), len(df))

    df["Year"] = df["Year"].astype(int)
    df["Game"] = df["Game"].astype(str)
    df["Genre"] = df["Genre"].astype(str)

    # Cible : seuil fixé a priori (indépendant des données), donc sans dépendance au jeu de test
    df["Success"] = (df["Global"] >= SUCCESS_THRESHOLD).astype(int)
    return df.reset_index(drop=True), pd.DataFrame(log)


# --------------------------------------------------------------------------- variables
def add_name_features(df: pd.DataFrame) -> pd.DataFrame:
    """Variables déduites du seul titre du jeu : sans ajustement, donc sans fuite possible."""
    out = df.copy()
    name = out["Game"].astype(str)
    low = name.str.lower()
    out["name_len"] = name.str.len()
    out["n_words"] = name.str.split().str.len()
    out["has_digit"] = name.str.contains(r"\d").astype(int)
    out["has_roman"] = name.apply(lambda s: int(bool(ROMAN.search(s))))
    out["has_subtitle"] = name.str.contains(r"[:\-–]").astype(int)
    out["has_edition_kw"] = low.apply(lambda s: int(any(k in s for k in EDITION_KW)))
    out["is_sequel_like"] = ((out["has_digit"] == 1) | (out["has_roman"] == 1)).astype(int)
    return out


def franchise_key(name: str) -> str:
    n = re.sub(r"[:\-–—(].*$", "", str(name)).strip().lower()
    n = re.sub(r"\b(\d+|ii|iii|iv|v|vi|vii|viii|ix|x)\b", "", n).strip()
    n = re.sub(r"\s+", " ", n)
    return " ".join(n.split()[:2]) if n else str(name).lower()


class CatalogueFeatures(BaseEstimator, TransformerMixin):
    """Agrégats de catalogue appris sur les données d'apprentissage uniquement.

    publisher_n_games : nombre de jeux de l'éditeur dans le catalogue d'apprentissage
    publisher_log_n   : log(1 + publisher_n_games)
    franchise_size    : nombre de jeux de la même franchise (2 premiers mots du titre) dans ce catalogue

    Un jeu à prédire est compté lui-même (+1) pour que la valeur soit comparable à celle
    d'un jeu d'apprentissage, dont le comptage inclut déjà la ligne.
    Entrée : DataFrame de 2 colonnes [Game, Publisher].
    """

    def fit(self, X, y=None):
        X = pd.DataFrame(X).reset_index(drop=True)
        self.pub_counts_ = X.iloc[:, 1].astype(str).value_counts()
        self.fr_counts_ = X.iloc[:, 0].astype(str).map(franchise_key).value_counts()
        return self

    def _compute(self, X, offset):
        X = pd.DataFrame(X).reset_index(drop=True)
        pub = X.iloc[:, 1].astype(str).map(self.pub_counts_).fillna(0).to_numpy() + offset
        fr = X.iloc[:, 0].astype(str).map(franchise_key).map(self.fr_counts_).fillna(0).to_numpy() + offset
        return np.column_stack([pub, np.log1p(pub), fr]).astype(float)

    def fit_transform(self, X, y=None, **kw):
        return self.fit(X, y)._compute(X, offset=0)

    def transform(self, X):
        return self._compute(X, offset=1)

    def get_feature_names_out(self, input_features=None):
        return np.array(CATALOGUE_FEATURES)


# --------------------------------------------------------------------------- pipelines
def make_preprocessor(scale: bool, publisher_col="Publisher", name_feats=True, catalogue=True):
    """Prétraitement ajusté dans chaque pli (Genre: one-hot, Publisher: target encoding
    avec validation croisée interne, variables numériques standardisées si `scale`)."""
    num = ["Year"] + (NAME_FEATURES if name_feats else [])
    scaler = StandardScaler() if scale else "passthrough"
    t = [
        ("genre", OneHotEncoder(categories=[GENRES], handle_unknown="ignore", sparse_output=False), ["Genre"]),
        ("pub", TargetEncoder(target_type="binary", smooth="auto", cv=5, random_state=SEED), [publisher_col]),
        ("num", scaler, num),
    ]
    if catalogue:
        cat = Pipeline([("c", CatalogueFeatures()), ("s", StandardScaler() if scale else "passthrough")])
        t.append(("cat", cat, ["Game", publisher_col]))
    return ColumnTransformer(t, verbose_feature_names_out=True)


def make_model(kind: str):
    return {
        "Baseline (Dummy)": DummyClassifier(strategy="prior"),
        "Régression logistique": LogisticRegression(solver="liblinear", max_iter=5000, random_state=SEED),
        "k-NN": KNeighborsClassifier(),
        "Arbre de décision": DecisionTreeClassifier(random_state=SEED),
        "Random Forest": RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1),
        "Gradient Boosting": GradientBoostingClassifier(random_state=SEED),
    }[kind]


SCALED = {"Régression logistique", "k-NN"}


def make_pipeline(kind: str, **prep_kw) -> Pipeline:
    return Pipeline([("prep", make_preprocessor(scale=kind in SCALED, **prep_kw)), ("clf", make_model(kind))])


def group_of(feature_name: str) -> str:
    """Rattache une colonne transformée à sa variable d'origine (pour SHAP)."""
    n = feature_name.split("__", 1)[-1]
    if n.startswith("Genre_"): return "Genre"
    return "Publisher" if n in ("Publisher", "Publisher_raw") else n
