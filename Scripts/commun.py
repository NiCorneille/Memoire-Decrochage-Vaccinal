"""
Fonctions communes aux scripts de modélisation du chapitre 4 :
recodage des variables, définition des algorithmes et des stratégies de
traitement du déséquilibre, partition des données, métriques et bootstrap.

"""
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import (FunctionTransformer, KBinsDiscretizer,
                                   OneHotEncoder, StandardScaler)

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# ---------------------------------------------------------------------
# Paramètres généraux
# ---------------------------------------------------------------------
GRAINE = 2026                      # graine aléatoire unique (reproductibilité)
FICHIER = "dataset_final_decrochage.csv"
CHEMIN_KR = "BUKR71FL.DTA"         # facultatif : libellés des provinces
DOSSIER_RES = Path("resultats")
DOSSIER_PRIVE = DOSSIER_RES / "prive"   # sorties individuelles : à NE PAS diffuser
DOSSIER_MOD = Path("modeles")
for d in (DOSSIER_RES, DOSSIER_PRIVE, DOSSIER_MOD):
    d.mkdir(parents=True, exist_ok=True)

N_PLIS = 5
N_ITER = 30                        # tirages de la recherche aléatoire par couple
N_BOOT = 1000                      # répétitions du bootstrap des grappes
if "--rapide" in sys.argv:         # essai rapide du code (résultats non valables)
    N_ITER, N_BOOT = 3, 50

# ---------------------------------------------------------------------
# Variables explicatives (tableau 2.4 du chapitre 2)
# ---------------------------------------------------------------------
NUM = ["b19", "bord", "v012", "v136", "m14"]                 # numériques
ORD = ["m18", "v106", "v158", "v159", "v190"]                # ordinales (entiers)
BIN = ["b4", "v501", "v714", "v119", "v113", "v467b", "v467c", "v467d",
       "m3a", "m14_manquant"]                                # binaires 0/1
NOM = ["v116", "v024", "m15"]                                # nominales
COLONNES = NUM + ORD + BIN + NOM

# Libellés des variables d'origine (pour les résultats)
LIBELLES = {
    "b4": "Sexe de l'enfant", "b19": "Âge de l'enfant", "bord": "Rang de naissance",
    "m18": "Taille à la naissance", "v012": "Âge de la mère",
    "v106": "Instruction de la mère", "v501": "Situation matrimoniale",
    "v714": "Mère en activité", "v158": "Écoute de la radio",
    "v159": "Regarde la télévision", "v190": "Quintile de bien-être",
    "v136": "Taille du ménage", "v113": "Source d'eau", "v116": "Toilettes",
    "v119": "Électricité", "v024": "Province", "v467b": "Permission (soins)",
    "v467c": "Argent (soins)", "v467d": "Distance (soins)",
    "m14": "Consultations prénatales", "m15": "Lieu d'accouchement",
    "m3a": "Accouchement par un médecin",
}
# Libellés des modalités codées (codes produits par charger())
MODALITES = {
    "b4": {0: "Garçon", 1: "Fille"},
    "m18": {0: "Très grande", 1: "Grande", 2: "Moyenne", 3: "Petite", 4: "Très petite"},
    "v106": {0: "Aucune", 1: "Primaire", 2: "Secondaire ou plus"},
    "v501": {0: "Hors union", 1: "En union"},
    "v714": {0: "Sans activité", 1: "En activité"},
    "v158": {0: "Jamais", 1: "Moins d'une fois/semaine", 2: "Au moins une fois/semaine"},
    "v159": {0: "Jamais", 1: "Moins d'une fois/semaine", 2: "Au moins une fois/semaine"},
    "v190": {0: "Le plus pauvre", 1: "Pauvre", 2: "Moyen", 3: "Riche", 4: "Le plus riche"},
    "v113": {0: "Améliorée", 1: "Non améliorée"},
    "v116": {0: "Améliorées", 1: "Non améliorées", 2: "Aucune"},
    "v119": {0: "Non", 1: "Oui"},
    "v467b": {0: "Pas un gros problème", 1: "Gros problème"},
    "v467c": {0: "Pas un gros problème", 1: "Gros problème"},
    "v467d": {0: "Pas un gros problème", 1: "Gros problème"},
    "m15": {0: "Domicile", 1: "Établissement public", 2: "Établissement agréé", 3: "Privé ou autre"},
    "m3a": {0: "Non", 1: "Oui"},
}


def libelle_modalite(variable, code):
    """Libellé lisible d'un code (province : nom lu dans le fichier KR)."""
    if variable == "v024":
        return libelles_provinces().get(int(code) + 1, str(code)).title()
    return MODALITES.get(variable, {}).get(int(code), str(code))


# Colonne du modèle -> variable d'origine (l'indicatrice de m14 manquant
# est rattachée aux consultations prénatales)
ORIGINE = {c: c for c in COLONNES}
ORIGINE["m14_manquant"] = "m14"

# Nombre de modalités des variables catégorielles (fixé par le codage,
# et non par les données, pour le bayésien naïf)
CARDINALITES = {"m18": 5, "v106": 3, "v158": 3, "v159": 3, "v190": 5,
                "v116": 3, "v024": 18, "m15": 4}
CARDINALITES.update({b: 2 for b in BIN})
N_CLASSES_NUM_NB = 5               # intervalles pour discrétiser les numériques (NB)

# Bloc de variables corrélées, interprété conjointement (chapitre 3)
BLOC_FAMILLE = ["bord", "v012", "v136"]

# Zones géographiques pour H4 : les cinq provinces de la réforme de 2025,
# reconstituées à partir des anciennes provinces de l'EDSB-III
ZONES = {
    "Buhumuza": ["cankuzo", "muyinga", "ruyigi"],
    "Bujumbura": ["bubanza", "bujumbura rural", "cibitoke"],
    "Burunga": ["bururi", "makamba", "rumonge", "rutana"],
    "Butanyerera": ["kayanza", "kirundo", "ngozi"],
    "Gitega": ["gitega", "karusi", "karuzi", "muramvya", "mwaro"],
}
PROVINCES_DHS = {  # codes v024 de l'EDSB-III, utilisés si le fichier KR est absent
    1: "bubanza", 2: "bujumbura rural", 3: "bururi", 4: "cankuzo", 5: "cibitoke",
    6: "gitega", 7: "karuzi", 8: "kayanza", 9: "kirundo", 10: "makamba",
    11: "muramvya", 12: "muyinga", 13: "mwaro", 14: "ngozi", 15: "rutana",
    16: "ruyigi", 17: "bujumbura mairie", 18: "rumonge"}


class Journal:
    """Écrit à la fois à l'écran et dans un fichier texte de résultats."""
    def __init__(self, nom):
        self.f = open(DOSSIER_RES / nom, "w", encoding="utf-8")

    def __call__(self, *args):
        texte = " ".join(str(a) for a in args)
        print(texte)
        self.f.write(texte + "\n")
        self.f.flush()

    def titre(self, t):
        self("\n" + "=" * 72 + "\n" + t + "\n" + "=" * 72)


# ---------------------------------------------------------------------
# 1. Lecture et recodage (règles fixées à l'avance, sans lien avec la cible)
# ---------------------------------------------------------------------
def libelles_provinces():
    """Nom de chaque code v024, lu dans le fichier KR s'il est présent."""
    if Path(CHEMIN_KR).exists():
        try:
            with pd.io.stata.StataReader(CHEMIN_KR) as lecteur:
                vl = lecteur.value_labels()
                noms = getattr(lecteur, "_varlist", None)
                lbl = getattr(lecteur, "_lbllist", None)
            if noms is not None and lbl is not None:
                for n, l in zip(noms, lbl):
                    if n == "v024" and l in vl:
                        return {int(k): str(v).strip().lower() for k, v in vl[l].items()}
        except Exception:
            pass
    return dict(PROVINCES_DHS)


def zone_de(nom_province):
    for zone, liste in ZONES.items():
        if nom_province in liste:
            return zone
    return "Autre"


def charger(cible="decrochage"):
    """Renvoie X (variables recodées), y, grappes, poids, strate de partition
    et informations de description (âge, instruction, quintile, zone)."""
    df = pd.read_csv(FICHIER)
    X = pd.DataFrame(index=df.index)

    # Numériques
    X["b19"] = df["b19"].astype(float)
    X["bord"] = df["bord"].astype(float)
    X["v012"] = df["v012"].astype(float)
    X["v136"] = df["v136"].astype(float)
    m14 = df["m14"].where(df["m14"] < 90)
    X["m14"] = m14

    # Ordinales (codées 0, 1, 2...)
    X["m18"] = df["m18"].where(df["m18"].between(1, 5)) - 1
    X["v106"] = df["v106"].clip(upper=2)
    X["v158"] = df["v158"].clip(upper=2)
    X["v159"] = df["v159"].clip(upper=2)
    X["v190"] = df["v190"] - 1

    # Binaires
    X["b4"] = (df["b4"] == 2).astype(float)                       # 1 = fille
    X["v501"] = np.where(df["v501"].isna(), np.nan,
                         df["v501"].isin([1, 2]).astype(float))    # 1 = en union
    X["v714"] = df["v714"].where(df["v714"].isin([0, 1]))
    X["v119"] = df["v119"].where(df["v119"].isin([0, 1]))
    eau = df["v113"]
    ameliore = eau.between(10, 19) | eau.isin([21, 31, 41, 51, 61, 62, 71, 72])
    X["v113"] = np.where(eau.isna() | (eau == 97), np.nan,
                         (~ameliore).astype(float))                # 1 = non améliorée
    for v in ["v467b", "v467c", "v467d"]:                         # 1 = gros problème
        X[v] = np.where(df[v].isna() | (df[v] > 2), np.nan, (df[v] == 1).astype(float))
    X["m3a"] = df["m3a"].where(df["m3a"].isin([0, 1]))
    X["m14_manquant"] = m14.isna().astype(float)

    # Nominales (codes 0..k-1)
    toil = df["v116"]
    X["v116"] = np.select(
        [toil.isin([11, 12, 13, 15, 21, 22, 41]), toil.isin([30, 31])],
        [0, 2], default=1).astype(float)                           # 0 amél., 1 non amél., 2 aucune
    X.loc[toil.isna() | (toil == 97), "v116"] = np.nan
    X["v024"] = (df["v024"] - 1).astype(float)
    lieu = df["m15"]
    X["m15"] = np.select([lieu.between(10, 19), lieu.between(20, 29), lieu.between(30, 39)],
                         [0, 1, 2], default=3).astype(float)
    X.loc[lieu.isna(), "m15"] = np.nan

    X = X[COLONNES]
    y = df[cible].astype(int).values
    grappes = df["v001"].values
    poids = (df["v005"] / 1e6).values
    tranche = np.where(df["b19"] >= 24, 1, 0)

    noms_prov = libelles_provinces()
    prov = df["v024"].map(lambda c: noms_prov.get(int(c), str(c)))
    info = pd.DataFrame({
        "tranche_age": np.where(tranche == 1, "24-35 mois", "12-23 mois"),
        "instruction": df["v106"].map({0: "Aucune", 1: "Primaire", 2: "Secondaire ou plus",
                                       3: "Secondaire ou plus"}),
        "quintile": df["v190"].map({1: "Pauvres (Q1-Q2)", 2: "Pauvres (Q1-Q2)",
                                    3: "Moyen (Q3)", 4: "Riches (Q4-Q5)", 5: "Riches (Q4-Q5)"}),
        "province": prov,
        "zone": prov.map(zone_de),
    }, index=df.index)
    strate_partition = y * 2 + tranche          # cible x tranche d'âge
    return X, y, grappes, poids, strate_partition, info, df


def partition(y, grappes, strate):
    """Partition 80/20 stratifiée (cible x âge) et groupée par grappe."""
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=GRAINE)
    app, test = next(sgkf.split(np.zeros(len(y)), strate, grappes))
    return np.sort(app), np.sort(test)


def plis_cv(y, grappes):
    """Cinq plis stratifiés selon la cible et groupés par grappe (liste figée)."""
    sgkf = StratifiedGroupKFold(n_splits=N_PLIS, shuffle=True, random_state=GRAINE)
    return list(sgkf.split(np.zeros(len(y)), y, grappes))


# ---------------------------------------------------------------------
# 2. Chaînes de traitement (imputation -> rééquilibrage -> encodage -> modèle)
# ---------------------------------------------------------------------
def _idx(liste):
    return [COLONNES.index(c) for c in liste]


def etape_imputation():
    """Médiane pour les numériques, modalité la plus fréquente sinon.
    L'ordre des colonnes est conservé (NUM, ORD, BIN, NOM)."""
    return ColumnTransformer(
        [("num", SimpleImputer(strategy="median"), _idx(NUM)),
         ("cat", SimpleImputer(strategy="most_frequent"), _idx(ORD + BIN + NOM))],
        remainder="drop", verbose_feature_names_out=False)


def etape_encodage():
    """Mise à l'échelle des numériques et ordinales, binaires inchangées,
    indicatrices pour les nominales."""
    cats = [list(range(CARDINALITES[v])) for v in NOM]
    return ColumnTransformer(
        [("num", StandardScaler(), _idx(NUM + ORD)),
         ("bin", "passthrough", _idx(BIN)),
         ("nom", OneHotEncoder(categories=cats, handle_unknown="ignore",
                               sparse_output=False), _idx(NOM))],
        remainder="drop", verbose_feature_names_out=False)


def etape_encodage_nb():
    """Pour le bayésien naïf catégoriel : numériques discrétisées en
    quintiles, autres variables laissées sous forme de codes entiers."""
    return ColumnTransformer(
        [("num", KBinsDiscretizer(n_bins=N_CLASSES_NUM_NB, encode="ordinal",
                                  strategy="quantile"), _idx(NUM)),
         ("cat", FunctionTransformer(np.rint), _idx(ORD + BIN + NOM))],
        remainder="drop", verbose_feature_names_out=False)


def noms_sortie_encodage():
    """Noms des colonnes après encodage (même ordre que etape_encodage)."""
    noms = NUM + ORD + BIN
    for v in NOM:
        noms += [f"{v}={k}" for k in range(CARDINALITES[v])]
    return noms


def origine_de(nom_colonne):
    """Variable d'origine d'une colonne encodée (v024=3 -> v024)."""
    return ORIGINE.get(nom_colonne.split("=")[0], nom_colonne.split("=")[0])


def echantillonneur(strategie):
    if strategie == "smote":
        from imblearn.over_sampling import SMOTENC
        return SMOTENC(categorical_features=list(range(len(NUM), len(COLONNES))),
                       random_state=GRAINE)
    if strategie == "sous":
        from imblearn.under_sampling import RandomUnderSampler
        return RandomUnderSampler(random_state=GRAINE)
    return None


def chaine(modele, strategie, nb=False):
    """Chaîne complète, réestimée dans chaque pli de validation croisée."""
    from imblearn.pipeline import Pipeline
    etapes = [("imput", etape_imputation())]
    ech = echantillonneur(strategie)
    if ech is not None:
        etapes.append(("ech", ech))
    etapes.append(("encod", etape_encodage_nb() if nb else etape_encodage()))
    etapes.append(("clf", modele))
    return Pipeline(etapes)


# ---------------------------------------------------------------------
# 3. Les dix algorithmes, leurs grilles et les stratégies admises
# ---------------------------------------------------------------------
def _version_sklearn():
    return tuple(int(p) for p in sklearn.__version__.split(".")[:2])


def _logistique(**kw):
    from sklearn.linear_model import LogisticRegression
    if _version_sklearn() < (1, 8):
        kw.setdefault("penalty", "elasticnet")
    return LogisticRegression(solver="saga", max_iter=5000, **kw)


def lambda_vers_C(valeurs):
    return [1.0 / v for v in valeurs]


def algorithmes(ratio_classes):
    """Renvoie un dictionnaire nom -> description de l'algorithme.
    Chaque entrée donne : un constructeur (poids des classes ou non),
    la grille de recherche, les stratégies admises, le rang de simplicité."""
    from scipy.stats import loguniform, randint, uniform
    from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
    from sklearn.naive_bayes import CategoricalNB
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.svm import SVC
    from sklearn.tree import DecisionTreeClassifier

    A = {}
    A["Régression logistique"] = dict(
        cree=lambda poids: _logistique(class_weight="balanced" if poids else None,
                                       random_state=GRAINE),
        grille={"clf__C": loguniform(1e-2, 1e3),          # C = 1/lambda, lambda de 1e-3 à 1e2
                "clf__l1_ratio": [0.0, 0.25, 0.5, 0.75, 1.0]},
        strategies=["aucune", "poids", "smote", "sous"], simplicite=1)
    A["Naive Bayes"] = dict(
        cree=lambda poids: CategoricalNB(min_categories=[N_CLASSES_NUM_NB] * len(NUM)
                                         + [CARDINALITES[c] for c in ORD + BIN + NOM]),
        grille={"clf__alpha": uniform(0.1, 1.9)},
        strategies=["aucune", "smote", "sous"], simplicite=1, nb=True)
    A["KNN"] = dict(
        cree=lambda poids: KNeighborsClassifier(),
        grille={"clf__n_neighbors": randint(5, 102),
                "clf__weights": ["uniform", "distance"]},
        strategies=["aucune", "smote", "sous"], simplicite=3)
    A["SVM"] = dict(
        cree=lambda poids: SVC(kernel="rbf", probability=True, random_state=GRAINE,
                               class_weight="balanced" if poids else None),
        grille={"clf__C": loguniform(1e-2, 1e2), "clf__gamma": loguniform(1e-4, 1e0)},
        strategies=["aucune", "poids", "smote", "sous"], simplicite=4)
    A["Decision Tree"] = dict(
        cree=lambda poids: DecisionTreeClassifier(criterion="gini", random_state=GRAINE,
                                                  class_weight="balanced" if poids else None),
        grille={"clf__max_depth": randint(2, 9), "clf__min_samples_leaf": randint(10, 101)},
        strategies=["aucune", "poids", "smote", "sous"], simplicite=2)
    A["Random Forest"] = dict(
        cree=lambda poids: RandomForestClassifier(random_state=GRAINE, n_jobs=1,
                                                  class_weight="balanced" if poids else None),
        grille={"clf__n_estimators": randint(200, 1001),
                "clf__max_features": ["sqrt", 0.3, 0.4, 0.5],
                "clf__min_samples_leaf": randint(5, 51)},
        strategies=["aucune", "poids", "smote", "sous"], simplicite=6)
    A["AdaBoost"] = dict(
        cree=lambda poids: AdaBoostClassifier(
            estimator=DecisionTreeClassifier(max_depth=1, random_state=GRAINE,
                                             class_weight="balanced" if poids else None),
            random_state=GRAINE),
        grille={"clf__n_estimators": randint(50, 501),
                "clf__learning_rate": loguniform(1e-2, 1e0),
                "clf__estimator__max_depth": randint(1, 4)},
        strategies=["aucune", "poids", "smote", "sous"], simplicite=5)
    try:
        from xgboost import XGBClassifier
        A["XGBoost"] = dict(
            cree=lambda poids: XGBClassifier(
                eval_metric="logloss", tree_method="hist", n_jobs=1, random_state=GRAINE,
                scale_pos_weight=ratio_classes if poids else 1.0),
            grille={"clf__n_estimators": randint(100, 1001),
                    "clf__learning_rate": loguniform(1e-2, 2e-1),
                    "clf__max_depth": randint(2, 7),
                    "clf__subsample": uniform(0.6, 0.4),
                    "clf__colsample_bytree": uniform(0.6, 0.4),
                    "clf__gamma": loguniform(1e-3, 5e0),
                    "clf__reg_lambda": loguniform(1e-2, 1e2)},
            strategies=["aucune", "poids", "smote", "sous"], simplicite=7)
    except ImportError:
        print("ATTENTION : xgboost n'est pas installé, XGBoost est ignoré.")
    try:
        from lightgbm import LGBMClassifier
        A["LightGBM"] = dict(
            cree=lambda poids: LGBMClassifier(
                random_state=GRAINE, n_jobs=1, verbose=-1, subsample_freq=1,
                class_weight="balanced" if poids else None),
            grille={"clf__n_estimators": randint(100, 1001),
                    "clf__learning_rate": loguniform(1e-2, 2e-1),
                    "clf__max_depth": randint(2, 7),
                    "clf__num_leaves": randint(8, 65),
                    "clf__subsample": uniform(0.6, 0.4),
                    "clf__colsample_bytree": uniform(0.6, 0.4),
                    "clf__min_split_gain": loguniform(1e-3, 5e0),
                    "clf__reg_lambda": loguniform(1e-2, 1e2)},
            strategies=["aucune", "poids", "smote", "sous"], simplicite=7)
    except ImportError:
        print("ATTENTION : lightgbm n'est pas installé, LightGBM est ignoré.")
    try:
        from catboost import CatBoostClassifier
        A["CatBoost"] = dict(
            cree=lambda poids: CatBoostClassifier(
                random_seed=GRAINE, verbose=0, thread_count=1, allow_writing_files=False,
                auto_class_weights="Balanced" if poids else None),
            grille={"clf__iterations": randint(100, 1001),
                    "clf__learning_rate": loguniform(1e-2, 2e-1),
                    "clf__depth": randint(4, 9),
                    "clf__l2_leaf_reg": loguniform(1e0, 1e1)},
            strategies=["aucune", "poids", "smote", "sous"], simplicite=7)
    except ImportError:
        print("ATTENTION : catboost n'est pas installé, CatBoost est ignoré.")
    return A


ENSEMBLES = ["Random Forest", "AdaBoost", "XGBoost", "LightGBM", "CatBoost"]
CODES_ALGOS = {"Régression logistique": "RL", "Naive Bayes": "NB", "KNN": "KNN", "SVM": "SVM",
               "Decision Tree": "DT", "Random Forest": "RF", "AdaBoost": "ADA",
               "XGBoost": "XGB", "LightGBM": "LGBM", "CatBoost": "CAT"}
NOM_STRATEGIE = {"aucune": "Aucune correction (seuil ajusté)", "poids": "Pondération des classes",
                 "smote": "SMOTE-NC", "sous": "Sous-échantillonnage aléatoire"}


def nom_fichier(algo, strategie):
    sans_accents = (algo.replace("é", "e").replace("ï", "i").replace(" ", "_"))
    return DOSSIER_MOD / f"{sans_accents}__{strategie}.joblib"


# ---------------------------------------------------------------------
# 4. Métriques
# ---------------------------------------------------------------------
def seuil_youden(y, p):
    fpr, tpr, seuils = roc_curve(y, p)
    j = np.argmax(tpr - fpr)
    return float(min(seuils[j], 1.0))


def metriques_seuil(y, p, s):
    pred = (p >= s).astype(int)
    vp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    vn = int(((pred == 0) & (y == 0)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    rappel = vp / (vp + fn) if vp + fn else np.nan
    spec = vn / (vn + fp) if vn + fp else np.nan
    prec = vp / (vp + fp) if vp + fp else np.nan
    f1 = 2 * prec * rappel / (prec + rappel) if prec and rappel else np.nan
    return dict(VP=vp, FP=fp, VN=vn, FN=fn, rappel=rappel, specificite=spec,
                precision=prec, F1=f1)


def taux_capture(y, p, q, w=None):
    """Part des décrocheurs parmi les q x 100 % d'enfants jugés les plus à risque."""
    ordre = np.argsort(-p, kind="stable")
    k = int(np.ceil(q * len(p)))
    choisis = ordre[:k]
    if w is None:
        return y[choisis].sum() / y.sum()
    return (w[choisis] * y[choisis]).sum() / (w * y).sum()


def calibration(y, p):
    """Pente et ordonnée à l'origine de calibration, rapport observé/attendu."""
    from sklearn.linear_model import LogisticRegression
    eps = 1e-6
    logit = np.log(np.clip(p, eps, 1 - eps) / (1 - np.clip(p, eps, 1 - eps)))
    m = LogisticRegression(C=1e6, max_iter=1000).fit(logit.reshape(-1, 1), y)
    pente = float(m.coef_[0][0])
    # ordonnée « calibration-in-the-large » : décalage avec pente fixée à 1
    from scipy.optimize import minimize_scalar
    def nll(a):
        q = 1 / (1 + np.exp(-(a + logit)))
        q = np.clip(q, eps, 1 - eps)
        return -np.sum(y * np.log(q) + (1 - y) * np.log(1 - q))
    a = float(minimize_scalar(nll, bounds=(-5, 5), method="bounded").x)
    return dict(pente=pente, ordonnee=a, obs_sur_att=float(y.mean() / p.mean()))


def table_calibration(y, p, n_groupes=10):
    groupes = pd.qcut(pd.Series(p).rank(method="first"), n_groupes, labels=False)
    t = pd.DataFrame({"g": groupes, "p": p, "y": y}).groupby("g").agg(
        n=("y", "size"), risque_predit=("p", "mean"), proportion_observee=("y", "mean"))
    return t.reset_index(drop=True)


def toutes_metriques(y, p, s, w=None):
    r = dict(AUC_ROC=roc_auc_score(y, p), AUC_PR=average_precision_score(y, p),
             Brier=brier_score_loss(y, p))
    r.update(metriques_seuil(y, p, s))
    for q in (0.10, 0.20, 0.30):
        r[f"capture_{int(q * 100)}"] = taux_capture(y, p, q)
    r.update(calibration(y, p))
    if w is not None:
        r["AUC_ROC_pond"] = roc_auc_score(y, p, sample_weight=w)
        r["AUC_PR_pond"] = average_precision_score(y, p, sample_weight=w)
        r["Brier_pond"] = brier_score_loss(y, p, sample_weight=w)
        r["capture_20_pond"] = taux_capture(y, p, 0.20, w)
    return r


# ---------------------------------------------------------------------
# 5. Bootstrap des grappes (algorithme 4 du chapitre 2)
# ---------------------------------------------------------------------
def indices_bootstrap(grappes, n_boot=None, graine=GRAINE):
    """Liste de tableaux d'indices : tirage avec remise des grappes."""
    n_boot = n_boot or N_BOOT
    rng = np.random.default_rng(graine)
    uniques = np.unique(grappes)
    lignes = {g: np.where(grappes == g)[0] for g in uniques}
    tirages = []
    for _ in range(n_boot):
        choix = rng.choice(uniques, size=len(uniques), replace=True)
        tirages.append(np.concatenate([lignes[g] for g in choix]))
    return tirages


def ic_bootstrap(fonction, tirages):
    """IC percentile à 95 % d'une statistique calculée sur chaque tirage."""
    vals = []
    for idx in tirages:
        try:
            vals.append(fonction(idx))
        except ValueError:      # tirage sans aucun décrocheur
            continue
    vals = np.array(vals, dtype=float)
    vals = vals[~np.isnan(vals)]
    if len(vals) == 0:
        return np.nan, np.nan
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def sauver_json(obj, nom):
    with open(DOSSIER_RES / nom, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=float)


def lire_json(nom):
    with open(DOSSIER_RES / nom, encoding="utf-8") as f:
        return json.load(f)


def chronometre():
    debut = time.time()
    return lambda: f"{(time.time() - debut) / 60:.1f} min"
