# Modélisation prédictive du risque de décrochage vaccinal chez les enfants âgés de 12 à 35 mois en milieu rural au Burundi par une approche d'intelligence artificielle explicable

Mémoire de Master II en Statistique Appliquée et Informatique Décisionnelle
Institut de Statistique Appliquée (ISTA), Université du Burundi, année académique 2025-2026

- **Auteur :** Corneille NIYIBITANGA
- **Directeur :** Dr Aristide NDAYIKENGURUKIYE

Ce dépôt contient les traitements des données réalisés pour le mémoire.

## Objectif

Prédire le risque de décrochage vaccinal des enfants ruraux de 12 à 35 mois à partir de la troisième Enquête Démographique et de Santé du Burundi (EDSB-III, 2016-2017). Le travail comprend trois volets :

- comparer dix algorithmes ;
- expliquer les prédictions du modèle retenu par les valeurs de Shapley ;
- restituer les résultats dans des tableaux de bord.

**Variable cible (décrochage adapté à l'âge).** Elle concerne les enfants ayant reçu Penta1. Un enfant a décroché s'il n'a pas reçu Penta3 ou le VAR1, ou, à partir de 24 mois, s'il n'a pas reçu le VAR2.

**Algorithmes comparés :**

- régression logistique pénalisée (elastic net) ;
- Naive Bayes ;
- KNN ;
- SVM ;
- Decision Tree ;
- Random Forest ;
- AdaBoost ;
- XGBoost ;
- LightGBM ;
- CatBoost.

Chaque algorithme est associé à quatre stratégies de traitement du déséquilibre des classes.

## Organisation du dépôt

| Script | Rôle | Chapitre |
|---|---|---|
| `scripts/01_construction_cible.py` | Sélection de la population (enfants vivants, ruraux, de 12 à 35 mois, ayant reçu Penta1), puis construction de la variable cible et des cibles de sensibilité | II |
| `scripts/02_analyse_descriptive.py` | Prévalences pondérées, intervalles de confiance et tests de Rao-Scott | III |
| `scripts/03_tableaux_de_bord.py` | Tableaux de bord de l'analyse exploratoire | III |
| `scripts/commun.py` | Fonctions communes aux scripts 04 à 08 : chargement, prétraitement, algorithmes, partition par grappe, métriques, bootstrap | IV |
| `scripts/04_modelisation.py` | Partition apprentissage/test groupée par grappe, réglage des hyperparamètres par validation croisée, seuil de Youden, sélection du modèle et temps de réponse | IV |
| `scripts/05_evaluation.py` | Évaluation sur l'échantillon de test, tests des hypothèses H1, H2 et H4, calibration, taux de capture et analyses de sensibilité | IV |
| `scripts/06_explication.py` | Valeurs de Shapley (TreeSHAP), importance par permutation et explications individuelles | IV |
| `scripts/07_tableaux_de_bord_ch4.py` | Tableaux de bord des résultats : fiabilité du modèle, explication et ciblage | IV |
| `scripts/08_essaim_shap.py` | Graphique en essaim des valeurs de Shapley, en français | IV |

## Données

Les données de l'EDSB-III ne sont **pas** incluses dans ce dépôt, car le programme DHS en interdit la redistribution. Pour reproduire les traitements :

1. Demander l'accès aux données du Burundi (enquête 2016-2017) sur <https://dhsprogram.com/data/>.
2. Télécharger le fichier des enfants (*Children's Recode*) au format Stata : `BUKR71FL.DTA`.
3. Placer ce fichier dans le dossier `scripts/`, à côté des scripts.

Le fichier `.gitignore` exclut du suivi Git :

- les données ;
- le fichier d'analyse produit par le script 01 ;
- les modèles entraînés (`modeles/`) ;
- les sorties individuelles (`resultats/prive/`), c'est-à-dire les prédictions et les valeurs de Shapley par enfant.

## Exécution

```bash
pip install -r requirements.txt
cd scripts
python 01_construction_cible.py
python 02_analyse_descriptive.py
python 03_tableaux_de_bord.py
python 04_modelisation.py        
python 05_evaluation.py
python 06_explication.py
python 07_tableaux_de_bord_ch4.py resultats
python 08_essaim_shap.py
```

Les scripts doivent être lancés dans cet ordre. Ils écrivent leurs résultats agrégés dans `resultats/` et les tableaux de bord dans `figures/`. La graine aléatoire est fixée, ce qui rend les résultats reproductibles. L'exécution complète des scripts 04 et 05 prend environ une demi-heure sur un ordinateur portable.

## Principaux résultats

- **Décrochage :** il touche 14,6 % des enfants ruraux ayant reçu Penta1 (IC à 95 % : 13,3-16,0) :
  - 6,6 % avant 24 mois et 23,6 % après ;
  - de 5,4 % à 28,0 % selon la province.
- **Modèle retenu :** Random Forest sans correction du déséquilibre, avec une AUC de 0,700 [0,650 ; 0,747] sur l'échantillon de test. Sa calibration est très bonne (rapport observé/attendu de 0,99).
- **Variables les plus contributives :** âge de l'enfant, province, consultations prénatales, source d'eau et lieu d'accouchement.
- **Ciblage :** en suivant 30 % des enfants jugés les plus à risque, on repère 49,6 % des enfants qui décrochent.

## Avancement des traitements

| Étape | État |
|---|---|
| Construction de la population et de la variable cible | Fait |
| Analyse descriptive pondérée et tableaux de bord | Fait |
| Partition, réglage et comparaison des dix algorithmes | Fait |
| Évaluation sur l'échantillon de test et analyses de sensibilité | Fait |
| Explication des prédictions (valeurs de Shapley) | Fait |
| Tableaux de bord des résultats | Fait |

