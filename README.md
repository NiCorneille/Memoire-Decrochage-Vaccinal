# << Modélisation prédictive du risque de décrochage vaccinal chez les enfants de 12 à 35 mois en milieu rural au Burundi par Machine Learning >>

Mémoire de Master II en Statistique Appliquée et Informatique Décisionnelle,
Institut de Statistique Appliquée (ISTA), Université du Burundi, année académique 2025-2026

- **Auteur :** Corneille NIYIBITANGA
- **Directeur :** Dr Aristide NDAYIKENGURUKIYE

## Objectif

Construire, comparer et interpréter plusieurs modèles d'apprentissage automatique capables d'identifier les enfants de 12 à 35 mois à risque de décrochage vaccinal dans les zones rurales du Burundi. Les données utilisées sont celles de la troisième Enquête Démographique et de Santé (EDSB-III, 2016-2017).

**Variable cible (décrochage adapté à l'âge).** Parmi les enfants ayant reçu Penta1, un enfant a décroché s'il n'a pas reçu Penta3 ou le VAR1, ou, à partir de 24 mois, s'il n'a pas reçu le VAR2.

## Organisation du dépôt

| Élément | Contenu | État |
|---|---|---|
| `Scripts/01_construction_cible.py` | Sélection de la population (enfants vivants, ruraux, 12-35 mois, ayant reçu Penta1) et construction de la variable cible | Fait |
| `Scripts/02_analyse_descriptive.py` | Statistiques pondérées, intervalles de confiance, tests de Rao-Scott (chapitre 3) | Fait |
| `Scripts/03_preparation.py` | Prétraitement et partition apprentissage/test groupée par grappe | À faire |
| `Scripts/04_modelisation.py` | Entraînement et réglage des algorithmes | À faire |
| `Scripts/05_evaluation.py` | Évaluation sur l'échantillon de test | À faire |
| `Scripts/06_interpretation.py` | Valeurs de Shapley et importance des variables | À faire |
| `resultats/` | Tableaux et figures produits par les scripts | En cours |

## Données

Les données de l'EDSB-III ne sont pas incluses dans ce dépôt car le programme DHS en interdit la redistribution. Si elles sont nécessaires, il faudra me le dire.

## Exécution

```bash
pip install -r requirements.txt
cd scripts
python 01_construction_cible.py
python 02_analyse_descriptive.py
```

## Avancement des traitements

| Étape | État |
|---|---|
| Construction de la population et de la variable cible | Fait |
| Analyse descriptive pondérée | Fait |
| Préparation des données pour l'apprentissage | À faire |
| Modélisation, évaluation et interprétation | À faire |

