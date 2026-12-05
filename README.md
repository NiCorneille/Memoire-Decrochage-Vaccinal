# Modélisation prédictive du risque de décrochage vaccinal chez les enfants de 12 à 35 mois en milieu rural au Burundi par Machine Learning

Mémoire de Master II en Statistique Appliquée et Informatique Décisionnelle
Institut de Statistique Appliquée (ISTA), Université du Burundi, année académique 2025-2026

- **Auteur :** Corneille NIYIBITANGA
- **Directeur :** Dr Aristide NDAYIKENGURUKIYE

## Objectif

Construire, comparer et interpréter plusieurs modèles d'apprentissage automatique capables d'identifier les enfants de 12 à 35 mois à risque de décrochage vaccinal dans les zones rurales du Burundi. Les données utilisées sont celles de la troisième Enquête Démographique et de Santé (EDSB-III, 2016-2017).

**Variable cible (décrochage adapté à l'âge).** Parmi les enfants ayant reçu Penta1, un enfant a décroché s'il n'a pas reçu Penta3 ou le VAR1, ou, à partir de 24 mois, s'il n'a pas reçu le VAR2.

## Organisation du dépôt

| Élément | Contenu | État |
|---|---|---|
| `scripts/01_construction_cible.py` | Sélection de la population (enfants vivants, ruraux, 12-35 mois, ayant reçu Penta1) et construction de la variable cible | Fait |
| `scripts/02_analyse_descriptive.py` | Statistiques pondérées, intervalles de confiance, tests de Rao-Scott (chapitre 3) | Fait |
| `scripts/03_preparation.py` | Prétraitement et partition apprentissage/test groupée par grappe | À venir |
| `scripts/04_modelisation.py` | Entraînement et réglage des algorithmes | À venir |
| `scripts/05_evaluation.py` | Évaluation sur l'échantillon de test | À venir |
| `scripts/06_interpretation.py` | Valeurs de Shapley et importance des variables | À venir |
| `resultats/` | Tableaux et figures produits par les scripts | En cours |

## Données

Les données de l'EDSB-III ne sont **pas** incluses dans ce dépôt : le programme DHS en interdit la redistribution. Pour reproduire les traitements :

1. Demander l'accès aux données du Burundi (enquête 2016-2017) sur <https://dhsprogram.com/data/>.
2. Télécharger le fichier des enfants (*Children's Recode*) au format Stata, `BUKR71FL.DTA`.
3. Placer ce fichier dans le dossier `scripts/`, à côté des scripts (il est exclu du suivi Git par le fichier `.gitignore`).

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
| Préparation des données pour l'apprentissage | À venir |
| Modélisation, évaluation et interprétation | À venir |

Échéance : **28 décembre 2026**
