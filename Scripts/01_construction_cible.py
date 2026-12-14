# -*- coding: utf-8 -*-
"""
01_construction_cible.py
-------------------------------------
Construit la variable cible principale du mémoire : le DÉCROCHAGE VACCINAL
ADAPTÉ À L'ÂGE (définition D du chapitre 2, équation 2.1).

Population : enfants vivants, ruraux, de 12 à 35 mois, ayant reçu Penta1.
Cible      : decrochage = 1 si Penta1 reçu ET
                 (Penta3 non reçu OU VAR1 non reçu OU (âge >= 24 mois ET VAR2 non reçu))
             decrochage = 0 sinon.

Analyses de sensibilité (colonnes supplémentaires) :
  cible_B_penta3      = Penta1 -> Penta3
  cible_C_var1        = Penta1 -> VAR1
  cible_A_incomplete  = vaccination de base incomplète (au moins une des 8 doses manquante)

Entrée  : BUKR71FL.DTA (fichier KR brut, dans le même dossier ; non modifié)
Sortie  : dataset_final_decrochage.csv
"""

from pathlib import Path
import numpy as np
import pandas as pd

CHEMIN_KR = "BUKR71FL.DTA"
SORTIE = "dataset_final_decrochage.csv"

# Variables explicatives (identiques aux scripts 01 / 01b)
EXPLICATIVES = ["b4", "b19", "bord", "m18", "v012", "v106", "v501", "v714",
                "v158", "v159", "v190", "v136", "v113", "v116", "v119", "v024",
                "v467b", "v467c", "v467d", "m14", "m15", "m3a"]
DESIGN = ["v001", "v022", "v005"]          # grappe, strate, poids

# Doses utilisées (codes DHS-7 : 0 = non ; 1, 2, 3 = reçu ; 8 = ne sait pas)
DOSES = {"Penta1": "h3", "Penta3": "h7", "VAR1": "h9", "VAR2": "h9a"}
# Doses supplémentaires, utilisées seulement pour la cible A (vaccination de base)
DOSES_BASE = {"BCG": "h2", "Polio1": "h4", "Polio2": "h6", "Polio3": "h8", "Penta2": "h5"}
RECU = {1, 2, 3}
NSP = {8}

# ---------------------------------------------------------------------
# 1. Lecture (codes numériques, sans conversion en libellés)
# ---------------------------------------------------------------------
cols = list(dict.fromkeys(EXPLICATIVES + DESIGN + list(DOSES.values())
                          + list(DOSES_BASE.values()) + ["b5", "v025"]))
kr = pd.read_stata(CHEMIN_KR, convert_categoricals=False)
print("Fichier KR complet :", kr.shape)

manquantes = [c for c in cols if c not in kr.columns]
if manquantes:
    print("ATTENTION - variables absentes du fichier :", manquantes)
    if "h9a" in manquantes:
        print("  -> h9a (VAR2) absente : vérifier le dictionnaire (nom éventuel h9a, s...) "
              "avant de continuer.")
kr = kr[[c for c in cols if c in kr.columns]].copy()

# ---------------------------------------------------------------------
# 2. Population : vivants, ruraux, 12-35 mois
# ---------------------------------------------------------------------
pop = kr[(kr["b5"] == 1) & (kr["v025"] == 2) & (kr["b19"].between(12, 35))].copy()
print("Enfants ruraux vivants de 12-35 mois :", len(pop))

# ---------------------------------------------------------------------
# 3. Statut de chaque dose : 1 = reçue, 0 = non reçue, NaN = indéterminé
# ---------------------------------------------------------------------
def statut(serie):
    s = pd.Series(np.nan, index=serie.index)
    s[serie.isin(RECU)] = 1
    s[serie == 0] = 0
    s[serie.isin(NSP)] = np.nan
    return s

for dose, var in {**DOSES, **DOSES_BASE}.items():
    if var in pop.columns:
        pop[dose] = statut(pop[var])

# ---------------------------------------------------------------------
# 4. Restriction aux enfants ayant reçu Penta1
# ---------------------------------------------------------------------
n_avant = len(pop)
pop = pop[pop["Penta1"] == 1].copy()
print(f"Exclus (Penta1 non reçu ou indéterminé) : {n_avant - len(pop)}")
print("Enfants ayant reçu Penta1 :", len(pop))

# ---------------------------------------------------------------------
# 5. Construction de la cible principale (définition D)
# ---------------------------------------------------------------------
age24 = pop["b19"] >= 24
manque_p3 = pop["Penta3"] == 0
manque_v1 = pop["VAR1"] == 0
manque_v2 = (pop["VAR2"] == 0) & age24

indet = pop["Penta3"].isna() | pop["VAR1"].isna() | (age24 & pop["VAR2"].isna())
print("Statut indéterminé (ne sait pas) pour Penta3, VAR1 ou VAR2 exigé :", int(indet.sum()), "-> exclus")
pop = pop[~indet].copy()

age24 = pop["b19"] >= 24
pop["decrochage"] = ((pop["Penta3"] == 0) | (pop["VAR1"] == 0) |
                     (age24 & (pop["VAR2"] == 0))).astype(int)

# Cibles de sensibilité
pop["cible_B_penta3"] = (pop["Penta3"] == 0).astype(int)
pop["cible_C_var1"] = (pop["VAR1"] == 0).astype(int)

# Cible A : vaccination de base incomplète (au moins une des 8 doses manquante :
# BCG, Penta1-3, Polio1-3, VAR1). Convention des rapports EDS : une dose
# « ne sait pas » (code 8) est comptée comme non reçue.
BASE8 = ["BCG", "Penta1", "Penta2", "Penta3", "Polio1", "Polio2", "Polio3", "VAR1"]
recu8 = pop[BASE8].fillna(0).eq(1)
pop["cible_A_incomplete"] = (~recu8.all(axis=1)).astype(int)
seule_polio3 = (~recu8["Polio3"]) & recu8.drop(columns="Polio3").all(axis=1)
print("Cible A : enfants incomplets dont seule la Polio3 manque :", int(seule_polio3.sum()))

# ---------------------------------------------------------------------
# 6. Bilan
# ---------------------------------------------------------------------
w = pop["v005"] / 1e6
def prev(col):
    brute = 100 * pop[col].mean()
    ponderee = 100 * np.average(pop[col], weights=w)
    return brute, ponderee

print("\nRépartition de la cible principale (0 = n'a pas décroché, 1 = a décroché) :")
print(pop["decrochage"].value_counts().sort_index())
for col, nom in [("decrochage", "Décrochage adapté à l'âge (D)"),
                 ("cible_B_penta3", "Penta1 -> Penta3 (B)"),
                 ("cible_C_var1", "Penta1 -> VAR1 (C)"),
                 ("cible_A_incomplete", "Vaccination de base incomplète (A)")]:
    b, p = prev(col)
    print(f"  {nom:35s} : brute {b:5.1f} %  | pondérée {p:5.1f} %")

print("\nDétail par tranche d'âge :")
pop["tranche_age"] = np.where(pop["b19"] >= 24, "24-35 mois", "12-23 mois")
print(pop.groupby("tranche_age")["decrochage"].agg(["count", "sum", "mean"]).round(3))

print("\nCauses du décrochage (un enfant peut en cumuler plusieurs) :")
print("  Penta3 manquant :", int((pop["Penta3"] == 0).sum()))
print("  VAR1 manquant   :", int((pop["VAR1"] == 0).sum()))
print("  VAR2 manquant (24-35 mois) :", int(((pop["VAR2"] == 0) & (pop["b19"] >= 24)).sum()))

# ---------------------------------------------------------------------
# 7. Export
# ---------------------------------------------------------------------
sortie = pop[DESIGN + EXPLICATIVES + ["decrochage", "cible_B_penta3", "cible_C_var1",
                                     "cible_A_incomplete"]]
sortie.to_csv(SORTIE, index=False)
print(f"\nJeu final enregistré : {SORTIE}  ->  {sortie.shape[0]} lignes, {sortie.shape[1]} colonnes")
