"""
Chapitre 4, étape 1 : partition des données, réglage des hyperparamètres
des dix algorithmes par validation croisée groupée, choix du seuil de
Youden et sélection du modèle optimal (algorithme 2 du chapitre 2).

Entrée  : dataset_final_decrochage.csv (produit par 01_construction_cible.py)
Sorties : resultats/partition.json        indices apprentissage / test
          resultats/cv_resultats.csv       performances de validation croisée
                                           des 38 couples algorithme x stratégie
          resultats/selection.json         modèle optimal et règle appliquée
          resultats/journal_04.txt         journal à renvoyer pour la rédaction
          modeles/*.joblib                 modèles réentraînés (usage local)

"""
import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import RandomizedSearchCV

import time
from commun import (CODES_ALGOS, GRAINE, N_ITER, N_PLIS, NOM_STRATEGIE, Journal, algorithmes,
                    charger, chaine, chronometre, nom_fichier, partition, plis_cv,
                    sauver_json, seuil_youden)

J = Journal("journal_04.txt")
temps_total = chronometre()

# ---------------------------------------------------------------------
# 1. Données et partition
# ---------------------------------------------------------------------
X, y, grappes, poids, strate, info, _ = charger()
app, test = partition(y, grappes, strate)
sauver_json({"apprentissage": app.tolist(), "test": test.tolist()}, "partition.json")

J.titre("1. PARTITION DES DONNÉES")
J(f"Échantillon total     : {len(y)} enfants, {y.sum()} décrocheurs ({100 * y.mean():.1f} %), "
  f"{len(np.unique(grappes))} grappes")
for nom, idx in [("Apprentissage", app), ("Test", test)]:
    J(f"{nom:<14}: {len(idx)} enfants ({100 * len(idx) / len(y):.1f} %), "
      f"{y[idx].sum()} décrocheurs ({100 * y[idx].mean():.1f} %), "
      f"{len(np.unique(grappes[idx]))} grappes")
    for t in ["12-23 mois", "24-35 mois"]:
        m = info["tranche_age"].values[idx] == t
        J(f"   {t} : {m.sum()} enfants, décrochage {100 * y[idx][m].mean():.1f} %")
commun_grappes = set(grappes[app]) & set(grappes[test])
J(f"Grappes communes aux deux échantillons : {len(commun_grappes)} (doit être 0)")
J("\nCorrespondance province -> zone (vérifier) :")
for (p, z), n in info.groupby(["province", "zone"]).size().items():
    J(f"   {p:<20} -> {z:<12} ({n} enfants)")
if (info["zone"] == "Autre").any():
    J("ATTENTION : des provinces ne sont rattachées à aucune zone. Corriger le "
      "dictionnaire ZONES de commun.py avec les noms ci-dessus.")

Xa, ya, ga = X.iloc[app].reset_index(drop=True), y[app], grappes[app]
plis = plis_cv(ya, ga)
ratio = (ya == 0).sum() / (ya == 1).sum()
J(f"\nRatio de déséquilibre dans l'apprentissage : {ratio:.2f}")

# ---------------------------------------------------------------------
# 2. Réglage des 38 couples algorithme x stratégie
# ---------------------------------------------------------------------
J.titre("2. VALIDATION CROISÉE (5 plis groupés, recherche aléatoire, "
        f"{N_ITER} tirages par couple)")
ALGOS = algorithmes(ratio)
lignes = []
for algo, spec in ALGOS.items():
    for strat in spec["strategies"]:
        t = chronometre()
        modele = spec["cree"](strat == "poids")
        pipe = chaine(modele, strat, nb=spec.get("nb", False))
        recherche = RandomizedSearchCV(
            pipe, spec["grille"], n_iter=N_ITER, scoring="roc_auc", cv=plis,
            n_jobs=-1, random_state=GRAINE, refit=False, error_score=np.nan)
        recherche.fit(Xa, ya)
        res = pd.DataFrame(recherche.cv_results_)
        meilleur = int(np.nanargmax(res["mean_test_score"].values))
        params = res["params"].iloc[meilleur]

        # Prédictions hors pli de la meilleure combinaison (même découpage)
        pipe_best = clone(pipe).set_params(**params)
        p_oof = np.zeros(len(ya))
        for tr, va in plis:
            m = clone(pipe_best).fit(Xa.iloc[tr], ya[tr])
            p_oof[va] = m.predict_proba(Xa.iloc[va])[:, 1]
        auc_plis = [roc_auc_score(ya[va], p_oof[va]) for _, va in plis]
        seuil = seuil_youden(ya, p_oof)

        # Réentraînement sur tout l'échantillon d'apprentissage (temps mesuré)
        debut = time.perf_counter()
        final = clone(pipe_best).fit(Xa, ya)
        t_app = time.perf_counter() - debut
        # Temps de réponse : prédiction du risque de 1 000 enfants (moyenne de 5 répétitions)
        lot = Xa.sample(n=1000, replace=len(Xa) < 1000, random_state=GRAINE)
        debut = time.perf_counter()
        for _ in range(5):
            final.predict_proba(lot)
        t_pred = (time.perf_counter() - debut) / 5 * 1000
        joblib.dump({"modele": final, "seuil": seuil, "params": params,
                     "algo": algo, "strategie": strat}, nom_fichier(algo, strat))

        ligne = dict(algorithme=algo, strategie=strat,
                     AUC_ROC_cv=np.mean(auc_plis), AUC_ROC_cv_et=np.std(auc_plis),
                     AUC_PR_cv=average_precision_score(ya, p_oof),
                     Brier_cv=brier_score_loss(ya, p_oof),
                     risque_moyen_predit=p_oof.mean(), seuil_youden=seuil,
                     simplicite=spec["simplicite"],
                     temps_apprentissage_s=t_app, temps_prediction_1000_ms=t_pred,
                     parametres=str({k.replace("clf__", ""): (round(float(v), 5) if isinstance(v, float)
                                                     else int(v) if isinstance(v, (int, np.integer)) else v)
                                     for k, v in params.items()}),
                     duree=t())
        lignes.append(ligne)
        J(f"{algo:<22} {NOM_STRATEGIE[strat]:<34} AUC = {ligne['AUC_ROC_cv']:.3f} "
          f"(ET {ligne['AUC_ROC_cv_et']:.3f})  AUC-PR = {ligne['AUC_PR_cv']:.3f}  "
          f"Brier = {ligne['Brier_cv']:.4f}  seuil = {seuil:.3f}  [{ligne['duree']}]  "
          f"apprentissage = {t_app:.2f} s ; prédiction de 1 000 enfants = {t_pred:.1f} ms")

cv = pd.DataFrame(lignes)
cv.to_csv("resultats/cv_resultats.csv", index=False, encoding="utf-8")

# ---------------------------------------------------------------------
# 3. Meilleure stratégie par algorithme et sélection du modèle optimal
# ---------------------------------------------------------------------
J.titre("3. MEILLEURE CONFIGURATION DE CHAQUE ALGORITHME (AUC de validation croisée)")
meilleurs = cv.loc[cv.groupby("algorithme")["AUC_ROC_cv"].idxmax()].sort_values(
    "AUC_ROC_cv", ascending=False)
for _, r in meilleurs.iterrows():
    J(f"{r.algorithme:<22} {NOM_STRATEGIE[r.strategie]:<34} AUC = {r.AUC_ROC_cv:.3f}  "
      f"Brier = {r.Brier_cv:.4f}  paramètres : {r.parametres}")

J.titre("TEMPS DE RÉPONSE (configuration retenue de chaque algorithme)")
with open("resultats/temps_reponse.tex", "w", encoding="utf-8") as ft:
    ft.write("% Temps de réponse produits par 04_modelisation.py : copier ce fichier à côté de memoire.tex\n")
    for _, r in meilleurs.iterrows():
        code = CODES_ALGOS[r.algorithme]
        a_s = f"{r.temps_apprentissage_s:.2f}".replace(".", ",")
        p_ms = f"{r.temps_prediction_1000_ms:.1f}".replace(".", ",")
        ft.write(f"\\expandafter\\def\\csname tpsA{code}\\endcsname{{{a_s}}}\n")
        ft.write(f"\\expandafter\\def\\csname tpsP{code}\\endcsname{{{p_ms}}}\n")
        J(f"   {r.algorithme:<22} apprentissage = {r.temps_apprentissage_s:8.2f} s   "
          f"prédiction de 1 000 enfants = {r.temps_prediction_1000_ms:8.1f} ms")

J.titre("4. SÉLECTION DU MODÈLE OPTIMAL (règle fixée au chapitre 2)")
classe = cv.sort_values("AUC_ROC_cv", ascending=False).reset_index(drop=True)
auc_max = classe.loc[0, "AUC_ROC_cv"]
candidats = classe[classe["AUC_ROC_cv"] >= auc_max - 0.01].copy()
J(f"AUC maximale : {auc_max:.3f}. Couples à moins de 0,01 : {len(candidats)}")
for _, r in candidats.iterrows():
    J(f"   {r.algorithme:<22} {NOM_STRATEGIE[r.strategie]:<34} AUC = {r.AUC_ROC_cv:.3f}  "
      f"Brier = {r.Brier_cv:.4f}  simplicité = {r.simplicite}")
# calibration comparable : Brier à moins de 0,001 du meilleur Brier des candidats
brier_min = candidats["Brier_cv"].min()
bien_calibres = candidats[candidats["Brier_cv"] <= brier_min + 0.001]
choix = bien_calibres.sort_values(["simplicite", "Brier_cv", "AUC_ROC_cv"],
                                  ascending=[True, True, False]).iloc[0]
J(f"Meilleur score de Brier parmi eux : {brier_min:.4f} ; "
  f"calibration comparable (écart <= 0,001) : {len(bien_calibres)} couple(s)")
J(f"\nMODÈLE OPTIMAL : {choix.algorithme} - {NOM_STRATEGIE[choix.strategie]}")
J(f"   AUC-ROC de validation croisée = {choix.AUC_ROC_cv:.3f} ; Brier = {choix.Brier_cv:.4f} ; "
  f"seuil de Youden = {choix.seuil_youden:.3f}")
J(f"   Paramètres : {choix.parametres}")

sauver_json({"algorithme": choix.algorithme, "strategie": choix.strategie,
             "meilleure_config": {r.algorithme: r.strategie for _, r in meilleurs.iterrows()}},
            "selection.json")
J(f"\nDurée totale : {temps_total()}")
