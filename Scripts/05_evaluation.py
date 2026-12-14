"""
Chapitre 4, étape 2 : évaluation unique sur l'échantillon de test.
  - performances des dix algorithmes (meilleure configuration de chacun)
  - intervalles de confiance par bootstrap des grappes (algorithme 4)
  - H1 : modèle retenu contre un modèle fondé sur l'âge et la province
  - H2 : chaque méthode d'ensemble contre la régression logistique
  - H4 : stabilité des performances par sous-groupe et par zone
  - calibration, taux de capture (algorithme 3), analyses de sensibilité
"""
import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, precision_recall_curve,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from commun import (DOSSIER_PRIVE, ENSEMBLES, GRAINE, NOM_STRATEGIE, Journal,
                    algorithmes, chaine, charger, chronometre, ic_bootstrap,
                    indices_bootstrap, lire_json, nom_fichier, plis_cv,
                    table_calibration, taux_capture, toutes_metriques)

J = Journal("journal_05.txt")
temps_total = chronometre()

X, y, grappes, poids, strate, info, df = charger()
part = lire_json("partition.json")
app, test = np.array(part["apprentissage"]), np.array(part["test"])
sel = lire_json("selection.json")
Xa, ya = X.iloc[app], y[app]
Xt, yt, gt, wt, it = X.iloc[test], y[test], grappes[test], poids[test], info.iloc[test]
tirages = indices_bootstrap(gt)
J(f"Échantillon de test : {len(yt)} enfants, {yt.sum()} décrocheurs, "
  f"{len(np.unique(gt))} grappes ; {len(tirages)} tirages bootstrap")

# ---------------------------------------------------------------------
# 1. Prédictions sur le test (meilleure configuration de chaque algorithme)
# ---------------------------------------------------------------------
modeles, pred, seuils = {}, {}, {}
for algo, strat in sel["meilleure_config"].items():
    obj = joblib.load(nom_fichier(algo, strat))
    modeles[algo] = obj
    pred[algo] = obj["modele"].predict_proba(Xt)[:, 1]
    seuils[algo] = obj["seuil"]
retenu = sel["algorithme"]
obj_ret = joblib.load(nom_fichier(retenu, sel["strategie"]))
NOM_RETENU = f"{retenu} (retenu)"
pred[NOM_RETENU] = obj_ret["modele"].predict_proba(Xt)[:, 1]
seuils[NOM_RETENU] = obj_ret["seuil"]

# Modèle de référence de H1 : âge (4 tranches) et province seulement
def tranches_age(a):
    return np.digitize(np.asarray(a, dtype=float), [18, 24, 30]).reshape(-1, 1)

from sklearn.preprocessing import FunctionTransformer
reference = Pipeline([
    ("enc", ColumnTransformer([
        ("age", Pipeline([("t", FunctionTransformer(tranches_age)),
                          ("o", OneHotEncoder(handle_unknown="ignore"))]), ["b19"]),
        ("prov", OneHotEncoder(handle_unknown="ignore"), ["v024"])])),
    ("clf", LogisticRegression(C=1e4, max_iter=2000))])
reference.fit(Xa.fillna(0), ya)
NOM_REF = "Référence (âge + province)"
pred[NOM_REF] = reference.predict_proba(Xt.fillna(0))[:, 1]
from commun import plis_cv as _plis, seuil_youden
p_oof = np.zeros(len(ya))
for tr, va in _plis(ya, grappes[app]):
    m = clone(reference).fit(Xa.fillna(0).iloc[tr], ya[tr])
    p_oof[va] = m.predict_proba(Xa.fillna(0).iloc[va])[:, 1]
seuils[NOM_REF] = seuil_youden(ya, p_oof)

# ---------------------------------------------------------------------
# 2. Performances sur le test avec IC à 95 %
# ---------------------------------------------------------------------
J.titre("1. PERFORMANCES SUR L'ÉCHANTILLON DE TEST (IC à 95 % par bootstrap des grappes)")
lignes = []
for nom, p in pred.items():
    s = seuils[nom]
    r = toutes_metriques(yt, p, s, wt)
    ic = lambda f: ic_bootstrap(lambda idx: f(yt[idx], p[idx]), tirages)
    r["AUC_ROC_IC"] = ic(roc_auc_score)
    r["AUC_PR_IC"] = ic(average_precision_score)
    r["rappel_IC"] = ic(lambda a, b: ((b >= s) & (a == 1)).sum() / a.sum())
    r["capture_20_IC"] = ic(lambda a, b: taux_capture(a, b, 0.20))
    strat = sel["meilleure_config"].get(nom.replace(" (retenu)", ""), "")
    r.update(modele=nom, strategie=NOM_STRATEGIE.get(strat, "-"), seuil=s)
    lignes.append(r)
    J(f"\n{nom} [{r['strategie']}], seuil = {s:.3f}")
    J(f"   AUC-ROC = {r['AUC_ROC']:.3f} [{r['AUC_ROC_IC'][0]:.3f} ; {r['AUC_ROC_IC'][1]:.3f}]"
      f"   AUC-PR = {r['AUC_PR']:.3f} [{r['AUC_PR_IC'][0]:.3f} ; {r['AUC_PR_IC'][1]:.3f}]"
      f"   (pondérées : {r['AUC_ROC_pond']:.3f} / {r['AUC_PR_pond']:.3f})")
    J(f"   Brier = {r['Brier']:.4f} (pondéré {r['Brier_pond']:.4f})   pente de calibration = "
      f"{r['pente']:.2f}   ordonnée = {r['ordonnee']:.2f}   observé/attendu = {r['obs_sur_att']:.2f}")
    J(f"   Rappel = {r['rappel']:.3f} [{r['rappel_IC'][0]:.3f} ; {r['rappel_IC'][1]:.3f}]"
      f"   spécificité = {r['specificite']:.3f}   précision = {r['precision']:.3f}"
      f"   F1 = {r['F1']:.3f}   (VP {r['VP']}, FP {r['FP']}, VN {r['VN']}, FN {r['FN']})")
    J(f"   Taux de capture : 10 % -> {r['capture_10']:.3f} ; 20 % -> {r['capture_20']:.3f} "
      f"[{r['capture_20_IC'][0]:.3f} ; {r['capture_20_IC'][1]:.3f}] ; 30 % -> {r['capture_30']:.3f}"
      f"   (20 % pondéré : {r['capture_20_pond']:.3f})")
perf = pd.DataFrame(lignes)
for c in ["AUC_ROC_IC", "AUC_PR_IC", "rappel_IC", "capture_20_IC"]:
    perf[c + "_inf"] = perf[c].map(lambda t: t[0]); perf[c + "_sup"] = perf[c].map(lambda t: t[1])
    perf = perf.drop(columns=c)
perf.to_csv("resultats/test_performances.csv", index=False, encoding="utf-8")

# ---------------------------------------------------------------------
# 3. Tests des hypothèses H1 et H2 (différences appariées)
# ---------------------------------------------------------------------
def difference(nom_a, nom_b, f):
    pa, pb = pred[nom_a], pred[nom_b]
    d = f(yt, pa) - f(yt, pb)
    ic = ic_bootstrap(lambda idx: f(yt[idx], pa[idx]) - f(yt[idx], pb[idx]), tirages)
    return d, ic

J.titre("2. HYPOTHÈSE H1 : modèle retenu contre le modèle fondé sur l'âge et la province")
h = []
for nom_m, f in [("AUC-ROC", roc_auc_score), ("AUC-PR", average_precision_score)]:
    d, ic = difference(NOM_RETENU, NOM_REF, f)
    soutenue = "soutenue" if ic[0] > 0 else "non soutenue"
    J(f"   Différence d'{nom_m} = {d:+.3f} [{ic[0]:+.3f} ; {ic[1]:+.3f}] -> H1 {soutenue}")
    h.append(dict(hypothese="H1", comparaison=f"{retenu} - référence", mesure=nom_m,
                  difference=d, ic_inf=ic[0], ic_sup=ic[1]))

J.titre("3. HYPOTHÈSE H2 : méthodes d'ensemble contre la régression logistique pénalisée")
for ens in [e for e in ENSEMBLES if e in pred]:
    for nom_m, f in [("AUC-ROC", roc_auc_score), ("AUC-PR", average_precision_score)]:
        d, ic = difference(ens, "Régression logistique", f)
        verdict = ("supérieure" if ic[0] > 0 else "inférieure" if ic[1] < 0 else "pas de différence")
        J(f"   {ens:<14} {nom_m:<8} différence = {d:+.3f} [{ic[0]:+.3f} ; {ic[1]:+.3f}] -> {verdict}")
        h.append(dict(hypothese="H2", comparaison=f"{ens} - régression logistique", mesure=nom_m,
                      difference=d, ic_inf=ic[0], ic_sup=ic[1]))
pd.DataFrame(h).to_csv("resultats/hypotheses_h1_h2.csv", index=False, encoding="utf-8")

# ---------------------------------------------------------------------
# 4. Hypothèse H4 : stabilité par sous-groupe (modèle retenu)
# ---------------------------------------------------------------------
J.titre(f"4. HYPOTHÈSE H4 : performances du modèle retenu ({retenu}) par sous-groupe")
p, s = pred[NOM_RETENU], seuils[NOM_RETENU]
lignes = []
for dim, col in [("Tranche d'âge", "tranche_age"), ("Instruction de la mère", "instruction"),
                 ("Niveau de vie", "quintile"), ("Zone géographique", "zone")]:
    J(f"\n{dim}")
    for g in sorted(it[col].dropna().unique()):
        m = (it[col] == g).values
        ys, ps = yt[m], p[m]
        r = dict(dimension=dim, groupe=g, n=int(m.sum()), decrocheurs=int(ys.sum()),
                 prevalence=ys.mean())
        if ys.sum() >= 5 and (ys == 0).sum() >= 5:
            tir = indices_bootstrap(gt[m], graine=GRAINE + 1)
            r["AUC_ROC"] = roc_auc_score(ys, ps)
            r["AUC_IC_inf"], r["AUC_IC_sup"] = ic_bootstrap(
                lambda idx: roc_auc_score(ys[idx], ps[idx]), tir)
            r["rappel"] = ((ps >= s) & (ys == 1)).sum() / ys.sum()
            r["obs_sur_att"] = ys.mean() / ps.mean()
            J(f"   {g:<20} n = {r['n']:>4}  décrocheurs = {r['decrocheurs']:>3}  "
              f"AUC = {r['AUC_ROC']:.3f} [{r['AUC_IC_inf']:.3f} ; {r['AUC_IC_sup']:.3f}]  "
              f"rappel = {r['rappel']:.3f}  observé/attendu = {r['obs_sur_att']:.2f}")
        else:
            J(f"   {g:<20} n = {r['n']:>4}  décrocheurs = {r['decrocheurs']:>3}  (trop peu d'événements)")
        lignes.append(r)
pd.DataFrame(lignes).to_csv("resultats/h4_sous_groupes.csv", index=False, encoding="utf-8")

# ---------------------------------------------------------------------
# 5. Calibration, courbes ROC et précision-rappel, taux de capture
# ---------------------------------------------------------------------
J.titre("5. CALIBRATION DU MODÈLE RETENU (déciles de risque prédit)")
tc = table_calibration(yt, pred[NOM_RETENU])
tc.to_csv("resultats/calibration_deciles.csv", index=False, encoding="utf-8")
for i, r in tc.iterrows():
    J(f"   décile {i + 1:>2} : n = {int(r.n):>3}  risque prédit = {r.risque_predit:.3f}  "
      f"proportion observée = {r.proportion_observee:.3f}")
tcl = table_calibration(yt, pred["Régression logistique"])
tcl.to_csv("resultats/calibration_deciles_rl.csv", index=False, encoding="utf-8")

courbes = []
for nom in pred:
    fpr, tpr, _ = roc_curve(yt, pred[nom])
    grille = np.linspace(0, 1, 101)
    courbes.append(pd.DataFrame({"modele": nom, "fpr": grille, "tpr": np.interp(grille, fpr, tpr)}))
pd.concat(courbes).to_csv("resultats/courbes_roc.csv", index=False, encoding="utf-8")
courbes = []
for nom in pred:
    pr, rc, _ = precision_recall_curve(yt, pred[nom])
    grille = np.linspace(0, 1, 101)
    ordre = np.argsort(rc)
    courbes.append(pd.DataFrame({"modele": nom, "rappel": grille,
                                 "precision": np.interp(grille, rc[ordre], pr[ordre])}))
pd.concat(courbes).to_csv("resultats/courbes_pr.csv", index=False, encoding="utf-8")

J.titre("6. UTILITÉ POUR LE CIBLAGE : taux de capture du modèle retenu")
cap = []
for q in [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]:
    c = taux_capture(yt, p, q)
    ic = ic_bootstrap(lambda idx: taux_capture(yt[idx], p[idx], q), tirages)
    cl = taux_capture(yt, pred["Régression logistique"], q)
    cr = taux_capture(yt, pred[NOM_REF], q)
    cap.append(dict(fraction_ciblee=q, capture=c, ic_inf=ic[0], ic_sup=ic[1],
                    capture_rl=cl, capture_reference=cr, hasard=q))
    J(f"   {int(q * 100):>2} % ciblés -> {100 * c:.1f} % des décrocheurs repérés "
      f"[{100 * ic[0]:.1f} ; {100 * ic[1]:.1f}]  (régression logistique {100 * cl:.1f} %, "
      f"âge + province {100 * cr:.1f} %, hasard {100 * q:.0f} %)")
pd.DataFrame(cap).to_csv("resultats/taux_capture.csv", index=False, encoding="utf-8")

# Prédictions individuelles : usage local uniquement
pd.DataFrame({"y": yt, **{k: v for k, v in pred.items()}}).to_csv(
    DOSSIER_PRIVE / "predictions_test.csv", index=False, encoding="utf-8")

# ---------------------------------------------------------------------
# 6. Analyses de sensibilité
# ---------------------------------------------------------------------
J.titre("7. ANALYSES DE SENSIBILITÉ")
from commun import N_ITER
ALGOS = algorithmes((ya == 0).sum() / (ya == 1).sum())
plis = plis_cv(ya, grappes[app])

def regler_et_tester(algo, strat, Xa_, ya_, Xt_, yt_, imputation=None):
    spec = ALGOS[algo]
    pipe = chaine(spec["cree"](strat == "poids"), strat, nb=spec.get("nb", False))
    if imputation is not None:
        pipe.steps[0] = ("imput", imputation)
    pl = plis_cv(ya_, grappes[app])
    rs = RandomizedSearchCV(pipe, spec["grille"], n_iter=max(5, N_ITER // 2),
                            scoring="roc_auc", cv=pl, n_jobs=-1, random_state=GRAINE)
    rs.fit(Xa_, ya_)
    return rs.best_score_, roc_auc_score(yt_, rs.predict_proba(Xt_)[:, 1])

sens = []
for cible, libelle in [("cible_C_var1", "Décrochage entre Penta1 et VAR1"),
                       ("cible_A_incomplete", "Vaccination de base incomplète")]:
    if cible not in df.columns:
        J(f"   {libelle} : colonne {cible} absente du fichier, analyse non réalisée")
        continue
    yc = df[cible].astype(int).values
    J(f"\n{libelle} : {yc.sum()} événements ({yc[test].sum()} dans le test)")
    for algo, strat in [(retenu, sel["strategie"]),
                        ("Régression logistique", sel["meilleure_config"]["Régression logistique"])]:
        a_cv, a_t = regler_et_tester(algo, strat, Xa, yc[app], Xt, yc[test])
        J(f"   {algo:<22} AUC de validation croisée = {a_cv:.3f}   AUC sur le test = {a_t:.3f}")
        sens.append(dict(analyse=libelle, algorithme=algo, AUC_cv=a_cv, AUC_test=a_t))

# Imputation par forêts aléatoires (IterativeImputer) au lieu de la médiane
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import IterativeImputer, SimpleImputer
from commun import BIN, NOM, NUM, ORD, _idx
imput_foret = ColumnTransformer(
    [("num", IterativeImputer(estimator=ExtraTreesRegressor(n_estimators=50, random_state=GRAINE),
                              max_iter=5, random_state=GRAINE), _idx(NUM + ORD)),
     ("cat", SimpleImputer(strategy="most_frequent"), _idx(BIN + NOM))],
    remainder="drop", verbose_feature_names_out=False)
a_cv, a_t = regler_et_tester(retenu, sel["strategie"], Xa, ya, Xt, yt, imputation=imput_foret)
J(f"\nImputation itérative par arbres ({retenu}) : AUC de validation croisée = {a_cv:.3f}   "
  f"AUC sur le test = {a_t:.3f}   (imputation simple : {roc_auc_score(yt, pred[NOM_RETENU]):.3f})")
sens.append(dict(analyse="Imputation itérative par arbres", algorithme=retenu, AUC_cv=a_cv, AUC_test=a_t))
pd.DataFrame(sens).to_csv("resultats/sensibilite.csv", index=False, encoding="utf-8")

J(f"\nDurée totale : {temps_total()}")
