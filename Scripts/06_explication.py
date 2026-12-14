"""
Chapitre 4, étape 3 : explication des prédictions du modèle retenu.
  - valeurs de Shapley (TreeSHAP, LinearSHAP ou KernelSHAP selon le modèle),
    regroupées par variable d'origine
  - sens de la contribution de chaque modalité (dont v467d, hypothèse H3)
  - importance par permutation (baisse d'AUC), variable par variable et
    pour le bloc « taille de la famille »
  - stabilité du classement des variables entre les meilleurs modèles
  - explication individuelle de trois enfants représentatifs
"""
import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from commun import (BLOC_FAMILLE, COLONNES, DOSSIER_PRIVE, GRAINE, LIBELLES, N_BOOT,
                    libelle_modalite,
                    Journal, charger, chronometre, lire_json, nom_fichier,
                    noms_sortie_encodage, origine_de)

J = Journal("journal_06.txt")
temps_total = chronometre()
rng = np.random.default_rng(GRAINE)
N_PERM = 30 if N_BOOT > 100 else 5

X, y, grappes, poids, strate, info, df = charger()
part = lire_json("partition.json")
app, test = np.array(part["apprentissage"]), np.array(part["test"])
sel = lire_json("selection.json")
Xa, Xt, yt = X.iloc[app], X.iloc[test].reset_index(drop=True), y[test]
retenu, strat = sel["algorithme"], sel["strategie"]
obj = joblib.load(nom_fichier(retenu, strat))
pipe = obj["modele"]

# ---------------------------------------------------------------------
# 1. Importance par permutation (sur l'échantillon de test)
# ---------------------------------------------------------------------
GROUPES_PERM = {v: [v] for v in LIBELLES}
GROUPES_PERM["m14"] = ["m14", "m14_manquant"]
GROUPES_PERM["Bloc taille de la famille"] = BLOC_FAMILLE


def importance_permutation(modele, n_rep=N_PERM):
    base = roc_auc_score(yt, modele.predict_proba(Xt)[:, 1])
    lignes = []
    for nom, cols in GROUPES_PERM.items():
        baisses = []
        for _ in range(n_rep):
            Xp = Xt.copy()
            perm = rng.permutation(len(Xp))
            Xp[cols] = Xp[cols].values[perm]        # même permutation pour tout le groupe
            baisses.append(base - roc_auc_score(yt, modele.predict_proba(Xp)[:, 1]))
        lignes.append(dict(variable=nom, libelle=LIBELLES.get(nom, nom),
                           baisse_AUC=np.mean(baisses), et=np.std(baisses)))
    return pd.DataFrame(lignes).sort_values("baisse_AUC", ascending=False)


J.titre(f"1. IMPORTANCE PAR PERMUTATION : {retenu} ({N_PERM} permutations)")
imp = importance_permutation(pipe)
imp.to_csv("resultats/importance_permutation.csv", index=False, encoding="utf-8")
for _, r in imp.iterrows():
    J(f"   {r.libelle:<30} baisse d'AUC = {r.baisse_AUC:+.4f} (ET {r.et:.4f})")

# ---------------------------------------------------------------------
# 2. Valeurs de Shapley
# ---------------------------------------------------------------------
import shap

pretrait = pipe[:-1]                       # imputation (+ rééchantillonnage ignoré) + encodage
modele = pipe[-1]
Zt = pretrait.transform(Xt)
Za = pretrait.transform(Xa)
noms = noms_sortie_encodage() if retenu != "Naive Bayes" else COLONNES
type_arbre = retenu in ["Decision Tree", "Random Forest", "XGBoost", "LightGBM", "CatBoost"]
if type_arbre:
    explic = shap.TreeExplainer(modele)
    sv = explic.shap_values(Zt)
    methode = "TreeSHAP"
    idx_exp = np.arange(len(Zt))
elif retenu == "Régression logistique":
    explic = shap.LinearExplainer(modele, Za)
    sv = explic.shap_values(Zt)
    methode = "LinearSHAP (échelle des log-cotes)"
    idx_exp = np.arange(len(Zt))
else:
    fond = shap.kmeans(Za, 50)
    idx_exp = rng.choice(len(Zt), size=min(300, len(Zt)), replace=False)
    explic = shap.KernelExplainer(lambda z: modele.predict_proba(z)[:, 1], fond)
    sv = explic.shap_values(Zt[idx_exp], nsamples=500)
    methode = "KernelSHAP (300 enfants du test, échelle des probabilités)"
# format : tableau (n, p) pour la classe 1
sv = np.asarray(sv[1] if isinstance(sv, list) else sv)
if sv.ndim == 3:
    sv = sv[:, :, 1]
J.titre(f"2. VALEURS DE SHAPLEY ({methode})")

# Regroupement par variable d'origine (somme des colonnes indicatrices)
orig = [origine_de(n) for n in noms]
S = pd.DataFrame(sv, columns=noms).T.groupby(orig).sum().T          # enfants x variables
glob = S.abs().mean().sort_values(ascending=False)
classement = pd.DataFrame({"variable": glob.index,
                           "libelle": [LIBELLES.get(v, v) for v in glob.index],
                           "moyenne_abs_shap": glob.values,
                           "part_pct": 100 * glob.values / glob.values.sum()})
classement.to_csv("resultats/shap_importance_globale.csv", index=False, encoding="utf-8")
for i, r in classement.iterrows():
    J(f"   {i + 1:>2}. {r.libelle:<30} moyenne |SHAP| = {r.moyenne_abs_shap:.4f} ({r.part_pct:.1f} %)")
bloc = S[BLOC_FAMILLE].sum(axis=1).abs().mean()
J(f"   Bloc taille de la famille (rang, âge de la mère, taille du ménage) : {bloc:.4f}")

# Sens des contributions : SHAP moyen par modalité ou par quartile
Xe = Xt.iloc[idx_exp].reset_index(drop=True)
sens = []
for v in S.columns:
    valeurs = Xe[v]
    if v in ["b19", "bord", "v012", "v136", "m14"]:
        groupes = pd.qcut(valeurs.rank(method="first"), 4, labels=["Q1", "Q2", "Q3", "Q4"])
        etiquettes = valeurs.groupby(groupes).agg(["min", "max"])
        for g in ["Q1", "Q2", "Q3", "Q4"]:
            m = (groupes == g).values
            sens.append(dict(variable=v, libelle=LIBELLES[v],
                             modalite=f"{g} ({etiquettes.loc[g, 'min']:.0f}-{etiquettes.loc[g, 'max']:.0f})",
                             n=int(m.sum()), shap_moyen=S.loc[m, v].mean()))
    else:
        for mod in sorted(valeurs.dropna().unique()):
            m = (valeurs == mod).values
            sens.append(dict(variable=v, libelle=LIBELLES[v], code=int(mod),
                             modalite=libelle_modalite(v, mod),
                             n=int(m.sum()), shap_moyen=S.loc[m, v].mean()))
sens = pd.DataFrame(sens)
sens.to_csv("resultats/shap_sens_modalites.csv", index=False, encoding="utf-8")
J("\nSHAP moyen par modalité (valeur positive = hausse du risque prédit)")
for v in classement["variable"].head(10):
    sous = sens[sens.variable == v]
    J(f"   {LIBELLES[v]} : " + " ; ".join(f"{r.modalite} -> {r.shap_moyen:+.4f} (n={r.n})"
                                        for r in sous.itertuples()))

J.titre("3. HYPOTHÈSE H3 : contribution de la distance perçue (v467d)")
d = sens[sens.variable == "v467d"].set_index("code")
rang = int(classement.index[classement.variable == "v467d"][0]) + 1
J(f"   Rang de v467d parmi les 22 variables (SHAP) : {rang}")
J(f"   SHAP moyen si la distance est un gros problème (1) : {d.loc[1, 'shap_moyen']:+.4f}")
J(f"   SHAP moyen sinon (0)                            : {d.loc[0, 'shap_moyen']:+.4f}")
pi = imp.set_index("variable").loc["v467d"]
J(f"   Importance par permutation : baisse d'AUC = {pi.baisse_AUC:+.4f} (ET {pi.et:.4f})")
J("   H3 est soutenue si le SHAP moyen est positif pour la modalité 1 et si la baisse "
  "d'AUC est nettement supérieure à zéro.")

# ---------------------------------------------------------------------
# 3. Stabilité du classement entre les meilleurs modèles
# ---------------------------------------------------------------------
J.titre("4. STABILITÉ DU CLASSEMENT DES VARIABLES")
cv = pd.read_csv("resultats/cv_resultats.csv")
top = cv.loc[cv.groupby("algorithme")["AUC_ROC_cv"].idxmax()].sort_values(
    "AUC_ROC_cv", ascending=False).head(3)
rangs = {}
for _, r in top.iterrows():
    m = joblib.load(nom_fichier(r.algorithme, r.strategie))["modele"]
    ip = importance_permutation(m, n_rep=max(5, N_PERM // 3))
    ip = ip[ip.variable != "Bloc taille de la famille"]
    rangs[r.algorithme] = ip.set_index("variable")["baisse_AUC"].rank(ascending=False)
    J(f"   {r.algorithme:<22} 5 premières variables : "
      + ", ".join(LIBELLES[v] for v in ip.variable.head(5)))
rang_shap = glob.rank(ascending=False)
for a, rk in rangs.items():
    commun_idx = rk.index.intersection(rang_shap.index)
    rho = spearmanr(rk[commun_idx], rang_shap[commun_idx]).correlation
    J(f"   Corrélation de Spearman SHAP ({retenu}) / permutation ({a}) : {rho:.2f}")
pd.DataFrame(rangs).to_csv("resultats/stabilite_rangs.csv", encoding="utf-8")

# ---------------------------------------------------------------------
# 4. Figures et explications individuelles
# ---------------------------------------------------------------------
plt.figure()
shap.summary_plot(S.values, Xe[S.columns].values,
                  feature_names=[LIBELLES[v] for v in S.columns], max_display=15, show=False)
plt.tight_layout(); plt.savefig("resultats/shap_essaim.png", dpi=300); plt.close()

p_exp = pipe.predict_proba(Xt.iloc[idx_exp])[:, 1]
ye = yt[idx_exp]
choix = {
    "Enfant A (décrocheur, risque élevé)": np.where(ye == 1)[0][np.argmax(p_exp[ye == 1])],
    "Enfant B (décrocheur, risque proche du seuil)":
        np.where(ye == 1)[0][np.argmin(np.abs(p_exp[ye == 1] - obj["seuil"]))],
    "Enfant C (non-décrocheur, risque faible)": np.where(ye == 0)[0][np.argmin(p_exp[ye == 0])],
}
base = float(np.atleast_1d(explic.expected_value)[-1])
J.titre("5. EXPLICATIONS INDIVIDUELLES (5 plus fortes contributions)")
indiv = []
for k, (nom, i) in enumerate(choix.items()):
    contrib = S.iloc[i].sort_values(key=np.abs, ascending=False)
    J(f"\n{nom} : risque prédit = {p_exp[i]:.3f} ; valeur de base = {base:.3f}")
    for v, c in contrib.head(5).items():
        val = Xe.loc[i, v]
        lib = (f"{val:.0f}" if v in ["b19", "bord", "v012", "v136", "m14"] or pd.isna(val)
               else libelle_modalite(v, val))
        J(f"   {LIBELLES[v]:<30} valeur = {lib:<25} contribution = {c:+.4f}")
        indiv.append(dict(enfant=nom, risque=p_exp[i], variable=LIBELLES[v],
                          valeur=lib, contribution=c))
    e = shap.Explanation(values=S.iloc[i].values, base_values=base,
                         data=Xe.loc[i, S.columns].values,
                         feature_names=[LIBELLES[v] for v in S.columns])
    plt.figure()
    shap.plots.waterfall(e, max_display=8, show=False)
    plt.tight_layout(); plt.savefig(f"resultats/shap_cascade_enfant_{'ABC'[k]}.png", dpi=300)
    plt.close()
pd.DataFrame(indiv).to_csv("resultats/shap_individuels.csv", index=False, encoding="utf-8")
S.to_csv(DOSSIER_PRIVE / "shap_par_enfant.csv", index=False, encoding="utf-8")

J(f"\nDurée totale : {temps_total()}")
