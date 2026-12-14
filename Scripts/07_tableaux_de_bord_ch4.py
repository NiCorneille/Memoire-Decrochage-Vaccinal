# -*- coding: utf-8 -*-
"""
Tableaux de bord 3 à 5 du chapitre IV, construits à partir des résultats
agrégés produits par 05_evaluation.py et 06_explication.py.
Sortie : figures/tdb3_modele.png, figures/tdb4_explication.png, figures/tdb5_ciblage.png
"""
import os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.patches import FancyBboxPatch, Patch
from matplotlib.lines import Line2D

RES = sys.argv[1] if len(sys.argv) > 1 else "resultats"
os.makedirs("figures", exist_ok=True)
FONCE, MOYEN, CLAIR, FOND = "#1F4E79", "#4F81BD", "#A6B9CF", "#F2F2F2"
ORANGE, REF, TEXTE, TEXTE_2, GRILLE = "#C55A11", "#C00000", "#1F2933", "#52606D", "#D9DEE3"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": GRILLE,
                     "axes.labelcolor": TEXTE_2, "xtick.color": TEXTE_2, "ytick.color": TEXTE_2,
                     "axes.titleweight": "bold", "axes.titlesize": 10, "axes.titlecolor": TEXTE,
                     "axes.titlelocation": "left"})
fmt = lambda x, d=1: f"{x:.{d}f}".replace(".", ",")
virg = matplotlib.ticker.FuncFormatter(lambda x, _: f"{x:g}".replace(".", ","))


def tuile(ax, valeur, libelle, detail=None):
    ax.set_axis_off()
    ax.add_patch(FancyBboxPatch((0.02, 0.04), 0.96, 0.92, boxstyle="square,pad=0",
                                transform=ax.transAxes, facecolor=FOND, edgecolor="#BFBFBF", linewidth=0.8))
    ax.text(0.07, 0.62, valeur, transform=ax.transAxes, fontsize=19, fontweight="bold", color=FONCE, va="center")
    ax.text(0.07, 0.30, libelle, transform=ax.transAxes, fontsize=8.3, color=TEXTE, va="center")
    if detail:
        ax.text(0.07, 0.13, detail, transform=ax.transAxes, fontsize=7, color=TEXTE_2, va="center")


def sobre(ax, axe="x"):
    for c in ("top", "right"):
        ax.spines[c].set_visible(False)
    ax.grid(axis=axe, color=GRILLE, linewidth=0.6)
    ax.set_axisbelow(True)


def page(titre):
    fig = plt.figure(figsize=(11, 7.6))
    fig.suptitle(titre, x=0.01, ha="left", fontsize=12.5, fontweight="bold", color=TEXTE)
    return fig


perf = pd.read_csv(f"{RES}/test_performances.csv")
h4 = pd.read_csv(f"{RES}/h4_sous_groupes.csv")
cal = pd.read_csv(f"{RES}/calibration_deciles.csv")
shap_g = pd.read_csv(f"{RES}/shap_importance_globale.csv")
sens = pd.read_csv(f"{RES}/shap_sens_modalites.csv")
indiv = pd.read_csv(f"{RES}/shap_individuels.csv")
cap = pd.read_csv(f"{RES}/taux_capture.csv")
cv = pd.read_csv(f"{RES}/cv_resultats.csv")
ret = perf[perf.modele.str.contains("retenu")].iloc[0]
n_test = int(ret.VP + ret.FP + ret.VN + ret.FN); n_dec = int(ret.VP + ret.FN)

# =====================================================================
# TABLEAU DE BORD 3 : le modèle retenu et sa fiabilité
# =====================================================================
fig = page("Tableau de bord 3. Le modèle retenu : est-il fiable ?")
gs = fig.add_gridspec(3, 2, height_ratios=[0.5, 1.4, 1.4], hspace=0.6, wspace=0.42, top=0.9)
tl = gs[0, :].subgridspec(1, 4, wspace=0.12)
t_pred = cv[(cv.algorithme == "Random Forest") & (cv.strategie == "aucune")].temps_prediction_1000_ms.iloc[0]
tuile(fig.add_subplot(tl[0, 0]), fmt(ret.AUC_ROC, 2), "AUC-ROC (enfants nouveaux)",
      f"IC à 95 % : {fmt(ret.AUC_ROC_IC_inf, 2)} - {fmt(ret.AUC_ROC_IC_sup, 2)}")
tuile(fig.add_subplot(tl[0, 1]), f"{round(100 * ret.rappel)} %", "des décrocheurs repérés",
      f"au seuil de {fmt(100 * ret.seuil)} % de risque")
tuile(fig.add_subplot(tl[0, 2]), fmt(ret.obs_sur_att, 2), "décrocheurs observés / prédits",
      "1 = nombre parfaitement prédit")
tuile(fig.add_subplot(tl[0, 3]), f"{fmt(t_pred / 1000, 2)} s", "pour évaluer 1 000 enfants",
      "Random Forest, ordinateur portable")

ax = fig.add_subplot(gs[1:, 0])
p = perf.sort_values("AUC_ROC")
p = p[~p.modele.str.contains("retenu")]
noms = [m.replace("Référence (âge + province)", "Âge + province") for m in p.modele]
coul = [FONCE if m == "Random Forest" else (ORANGE if "Référence" in m else CLAIR) for m in p.modele]
ax.barh(noms, p.AUC_ROC, color=coul, height=0.62,
        xerr=[p.AUC_ROC - p.AUC_ROC_IC_inf, p.AUC_ROC_IC_sup - p.AUC_ROC], ecolor="#7F7F7F", capsize=2)
for i, v in enumerate(p.AUC_ROC):
    ax.text(0.505, i, fmt(v, 3), va="center", fontsize=7.5, color="white" if coul[i] == FONCE else TEXTE)
ax.set_xlim(0.5, 0.8); ax.xaxis.set_major_formatter(virg)
ax.set_xlabel("AUC-ROC sur l'échantillon de test (IC à 95 %)")
ax.set_title("Les dix algorithmes font presque jeu égal")
ax.legend(handles=[Patch(color=FONCE, label="Modèle retenu"), Patch(color=CLAIR, label="Autres algorithmes"),
                   Patch(color=ORANGE, label="Âge + province seulement")],
          loc="upper center", bbox_to_anchor=(0.45, -0.09), ncol=3, fontsize=7, frameon=False)
sobre(ax, "x")

ax = fig.add_subplot(gs[1, 1])
ax.plot([0, 40], [0, 40], color=REF, linestyle="--", linewidth=1, label="Prédiction parfaite")
ax.plot(100 * cal.risque_predit, 100 * cal.proportion_observee, color=FONCE, marker="o", linewidth=2,
        label="Modèle retenu (déciles)")
ax.set_xlim(0, 40); ax.set_ylim(0, 40)
ax.set_xlabel("Risque prédit (%)"); ax.set_ylabel("Décrocheurs observés (%)")
ax.set_title("Le risque prédit correspond au risque réel")
ax.legend(loc="upper left", fontsize=7, frameon=True, edgecolor="#BFBFBF")
sobre(ax, "both")

ax = fig.add_subplot(gs[2, 1])
g = h4.dropna(subset=["AUC_ROC"]).copy()
etiq = {"12-23 mois": "12-23 mois", "24-35 mois": "24-35 mois"}
g["nom"] = g.groupe.map(lambda x: etiq.get(x, x))
g = g[g.dimension.isin(["Tranche d'âge", "Zone géographique"])]
y = np.arange(len(g))[::-1]
fragile = (g.AUC_ROC < ret.AUC_ROC - 0.03).values
ax.errorbar(g.AUC_ROC, y, xerr=[g.AUC_ROC - g.AUC_IC_inf, g.AUC_IC_sup - g.AUC_ROC], fmt="none",
            ecolor="#7F7F7F", capsize=2)
ax.scatter(g.AUC_ROC, y, c=[ORANGE if f else FONCE for f in fragile], s=36, zorder=3)
ax.set_yticks(y); ax.set_yticklabels(g.nom, fontsize=7.5)
ax.axvline(ret.AUC_ROC, color=REF, linestyle="--", linewidth=1)
ax.axvline(0.5, color="#7F7F7F", linestyle=":", linewidth=1)
ax.set_xlim(0.4, 0.9); ax.xaxis.set_major_formatter(virg)
ax.set_xlabel("AUC-ROC par groupe (IC à 95 %)")
ax.set_title("Moins fiable après 24 mois, à Gitega et Buhumuza")
ax.legend(handles=[Line2D([0], [0], marker="o", color="w", markerfacecolor=FONCE, markersize=6, label="Fiabilité proche de la moyenne"),
                   Line2D([0], [0], marker="o", color="w", markerfacecolor=ORANGE, markersize=6, label="Fiabilité plus faible"),
                   Line2D([0], [0], color=REF, linestyle="--", label="AUC globale")],
          loc="upper center", bbox_to_anchor=(0.45, -0.22), ncol=3, fontsize=6.5, frameon=False)
sobre(ax, "x")
fig.savefig("figures/tdb3_modele.png", dpi=300, bbox_inches="tight"); plt.close(fig)

# =====================================================================
# TABLEAU DE BORD 4 : pourquoi un enfant est-il jugé à risque ?
# =====================================================================
fig = page("Tableau de bord 4. Pourquoi un enfant est-il jugé à risque ?")
gs = fig.add_gridspec(3, 2, height_ratios=[0.5, 1.4, 1.4], hspace=0.6, wspace=0.55, top=0.9)
tl = gs[0, :].subgridspec(1, 3, wspace=0.12)
part = shap_g.set_index("variable").part_pct
tuile(fig.add_subplot(tl[0, 0]), f"{round(part['b19'] + part['v024'])} %", "de l'information : âge et province",
      "les deux repères principaux")
tuile(fig.add_subplot(tl[0, 1]), f"{round(part['m14'] + part['v113'] + part['m15'])} %",
      "consultations, eau, accouchement", "soins maternels et conditions de vie")
tuile(fig.add_subplot(tl[0, 2]), f"{fmt(part['v467d'])} %", "distance perçue au centre de santé",
      "presque aucun rôle dans la prédiction")

ax = fig.add_subplot(gs[1:, 0])
top = shap_g.head(10).iloc[::-1]
ax.barh(top.libelle, top.part_pct, color=[FONCE if v in ("b19", "v024") else MOYEN for v in top.variable], height=0.62)
for i, v in enumerate(top.part_pct):
    ax.text(v + 0.5, i, fmt(v) + " %", va="center", fontsize=7.5, color=TEXTE)
ax.set_xlim(0, 45); ax.set_xlabel("Part de la contribution totale (%)")
ax.set_title("Les dix caractéristiques les plus utiles")
ax.tick_params(axis="y", labelsize=8)
sobre(ax, "x")

ax = fig.add_subplot(gs[1, 1])
lig = [("Âge 29-35 mois", "b19", "Q4"), ("Âge 12-17 mois", "b19", "Q1"), ("Né à domicile", "m15", "Domicile"),
       ("Moins de 4 consultations", "m14", "Q1"), ("Eau non améliorée", "v113", "Non améliorée"),
       ("Cibitoke", "v024", "Cibitoke"), ("Kayanza", "v024", "Kayanza")]
vals = []
for nom, v, mod in lig:
    s_ = sens[(sens.variable == v) & (sens.modalite.str.startswith(mod))].shap_moyen.iloc[0]
    vals.append(100 * s_)
yy = np.arange(len(lig))[::-1]
ax.barh(yy, vals, color=[REF if v > 0 else FONCE for v in vals], height=0.6)
for yv, v in zip(yy, vals):
    ax.text(v + (0.3 if v > 0 else -0.3), yv, ("+" if v > 0 else "") + fmt(v), va="center",
            ha="left" if v > 0 else "right", fontsize=7.5, color=TEXTE)
ax.set_yticks(yy); ax.set_yticklabels([l[0] for l in lig], fontsize=7.5)
ax.axvline(0, color="#7F7F7F", linewidth=0.8)
ax.set_xlim(-8, 11); ax.set_xlabel("Effet moyen sur le risque (points)"); ax.xaxis.set_major_formatter(virg)
ax.set_title("Ce qui augmente ou diminue le risque")
ax.legend(handles=[Patch(color=REF, label="Augmente le risque"), Patch(color=FONCE, label="Diminue le risque")],
          loc="upper center", bbox_to_anchor=(0.45, -0.25), ncol=2, fontsize=6.5, frameon=False)
sobre(ax, "x")

ax = fig.add_subplot(gs[2, 1])
a = indiv[indiv.enfant.str.startswith("Enfant A")]
risque = a.risque.iloc[0]; base = 0.15
lab = [f"{r.variable} : {r.valeur}" + (" mois" if r.variable == "Âge de l'enfant" else "") for r in a.itertuples()]
c = list(100 * a.contribution)
autres = 100 * (risque - base) - sum(c)
lab.append("Autres caractéristiques"); c.append(autres)
yy = np.arange(len(c))[::-1]
ax.barh(yy, c, color=[REF if v > 0 else FONCE for v in c], height=0.6)
for yv, v in zip(yy, c):
    ax.text(v + 0.2, yv, "+" + fmt(v), va="center", fontsize=7.5, color=TEXTE)
ax.set_yticks(yy); ax.set_yticklabels(lab, fontsize=7)
ax.set_xlim(0, 9); ax.set_xlabel("Contribution au risque (points)")
ax.set_title(f"Exemple : un enfant à {fmt(100 * risque)} % de risque (moyenne 15 %)")
sobre(ax, "x")
fig.savefig("figures/tdb4_explication.png", dpi=300, bbox_inches="tight"); plt.close(fig)

# =====================================================================
# TABLEAU DE BORD 5 : combien d'enfants suivre et où ?
# =====================================================================
fig = page("Tableau de bord 5. Combien d'enfants suivre, et où ?")
gs = fig.add_gridspec(3, 2, height_ratios=[0.5, 1.4, 1.4], hspace=0.6, wspace=0.42, top=0.9)
tl = gs[0, :].subgridspec(1, 3, wspace=0.12)
c = cap.set_index("fraction_ciblee").capture
tuile(fig.add_subplot(tl[0, 0]), f"{round(100 * c[0.2])} %", "des décrocheurs repérés (20 % suivis)",
      "contre 20 % avec un choix au hasard")
tuile(fig.add_subplot(tl[0, 1]), f"{round(100 * c[0.3])} %", "des décrocheurs repérés (30 % suivis)",
      "la moitié des enfants à rattraper")
tuile(fig.add_subplot(tl[0, 2]), f"{round(100 * c[0.4])} %", "des décrocheurs repérés (40 % suivis)",
      "plus des deux tiers")

ax = fig.add_subplot(gs[1:, 0])
x = [0] + list(100 * cap.fraction_ciblee)
ax.plot(x, [0] + list(100 * cap.capture), color=FONCE, marker="o", linewidth=2.2, label="Modèle retenu")
ax.fill_between(100 * cap.fraction_ciblee, 100 * cap.ic_inf, 100 * cap.ic_sup, color=CLAIR, alpha=0.5,
                label="IC à 95 %")
ax.plot(x, [0] + list(100 * cap.capture_reference), color=ORANGE, linestyle="-.", linewidth=1.5,
        label="Âge + province seulement")
ax.plot([0, 50], [0, 50], color=REF, linestyle="--", linewidth=1, label="Choix au hasard")
ax.set_xlim(0, 50); ax.set_ylim(0, 90)
ax.set_xlabel("Part des enfants suivis (%)"); ax.set_ylabel("Part des décrocheurs repérés (%)")
ax.set_title("Plus on suit d'enfants, plus on repère de décrocheurs")
ax.legend(loc="upper left", fontsize=7, frameon=True, edgecolor="#BFBFBF")
sobre(ax, "both")

ax = fig.add_subplot(gs[1, 1])
fr = [0.10, 0.20, 0.30]
pour100 = [100 * c[q] * n_dec / (q * n_test) for q in fr]
moy = 100 * n_dec / n_test
b = ax.bar([f"{int(100 * q)} % suivis" for q in fr], pour100, color=FONCE, width=0.55)
for r_, v in zip(b, pour100):
    ax.text(r_.get_x() + r_.get_width() / 2, v + 0.8, fmt(v, 0), ha="center", fontsize=8, color=TEXTE)
ax.axhline(moy, color=REF, linestyle="--", linewidth=1)
ax.legend(handles=[Patch(color=FONCE, label="Enfants suivis par le modèle"),
                   Line2D([0], [0], color=REF, linestyle="--", label=f"Moyenne ({fmt(moy, 0)} sur 100)")],
          loc="upper center", bbox_to_anchor=(0.45, -0.16), ncol=2, fontsize=6.5, frameon=False)
ax.set_ylim(0, 35); ax.set_ylabel("Décrocheurs pour 100 suivis")
ax.set_title("Parmi 100 enfants suivis, combien décrochent ?")
sobre(ax, "y")

ax = fig.add_subplot(gs[2, 1])
pv = sens[sens.variable == "v024"].copy().sort_values("shap_moyen")
pv = pd.concat([pv.head(4), pv.tail(5)])
ax.barh(pv.modalite, 100 * pv.shap_moyen, color=[REF if v > 0 else FONCE for v in pv.shap_moyen], height=0.6)
ax.axvline(0, color="#7F7F7F", linewidth=0.8)
ax.set_xlabel("Effet de la province sur le risque (points)")
ax.set_title("Provinces à suivre en priorité")
ax.tick_params(axis="y", labelsize=7.5)
ax.legend(handles=[Patch(color=REF, label="Risque plus élevé"), Patch(color=FONCE, label="Risque plus faible")],
          loc="lower right", fontsize=6.5, frameon=True, edgecolor="#BFBFBF")
sobre(ax, "x")
fig.savefig("figures/tdb5_ciblage.png", dpi=300, bbox_inches="tight"); plt.close(fig)
print("Tableaux de bord 3 à 5 enregistrés dans figures/")
