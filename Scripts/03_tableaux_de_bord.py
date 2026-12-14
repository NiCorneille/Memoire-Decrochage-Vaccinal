"""
Tableaux de bord de l'analyse exploratoire (chapitre 3 du mémoire).

Objectif : présenter les principaux résultats descriptifs sous une forme
visuelle, lisible par des décideurs et des acteurs du PEV qui ne lisent pas
les tableaux statistiques.

Les valeurs ci-dessous sont les résultats agrégés (pondérés) produits par
02_analyse_descriptive.py à partir du fichier KR de l'EDSB-III (2016-2017).


"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.patches import FancyBboxPatch

os.makedirs("figures", exist_ok=True)

# ---------------------------------------------------------------------
# Palette : une seule teinte (bleu) pour les grandeurs, un rouge sombre
# réservé à la valeur de référence (moyenne rurale).
# ---------------------------------------------------------------------
BLEU_FONCE = "#1F4E79"
BLEU_MOYEN = "#4F81BD"
BLEU_CLAIR = "#A6B9CF"
BLEU_TRES_CLAIR = "#F2F2F2"
REF = "#C00000"
TEXTE = "#1F2933"
TEXTE_2 = "#52606D"
GRILLE = "#D9DEE3"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.edgecolor": GRILLE,
    "axes.labelcolor": TEXTE_2,
    "xtick.color": TEXTE_2,
    "ytick.color": TEXTE_2,
    "axes.titleweight": "bold",
    "axes.titlesize": 10,
    "axes.titlecolor": TEXTE,
    "axes.titlelocation": "left",
})


def fmt(x, d=1):
    """Nombre au format français (virgule décimale)."""
    return f"{x:.{d}f}".replace(".", ",")


def tuile(ax, valeur, libelle, detail=None):
    """Tuile d'indicateur clé (KPI)."""
    ax.set_axis_off()
    ax.add_patch(FancyBboxPatch((0.02, 0.04), 0.96, 0.92,
                                boxstyle="square,pad=0",
                                transform=ax.transAxes, facecolor=BLEU_TRES_CLAIR,
                                edgecolor="#BFBFBF", linewidth=0.8))
    ax.text(0.08, 0.62, valeur, transform=ax.transAxes, fontsize=20,
            fontweight="bold", color=BLEU_FONCE, va="center")
    ax.text(0.08, 0.30, libelle, transform=ax.transAxes, fontsize=8.5,
            color=TEXTE, va="center")
    if detail:
        ax.text(0.08, 0.13, detail, transform=ax.transAxes, fontsize=7,
                color=TEXTE_2, va="center")


def axes_sobres(ax, axe_valeur="x"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis=axe_valeur, color=GRILLE, linewidth=0.6)
    ax.set_axisbelow(True)


def source(fig):
    fig.text(0.01, -0.02, "Source : EDSB-III (2016-2017), fichier KR, calculs propres. "
             "Pourcentages pondérés ; enfants ruraux de 12 à 35 mois ayant reçu Penta1.",
             fontsize=6.5, color=TEXTE_2)


# =====================================================================
# TABLEAU DE BORD 1 : le décrochage en un coup d'oeil
# =====================================================================
fig = plt.figure(figsize=(11, 7.6))
gs = fig.add_gridspec(3, 4, height_ratios=[0.55, 1.35, 1.35], hspace=0.55, wspace=0.75, top=0.9)
fig.suptitle("Tableau de bord 1. Le décrochage vaccinal en milieu rural : vue d'ensemble",
             x=0.01, ha="left", fontsize=12.5, fontweight="bold", color=TEXTE)

tl = gs[0, :].subgridspec(1, 4, wspace=0.12)
tuile(fig.add_subplot(tl[0, 0]), "4 113", "enfants étudiés", "448 grappes rurales")
tuile(fig.add_subplot(tl[0, 1]), "619", "enfants ont décroché", "effectif non pondéré")
tuile(fig.add_subplot(tl[0, 2]), "14,6 %", "prévalence du décrochage", "IC à 95 % : 13,3 - 16,0")
tuile(fig.add_subplot(tl[0, 3]), "76,7 %", "couverture en VAR2", "enfants de 24 à 35 mois")

# (a) Cascade de couverture
ax = fig.add_subplot(gs[1, :2])
doses = ["BCG", "Penta1", "Penta3", "VAR1", "VAR2"]
couv = [97.7, 98.6, 97.4, 94.7, 76.7]
coul = [BLEU_MOYEN] * 4 + [BLEU_FONCE]
b = ax.bar(doses, couv, color=coul, width=0.6)
for r, v in zip(b, couv):
    ax.text(r.get_x() + r.get_width() / 2, v + 1.5, fmt(v) + " %", ha="center",
            fontsize=8, color=TEXTE)
ax.set_ylim(0, 110)
ax.set_ylabel("Couverture (%)")
ax.set_title("La couverture chute à la seconde dose de rougeole")
axes_sobres(ax, "y")

# (b) Composition du décrochage
ax = fig.add_subplot(gs[1, 2:])
etapes = ["Penta3 manqué", "VAR1 manqué\n(Penta3 reçu)", "Seul le VAR2\nmanqué"]
eff = [66, 177, 376]
pct = [10.7, 28.6, 60.7]
b = ax.barh(etapes, eff, color=[BLEU_CLAIR, BLEU_MOYEN, BLEU_FONCE], height=0.55)
for r, e, p in zip(b, eff, pct):
    ax.text(r.get_width() + 8, r.get_y() + r.get_height() / 2,
            f"{e} enfants ({fmt(p)} %)", va="center", fontsize=8, color=TEXTE)
ax.set_xlim(0, 520)
ax.invert_yaxis()
ax.set_xlabel("Nombre d'enfants ayant décroché")
ax.set_title("6 décrocheurs sur 10 n'ont manqué que le VAR2")
axes_sobres(ax, "x")

# (c) Décrochage selon l'âge
ax = fig.add_subplot(gs[2, :2])
ages = ["12-17 mois", "18-23 mois", "24-29 mois", "30-35 mois"]
prev = [6.4, 6.8, 21.2, 26.1]
b = ax.bar(ages, prev, color=[BLEU_CLAIR, BLEU_CLAIR, BLEU_FONCE, BLEU_FONCE], width=0.6)
for r, v in zip(b, prev):
    ax.text(r.get_x() + r.get_width() / 2, v + 0.8, fmt(v) + " %", ha="center",
            fontsize=8, color=TEXTE)
ax.axhline(14.6, color=REF, linestyle="--", linewidth=1)
ax.legend(handles=[__import__("matplotlib.lines", fromlist=["Line2D"]).Line2D([0], [0], color=REF, linestyle="--", label="Moyenne rurale (14,6 %)")],
          loc="upper left", fontsize=7, frameon=True, edgecolor="#BFBFBF")
ax.set_ylim(0, 31)
ax.set_ylabel("Prévalence du décrochage (%)")
ax.set_title("Le risque est multiplié par 3,6 après 24 mois")
axes_sobres(ax, "y")

# (d) Couverture VAR2 selon l'âge : abandon, pas retard
ax = fig.add_subplot(gs[2, 2:])
var2 = [5.5, 59.2, 79.3, 74.0]
ax.plot(ages, var2, color=BLEU_FONCE, linewidth=2, marker="o", markersize=7)
for x, v in zip(ages, var2):
    ax.text(x if v > 10 else 0.12, v + 5 if v > 10 else v - 1, fmt(v) + " %", ha="center" if v > 10 else "left", fontsize=8, color=TEXTE)
ax.axvspan(-0.4, 0.5, color=BLEU_TRES_CLAIR, zorder=0)
ax.text(0.05, 40, "avant l'âge\nrecommandé\n(18 mois)", fontsize=7, color=TEXTE_2, ha="center")
ax.set_ylim(0, 100)
ax.set_xlim(-0.4, 3.4)
ax.set_ylabel("Couverture en VAR2 (%)")
ax.set_title("Après 24 mois, le VAR2 n'est plus rattrapé")
axes_sobres(ax, "y")

fig.savefig("figures/tdb1_vue_ensemble.png", dpi=300, bbox_inches="tight")
plt.close(fig)

# =====================================================================
# TABLEAU DE BORD 2 : où et chez qui le décrochage est-il fréquent ?
# =====================================================================
fig = plt.figure(figsize=(11, 7.6))
gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.15], height_ratios=[0.42, 1.6],
                      hspace=0.22, wspace=0.55, top=0.9)
fig.suptitle("Tableau de bord 2. Où et chez quels enfants le décrochage est-il le plus fréquent ?",
             x=0.01, ha="left", fontsize=12.5, fontweight="bold", color=TEXTE)

sub = gs[0, :].subgridspec(1, 3, wspace=0.35)
tuile(fig.add_subplot(sub[0, 0]), "28,0 %", "Cibitoke, province la plus touchée", "contre 5,4 % à Kayanza")
tuile(fig.add_subplot(sub[0, 1]), "21,1 %", "enfants nés à domicile", "contre 13,8 % en établissement public")
tuile(fig.add_subplot(sub[0, 2]), "21,6 %", "mères hors union", "contre 13,9 % des mères en union")

# (a) Provinces
ax = fig.add_subplot(gs[1, 0])
prov = ["Kayanza", "Muramvya", "Bujumbura rural", "Karusi", "Muyinga", "Rutana", "Makamba",
        "Ngozi", "Mwaro", "Gitega", "Bururi", "Cankuzo", "Ruyigi", "Rumonge", "Kirundo",
        "Bubanza", "Cibitoke"]
pv = [5.4, 7.6, 8.6, 10.4, 10.7, 10.8, 12.5, 12.6, 12.7, 14.4, 17.6, 17.7, 18.8, 18.8,
      18.9, 22.8, 28.0]
coul = [BLEU_FONCE if v > 14.6 else BLEU_CLAIR for v in pv]
b = ax.barh(prov, pv, color=coul, height=0.68)
for r, v in zip(b, pv):
    ax.text(r.get_width() + 0.4, r.get_y() + r.get_height() / 2, fmt(v),
            va="center", fontsize=7, color=TEXTE)
ax.axvline(14.6, color=REF, linestyle="--", linewidth=1)
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
ax.legend(handles=[Patch(color=BLEU_FONCE, label="Au-dessus de la moyenne"),
                   Patch(color=BLEU_CLAIR, label="En dessous de la moyenne"),
                   Line2D([0], [0], color=REF, linestyle="--", label="Moyenne rurale (14,6 %)")],
          loc="lower right", fontsize=7, frameon=True, edgecolor="#BFBFBF")
ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: fmt(x, 0)))
ax.set_xlim(0, 32)
ax.set_ylim(-1.6, 16.6)
ax.set_xlabel("Prévalence du décrochage (%)")
ax.set_title("Prévalence par province (anciennes provinces)")
ax.tick_params(axis="y", labelsize=7.5)
axes_sobres(ax, "x")

# (b) Facteurs significativement associés (p < 0,05)
ax = fig.add_subplot(gs[1, 1])
lignes = [
    ("Consultations prénatales", "4 ou plus", 10.8, "0 à 3", 15.8),
    ("Lieu d'accouchement", "public", 13.8, "domicile", 21.1),
    ("Instruction de la mère", "secondaire +", 11.1, "aucune", 16.4),
    ("Situation matrimoniale", "en union", 13.9, "hors union", 21.6),
    ("Activité de la mère", "en activité", 14.0, "sans activité", 19.4),
    ("Source d'eau", "améliorée", 13.4, "non améliorée", 19.0),
]
for i, (nom, m_bas, v_bas, m_haut, v_haut) in enumerate(lignes):
    y = len(lignes) - 1 - i
    ax.plot([v_bas, v_haut], [y, y], color=BLEU_CLAIR, linewidth=3, zorder=1,
            solid_capstyle="round")
    ax.scatter([v_bas], [y], s=60, color=BLEU_MOYEN, zorder=2, edgecolor="white", linewidth=1.5)
    ax.scatter([v_haut], [y], s=60, color=BLEU_FONCE, zorder=2, edgecolor="white", linewidth=1.5)
    ax.text(v_bas - 0.4, y + 0.28, f"{m_bas} {fmt(v_bas)}", ha="right", fontsize=7, color=TEXTE_2)
    ax.text(v_haut + 0.4, y + 0.28, f"{m_haut} {fmt(v_haut)}", ha="left", fontsize=7, color=TEXTE)
ax.set_yticks(range(len(lignes)))
ax.set_yticklabels([l[0] for l in lignes][::-1], fontsize=8)
ax.axvline(14.6, color=REF, linestyle="--", linewidth=1)
ax.set_xlim(5, 27)
ax.set_ylim(-1.9, len(lignes) - 0.2)
ax.set_xlabel("Prévalence du décrochage (%)")
ax.set_title("Caractéristiques associées au décrochage (p < 0,05)")
axes_sobres(ax, "x")
ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(5))
ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: fmt(x, 0)))
from matplotlib.lines import Line2D
ax.legend(handles=[Line2D([0], [0], marker="o", color="w", markerfacecolor=BLEU_MOYEN, markersize=7,
                          label="Modalité la moins à risque"),
                   Line2D([0], [0], marker="o", color="w", markerfacecolor=BLEU_FONCE, markersize=7,
                          label="Modalité la plus à risque"),
                   Line2D([0], [0], color=REF, linestyle="--", label="Moyenne rurale (14,6 %)")],
          loc="lower right", fontsize=7, frameon=True, edgecolor="#BFBFBF")

fig.savefig("figures/tdb2_ou_et_qui.png", dpi=300, bbox_inches="tight")
plt.close(fig)
print("Tableaux de bord enregistrés dans le dossier figures/")
