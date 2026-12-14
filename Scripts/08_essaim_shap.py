"""
Graphique en essaim des valeurs SHAP, en français, pour le chapitre IV.
Entrées :
    dataset_final_decrochage.csv, resultats/partition.json,
    resultats/prive/shap_par_enfant.csv
Sortie :
    resultats/shap_essaim_fr.png
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

N_AFFICHEES = 15
BLEU, GRIS_MILIEU, ORANGE = "#2C6FAC", "#C8C8C8", "#D9822B"
GRIS_NOMINAL = "#8C8C8C"
CARTE = LinearSegmentedColormap.from_list("faible_eleve", [BLEU, GRIS_MILIEU, ORANGE])


def positions_essaim(x, largeur=0.38, n_cases=80):
    """Décalages verticaux : les points proches en x s'empilent de part et d'autre de la ligne."""
    y = np.zeros(len(x))
    if len(x) == 0 or np.ptp(x) == 0:
        return y
    cases = np.floor((x - x.min()) / np.ptp(x) * (n_cases - 1)).astype(int)
    for c in np.unique(cases):
        idx = np.where(cases == c)[0]
        idx = idx[np.argsort(x[idx])]
        k = np.arange(len(idx))
        y[idx] = np.where(k % 2 == 0, 1, -1) * ((k + 1) // 2)
    m = np.abs(y).max()
    return y / m * largeur if m > 0 else y


def couleurs(valeurs, nominale):
    """Couleur selon le rang de la valeur (5e-95e centiles) ; gris si nominale ou manquante."""
    v = np.asarray(valeurs, dtype=float)
    col = np.tile(matplotlib.colors.to_rgba("#E3E3E3"), (len(v), 1))   # manquante
    ok = ~np.isnan(v)
    if nominale:
        col[ok] = matplotlib.colors.to_rgba(GRIS_NOMINAL)
        return col
    if ok.sum():
        bas, haut = np.nanpercentile(v, 5), np.nanpercentile(v, 95)
        if haut == bas:
            bas, haut = np.nanmin(v), np.nanmax(v)
        t = np.clip((v[ok] - bas) / (haut - bas if haut > bas else 1), 0, 1)
        col[ok] = CARTE(t)
    return col


def dessiner(S, Xe, libelles, nominales, sortie):
    ordre = S.abs().mean().sort_values(ascending=False).index[:N_AFFICHEES]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig, ax = plt.subplots(figsize=(7.2, 0.42 * len(ordre) + 1.4))
    rng = np.random.default_rng(2026)
    for i, v in enumerate(ordre[::-1]):
        x = S[v].to_numpy()
        perm = rng.permutation(len(x))                 # évite qu'une couleur recouvre l'autre
        x = x[perm]
        c = couleurs(Xe[v].to_numpy()[perm], v in nominales)
        ax.scatter(x, i + positions_essaim(x), s=7, c=c, linewidths=0, zorder=3)
    ax.axvline(0, color="#4D4D4D", lw=0.8, zorder=2)
    ax.set_yticks(range(len(ordre)))
    ax.set_yticklabels([libelles.get(v, v) for v in ordre[::-1]])
    ax.set_ylim(-0.7, len(ordre) - 0.3)
    ax.grid(axis="x", color="#EDEDED", lw=0.6, zorder=0)
    for cote in ("top", "right", "left"):
        ax.spines[cote].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Contribution SHAP à la probabilité prédite de décrochage\n"
                  "(< 0 : diminue le risque ; > 0 : augmente le risque)")
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=7, steps=[1, 2, 2.5, 5, 10]))
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
        lambda t, _: "0" if abs(t) < 1e-12 else f"{t:+.3g}".replace(".", ",")))

    # Élargit l'axe à droite pour que la légende ne recouvre aucun point
    n_bas = max(1, int(np.ceil(0.3 * len(ordre))))
    x_bas = S[list(ordre[::-1][:n_bas])].to_numpy().max()
    gauche, droite = S[list(ordre)].to_numpy().min(), S[list(ordre)].to_numpy().max()
    marge = 0.03 * (droite - gauche)
    gauche -= marge
    droite_legende = gauche + (x_bas + marge - gauche) / 0.62
    ax.set_xlim(gauche, max(droite + marge, droite_legende))

    # Légende dans le graphique (en bas à droite)
    cb_ax = ax.inset_axes([0.68, 0.17, 0.27, 0.028])
    cb = fig.colorbar(plt.cm.ScalarMappable(cmap=CARTE), cax=cb_ax, orientation="horizontal")
    cb.set_ticks([0, 1]); cb.set_ticklabels(["faible", "élevée"]); cb.outline.set_visible(False)
    cb_ax.tick_params(labelsize=8, length=0)
    cb_ax.set_title("Valeur de la variable", fontsize=8.5, pad=3)
    ax.legend(handles=[Line2D([], [], ls="", marker="o", ms=4, color=GRIS_NOMINAL,
                              label="Variable sans ordre (province…)"),
                       Line2D([], [], ls="", marker="o", ms=4, color="#E3E3E3",
                              label="Valeur manquante")],
              loc="lower right", bbox_to_anchor=(0.985, 0.0), frameon=False, fontsize=8,
              handletextpad=0.3)
    fig.tight_layout()
    fig.savefig(sortie, dpi=300)
    plt.close(fig)
    print("Figure enregistrée :", sortie)


if __name__ == "__main__":
    if "--demo" in sys.argv:                          # essai sans données réelles
        rng = np.random.default_rng(1)
        n, noms = 800, ["b19", "v024", "m14", "v113", "m15", "m18", "v136", "bord"]
        Xe = pd.DataFrame({v: rng.integers(0, 5, n).astype(float) for v in noms})
        Xe.loc[rng.choice(n, 60), "m14"] = np.nan
        S = pd.DataFrame({v: (Xe[v].fillna(2) - 2) * rng.uniform(0.002, 0.03) + rng.normal(0, 0.01, n)
                          for v in noms})
        dessiner(S, Xe, {"b19": "Âge de l'enfant", "v024": "Province"}, {"v024", "m15"},
                 "essaim_demo.png")
        sys.exit()

    from commun import DOSSIER_PRIVE, DOSSIER_RES, LIBELLES, NOM, charger, lire_json
    X, y, grappes, poids, strate, info, df = charger()
    part = lire_json("partition.json")
    Xt = X.iloc[np.array(part["test"])].reset_index(drop=True)
    S = pd.read_csv(DOSSIER_PRIVE / "shap_par_enfant.csv")
    if len(S) != len(Xt):
        sys.exit(f"Nombre de lignes différent ({len(S)} valeurs SHAP, {len(Xt)} enfants de test) : "
                 "relancer 06_explication.py avant ce script.")
    S = S[[c for c in S.columns if c in Xt.columns]]
    dessiner(S, Xt[S.columns], LIBELLES, set(NOM), DOSSIER_RES / "shap_essaim_fr.png")
