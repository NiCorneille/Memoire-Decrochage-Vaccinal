import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

FICHIER = "dataset_final_decrochage.csv"
CHEMIN_KR = "BUKR71FL.DTA"
SORTIE = "resultats_descriptifs.txt"


class Tee:
    """Écrit à la fois à l'écran et dans le fichier de résultats."""
    def __init__(self, chemin):
        self.f = open(chemin, "w", encoding="utf-8")
        self.out = sys.stdout
    def write(self, s):
        self.out.write(s)
        self.f.write(s)
    def flush(self):
        self.out.flush()
        self.f.flush()


sys.stdout = Tee(SORTIE)

df = pd.read_csv(FICHIER)
print(f"Jeu de données : {df.shape[0]} enfants, {df.shape[1]} colonnes")
df["w"] = df["v005"] / 1e6

# ---------------------------------------------------------------------
# 0. Contrôle des codes bruts (pour vérifier les regroupements)
# ---------------------------------------------------------------------
libelles = {}
if Path(CHEMIN_KR).exists():
    try:
        with pd.io.stata.StataReader(CHEMIN_KR) as lecteur:
            vl = lecteur.value_labels()
            lbl_var = lecteur._lbllist if hasattr(lecteur, "_lbllist") else None
            noms = lecteur._varlist if hasattr(lecteur, "_varlist") else None
        if lbl_var is not None and noms is not None:
            for nom, lbl in zip(noms, lbl_var):
                if lbl in vl:
                    libelles[nom] = vl[lbl]
    except Exception as e:  # les libellés ne sont qu'une aide
        print("Libellés non lus :", e)

print("\n" + "=" * 70)
print("0. CONTRÔLE DES CODES BRUTS")
print("=" * 70)
for v in ["m15", "v113", "v116", "v467b", "v467c", "v467d", "m18", "m3a",
          "v158", "v159", "v501", "v106", "v024", "v119", "v714"]:
    if v not in df.columns:
        print(f"{v} : absente")
        continue
    vc = df[v].value_counts(dropna=False).sort_index()
    print(f"\n{v} :")
    for code, n in vc.items():
        lib = ""
        if v in libelles and not pd.isna(code):
            lib = libelles[v].get(int(code), "")
        print(f"   {code!s:>6}  {lib[:45]:<45} {n:>5}")

# ---------------------------------------------------------------------
# 1. Recodage (identique au chapitre 2, section 2.6)
# ---------------------------------------------------------------------
def coupe(x, bornes, noms):
    return pd.cut(x, bins=bornes, labels=noms, right=True)

d = pd.DataFrame(index=df.index)
d["Sexe"] = df["b4"].map({1: "Masculin", 2: "Féminin"})
d["Âge de l'enfant"] = np.where(df["b19"] >= 24, "24-35 mois", "12-23 mois")
d["Âge détaillé (mois)"] = coupe(df["b19"], [11, 17, 23, 29, 35],
                                 ["12-17", "18-23", "24-29", "30-35"])
d["Rang de naissance"] = coupe(df["bord"], [0, 1, 3, 5, 99],
                               ["1", "2-3", "4-5", "6 ou plus"])
d["Taille à la naissance"] = df["m18"].map(
    {1: "Grande", 2: "Grande", 3: "Moyenne", 4: "Petite", 5: "Petite"})

d["Âge de la mère"] = coupe(df["v012"], [14, 24, 34, 49],
                            ["15-24 ans", "25-34 ans", "35-49 ans"])
d["Instruction de la mère"] = df["v106"].map(
    {0: "Aucune", 1: "Primaire", 2: "Secondaire ou plus", 3: "Secondaire ou plus"})
d["Situation matrimoniale"] = np.where(df["v501"].isin([1, 2]), "En union",
                              np.where(df["v501"].isna(), None, "Hors union"))
d["Mère en activité"] = df["v714"].map({0: "Non", 1: "Oui"})
d["Écoute la radio"] = df["v158"].map(
    {0: "Jamais", 1: "Moins d'une fois/semaine", 2: "Au moins une fois/semaine",
     3: "Au moins une fois/semaine"})
d["Regarde la télévision"] = df["v159"].map(
    {0: "Jamais", 1: "Parfois", 2: "Parfois", 3: "Parfois"})

d["Quintile de bien-être"] = df["v190"].map(
    {1: "Le plus pauvre", 2: "Pauvre", 3: "Moyen", 4: "Riche", 5: "Le plus riche"})
d["Taille du ménage"] = coupe(df["v136"], [0, 4, 6, 99],
                              ["1-4 membres", "5-6 membres", "7 ou plus"])
# JMP : améliorées = robinet, puits/forage protégés, source protégée,
# eau de pluie, camion/charrette, eau en bouteille ou en sachet
eau = df["v113"]
d["Source d'eau"] = np.select(
    [eau.between(10, 19) | eau.isin([21, 31, 41, 51, 61, 62, 71, 72]),
     eau.isin([32, 42, 43, 96]) | eau.between(30, 49)],
    ["Améliorée", "Non améliorée"], default=None)
d.loc[eau.isna() | (eau == 97), "Source d'eau"] = None
toil = df["v116"]
d["Toilettes"] = np.select(
    [toil.isin([11, 12, 13, 15]) | toil.isin([21, 22, 41]),
     toil.isin([30, 31]),
     toil.isin([14, 23, 42, 43, 96]) | toil.between(20, 49)],
    ["Améliorées", "Aucune", "Non améliorées"], default=None)
d.loc[toil.isna() | (toil == 97), "Toilettes"] = None
d["Électricité"] = df["v119"].map({0: "Non", 1: "Oui"})

for v, nom in [("v467b", "Permission pour se soigner"),
               ("v467c", "Argent pour se soigner"),
               ("v467d", "Distance au centre de santé")]:
    d[nom] = df[v].map({1: "Gros problème", 2: "Pas un gros problème",
                        0: "Pas un gros problème"})

m14 = df["m14"].where(df["m14"] < 90)
d["Consultations prénatales"] = np.select(
    [m14.isna(), m14 < 4], ["Non renseigné (pas le dernier-né)", "0-3"], default="4 ou plus")
lieu = df["m15"]
d["Lieu d'accouchement"] = np.select(
    [lieu.between(10, 19), lieu.between(20, 29), lieu.between(30, 39)],
    ["Domicile", "Établissement public", "Établissement agréé"], default="Privé ou autre")
d.loc[lieu.isna(), "Lieu d'accouchement"] = None
d["Assisté par un médecin"] = df["m3a"].map({0: "Non", 1: "Oui"})

# Province : libellés lus dans le fichier KR s'ils sont disponibles
if "v024" in libelles:
    d["Province"] = df["v024"].map(lambda c: libelles["v024"].get(int(c), str(c))
                                   if not pd.isna(c) else None)
else:
    d["Province"] = df["v024"].astype("Int64").astype(str)

ORDRE = {
    "Taille à la naissance": ["Grande", "Moyenne", "Petite"],
    "Instruction de la mère": ["Aucune", "Primaire", "Secondaire ou plus"],
    "Écoute la radio": ["Jamais", "Moins d'une fois/semaine", "Au moins une fois/semaine"],
    "Regarde la télévision": ["Jamais", "Parfois"],
    "Quintile de bien-être": ["Le plus pauvre", "Pauvre", "Moyen", "Riche", "Le plus riche"],
    "Source d'eau": ["Améliorée", "Non améliorée"],
    "Toilettes": ["Améliorées", "Non améliorées", "Aucune"],
    "Permission pour se soigner": ["Gros problème", "Pas un gros problème"],
    "Argent pour se soigner": ["Gros problème", "Pas un gros problème"],
    "Distance au centre de santé": ["Gros problème", "Pas un gros problème"],
    "Consultations prénatales": ["0-3", "4 ou plus", "Non renseigné (pas le dernier-né)"],
    "Lieu d'accouchement": ["Domicile", "Établissement public", "Établissement agréé", "Privé ou autre"],
}

GROUPES = {
    "Caractéristiques de l'enfant": ["Sexe", "Âge de l'enfant", "Âge détaillé (mois)",
                                     "Rang de naissance", "Taille à la naissance"],
    "Caractéristiques de la mère": ["Âge de la mère", "Instruction de la mère",
                                    "Situation matrimoniale", "Mère en activité",
                                    "Écoute la radio", "Regarde la télévision"],
    "Caractéristiques du ménage": ["Quintile de bien-être", "Taille du ménage",
                                   "Source d'eau", "Toilettes", "Électricité"],
    "Accès aux soins": ["Permission pour se soigner", "Argent pour se soigner",
                        "Distance au centre de santé"],
    "Soins maternels": ["Consultations prénatales", "Lieu d'accouchement",
                        "Assisté par un médecin"],
    "Géographie": ["Province"],
}

# ---------------------------------------------------------------------
# 2. Outils d'estimation sous plan de sondage
# ---------------------------------------------------------------------
y_all = df["decrochage"].astype(float).values
w_all = df["w"].values
grappe = df["v001"].values
strate = df["v022"].values


def var_linearisee(z):
    """Variance d'un total de scores linéarisés z (grappes avec remise, par strate).
    z est défini sur tout l'échantillon (0 hors du domaine étudié)."""
    t = pd.DataFrame({"z": z, "h": strate, "c": grappe})
    tot = t.groupby(["h", "c"])["z"].sum().reset_index()
    v = 0.0
    for h, g in tot.groupby("h"):
        n_h = len(g)
        if n_h < 2:
            continue  # strate à une seule grappe : contribution nulle
        v += n_h / (n_h - 1) * ((g["z"] - g["z"].mean()) ** 2).sum()
    return v


def proportion(y, dom=None):
    """Proportion pondérée de y dans le domaine dom (estimation par domaine),
    erreur-type linéarisée et IC 95 % (échelle logit)."""
    y = np.asarray(y, dtype=float)
    dom = np.ones(len(y), bool) if dom is None else np.asarray(dom, bool)
    wd = w_all * dom
    W = wd.sum()
    p = (wd * y).sum() / W
    z = wd * (y - p) / W
    se = np.sqrt(var_linearisee(z))
    if 0 < p < 1 and se > 0:
        lp = np.log(p / (1 - p))
        se_l = se / (p * (1 - p))
        bas = 1 / (1 + np.exp(-(lp - 1.96 * se_l)))
        haut = 1 / (1 + np.exp(-(lp + 1.96 * se_l)))
    else:
        bas, haut = p, p
    return p, se, bas, haut


def deff(indic, dom=None):
    dom = np.ones(len(indic), bool) if dom is None else dom
    n = int(dom.sum())
    p, se, _, _ = proportion(indic, dom)
    v_srs = p * (1 - p) / n
    return (se ** 2 / v_srs) if v_srs > 0 else 1.0


def rao_scott(categ, y):
    """Khi-deux de Rao-Scott (correction du premier ordre) pour un tableau r x 2,
    calculé sur le domaine des valeurs non manquantes."""
    categ = pd.Series(categ).astype(object)
    ok = categ.notna().values
    mods = categ[ok].unique()
    r, c = len(mods), 2
    if r < 2:
        return np.nan, np.nan, np.nan
    n = int(ok.sum())
    W = w_all[ok].sum()
    P = np.zeros((r, c))
    D = np.zeros((r, c))
    for i, m in enumerate(mods):
        for j, val in enumerate([0, 1]):
            ind = ((categ.values == m) & (y == val)).astype(float)
            P[i, j] = (w_all * ok * ind).sum() / W
            D[i, j] = deff(ind, ok)
    pr, pc_ = P.sum(1), P.sum(0)
    E = np.outer(pr, pc_)
    X2 = n * ((P - E) ** 2 / E).sum()
    d_r = np.array([deff((categ.values == m).astype(float), ok) for m in mods])
    d_c = np.array([deff((y == v).astype(float), ok) for v in [0, 1]])
    ddl = (r - 1) * (c - 1)
    delta = ((P / E) * (1 - E) * D).sum() - ((1 - pr) * d_r).sum() - ((1 - pc_) * d_c).sum()
    delta = max(delta / ddl, 1e-6)
    X2_rs = X2 / delta
    ddl_plan = len(np.unique(grappe[ok])) - len(np.unique(strate[ok]))
    F = X2_rs / ddl
    p_val = stats.f.sf(F, ddl, ddl * ddl_plan)
    return X2_rs, F, p_val


def fmt_p(p):
    if pd.isna(p):
        return "  -  "
    return "<0,001" if p < 0.001 else f"{p:.3f}".replace(".", ",")


def pc(x):
    return f"{100 * x:.1f}".replace(".", ",")


# ---------------------------------------------------------------------
# 3. Prévalence globale
# ---------------------------------------------------------------------
print("\n" + "=" * 70)
print("1. PRÉVALENCE GLOBALE (pondérée, plan de sondage)")
print("=" * 70)
print(f"Grappes : {len(np.unique(grappe))} ; strates : {len(np.unique(strate))}")
for col, nom in [("decrochage", "D - adapté à l'âge"),
                 ("cible_B_penta3", "B - Penta1 -> Penta3"),
                 ("cible_C_var1", "C - Penta1 -> VAR1")]:
    yy = df[col].astype(float).values
    p, se, b, h = proportion(yy)
    print(f"  {nom:<25} n={int(yy.sum()):>4}  {pc(p)} % [IC95 % : {pc(b)} - {pc(h)}]"
          f"  deff={deff(yy):.2f}")

# ---------------------------------------------------------------------
# 4. Tableau 3.1 : caractéristiques de l'échantillon
#    Tableau 3.2 : prévalence du décrochage selon les caractéristiques
# ---------------------------------------------------------------------
print("\n" + "=" * 70)
print("2. CARACTÉRISTIQUES ET PRÉVALENCE DU DÉCROCHAGE PAR MODALITÉ")
print("   colonnes : n (non pondéré) | % pondéré de l'échantillon |"
      " décrocheurs (n) | % décrochage pondéré [IC 95 %] | p Rao-Scott")
print("=" * 70)

lignes = []
for groupe, variables in GROUPES.items():
    print(f"\n### {groupe}")
    for var in variables:
        x = d[var]
        manq = int(x.isna().sum())
        X2, F, p_val = rao_scott(x.values, y_all)
        print(f"\n{var}  (manquants : {manq} ; F Rao-Scott = "
              f"{F:.2f} ; p = {fmt_p(p_val)})" if not pd.isna(F) else f"\n{var}")
        ok = x.notna().values
        W_ok = w_all[ok].sum()
        presentes = list(x.dropna().unique())
        if var in ORDRE:
            mods = [m for m in ORDRE[var] if m in presentes] + \
                   [m for m in presentes if m not in ORDRE[var]]
        elif hasattr(x, "cat"):
            mods = list(x.cat.categories)
        else:
            mods = sorted(presentes, key=lambda m: (0, int(m)) if str(m).isdigit() else (1, str(m)))
        for m in mods:
            masque = (x == m).values
            if masque.sum() == 0:
                continue
            n_m = int(masque.sum())
            part = w_all[masque].sum() / W_ok
            n_dec = int(y_all[masque].sum())
            p, se, b, h = proportion(y_all, masque)
            print(f"   {str(m):<38} {n_m:>5} | {pc(part):>5} % | {n_dec:>4} | "
                  f"{pc(p):>5} % [{pc(b)} - {pc(h)}]")
            lignes.append({"groupe": groupe, "variable": var, "modalite": m,
                           "n": n_m, "pct_echantillon": round(100 * part, 1),
                           "n_decrocheurs": n_dec, "pct_decrochage": round(100 * p, 1),
                           "ic_bas": round(100 * b, 1), "ic_haut": round(100 * h, 1),
                           "p_rao_scott": p_val})

pd.DataFrame(lignes).to_csv("tableau_descriptif.csv", index=False, encoding="utf-8-sig")

# ---------------------------------------------------------------------
# 5. Variables numériques : moyennes pondérées selon le statut
# ---------------------------------------------------------------------
print("\n" + "=" * 70)
print("3. VARIABLES NUMÉRIQUES (moyennes pondérées)")
print("=" * 70)
for v, nom in [("b19", "Âge de l'enfant (mois)"), ("bord", "Rang de naissance"),
               ("v012", "Âge de la mère (ans)"), ("v136", "Taille du ménage"),
               ("m14", "Consultations prénatales")]:
    x = df[v].where(df[v] < 90) if v == "m14" else df[v]
    res = []
    for g in [0, 1]:
        m = (df["decrochage"] == g) & x.notna()
        res.append(np.average(x[m], weights=df["w"][m]))
    tous = x.notna()
    print(f"  {nom:<28} ensemble={np.average(x[tous], weights=df['w'][tous]):6.2f}"
          f"  non-décrocheurs={res[0]:6.2f}  décrocheurs={res[1]:6.2f}")

# ---------------------------------------------------------------------
# 6. Doses manquantes chez les décrocheurs
# ---------------------------------------------------------------------
print("\n" + "=" * 70)
print("4. PROFIL DES DÉCROCHEURS")
print("=" * 70)
dec = df["decrochage"] == 1
if "cible_B_penta3" in df and "cible_C_var1" in df:
    p3 = df["cible_B_penta3"] == 1
    v1 = df["cible_C_var1"] == 1
    v2_seul = dec & ~p3 & ~v1
    print(f"  Décrocheurs : {int(dec.sum())}")
    print(f"  dont Penta3 manquant : {int((dec & p3).sum())}")
    print(f"  dont VAR1 manquant (Penta3 reçu) : {int((dec & v1 & ~p3).sum())}")
    print(f"  dont VAR2 seul manquant : {int(v2_seul.sum())}")

# ---------------------------------------------------------------------
# 7. Qualité des données : valeurs manquantes par variable
# ---------------------------------------------------------------------
print("\n" + "=" * 70)
print("5. VALEURS MANQUANTES APRÈS RECODAGE (sur les 4 113 enfants)")
print("=" * 70)
for groupe, variables in GROUPES.items():
    for var in variables:
        if var == "Consultations prénatales":
            nm = int((d[var] == "Non renseigné (pas le dernier-né)").sum())
        else:
            nm = int(d[var].isna().sum())
        print(f"  {var:<32} {nm:>5}  ({100 * nm / len(d):.1f} %)")

# ---------------------------------------------------------------------
# 8. Liens entre variables explicatives : V de Cramér (non pondéré)
# ---------------------------------------------------------------------
print("\n" + "=" * 70)
print("6. V DE CRAMÉR ENTRE VARIABLES EXPLICATIVES (paires >= 0,30)")
print("=" * 70)
noms_v = [v for vs in GROUPES.values() for v in vs if v != "Âge détaillé (mois)"]


def v_cramer(a, b):
    t = pd.crosstab(a, b)
    if t.shape[0] < 2 or t.shape[1] < 2:
        return np.nan
    chi2 = stats.chi2_contingency(t, correction=False)[0]
    n = t.values.sum()
    return np.sqrt(chi2 / (n * (min(t.shape) - 1)))


paires = []
for i, a in enumerate(noms_v):
    for b in noms_v[i + 1:]:
        v = v_cramer(d[a], d[b])
        paires.append((v, a, b))
paires.sort(reverse=True, key=lambda t: -1 if pd.isna(t[0]) else t[0])
for v, a, b in paires:
    if not pd.isna(v) and v >= 0.30:
        print(f"  {v:.2f}  {a}  x  {b}")
print("  (5 paires suivantes, pour information)")
for v, a, b in [p for p in paires if not pd.isna(p[0]) and p[0] < 0.30][:5]:
    print(f"  {v:.2f}  {a}  x  {b}")
num = df[["b19", "bord", "v012", "v136"]].copy()
num["m14"] = df["m14"].where(df["m14"] < 90)
print("\n  Corrélations de Spearman entre variables numériques :")
print(num.corr(method="spearman").round(2).to_string())

# ---------------------------------------------------------------------
# 9. Couverture par antigène et source de l'information (fichier KR)
#    Population : enfants vivants, ruraux, 12-35 mois (avant filtre Penta1)
# ---------------------------------------------------------------------
print("\n" + "=" * 70)
print("7. COUVERTURE VACCINALE ET SOURCE DE L'INFORMATION (fichier KR)")
print("=" * 70)
if not Path(CHEMIN_KR).exists():
    print("  BUKR71FL.DTA introuvable dans le dossier : section ignorée.")
else:
    ANTIGENES = {"BCG": "h2", "Polio0": "h0", "Polio1": "h4", "Polio2": "h6",
                 "Polio3": "h8", "Penta1": "h3", "Penta2": "h5", "Penta3": "h7",
                 "PCV1": "h54", "PCV2": "h55", "PCV3": "h56",
                 "Rota1": "h57", "Rota2": "h58", "VAR1": "h9", "VAR2": "h9a"}
    with pd.io.stata.StataReader(CHEMIN_KR) as lecteur:
        dispo = set(lecteur.variable_labels().keys())
    a_lire = [c for c in ["b5", "v025", "b19", "v001", "v022", "v005", "h1"]
              + list(ANTIGENES.values()) if c in dispo]
    kr = pd.read_stata(CHEMIN_KR, columns=a_lire, convert_categoricals=False)
    kr = kr[(kr["b5"] == 1) & (kr["v025"] == 2) & kr["b19"].between(12, 35)].copy()
    print(f"  Enfants vivants ruraux de 12-35 mois : {len(kr)}")
    wk = (kr["v005"] / 1e6).values

    def wpc(serie_bool, masque=None):
        m = np.ones(len(serie_bool), bool) if masque is None else masque
        return 100 * np.average(serie_bool[m], weights=wk[m])

    if "h1" in kr:
        print("\n  Carte de vaccination (h1) :")
        for code, n in kr["h1"].value_counts(dropna=False).sort_index().items():
            lib = libelles.get("h1", {}).get(int(code), "") if not pd.isna(code) else ""
            print(f"    {code!s:>5}  {lib[:40]:<40} {n:>5}  "
                  f"({wpc((kr['h1'] == code).values):.1f} % pondéré)")

    print("\n  Couverture pondérée (codes 1, 2, 3 = reçu) et source de l'information :")
    print(f"  {'Antigène':<8} {'Couv. %':>8} {'Carte-date':>11} {'Mère':>6} {'Carte-marq':>11}"
          f" {'NSP':>5}  (effectifs non pondérés)")
    couv = {}
    for ant, var in ANTIGENES.items():
        if var not in kr:
            print(f"  {ant:<8} absente ({var})")
            continue
        x = kr[var]
        masque = np.ones(len(kr), bool)
        if ant == "VAR2":
            masque = (kr["b19"] >= 24).values  # VAR2 évalué à partir de 24 mois
        recu = x.isin([1, 2, 3]).values.astype(float)
        couv[ant] = wpc(recu, masque)
        vc = x[masque].value_counts()
        print(f"  {ant:<8} {couv[ant]:8.1f} {int(vc.get(1, 0)):>11} {int(vc.get(2, 0)):>6}"
              f" {int(vc.get(3, 0)):>11} {int(vc.get(8, 0)):>5}"
              + ("   (24-35 mois)" if ant == "VAR2" else ""))

    print("\n  Taux d'abandon pondérés (formule (dose1 - dose2) / dose1) :")
    for d1, d2, age24 in [("Penta1", "Penta3", False), ("Penta1", "VAR1", False),
                          ("VAR1", "VAR2", True), ("BCG", "VAR1", False),
                          ("Polio1", "Polio3", False)]:
        if d1 in couv and d2 in couv:
            if age24:
                m = (kr["b19"] >= 24).values
                c1 = wpc(kr[ANTIGENES[d1]].isin([1, 2, 3]).values.astype(float), m)
                c2 = couv[d2]
                txt = " (24-35 mois)"
            else:
                c1, c2, txt = couv[d1], couv[d2], ""
            print(f"    {d1} -> {d2:<7} : {100 * (c1 - c2) / c1:5.1f} %{txt}")

    print("\n  Couverture VAR1 et VAR2 par tranche d'âge de 6 mois :")
    kr["tr"] = pd.cut(kr["b19"], [11, 17, 23, 29, 35], labels=["12-17", "18-23", "24-29", "30-35"])
    for tr in ["12-17", "18-23", "24-29", "30-35"]:
        m = (kr["tr"] == tr).values
        ligne = f"    {tr} mois (n={int(m.sum())}) :"
        for ant in ["Penta3", "VAR1", "VAR2"]:
            if ant in couv:
                ligne += f"  {ant} {wpc(kr[ANTIGENES[ant]].isin([1, 2, 3]).values.astype(float), m):5.1f} %"
        print(ligne)

print(f"\nRésultats écrits dans {SORTIE} et tableau_descriptif.csv")
