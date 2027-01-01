"""Choix des projets et expériences du CV les plus proches d'une offre.

Les textes sont recopiés du CV, jamais réécrits : un petit modèle qui reformule
invente des faits ou devient vague.
"""

import re
from dataclasses import dataclass, field

from fact_check import KNOWN_TERMS, _concepts, _has_term, normalize

# \projet{date}{titre}{contexte}{description}{mots-clés}, \experience{...} et variantes.
# La définition \newcommand\projet[5] n'a pas d'accolade juste après le nom.
COMMANDE = re.compile(r"\\(?:projet|experience)[a-z]*\s*(?=\{)")
SYNONYMES = {"openmpi": "mpi", "open mpi": "mpi"}
# Sujets reconnus avec des mots différents dans l'offre et dans le CV.
THEMES = {
    "optimisation": r"optimis|blocking|vectoris",
    "profilage": r"profilage|profiling|\bperf\b|vtune",
    "reproductibilité": r"reproductib",
    "précision numérique": r"précision|stabilité numérique|quantification|\bfp\d\d|\bbf16|\bint8",
    "réseaux de neurones": r"réseaux? de neurones|deep learning|apprentissage profond|resnet",
    "énergie": r"énergétique|énergie|\brapl\b",
    "calcul sur cluster": r"\bhpc\b|\bclusters?\b|supercalculateur|calcul haute performance",
    "simulation numérique": r"simulation|différences finies|éléments finis|solveur",
}
POINTS_TITRE, POINTS_TEXTE = 3, 1

# Mots de titre qui ne disent rien du sujet.
MOTS_BANALS = set(
    "stage stagiaire ingénieur ingénieure projet étude développement modélisation numérique analyse recherche "
    "système systèmes méthode méthodes outil outils application applications implémentation opération produit "
    "données modèle modèles avancée avancés calcul logiciel software intern internship virtuel synthèse".split()
)


@dataclass
class Projet:
    titre: str
    date: str
    lignes: list[str]
    brut: str
    en_commun: list[str] = field(default_factory=list)
    points: int = 0


def _groupes(texte: str, debut: int) -> list[str]:
    """Arguments {…} qui se suivent à partir de debut, accolades imbriquées comprises."""
    groupes, i = [], debut
    while True:
        while i < len(texte) and texte[i].isspace():
            i += 1
        if i >= len(texte) or texte[i] != "{":
            return groupes
        profondeur, depart = 0, i + 1
        while i < len(texte):
            if texte[i] == "\\":
                i += 2
                continue
            profondeur += {"{": 1, "}": -1}.get(texte[i], 0)
            i += 1
            if profondeur == 0:
                break
        if profondeur:  # bloc coupé au milieu : inutilisable
            return []
        groupes.append(texte[depart : i - 1])


def lisible(latex: str) -> str:
    """Texte simple pour l'affichage, sans changer les mots."""
    t = re.sub(r"\\(?:begin|end)\{[^}]*\}|\\\\\*?", " ", latex)
    t = re.sub(r"(\d)\{,\}(\d)", r"\1,\2", t)
    t = re.sub(r"(\d)\\,(\d)", r"\1 \2", t)
    for avant, apres in ((r"\times", " × "), (r"\approx", "≈ "), (r"\%", "%"), (r"\&", "&"), (r"\_", "_"), (r"\,", " "),
                         ("~", " "), ("$", ""), ("--", "à")):
        t = t.replace(avant, apres)
    t = re.sub(r"\\[a-zA-Z]+\*?", " ", t)
    t = re.sub(r"[{}]", "", t)
    return re.sub(r"\(\s+", "(", re.sub(r"\s+([,.)])", r"\1", " ".join(t.split())))


def extraire(documents: list[str]) -> list[Projet]:
    projets = []
    for doc in documents:
        for commande in COMMANDE.finditer(doc):
            groupes = _groupes(doc, commande.end())
            if len(groupes) < 3:
                continue
            reste = groupes[2:]
            description = next((g for g in reste if "\\item" in g), max(reste, key=len))
            morceaux = re.split(r"\\item\b", description)
            lignes = [lisible(m) for m in (morceaux[1:] if len(morceaux) > 1 else morceaux)]
            projets.append(Projet(lisible(groupes[1]), lisible(groupes[0]), [x for x in lignes if x], " ".join(groupes)))
    return projets


def _termes(texte: str) -> set[str]:
    norme = normalize(texte)
    connus = {SYNONYMES.get(t, t) for t in KNOWN_TERMS if _has_term(norme, t)}
    themes = {nom for nom, motif in THEMES.items() if re.search(motif, norme)}
    return connus | (_concepts(texte) - {"consommation énergétique"}) | themes


def _mots_du_titre(titre: str) -> dict[str, str]:
    """Mots précis d'un titre (« incendie »), sans ceux que THEMES ou les listes comptent déjà."""
    mots = re.findall(r"[a-zà-ÿ]{5,}", normalize(titre))
    return {
        m[:7]: m for m in mots
        if m not in MOTS_BANALS and not any(re.search(motif, m) for motif in THEMES.values())
    }


def classer(documents: list[str], offre: str) -> list[Projet]:
    """Projets du CV, du plus proche au moins proche de l'offre."""
    titre = offre.strip().split("\n", 1)[0]
    mots_titre = _mots_du_titre(titre)
    dans_titre, dans_offre = _termes(titre), _termes(offre)
    projets = extraire(documents)
    for p in projets:
        communs = _termes(p.brut) & dans_offre
        precis = [mot for cle, mot in _mots_du_titre(p.titre).items() if cle in mots_titre and mot not in communs]
        p.en_commun = precis + sorted(communs, key=lambda t: (t not in dans_titre, t))
        p.points = POINTS_TITRE * len(precis) + sum(POINTS_TITRE if t in dans_titre else POINTS_TEXTE for t in communs)
    return sorted(projets, key=lambda p: -p.points)  # à égalité, l'ordre du CV est gardé


def presenter(projets: list[Projet], nombre: int = 3) -> str:
    """Partie « à mettre en avant » de la réponse."""
    retenus = [p for p in projets if p.points][:nombre]
    if not projets:
        return "Aucun projet reconnu dans le CV (commandes \\projet ou \\experience attendues)."
    if not retenus:
        return "Aucun projet du CV n'a de terme technique en commun avec cette offre."
    blocs = []
    for i, p in enumerate(retenus, 1):
        blocs.append("\n".join([f"{i}. {p.titre} ({p.date})", f"   En commun : {', '.join(p.en_commun)}"]
                                + [f"   - {ligne}" for ligne in p.lignes]))
    autres = [p.titre for p in projets if p not in retenus]
    if autres:
        blocs.append("Moins proches de cette offre, à raccourcir s'il manque de la place : " + " ; ".join(autres))
    return "\n\n".join(blocs)
