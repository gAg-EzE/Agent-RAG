"""Recherche d'offres avec filtres, première étape avant l'adaptation du CV.

Les offres viennent de l'API publique de freehire (https://freehire.me/docs/api),
ouverte sans clé pour un usage personnel. Les filtres sont dans filtres.toml.

    python recherche_offres.py

Chaque recherche est comparée à offres_gardes.txt : les offres qui n'y sont pas
encore sont affichées, puis ajoutées à la fin du fichier avec un numéro.
"""

import argparse
import html
import json
import re
import sys
import time
import tomllib
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from datetime import date
from html.parser import HTMLParser
from pathlib import Path

from fact_check import compare_offer

API = "https://freehire.me/api/v1"
FILTRES = Path("filtres.toml")
DOSSIER = Path("data") / "offres"
GARDEES = Path("offres_gardes.txt")
TAILLE_PAGE = 100  # maximum accepté par l'API

TRIS = ("profil", "date")
ACCES = ("signaler", "ecarter", "ignorer")
CLES = {
    "recherche": {"mots_cles", "contrat", "pays", "villes", "publiee_depuis_jours", "max_par_recherche"},
    "filtres": {"exclure_titre", "exclure_entreprises", "lieux", "un_de_ces_termes", "acces_restreint"},
    "classement": {"priorites", "points_minimum"},
    "affichage": {"tri", "nombre"},
}

# Formules qui annoncent un accès restreint (texte sans accents, en minuscules).
RESTRICTIONS = {
    "enquête administrative": r"enquetes? (?:administrative|de securite|prealable)",
    "habilitation": r"habilitation (?:de |a la )?(?:securite|defense|secret|confidentiel)|habilitable",
    "nationalité": r"(?:verification|condition|obligation)[^.]{0,40}nationalite|nationalite francaise"
    r"|ressortissants? (?:francais|de l.union europeenne)",
    "zone à régime restrictif": r"zone a regime restrictif|\bzrr\b",
    "security clearance": r"security clearance|clearance required",
}


class ErreurRecherche(Exception):
    """Problème à expliquer à l'utilisateur, sans trace Python."""


@dataclass
class Filtres:
    mots_cles: list[str]
    contrat: list[str] = field(default_factory=lambda: ["internship"])
    pays: list[str] = field(default_factory=lambda: ["FR"])
    villes: list[str] = field(default_factory=list)
    publiee_depuis_jours: int = 45
    max_par_recherche: int = 100
    exclure_titre: list[str] = field(default_factory=list)
    exclure_entreprises: list[str] = field(default_factory=list)
    lieux: list[str] = field(default_factory=list)
    un_de_ces_termes: list[str] = field(default_factory=list)
    acces_restreint: str = "signaler"
    priorites: list[str] = field(default_factory=list)
    points_minimum: int = 5
    tri: str = "profil"
    nombre: int = 20

    def __post_init__(self):
        for nom in ("mots_cles", "contrat", "pays", "villes", "exclure_titre",
                    "exclure_entreprises", "lieux", "un_de_ces_termes", "priorites"):
            valeur = getattr(self, nom)
            if not isinstance(valeur, list) or not all(isinstance(v, str) for v in valeur):
                raise ErreurRecherche(f"{nom} doit être une liste de textes, par exemple [\"HPC\"].")
        for nom in ("publiee_depuis_jours", "max_par_recherche", "nombre"):
            valeur = getattr(self, nom)
            if not isinstance(valeur, int) or valeur < 1:
                raise ErreurRecherche(f"{nom} doit être un entier d'au moins 1.")
        if not any(m.strip() for m in self.mots_cles):
            raise ErreurRecherche("mots_cles est vide : donner au moins une recherche.")
        if self.acces_restreint not in ACCES:
            raise ErreurRecherche(f"acces_restreint : choisir parmi {', '.join(ACCES)}.")
        if not isinstance(self.points_minimum, int) or self.points_minimum < 0:
            raise ErreurRecherche("points_minimum doit être un entier, 0 ou plus.")
        if self.tri not in TRIS:
            raise ErreurRecherche(f"tri : choisir parmi {', '.join(TRIS)}.")


@dataclass
class Offre:
    slug: str
    titre: str
    entreprise: str
    lieu: str
    date: str
    lien: str
    texte: str
    date_limite: str = ""
    restrictions: list[str] = field(default_factory=list)
    points: int | None = None
    en_commun: list[str] = field(default_factory=list)


def lire_filtres(chemin: Path = FILTRES, **remplacements) -> Filtres:
    """Lit le fichier TOML. Les remplacements non vides passent avant le fichier."""
    if not chemin.exists():
        raise ErreurRecherche(f"Fichier introuvable : {chemin}")
    try:
        donnees = tomllib.loads(chemin.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as e:
        raise ErreurRecherche(f"{chemin} est mal écrit : {e}") from e
    valeurs = {}
    for section, contenu in donnees.items():
        if section not in CLES or not isinstance(contenu, dict):
            raise ErreurRecherche(f"Section inconnue dans {chemin} : {section}")
        inconnues = set(contenu) - CLES[section]
        if inconnues:  # une faute de frappe désactiverait le filtre sans prévenir
            raise ErreurRecherche(f"Clé inconnue dans [{section}] : {', '.join(sorted(inconnues))}")
        valeurs.update(contenu)
    valeurs.update({k: v for k, v in remplacements.items() if v is not None})
    valeurs.setdefault("mots_cles", [])
    return Filtres(**valeurs)


def simplifier(texte: str) -> str:
    """Minuscules, sans accents, espaces et apostrophes uniformes."""
    t = unicodedata.normalize("NFKD", texte.lower())
    t = "".join(c for c in t if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", t.replace("\u2019", "'"))


def contient(texte: str, terme: str) -> bool:
    """Vrai si le mot ou l'expression figure dans le texte, en mots entiers (pluriel admis)."""
    motif = re.escape(simplifier(terme).strip())
    return bool(motif) and re.search(rf"(?<!\w){motif}(?:s|es)?(?!\w)", simplifier(texte)) is not None


class _Texte(HTMLParser):
    BLOCS = {"p", "div", "br", "li", "ul", "ol", "h1", "h2", "h3", "h4", "h5", "h6", "tr", "section"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.morceaux: list[str] = []
        self.masque = 0

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style"):
            self.masque += 1
        elif tag in self.BLOCS:
            self.morceaux.append("\n- " if tag == "li" else "\n")

    def handle_endtag(self, tag):
        if tag in ("script", "style"):
            self.masque = max(0, self.masque - 1)
        elif tag in self.BLOCS:
            self.morceaux.append("\n")

    def handle_data(self, data):
        if not self.masque:
            self.morceaux.append(re.sub(r"\s+", " ", data))


def html_vers_texte(source: str) -> str:
    if not re.search(r"<[a-zA-Z/]", source):
        return html.unescape(source).strip()
    lecteur = _Texte()
    lecteur.feed(source)
    lecteur.close()
    lignes = [re.sub(r"\s+", " ", ligne).strip() for ligne in "".join(lecteur.morceaux).split("\n")]
    texte, puce = [], False
    for ligne in lignes:
        if ligne in ("", "-"):
            puce = puce or ligne == "-"
            continue
        texte.append(f"- {ligne}" if puce and not ligne.startswith("- ") else ligne)
        puce = False
    return "\n".join(texte)


def _appel(chemin: str, parametres: dict | None = None) -> dict:
    url = f"{API}{chemin}"
    if parametres:
        url += "?" + urllib.parse.urlencode(parametres)
    requete = urllib.request.Request(url, headers={"User-Agent": "job-rag-agent", "Accept": "application/json"})
    for essai in range(3):
        try:
            with urllib.request.urlopen(requete, timeout=30) as reponse:
                return json.load(reponse)
        except urllib.error.HTTPError as e:
            if e.code in (429, 502, 503, 504) and essai < 2:
                attente = e.headers.get("Retry-After", "")
                time.sleep(min(int(attente), 60) if attente.isdigit() else 2 ** (essai + 1))
                continue
            if e.code == 404:
                raise ErreurRecherche("Offre introuvable sur freehire.") from e
            detail = e.read(300).decode("utf-8", "replace")
            raise ErreurRecherche(f"freehire a répondu {e.code} : {detail}") from e
        except (urllib.error.URLError, TimeoutError) as e:
            if essai < 2:
                time.sleep(2)
                continue
            raise ErreurRecherche(f"freehire est injoignable : {getattr(e, 'reason', e)}") from e
        except json.JSONDecodeError as e:
            raise ErreurRecherche("Réponse illisible de freehire.") from e
    raise ErreurRecherche("freehire ne répond pas.")


def _ligne(valeur: str | None) -> str:
    """Texte sur une seule ligne : un retour à la ligne casserait offres_gardes.txt."""
    return " ".join((valeur or "").split())


def _vers_offre(brut: dict) -> Offre:
    slug = brut["public_slug"]
    titre = _ligne(brut.get("title")) or "(sans titre)"
    texte = html_vers_texte(brut.get("description") or "")
    return Offre(
        slug=slug,
        titre=titre,
        entreprise=_ligne(brut.get("company")),
        lieu=_ligne(brut.get("location")),
        date=(brut.get("posted_at") or brut.get("created_at") or "")[:10],
        lien=f"https://freehire.me/jobs/{slug}",
        texte=texte,
        date_limite=(brut.get("application_deadline") or "")[:10],
        restrictions=trouver_restrictions(f"{titre}\n{texte}"),
    )


def trouver_restrictions(texte: str) -> list[str]:
    t = simplifier(texte)
    return [nom for nom, motif in RESTRICTIONS.items() if re.search(motif, t)]


def telecharger(f: Filtres) -> tuple[list[Offre], list[str]]:
    """Interroge l'API pour chaque recherche. Renvoie les offres sans doublon et les avertissements."""
    offres: dict[str, Offre] = {}
    avertissements: list[str] = []
    for mots in (m for m in f.mots_cles if m.strip()):
        decalage = 0
        while decalage < f.max_par_recherche:
            parametres = {
                "q": mots,
                "employment_type": ",".join(f.contrat),
                "countries": ",".join(p.lower() for p in f.pays),
                "cities": ",".join(f.villes),
                "posted_within_days": f.publiee_depuis_jours,
                "limit": min(TAILLE_PAGE, f.max_par_recherche - decalage),
                "offset": decalage,
            }
            reponse = _appel("/agent/jobs/search", {k: v for k, v in parametres.items() if v != ""})
            page, meta = reponse.get("data") or [], reponse.get("meta") or {}
            for nom in meta.get("ignored_params") or []:
                message = f"filtre ignoré par freehire : {nom if isinstance(nom, str) else json.dumps(nom)}"
                if message not in avertissements:
                    avertissements.append(message)
            for brut in page:
                if brut["public_slug"] not in offres:
                    offres[brut["public_slug"]] = _vers_offre(brut)
            decalage += len(page)
            total = meta.get("total", 0)
            if not page or decalage >= total:
                break
        else:
            if total > decalage:
                avertissements.append(f"« {mots} » : {decalage} offres lues sur {total} (max_par_recherche)")
    return list(offres.values()), avertissements


def filtrer(offres: list[Offre], f: Filtres) -> tuple[list[Offre], dict[str, int]]:
    """Applique les filtres locaux. Renvoie aussi le nombre d'offres retirées par motif."""
    gardees: list[Offre] = []
    retirees: dict[str, int] = {}
    vues: set[tuple[str, str, str]] = set()
    for o in offres:
        identite = (simplifier(o.titre), simplifier(o.entreprise), simplifier(o.lieu))
        if any(contient(o.titre, t) for t in f.exclure_titre):
            motif = "titre exclu"
        elif any(contient(o.entreprise, e) for e in f.exclure_entreprises):
            motif = "entreprise exclue"
        elif f.lieux and not any(contient(o.lieu, x) for x in f.lieux):
            motif = "autre lieu"
        elif f.un_de_ces_termes and not any(contient(f"{o.titre}\n{o.texte}", t) for t in f.un_de_ces_termes):
            motif = "aucun des termes demandés"
        elif f.acces_restreint == "ecarter" and o.restrictions:
            motif = "accès restreint"
        elif identite in vues:
            motif = "doublon"
        else:
            vues.add(identite)
            if f.acces_restreint == "ignorer":
                o.restrictions = []
            gardees.append(o)
            continue
        retirees[motif] = retirees.get(motif, 0) + 1
    return gardees, retirees


POINTS_TITRE, POINTS_TEXTE, POINTS_PROFIL = 5, 3, 1


def noter(offres: list[Offre], priorites: list[str], profil: list[str]) -> None:
    """Donne des points à chaque offre, avec les termes qui les expliquent.

    Une priorité vaut 5 points dans le titre, 3 dans le texte. Chaque autre terme
    technique commun à l'offre et au profil indexé vaut 1 point.
    """
    for o in offres:
        o.points, o.en_commun = 0, []
        for priorite in priorites:
            variantes = [v.strip() for v in priorite.split("|") if v.strip()]
            dans_titre = next((v for v in variantes if contient(o.titre, v)), None)
            trouvee = dans_titre or next((v for v in variantes if contient(o.texte, v)), None)
            if trouvee:
                o.points += POINTS_TITRE if dans_titre else POINTS_TEXTE
                o.en_commun.append(trouvee)
        if profil:
            communs, _ = compare_offer(f"{o.titre}\n{o.texte}", profil)
            deja = {simplifier(v.strip()) for p in priorites for v in p.split("|")}
            autres = [c for c in communs if simplifier(c) not in deja]
            o.points += POINTS_PROFIL * len(autres)
            o.en_commun += autres


def _lire_profil() -> list[str]:
    from mcp_server import _profile  # importé ici : inutile pour le tri par date

    return _profile()[1]


def trier(offres: list[Offre], f: Filtres) -> tuple[list[Offre], str | None]:
    par_date = sorted(offres, key=lambda o: o.date, reverse=True)
    if f.tri == "date" or not offres:
        return par_date, None
    profil, probleme = [], None
    try:
        profil = _lire_profil()
    except Exception as e:  # index absent ou illisible : les priorités suffisent pour trier
        probleme = f"CV indexé illisible, classement fait avec les priorités seules : {e}"
    noter(par_date, f.priorites, profil)
    return sorted(par_date, key=lambda o: o.points, reverse=True), probleme


def _base(slug: str) -> str:
    """Identifiant sans son suffixe aléatoire : deux copies d'une offre ont la même base."""
    return slug.rsplit("-", 1)[0]


def lire_gardees() -> dict[int, str]:
    """Offres de offres_gardes.txt : numéro, puis identifiant freehire."""
    if not GARDEES.exists():
        return {}
    gardees, numero = {}, None
    for ligne in GARDEES.read_text(encoding="utf-8").splitlines():
        if entete := re.match(r"\s*N°\s*(\d+)\b", ligne):
            numero = int(entete[1])
        elif (lien := re.match(r"\s*https://freehire\.me/jobs/([A-Za-z0-9_-]+)\s*$", ligne)) and numero is not None:
            gardees[numero] = lien[1]
            numero = None
    return gardees


def ajouter(offres: list[Offre]) -> list[int]:
    """Ajoute les offres à la fin de offres_gardes.txt. Renvoie leurs numéros."""
    if not offres:
        return []
    premier = max(lire_gardees(), default=0) + 1
    numeros = list(range(premier, premier + len(offres)))
    jour = date.today().strftime("%d/%m/%Y")
    blocs = [f"=== Recherche du {jour} : {len(offres)} nouvelle(s) offre(s) ==="]
    blocs += [decrire(o, n) for o, n in zip(offres, numeros)]
    debut = ""
    if GARDEES.exists() and GARDEES.stat().st_size:
        debut = "\n" if GARDEES.read_bytes().endswith(b"\n") else "\n\n"
    with GARDEES.open("a", encoding="utf-8") as fichier:
        fichier.write(debut + "\n\n".join(blocs) + "\n")
    return numeros


def chercher(f: Filtres) -> dict:
    """Cherche, compare à offres_gardes.txt et y ajoute les offres absentes."""
    trouvees, avertissements = telecharger(f)
    retenues, retirees = filtrer(trouvees, f)
    connues = {_base(slug) for slug in lire_gardees().values()}
    nouvelles = [o for o in retenues if _base(o.slug) not in connues]
    deja = len(retenues) - len(nouvelles)
    triees, probleme = trier(nouvelles, f)
    if probleme:
        avertissements.append(probleme)
    if f.tri == "profil":
        assez = [o for o in triees if o.points >= f.points_minimum]
        if len(assez) < len(triees):
            retirees[f"moins de {f.points_minimum} points"] = len(triees) - len(assez)
        triees = assez
    numeros = ajouter(triees)
    return {
        "nouvelles": list(zip(numeros, triees)),
        "nombre_affiche": f.nombre,
        "trouvees": len(trouvees),
        "deja_gardees": deja,
        "retirees": retirees,
        "avertissements": avertissements,
    }


def enregistrer(o: Offre) -> Path:
    """Écrit l'offre dans data/offres/, prête pour tailor_offer."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", o.slug):
        raise ErreurRecherche(f"Identifiant d'offre invalide : {o.slug}")
    DOSSIER.mkdir(parents=True, exist_ok=True)
    chemin = DOSSIER / f"{o.slug[:120]}.txt"
    entete = [o.titre, f"Entreprise : {o.entreprise}", f"Lieu : {o.lieu}", f"Publiée le : {o.date}", f"Lien : {o.lien}"]
    if o.date_limite:
        entete.append(f"Date limite : {o.date_limite}")
    if o.restrictions:
        entete.append(f"Accès à vérifier : {', '.join(o.restrictions)}")
    chemin.write_text("\n".join(entete) + f"\n\n{o.texte}\n", encoding="utf-8")
    return chemin


def enregistrer_slug(slug: str) -> Path:
    """Enregistre une offre à partir de son identifiant ou de son lien freehire."""
    slug = slug.strip().split("?")[0].rstrip("/").rsplit("/", 1)[-1]
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", slug):
        raise ErreurRecherche(f"Identifiant d'offre invalide : {slug}")
    brut = _appel(f"/jobs/{slug}").get("data")
    if not brut:
        raise ErreurRecherche("Offre introuvable sur freehire.")
    if brut.get("closed_at"):
        raise ErreurRecherche(f"Cette offre est fermée depuis le {brut['closed_at'][:10]}.")
    return enregistrer(_vers_offre(brut))


def enregistrer_numero(numero: int) -> Path:
    """Télécharge le texte d'une offre de offres_gardes.txt, désignée par son numéro."""
    gardees = lire_gardees()
    if numero not in gardees:
        raise ErreurRecherche(f"Pas d'offre N°{numero} dans {GARDEES}.")
    return enregistrer_slug(gardees[numero])


def decrire(o: Offre, numero: int) -> str:
    points = f"  [{o.points} pts]" if o.points is not None else ""
    limite = f", date limite {o.date_limite}" if o.date_limite else ""
    lignes = [f"N°{numero}  {o.titre}{points}", f"    {o.entreprise}, {o.lieu}, publiée le {o.date or 'date inconnue'}{limite}"]
    if o.en_commun:
        lignes.append(f"    En commun : {', '.join(o.en_commun)}")
    if o.restrictions:
        lignes.append(f"    Accès à vérifier : {', '.join(o.restrictions)}")
    lignes.append(f"    {o.lien}")
    return "\n".join(lignes)


def afficher(r: dict) -> str:
    nouvelles, nombre = r["nouvelles"], r["nombre_affiche"]
    lignes = [decrire(o, n) for n, o in nouvelles[:nombre]]
    if len(nouvelles) > nombre:
        lignes.append(f"... et {len(nouvelles) - nombre} autres dans {GARDEES}")
    bilan = f"{r['trouvees']} offres trouvées, {r['deja_gardees']} déjà dans {GARDEES}, {len(nouvelles)} ajoutées."
    if r["retirees"]:
        bilan += "\nRetirées par les filtres : " + ", ".join(f"{n} ({motif})" for motif, n in r["retirees"].items()) + "."
    lignes.append("\n".join([bilan] + [f"Attention, {a}" for a in r["avertissements"]]))
    if nouvelles:
        lignes.append("Pour adapter le CV à une offre : python query_and_tailor.py NUMÉRO")
    return "\n\n".join(lignes)


def main(arguments: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=f"Cherche des offres selon filtres.toml et ajoute les nouvelles à {GARDEES}.")
    p.add_argument("--filtres", type=Path, default=FILTRES, help="autre fichier de filtres")
    p.add_argument("--mots", nargs="+", help="remplace mots_cles (une recherche par argument)")
    p.add_argument("--pays", nargs="+", help="remplace pays, ex. --pays FR BE")
    p.add_argument("--lieux", nargs="+", help="remplace lieux")
    p.add_argument("--jours", type=int, help="remplace publiee_depuis_jours")
    p.add_argument("--nombre", type=int, help="nombre d'offres affichées")
    p.add_argument("--tri", choices=TRIS)
    p.add_argument("--acces", choices=ACCES, help="offres à accès restreint")
    a = p.parse_args(arguments)
    try:
        f = lire_filtres(a.filtres, mots_cles=a.mots, pays=a.pays, lieux=a.lieux, publiee_depuis_jours=a.jours,
                         nombre=a.nombre, tri=a.tri, acces_restreint=a.acces)
        print(afficher(chercher(f)))
        return 0
    except ErreurRecherche as e:
        print(f"Erreur : {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
