"""Vérification heuristique d'une réponse LLM contre le profil indexé.

Contrôles :
- chiffres absents du profil ;
- outils / notions techniques absents du profil ;
- mélange de projets : chiffres tirés d'un projet, outils tirés d'un autre ;
- faux écarts : outil déclaré « absent » alors qu'il figure dans le profil ;
- domaines et méthodes de l'offre présentés comme une expérience du candidat.

C'est une heuristique : elle ne détecte pas une affirmation reformulée
(« optimisé » au lieu de « mesuré ») si aucun mot de la liste n'est en jeu.
"""

import re
from dataclasses import dataclass, field

# Termes techniques surveillés (minuscules). Un terme cité dans la réponse
# doit apparaître dans le profil.
KNOWN_TERMS = [
    # Ordonnancement / cluster
    "slurm", "munge", "nfs", "partition", "qos", "sbatch", "srun", "slurmdbd",
    "cgroups", "pbs", "torque", "lsf", "lustre", "gpfs", "infiniband",
    "proxmox", "hyper-v", "debian", "ansible", "spack", "easybuild",
    "grafana", "prometheus", "kubernetes",
    # Parallélisme
    "mpi", "openmpi", "open mpi", "openmp", "cuda", "opencl", "sycl", "kokkos",
    "gpu", "igpu", "avx", "intrinsics", "vectorisation", "blocking",
    # Profilage
    "perf", "vtune", "gprof", "valgrind", "likwid", "papi", "rapl",
    "joular core", "asan", "ubsan",
    # Logiciels / langages
    "docker", "singularity", "git", "gitlab", "pytorch", "tensorflow", "hdf5",
    "paraview", "vtk", "scipy", "numpy", "python", "fortran", "julia", "c++",
    "blas", "lapack", "petsc", "mkl", "quantum espresso",
    # Formats
    "fp32", "fp16", "bf16", "int8", "resnet",
]

# Domaines et méthodes souvent cités dans les offres. Le modèle les recopie
# volontiers comme des acquis : ils ne sont signalés que dans une phrase qui
# parle du candidat, car une lettre peut nommer le sujet du stage.
CONCEPT_TERMS = [
    # Parallélisme et performance
    "équilibrage de charge", "load balancing", "partitionnement", "scalabilité",
    "passage à l'échelle", "précision mixte",
    "raffinement itératif", "tolérance aux pannes", "communication asynchrone",
    # Simulation
    "cfd", "mécanique des fluides", "euler-lagrange", "lagrangien", "eulérien",
    "diphasique", "spray", "combustion", "turbulence", "turbulent", "les",
    "navier-stokes", "volumes finis", "éléments finis", "différences finies",
    "lattice boltzmann", "lbm", "multigrille", "maillage", "maillage non structuré",
    "réduction de modèle", "quantification d'incertitude", "dynamique moléculaire",
    # Apprentissage
    "deep learning", "apprentissage profond", "machine learning",
    "apprentissage automatique", "gnn", "modèle de diffusion",
    "apprentissage par renforcement", "transformer",
]
# Mots français qui se confondent avec un sigle : comparés en majuscules.
CASE_SENSITIVE = {"les": "LES"}

# Une phrase qui contient l'un de ces mots parle du parcours du candidat.
CLAIM_RE = re.compile(
    r"\bj['’]ai\b|\bmon\b|\bma\b|\bmes\b|expérience|compétence|maîtris|formation|"
    r"\bacquis|dans le cv|réalisé|développé|contribu"
)

# Une intention (« je souhaite approfondir mes connaissances en... ») n'est pas un
# acquis, sauf si la même phrase affirme aussi une expérience.
INTENT_RE = re.compile(
    r"\bsouhait|\bvoudrais|\baimerais|\bapprendre|\bdécouvrir|\bapprofondir|\bm['’]intéress"
)
STRONG_CLAIM_RE = re.compile(
    r"\bj['’]ai\b|expérience|compétence|maîtris|\bacquis|dans le cv|réalisé|développé"
)

# Formulations qui sur-vendent souvent le profil : acceptées seulement si
# elles figurent telles quelles dans le profil.
RISKY_PHRASES = [
    "efficacité énergétique",
    "optimisation énergétique",
    "optimisation de la consommation",
    "réduisant la consommation",
    "réduction de la consommation",
    "gestion des ressources",
    "en production",
]

# Noms de projets : un outil cité à côté d'un nom de projet doit figurer
# dans l'extrait qui décrit ce projet.
PROJECT_ANCHORS = ["poisson", "seirs", "ssgemm", "rössler", "homelab", "resnet", "proxmox"]

# Sections du profil qui listent des compétences sans les rattacher à un projet :
# exclues du contrôle de mélange de projets.
SKILL_SECTIONS = {"Compétences", "En-tête"}


@dataclass
class Chunk:
    text: str  # normalisé
    source_file: str
    section: str


@dataclass
class Issue:
    unit: str
    problems: list[str] = field(default_factory=list)


def normalize(text: str) -> str:
    t = text
    t = re.sub(r"(\d)\{,\}(\d)", r"\1,\2", t)          # 0{,}03 -> 0,03
    t = re.sub(r"(\d)\\,(\d)", r"\1\2", t)             # 20\,000 -> 20000
    t = re.sub(r"(\d)[ \u00a0\u202f](\d{3})\b", r"\1\2", t)  # 20 000 -> 20000
    t = re.sub(r"(\d)\.(\d)", r"\1,\2", t)             # 0.03 -> 0,03
    # Listes « 1,2,4 » : séparer pour ne pas lire un décimal 1,2
    t = re.sub(r"\b\d+(?:,\d+){2,}\b", lambda m: m.group().replace(",", " , "), t)
    t = t.replace("\\_", "_").replace("\\times", "×")
    t = re.sub(r"\\[a-zA-Z]+\*?", " ", t)              # commandes LaTeX
    t = re.sub(r"[{}$~]", " ", t)
    t = t.lower()
    return re.sub(r"\s+", " ", t)


def _numbers(text: str) -> set[str]:
    return set(re.findall(r"(?<![\w,])\d+(?:,\d+)?(?![\d])", text))


def _has_number(text: str, num: str) -> bool:
    return re.search(rf"(?<![\d,]){re.escape(num)}(?![\d]|,\d)", text) is not None


def _has_term(text: str, term: str) -> bool:
    return re.search(rf"(?<![\w+-]){re.escape(term)}s?(?![\w+])", text) is not None


def _terms(text: str) -> set[str]:
    found = {t for t in KNOWN_TERMS if _has_term(text, t)}
    if "openmpi" in found or "open mpi" in found:
        found.discard("mpi")  # « Open MPI » ne doit pas compter deux fois
    return found


def _is_claim(sentence: str) -> bool:
    low = sentence.lower()
    if INTENT_RE.search(low):
        return STRONG_CLAIM_RE.search(low) is not None
    return CLAIM_RE.search(low) is not None


def _concepts(raw: str) -> set[str]:
    """Domaines et méthodes de CONCEPT_TERMS cités dans un texte brut."""
    norm = normalize(raw).replace("’", "'")
    found = set()
    for term in CONCEPT_TERMS:
        if term in CASE_SENSITIVE:
            if re.search(rf"\b{CASE_SENSITIVE[term]}\b", raw):
                found.add(term)
        elif _has_term(norm, term):
            found.add(term)
    return found


def compare_offer(offer: str, profile_docs: list[str]) -> tuple[list[str], list[str]]:
    """Termes connus de l'offre, séparés en (présents, absents) du profil."""
    profile = "\n".join(profile_docs)
    corpus = normalize(profile)
    terms = _terms(normalize(offer))
    present = {t for t in terms if _has_term(corpus, t)}
    concepts = _concepts(offer)
    known = _concepts(profile)
    return sorted(present | (concepts & known)), sorted((terms - present) | (concepts - known))


def _units(response: str) -> list[tuple[str, bool, bool]]:
    """Découpe la réponse en unités (puces, paragraphes).

    Renvoie (texte, est_dans_section_ecarts, est_une_puce).
    """
    units: list[tuple[str, bool, bool]] = []
    in_gaps = False
    para: list[str] = []

    def flush():
        if para:
            units.append((" ".join(para), in_gaps, False))
            para.clear()

    for raw in response.splitlines():
        line = raw.strip()
        if not line or line.startswith("```") or line.startswith("\\begin") or line.startswith("\\end"):
            flush()
            continue
        low = line.lower()
        is_heading = line.startswith("#") or (line.startswith("**") and line.rstrip(" :").endswith("**"))
        if is_heading:
            flush()
            if "écart" in low or "absent" in low:
                in_gaps = True
            elif line.startswith("#") or "match" in low or "présent" in low:
                in_gaps = False
            continue
        is_item = re.match(r"^(\\item|[-*•]|\d+[.)])\s+", line)
        if is_item:
            flush()
            line = re.sub(r"^(\\item|[-*•]|\d+[.)])\s+", "", line)
            units.append((line, in_gaps, True))
        else:
            para.append(line)
    flush()
    return units


def check_response(
    response: str, chunks: list[Chunk], profile_docs: list[str] | None = None
) -> list[Issue]:
    corpus = " \n ".join(c.text for c in chunks)
    known_concepts = _concepts("\n".join(profile_docs or [c.text for c in chunks]))
    project_chunks = [c for c in chunks if c.section not in SKILL_SECTIONS]
    issues: list[Issue] = []

    for unit, in_gaps, is_item in _units(response):
        # Les noms de fichiers cités comme sources ne sont pas des affirmations.
        cleaned = re.sub(r"[\w/.-]+\.(tex|md|txt)", " ", unit)
        norm = normalize(cleaned)
        issue = Issue(unit=unit)
        terms = _terms(norm)

        if in_gaps:
            false_gaps = sorted(t for t in terms if _has_term(corpus, t))
            if false_gaps:
                issue.problems.append(
                    "faux écart, ces éléments figurent dans le profil : " + ", ".join(false_gaps)
                )
        else:
            missing_nums = sorted(n for n in _numbers(norm) if not _has_number(corpus, n))
            if missing_nums:
                issue.problems.append("chiffres absents du profil : " + ", ".join(missing_nums))

            missing_terms = sorted(t for t in terms if not _has_term(corpus, t))
            if missing_terms:
                issue.problems.append("absent du profil : " + ", ".join(missing_terms))

            # Puces : tout est une affirmation. Paragraphes : phrase par phrase.
            sentences = re.split(r"(?<=[.!?])\s+", cleaned)
            invented: set[str] = set()
            for sentence in sentences:
                if is_item or _is_claim(sentence):
                    invented |= _concepts(sentence) - known_concepts
            if invented:
                issue.problems.append(
                    "présenté comme un acquis, absent du profil : " + ", ".join(sorted(invented))
                )

            risky = [p for p in RISKY_PHRASES if p in norm and p not in corpus]
            if risky:
                issue.problems.append(
                    "formulation absente du profil (à vérifier) : « " + " », « ".join(risky) + " »"
                )

            # Mélange de projets : les chiffres significatifs (décimaux ou >= 10)
            # et les noms de projets doivent venir d'un même extrait, et les outils
            # cités doivent figurer dans cet extrait.
            sig_nums = {
                n for n in _numbers(norm)
                if _has_number(corpus, n) and ("," in n or int(n) >= 10)
                and not re.fullmatch(r"20[0-9]{2}", n)  # années
            }
            anchors = {a for a in PROJECT_ANCHORS if _has_term(norm, a)}
            if sig_nums or anchors:
                holders = [
                    c for c in project_chunks
                    if all(_has_number(c.text, n) for n in sig_nums)
                    and all(_has_term(c.text, a) for a in anchors)
                ]
                keys = ", ".join(sorted(sig_nums | anchors))
                if not holders:
                    issue.problems.append(
                        f"éléments venant d'extraits différents (mélange de projets ?) : {keys}"
                    )
                else:
                    known = {t for t in terms if _has_term(corpus, t)} - anchors
                    foreign = sorted(t for t in known if not any(_has_term(c.text, t) for c in holders))
                    if foreign:
                        src = ", ".join(sorted({c.source_file for c in holders}))
                        issue.problems.append(
                            f"« {keys} » vient de {src}, qui ne mentionne pas : "
                            f"{', '.join(foreign)} (mélange de projets ?)"
                        )

        if issue.problems:
            issues.append(issue)
    return issues


def format_report(issues: list[Issue]) -> str:
    header = "### Vérification automatique contre le profil indexé\n\n"
    note = (
        "\n\n_Contrôle heuristique : chiffres, outils et quelques formulations. "
        "Une affirmation reformulée peut lui échapper, relire avant d'utiliser._"
    )
    if not issues:
        return header + "Aucun problème détecté." + note
    lines = []
    for i in issues:
        excerpt = i.unit if len(i.unit) <= 140 else i.unit[:137] + "..."
        lines.append(f"- « {excerpt} »")
        lines.extend(f"  - {p}" for p in i.problems)
    return header + f"{len(issues)} passage(s) à corriger :\n\n" + "\n".join(lines) + note
