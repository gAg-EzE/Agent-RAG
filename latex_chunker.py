import re
from typing import Dict, List

# Capture :
# - Groupe 1 : \section{Titre}, \section*{Titre}, \subsection{Titre}
# - Groupe 2 : \sectionTitle{Titre}{icone_optionnelle}
SECTION_PATTERN = re.compile(
    r"\\(?:sub)?section\*?\s*\{([^}]+)\}|\\sectionTitle\s*\{([^}]+)\}(?:\s*\{[^}]*\})?"
)


def clean_latex_text(text: str) -> str:
    """Nettoie légèrement les commentaires LaTeX et les espaces superflus."""
    lines = []
    for line in text.splitlines():
        # Ignore les lignes entièrement commentées
        if line.lstrip().startswith("%"):
            continue
        lines.append(line)
    cleaned = "\n".join(lines)
    # Réduit les sauts de ligne multiples
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def extract_section_title(match: re.Match) -> str:
    """Extrait le nom de la section depuis la correspondance regex."""
    title = match.group(1) or match.group(2) or "En-tête"
    return title.strip()


def split_long_content(content: str, max_chars: int = 1200) -> List[str]:
    """Découpe une section trop longue par paragraphes/blocs."""
    if len(content) <= max_chars:
        return [content]

    blocks = content.split("\n\n")
    parts: List[str] = []
    current = ""

    for block in blocks:
        candidate = f"{current}\n\n{block}".strip() if current else block
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                parts.append(current)
            current = block

    if current:
        parts.append(current)

    return parts


def chunk_latex(text: str, source_file: str, max_chars: int = 1200) -> List[Dict[str, str]]:
    """
    Découpe un document LaTeX en chunks avec métadonnées (source_file, section, content).
    """
    cleaned_text = clean_latex_text(text)
    if not cleaned_text:
        return []

    matches = list(SECTION_PATTERN.finditer(cleaned_text))
    chunks: List[Dict[str, str]] = []

    # Cas 1 : aucune section trouvée dans le fichier
    if not matches:
        for part in split_long_content(cleaned_text, max_chars=max_chars):
            chunks.append(
                {
                    "source_file": source_file,
                    "section": "En-tête",
                    "text": part,
                }
            )
        return chunks

    # Cas 2 : contenu présent avant la première section
    preamble = cleaned_text[: matches[0].start()].strip()
    if preamble:
        for part in split_long_content(preamble, max_chars=max_chars):
            chunks.append(
                {
                    "source_file": source_file,
                    "section": "En-tête",
                    "text": part,
                }
            )

    # Cas 3 : parcours de chaque section détectée
    for i, match in enumerate(matches):
        section_name = extract_section_title(match)
        start = match.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(cleaned_text)
        section_body = cleaned_text[start:end].strip()

        if not section_body:
            continue

        for part in split_long_content(section_body, max_chars=max_chars):
            chunks.append(
                {
                    "source_file": source_file,
                    "section": section_name,
                    "text": part,
                }
            )

    return chunks
    
def chunk_latex_cv(
    text: str,
    source_file: str = "",
    max_chars: int = 1200,
) -> List[Dict[str, str]]:
    """Point d'entrée attendu par ingest.py."""
    return chunk_latex(text=text, source_file=source_file, max_chars=max_chars)
