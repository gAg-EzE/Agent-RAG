from pathlib import Path
import re

INCLUDE_RE = re.compile(r"\\(input|include|subfile)\{([^}]+)\}")
IGNORE_STEMS = {"preamble", "header", "style", "macros", "config"}


def resolve_tex_path(base_dir: Path, target: str) -> Path | None:
    target = target.strip().strip('"')
    candidate = (base_dir / target).resolve()
    if candidate.suffix != ".tex":
        with_tex = candidate.with_suffix(".tex")
        if with_tex.exists():
            return with_tex
    return candidate if candidate.exists() else None


def expand_latex_project(
    entry_file: Path,
    ignore_stems: set[str] = IGNORE_STEMS,
    visited: set[Path] | None = None,
) -> list[tuple[Path, str]]:
    """
    Retourne une liste ordonnée de (fichier_source, contenu_résolu).
    """
    if visited is None:
        visited = set()

    resolved = entry_file.resolve()
    if resolved in visited:
        return []
    visited.add(resolved)

    if resolved.stem.lower() in ignore_stems:
        return []

    raw = resolved.read_text(encoding="utf-8", errors="ignore")
    # Retire les commentaires avant de chercher les inclusions
    lines = [re.sub(r"(?<!\\)%.*", "", line) for line in raw.splitlines()]
    text = "\n".join(lines)

    segments: list[tuple[Path, str]] = []
    last_end = 0

    for match in INCLUDE_RE.finditer(text):
        before = text[last_end : match.start()]
        if before.strip():
            segments.append((resolved, before))

        inc_path = resolve_tex_path(resolved.parent, match.group(2))
        if inc_path is not None:
            segments.extend(expand_latex_project(inc_path, ignore_stems, visited))
        last_end = match.end()

    tail = text[last_end:]
    if tail.strip():
        segments.append((resolved, tail))

    return segments
