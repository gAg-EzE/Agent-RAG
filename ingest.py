from pathlib import Path
import chromadb
import ollama

from fact_check import normalize
from latex_chunker import chunk_latex_cv
from latex_loader import IGNORE_STEMS, expand_latex_project

# Chemins absolus : le serveur MCP peut être lancé depuis n'importe quel dossier.
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
CV_ENTRY_FILE = DATA_DIR / "cv" / "cv.tex"
DB_DIR = str(BASE_DIR / "db")
EMBED_MODEL = "nomic-embed-text"
COLLECTION_NAME = "mon_profil_hpc"
# Dossiers de data/ qui ne décrivent pas le profil.
EXCLUDED_DIRS = {"offres", "cv_exemple"}


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 150) -> list[str]:
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return chunks


def _has_content(text: str) -> bool:
    """Écarte les extraits réduits à des commandes LaTeX (\\clearpage, \\end{document})."""
    return len(normalize(text).split()) >= 5


def _rel_source(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def run_ingestion(
    data_dir: Path = DATA_DIR,
    cv_entry_file: Path = CV_ENTRY_FILE,
    db_dir: str = DB_DIR,
    embed_model: str = EMBED_MODEL,
    collection_name: str = COLLECTION_NAME,
    ignore_stems: set[str] | None = None,
) -> dict:
    stems_to_ignore = ignore_stems if ignore_stems is not None else IGNORE_STEMS

    docs, metadatas, ids, embeddings = [], [], [], []
    indexed_tex_files: set[Path] = set()
    idx = 0

    # 1. Projet LaTeX multi-fichiers (résolution depuis main.tex, en-têtes ignorés)
    if cv_entry_file.exists():
        entry_rel = _rel_source(cv_entry_file, data_dir)
        segments = expand_latex_project(cv_entry_file, ignore_stems=stems_to_ignore)

        for src_path, seg_text in segments:
            indexed_tex_files.add(src_path.resolve())
            src_rel = _rel_source(src_path, data_dir)

            for item in chunk_latex_cv(seg_text):
                if not _has_content(item["text"]):
                    continue
                res = ollama.embeddings(model=embed_model, prompt=item["text"])
                docs.append(item["text"])
                metadatas.append(
                    {
                        "entry_file": entry_rel,
                        "source_file": src_rel,
                        "section": item["section"],
                        "format": "tex",
                    }
                )
                ids.append(f"chunk_{idx}")
                embeddings.append(res["embedding"])
                idx += 1

    # 2. Autres documents (.md, .txt) hors offres/ et cv_exemple/ + éventuels .tex isolés non inclus
    for file_path in sorted(data_dir.rglob("*")):
        if not file_path.is_file() or EXCLUDED_DIRS & set(file_path.relative_to(data_dir).parts):
            continue

        if file_path.suffix == ".tex":
            if (
                file_path.resolve() in indexed_tex_files
                or file_path.stem.lower() in stems_to_ignore
                or file_path.stem.endswith("_1p")
                or file_path.stem in {"cv_1page", "section_headline"}
            ):
                continue
            content = file_path.read_text(encoding="utf-8", errors="ignore")
            src_rel = _rel_source(file_path, data_dir)
            for item in chunk_latex_cv(content):
                if not _has_content(item["text"]):
                    continue
                res = ollama.embeddings(model=embed_model, prompt=item["text"])
                docs.append(item["text"])
                metadatas.append(
                    {
                        "entry_file": src_rel,
                        "source_file": src_rel,
                        "section": item["section"],
                        "format": "tex",
                    }
                )
                ids.append(f"chunk_{idx}")
                embeddings.append(res["embedding"])
                idx += 1
        elif file_path.suffix in {".md", ".txt"} and file_path.name != "README_COMPILATION.md":
            content = file_path.read_text(encoding="utf-8", errors="ignore")
            src_rel = _rel_source(file_path, data_dir)
            for chunk in chunk_text(content):
                if not chunk.strip():
                    continue
                res = ollama.embeddings(model=embed_model, prompt=chunk)
                docs.append(chunk)
                metadatas.append(
                    {
                        "source_file": src_rel,
                        "section": "document",
                        "format": file_path.suffix.lstrip("."),
                    }
                )
                ids.append(f"chunk_{idx}")
                embeddings.append(res["embedding"])
                idx += 1

    if not docs:
        raise ValueError(
            f"Aucun document à indexer dans {data_dir}. Placer un CV LaTeX dans {cv_entry_file}."
        )

    # L'ancien index n'est remplacé qu'une fois tous les embeddings calculés :
    # si Ollama est arrêté, il reste utilisable.
    client = chromadb.PersistentClient(path=str(db_dir))
    if collection_name in {getattr(c, "name", c) for c in client.list_collections()}:
        client.delete_collection(collection_name)
    collection = client.create_collection(name=collection_name)
    collection.add(
        ids=ids,
        documents=docs,
        metadatas=metadatas,
        embeddings=embeddings,
    )

    return {
        "collection": collection_name,
        "chunks_indexed": len(docs),
        "tex_files_included": sorted(_rel_source(p, data_dir) for p in indexed_tex_files),
    }


if __name__ == "__main__":
    summary = run_ingestion()
    print(summary)
