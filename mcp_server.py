import math
from pathlib import Path

import chromadb
import ollama
from fastmcp import FastMCP

from fact_check import Chunk, check_response, format_report, normalize

from ingest import (
    COLLECTION_NAME,
    CV_ENTRY_FILE,
    DATA_DIR,
    DB_DIR,
    EMBED_MODEL,
    run_ingestion,
)

LLM_MODEL = "qwen2.5:7b-instruct"
OFFERS_DIR = DATA_DIR / "offres"

# nomic-embed-text refuse les textes trop longs (2048 jetons) : une offre est
# découpée en morceaux avant le calcul de son embedding.
MAX_EMBED_CHARS = 1500
NUM_CTX = 8192
# Environ 3 caractères par jeton en français, en gardant 2000 jetons pour la réponse.
MAX_PROMPT_CHARS = 18000

mcp = FastMCP("Job RAG HPC Server")


def _get_collection():
    client = chromadb.PersistentClient(path=DB_DIR)
    return client.get_collection(COLLECTION_NAME)


def _profile_chunks() -> list[Chunk]:
    """Tout le profil indexé, pour vérifier la réponse du LLM."""
    data = _get_collection().get(include=["documents", "metadatas"])
    return [
        Chunk(
            text=normalize(doc),
            source_file=(meta or {}).get("source_file", ""),
            section=(meta or {}).get("section", ""),
        )
        for doc, meta in zip(data["documents"], data["metadatas"])
    ]


def _split_text(text: str, max_chars: int = MAX_EMBED_CHARS) -> list[str]:
    """Découpe un texte entre les mots, en morceaux d'au plus max_chars caractères."""
    pieces: list[str] = []
    current = ""
    for word in text.split():
        while len(word) > max_chars:
            if current:
                pieces.append(current)
                current = ""
            pieces.append(word[:max_chars])
            word = word[max_chars:]
        candidate = f"{current} {word}".strip()
        if len(candidate) > max_chars:
            pieces.append(current)
            current = word
        else:
            current = candidate
    if current:
        pieces.append(current)
    return pieces


def _embed_query(text: str) -> list[float]:
    """Embedding d'une requête de longueur quelconque (moyenne de ses morceaux)."""
    pieces = _split_text(text)
    if not pieces:
        raise ValueError("Le texte est vide : vérifier le fichier de l'offre.")
    vectors = [
        list(ollama.embeddings(model=EMBED_MODEL, prompt=p)["embedding"]) for p in pieces
    ]
    if len(vectors) == 1:
        return vectors[0]
    mean = [sum(values) / len(vectors) for values in zip(*vectors)]
    # La moyenne raccourcit le vecteur : on lui rend la norme habituelle pour que
    # les distances restent comparables à celles des extraits indexés.
    target = sum(math.hypot(*v) for v in vectors) / len(vectors)
    norm = math.hypot(*mean)
    return [x * target / norm for x in mean] if norm else mean


@mcp.tool
def reindex_profile(ignore_extra_stems: list[str] | None = None) -> dict:
    """Ré-indexe le CV LaTeX multi-fichiers et les notes (.md/.txt) dans ChromaDB."""
    stems = {"preamble", "header", "style", "macros", "config"}
    if ignore_extra_stems:
        stems.update(s.lower() for s in ignore_extra_stems)

    return run_ingestion(
        data_dir=DATA_DIR,
        cv_entry_file=CV_ENTRY_FILE,
        db_dir=DB_DIR,
        embed_model=EMBED_MODEL,
        collection_name=COLLECTION_NAME,
        ignore_stems=stems,
    )


@mcp.tool
def search_profile(
    query: str,
    top_k: int = 5,
    section: str | None = None,
    source_file: str | None = None,
) -> list[dict]:
    """Recherche sémantique dans le profil indexé, avec traçabilité source_file et section."""
    collection = _get_collection()
    q_emb = _embed_query(query)

    where_clauses = []
    if section:
        where_clauses.append({"section": section})
    if source_file:
        where_clauses.append({"source_file": source_file})

    where = None
    if len(where_clauses) == 1:
        where = where_clauses[0]
    elif len(where_clauses) > 1:
        where = {"$and": where_clauses}

    results = collection.query(
        query_embeddings=[q_emb],
        n_results=top_k,
        where=where,
    )

    hits = []
    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        hits.append(
            {
                "source_file": meta.get("source_file"),
                "section": meta.get("section"),
                "distance": dist,
                "document": doc,
            }
        )
    return hits


@mcp.tool
def tailor_offer(offer_text: str, top_k: int = 4) -> str:
    """Adapte les points clés du CV et l'accroche à une offre en s'appuyant uniquement sur le RAG."""
    # Retire les espaces de mise en page (pdftotext -layout), inutiles pour le modèle.
    lines = (" ".join(line.split()) for line in offer_text.splitlines())
    offer_text = "\n".join(line for line in lines if line)

    # Au-delà de 5 extraits, le prompt risque de dépasser num_ctx et le début (le CV) serait tronqué.
    hits = search_profile(query=offer_text, top_k=min(top_k, 5))
    context = "\n\n---\n\n".join(
        f"[{h['source_file']} | {h['section']}]\n{h['document']}" for h in hits
    )

    prompt = f"""Tu es un assistant carrière spécialisé en HPC et calcul scientifique.
Analyse l'offre ci-dessous et propose une adaptation ciblée du CV en te basant UNIQUEMENT sur le CONTEXTE.
Règle absolue : n'invente aucun outil, projet, métrique ou expérience absent du contexte.

CONTEXTE :
{context}

OFFRE :
{offer_text}

Fournis :
1. Mots-clés qui matchent (avec source_file) et écarts éventuels.
2. 3 à 4 bullet points prêts pour LaTeX.
3. Un paragraphe d'accroche court pour la lettre de motivation.
"""

    if len(prompt) > MAX_PROMPT_CHARS:
        raise ValueError(
            f"Offre trop longue ({len(offer_text)} caractères) : le début du prompt serait "
            f"tronqué. Retirer environ {len(prompt) - MAX_PROMPT_CHARS} caractères "
            "(présentation de l'entreprise, mentions légales)."
        )

    response = ollama.chat(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": prompt}],
        options={"temperature": 0.2, "num_ctx": NUM_CTX},
    )
    answer = response["message"]["content"]
    report = format_report(check_response(answer, _profile_chunks()))
    return f"{answer}\n\n---\n\n{report}"


@mcp.resource("profile://sources")
def list_indexed_sources() -> list[str]:
    """Liste les fichiers sources distincts présents dans la collection ChromaDB."""
    collection = _get_collection()
    data = collection.get(include=["metadatas"])
    sources = {m.get("source_file", "") for m in data["metadatas"] if m}
    return sorted(s for s in sources if s)


@mcp.resource("offers://list")
def list_saved_offers() -> list[str]:
    """Liste les fiches d'offres enregistrées dans data/offres/."""
    if not OFFERS_DIR.exists():
        return []
    return sorted(p.name for p in OFFERS_DIR.iterdir() if p.is_file())


if __name__ == "__main__":
    mcp.run(transport="stdio", show_banner=False)  # Transport stdio par défaut pour clients locaux MCP
