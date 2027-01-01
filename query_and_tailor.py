"""Adaptation d'une offre en ligne de commande.

Usage : python query_and_tailor.py data/offres/mon_offre.txt

Même traitement que l'outil MCP tailor_offer : contexte de 8192 jetons et
vérification automatique de la réponse.
"""

import argparse
from pathlib import Path

from mcp_server import tailor_offer


def main() -> None:
    parser = argparse.ArgumentParser(description="Adapte le CV indexé à une offre.")
    parser.add_argument("offre", type=Path, help="fichier texte de l'offre")
    args = parser.parse_args()
    if not args.offre.is_file():
        parser.error(f"fichier introuvable : {args.offre}")
    try:
        print(tailor_offer(args.offre.read_text(encoding="utf-8")))
    except ValueError as err:
        parser.exit(1, f"Erreur : {err}\n")


if __name__ == "__main__":
    main()
