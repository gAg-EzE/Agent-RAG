"""Adaptation d'une offre en ligne de commande.

Usage : python query_and_tailor.py 12                          (offre N°12 de offres_gardes.txt)
        python query_and_tailor.py data/offres/mon_offre.txt   (fichier texte)

Même traitement que l'outil MCP tailor_offer : contexte de 8192 jetons et
vérification automatique de la réponse.
"""

import argparse
from pathlib import Path

from mcp_server import tailor_offer
from recherche_offres import ErreurRecherche, enregistrer_numero


def main() -> None:
    parser = argparse.ArgumentParser(description="Adapte le CV indexé à une offre.")
    parser.add_argument("offre", help="numéro dans offres_gardes.txt, ou fichier texte de l'offre")
    args = parser.parse_args()
    try:
        chemin = Path(args.offre)
        if args.offre.isdigit() and not chemin.exists():
            chemin = enregistrer_numero(int(args.offre))
            print(f"Offre enregistrée : {chemin}\n")
        if not chemin.is_file():
            parser.error(f"fichier introuvable : {chemin}")
        print(tailor_offer(chemin.read_text(encoding="utf-8")))
    except (ValueError, ErreurRecherche) as err:
        parser.exit(1, f"Erreur : {err}\n")


if __name__ == "__main__":
    main()
