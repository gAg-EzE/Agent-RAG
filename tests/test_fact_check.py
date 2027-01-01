"""Tests du contrôle des réponses, à partir d'une réponse réelle du modèle."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fact_check import Chunk, check_response, normalize

PROFIL = [
    "Avril 2026 Simulation épidémique SEIRS multi-agents en C/MPI, analyse de la scalabilité. "
    "Mars 2026 Optimisation d'un produit matriciel avec perf.",
]
CHUNKS = [Chunk(normalize(d), "projets.tex", "Projets") for d in PROFIL]
OFFRE = "L'équipe améliore les performances des communications collectives. Environnement Unix, MPI."


def problemes(reponse):
    return [p for i in check_response(reponse, CHUNKS, PROFIL, OFFRE) for p in i.problems]


class SujetDeLOffre(unittest.TestCase):
    def test_sujet_du_stage_presente_comme_acquis(self):
        trouves = problemes("\\item Optimisation de communications collectives dans la simulation SEIRS")
        self.assertIn("repris de l'offre, absent du profil : « communications collectives »", trouves)
        self.assertIn("la description de « seirs » ne parle pas de : optimisation", trouves)

    def test_puce_fidele(self):
        self.assertEqual(problemes("\\item Simulation SEIRS en C/MPI, analyse de la scalabilité"), [])

    def test_intention_acceptee(self):
        self.assertEqual(problemes("Je souhaite apprendre à améliorer les communications collectives."), [])
    def test_formule_creuse(self):
        self.assertEqual(problemes("Je suis passionné par le calcul."), ["formule creuse : « passionné »"])


if __name__ == "__main__":
    unittest.main()
