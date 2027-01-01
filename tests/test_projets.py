"""Tests du choix des projets du CV."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import projets as pj

CV = [
    r"""\newcommand\projet[5]{\textsc{#1} #4}
\projet
  {Nov. 2025} {Mini-cluster Slurm} {Personnel}
  {\begin{itemize} \item Trois machines Debian avec Slurm et NFS \end{itemize}} {Slurm, NFS}
\projet
  {Avril 2026} {Simulation SEIRS \texttt{v2}} {M1}
  {\begin{itemize}
     \item 20\,000 agents, grille $300\times300$, \texttt{MPI\_Allgatherv}
     \item Ordre de $2{,}007$
   \end{itemize}} {C, MPI}""",
    r"""\experience {Juin 2024} {Assistant \& support} {Entreprise} {Ville} {1 mois}
  {\begin{itemize} \item Scripts Bash \end{itemize}} {Linux}""",
]


class Projets(unittest.TestCase):
    def test_extraction_fidele(self):
        trouves = pj.extraire(CV)
        self.assertEqual([p.titre for p in trouves], ["Mini-cluster Slurm", "Simulation SEIRS v2", "Assistant & support"])
        self.assertEqual(trouves[1].lignes, ["20 000 agents, grille 300 × 300, MPI_Allgatherv", "Ordre de 2,007"])

    def test_classement_et_reste(self):
        classes = pj.classer(CV, "Stage communication collective MPI\nSlurm, Open MPI")
        self.assertEqual([(p.titre, p.points) for p in classes],
                         [("Simulation SEIRS v2", 3), ("Mini-cluster Slurm", 1), ("Assistant & support", 0)])
        texte = pj.presenter(classes)
        self.assertIn("En commun : mpi", texte)
        self.assertIn("raccourcir s'il manque de la place : Assistant & support", texte)

    def test_mot_precis_du_titre(self):
        cv = [r"\projet {2026} {Simulateur d'incendie} {M2} {\begin{itemize} \item Advection \end{itemize}} {C++}", *CV]
        premier = pj.classer(cv, "Ingénieur stagiaire en modélisation numérique d'incendie\nbrandons")[0]
        self.assertEqual((premier.titre, premier.en_commun), ("Simulateur d'incendie", ["incendie"]))

    def test_cas_limites(self):
        self.assertIn("Aucun projet reconnu", pj.presenter(pj.classer(["texte"], "MPI")))
        self.assertIn("Aucun projet du CV", pj.presenter(pj.classer(CV, "Stage achat")))
        self.assertEqual(pj.extraire([r"\projet {2025} {Coupé} {M1} {\begin{itemize} \item sans fin"]), [])


if __name__ == "__main__":
    unittest.main()
