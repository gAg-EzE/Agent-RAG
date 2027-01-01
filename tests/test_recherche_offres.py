"""Tests de la recherche d'offres, sans réseau ni Ollama."""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import recherche_offres as ro


def brut(slug, titre="Stage HPC", entreprise="Bull", lieu="Échirolles, FR", date="2026-12-05T00:00:00Z", texte="<p>MPI</p>"):
    return {"public_slug": slug, "title": titre, "company": entreprise, "location": lieu,
            "posted_at": date, "description": texte}


def offre(slug="a", **k):
    return ro._vers_offre(brut(slug, **k))


def filtres(**k):
    return ro.Filtres(mots_cles=["HPC"], **k)


class Texte(unittest.TestCase):
    def test_html(self):
        t = ro.html_vers_texte("<h2>\n  Profil </h2><ul><li><p>C &amp; MPI</p></li></ul><script>x()</script>")
        self.assertEqual(t, "Profil\n- C & MPI")

    def test_contient(self):
        self.assertTrue(ro.contient("Région ISÈRE (38)", "isere"))
        self.assertTrue(ro.contient("Stages C++ et CUDA", "C++"))
        self.assertFalse(ro.contient("Compile en continu", "MPI"))

    def test_restrictions(self):
        self.assertEqual(ro.trouver_restrictions("une enquête administrative est réalisée"), ["enquête administrative"])
        self.assertEqual(ro.trouver_restrictions("la vérification de ou des nationalités du candidat"), ["nationalité"])
        self.assertEqual(ro.trouver_restrictions("plus de 115 nationalités, présente dans 40 pays"), [])


class Lecture(unittest.TestCase):
    def ecrire(self, contenu):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        p = Path(d.name) / "f.toml"
        p.write_text(contenu, encoding="utf-8")
        return p

    def test_fichier_du_depot(self):
        f = ro.lire_filtres(Path(__file__).resolve().parents[1] / "filtres.toml", nombre=3)
        self.assertEqual(f.nombre, 3)
        self.assertEqual(f.pays, ["FR"])

    def test_erreurs(self):
        for contenu in ('[recherche]\nmot_cles = ["HPC"]', '[recherche]\nmots_cles = "HPC"', '[recherche]\nmots_cles = []',
                        '[recherche]\nmots_cles = ["HPC"]\n[affichage]\ntri = "x"', "[recherche"):
            with self.subTest(contenu), self.assertRaises(ro.ErreurRecherche):
                ro.lire_filtres(self.ecrire(contenu))


class Telechargement(unittest.TestCase):
    def test_pages_doublons_et_parametres(self):
        appels = []
        base = [brut(f"o{i}") for i in range(150)]

        def faux(chemin, p):
            appels.append(p)
            return {"data": base[p["offset"]:p["offset"] + p["limit"]], "meta": {"total": 150}}

        with mock.patch.object(ro, "_appel", faux):
            offres, avert = ro.telecharger(ro.Filtres(mots_cles=["HPC", "MPI"], max_par_recherche=120))
        self.assertEqual(len(offres), 120)
        self.assertEqual([(p["q"], p["offset"], p["limit"]) for p in appels],
                         [("HPC", 0, 100), ("HPC", 100, 20), ("MPI", 0, 100), ("MPI", 100, 20)])
        self.assertEqual(appels[0]["countries"], "fr")
        self.assertNotIn("cities", appels[0])
        self.assertEqual(len(avert), 2)

    def test_filtre_ignore_signale(self):
        with mock.patch.object(ro, "_appel", lambda c, p: {"data": [], "meta": {"total": 0, "ignored_params": ["x"]}}):
            self.assertEqual(ro.telecharger(filtres())[1], ["filtre ignoré par freehire : x"])


class Filtrage(unittest.TestCase):
    def test_motifs(self):
        liste = [
            offre("a"), offre("b"),  # même titre, entreprise et lieu
            offre("c", titre="Alternance HPC"), offre("d", entreprise="MBDA France"),
            offre("e", lieu="Paris"), offre("f", titre="Autre", texte="<p>Excel</p>"),
            offre("g", titre="Sûreté", texte="<p>MPI, enquête administrative</p>"),
        ]
        f = filtres(exclure_titre=["alternance"], exclure_entreprises=["MBDA"], lieux=["Echirolles"],
                    un_de_ces_termes=["MPI"], acces_restreint="ecarter")
        gardees, retirees = ro.filtrer(liste, f)
        self.assertEqual([o.slug for o in gardees], ["a"])
        self.assertEqual(retirees, {"doublon": 1, "titre exclu": 1, "entreprise exclue": 1, "autre lieu": 1,
                                    "aucun des termes demandés": 1, "accès restreint": 1})

    def test_date_limite_affichee(self):
        o = ro._vers_offre({**brut("a"), "application_deadline": "2027-01-31"})
        self.assertIn("date limite 2027-01-31", ro.decrire(o, 1))

    def test_signaler_garde_offre(self):
        gardees, _ = ro.filtrer([offre(texte="<p>enquête administrative</p>")], filtres())
        self.assertEqual(gardees[0].restrictions, ["enquête administrative"])


class Tri(unittest.TestCase):
    def test_points_et_explication(self):
        o = offre(titre="Stage MPI", texte="<p>Calcul haute performance, HPC, Fortran, Julia, Slurm</p>")
        ro.noter([o], ["HPC | calcul haute performance", "MPI", "CUDA"], ["Projet en Fortran avec MPI et Slurm"])
        # MPI dans le titre (5), HPC une seule fois (3), fortran et slurm communs au CV (2) ; Julia absent du CV
        self.assertEqual(o.points, 10)
        self.assertEqual(o.en_commun, ["HPC", "MPI", "fortran", "slurm"])

    def test_ordre_et_cv_illisible(self):
        liste = [offre("cfd", titre="Stage CFD", texte="", date="2026-12-20"), offre("mpi", titre="Stage MPI")]
        with mock.patch.object(ro, "_lire_profil", side_effect=ValueError("pas d'index")):
            triees, probleme = ro.trier(liste, filtres(priorites=["MPI"]))
        self.assertEqual([o.slug for o in triees], ["mpi", "cfd"])
        self.assertIn("pas d'index", probleme)
        self.assertEqual([o.slug for o in ro.trier(liste, filtres(tri="date"))[0]], ["cfd", "mpi"])


class OffresGardees(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        for nom, valeur in (("DOSSIER", Path(d.name) / "offres"), ("GARDEES", Path(d.name) / "offres_gardes.txt")):
            p = mock.patch.object(ro, nom, valeur)
            p.start()
            self.addCleanup(p.stop)

    def chercher(self, *slugs, **k):
        rep = {"data": [brut(s, titre=f"Stage {s}") for s in slugs], "meta": {"total": len(slugs)}}
        with mock.patch.object(ro, "_appel", lambda c, p: rep):
            return ro.chercher(filtres(**{"tri": "date", **k}))

    def test_seules_les_nouvelles_sont_ajoutees(self):
        self.assertEqual([n for n, _ in self.chercher("a-11111111", "b-22222222")["nouvelles"]], [1, 2])
        avant = ro.GARDEES.read_text(encoding="utf-8")
        # même offre republiée avec un autre suffixe, offre connue, offre nouvelle
        r = self.chercher("a-99999999", "b-22222222", "c-33333333")
        self.assertEqual([(n, o.slug) for n, o in r["nouvelles"]], [(3, "c-33333333")])
        self.assertEqual(r["deja_gardees"], 2)
        apres = ro.GARDEES.read_text(encoding="utf-8")
        self.assertTrue(apres.startswith(avant))
        self.assertEqual(ro.lire_gardees(), {1: "a-11111111", 2: "b-22222222", 3: "c-33333333"})
        self.chercher("a-11111111")
        self.assertEqual(ro.GARDEES.read_text(encoding="utf-8"), apres)

    def test_notes_et_effacement(self):
        self.chercher("a-1", "b-2")
        texte = ro.GARDEES.read_text(encoding="utf-8").replace("N°1  ", "N°1  (envoyée le 4 janvier) ")
        ro.GARDEES.write_text(texte[:texte.index("N°2")] + "ma note sans retour", encoding="utf-8")
        self.assertEqual(ro.lire_gardees(), {1: "a-1"})
        self.assertEqual([(n, o.slug) for n, o in self.chercher("a-1", "b-2")["nouvelles"]], [(2, "b-2")])
        self.assertIn("ma note sans retour\n\n===", ro.GARDEES.read_text(encoding="utf-8"))

    def test_points_minimum(self):
        with mock.patch.object(ro, "_lire_profil", return_value=[]):
            r = self.chercher("mpi-1", "excel-2", tri="profil", priorites=["excel"], points_minimum=5)
        self.assertEqual([o.slug for _, o in r["nouvelles"]], ["excel-2"])
        self.assertEqual(r["retirees"], {"moins de 5 points": 1})

    def test_affichage_limite_mais_tout_est_ajoute(self):
        r = self.chercher("a-1", "b-2", "c-3", nombre=1)
        self.assertIn("et 2 autres", ro.afficher(r))
        self.assertEqual(len(ro.lire_gardees()), 3)

    def test_titre_sur_plusieurs_lignes(self):
        o = ro._vers_offre(brut("a-1", titre="Stage\nN°9 faux\nhttps://freehire.me/jobs/faux-1"))
        ro.ajouter([o])
        self.assertEqual(ro.lire_gardees(), {1: "a-1"})

    def test_texte_par_numero(self):
        self.chercher("stage-x-1")
        with mock.patch.object(ro, "_appel", lambda c: {"data": brut("stage-x-1", titre="Stage X")}):
            self.assertTrue(ro.enregistrer_numero(1).read_text(encoding="utf-8").startswith("Stage X\nEntreprise : Bull"))
        with self.assertRaises(ro.ErreurRecherche):
            ro.enregistrer_numero(7)

    def test_slug_invalide_ou_offre_fermee(self):
        for mauvais in ("../../x y", "", ".."):
            with self.subTest(mauvais), self.assertRaises(ro.ErreurRecherche):
                ro.enregistrer_slug(mauvais)
        with mock.patch.object(ro, "_appel", lambda c: {"data": {**brut("x"), "closed_at": "2026-12-31T00:00:00Z"}}), \
                self.assertRaises(ro.ErreurRecherche):
            ro.enregistrer_slug("x")


if __name__ == "__main__":
    unittest.main()
