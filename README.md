# Job RAG Agent (HPC / CHPS)

Agent RAG local pour l'indexation et l'adaptation de CV LaTeX (`\section`, `\subsection`, `\sectionTitle`) vers des offres en calcul haute performance (HPC) / CHPS, exposé via un serveur **FastMCP** (`stdio`) et piloté depuis **Claude Code** (ou **VS Code**).

---

## Architecture & stack

- **Langage / environnement** : Python 3.12+ (`.venv` isolé)
- **Vector store** : ChromaDB (collection `mon_profil_hpc`, persistée dans `db/`)
- **LLM & embeddings locaux** : Ollama (`qwen2.5:7b-instruct` pour la génération, `nomic-embed-text` pour l'embedding)
- **Protocole d'outils** : FastMCP (`mcp_server.py`, transport `stdio`)
- **Client agentique** : Claude Code CLI (et configuration `.vscode/mcp.json` optionnelle)

---

## Structure du dépôt

```text
agent-rag/
├── .vscode/
│   └── mcp.json              # Déclaration stdio du serveur job-rag-hpc
├── data/
│   ├── cv_exemple/           # CV LaTeX fictif, à copier dans data/cv/
│   │   ├── cv.tex
│   │   ├── section_*.tex
│   │   └── awesome-source-cv.cls
│   ├── cv/                   # Ton propre CV (ignoré par git)
│   └── offres/               # Offres enregistrées (ignorées par git)
├── db/                       # Index ChromaDB local (généré, ignoré par git)
├── filtres.toml              # Filtres de la recherche d'offres
├── fact_check.py             # Vérification des sorties de tailor_offer contre le profil
├── ingest.py                 # Pipeline d'ingestion & embeddings Ollama
├── latex_chunker.py          # Découpage LaTeX (\section, \subsection, \sectionTitle)
├── latex_loader.py           # Chargement et expansion des fichiers .tex
├── mcp_server.py             # Serveur FastMCP (search_offers, save_offer, reindex_profile, search_profile, tailor_offer)
├── projets.py                # Choix des projets du CV les plus proches d'une offre
├── query_and_tailor.py       # Adaptation d'une offre en ligne de commande
├── recherche_offres.py       # Recherche d'offres avec filtres (API freehire)
└── tests/                    # Tests, sans réseau ni Ollama
```

---

## Prérequis

1. Installer et démarrer **Ollama** avec les modèles requis :
   ```bash
   ollama pull nomic-embed-text
   ollama pull qwen2.5:7b-instruct
   ```
2. Créer et activer l'environnement virtuel Python :
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
3. Placer son CV LaTeX dans `data/cv/` (point d'entrée `data/cv/cv.tex`). Pour essayer avec le CV d'exemple :
   ```bash
   cp -r data/cv_exemple data/cv
   ```
   `data/cv/`, `data/offres/` et `db/` sont dans le `.gitignore` : les données personnelles ne partent pas sur GitHub.
   `data/cv_exemple/` n'est jamais indexé, pour que l'exemple ne se mélange pas au vrai profil.

---

## Recherche d'offres

```bash
python recherche_offres.py          # cherche et ajoute les nouvelles offres à offres_gardes.txt
python query_and_tailor.py 12       # adapte le CV à l'offre N°12
```

Chaque recherche est comparée à `offres_gardes.txt`. Les offres qui n'y sont pas encore sont affichées, puis ajoutées à la fin avec un numéro. Le fichier reste en local (`.gitignore`). On peut y écrire des notes, à condition de garder la ligne `N°` et le lien de chaque offre. Une offre effacée du fichier sera proposée de nouveau.

Les filtres se règlent dans `filtres.toml` :

| Filtre | Rôle |
|---|---|
| `mots_cles` | une recherche par ligne, réunies sans doublon |
| `contrat`, `pays`, `villes`, `publiee_depuis_jours` | filtres envoyés à freehire |
| `exclure_titre`, `exclure_entreprises` | offres à retirer |
| `lieux`, `un_de_ces_termes` | garder seulement les offres qui les citent |
| `acces_restreint` | signaler ou écarter les offres avec enquête, habilitation ou condition de nationalité |
| `priorites` | ce qui fait monter une offre dans la liste |
| `points_minimum` | en dessous, l'offre n'est pas ajoutée |
| `tri`, `nombre` | ordre et nombre d'offres affichées |

- **Source** : l'[API publique de freehire](https://freehire.me/docs/api), sans clé, pour un usage personnel. LinkedIn n'est pas interrogé, car ses conditions interdisent la collecte automatique.
- **Classement** : une priorité de `filtres.toml` vaut 5 points dans le titre et 3 dans le texte. Chaque autre terme technique commun à l'offre et au CV indexé vaut 1 point. La ligne « En commun » montre les termes trouvés. Ollama n'est pas nécessaire. C'est un ordre de lecture, pas une chance d'être retenu.
- **Pourquoi pas les embeddings** : sur 66 offres réelles, les 20 premières notes de similarité tenaient entre 0,75 et 0,78. Elles plaçaient des stages de CFD devant les stages HPC.
- **Accès restreint** : repéré par des formules dans le texte. Une offre sans avertissement peut quand même avoir une condition.

Tests, sans réseau ni Ollama : `python -m unittest discover tests`

---

## Ingestion & découpage LaTeX

`latex_chunker.py` segmente les fichiers `.tex` en conservant les métadonnées de section (`section`, `source_file`) et expose `chunk_latex_cv` avec les clés attendues par `ingest.py` (`text`, `section`, `source_file`).

```bash
source .venv/bin/activate
python ingest.py
```

Exemple de sortie attendue :

```text
{'collection': 'mon_profil_hpc', 'chunks_indexed': 9, 'tex_files_included': [...]}
```

---

## Intégration MCP

### Claude Code CLI

Enregistrer le serveur avec des chemins absolus depuis la racine du projet :

```bash
claude mcp add --scope user job-rag-hpc -- \
  /chemin/vers/agent-rag/.venv/bin/python \
  /chemin/vers/agent-rag/mcp_server.py
```

Vérifier la connexion dans une session `claude` :

- `/mcp` : vérifier que `job-rag-hpc` est connecté.
- Outils exposés : `reindex_profile`, `search_offers`, `save_offer`, `search_profile`, `tailor_offer`.

### VS Code (`.vscode/mcp.json`)

Le fichier du dépôt utilise `${workspaceFolder}` : ouvrir le dossier `agent-rag` dans VS Code suffit.

```json
{
  "servers": {
    "job-rag-hpc": {
      "type": "stdio",
      "command": "${workspaceFolder}/.venv/bin/python",
      "args": ["${workspaceFolder}/mcp_server.py"],
      "cwd": "${workspaceFolder}"
    }
  }
}
```

---

## Usage & limites connues

- **Recherche ciblée** : appeler `search_profile` pour extraire les passages liés à MPI, Slurm ou au profilage énergétique avec leurs fichiers sources.
- **Adaptation d'offre** : `python query_and_tailor.py 12` (numéro dans `offres_gardes.txt`), `python query_and_tailor.py data/offres/mon_offre.txt`, ou l'outil `tailor_offer`. La réponse donne les projets du CV à mettre en avant, ce que l'offre demande et qui manque au CV, puis une accroche.
- **Projets recopiés, pas réécrits** : `projets.py` lit les commandes `\projet` et `\experience` du CV, compte les termes communs avec l'offre (3 points s'ils sont dans son titre) et recopie le texte d'origine. Un modèle 7B chargé d'écrire ces puces inventait des faits ou restait vague.
- **Accroche** : seule partie écrite par le modèle, à partir des trois projets retenus. Elle est à relire et à corriger. Si Ollama est arrêté, le reste de la réponse s'affiche quand même.
- **Contexte** : Ollama est appelé avec `num_ctx` à 8192. Avec la valeur par défaut (4096), le début du prompt était tronqué sans avertissement. Une offre trop longue arrête le programme avec un message.
- **Vérification automatique** : l'accroche est suivie d'un rapport de `fact_check.py`, qui la compare au profil indexé. Il signale les chiffres et outils absents du profil, les domaines de l'offre présentés comme une expérience, les expressions recopiées de l'offre (« communications collectives »), les actions ajoutées à un projet (« optimisation »), les mélanges de projets (chiffres d'un projet, outils d'un autre), les faux écarts et quelques formulations qui sur-vendent (« efficacité énergétique », « gestion des ressources »). Les listes surveillées sont en tête de `fact_check.py`.
- **Limite** : ce contrôle porte sur des mots et des chiffres, pas sur le sens. Une affirmation reformulée (« optimisé » au lieu de « mesuré ») peut passer. Un modèle 7B attribue aussi volontiers des compétences au mauvais projet : relire chaque sortie face aux `.tex` sources avant de l'utiliser.
