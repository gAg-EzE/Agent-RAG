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
├── fact_check.py             # Vérification des sorties de tailor_offer contre le profil
├── ingest.py                 # Pipeline d'ingestion & embeddings Ollama
├── latex_chunker.py          # Découpage LaTeX (\section, \subsection, \sectionTitle)
├── latex_loader.py           # Chargement et expansion des fichiers .tex
├── mcp_server.py             # Serveur FastMCP (reindex_profile, search_profile, tailor_offer)
└── query_and_tailor.py       # Adaptation d'une offre en ligne de commande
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
- Outils exposés : `reindex_profile`, `search_profile`, `tailor_offer`.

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
- **Adaptation d'offre** : appeler `tailor_offer` pour produire des puces LaTeX et une accroche alignées sur l'offre. En ligne de commande : `python query_and_tailor.py data/offres/mon_offre.txt`.
- **Contexte** : `tailor_offer` appelle Ollama avec `num_ctx` à 8192. Le CV entier est envoyé s'il tient dans cette limite, sinon les 5 extraits les plus proches de l'offre. Avec le contexte par défaut d'Ollama (4096), le début du prompt, donc le CV, était tronqué sans avertissement et le modèle inventait des faits.
- **Offres longues** : `nomic-embed-text` refuse les textes de plus de 2048 jetons. L'offre est donc découpée et ses embeddings sont moyennés. Si le prompt complet dépasse la place disponible, le script s'arrête avec un message au lieu de tronquer le CV.
- **Comparaison offre et profil** : le programme liste lui-même les termes connus de l'offre qui figurent ou non dans le CV. Il donne cette liste au modèle, qui ne doit pas présenter un terme absent comme un acquis.
- **Vérification automatique** : chaque réponse de `tailor_offer` se termine par un rapport de `fact_check.py`, qui compare la sortie au profil indexé. Il signale les chiffres et outils absents du profil, les domaines de l'offre présentés comme une expérience, les mélanges de projets (chiffres d'un projet, outils d'un autre), les faux écarts et quelques formulations qui sur-vendent (« efficacité énergétique », « gestion des ressources »). Les listes surveillées sont en tête de `fact_check.py`.
- **Limite** : ce contrôle porte sur des mots et des chiffres, pas sur le sens. Une affirmation reformulée (« optimisé » au lieu de « mesuré ») peut passer. Un modèle 7B attribue aussi volontiers des compétences au mauvais projet : relire chaque sortie face aux `.tex` sources avant de l'utiliser.
