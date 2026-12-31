# Compilation du CV

Ce CV utilise le moteur **XeLaTeX** (et non LuaLaTeX comme dans le cv.tex original du template).

## Compiler
```
xelatex cv.tex
```
(le lancer deux fois si les icônes/couleurs de section ne s'affichent pas bien la première fois)

## Dépendances nécessaires
- Police **Source Sans 3** (remplace "Source Sans Pro" qui n'existe plus en téléchargement direct) :
  https://github.com/adobe-fonts/source-sans/releases — à installer dans le système (ex. /usr/share/fonts/) puis `fc-cache -f`.
- Package LaTeX **fontawesome** (`texlive-fonts-extra` sous Debian/Ubuntu, ou via TeX Live Manager : `tlmgr install fontawesome`).
- Package **babel** avec la langue française (`texlive-lang-french`).

## Fichiers
- `cv.tex` : fichier principal (identité, coordonnées, structure des sections)
- `awesome-source-cv.cls` : classe LaTeX du template (légèrement adaptée pour compiler avec les outils actuels)
- `section_*.tex` : contenu de chaque section (à éditer directement)
- `photo.png` : image de remplacement (mettre sa propre photo ici)
