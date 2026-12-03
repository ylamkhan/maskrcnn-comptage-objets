# Rapport LaTeX

- `main.tex` : le rapport complet (en français).
- `figures/` : les images produites par les scripts MATLAB (`results/`).
- `code/` : les fichiers MATLAB affichés en annexe.

## Compiler sur Overleaf (le plus simple)
1. Aller sur https://www.overleaf.com → New Project → Upload Project.
2. Choisir `rapport_latex.zip`.
3. Menu → Compiler : **pdfLaTeX**. Cliquer sur Recompile (2 fois pour la table des matières).

## Compiler sur l'ordinateur
Installer TeX Live (`sudo apt install texlive-full`), puis dans ce dossier :

    pdflatex main.tex
    pdflatex main.tex

## À compléter
Page de garde : nom de l'établissement, filière, votre nom, nom de l'encadrant (champs entre crochets).
