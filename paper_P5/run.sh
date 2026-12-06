
export PATH=/data1/workspace/tools/.TinyTeX/bin/x86_64-linux:$PATH
cd /data1/workspace/CVAE-Gaussian/paper_P5
pdflatex -interaction=nonstopmode main.tex
bibtex main
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex
