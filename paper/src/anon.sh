cd "$(dirname "$0")"
perl -0pe 's/fortress\s+in\s+Osijek/fortress/g; s/the\s+Osijek\s+fortress/a fortress plan/g' body.tex > body_anon.tex
grep -c 'Osijek' body_anon.tex
timeout 50 pdflatex -interaction=nonstopmode main_anon.tex > /dev/null; bibtex main_anon > /dev/null; timeout 50 pdflatex -interaction=nonstopmode main_anon.tex > /dev/null; timeout 50 pdflatex -interaction=nonstopmode main_anon.tex > /dev/null
echo ERR $(grep -c '^!' main_anon.log); echo OVF $(grep -c 'Overfull' main_anon.log); pdfinfo main_anon.pdf | grep Pages
pdftotext main_anon.pdf - | grep -c -i 'everdija\|Osijek\|OptimaAI\|Strossmayer\|mathos\|Croatia'
