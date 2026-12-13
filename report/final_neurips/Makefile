.PHONY: all clean figures check
all:
	latexmk -pdf -interaction=nonstopmode -halt-on-error -jobname=report main.tex
figures:
	python3 build_figures.py
check:
	python3 check_report.py
clean:
	latexmk -c -jobname=report main.tex
