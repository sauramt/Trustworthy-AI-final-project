MAIN = poster
TEXMFVAR = $(CURDIR)/.texmf-var
TEXMFCONFIG = $(CURDIR)/.texmf-config

.PHONY: all clean distclean figures

all:
	mkdir -p "$(TEXMFVAR)" "$(TEXMFCONFIG)"
	TEXMFVAR="$(TEXMFVAR)" TEXMFCONFIG="$(TEXMFCONFIG)" latexmk -lualatex -interaction=nonstopmode -halt-on-error $(MAIN).tex

figures:
	python3 build_figures.py

clean:
	TEXMFVAR="$(TEXMFVAR)" TEXMFCONFIG="$(TEXMFCONFIG)" latexmk -c $(MAIN).tex

distclean:
	TEXMFVAR="$(TEXMFVAR)" TEXMFCONFIG="$(TEXMFCONFIG)" latexmk -C $(MAIN).tex
