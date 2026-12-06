# Build the thesis. The version is normally chosen at the top of thesis.tex;
# these targets override it so that both PDFs can be built in one go.
#
#   make          both versions -> thesis_clean.pdf and thesis_markup.pdf
#   make clean    clean version only
#   make markup   marked-up version only
#   make tidy     delete the auxiliary files (the PDFs are kept)
#
# Settings (PDF name, temporary folder) are in latexmkrc.

.PHONY: all clean markup tidy
all: clean markup

clean:
	THESIS_VERSION=clean latexmk -interaction=nonstopmode -halt-on-error

markup:
	THESIS_VERSION=markup latexmk -interaction=nonstopmode -halt-on-error

tidy:
	THESIS_VERSION=clean latexmk -c
	THESIS_VERSION=markup latexmk -c
