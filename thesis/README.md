# A Multi-Start Iterated Local Search for the Traveling Thief Problem

Master of Applied Artificial Intelligence, Prince Sattam bin Abdulaziz University.

Students are Mohammed Mizan Hulail Al-Anazi and Abdullah Omar Mohammed Al-Mudaifer.
Supervisor is Dr. Mahdi A. Khemakhem.

## How to compile

There is only one file to compile, `thesis.tex`. Its first line after the header chooses the version.

```latex
\providecommand{\thesisversion}{clean}    % or {markup}
```

| Version | PDF produced next to `thesis.tex` | Content |
|---------|-----------------------------------|---------|
| `clean` | `thesis_clean.pdf` | The thesis with all the changes of the supervisor applied and no marks |
| `markup` | `thesis_markup.pdf` | Old text struck through in red, new text in green, remarks in footnotes |

Compile with latexmk, which is what VS Code (LaTeX Workshop) uses by default. The file
`latexmkrc` reads the version, names the PDF and puts the auxiliary files in a temporary folder,
so the thesis folder keeps only the sources and the PDFs. From a terminal you can also run

```sh
make          # both PDFs at once
make clean    # thesis_clean.pdf only
make markup   # thesis_markup.pdf only
```

Compiling with plain `pdflatex` instead of latexmk also works, but the PDF is then called `thesis.pdf`.

## Folder layout

| Path | Content |
|------|---------|
| `thesis.tex` | The main file, with the version switch and the order of all parts |
| `latexmkrc`, `Makefile` | Build settings |
| `config/metadata.tex` | Title, names, supervisor and date (change them here only) |
| `config/preamble.tex` | Packages, page layout, citation style |
| `config/markup.tex` | The marks of the supervisor (`changes` package) |
| `frontmatter/` | Title page, declaration, acknowledgements, abstract, abbreviations |
| `chapters/` | `00_introduction` to `05_conclusion` |
| `appendices/` | A additional results, B mathematical details, C data and ethics |
| `bibliography/references.bib` | References (biblatex with biber) |
| `figures/` | Figures, with the PSAU logo in `figures/branding/` |
| `old/` | The version you sent before the review, untouched |

## The marks of the supervisor

The changes of the supervisor are written in the chapter files with these commands.

```latex
\added[id=MAHDI]{new text}
\deleted[id=MAHDI]{old text}
\replaced[id=MAHDI]{new text}{old text}
\comment[id=MAHDI]{remark for you}
```

Only the changed words are marked. Read `thesis_markup.pdf` to see every change, and
`thesis_clean.pdf` to read the thesis as it is now.

When you write new text, write it normally, without these commands. Do not delete the marks of
the supervisor, so that the marked version stays complete. If you disagree with a change, tell
the supervisor instead of editing the mark.

Some changes cannot carry marks, so they appear only in the clean version. These are the titles of
sections and figures, the captions, the citation style and the page layout.

## Writing rules

- American English (traveling, neighbor, optimization, modeling).
- When the authors are named in the sentence, cite with `\citet{key}`, which prints
  "Mei et al. (2014) proposed". When the citation closes the sentence, use `\citep{key}`, which
  prints "(Mei et al., 2014)". Do not write author names by hand.
- Define every acronym at its first use and add it to `frontmatter/abbreviations.tex`.
- Refer to chapters, sections, figures and tables with `\ref`, never with a number written by hand.

## To do

The remarks of the supervisor appear as numbered footnotes in `thesis_markup.pdf`.

1. Acknowledgements, still to be written.
2. Introduction. Check the values −30 and 50 against the example of Bonyadi et al. (2013).
3. Chapter 2. Check the sentence on Pathirage Don et al. (2025) and the meaning of "75 % in each
   generation" for MA2B against the papers.
4. Appendix C. State where the code and the results of MMAILS are available, and attach any
   ethics form required by PSAU. The origin of the 600 small instances is already given.
5. Some figure images still use British spelling. Regenerate them with American spelling.
   Figure 1.1 says "Packing While Travelling", Figure 2.1 says "optimisation", and Figures 3.1
   and 3.2 say "neighbouring" and "neighbours".
6. The thesis never says what "MMAILS" stands for. Define it at the start of Chapter 3 (TO DO in
   the marked version) and add it to the list of abbreviations.
7. The caption of Figure 1.2 starts with a lowercase letter ("an example").

Recommended if time allows

- Add a statistical test, for example a Wilcoxon signed rank test over the 60 instances.
- Recompute the RDI without Hexaly, whose very low values compress the RDI of all the other
  algorithms.
