# Final Trustworthy AI report

**When Does Uncertainty Help Weak-to-Strong Learning?**

Chloé Deux-Pancera, Djameledine Kacem Hadji, Tomás Saura Martínez — NYCU

`report.pdf` is the submission document; `main.tex` and `references.bib` are its editable sources. The final report has **7 main-text pages, 1 reference page, and 4 appendix pages** (12 total). All figures are vector PDF; all fonts are embedded and scalable. No new training experiments were run.

## Compile

Use a current TeX Live/MacTeX installation with pdfLaTeX, BibTeX and latexmk:

```sh
cd report/final_neurips
make
```

Equivalent command:

```sh
latexmk -pdf -interaction=nonstopmode -halt-on-error -jobname=report main.tex
```

Typical minimal-install dependencies are `environ trimspaces natbib microtype preprint booktabs pgf hyperref amsfonts amsmath times cm-super latexmk`. The ordinary LaTeX graphics/base packages are also needed. `cm-super` supplies scalable T1 fonts. On Overleaf, upload this directory, choose pdfLaTeX and `main.tex`; the output may be named `main.pdf` there. Python and experiment artifacts are **not needed to compile**: figures and generated table inputs are included locally.

The exact, unchanged `neurips_2025.sty` was extracted from the professor's root archive `Final Project Resources (Poster amp Report)-20261209.zip` → `Report_Template.zip` → `Styles/neurips_2025.sty`. `template/` preserves the supplied example source/PDF and SHA-256 provenance. Inspection found no additional course submission instructions in this archive. Its generic conference instructions allow nine content pages; the user's stricter **eight-page course limit** is applied. The non-anonymous `preprint` option preserves the template typography and geometry; only its first-page notice is replaced with course identification so it does not imply NeurIPS acceptance or an unfinished draft. The style file itself is untouched. No NeurIPS conference checklist is included because this is a course report and none was supplied as a course requirement.

## Regenerate figures and tables

The committed `data.json` exports existing experiment results and histories, and hashes 99 source records including selection/protocol inputs. `curve_data.npz` contains the audited per-realization risk curves, calibration-bin sufficient statistics and ECE values. To redraw all six vector plots and six numerical table inputs from these self-contained snapshots:

```sh
python3 build_figures.py
```

Requires NumPy and Matplotlib. This creates `statistics.json` from per-run values using **sample SD (`ddof=1`)**, with paired differences formed before aggregation. `export_data.py` refreshes `data.json` from the original repository files; it reads existing files only. `build_prediction_figures.py` renders the two prediction-based figures from `curve_data.npz`. Normal figure regeneration needs no HPC access or experiment files.

`audit_predictions.py` optionally checks the 30 saved test-prediction sidecars (300,000 prediction records) and regenerates the risk–coverage/calibration figures. It requires the recovered raw artifact bundle, which remains ignored in the research tree:

```sh
python3 audit_predictions.py
# Or specify an existing directory containing seed301 through seed305:
python3 audit_predictions.py --raw /path/to/existing/study/runs
```

It performs no inference or fitting. It also refreshes `curve_data.npz`. `PREDICTION_AUDIT.json` records its hash, the saved-input hashes and agreement of all 210 primary per-model metric values. Raw predictions are not a normal regeneration or compilation dependency. True-label diagnostics are never used to select competitor checkpoints; the supervised PGR reference is explicitly separate.

## Validation and review

```sh
python3 check_report.py
```

Requires NumPy and PyMuPDF, a completed build (including `report.log`/`report.blg`), and the existing repository sources for hash comparison. It checks headline means/SDs, paired effects and win counts, PGR, all 30 frozen checkpoint choices, unchanged template provenance, page count, embedded scalable fonts, page bounds, bibliography warnings, missing references and overflow. `BUILD_VERIFICATION.json` records the delivered PDF's hash. `QUALITY_REVIEW.md` documents the scientific/editorial review and visual inspection of every rendered page. Temporary TeX outputs/previews are ignored rather than committed.

Main figures: shared pipeline; B's actual training/validation curves; accuracy/ECE/error-AUROC comparison. Appendix figures: paired checkpoint effects, all-method validation histories, risk–coverage curves and calibration. Tables cover primary confirmation, exact settings, pilot, controlled development, gate diagnostics, checkpoint policies and fixed coverage.

The main evidence is the five **new teacher/split/student realizations** with a frozen protocol, rather than five new test datasets. The pilot, controlled exploratory study and checkpoint intervention are reported separately, without pooling. The final PDF poster `poster/FINAL_poster_v2_proposal.pdf` and the tracked poster source were inspected for consistency. Primary paper metadata were checked against PMLR, arXiv/CVF and the CIFAR source page; the bibliography supplies direct source URLs. Proposal notes contain older preliminary numbers, so final saved pilot records take precedence.

No technical issues remain. Authors should check any submission-portal filename or upload requirement that was not included in the supplied resources.
