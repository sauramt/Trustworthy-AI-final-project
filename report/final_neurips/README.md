# Final Trustworthy AI report

**When Does Uncertainty Help Weak-to-Strong Learning?**

Chloé Deux-Pancera, Djameledine Kacem Hadji, Tomás Saura Martínez — NYCU

`report.pdf` is the submission document; `main.tex` and `references.bib` are its editable sources. The final report has **8 main-text pages, 1 reference page, and 7 appendix pages** (16 total). All figures are vector PDF; all fonts are embedded and scalable. No new training experiments were run.

## Final-poster revision (December 21, 2026)

The scientific/visual reference is now the final root `G3_Poster.pdf`, byte-identical to `poster/final_nycu/poster.pdf` v4.1 (SHA-256 `10dac0477117c878af2de3913dcccf9d7a144a6143db7e7d8264882613f72afc`). Main-text training curves compare B and both uncertainty gates using the exact final-poster vector PDF. The main discussion and second exact vector PDF explain hard versus soft gate behavior and the association of teacher contradictions with accuracy gains. The existing workflow, accuracy/reliability panels and report-specific evidence are retained. The optional Burns illustration is omitted; the existing workflow already explains the setup.

To reproduce the added audit and imports, with NumPy and PyMuPDF:

```sh
python3 review_confirmation.py
```

This checks all 25 competitor epoch CSVs against both the report and poster exports, reproduces diagnostic means/sample SDs, epoch-1/20 gold accuracy and within-realization Spearman correlations, verifies both vector drawing streams occur in the final poster, and writes `CONFIRMATION_REVIEW.json` plus `confirmation_gate_rows.tex`. It reads saved artifacts only. Compilation remains self-contained; neither Python nor raw experiments are required to compile.

New confirmation diagnostics pool repeated training visits from epoch 1 through each method's weak-only selected checkpoint (epochs 2–4), including warm-up. Earlier exploratory diagnostics in the appendix pool epochs 5–20 on blocks 2–6; they are different populations. B's contradiction statistic is explicitly an MC-mean proxy for its actual single-pass target. Neither the correlations nor unweighted gradient norms establish a causal accuracy mechanism. Primary results, frozen choices and numerical tables are unchanged.

**Group confirmation needed:** the final poster adds instructor Yu-Hsin Hung and departmental affiliations (poster commit `a1d539c`, following poster exhibition instructions). The report retains its existing three student authors and shared NYCU affiliation until the group confirms whether the report should follow that authorship/affiliation change. No author was added or removed automatically.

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

The committed `data.json` exports existing experiment results and histories, and hashes 99 source records including selection/protocol inputs. `curve_data.npz` contains the audited per-realization risk curves, calibration-bin sufficient statistics and ECE values. To redraw the five report-specific vector plots and six original numerical table inputs from these self-contained snapshots:

```sh
python3 build_figures.py
```

Requires NumPy and Matplotlib. This creates `statistics.json` from per-run values using **sample SD (`ddof=1`)**, with paired differences formed before aggregation. `export_data.py` refreshes `data.json` from the original repository files; it reads existing files only. `build_prediction_figures.py` renders the two prediction-based figures from `curve_data.npz`. Normal figure regeneration needs no HPC access or experiment files. It preserves the three exact imported poster figures.

`audit_predictions.py` optionally checks the 30 saved test-prediction sidecars (300,000 prediction records) and regenerates the risk–coverage/calibration figures. It requires the recovered raw artifact bundle, which remains ignored in the research tree:

```sh
python3 audit_predictions.py
# Or specify an existing directory containing seed301 through seed305:
python3 audit_predictions.py --raw /path/to/existing/study/runs
```

It performs no inference or fitting. It also refreshes `curve_data.npz`. `PREDICTION_AUDIT.json` records its hash, the saved-input hashes and agreement of all 210 primary per-model metric values. Raw predictions are not a normal regeneration or compilation dependency. True-label diagnostics are never used to select competitor checkpoints; the supervised PGR reference is explicitly separate.

## Earlier poster-v3 revision and exploratory additions (December 15; provenance history)

Figure 1 copies `poster/final_nycu/figures/w2s_workflow.pdf` from merged PR #2, commit `569affea`; its PDF drawing stream is identical to the workflow embedded in approved poster v3. The accuracy and reliability PDFs are the original Form XObjects extracted from the approved PDF: no screenshot, rasterization or replacement drawing. This preserves the approved labels (`A: naive`, `B: confidence loss`, `Entropy gate`, `Random gate`, `MI gate`) and colors. The report defines their precise code-name mapping and retains full-precision results in text/tables. The ceiling is explicitly a supervised reference. Report-specific training/checkpoint/calibration/risk figures remain.

The three imported vector figures are committed and need no external file to compile. To repeat their exact import from the approved PDF, with PyMuPDF installed:

```sh
python3 import_poster_assets.py --poster /path/to/poster_v3.pdf
```

The importer verifies the approved PDF hash and preserves each vector drawing stream. `poster_figure_data.json` is Tomás's unchanged workflow data export; its means/SDs/PGR are cross-checked against the five confirmation realizations. The approved poster itself is never changed or added to this report commit.

PR #2 was already merged into main as `8445e51`; no PR was merged by this revision. The additional ten-seed alpha/q sweeps are reproduced from existing `experiments/gate_ablations_teacher_regimes/results/seed*.json` by `python3 review_ablations.py`. `ABLATION_REVIEW.json` records source hashes, recomputed sample statistics and limitations; `ablation_rows.tex` is the included table. These test-evaluated sweeps use an earlier maximal-weak-validation protocol and are not pooled with final confirmation. They support sensitivity/trade-offs, not an optimal q or post-hoc retuning. Companion teacher/shift results are present but outside this report's audited alpha/q summary. Missing checkpoints/logs limit the new audit to saved-metric aggregation.

## Validation and review

```sh
python3 check_report.py
```

Requires NumPy and PyMuPDF, a completed build (including `report.log`/`report.blg`), and the existing repository sources for hash comparison. It accepts exact LF/CRLF conversion only when this reproduces a saved historical CSV hash, records those paths, and rejects content changes. It checks headline means/SDs, paired effects and win counts, PGR, all 30 frozen checkpoint choices, unchanged template provenance, page count, embedded scalable fonts, page bounds, bibliography warnings, missing references and overflow. `BUILD_VERIFICATION.json` records the delivered PDF's hash. `QUALITY_REVIEW.md` documents the scientific/editorial review and visual inspection of every rendered page. Temporary TeX outputs/previews are ignored rather than committed.

Main figures: workflow/model accuracy, final-poster B/entropy/MI training curves, accuracy, and final-poster hard/soft diagnostics with the contradiction–gain association. Appendix figures: paired checkpoint effects, original B-specific objective/validation curves, all-method histories, risk–coverage, calibration, and the retained reliability panel. Tables also include the separate exploratory alpha/q study.

The main evidence is the five **new teacher/split/student realizations** with a frozen protocol, rather than five new test datasets. The pilot, controlled exploratory study and checkpoint intervention are reported separately, without pooling. For the earlier revision, `poster_v3.pdf` supplied on December 15 was the visual authority; its SHA-256 and exact asset provenance are recorded in `POSTER_ASSET_PROVENANCE.json`. The older tracked `poster.tex` does not reproduce this approved revision and was left untouched. Primary paper metadata were checked against PMLR, arXiv/CVF and the CIFAR source page; the bibliography supplies direct source URLs. Proposal notes contain older preliminary numbers, so final saved pilot records take precedence.

The final-poster authorship difference above requires group confirmation. Authors should also check any submission-portal filename or upload requirement that was not included in the supplied resources.
