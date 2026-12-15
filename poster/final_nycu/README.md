# Final NYCU research poster

**Title:** Uncertainty-Aware Weak-to-Strong Generalization

**Group 3:** Chloé Deux-Pancera; Djameledine Kacem Hadji; Tomás Saura Martínez

**Affiliation:** National Yang Ming Chiao Tung University (NYCU), Taiwan

**Presentation:** December 16, 2026; final exhibition December 23, 2026

## Files

- `poster.pdf`: single-page print poster, **122 × 91 cm landscape**.
- `poster_source.zip`: self-contained editable handoff, including the compiled PDF and required assets.
- `poster.tex`: editable LuaLaTeX source; `references.tex`, `numbers.tex` and `results_rows.tex` are included locally.
- `beamerthemegemini.sty`, `beamercolorthemeuleth.sty`, `logos/NYCU_2.png`: the professor's exact supplied theme/branding assets, unchanged.
- `figures/`: three simplified vector PDF figures and PNG previews, generated from verified experimental records, plus `w2s_workflow.pdf`, proposed to replace the TikZ workflow diagram (see "Workflow and weak-to-strong figure" below; built by `build_w2s_figure.py` from `w2s_figure_data.json`).
- `plot_data.json`: exact source values and source-file hashes; `statistics.json`: recomputed means/sample SD and paired effects.
- `build_figures.py`: optional figure regeneration; **no training**. `template/` preserves the official template source, README, original Makefile, provenance and upstream Gemini license.
- `poster_preview.png`, `QUALITY_REVIEW.md`, `BUILD_VERIFICATION.json`: visual/scientific review outputs.

The original `Final Project Resources (Poster amp Report)-20261209.zip` remains intact at repository root. Both it and the nested `Poster_Template_LaTeX_NYCU.zip` were extracted into the ignored `poster/resources_20261209/` folder for inspection. All three supplied examples were reviewed. Only the required template assets are included in the editable poster folder; report/PPT templates and compiler caches are not needed to build.

## Compile

Use **LuaLaTeX**, as required by the official template:

```sh
cd poster/final_nycu
make
```

Or run:

```sh
latexmk -lualatex -interaction=nonstopmode -halt-on-error poster.tex
```

The included Makefile retains the professor's local TeX-cache conventions and quotes paths so the project directory's space is supported. The page dimensions, three equal columns, 2.5% separator columns, Gemini theme, NYCU logo, Lato/Raleway families and official color scheme are retained. Block text/title sizes are adjusted for print readability; no replacement theme is used.

A full TeX Live/MacTeX installation normally contains the dependencies. On a minimal TeX Live installation:

```sh
tlmgr install beamer beamerposter pgf pgfplots anyfontsize ragged2e changepage \
  fontspec lm lato raleway latexmk luainputenc luatexbase luaotfload luatex85 type1cm
```

`exscale.sty` is supplied by the LaTeX base and `lmodern.sty` by package `lm`; they are not separate packages named `exscale` or `lmodern`. After installing a previously missing dependency, `latexmk -g -lualatex -interaction=nonstopmode -halt-on-error poster.tex` forces a fresh build. For Overleaf, upload this whole folder, choose LuaLaTeX, and set `poster.tex` as the main document.

The delivered PDF was built with a portable TeX Live 2026/LuaHBTeX toolchain kept outside the repository. The poster itself has **no personal absolute paths, temporary compiler paths or HPC dependencies**. All fonts are embedded in the compiled PDF.

Optional verification: `python3 check_poster.py` (requires NumPy and PyMuPDF) checks the source arithmetic, table/claim values, one-page geometry, fonts, page bounds, unchanged official assets and absence of TeX overflow/missing-glyph errors. `STANDALONE_VERIFICATION.json` records a successful clean compilation outside the repository with no experiment files available.

## Optional figure regeneration

Existing vector figures are committed; compilation does not need Python or the experiment folders. To regenerate them from the committed, exact data export:

```sh
python3 build_figures.py
```

Requires Python, NumPy and Matplotlib. Plot fonts use Lato when available (including `kpsewhich Lato-Regular.ttf` from TeX Live), otherwise Matplotlib's sans-serif fallback. The supplied figure PDFs embed Lato. `python3 build_figures.py --refresh-data` re-exports the same versioned experiment records from this repository; it does not access HPC or run experiments.

## Workflow and weak-to-strong figure

`figures/w2s_workflow.pdf` (PNG preview next to it) is proposed to replace the TikZ diagram in the block `From weak supervision to a strong student`.

- **Top:** the same workflow diagram, redrawn in Matplotlib with the same five boxes, texts, layout, colours and text size. The teacher box is violet to match its bar.
- **Bottom:** "What each model can do", answering the professor's 18 Nov request for a figure showing what the weak supervisor and the strong student can do. It plots CIFAR-10 test accuracy of the weak teacher (61.9), A: naive (73.0), B: confidence loss (74.6) and the ceiling (95.4), with the share of the teacher-to-ceiling gap B recovers (PGR 38 %). Burns et al. pair their setting (Fig. 1) with exactly these four bars (Fig. 2).

Every value is mean ± sample SD over the same five independent-confirmation realizations as the results table; no new experiment was run. `w2s_figure_data.json` stores the values and the SHA-256 of each input file. `python3 build_w2s_figure.py` redraws the figure from it, and `--refresh-data` re-exports it from `experiments/december_improvements/independent_confirmation/` first.

The violet passes a colour-vision check against all five poster colours. Compiled with the left column of the current draft, the figure fits with no overflow; the gaps between left-column blocks get smaller. To use it, replace the whole block in `poster.tex` with:

```latex
\begin{block}{From weak supervision to a strong student}
\centering
\includegraphics[width=\linewidth]{figures/w2s_workflow.pdf}
\plotnote{Bars: mean ± sample SD over the five realizations of the results table. Dashed line: the weak teacher.}
\tightgap
\raggedright
DINO ViT-S/16 provides fixed image features.\refs{3}
Only the 384→256→10 MLP head learns from weak labels.
MC dropout estimates uncertainty in the head.\refs{2}
\end{block}
```

`poster.tex` itself is not changed on this branch.

## Evidence and scope

Primary table/plots: independent confirmation at `experiments/december_improvements/independent_confirmation/results/seed301` through `seed305`, frozen protocol, new teachers/splits. Mean ± **sample SD, ddof=1**, n=5. Method C is explicitly exploratory and is absent from this confirmation table. Deterministic predictions define accuracy/ECE; MC predictive entropy ranks their errors. The three poster plots contain absolute accuracy, ECE/AUROC, and B's training/validation behavior; the raw full figures also include risk–coverage/calibration and were reviewed before selecting this concise subset.

The +1.54 ± 1.40 percentage-point checkpoint effect comes from the **separate exploratory** job 854785, comparing two selectors on identical B trajectories with reused teacher/split blocks. It is not an independent-confirmation accuracy gain. The independent rule was frozen before running its five realizations; gold validation is diagnostic only. Earlier selection also changes confidence-loss schedule exposure.

The poster presents a controlled negative accuracy result: B beats both uncertainty gates and random in all five new pairs. Dent50 has the best mean MC error AUROC and D50 the best mean ECE, but neither is a universal reliability winner. No statistical-significance or untouched-benchmark claim is made. B is an adaptation inspired by Burns et al.; our gates are not a reproduction of Trust Functions.

References were checked on December 9 against primary sources:

1. [Burns et al., ICML 2024](https://proceedings.mlr.press/v235/burns24b.html).
2. [Thuy and Benoit, EJOR 2024, accepted manuscript](https://arxiv.org/html/2403.10168v1), [publisher DOI](https://doi.org/10.1016/j.ejor.2023.09.009).
3. [Caron et al., DINO](https://arxiv.org/abs/2104.14294).
4. [Uzunoglu, Zhang and Khashabi, ICML 2026](https://proceedings.mlr.press/v306/uzunoglu26a.html), [author method description and supervision assumptions](https://ardauzunoglu.github.io/trust-functions/).

The resource archive's README specifies dimensions and LuaLaTeX but contains no separate submission/printing instructions. The dates above come from the group's request. Review spelling/author order and any course-specific printing/submission details before December 16; no new experiments are needed for this poster.
