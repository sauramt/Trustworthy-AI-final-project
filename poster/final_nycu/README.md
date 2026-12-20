# Final NYCU research poster

**Title:** When Does Uncertainty Help Weak-to-Strong Learning?

**Version:** v4.1, 20 December 2026: v4 plus the instructor as author and the departmental affiliations, as asked in the E3 post of 19 December ("Final Poster Exhibition – Guidelines and Reminders", point 2). v4 (18 December) was revised after the 16 December project discussion (see "Changes in v4" below). v3 (Djamel, 15 December) was the draft shown on 16 December.

**Authors (Group 3 + instructor):** Chloé Deux-Pancera; Djameledine Kacem Hadji; Tomás Saura Martínez; Yu-Hsin Hung (instructor)

**Affiliations:** National Yang Ming Chiao Tung University (NYCU), Taiwan: Department of Computer Science (Chloé Deux-Pancera, Tomás Saura Martínez); Institute of Data Science and Engineering (Djameledine Kacem Hadji); Institute of Statistics (Yu-Hsin Hung). Home universities are not listed (group decision, 20 December).

**Presentation:** draft discussed December 16, 2026; PDF due on E3 December 21, 2026 23:59 (`G3_Poster.pdf`); final poster session December 23, 2026

## Files

- `poster.pdf`: single-page print poster, **122 × 91 cm landscape**.
- `poster_source.zip`: self-contained editable handoff, including the compiled PDF and required assets.
- `poster.tex`: editable LuaLaTeX source; `references.tex`, `numbers.tex`, `results_rows.tex` and `gate_rows.tex` are included locally. Every number in the poster text comes from `numbers.tex` (generated), not typed by hand.
- `beamerthemegemini.sty`, `beamercolorthemeuleth.sty`, `logos/NYCU_2.png`: the professor's exact supplied theme/branding assets, unchanged.
- `figures/`: vector PDF figures and PNG previews generated from verified experimental records by `build_figures.py` (`results_overview`, `training_curves`, `gate_mechanism`) and `build_w2s_figure.py` (`w2s_workflow`, unchanged since v3); plus `burns2024_fig1.png`, the illustration reproduced from Burns et al. (see "Reproduced figure").
- `plot_data.json`: exact source values (v4: plus the per-epoch training logs of all five methods) and source-file hashes; `statistics.json`: recomputed means/sample SD, paired effects and (v4) the gate diagnostics.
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

The v4 PDF was built with LuaHBTeX 1.22 (TeX Live 2025, Debian packages) in a clean copy of this folder outside the repository (`BUILD_LOG.txt`); v3 used a portable TeX Live 2026 toolchain. The poster itself has **no personal absolute paths, temporary compiler paths or HPC dependencies**. All fonts are embedded in the compiled PDF.

Optional verification: `python3 check_poster.py` (requires NumPy and PyMuPDF) checks the source arithmetic, table/claim values, one-page geometry, fonts, page bounds, unchanged official assets and absence of TeX overflow/missing-glyph errors. Since v4 it also recomputes the gate diagnostics from the epoch logs and re-tests the claims of the "Why did uncertainty not help?" block realization by realization. `STANDALONE_VERIFICATION.json` records a successful clean compilation outside the repository with no experiment files available.

## Optional figure regeneration

Existing vector figures are committed; compilation does not need Python or the experiment folders. To regenerate them from the committed, exact data export:

```sh
python3 build_figures.py
```

Requires Python, NumPy and Matplotlib. Plot fonts use Lato when available (including `kpsewhich Lato-Regular.ttf` from TeX Live), otherwise Matplotlib's sans-serif fallback. The supplied figure PDFs embed Lato. `python3 build_figures.py --refresh-data` re-exports the same versioned experiment records from this repository; it does not access HPC or run experiments.

## Evidence and scope

Primary table/plots: independent confirmation at `experiments/december_improvements/independent_confirmation/results/seed301` through `seed305`, frozen protocol, new teachers/splits. Mean ± **sample SD, ddof=1**, n=5. Method C is explicitly exploratory and is absent from this confirmation table. Deterministic predictions define accuracy/ECE; MC predictive entropy ranks their errors. The poster plots contain absolute accuracy, ECE/AUROC, the training curves of B and both gates, and the gate diagnostics; the raw full figures also include risk–coverage/calibration and were reviewed before selecting this concise subset.

The +1.54 ± 1.40 percentage-point checkpoint effect comes from the **separate exploratory** job 854785, comparing two selectors on identical B trajectories with reused teacher/split blocks. It is not an independent-confirmation accuracy gain. The independent rule was frozen before running its five realizations; gold validation is diagnostic only. Earlier selection also changes confidence-loss schedule exposure.

The poster presents a controlled negative accuracy result: B beats both uncertainty gates and random in all five new pairs. Dent50 has the best mean MC error AUROC and D50 the best mean ECE, but neither is a universal reliability winner. No statistical-significance or untouched-benchmark claim is made. B is an adaptation inspired by Burns et al.; our gates are not a reproduction of Trust Functions.

References were checked on December 9 against primary sources:

1. [Burns et al., ICML 2024](https://proceedings.mlr.press/v235/burns24b.html).
2. [Thuy and Benoit, EJOR 2024, accepted manuscript](https://arxiv.org/html/2403.10168v1), [publisher DOI](https://doi.org/10.1016/j.ejor.2023.09.009).
3. [Caron et al., DINO](https://arxiv.org/abs/2104.14294).
4. [Uzunoglu, Zhang and Khashabi, ICML 2026](https://proceedings.mlr.press/v306/uzunoglu26a.html), [author method description and supervision assumptions](https://ardauzunoglu.github.io/trust-functions/).

The resource archive's README specifies dimensions and LuaLaTeX but contains no separate submission/printing instructions. E3 asks for the PDF as `GroupID_Poster.pdf` by December 21, 23:59.

## Changes in v4 (18 December 2026)

Chloé's notes from the 16 December discussion (WhatsApp, 16 Dec), point by point. No experiment was run: every new number is read from the same independent-confirmation records (job 856249) as the table.

1. **Shorter section titles:** Motivation, Problem, Training objective, Methods, Experimental design, Results, Accuracy and reliability, Training curves, Why did uncertainty not help?, Future work, Conclusions and limitations. They also follow the E3 list (background/motivation, problem, method, results/discussion, conclusions/limitations, references).
2. **Training curves of both gates** (professor's request): `figures/training_curves.pdf` now shows B, the entropy gate and the MI gate (weak-label training loss and gold validation loss), and the gold validation accuracy of all five methods, with the selected epochs shaded. It replaces `training_validation.pdf` (B only). To make room, accuracy and reliability share one row (`results_overview.pdf`, the same marks as v3's `accuracy.pdf` and `reliability.pdf`), and the training curves moved to the middle column.
3. **Burns et al. illustration** in the Motivation block, captioned as an illustration that is not one of our experiments (see "Reproduced figure"). The workflow + "what each model can do" figure stays, in the Problem block.
4. **Why uncertainty gating did not help:** new block with `figures/gate_mechanism.pdf`, the hard/soft table `gate_rows.tex` and three points:
   - the hardened half is already safe: the teacher is wrong on 18 % (entropy) / 24 % (MI) of it, and the student already agrees with the teacher on 86 % / 81 %;
   - the soft half (the question from the discussion): it holds most wrong teacher labels (59 % / 53 %), and its soft self-target is the student's own MC-mean prediction, so the self-term's gradient is small (0.08, against 0.36 for the random gate's hard targets). The teacher term dominates there and the student copies the wrong labels, as A does;
   - B hardens every image, so its own prediction contradicts the teacher label on 31 % of images, against 7–9 % for the gates. Accuracy gain over A rises with this share (A 0 %, entropy 7 %, MI 9 %, random 15 %, B 31 %); the ranking holds inside every realization (Spearman ρ 0.7–1.0). Five methods: a consistent pattern, not a causal test.
   Diagnostics are pooled over the training epochs up to each selected checkpoint (epochs 1 to 2–4), from the `hard_*`/`soft_*` columns of the epoch logs. B's share uses the MC-mean agreement, while B's real target uses one dropout pass: an approximation, stated on the poster.
5. **Training objective:** the loss is now its own block, with the two terms labelled (teacher supervision, student self-target) and the definitions of the student prediction p_i and the MC-dropout mean p̄_i.
6. **Entropy and MI gates explained separately,** each with its formula: normalized predictive entropy (total uncertainty) and mutual information H(p̄) − mean H(p⁽ᵗ⁾) (disagreement between dropout passes). The gate rule names q = 50 %.
7. **Future work:** uncertainty is still useful as a flag for human review (the uncertain half carries 59 % wrong teacher labels against 18 %); next experiments: down-weight unreliable teacher labels, focus on teacher–student disagreements, vary teacher strength. Conclusions and limitations are one block.

Also fixed from the v3 review: the gate diagnostics now come from the confirmation cohort itself (v3 quoted the exploratory 854018 cohort as "the main five-seed study"); "α = 0.5 after warm-up" is now "α rises from 0 to 0.5 over the first 4 of 20 epochs" (the selected checkpoints, epochs 2–4, are inside that ramp); q is named; figure blocks start clear of the title rule. The checkpoint effect (+1.54 ± 1.40 pp, separate exploratory study) moved from its own block into the limitations.

## Reproduced figure

`figures/burns2024_fig1.png` is Figure 1 of C. Burns et al., *Weak-to-Strong Generalization: Eliciting Strong Capabilities With Weak Supervision*, ICML 2024 (arXiv:2312.09390, file `figures/figure1_transparent.png` of the arXiv source, SHA-256 `d01863aa…3518`), flattened onto white and cropped to its drawing (box 80, 130, 1960, 1060 px). It is reproduced for this course poster with attribution on the poster; copyright stays with the authors (arXiv non-exclusive distribution license, not a Creative Commons license).
