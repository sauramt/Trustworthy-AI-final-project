# Poster quality review

## v4 review: December 18, 2026

- **Scope:** the seven points of the 16 December discussion (README, "Changes in v4"). No training and no new test evaluation; the table, the paired effects and every v3 number are unchanged (recomputed and asserted by `check_poster.py`).
- **New numbers:** the gate diagnostics (wrong teacher labels, student–teacher agreement, self-target gradient size per half; share of hard self-targets that contradict the teacher) are pooled from the `hard_*`/`soft_*` columns of the 856249 epoch logs over epochs 1 to the selected epoch, then averaged over the five realizations. `build_figures.py` asserts the claims in the text (cleaner hardened half, higher agreement there, smaller soft-half gradient than the random gate's hard half, monotone contradiction share and accuracy gain) on every realization before it writes the figures; `check_poster.py` recomputes them independently from `plot_data.json`.
- **Wording checked against the logs:** "between A and B" and "B fits the teacher's labels least" hold in the selected epochs (2–4), not at epoch 20, and the poster says so. B's contradiction share uses MC-mean agreement (B's target uses one dropout pass): labelled approximate. The contradiction–accuracy ranking is a five-method pattern, not a causal test; the poster does not call it one.
- **Reproduced figure:** Burns et al. Fig. 1 from the arXiv source, credited on the poster as an illustration that is not one of our experiments.
- **Visual:** one page, 122 × 91 cm, fonts embedded; no overfull/underfull box, no text outside the page; figure blocks no longer start on the title rule; full-page and per-column renders reviewed. Compiled with LuaHBTeX 1.22 (TeX Live 2025) in a clean copy outside the repository.

## v1 review: December 9, 2026

### Scientific review: passed

- Read the research progress, independent-confirmation summary, poster outline, matched-checkpoint tables, original pilot/proposal methodology and December discussion material. Reviewed the actual calibration, accuracy–coverage and risk–coverage figures in addition to the selected poster plots.
- Primary evidence is exactly five new teacher/split/student realizations (301–305), with matched conditions and the frozen earlier weak-label-only selector. The table excludes C and the supervised ceiling. Historical/synthetic results are not pooled.
- Table entries, sample SD (ddof=1), paired +1.60 ± .51 and +.67 ± .51 percentage-point effects are generated from saved results. All 21 input-file hashes are checked. Both gates lose accuracy to B/random on all five; Dent50's AUROC wins are 4/5 versus random and 3/5 versus B; D50's ECE wins versus random are 2/5. Mean rankings are not called significance.
- The separate +1.54 ± 1.40 percentage-point selector effect uses identical B trajectories from exploratory job 854785 and explicitly discloses reused teacher/split blocks. The independent study froze the rule. Gold validation is diagnostic only; schedule exposure remains a confound.
- The simplified training plot uses the same B histories as the full verified curves. It shows weak-label training CE alongside weak/gold validation CE, avoiding comparison of different loss scales. Its second panel shows weak/gold validation accuracy and the actual selected-epoch range. Curves and bands use all five realizations.
- A/B/C, MI/entropy/random gates and their self-target/weak-label roles match the implementation. B is described as a multiclass adaptation inspired by Burns et al., not an exact reproduction. The uncertainty gate does not filter teacher labels. Trust Functions has different correctness supervision and is explicitly not reproduced.
- ECE, MC predictive-entropy error AUROC and AURC have distinct definitions. Highest-mean AUROC and lowest-mean ECE/AURC claims are not conflated. The poster states limited power, shared benchmark, frozen representation, one dataset/teacher architecture and exploratory development history.
- Primary reference pages/manuscripts were checked for Burns et al., Thuy and Benoit, Caron et al., and Uzunoglu/Zhang/Khashabi. No uncompleted shift experiments or significance claims are presented.

### Visual review: passed

- Used the professor's actual nested LaTeX template, not a substitute. Gemini and its supplied color style plus NYCU logo are byte-identical. Lato/Raleway fonts, blue banner/footer, block rules, equal columns and separator widths are preserved.
- PDF is one page, 122 × 91 cm landscape, matching the official compiled template. All fonts are embedded; graphs and methodology drawing are vector content. Only the original logo is raster.
- Reviewed the whole rendered page and full-size left/right column crops. Corrected uneven whitespace by balancing fixed-height columns; moved metric definitions to the left. Enlarged references and removed an overlapping plot annotation.
- Main body is nominal 26 pt, block titles 32 pt, references 19.5 pt. Figure labels/legends were enlarged for the final physical column width. Mathematical subscripts/superscript citations are appropriately smaller.
- No overfull/underfull boxes, missing characters, text outside the page, visible clipping, overlapping panels or placeholder text. Header names/accents and institutional affiliation match the request. Main accuracy result, reliability tradeoff and checkpoint message are visually distinct.
- A clean copy containing only deliverable assets compiled outside the repository with no experiment folders, personal paths or HPC access. Its PDF text matches the delivered poster.

### Group review before December 16

Confirm author order/spelling and any printing/submission requirements not included in the resource ZIP. The PDF retains the official 122 × 91 cm size; do not silently resize it to a different paper standard. Its December 2026 footer works for both the December 16 discussion and December 23 exhibition. No outstanding scientific or visual defect was found in these reviews. The original resource ZIP and the user's modified historical poster PDF were left unchanged. No GPU experiment or final report was created.
