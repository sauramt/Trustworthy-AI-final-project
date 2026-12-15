# Scientific, editorial and visual review

Initial review: December 13, 2026. The final December 15 poster-v3 consistency review is recorded below. No new model training, feature extraction or inference was run for report preparation. All report edits are confined to `report/final_neurips/`; existing research/poster work is preserved.

## Scientific checks

- Read the final poster PDF (`poster/FINAL_poster_v2_proposal.pdf`), tracked poster source/PDF, research-progress report, independent-confirmation summary, checkpoint-study summary/protocol, original proposal and feedback notes, pilot implementation/results, controlled training/selection code, manifests/configurations, histories and saved prediction records. Final terminology follows the poster, with Dent50/entropy and D50/MI mapped explicitly.
- Main narrative is a controlled negative accuracy result. Confidence loss leads accuracy; uncertainty offers small, inconsistent reliability benefits. The abstract and conclusion make no universal-success or significance claim.
- The teacher-label and self-target terms are distinct. Gates change self-target hardness, not teacher-loss inclusion. Hard-target agreement makes the mixed loss equal teacher CE, independent of alpha. Mean-gradient diagnostics support a hypothesis, not a causal claim about gradient usefulness.
- A02-inspired multiclass confidence loss is identified as an adaptation. Trust Functions is described as teacher-correctness learning with additional source supervision, not as a label-free method or a reproduced baseline.
- Pilot, original controlled study, same-trajectory checkpoint intervention and final independent confirmation are separated. New teachers/splits share canonical image pools/test data; development involved earlier diagnostic/test observations. No historical results are pooled with confirmation.
- All headline independent means/sample SDs, paired differences/signs, PGR and fixed-coverage results are recomputed. B−A is +1.60 ± 0.51 percentage points, B−random +0.67 ± 0.51; each wins 5/5. Both gates lose accuracy to B and random in every pair. Dent50 AUROC wins 4/5 over random and 3/5 over B; each uncertainty gate improves ECE over random only 2/5.
- The saved-prediction audit checks 30 models × 10,000 images and recomputes seven primary metrics per model (210 values). All agree to below 1e-9. It preserves the original float32 ECE bin comparisons. Accuracy/ECE use deterministic predictions; MC entropy ranks those predictions' errors.
- All 30 selected checkpoint epochs are reproduced from weak-only histories. The ceiling is explicitly supervised. Diagnostic gold validation does not select competitors. Twenty epochs finish before retrospective selection; the earlier rule is not presented as an online stop or risk guarantee.
- Checkpoint B improvement +1.54 ± 1.40 points is recomputed from paired saved runs (four improvements, one tie). Selected epochs average 6.6 vs 2.6; exact update-wise warm-up arithmetic reproduces mean experienced alpha 0.30735 vs 0.16186. The report discloses this confound.
- Training endpoints (objective, weak/gold CE and gold accuracy), gate teacher-error/agreement/gradient statistics, controlled C−Cmean result and pilot tables are cross-checked. Older proposal/pilot prose contains preliminary or rounded values; final saved JSON records take precedence. Gate diagnostics count repeated post-warm-up visits, including after selection, and are not mislabeled as independent-confirmation measurements.
- ECE, AUROC, AURC and fixed-coverage accuracy are defined with correct directions and distinct interpretations. Sample SD is never called SE or a confidence interval. The binomial SE in checkpoint selection is explicitly a heuristic tolerance.
- Dataset, teacher, student features, preprocessing, optimization, dropout passes, warm-up, random streams and paired seeds are documented. The limited power, one teacher/dataset, frozen representation, shared test data, exploratory history and selection/schedule confounds are disclosed. Future work is clearly unperformed.
- Bibliographic metadata and supervision assumptions were checked against direct PMLR/arXiv/CVF/CIFAR sources. Eight BibTeX references resolve. No invented observations or citations were introduced.

## Build and numerical verification

- Exact professor-supplied NeurIPS 2025 style retained byte-for-byte; provenance hashes are in `template/provenance.json`.
- User's eight-page cap takes precedence over the generic template's nine-page conference allowance. Final report: **7 main pages, 1 references page, 4 appendix pages**.
- pdfLaTeX + BibTeX through latexmk completes with no errors, undefined citations/references, missing glyphs or overfull boxes. Remaining underfull-box diagnostics are ordinary line/page justification notices and were visually reviewed.
- All 26 PDF font objects are embedded and scalable; no Type 3 bitmap fonts remain. Every page is US Letter, as specified by the template; all extracted words remain within page bounds.
- `check_report.py` verifies 99 input hashes, frozen selections, primary arithmetic, PDF structure and audited curve-export integrity. `BUILD_VERIFICATION.json` records the delivered PDF hash.
- Existing evaluation suite: `python3 -m unittest discover -s evaluation -p test_evaluation.py -v` — **13 tests passed**. These are numerical/plotting fixtures and source checks, not research experiments.
- Clean standalone compilation outside the repository with only report sources, table inputs, style and figures passed; extracted text is identical on all 12 pages. No experiment/HPC files were available. `STANDALONE_VERIFICATION.json` records this check.
- All six external figures and six table inputs regenerate from committed `data.json` and `curve_data.npz`; the pipeline is vector TikZ in the main source. Raw predictions are required only to rerun their optional audit/export.

## Visual review

Every rendered page was inspected, including high-resolution checks of the title/authors, equations, main table, metric comparisons and appendix prediction plots. Figures are vector and captions identify populations, sample SD and interpretation.

| Pages | Review |
|---|---|
| 1 | Correct title, three author spellings/order and NYCU affiliation; 184-word approximate abstract; course notice. |
| 2–3 | Related work and methods readable; pipeline placed within methods; equations numbered and within margins. |
| 4–5 | Metrics/setup distinguish label sources; actual training curves readable; exploratory/confirmation sections explicit. |
| 6–7 | Main table and uncertainty panels fit; paired claims and discussion supported; concise limitations/conclusion end on page 7. |
| 8 | Eight references with working source hyperlinks; no missing entries or bibliography errors. |
| 9–10 | Settings, pilot/controlled tables and gate diagnostics fit; populations and repeated-visit caveat clear. |
| 11 | Checkpoint table/paired plot and six validation panels share one page without orphaned headings or overflow. |
| 12 | Coverage table, risk–coverage and calibration plots readable; AUROC is not conflated with selective risk. |

No technical blocker remains. Human review is limited to any upload/filename requirement not present in the supplied resources; no additional experiment is needed for this report.

## Final poster-v3 consistency review — December 15, 2026

- Fetched and fast-forwarded to `8445e51`, the already-merged PR #2 by Tomás. Inspected commits `6919fce` (earlier experiment artifacts) and `569affea` (workflow figure), PR status/body, training/aggregation source, ten raw study-1 JSON records, summary CSV and saved-probability schema. No PR was merged by this revision.
- Used the user-supplied approved `~/Desktop/Trustworthy AI/poster_v3.pdf` as the visual reference (SHA-256 `afaa46e37297e6ac97c2d2925f7915e969d65dd13fcffefbc805a01999bde26e`). Its hash was checked again after the work; it was never changed or copied over a repository poster.
- Figure 1 is the original merged `w2s_workflow.pdf`, copied byte-for-byte. Its decompressed drawing stream is identical to Form XObject 16 embedded in the approved poster. It shows the five-box pipeline, teacher/A/B/supervised-ceiling bars, sample SD, 61.9/73.0/74.6/95.4 display values and B's 38% PGR. Exact unrounded source means, SDs and per-realization PGR match the report snapshot.
- Figure 3 is the approved accuracy panel (Form 17); new Figure 8 is the approved reliability panel (Form 18). Both original vector drawing streams and resources were extracted unchanged. They contain text and paths, not raster images or poster screenshots. This preserves the approved descriptive method labels and exact colors, whereas the older tracked figure PDFs still use raw method codes. `POSTER_ASSET_PROVENANCE.json` records asset hashes and the import operation.
- The exact reliability panel is in Appendix D at readable full width; the main table/text retain precise reliability results. All existing report-specific training, checkpoint, calibration and risk–coverage figures remain unchanged. The old duplicate three-panel comparison was removed.
- Reproduced all twenty methods' accuracy/ECE/error-AUROC mean-and-sample-SD pairs in the additional study's shipped CSV directly from ten saved JSON files. Added only the useful alpha/q sensitivity summary as exploratory Table 8 and Appendix D. Values tested are q = 0/.25/.5/.75/1 and alpha_max = .25/.5/.75 (B and D50). Test-evaluated sweeps, maximal weak-validation selection and shared RNG streams differ from final confirmation. Checkpoints/logs/split sidecars are absent, so the added audit is aggregation rather than an inference audit.
- The additional records support calibration/ranking trade-offs, not a uniquely optimal q=.5 or a general B accuracy winner: D75/D100 exceed B's mean accuracy at fixed alpha=.5 in that earlier study. The report avoids the PR/README's broader wording. AUROC wins against matched random are rechecked (9/10 at q=.5, 10/10 at q=.75); no significance claim or retuning is introduced.
- Companion teacher-regime and CIFAR-10-C artifacts are present on main, but are not mixed into the audited alpha/q summary. The primary-study limitation was rephrased to avoid claiming no such experiments exist anywhere in the repository. All frozen-confirmation results, prediction-audit records and original numerical tables remain unchanged.
- Kept the original structure and **seven main-text pages** by removing redundant architecture prose (already in Appendix A) and moving the exact ECE equation to Appendix A. No template, margins or font sizes were altered. References remain one page; the appendix is now five pages, for thirteen total. Eight figures and eight tables are numbered and cross-referenced.
- Visually inspected all thirteen rendered pages. Checked Figures 1/3/8 and Table 8 at higher resolution: readable labels, no clipping, ceiling explicitly a supervised reference. All bibliography/cross-references resolve, all PDF fonts are embedded/scalable, and there are no compilation errors, overfull boxes, missing glyphs or hyperref warnings.
- The updated checker verifies exact poster vectors and source data in addition to the existing 99-source/30-selection/210-primary-metric checks. The thirteen existing evaluation tests pass. A clean standalone figure-regeneration/build check verifies that five report-specific plots regenerate, the three imported poster PDFs remain byte-identical, and all thirteen pages have identical extracted text without experiment files.
- No scientific or numerical inconsistency remains between approved poster v3 and the revised report; report tables retain more precision and include explicitly separate exploratory evidence. The tracked older `poster.tex`/`poster.pdf` were not updated because the approved PDF is the authority and the user restricted edits to the report.
