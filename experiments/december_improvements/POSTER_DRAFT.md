# When Does Uncertainty Help Weak-to-Strong Learning?

Group 3 — NYCU Trustworthy AI — verified draft for the December 16 discussion.

[Poster PDF](poster_draft_dec16/POSTER_DRAFT.pdf) · [Preview](poster_draft_dec16/POSTER_DRAFT.png)

**Research question.** Can student uncertainty during weak-to-strong training improve accuracy and reliability over confidence-loss and random-gate controls?

**Setup.** CIFAR-10, weak CNN, frozen DINO ViT-S/16 plus MLP. Separate 20k teacher / 25k student / 5k validation partitions and 10k test images. Weak labels train/select the students; gold labels supply explicit diagnostics and the supervised reference.

**Verified work.** Job 854018 completed two fourteen-method validation screens, five fresh paired pipeline evaluation seeds, and five fixed-teacher student seeds: 108 heads. A matched checkpoint follow-up completed 35 new optimized trajectories and 70 selected-model evaluations, with five fresh student seeds using the five existing teacher/split caches.

**Main controlled study.** Entropy gate Dent50 improves ECE and MC error AUROC versus B and random on all five main seeds. Its accuracy is 71.83 ± 1.82%, versus random 72.07 ± 1.88%; an accuracy advantage is not established. D100 has the highest mean accuracy (72.36 ± 2.99%), and D0 the lowest ECE (.0262 ± .0173), demonstrating that MC averaging and soft consistency are important controls.

**Checkpoint finding.** The student fits useful image structure early, then increasingly imitates teacher mistakes. Training loss decreases while validation CE rises; small late teacher-agreement differences can pick substantially worse gold-accuracy checkpoints. The follow-up compares two weak-only checkpoint rules on exactly the same trajectories. B with the earlier tolerance rule reaches **74.82 ± 2.00%**, beating matched A by **1.45 ± .27 percentage points** and random by **.59 ± .22 pp**, on all five paired seeds. These are sample SDs, not confidence intervals.

**Reliability is conditional.** With matched earlier selection, Dent50 still has the highest mean MC error AUROC, but the gain over B is mixed across seeds; its calibration advantage over random disappears. No uncertainty-aware method consistently beats B across the desired outcomes. Earlier checkpoints also change effective alpha exposure, so the policy effect is not solely an identified overfitting mechanism.

**Mechanism.** D50/Dent50 select cleaner labels, but mostly harden student–teacher agreements, where corrective self-gradients are small. The weak-label CE coefficient remains unchanged across gate subsets. For hard B/C targets, alpha cancels entirely on agreements. Label purity, student certainty and downstream usefulness are different quantities.

**Panels.** The PDF contains the five-seed original-policy accuracy/calibration/ranking table and gate diagnostic, plus the separate matched checkpoint finding. Additional plots for the presentation are linked from [RESEARCH_PROGRESS.md](RESEARCH_PROGRESS.md): actual coverage/reliability curves, training/validation curves, alpha/gate trajectories and paired policy effects. Do not pool the cohorts or substitute synthetic plots for CIFAR evidence.

**Limitations.** One teacher strength; frozen-feature head uncertainty; five paired units; repeated test benchmark; cached teacher/split blocks in the follow-up; exploratory development informed by labeled validation diagnostics and previously seen test results. Every checkpoint decision uses weak labels only, but the research-development process is not gold-blind. Trust Functions requires separate correctness supervision and is not reproduced here.

**Takeaway for Professor Hong.** We completed the requested controls and five-seed analyses. Uncertainty can improve some reliability metrics, but robust checkpoint selection currently helps accuracy more than the uncertainty variants. Our strongest contribution is identifying and controlling these mechanisms, including the negative results.
