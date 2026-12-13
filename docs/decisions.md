# Decisions and authorship

Add new decisions at the bottom of the log. Keep entries short: date, decision, reason.

## Authorship (agree in writing, revisit in December)

Authorship follows contribution, not repo ownership. Proposed order is a **draft**; all three members must agree before it is final.

| Member | Roll no. | Responsibilities (draft) | Proposed position |
|---|---|---|---|
| Tirth Amit Shah | 24306 | TBD | 1 (draft) |
| Rudranshi Patel | 24282 | TBD | TBD |
| Aryan Sanjot Jangir | 24063 | TBD | TBD |

Open items:
- [ ] Assign responsibilities (pipeline/infra, method/research, evaluation/communication) to names
- [ ] Confirm order with all members
- [ ] Ask the prof whether they expect co-authorship or an acknowledgement
- [ ] Re-check order in December against actual contributions

## Decision log

- 2026-10: Chose anomaly detection on MVTec AD over the assigned segmentation topic (prof approved).
- 2026-10: Direction chosen by paper/GSoC value, not the prof's "shallow" wording. TA to clarify what "shallow" means.
- 2026-10-10: PaDiM run with wide_resnet50_2 (not anomalib's resnet18 default) so PaDiM and PatchCore share a backbone.
- 2026-10-11: Repo created under Tirth's account; teammates added as collaborators with Write access.
- 2026-11-16: Runner saves raw (un-normalised) anomaly maps per test image (branch feat/save-maps), so AUPRO can be validated and results sliced by defect type. Reason: the headline AUPRO gain was not validated.
- 2026-12-09: Course presentations done; effort moves to the paper. First compute step stays metric validation.
- 2026-12-11: AUPRO validated. An independent common-threshold PRO on raw maps matches anomalib's logged AUPRO within 0.0003 for l23 and l12 on cable, tile, toothbrush, transistor, wood (seed 42). Clamping is irrelevant (under 0.06% of pixels saturate). The l12 - l23 deltas are not an implementation artefact at the 224 crop. The 2.4-pt gap to published PatchCore AUPRO is still unexplained: do not compare to published numbers.
- 2026-12-11: Defect-type results (5 categories, seed 42, exploratory; results/analysis_seed42_5cat/). l12 loses on transistor cut_lead (AUPRO -0.316) and misplaced (-0.214) and on cable_swap (-0.182); it gains on wood scratch/hole, tile crack and toothbrush. Predictions were stated in the plan but NOT committed here before the analysis: (1) AUPRO gain survives: yes; (2) transistor loss concentrates on misplaced: partly (cut_lead is larger); (3) gain larger on small defects: supported at image-score level, confounded in cable and transistor. The structural-vs-local grouping is post hoc.
- 2026-12-11: Decision on further runs is PENDING external review. No runs launched. Options: A) stop and write a short tech report; B) targeted maps for metal_nut, pill, screw, bottle (l23 + l12, seed 42, about 3 GPU h); C) all 10 remaining categories (about 7.8 GPU h over three accounts), then PatchCore l123 and a second seed. Use ebs3 for l12 (tile OOMs at ebs4).
- Proposed predictions for option B, to be agreed and committed BEFORE any run: (1) metal_nut/flip and pill/pill_type: l12 does not gain over l23; (2) bottle: l12 gain larger on broken_small than on broken_large; (3) if neither holds, drop the structural-vs-local story.
- 2026-12-12: Stop new runs (option A): write a short technical report from the 15-category results and the 5-category defect-type analysis, labelled exploratory. Reason: more runs would at best support a workshop-level analysis paper.
- 2026-12-12: Warning pilot (does l12/l23 heatmap disagreement flag a wrong hotspot?) stopped by its own rule: 12 of 16 misses caught vs 14 for low image score (results/warn_pilot/).
- 2026-12-13: Repo cleanup: removed the unused config template and notebooks placeholder; added docs/findings.md and full reproduction steps; kept the unmerged code commits bd1a4a0 and 21a61ef in main history with `git merge -s ours`, so finished branches can be deleted.
