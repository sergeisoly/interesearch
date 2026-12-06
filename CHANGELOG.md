# Changelog

## Papers 0.2.1 — 2026-12-06

The abstracts of both papers have been rebuilt to open with the question, and a closing paragraph of findings has been added to each Introduction. Each Discussion connects the results to the prior work cited in the Introduction, and the selective-editing paper now describes Bushnaq's German experiment alongside its LoRA comparison. The repair-transfer paper has gained a concluding paragraph, and the limitations state how many runs underlie the estimates and what the intervals resample. Method and target names have been unified across the papers, summaries and overview, and the repair-transfer summary begins with both main results. No new experiments were run, the numerical results have not changed, and the software remains at version 0.3.0.

## Papers 0.2.0 — 2026-11-18

Both papers and summaries have been revised since their first publication on 14 October 2026. The selective-editing figures show achieved target effects alongside related-language damage. The selective paper adds a session-level check and an archived comparison with Bushnaq’s German component. The primary repair table reports both targets and their paired intervals. Two retrospective repair analyses measure Portuguese spillover and sensitivity to the reference and tolerance used in cost comparisons. The research overview now shows measured results from each study.

## 0.3.0 — 2026-11-18

New CPU commands replay the retrospective analyses and export calibration measurements. The summaries include interactive rank-one geometry, measured calibration and repair effects, and paired budget comparisons.

Repair analysis checks that the donor used for cost accounting matches the donor used by all four measurement blocks. Older runs can supply their original run record, and the published archive replays with its pinned donor.

## Papers 0.1.2 — 2026-10-15

PDF bookmarks and appendix links now land at their headings. The summaries clarify the fixed VPD edit,
comparator runs and rank-one repair factors. The articles define the decomposition residual and clarify
checkpoint selection, sampled session dates and unknown pretraining overlap. Numerical results are unchanged.

## 0.2.1 — 2026-10-15

Repair fine-tune checkpoint selection now raises a clear error for non-finite CE or KL values used by its
rule. Selection for finite inputs is unchanged, and saved results reproduce exactly. Checkpoint bookkeeping
and measurement names are clearer, KL directions are documented, and the README links directly to the
selection and fitting procedures. Analysis messages describe declared stopping criteria more precisely.

## Papers 0.1.1 — 2026-10-15

Both papers have revised abstracts, explanations, discussion and appendices. Their short summaries now
focus on the research questions, methods and main results, with detailed procedures linked from the papers.
Appendix labels are consistent across HTML and PDF. Citation entries identify this revision.

No new experiments were run, and the numerical results are unchanged. The software remains at version 0.2.0.

## 0.2.0 — 2026-10-14

Code is grouped by numerical method, analysis and model stage within each study. Experimental recipes live
in each study's `recipe.yaml`; entry points load them and save the resolved settings with a run. Markdown
tables moved to `results/<study>/tables/`. The papers and their version remain 0.1.0.

Selective Editing records the source version for each stage invocation, including resumed work. A source-file
change alone no longer blocks a stage. Checks of frozen artifacts, data roles, configuration, model assets and
curvature/cache validity remain. The all-matrix LoRA condition is named `lora_24`.

The command paths below replace those in 0.1.0. There are no compatibility wrappers. The assets, quickstart and
figures commands keep their names. Guides keep their URLs and document the current commands.

| Previous module after `python -m interesearch.` | New module |
|---|---|
| `selective_editing.confirm` | `selective_editing.analysis.confirm` |
| `selective_editing.posthoc` | `selective_editing.analysis.posthoc` |
| `selective_editing.extended_comparisons` | `selective_editing.analysis.extended` |
| `selective_editing.dictionary` | `selective_editing.method.dictionary` |
| `selective_editing.fisher` | `selective_editing.method.fisher` |
| `selective_editing.references` | `selective_editing.method.references` |
| `selective_editing.run` | `selective_editing.stages.main` |
| `selective_editing.extended_comparisons_run` | `selective_editing.stages.extended` |
| `repair_transfer.analysis` | `repair_transfer.analysis.recovery` |
| `repair_transfer.finetune` | `repair_transfer.method.finetune` |
| `repair_transfer.run` | `repair_transfer.stages.run` |

Repair Transfer's analysis command no longer accepts `--table`; the figures command writes all four tables.
The source data and the numerical results of the papers are unchanged. Model parity measurements documented
for 0.1.0 continue to refer to that release.
