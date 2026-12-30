# RadiDINO-Diff: Arm A on ICU-100

**All 10 patient folds selected a score cutoff of 0.60.** At that cutoff, Arm A
reached **0.517 one-to-many detection F1** (95% patient-bootstrap interval
0.425–0.577) and marked **12.52% of the image on average**. Signed pixel Dice
against individual readers was **0.238**.

![Detection F1 peaks at 0.60. Marked area increases as the cutoff falls, but F1 does not consistently improve.](thresholds.png)

Lowering the cutoff from 0.60 to 0.30 increased mean marked area from 12.52%
to 16.25%, while F1 fell from 0.517 to 0.482. The 17% line is a descriptive
guide to **mean** area, not a per-image limit or a clinical standard.

## Threshold sweep

| Score cutoff | One-to-many F1 | Mean image area marked |
|---:|---:|---:|
| 0.02 | 0.4144 | 27.43% |
| 0.05 | 0.4599 | 23.54% |
| 0.10 | 0.4461 | 20.78% |
| 0.20 | 0.4701 | 18.01% |
| 0.30 | 0.4817 | 16.25% |
| 0.40 | 0.4968 | 14.86% |
| 0.50 | 0.4878 | 13.67% |
| **0.60** | **0.5175** | **12.52%** |
| 0.75 | 0.5049 | 10.71% |
| 0.90 | 0.4736 | 8.20% |

## How to read the results

- **Model:** frozen RAD-DINO blocks 6, 9 and 12, early fusion before temporal
  comparison, and a supervised head trained on synthetic pairs. Epoch 17,
  no support examples.
- **Evaluation:** 100 ICU radiograph pairs from 77 patients, five clinician
  readers. The cutoff was selected on nine patient groups and applied to the
  held-out group. The interval uses 1,000 patient bootstrap resamples with
  threshold selection repeated. This was a reused development cohort.
- **Regions:** apply the strict cutoff to the magnitude of the signed score.
  Separately for each sign, keep 8-connected regions larger than 250 pixels
  at 512 × 512 equivalent resolution.
- **Detection F1:** each region counts once if it overlaps or touches at least
  one same-sign region of the other observer. Divide the sum of matched regions
  on both sides by the sum of all regions. Pool across pairs and both signs
  within each reader, then average the five reader scores.
- **Area:** fraction of each image covered by all retained model regions,
  averaged over pairs. It is neither individual region size nor pixel overlap
  with the clinicians' annotations.

Source: [December 26 support-kind evaluation](../few_shot_support_kinds_20261226_1225/index.md)
and its [numerical report](../few_shot_support_kinds_20261226_1225/summary.json),
entry `table → arm_a_supervised → support-free → n0`.
The curve uses that evaluation throughout, not a rescore of the original
October masks. Only aggregate results are shown.
