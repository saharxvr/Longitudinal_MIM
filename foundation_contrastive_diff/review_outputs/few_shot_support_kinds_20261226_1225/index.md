# ICU support-kind study

Queries: all 100 pairs (77 patients); supports from other patients (10 patient groups), n 1, 4, 16, 64, 5 draws. Every map scored at |score| > t for t in 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.75, 0.9, components > 250 px; F1 = the review's one-to-many F1 (region counts pooled over the pairs, mean of the clinicians). Every F1 is at a threshold chosen by cross-validation (chosen on the other patient groups, applied to the held-out group); 95% CIs resample patients (1000 samples) and repeat the choice. Pixel Dice: signed Dice against each clinician's ellipses at the same chosen thresholds (does not reward large regions).

Heads: r7_fsdiff = fsdiff of run_few_shot_6_9_12_run7_wide_empty (epoch 14); rc_fsdiff = fsdiff of run_few_shot_6_9_12_run7_current (epoch 15)

## Support kinds

| kind | labels given to the supports | pool pairs | n not possible | note |
|---|---|---|---|---|
| consensus_1 | pixels marked by >= 1 of 5 (union, reference) | 100 | - |  |

## F1 by support kind at n = 16 (difference vs `consensus_1`, union supports)

| kind | r7_fsdiff | rc_fsdiff |
|---|---|---|
| consensus_1 | 0.491 | 0.472 |
| arm_a_supervised (no support) | 0.517 (0.425-0.577) | 0.517 (0.425-0.577) |
| r7_fsdiff_n0 (no support) | 0.376 (0.329-0.412) | 0.376 (0.329-0.412) |
| rc_fsdiff_n0 (no support) | 0.352 (0.298-0.401) | 0.352 (0.298-0.401) |

without:X rows are scored against X only. ![F1 by kind](kinds.png)

![F1 by support size](n_curves.png)

## r7_fsdiff

| kind | n = 1 | n = 4 | n = 16 | n = 64 | n = 16: vs union (95% CI) | threshold chosen | scored area | pixel Dice | F1 at 0.75 |
|---|---|---|---|---|---|---|---|---|---|
| consensus_1 | 0.442 (0.406-0.474) | 0.462 (0.417-0.510) | 0.491 (0.430-0.531) | 0.497 (0.419-0.541) | - | 0.3 x10 | 12.6% | 0.255 | 0.441 |

## rc_fsdiff

| kind | n = 1 | n = 4 | n = 16 | n = 64 | n = 16: vs union (95% CI) | threshold chosen | scored area | pixel Dice | F1 at 0.75 |
|---|---|---|---|---|---|---|---|---|---|
| consensus_1 | 0.398 (0.365-0.441) | 0.453 (0.415-0.494) | 0.472 (0.432-0.520) | 0.491 (0.436-0.541) | - | 0.5 x7, 0.3 x2, 0.2 x1 | 12.0% | 0.259 | 0.453 |

## Whose labels: own clinician, others, union with and without that clinician

Scored against each clinician X with the threshold chosen against X; mean over X. own = X's labels; others = another single clinician's labels (mean); without = union of the others (X's labels left out); union = all clinicians; majority = the consensus of a majority; mixed = each support labelled by one clinician. ![adaptation](adaptation.png)

## The setting chosen on ICU

Per head, the (kind, n, threshold) with the best F1 on the other patient groups, applied to the held-out group: the F1 to expect from choosing the support kind on ICU (without:X kinds excluded).

| head | scope | expected F1 (95% CI) | candidates | chosen in the folds | in-sample best | optimism | vs consensus_1 n16 | vs support-free |
|---|---|---|---|---|---|---|---|---|
| r7_fsdiff | any n | 0.497 (0.420-0.541) | 40 | consensus_1 n64 @0.4 x10 | consensus_1 n64 @0.4 (0.497) | +0.000 | +0.005 (-0.028 to +0.033) | r7_fsdiff_n0 +0.121 (+0.054 to +0.169); rc_fsdiff_n0 +0.145 (+0.073 to +0.198); arm_a_supervised -0.021 (-0.104 to +0.048) |
| r7_fsdiff | n1 | 0.442 (0.406-0.474) | 10 | consensus_1 n1 @0.02 x10 | consensus_1 n1 @0.02 (0.442) | +0.000 | -0.050 (-0.080 to +0.000) | r7_fsdiff_n0 +0.066 (+0.030 to +0.103); rc_fsdiff_n0 +0.090 (+0.046 to +0.134); arm_a_supervised -0.076 (-0.135 to +0.005) |
| r7_fsdiff | n4 | 0.462 (0.417-0.510) | 10 | consensus_1 n4 @0.2 x9, consensus_1 n4 @0.05 x1 | consensus_1 n4 @0.2 (0.471) | +0.009 | -0.029 (-0.042 to +0.009) | r7_fsdiff_n0 +0.086 (+0.055 to +0.136); rc_fsdiff_n0 +0.111 (+0.067 to +0.166); arm_a_supervised -0.055 (-0.111 to +0.025) |
| r7_fsdiff | n16 | 0.491 (0.430-0.531) | 10 | consensus_1 n16 @0.3 x10 | consensus_1 n16 @0.3 (0.491) | +0.000 | +0.000 (+0.000 to +0.000) | r7_fsdiff_n0 +0.115 (+0.063 to +0.157); rc_fsdiff_n0 +0.140 (+0.079 to +0.189); arm_a_supervised -0.026 (-0.099 to +0.046) |
| r7_fsdiff | n64 | 0.497 (0.419-0.541) | 10 | consensus_1 n64 @0.4 x10 | consensus_1 n64 @0.4 (0.497) | +0.000 | +0.005 (-0.031 to +0.035) | r7_fsdiff_n0 +0.121 (+0.053 to +0.169); rc_fsdiff_n0 +0.145 (+0.072 to +0.199); arm_a_supervised -0.021 (-0.101 to +0.048) |
| rc_fsdiff | any n | 0.491 (0.436-0.541) | 40 | consensus_1 n64 @0.5 x9, consensus_1 n64 @0.3 x1 | consensus_1 n64 @0.5 (0.495) | +0.004 | +0.019 (-0.023 to +0.035) | r7_fsdiff_n0 +0.115 (+0.070 to +0.161); rc_fsdiff_n0 +0.139 (+0.090 to +0.180); arm_a_supervised -0.027 (-0.089 to +0.050) |
| rc_fsdiff | n1 | 0.398 (0.365-0.441) | 10 | consensus_1 n1 @0.02 x8, consensus_1 n1 @0.1 x1, consensus_1 n1 @0.05 x1 | consensus_1 n1 @0.02 (0.407) | +0.009 | -0.074 (-0.111 to -0.042) | r7_fsdiff_n0 +0.022 (-0.010 to +0.071); rc_fsdiff_n0 +0.047 (+0.009 to +0.095); arm_a_supervised -0.119 (-0.175 to -0.032) |
| rc_fsdiff | n4 | 0.453 (0.415-0.494) | 10 | consensus_1 n4 @0.3 x6, consensus_1 n4 @0.2 x4 | consensus_1 n4 @0.3 (0.457) | +0.004 | -0.018 (-0.050 to +0.002) | r7_fsdiff_n0 +0.077 (+0.046 to +0.120); rc_fsdiff_n0 +0.102 (+0.062 to +0.147); arm_a_supervised -0.064 (-0.118 to +0.016) |
| rc_fsdiff | n16 | 0.472 (0.432-0.520) | 10 | consensus_1 n16 @0.5 x7, consensus_1 n16 @0.3 x2, consensus_1 n16 @0.2 x1 | consensus_1 n16 @0.5 (0.484) | +0.012 | +0.000 (+0.000 to +0.000) | r7_fsdiff_n0 +0.096 (+0.068 to +0.148); rc_fsdiff_n0 +0.120 (+0.089 to +0.171); arm_a_supervised -0.046 (-0.094 to +0.038) |
| rc_fsdiff | n64 | 0.491 (0.436-0.541) | 10 | consensus_1 n64 @0.5 x9, consensus_1 n64 @0.3 x1 | consensus_1 n64 @0.5 (0.495) | +0.004 | +0.019 (-0.021 to +0.035) | r7_fsdiff_n0 +0.115 (+0.070 to +0.161); rc_fsdiff_n0 +0.139 (+0.091 to +0.180); arm_a_supervised -0.027 (-0.087 to +0.049) |

## Paired head comparisons

### rc_fsdiff - r7_fsdiff

| kind | rc_fsdiff | r7_fsdiff | difference (95% CI) |
|---|---|---|---|
| consensus_1 (n = 16) | 0.472 | 0.491 | -0.020 (-0.039 to +0.041) |
| chosen setting (any n) | 0.491 | 0.497 | -0.006 (-0.049 to +0.055) |
| chosen setting (n1) | 0.398 | 0.442 | -0.043 (-0.059 to -0.016) |
| chosen setting (n4) | 0.453 | 0.462 | -0.009 (-0.040 to +0.020) |
| chosen setting (n16) | 0.472 | 0.491 | -0.020 (-0.039 to +0.041) |
| chosen setting (n64) | 0.491 | 0.497 | -0.006 (-0.050 to +0.057) |

![F1 against scored area](area_f1.png)
