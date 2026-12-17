# ICU support-kind study

Queries: all 100 pairs (77 patients); supports from other patients (10 patient groups), n 1, 4, 16, 64, 5 draws. Every map scored at |score| > t for t in 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.75, 0.9, components > 250 px; F1 = the review's one-to-many F1 (region counts pooled over the pairs, mean of the clinicians). Every F1 is at a threshold chosen by cross-validation (chosen on the other patient groups, applied to the held-out group); 95% CIs resample patients (1000 samples) and repeat the choice. Pixel Dice: signed Dice against each clinician's ellipses at the same chosen thresholds (does not reward large regions).

Heads: r7_fsdiff = fsdiff of run_few_shot_6_9_12_run7_wide_empty (epoch 14); r7_dcama = dcama of run_few_shot_6_9_12_run7_wide_empty (epoch 14); r7_memory = memory of run_few_shot_6_9_12_run7_wide_empty (epoch 14); r7e_fsdiff = fsdiff of run_few_shot_6_9_12_run7_ellipse (epoch 15); r7e_dcama = dcama of run_few_shot_6_9_12_run7_ellipse (epoch 20); r7e_memory = memory of run_few_shot_6_9_12_run7_ellipse (epoch 20)

## Support kinds

| kind | labels given to the supports | pool pairs | n not possible | note |
|---|---|---|---|---|
| consensus_1 | pixels marked by >= 1 of 5 (union, reference) | 100 | - |  |

## F1 by support kind at n = 16 (difference vs `consensus_1`, union supports)

| kind | r7_fsdiff | r7_dcama | r7_memory | r7e_fsdiff | r7e_dcama | r7e_memory |
|---|---|---|---|---|---|---|
| consensus_1 | 0.491 | 0.500 | 0.476 | 0.520 | 0.503 | 0.528 |
| arm_a_supervised (no support) | 0.517 (0.425-0.577) | 0.517 (0.425-0.577) | 0.517 (0.425-0.577) | 0.517 (0.425-0.577) | 0.517 (0.425-0.577) | 0.517 (0.425-0.577) |
| r7_fsdiff_n0 (no support) | 0.376 (0.329-0.412) | 0.376 (0.329-0.412) | 0.376 (0.329-0.412) | 0.376 (0.329-0.412) | 0.376 (0.329-0.412) | 0.376 (0.329-0.412) |
| r7e_fsdiff_n0 (no support) | 0.446 (0.399-0.493) | 0.446 (0.399-0.493) | 0.446 (0.399-0.493) | 0.446 (0.399-0.493) | 0.446 (0.399-0.493) | 0.446 (0.399-0.493) |

without:X rows are scored against X only. ![F1 by kind](kinds.png)

![F1 by support size](n_curves.png)

## r7_fsdiff

| kind | n = 1 | n = 4 | n = 16 | n = 64 | n = 16: vs union (95% CI) | threshold chosen | scored area | pixel Dice | F1 at 0.75 |
|---|---|---|---|---|---|---|---|---|---|
| consensus_1 | 0.442 (0.406-0.474) | 0.462 (0.417-0.510) | 0.491 (0.430-0.531) | 0.497 (0.419-0.541) | - | 0.3 x10 | 12.6% | 0.255 | 0.441 |

## r7_dcama

| kind | n = 1 | n = 4 | n = 16 | n = 64 | n = 16: vs union (95% CI) | threshold chosen | scored area | pixel Dice | F1 at 0.75 |
|---|---|---|---|---|---|---|---|---|---|
| consensus_1 | 0.446 (0.410-0.481) | 0.479 (0.441-0.519) | 0.500 (0.460-0.551) | 0.517 (0.458-0.558) | - | 0.05 x7, 0.02 x3 | 30.1% | 0.176 | 0.419 |

## r7_memory

| kind | n = 1 | n = 4 | n = 16 | n = 64 | n = 16: vs union (95% CI) | threshold chosen | scored area | pixel Dice | F1 at 0.75 |
|---|---|---|---|---|---|---|---|---|---|
| consensus_1 | 0.423 (0.384-0.458) | 0.453 (0.401-0.495) | 0.476 (0.428-0.530) | 0.483 (0.430-0.531) | - | 0.1 x9, 0.3 x1 | 17.4% | 0.214 | 0.416 |

## r7e_fsdiff

| kind | n = 1 | n = 4 | n = 16 | n = 64 | n = 16: vs union (95% CI) | threshold chosen | scored area | pixel Dice | F1 at 0.75 |
|---|---|---|---|---|---|---|---|---|---|
| consensus_1 | 0.461 (0.419-0.499) | 0.489 (0.444-0.530) | 0.520 (0.472-0.566) | 0.521 (0.460-0.560) | - | 0.05 x9, 0.1 x1 | 26.8% | 0.192 | 0.424 |

## r7e_dcama

| kind | n = 1 | n = 4 | n = 16 | n = 64 | n = 16: vs union (95% CI) | threshold chosen | scored area | pixel Dice | F1 at 0.75 |
|---|---|---|---|---|---|---|---|---|---|
| consensus_1 | 0.460 (0.427-0.495) | 0.494 (0.452-0.537) | 0.503 (0.455-0.550) | 0.508 (0.443-0.552) | - | 0.02 x8, 0.05 x2 | 34.6% | 0.162 | 0.388 |

## r7e_memory

| kind | n = 1 | n = 4 | n = 16 | n = 64 | n = 16: vs union (95% CI) | threshold chosen | scored area | pixel Dice | F1 at 0.75 |
|---|---|---|---|---|---|---|---|---|---|
| consensus_1 | 0.456 (0.409-0.497) | 0.500 (0.456-0.546) | 0.528 (0.477-0.573) | 0.506 (0.471-0.572) | - | 0.02 x10 | 32.8% | 0.164 | 0.379 |

## Whose labels: own clinician, others, union with and without that clinician

Scored against each clinician X with the threshold chosen against X; mean over X. own = X's labels; others = another single clinician's labels (mean); without = union of the others (X's labels left out); union = all clinicians; majority = the consensus of a majority; mixed = each support labelled by one clinician. ![adaptation](adaptation.png)

## The setting chosen on ICU

Per head, the (kind, n, threshold) with the best F1 on the other patient groups, applied to the held-out group: the F1 to expect from choosing the support kind on ICU (without:X kinds excluded).

| head | scope | expected F1 (95% CI) | candidates | chosen in the folds | in-sample best | optimism | vs consensus_1 n16 | vs support-free |
|---|---|---|---|---|---|---|---|---|
| r7_fsdiff | any n | 0.497 (0.420-0.541) | 40 | consensus_1 n64 @0.4 x10 | consensus_1 n64 @0.4 (0.497) | +0.000 | +0.005 (-0.028 to +0.033) | r7_fsdiff_n0 +0.121 (+0.054 to +0.169); r7e_fsdiff_n0 +0.051 (-0.020 to +0.089); arm_a_supervised -0.021 (-0.104 to +0.048) |
| r7_fsdiff | n1 | 0.442 (0.406-0.474) | 10 | consensus_1 n1 @0.02 x10 | consensus_1 n1 @0.02 (0.442) | +0.000 | -0.050 (-0.080 to +0.000) | r7_fsdiff_n0 +0.066 (+0.030 to +0.103); r7e_fsdiff_n0 -0.004 (-0.042 to +0.028); arm_a_supervised -0.076 (-0.135 to +0.005) |
| r7_fsdiff | n4 | 0.462 (0.417-0.510) | 10 | consensus_1 n4 @0.2 x9, consensus_1 n4 @0.05 x1 | consensus_1 n4 @0.2 (0.471) | +0.009 | -0.029 (-0.042 to +0.009) | r7_fsdiff_n0 +0.086 (+0.055 to +0.136); r7e_fsdiff_n0 +0.017 (-0.022 to +0.057); arm_a_supervised -0.055 (-0.111 to +0.025) |
| r7_fsdiff | n16 | 0.491 (0.430-0.531) | 10 | consensus_1 n16 @0.3 x10 | consensus_1 n16 @0.3 (0.491) | +0.000 | +0.000 (+0.000 to +0.000) | r7_fsdiff_n0 +0.115 (+0.063 to +0.157); r7e_fsdiff_n0 +0.045 (-0.012 to +0.078); arm_a_supervised -0.026 (-0.099 to +0.046) |
| r7_fsdiff | n64 | 0.497 (0.419-0.541) | 10 | consensus_1 n64 @0.4 x10 | consensus_1 n64 @0.4 (0.497) | +0.000 | +0.005 (-0.031 to +0.035) | r7_fsdiff_n0 +0.121 (+0.053 to +0.169); r7e_fsdiff_n0 +0.051 (-0.019 to +0.090); arm_a_supervised -0.021 (-0.101 to +0.048) |
| r7_dcama | any n | 0.507 (0.456-0.554) | 40 | consensus_1 n64 @0.02 x8, consensus_1 n16 @0.05 x2 | consensus_1 n64 @0.02 (0.517) | +0.010 | +0.007 (-0.032 to +0.032) | r7_fsdiff_n0 +0.131 (+0.078 to +0.192); r7e_fsdiff_n0 +0.061 (+0.012 to +0.109); arm_a_supervised -0.010 (-0.077 to +0.083) |
| r7_dcama | n1 | 0.446 (0.410-0.481) | 10 | consensus_1 n1 @0.02 x10 | consensus_1 n1 @0.02 (0.446) | +0.000 | -0.054 (-0.094 to -0.024) | r7_fsdiff_n0 +0.070 (+0.038 to +0.113); r7e_fsdiff_n0 -0.000 (-0.032 to +0.035); arm_a_supervised -0.072 (-0.128 to +0.009) |
| r7_dcama | n4 | 0.479 (0.441-0.519) | 10 | consensus_1 n4 @0.02 x10 | consensus_1 n4 @0.02 (0.479) | +0.000 | -0.020 (-0.052 to -0.000) | r7_fsdiff_n0 +0.103 (+0.070 to +0.146); r7e_fsdiff_n0 +0.033 (+0.002 to +0.064); arm_a_supervised -0.038 (-0.091 to +0.042) |
| r7_dcama | n16 | 0.500 (0.460-0.551) | 10 | consensus_1 n16 @0.05 x7, consensus_1 n16 @0.02 x3 | consensus_1 n16 @0.05 (0.512) | +0.012 | +0.000 (+0.000 to +0.000) | r7_fsdiff_n0 +0.124 (+0.087 to +0.182); r7e_fsdiff_n0 +0.054 (+0.022 to +0.097); arm_a_supervised -0.018 (-0.065 to +0.070) |
| r7_dcama | n64 | 0.517 (0.458-0.558) | 10 | consensus_1 n64 @0.02 x10 | consensus_1 n64 @0.02 (0.517) | +0.000 | +0.017 (-0.038 to +0.032) | r7_fsdiff_n0 +0.141 (+0.077 to +0.192); r7e_fsdiff_n0 +0.071 (+0.010 to +0.110); arm_a_supervised -0.001 (-0.078 to +0.083) |
| r7_memory | any n | 0.477 (0.426-0.529) | 40 | consensus_1 n64 @0.1 x8, consensus_1 n16 @0.1 x1, consensus_1 n64 @0.2 x1 | consensus_1 n64 @0.1 (0.496) | +0.019 | +0.001 (-0.026 to +0.032) | r7_fsdiff_n0 +0.101 (+0.062 to +0.155); r7e_fsdiff_n0 +0.031 (-0.002 to +0.072); arm_a_supervised -0.041 (-0.098 to +0.046) |
| r7_memory | n1 | 0.423 (0.384-0.458) | 10 | consensus_1 n1 @0.05 x10 | consensus_1 n1 @0.05 (0.423) | +0.000 | -0.052 (-0.097 to -0.017) | r7_fsdiff_n0 +0.047 (+0.018 to +0.088); r7e_fsdiff_n0 -0.023 (-0.053 to +0.011); arm_a_supervised -0.094 (-0.151 to -0.012) |
| r7_memory | n4 | 0.453 (0.401-0.495) | 10 | consensus_1 n4 @0.1 x10 | consensus_1 n4 @0.1 (0.453) | +0.000 | -0.023 (-0.063 to -0.003) | r7_fsdiff_n0 +0.077 (+0.034 to +0.117); r7e_fsdiff_n0 +0.007 (-0.031 to +0.034); arm_a_supervised -0.065 (-0.124 to +0.011) |
| r7_memory | n16 | 0.476 (0.428-0.530) | 10 | consensus_1 n16 @0.1 x9, consensus_1 n16 @0.3 x1 | consensus_1 n16 @0.1 (0.492) | +0.017 | +0.000 (+0.000 to +0.000) | r7_fsdiff_n0 +0.099 (+0.065 to +0.151); r7e_fsdiff_n0 +0.030 (+0.002 to +0.071); arm_a_supervised -0.042 (-0.097 to +0.041) |
| r7_memory | n64 | 0.483 (0.430-0.531) | 10 | consensus_1 n64 @0.1 x9, consensus_1 n64 @0.2 x1 | consensus_1 n64 @0.1 (0.496) | +0.012 | +0.008 (-0.029 to +0.034) | r7_fsdiff_n0 +0.107 (+0.063 to +0.156); r7e_fsdiff_n0 +0.037 (-0.003 to +0.074); arm_a_supervised -0.034 (-0.097 to +0.046) |
| r7e_fsdiff | any n | 0.520 (0.465-0.566) | 40 | consensus_1 n16 @0.05 x9, consensus_1 n16 @0.1 x1 | consensus_1 n16 @0.05 (0.525) | +0.004 | +0.000 (-0.024 to +0.017) | r7_fsdiff_n0 +0.144 (+0.093 to +0.190); r7e_fsdiff_n0 +0.074 (+0.025 to +0.111); arm_a_supervised +0.003 (-0.060 to +0.072) |
| r7e_fsdiff | n1 | 0.461 (0.419-0.499) | 10 | consensus_1 n1 @0.02 x10 | consensus_1 n1 @0.02 (0.461) | +0.000 | -0.060 (-0.091 to -0.029) | r7_fsdiff_n0 +0.085 (+0.049 to +0.128); r7e_fsdiff_n0 +0.015 (-0.017 to +0.046); arm_a_supervised -0.057 (-0.113 to +0.021) |
| r7e_fsdiff | n4 | 0.489 (0.444-0.530) | 10 | consensus_1 n4 @0.05 x9, consensus_1 n4 @0.02 x1 | consensus_1 n4 @0.05 (0.494) | +0.005 | -0.032 (-0.059 to -0.008) | r7_fsdiff_n0 +0.113 (+0.073 to +0.160); r7e_fsdiff_n0 +0.043 (+0.004 to +0.077); arm_a_supervised -0.029 (-0.082 to +0.045) |
| r7e_fsdiff | n16 | 0.520 (0.472-0.566) | 10 | consensus_1 n16 @0.05 x9, consensus_1 n16 @0.1 x1 | consensus_1 n16 @0.05 (0.525) | +0.004 | +0.000 (+0.000 to +0.000) | r7_fsdiff_n0 +0.144 (+0.102 to +0.192); r7e_fsdiff_n0 +0.074 (+0.034 to +0.114); arm_a_supervised +0.003 (-0.050 to +0.075) |
| r7e_fsdiff | n64 | 0.521 (0.460-0.560) | 10 | consensus_1 n64 @0.1 x10 | consensus_1 n64 @0.1 (0.521) | +0.000 | +0.001 (-0.038 to +0.020) | r7_fsdiff_n0 +0.145 (+0.088 to +0.191); r7e_fsdiff_n0 +0.075 (+0.019 to +0.113); arm_a_supervised +0.003 (-0.063 to +0.073) |
| r7e_dcama | any n | 0.503 (0.445-0.552) | 40 | consensus_1 n64 @0.02 x9, consensus_1 n16 @0.05 x1 | consensus_1 n64 @0.02 (0.513) | +0.010 | +0.001 (-0.034 to +0.027) | r7_fsdiff_n0 +0.127 (+0.077 to +0.177); r7e_fsdiff_n0 +0.058 (+0.009 to +0.093); arm_a_supervised -0.014 (-0.083 to +0.062) |
| r7e_dcama | n1 | 0.460 (0.427-0.495) | 10 | consensus_1 n1 @0.02 x10 | consensus_1 n1 @0.02 (0.460) | +0.000 | -0.043 (-0.072 to -0.004) | r7_fsdiff_n0 +0.084 (+0.057 to +0.129); r7e_fsdiff_n0 +0.014 (-0.014 to +0.047); arm_a_supervised -0.057 (-0.110 to +0.025) |
| r7e_dcama | n4 | 0.494 (0.452-0.537) | 10 | consensus_1 n4 @0.02 x10 | consensus_1 n4 @0.02 (0.494) | +0.000 | -0.009 (-0.036 to +0.023) | r7_fsdiff_n0 +0.118 (+0.084 to +0.161); r7e_fsdiff_n0 +0.048 (+0.018 to +0.079); arm_a_supervised -0.024 (-0.077 to +0.054) |
| r7e_dcama | n16 | 0.503 (0.455-0.550) | 10 | consensus_1 n16 @0.02 x8, consensus_1 n16 @0.05 x2 | consensus_1 n16 @0.02 (0.510) | +0.007 | +0.000 (+0.000 to +0.000) | r7_fsdiff_n0 +0.127 (+0.084 to +0.173); r7e_fsdiff_n0 +0.057 (+0.020 to +0.093); arm_a_supervised -0.015 (-0.077 to +0.065) |
| r7e_dcama | n64 | 0.508 (0.443-0.552) | 10 | consensus_1 n64 @0.02 x9, consensus_1 n64 @0.05 x1 | consensus_1 n64 @0.02 (0.513) | +0.006 | +0.005 (-0.039 to +0.029) | r7_fsdiff_n0 +0.131 (+0.076 to +0.180); r7e_fsdiff_n0 +0.062 (+0.009 to +0.098); arm_a_supervised -0.010 (-0.079 to +0.064) |
| r7e_memory | any n | 0.516 (0.467-0.571) | 40 | consensus_1 n16 @0.02 x8, consensus_1 n64 @0.02 x1, consensus_1 n64 @0.05 x1 | consensus_1 n16 @0.02 (0.528) | +0.012 | -0.012 (-0.025 to +0.024) | r7_fsdiff_n0 +0.140 (+0.095 to +0.199); r7e_fsdiff_n0 +0.070 (+0.035 to +0.112); arm_a_supervised -0.001 (-0.058 to +0.084) |
| r7e_memory | n1 | 0.456 (0.409-0.497) | 10 | consensus_1 n1 @0.02 x10 | consensus_1 n1 @0.02 (0.456) | +0.000 | -0.071 (-0.103 to -0.033) | r7_fsdiff_n0 +0.080 (+0.044 to +0.124); r7e_fsdiff_n0 +0.010 (-0.023 to +0.042); arm_a_supervised -0.061 (-0.122 to +0.020) |
| r7e_memory | n4 | 0.500 (0.456-0.546) | 10 | consensus_1 n4 @0.02 x10 | consensus_1 n4 @0.02 (0.500) | +0.000 | -0.028 (-0.048 to +0.000) | r7_fsdiff_n0 +0.124 (+0.089 to +0.172); r7e_fsdiff_n0 +0.054 (+0.022 to +0.085); arm_a_supervised -0.018 (-0.073 to +0.061) |
| r7e_memory | n16 | 0.528 (0.477-0.573) | 10 | consensus_1 n16 @0.02 x10 | consensus_1 n16 @0.02 (0.528) | +0.000 | +0.000 (+0.000 to +0.000) | r7_fsdiff_n0 +0.152 (+0.105 to +0.202); r7e_fsdiff_n0 +0.082 (+0.042 to +0.117); arm_a_supervised +0.010 (-0.051 to +0.087) |
| r7e_memory | n64 | 0.506 (0.471-0.572) | 10 | consensus_1 n64 @0.02 x6, consensus_1 n64 @0.05 x4 | consensus_1 n64 @0.02 (0.526) | +0.020 | -0.021 (-0.028 to +0.024) | r7_fsdiff_n0 +0.130 (+0.098 to +0.200); r7e_fsdiff_n0 +0.060 (+0.038 to +0.113); arm_a_supervised -0.011 (-0.058 to +0.085) |

## Paired head comparisons

### r7_fsdiff - r7e_fsdiff

| kind | r7_fsdiff | r7e_fsdiff | difference (95% CI) |
|---|---|---|---|
| consensus_1 (n = 16) | 0.491 | 0.520 | -0.029 (-0.083 to -0.002) |
| chosen setting (any n) | 0.497 | 0.520 | -0.023 (-0.089 to +0.022) |
| chosen setting (n1) | 0.442 | 0.461 | -0.019 (-0.041 to +0.000) |
| chosen setting (n4) | 0.462 | 0.489 | -0.026 (-0.058 to +0.015) |
| chosen setting (n16) | 0.491 | 0.520 | -0.029 (-0.083 to -0.002) |
| chosen setting (n64) | 0.497 | 0.521 | -0.024 (-0.086 to +0.028) |

### r7_dcama - r7e_dcama

| kind | r7_dcama | r7e_dcama | difference (95% CI) |
|---|---|---|---|
| consensus_1 (n = 16) | 0.500 | 0.503 | -0.003 (-0.033 to +0.040) |
| chosen setting (any n) | 0.507 | 0.503 | +0.003 (-0.044 to +0.060) |
| chosen setting (n1) | 0.446 | 0.460 | -0.014 (-0.035 to +0.001) |
| chosen setting (n4) | 0.479 | 0.494 | -0.014 (-0.037 to +0.008) |
| chosen setting (n16) | 0.500 | 0.503 | -0.003 (-0.033 to +0.040) |
| chosen setting (n64) | 0.517 | 0.508 | +0.009 (-0.043 to +0.061) |

### r7_memory - r7e_memory

| kind | r7_memory | r7e_memory | difference (95% CI) |
|---|---|---|---|
| consensus_1 (n = 16) | 0.476 | 0.528 | -0.052 (-0.087 to -0.011) |
| chosen setting (any n) | 0.477 | 0.516 | -0.039 (-0.079 to +0.004) |
| chosen setting (n1) | 0.423 | 0.456 | -0.033 (-0.057 to -0.006) |
| chosen setting (n4) | 0.453 | 0.500 | -0.047 (-0.085 to -0.023) |
| chosen setting (n16) | 0.476 | 0.528 | -0.052 (-0.087 to -0.011) |
| chosen setting (n64) | 0.483 | 0.506 | -0.023 (-0.085 to +0.007) |

![F1 against scored area](area_f1.png)
