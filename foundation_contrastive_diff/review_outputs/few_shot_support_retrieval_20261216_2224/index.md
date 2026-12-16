# ICU support-retrieval study: which pairs become the supports

Setting: queries = all 100 ICU pairs (77 patients). Support labels: union of the 5 clinicians (>= 1 of 5, + and - kept apart) for every strategy. Candidates: pairs of the other patient groups (10 groups), the rule of the random supports. Random: 5 draws per n; the other strategies: one support set per query and n. Scoring: |score| > t on the grid 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.75, 0.9, components > 250 px, one-to-many region F1 per clinician, mean of the clinicians; the threshold chosen by cross-validation over the patient groups (chosen on the other groups, applied to the held-out group, pooled); 95% CIs resample patients (1000); differences are paired with random supports (same head, same n). upper_bound uses the query's own labels and is not a result.

Heads: r7_fsdiff = run_few_shot_6_9_12_run7_wide_empty:fsdiff (epoch 14); r7_dcama = run_few_shot_6_9_12_run7_wide_empty:dcama (epoch 14); r7_memory = run_few_shot_6_9_12_run7_wide_empty:memory (epoch 14)

## Strategies

| strategy | how the n support pairs are chosen |
|---|---|
| random | n pairs drawn at random (5 draws; the support-kind study's union supports) |
| nearest:change | highest cosine of the frozen CLS difference (current - prior) |
| nearest:image | highest cosine of the current image's frozen CLS |
| nearest:combined | change + image + patch-difference 'where' map, standardized per query |
| guided | labels closest to the head's own support-free map |
| farthest:combined | lowest combined similarity (control) |
| upper_bound | labels closest to the query's own labels (uses the answer; analysis only) |

## Label match of the chosen supports

Mean signed soft Dice between the query's labels and each chosen support's labels (+ / - fractions on a 37 x 37 grid; independent of the head).

| strategy | n1 | n4 | n16 | n64 |
|---|---|---|---|---|
| random | 0.176 | 0.183 | 0.178 | 0.182 |
| nearest:change | 0.200 | 0.210 | 0.211 | 0.191 |
| nearest:image | 0.260 | 0.219 | 0.199 | 0.188 |
| nearest:combined | 0.234 | 0.226 | 0.211 | 0.191 |
| guided (r7_fsdiff) | 0.232 | 0.242 | 0.246 | 0.205 |
| guided (r7_dcama) | 0.225 | 0.240 | 0.237 | 0.201 |
| guided (r7_memory) | 0.250 | 0.255 | 0.252 | 0.202 |
| farthest:combined | 0.118 | 0.149 | 0.152 | 0.172 |
| upper_bound | 0.568 | 0.506 | 0.412 | 0.241 |

## r7_fsdiff: F1 by strategy and n (difference vs random supports, 95% CI)

| strategy | n1 | n4 | n16 | n64 |
|---|---|---|---|---|
| random | 0.442 (0.406-0.474) | 0.462 (0.418-0.509) | 0.490 (0.428-0.530) | 0.497 (0.420-0.542) |
| nearest:change | 0.472 (0.403-0.517); +0.030 (-0.027 to +0.070) | 0.491 (0.421-0.529); +0.030 (-0.030 to +0.058) | 0.473 (0.416-0.536); -0.018 (-0.043 to +0.040) | 0.490 (0.419-0.543); -0.008 (-0.034 to +0.035) |
| nearest:image | 0.476 (0.420-0.522); +0.034 (-0.006 to +0.065) | 0.451 (0.410-0.506); -0.010 (-0.047 to +0.035) | 0.472 (0.428-0.542); -0.019 (-0.035 to +0.043) | 0.503 (0.428-0.545); +0.006 (-0.035 to +0.040) |
| nearest:combined | 0.427 (0.385-0.485); -0.015 (-0.050 to +0.042) | 0.492 (0.424-0.533); +0.031 (-0.022 to +0.056) | 0.462 (0.424-0.534); -0.028 (-0.045 to +0.043) | 0.492 (0.428-0.542); -0.005 (-0.032 to +0.041) |
| guided | 0.444 (0.386-0.490); +0.002 (-0.046 to +0.044) | 0.481 (0.428-0.516); +0.019 (-0.035 to +0.046) | 0.485 (0.435-0.526); -0.005 (-0.043 to +0.048) | 0.502 (0.418-0.549); +0.005 (-0.034 to +0.048) |
| farthest:combined | 0.444 (0.392-0.477); +0.002 (-0.040 to +0.037) | 0.444 (0.387-0.496); -0.017 (-0.075 to +0.023) | 0.439 (0.399-0.516); -0.052 (-0.069 to +0.024) | 0.500 (0.426-0.538); +0.003 (-0.035 to +0.043) |
| upper_bound | 0.538 (0.458-0.575); +0.096 (+0.031 to +0.128) | 0.528 (0.474-0.587); +0.067 (+0.017 to +0.115) | 0.512 (0.448-0.568); +0.021 (-0.017 to +0.077) | 0.513 (0.438-0.555); +0.016 (-0.027 to +0.064) |

At n16: pixel Dice / scored area / thresholds chosen in the folds

| strategy | Dice | area | thresholds |
|---|---|---|---|
| random | 0.255 | 12.6% | 0.3 x10 |
| nearest:change | 0.261 | 11.2% | 0.2 x1, 0.4 x7, 0.5 x2 |
| nearest:image | 0.246 | 13.4% | 0.02 x1, 0.3 x1, 0.4 x6, 0.5 x2 |
| nearest:combined | 0.243 | 14.2% | 0.05 x2, 0.2 x1, 0.3 x4, 0.5 x3 |
| guided | 0.217 | 20.4% | 0.02 x1, 0.1 x9 |
| farthest:combined | 0.209 | 18.7% | 0.02 x3, 0.2 x6, 0.5 x1 |
| upper_bound | 0.288 | 9.9% | 0.5 x4, 0.6 x6 |

## r7_dcama: F1 by strategy and n (difference vs random supports, 95% CI)

| strategy | n1 | n4 | n16 | n64 |
|---|---|---|---|---|
| random | 0.447 (0.413-0.482) | 0.479 (0.441-0.519) | 0.499 (0.460-0.550) | 0.517 (0.459-0.559) |
| nearest:change | 0.500 (0.450-0.554); +0.053 (+0.004 to +0.104) | 0.505 (0.448-0.556); +0.026 (-0.023 to +0.073) | 0.522 (0.480-0.578); +0.023 (-0.011 to +0.058) | 0.515 (0.461-0.568); -0.003 (-0.037 to +0.052) |
| nearest:image | 0.449 (0.401-0.524); +0.002 (-0.031 to +0.060) | 0.469 (0.417-0.534); -0.010 (-0.044 to +0.035) | 0.498 (0.437-0.553); -0.001 (-0.057 to +0.025) | 0.525 (0.452-0.568); +0.008 (-0.040 to +0.046) |
| nearest:combined | 0.485 (0.436-0.529); +0.038 (-0.007 to +0.079) | 0.520 (0.474-0.567); +0.040 (+0.012 to +0.068) | 0.531 (0.464-0.576); +0.032 (-0.022 to +0.055) | 0.508 (0.452-0.562); -0.009 (-0.042 to +0.041) |
| guided | 0.464 (0.408-0.524); +0.017 (-0.033 to +0.068) | 0.499 (0.443-0.551); +0.020 (-0.027 to +0.063) | 0.547 (0.486-0.596); +0.048 (-0.008 to +0.081) | 0.538 (0.468-0.581); +0.021 (-0.027 to +0.070) |
| farthest:combined | 0.400 (0.346-0.440); -0.047 (-0.100 to -0.005) | 0.480 (0.417-0.527); +0.000 (-0.061 to +0.036) | 0.489 (0.433-0.529); -0.010 (-0.063 to +0.017) | 0.515 (0.456-0.553); -0.002 (-0.041 to +0.035) |
| upper_bound | 0.563 (0.495-0.627); +0.116 (+0.062 to +0.169) | 0.633 (0.552-0.679); +0.154 (+0.080 to +0.193) | 0.611 (0.557-0.672); +0.112 (+0.054 to +0.166) | 0.522 (0.484-0.588); +0.004 (-0.017 to +0.076) |

At n16: pixel Dice / scored area / thresholds chosen in the folds

| strategy | Dice | area | thresholds |
|---|---|---|---|
| random | 0.176 | 30.1% | 0.02 x3, 0.05 x7 |
| nearest:change | 0.181 | 31.5% | 0.02 x3, 0.05 x7 |
| nearest:image | 0.160 | 35.5% | 0.02 x9, 0.05 x1 |
| nearest:combined | 0.192 | 28.2% | 0.05 x10 |
| guided | 0.160 | 33.8% | 0.02 x10 |
| farthest:combined | 0.156 | 33.6% | 0.02 x10 |
| upper_bound | 0.192 | 36.1% | 0.02 x6, 0.05 x4 |

## r7_memory: F1 by strategy and n (difference vs random supports, 95% CI)

| strategy | n1 | n4 | n16 | n64 |
|---|---|---|---|---|
| random | 0.424 (0.387-0.459) | 0.453 (0.403-0.494) | 0.477 (0.430-0.532) | 0.478 (0.428-0.530) |
| nearest:change | 0.454 (0.399-0.514); +0.030 (-0.015 to +0.079) | 0.463 (0.402-0.528); +0.010 (-0.028 to +0.071) | 0.475 (0.422-0.537); -0.001 (-0.043 to +0.039) | 0.473 (0.408-0.536); -0.005 (-0.048 to +0.036) |
| nearest:image | 0.431 (0.371-0.490); +0.007 (-0.043 to +0.052) | 0.473 (0.406-0.520); +0.020 (-0.037 to +0.061) | 0.461 (0.416-0.537); -0.015 (-0.040 to +0.035) | 0.485 (0.431-0.539); +0.007 (-0.031 to +0.037) |
| nearest:combined | 0.434 (0.382-0.489); +0.010 (-0.039 to +0.060) | 0.464 (0.402-0.522); +0.011 (-0.034 to +0.067) | 0.501 (0.430-0.552); +0.025 (-0.033 to +0.047) | 0.479 (0.427-0.540); +0.001 (-0.031 to +0.038) |
| guided | 0.427 (0.363-0.468); +0.003 (-0.053 to +0.039) | 0.489 (0.426-0.539); +0.036 (-0.008 to +0.075) | 0.516 (0.452-0.565); +0.039 (-0.017 to +0.076) | 0.486 (0.427-0.539); +0.008 (-0.038 to +0.048) |
| farthest:combined | 0.380 (0.329-0.431); -0.044 (-0.091 to +0.007) | 0.438 (0.397-0.501); -0.015 (-0.038 to +0.044) | 0.455 (0.403-0.514); -0.022 (-0.066 to +0.019) | 0.475 (0.413-0.527); -0.003 (-0.048 to +0.028) |
| upper_bound | 0.512 (0.444-0.571); +0.088 (+0.036 to +0.134) | 0.550 (0.479-0.607); +0.097 (+0.045 to +0.145) | 0.515 (0.470-0.578); +0.038 (-0.007 to +0.098) | 0.497 (0.441-0.555); +0.019 (-0.021 to +0.059) |

At n16: pixel Dice / scored area / thresholds chosen in the folds

| strategy | Dice | area | thresholds |
|---|---|---|---|
| random | 0.214 | 17.4% | 0.1 x9, 0.3 x1 |
| nearest:change | 0.225 | 16.7% | 0.1 x5, 0.2 x5 |
| nearest:image | 0.227 | 15.5% | 0.1 x4, 0.2 x2, 0.3 x4 |
| nearest:combined | 0.222 | 18.7% | 0.1 x10 |
| guided | 0.196 | 23.8% | 0.05 x10 |
| farthest:combined | 0.193 | 17.2% | 0.05 x1, 0.1 x9 |
| upper_bound | 0.229 | 19.9% | 0.05 x6, 0.4 x4 |

Without supports: arm_a_supervised 0.521 (0.429-0.586), r7_fsdiff_n0 0.376 (0.329-0.412)

## Strategy and n chosen on ICU, cross-validated over the patient groups

Per head, the (strategy, n, threshold) with the best F1 on the other groups' pairs is applied to each group (controls and the upper bound are not candidates); 'best on all pairs' is the optimistic in-sample pick.

| head | cross-validated F1 (95% CI) | best on all pairs | optimism | chosen in the folds | vs |
|---|---|---|---|---|---|
| r7_fsdiff | 0.467 (0.412-0.538) | nearest:combined n64 @0.3 0.504 | +0.037 | guided n64 @0.4 x2, nearest:combined n64 @0.3 x4, nearest:combined n16 @0.3 x1, nearest:image n64 @0.4 x3 | random n16 -0.023 (-0.048 to +0.042); r7_fsdiff_n0 +0.091 (+0.047 to +0.169); arm_a_supervised -0.053 (-0.117 to +0.040) |
| r7_dcama | 0.547 (0.446-0.592) | guided n16 @0.02 0.547 | +0.000 | guided n16 @0.02 x10 | random n16 +0.048 (-0.041 to +0.080); r7_fsdiff_n0 +0.171 (+0.080 to +0.220); arm_a_supervised +0.026 (-0.081 to +0.095) |
| r7_memory | 0.516 (0.416-0.558) | guided n16 @0.05 0.516 | +0.000 | guided n16 @0.05 x10 | random n16 +0.039 (-0.050 to +0.075); r7_fsdiff_n0 +0.140 (+0.052 to +0.189); arm_a_supervised -0.005 (-0.103 to +0.053) |

![F1 by support selection](n_curves.png)
