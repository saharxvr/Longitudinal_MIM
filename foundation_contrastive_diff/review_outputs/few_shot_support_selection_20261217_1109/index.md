# ICU support selection by direction of change (pre-declared 2026-12-17)

**Primary** (r7_fsdiff, region F1 at threshold 0.1, difference vs random supports with a Bonferroni-adjusted 99.17% interval over 6 comparisons; a rule helps at an n if the interval is above 0):

| rule | n1 | n4 | n16 |
|---|---|---|---|
| direction:n0 | +0.054 (+0.017 to +0.096) **helps** | +0.021 (-0.009 to +0.051) | +0.006 (-0.017 to +0.029) |
| direction:cls | +0.025 (-0.010 to +0.061) | +0.013 (-0.010 to +0.033) | -0.005 (-0.019 to +0.011) |

Setting: queries = all 100 ICU pairs (77 patients); support labels = union of the 5 clinicians; candidates = pairs of the other patient groups (10 groups); per query, n and draw one support set (10 draws), every draw ranking within the same random 80% of the candidates for every strategy. Region F1 (components > 250 px, one-to-many, region counts pooled over the pairs, mean of the clinicians) at each predictor's fixed threshold from synthetic validation (r7_fsdiff 0.1, r7_fsdiff_n0 0.05, r7_dcama 0.2, r7_memory 0.1, arm_a_supervised 0.4); 95% CIs resample patients (2000). Direction estimate (r7_fsdiff_n0): Spearman +0.50 with the queries' own appearing share, mean absolute error 0.29 (own share mean 0.57, estimate mean 0.58).

Heads: r7_fsdiff = run_few_shot_6_9_12_run7_wide_empty:fsdiff (epoch 14); r7_dcama = run_few_shot_6_9_12_run7_wide_empty:dcama (epoch 14); r7_memory = run_few_shot_6_9_12_run7_wide_empty:memory (epoch 14)

## Strategies and what they chose

Direction gap = |appearing share of the chosen set - the query's own|; label match = signed soft Dice of the supports' labels with the query's (37 x 37 grid); area = marked share of the supports' labels.

| strategy | how | gap n1 | gap n4 | gap n16 | match n1 | match n4 | match n16 | area n1 | area n4 | area n16 |
|---|---|---|---|---|---|---|---|---|---|---|
| random | n candidates at random | 0.419 | 0.346 | 0.322 | 0.182 | 0.180 | 0.183 | 15.4% | 15.6% | 15.6% |
| direction:n0 | label share closest to the share estimated from the support-free FSDiff map | 0.296 | 0.295 | 0.293 | 0.232 | 0.227 | 0.222 | 16.1% | 15.5% | 16.0% |
| direction:cls | nearest frozen RAD-DINO CLS difference (current - prior) | 0.276 | 0.267 | 0.275 | 0.208 | 0.211 | 0.206 | 15.4% | 16.2% | 15.9% |
| matched:true | label share closest to the query's own (uses the answer; control) | 0.008 | 0.008 | 0.019 | 0.254 | 0.264 | 0.270 | 15.4% | 15.7% | 15.9% |
| mismatched:true | label share farthest from the query's own (control) | 0.827 | 0.825 | 0.770 | 0.068 | 0.062 | 0.075 | 14.0% | 14.0% | 16.3% |

## r7_fsdiff: F1 at the fixed threshold 0.1 (difference vs random, 95% CI)

| strategy | n1 | n4 | n16 |
|---|---|---|---|
| random | 0.433 (0.396-0.468) | 0.465 (0.431-0.497) | 0.479 (0.442-0.516) |
| direction:n0 | 0.486 (0.444-0.529); +0.054 (+0.025 to +0.084) | 0.486 (0.446-0.525); +0.021 (-0.002 to +0.043) | 0.485 (0.449-0.522); +0.006 (-0.010 to +0.022) |
| direction:cls | 0.458 (0.413-0.501); +0.025 (-0.001 to +0.050) | 0.477 (0.438-0.515); +0.013 (-0.004 to +0.028) | 0.474 (0.436-0.513); -0.005 (-0.016 to +0.006) |
| matched:true | 0.494 (0.455-0.532); +0.062 (+0.031 to +0.091) | 0.512 (0.474-0.548); +0.047 (+0.022 to +0.074) | 0.495 (0.460-0.530); +0.016 (-0.006 to +0.037) |
| mismatched:true | 0.313 (0.270-0.358); -0.120 (-0.148 to -0.093) | 0.302 (0.260-0.351); -0.162 (-0.196 to -0.129) | 0.417 (0.378-0.455); -0.062 (-0.086 to -0.039) |

Pixel Dice / scored area:

| strategy | n1 | n4 | n16 |
|---|---|---|---|
| random | 0.191 / 15.3% | 0.219 / 17.5% | 0.226 / 19.3% |
| direction:n0 | 0.205 / 18.4% | 0.220 / 18.9% | 0.219 / 19.8% |
| direction:cls | 0.219 / 16.9% | 0.225 / 18.8% | 0.227 / 19.6% |
| matched:true | 0.230 / 16.4% | 0.239 / 18.2% | 0.240 / 19.4% |
| mismatched:true | 0.106 / 12.0% | 0.096 / 13.1% | 0.178 / 17.8% |

## r7_dcama: F1 at the fixed threshold 0.2 (difference vs random, 95% CI)

| strategy | n1 | n4 | n16 |
|---|---|---|---|
| random | 0.392 (0.355-0.430) | 0.444 (0.406-0.485) | 0.475 (0.431-0.521) |
| direction:n0 | 0.461 (0.404-0.515); +0.069 (+0.025 to +0.113) | 0.485 (0.433-0.535); +0.040 (+0.005 to +0.073) | 0.487 (0.437-0.537); +0.012 (-0.025 to +0.047) |
| direction:cls | 0.462 (0.412-0.511); +0.070 (+0.033 to +0.103) | 0.488 (0.448-0.532); +0.043 (+0.018 to +0.069) | 0.495 (0.452-0.540); +0.020 (-0.001 to +0.040) |
| matched:true | 0.500 (0.455-0.545); +0.107 (+0.067 to +0.148) | 0.548 (0.503-0.597); +0.103 (+0.073 to +0.134) | 0.569 (0.528-0.615); +0.094 (+0.062 to +0.124) |
| mismatched:true | 0.245 (0.201-0.294); -0.148 (-0.179 to -0.116) | 0.255 (0.209-0.305); -0.190 (-0.231 to -0.153) | 0.296 (0.247-0.345); -0.180 (-0.223 to -0.139) |

Pixel Dice / scored area:

| strategy | n1 | n4 | n16 |
|---|---|---|---|
| random | 0.156 / 14.2% | 0.194 / 16.1% | 0.210 / 17.3% |
| direction:n0 | 0.183 / 17.6% | 0.193 / 18.5% | 0.197 / 19.6% |
| direction:cls | 0.196 / 16.5% | 0.219 / 17.4% | 0.221 / 17.8% |
| matched:true | 0.220 / 15.2% | 0.229 / 17.7% | 0.232 / 18.7% |
| mismatched:true | 0.069 / 10.6% | 0.085 / 11.2% | 0.110 / 14.7% |

## r7_memory: F1 at the fixed threshold 0.1 (difference vs random, 95% CI)

| strategy | n1 | n4 | n16 |
|---|---|---|---|
| random | 0.412 (0.374-0.449) | 0.455 (0.416-0.495) | 0.481 (0.438-0.523) |
| direction:n0 | 0.467 (0.418-0.512); +0.056 (+0.017 to +0.094) | 0.472 (0.423-0.515); +0.016 (-0.012 to +0.047) | 0.485 (0.439-0.526); +0.004 (-0.026 to +0.035) |
| direction:cls | 0.450 (0.403-0.498); +0.039 (+0.009 to +0.070) | 0.479 (0.434-0.522); +0.023 (+0.003 to +0.044) | 0.497 (0.449-0.542); +0.016 (-0.002 to +0.033) |
| matched:true | 0.481 (0.434-0.530); +0.070 (+0.029 to +0.111) | 0.516 (0.471-0.561); +0.060 (+0.033 to +0.087) | 0.535 (0.492-0.582); +0.054 (+0.025 to +0.084) |
| mismatched:true | 0.288 (0.243-0.337); -0.123 (-0.153 to -0.093) | 0.284 (0.240-0.332); -0.171 (-0.208 to -0.137) | 0.343 (0.295-0.391); -0.138 (-0.177 to -0.100) |

Pixel Dice / scored area:

| strategy | n1 | n4 | n16 |
|---|---|---|---|
| random | 0.165 / 17.0% | 0.198 / 17.5% | 0.213 / 18.3% |
| direction:n0 | 0.174 / 21.5% | 0.190 / 20.3% | 0.198 / 20.3% |
| direction:cls | 0.198 / 18.6% | 0.213 / 18.9% | 0.218 / 18.8% |
| matched:true | 0.203 / 18.5% | 0.227 / 18.7% | 0.235 / 18.9% |
| mismatched:true | 0.094 / 13.2% | 0.083 / 12.6% | 0.127 / 15.5% |

Without supports (fixed thresholds): arm_a_supervised 0.497 (0.426-0.560) (area 14.9%), r7_fsdiff_n0 0.369 (0.324-0.414) (area 4.9%)

![F1 by strategy](selection.png)
