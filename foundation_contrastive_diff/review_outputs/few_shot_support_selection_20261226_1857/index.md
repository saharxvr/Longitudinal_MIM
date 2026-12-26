# ICU support selection by direction of change (pre-declared 2026-12-17)

**Primary** (r7_fsdiff, region F1 at threshold 0.1, difference vs random supports with a Bonferroni-adjusted 99.17% interval over 6 comparisons; a rule helps at an n if the interval is above 0):

| rule | n1 | n4 | n16 |
|---|---|---|---|
| direction:n0 | +0.054 (+0.017 to +0.096) **helps** | +0.021 (-0.009 to +0.051) | +0.006 (-0.017 to +0.029) |
| direction:cls | +0.025 (-0.010 to +0.061) | +0.013 (-0.010 to +0.033) | -0.005 (-0.019 to +0.011) |

Setting: queries = all 100 ICU pairs (77 patients); support labels = union of the 5 clinicians; candidates = pairs of the other patient groups (10 groups); per query, n and draw one support set (10 draws), every draw ranking within the same random 80% of the candidates for every strategy. Region F1 (components > 250 px, one-to-many, region counts pooled over the pairs, mean of the clinicians) at each predictor's fixed threshold from synthetic validation (r7_fsdiff 0.1, r7_fsdiff_n0 0.05, arm_a_supervised 0.4); 95% CIs resample patients (2000). Direction estimate (r7_fsdiff_n0): Spearman +0.50 with the queries' own appearing share, mean absolute error 0.29 (own share mean 0.57, estimate mean 0.58).

Heads: r7_fsdiff = run_few_shot_6_9_12_run7_wide_empty:fsdiff (epoch 14)

## Strategies and what they chose

Direction gap = |appearing share of the chosen set - the query's own|; label match = signed soft Dice of the supports' labels with the query's (37 x 37 grid); area = marked share of the supports' labels.

| strategy | how | gap n1 | gap n4 | gap n16 | match n1 | match n4 | match n16 | area n1 | area n4 | area n16 |
|---|---|---|---|---|---|---|---|---|---|---|
| random | n candidates at random | 0.419 | 0.346 | 0.322 | 0.182 | 0.180 | 0.183 | 15.4% | 15.6% | 15.6% |
| direction:n0 | label share closest to the share estimated from the support-free FSDiff map | 0.296 | 0.295 | 0.293 | 0.232 | 0.227 | 0.222 | 16.1% | 15.5% | 16.0% |
| direction:cls | nearest frozen RAD-DINO CLS difference (current - prior) | 0.276 | 0.267 | 0.275 | 0.208 | 0.211 | 0.206 | 15.4% | 16.2% | 15.9% |
| matched:true | label share closest to the query's own (uses the answer; control) | 0.008 | 0.008 | 0.019 | 0.254 | 0.264 | 0.270 | 15.4% | 15.7% | 15.9% |
| mismatched:true | label share farthest from the query's own (control) | 0.827 | 0.825 | 0.770 | 0.068 | 0.062 | 0.075 | 14.0% | 14.0% | 16.3% |
| self:true | the query itself with its own label, + n - 1 of the random set (ceiling) | 0.000 | 0.265 | 0.303 | 1.000 | 0.384 | 0.233 | 15.6% | 15.4% | 15.5% |

## r7_fsdiff: F1 at the fixed threshold 0.1 (difference vs random, 95% CI)

| strategy | n1 | n4 | n16 |
|---|---|---|---|
| random | 0.433 (0.396-0.468) | 0.465 (0.431-0.497) | 0.479 (0.442-0.516) |
| direction:n0 | 0.486 (0.444-0.529); +0.054 (+0.025 to +0.084) | 0.486 (0.446-0.525); +0.021 (-0.002 to +0.043) | 0.485 (0.449-0.522); +0.006 (-0.010 to +0.022) |
| direction:cls | 0.458 (0.413-0.501); +0.025 (-0.001 to +0.050) | 0.477 (0.438-0.515); +0.013 (-0.004 to +0.028) | 0.474 (0.436-0.513); -0.005 (-0.016 to +0.006) |
| matched:true | 0.494 (0.455-0.532); +0.062 (+0.031 to +0.091) | 0.512 (0.474-0.548); +0.047 (+0.022 to +0.074) | 0.495 (0.460-0.530); +0.016 (-0.006 to +0.037) |
| mismatched:true | 0.313 (0.270-0.358); -0.120 (-0.148 to -0.093) | 0.302 (0.260-0.351); -0.162 (-0.196 to -0.129) | 0.417 (0.378-0.455); -0.062 (-0.086 to -0.039) |
| self:true | 0.623 (0.579-0.668); +0.191 (+0.158 to +0.224) | 0.526 (0.489-0.565); +0.061 (+0.045 to +0.076) | 0.495 (0.460-0.531); +0.017 (+0.009 to +0.025) |

Pixel Dice / scored area:

| strategy | n1 | n4 | n16 |
|---|---|---|---|
| random | 0.191 / 15.3% | 0.219 / 17.5% | 0.226 / 19.3% |
| direction:n0 | 0.205 / 18.4% | 0.220 / 18.9% | 0.219 / 19.8% |
| direction:cls | 0.219 / 16.9% | 0.225 / 18.8% | 0.227 / 19.6% |
| matched:true | 0.230 / 16.4% | 0.239 / 18.2% | 0.240 / 19.4% |
| mismatched:true | 0.106 / 12.0% | 0.096 / 13.1% | 0.178 / 17.8% |
| self:true | 0.325 / 17.7% | 0.271 / 17.6% | 0.244 / 18.9% |

## r7_fsdiff: at the same marked area as random supports (secondary)

Each strategy's pooled F1 and pixel Dice read off its curve over the thresholds (0.02, 0.035, 0.05, 0.075, 0.1, 0.125, 0.15, 0.175, 0.2, 0.25, 0.3, 0.4, 0.5, 0.75; linear in the mean scored area between neighbours) at the area random supports mark at 0.1; difference vs random with a 95% patient-bootstrap interval; '-' = that area is outside the strategy's scored range. Cell: F1 (difference) / Dice (difference) at threshold t.

| strategy | n1 (area 15.3%) | n4 (area 17.5%) | n16 (area 19.3%) |
|---|---|---|---|
| random | 0.433 / 0.191 at t 0.100 | 0.465 / 0.219 at t 0.100 | 0.479 / 0.226 at t 0.100 |
| direction:n0 | 0.465 (+0.033 (+0.004 to +0.063)) / 0.217 (+0.026 (+0.006 to +0.044)) at t 0.174 | 0.482 (+0.017 (-0.005 to +0.039)) / 0.225 (+0.006 (-0.003 to +0.014)) at t 0.126 | 0.482 (+0.003 (-0.014 to +0.019)) / 0.221 (-0.004 (-0.012 to +0.003)) at t 0.109 |
| direction:cls | 0.444 (+0.011 (-0.012 to +0.039)) / 0.227 (+0.035 (+0.012 to +0.058)) at t 0.135 | 0.477 (+0.013 (-0.003 to +0.028)) / 0.230 (+0.011 (+0.002 to +0.018)) at t 0.123 | 0.474 (-0.004 (-0.016 to +0.007)) / 0.228 (+0.002 (-0.003 to +0.007)) at t 0.105 |
| matched:true | 0.497 (+0.064 (+0.032 to +0.094)) / 0.234 (+0.043 (+0.026 to +0.060)) at t 0.123 | 0.512 (+0.047 (+0.021 to +0.074)) / 0.242 (+0.022 (+0.012 to +0.034)) at t 0.112 | 0.495 (+0.016 (-0.005 to +0.038)) / 0.240 (+0.015 (+0.007 to +0.023)) at t 0.102 |
| mismatched:true | 0.326 (-0.107 (-0.130 to -0.083)) / 0.107 (-0.084 (-0.099 to -0.069)) at t 0.059 | 0.329 (-0.136 (-0.167 to -0.108)) / 0.098 (-0.122 (-0.143 to -0.099)) at t 0.050 | 0.416 (-0.063 (-0.087 to -0.039)) / 0.174 (-0.051 (-0.064 to -0.039)) at t 0.081 |
| self:true | 0.627 (+0.195 (+0.152 to +0.231)) / 0.343 (+0.152 (+0.131 to +0.174)) at t 0.171 | 0.526 (+0.062 (+0.045 to +0.078)) / 0.272 (+0.052 (+0.045 to +0.060)) at t 0.102 | 0.495 (+0.016 (+0.008 to +0.024)) / 0.243 (+0.017 (+0.014 to +0.021)) at t 0.095 |

![F1 and Dice by marked area](same_area.png)

Without supports (fixed thresholds): arm_a_supervised 0.497 (0.426-0.560) (area 14.9%), r7_fsdiff_n0 0.369 (0.324-0.414) (area 4.9%)

![F1 by strategy](selection.png)
