# ICU support-format study: run_few_shot_6_9_12

Exploratory (FEW_SHOT_DIFF_PLAN.md section 6): ICU-100 is a reused cohort; nothing is selected here.
Queries: all 100 pairs; supports from the other query groups (10 groups), 5 draws per n. Scoring: |score| > 0.75, components > 250 px, one-to-many F1 averaged over the clinicians; 95% pair-bootstrap CI (1000 samples). Differences are paired against the primary `consensus` supports.

Heads: dcama (epoch 12, val 0.484), fsdiff (epoch 22, val 0.485), memory (epoch 16, val 0.493), none (epoch 14, val 0.200)

## Support labels

| mode | how the clinicians' labels are given | pool pairs | of them without a label | n not possible |
|---|---|---|---|---|
| consensus | pixels marked by >= 3 of 5 (primary) | 88 | 0 | - |
| consensus_1 | pixels marked by >= 1 of 5 (union, no consensus) | 100 | 0 | - |
| consensus_2 | pixels marked by >= 2 of 5 | 97 | 0 | - |
| consensus_4 | pixels marked by >= 4 of 5 | 64 | 0 | 64 |
| consensus_5 | pixels marked by >= 5 of 5 | 35 | 0 | 64 |
| votes | every label, 20% per clinician | 100 | 0 | - |
| reader:Avi | Avi's ellipses only | 100 | 8 | - |
| reader:Benny | Benny's ellipses only | 100 | 3 | - |
| reader:Sigal | Sigal's ellipses only | 100 | 6 | - |
| reader:Smadar | Smadar's ellipses only | 100 | 8 | - |
| reader:Nitzan | Nitzan's ellipses only | 100 | 2 | - |

## Mean clinician one-to-many F1 at n = 16 (difference vs `consensus`, 95% CI)

| supports | dcama | fsdiff | memory |
|---|---|---|---|
| consensus | 0.324 | 0.333 | 0.307 |
| consensus_1 | 0.387 (+0.063, +0.023 to +0.103) | 0.423 (+0.091, +0.046 to +0.136) | 0.423 (+0.116, +0.079 to +0.156) |
| consensus_2 | 0.344 (+0.020, +0.002 to +0.042) | 0.371 (+0.038, +0.015 to +0.063) | 0.364 (+0.057, +0.036 to +0.078) |
| consensus_4 | 0.300 (-0.024, -0.042 to -0.004) | 0.307 (-0.026, -0.046 to -0.007) | 0.230 (-0.077, -0.102 to -0.054) |
| consensus_5 | 0.278 (-0.046, -0.075 to -0.016) | 0.255 (-0.078, -0.116 to -0.043) | 0.132 (-0.175, -0.218 to -0.136) |
| votes | 0.324 (+0.000, -0.015 to +0.016) | 0.343 (+0.010, -0.008 to +0.029) | 0.331 (+0.024, +0.008 to +0.041) |
| reader:Avi | 0.309 (-0.015, -0.027 to -0.003) | 0.303 (-0.030, -0.044 to -0.016) | 0.291 (-0.016, -0.030 to -0.004) |
| reader:Benny | 0.298 (-0.026, -0.044 to -0.011) | 0.298 (-0.034, -0.060 to -0.012) | 0.259 (-0.048, -0.065 to -0.032) |
| reader:Sigal | 0.326 (+0.002, -0.014 to +0.020) | 0.342 (+0.010, -0.008 to +0.028) | 0.331 (+0.024, +0.010 to +0.037) |
| reader:Smadar | 0.305 (-0.018, -0.040 to +0.002) | 0.324 (-0.008, -0.021 to +0.004) | 0.297 (-0.009, -0.021 to +0.000) |
| reader:Nitzan | 0.386 (+0.063, +0.026 to +0.100) | 0.418 (+0.086, +0.044 to +0.129) | 0.414 (+0.108, +0.071 to +0.143) |

Without supports: fsdiff_n0 0.292, none 0.154, arm_a_supervised 0.507

All support sizes (mean clinician one-to-many F1):

| supports | dcama n=4 | dcama n=16 | dcama n=64 | fsdiff n=4 | fsdiff n=16 | fsdiff n=64 | memory n=4 | memory n=16 | memory n=64 |
|---|---|---|---|---|---|---|---|---|---|
| consensus | 0.314 | 0.324 | 0.327 | 0.299 | 0.333 | 0.341 | 0.286 | 0.307 | 0.307 |
| consensus_1 | 0.384 | 0.387 | 0.385 | 0.402 | 0.423 | 0.421 | 0.410 | 0.423 | 0.425 |
| consensus_2 | 0.337 | 0.344 | 0.353 | 0.356 | 0.371 | 0.386 | 0.364 | 0.364 | 0.369 |
| consensus_4 | 0.282 | 0.300 | - | 0.271 | 0.307 | - | 0.212 | 0.230 | - |
| consensus_5 | 0.259 | 0.278 | - | 0.250 | 0.255 | - | 0.152 | 0.132 | - |
| votes | 0.315 | 0.324 | 0.334 | 0.310 | 0.343 | 0.352 | 0.330 | 0.331 | 0.321 |
| reader:Avi | 0.285 | 0.309 | 0.300 | 0.265 | 0.303 | 0.316 | 0.259 | 0.291 | 0.284 |
| reader:Benny | 0.281 | 0.298 | 0.298 | 0.267 | 0.298 | 0.315 | 0.263 | 0.259 | 0.263 |
| reader:Sigal | 0.305 | 0.326 | 0.335 | 0.307 | 0.342 | 0.348 | 0.308 | 0.331 | 0.320 |
| reader:Smadar | 0.287 | 0.305 | 0.311 | 0.271 | 0.324 | 0.324 | 0.271 | 0.297 | 0.297 |
| reader:Nitzan | 0.369 | 0.386 | 0.382 | 0.391 | 0.418 | 0.418 | 0.395 | 0.414 | 0.417 |

## dcama: supports from one clinician, scored against each clinician (n = 16)

| supports \ scored against | Avi | Benny | Sigal | Smadar | Nitzan | mean |
|---|---|---|---|---|---|---|
| consensus | 0.315 | 0.271 | 0.336 | 0.324 | 0.373 | 0.324 |
| consensus_1 | 0.389 | 0.355 | 0.380 | 0.386 | 0.426 | 0.387 |
| consensus_2 | 0.333 | 0.293 | 0.354 | 0.345 | 0.396 | 0.344 |
| consensus_4 | 0.297 | 0.249 | 0.316 | 0.290 | 0.350 | 0.300 |
| consensus_5 | 0.264 | 0.233 | 0.303 | 0.272 | 0.316 | 0.278 |
| votes | 0.321 | 0.265 | 0.333 | 0.327 | 0.374 | 0.324 |
| reader:Avi | **0.310** | 0.252 | 0.325 | 0.307 | 0.353 | 0.309 |
| reader:Benny | 0.286 | **0.241** | 0.311 | 0.295 | 0.355 | 0.298 |
| reader:Sigal | 0.327 | 0.266 | **0.332** | 0.329 | 0.376 | 0.326 |
| reader:Smadar | 0.310 | 0.245 | 0.314 | **0.306** | 0.352 | 0.305 |
| reader:Nitzan | 0.380 | 0.357 | 0.384 | 0.384 | **0.427** | 0.386 |

Own clinician's supports, scored against that clinician (diagonal mean 0.323): vs consensus supports -0.001 (-0.017 to +0.016); vs the other clinicians' supports -0.002 (-0.010 to +0.006).

## fsdiff: supports from one clinician, scored against each clinician (n = 16)

| supports \ scored against | Avi | Benny | Sigal | Smadar | Nitzan | mean |
|---|---|---|---|---|---|---|
| consensus | 0.304 | 0.260 | 0.345 | 0.364 | 0.390 | 0.333 |
| consensus_1 | 0.370 | 0.391 | 0.427 | 0.431 | 0.498 | 0.423 |
| consensus_2 | 0.343 | 0.300 | 0.379 | 0.390 | 0.443 | 0.371 |
| consensus_4 | 0.282 | 0.242 | 0.327 | 0.327 | 0.357 | 0.307 |
| consensus_5 | 0.254 | 0.183 | 0.283 | 0.266 | 0.287 | 0.255 |
| votes | 0.314 | 0.275 | 0.347 | 0.367 | 0.411 | 0.343 |
| reader:Avi | **0.271** | 0.233 | 0.320 | 0.332 | 0.359 | 0.303 |
| reader:Benny | 0.269 | **0.236** | 0.309 | 0.327 | 0.352 | 0.298 |
| reader:Sigal | 0.321 | 0.273 | **0.341** | 0.368 | 0.407 | 0.342 |
| reader:Smadar | 0.295 | 0.264 | 0.325 | **0.351** | 0.386 | 0.324 |
| reader:Nitzan | 0.372 | 0.368 | 0.424 | 0.432 | **0.496** | 0.418 |

Own clinician's supports, scored against that clinician (diagonal mean 0.339): vs consensus supports +0.006 (-0.011 to +0.023); vs the other clinicians' supports +0.002 (-0.010 to +0.012).

## memory: supports from one clinician, scored against each clinician (n = 16)

| supports \ scored against | Avi | Benny | Sigal | Smadar | Nitzan | mean |
|---|---|---|---|---|---|---|
| consensus | 0.281 | 0.242 | 0.315 | 0.325 | 0.372 | 0.307 |
| consensus_1 | 0.380 | 0.371 | 0.422 | 0.440 | 0.502 | 0.423 |
| consensus_2 | 0.330 | 0.296 | 0.371 | 0.376 | 0.446 | 0.364 |
| consensus_4 | 0.208 | 0.171 | 0.242 | 0.239 | 0.291 | 0.230 |
| consensus_5 | 0.123 | 0.085 | 0.145 | 0.141 | 0.165 | 0.132 |
| votes | 0.299 | 0.268 | 0.338 | 0.344 | 0.409 | 0.331 |
| reader:Avi | **0.274** | 0.227 | 0.294 | 0.302 | 0.357 | 0.291 |
| reader:Benny | 0.230 | **0.201** | 0.262 | 0.271 | 0.331 | 0.259 |
| reader:Sigal | 0.300 | 0.265 | **0.340** | 0.340 | 0.410 | 0.331 |
| reader:Smadar | 0.269 | 0.236 | 0.300 | **0.317** | 0.365 | 0.297 |
| reader:Nitzan | 0.377 | 0.355 | 0.417 | 0.429 | **0.495** | 0.414 |

Own clinician's supports, scored against that clinician (diagonal mean 0.325): vs consensus supports +0.018 (+0.002 to +0.034); vs the other clinicians' supports +0.009 (-0.000 to +0.017).

![F1 per support mode](study.png)
