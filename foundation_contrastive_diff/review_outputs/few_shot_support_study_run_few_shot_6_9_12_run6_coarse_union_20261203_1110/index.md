# ICU support-format study: run_few_shot_6_9_12_run6_coarse_union

ICU-100 is a reused cohort and also serves for development (FEW_SHOT_DIFF_PLAN.md section 6, no fixed primary result): the support format and n may be chosen here, and the cross-validated table gives the F1 to expect from that choice. Heads and their epochs are chosen on synthetic validation.
Queries: all 100 pairs; supports from the other query groups (10 groups), 5 draws per n. Scoring: |score| > 0.75, components > 250 px, one-to-many F1 averaged over the clinicians; 95% pair-bootstrap CI (1000 samples). Differences are paired against the `consensus` supports (the reference format).

Heads: dcama_continuous (epoch 12, val 0.413), dcama_mixed (epoch 12, val 0.430), memory_continuous (epoch 16, val 0.331), none_boolean (epoch 15, val 0.232)

## Support labels

| mode | how the clinicians' labels are given | pool pairs | of them without a label | n not possible |
|---|---|---|---|---|
| consensus | pixels marked by >= 3 of 5 (reference format) | 88 | 0 | - |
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

| supports | dcama_continuous | dcama_mixed | memory_continuous |
|---|---|---|---|
| consensus | 0.204 | 0.214 | 0.216 |
| consensus_1 | 0.234 (+0.031, +0.015 to +0.047) | 0.223 (+0.009, -0.009 to +0.025) | 0.271 (+0.055, +0.030 to +0.080) |
| consensus_2 | 0.216 (+0.013, +0.000 to +0.026) | 0.226 (+0.012, -0.000 to +0.024) | 0.258 (+0.042, +0.025 to +0.063) |
| consensus_4 | 0.173 (-0.030, -0.052 to -0.014) | 0.190 (-0.025, -0.046 to -0.006) | 0.174 (-0.042, -0.062 to -0.023) |
| consensus_5 | 0.130 (-0.073, -0.107 to -0.043) | 0.153 (-0.062, -0.092 to -0.036) | 0.079 (-0.136, -0.187 to -0.087) |
| votes | 0.233 (+0.030, +0.015 to +0.045) | 0.252 (+0.037, +0.017 to +0.060) | 0.268 (+0.052, +0.029 to +0.075) |
| reader:Avi | 0.193 (-0.011, -0.027 to +0.002) | 0.221 (+0.007, -0.002 to +0.017) | 0.192 (-0.024, -0.042 to -0.009) |
| reader:Benny | 0.175 (-0.029, -0.047 to -0.014) | 0.200 (-0.014, -0.026 to -0.004) | 0.174 (-0.042, -0.062 to -0.022) |
| reader:Sigal | 0.205 (+0.001, -0.010 to +0.011) | 0.231 (+0.016, +0.004 to +0.029) | 0.256 (+0.040, +0.021 to +0.059) |
| reader:Smadar | 0.206 (+0.003, -0.007 to +0.013) | 0.214 (-0.001, -0.010 to +0.008) | 0.217 (+0.001, -0.014 to +0.015) |
| reader:Nitzan | 0.231 (+0.027, +0.012 to +0.043) | 0.223 (+0.009, -0.007 to +0.024) | 0.268 (+0.053, +0.029 to +0.076) |

Without supports: none_boolean 0.186, arm_a_supervised 0.507

All support sizes (mean clinician one-to-many F1):

| supports | dcama_continuous n=4 | dcama_continuous n=16 | dcama_continuous n=64 | dcama_mixed n=4 | dcama_mixed n=16 | dcama_mixed n=64 | memory_continuous n=4 | memory_continuous n=16 | memory_continuous n=64 |
|---|---|---|---|---|---|---|---|---|---|
| consensus | 0.171 | 0.204 | 0.213 | 0.183 | 0.214 | 0.220 | 0.192 | 0.216 | 0.225 |
| consensus_1 | 0.224 | 0.234 | 0.240 | 0.224 | 0.223 | 0.229 | 0.263 | 0.271 | 0.275 |
| consensus_2 | 0.209 | 0.216 | 0.217 | 0.218 | 0.226 | 0.223 | 0.245 | 0.258 | 0.261 |
| consensus_4 | 0.142 | 0.173 | - | 0.169 | 0.190 | - | 0.165 | 0.174 | - |
| consensus_5 | 0.115 | 0.130 | - | 0.138 | 0.153 | - | 0.117 | 0.079 | - |
| votes | 0.220 | 0.233 | 0.232 | 0.239 | 0.252 | 0.244 | 0.257 | 0.268 | 0.272 |
| reader:Avi | 0.157 | 0.193 | 0.202 | 0.187 | 0.221 | 0.224 | 0.194 | 0.192 | 0.203 |
| reader:Benny | 0.158 | 0.175 | 0.179 | 0.176 | 0.200 | 0.213 | 0.176 | 0.174 | 0.160 |
| reader:Sigal | 0.182 | 0.205 | 0.216 | 0.198 | 0.231 | 0.223 | 0.221 | 0.256 | 0.261 |
| reader:Smadar | 0.159 | 0.206 | 0.217 | 0.177 | 0.214 | 0.221 | 0.194 | 0.217 | 0.224 |
| reader:Nitzan | 0.229 | 0.231 | 0.229 | 0.228 | 0.223 | 0.227 | 0.257 | 0.268 | 0.273 |

## Support format and n chosen on ICU, cross-validated over the 10 query groups

Per head, the support format and n with the best mean clinician F1 on the other groups' pairs are applied to each query group; the cross-validated F1 pools these held-out predictions, and the bootstrap repeats the whole choice on every resample. 'Best on all pairs' is what picking the best cell of the tables above reports; optimism = best on all pairs - cross-validated F1. A group's labels are never scored while its setting is chosen (they do serve as supports for the other groups, as in every table).

| head | settings compared | cross-validated F1 (95% CI) | best on all pairs | optimism | chosen in the folds | vs consensus n16 | vs none_boolean | vs arm_a_supervised |
|---|---|---|---|---|---|---|---|---|
| dcama_continuous | 31 | 0.240 (0.169 to 0.306) | consensus_1 n64 0.240 | +0.000 | consensus_1 n64 x10 | +0.036 (+0.002 to +0.054) | +0.054 (+0.010 to +0.088) | -0.267 (-0.344 to -0.201) |
| dcama_mixed | 31 | 0.252 (0.186 to 0.312) | votes n16 0.252 | +0.000 | votes n16 x10 | +0.037 (-0.003 to +0.060) | +0.066 (+0.015 to +0.107) | -0.255 (-0.335 to -0.189) |
| memory_continuous | 31 | 0.275 (0.204 to 0.336) | consensus_1 n64 0.275 | +0.000 | consensus_1 n64 x10 | +0.060 (+0.021 to +0.085) | +0.089 (+0.037 to +0.130) | -0.231 (-0.307 to -0.165) |

## dcama_continuous: supports from one clinician, scored against each clinician (n = 16)

| supports \ scored against | Avi | Benny | Sigal | Smadar | Nitzan | mean |
|---|---|---|---|---|---|---|
| consensus | 0.189 | 0.159 | 0.227 | 0.221 | 0.223 | 0.204 |
| consensus_1 | 0.218 | 0.207 | 0.249 | 0.244 | 0.254 | 0.234 |
| consensus_2 | 0.201 | 0.183 | 0.236 | 0.221 | 0.240 | 0.216 |
| consensus_4 | 0.155 | 0.137 | 0.198 | 0.182 | 0.194 | 0.173 |
| consensus_5 | 0.132 | 0.104 | 0.162 | 0.116 | 0.138 | 0.130 |
| votes | 0.220 | 0.204 | 0.249 | 0.239 | 0.254 | 0.233 |
| reader:Avi | **0.176** | 0.146 | 0.213 | 0.203 | 0.227 | 0.193 |
| reader:Benny | 0.159 | **0.137** | 0.204 | 0.171 | 0.201 | 0.175 |
| reader:Sigal | 0.190 | 0.166 | **0.227** | 0.216 | 0.227 | 0.205 |
| reader:Smadar | 0.183 | 0.174 | 0.237 | **0.214** | 0.224 | 0.206 |
| reader:Nitzan | 0.219 | 0.197 | 0.248 | 0.239 | **0.253** | 0.231 |

Own clinician's supports, scored against that clinician (diagonal mean 0.201): vs consensus supports -0.002 (-0.013 to +0.008); vs the other clinicians' supports -0.001 (-0.007 to +0.005).

## dcama_mixed: supports from one clinician, scored against each clinician (n = 16)

| supports \ scored against | Avi | Benny | Sigal | Smadar | Nitzan | mean |
|---|---|---|---|---|---|---|
| consensus | 0.198 | 0.175 | 0.253 | 0.218 | 0.227 | 0.214 |
| consensus_1 | 0.196 | 0.209 | 0.256 | 0.216 | 0.238 | 0.223 |
| consensus_2 | 0.201 | 0.203 | 0.257 | 0.225 | 0.244 | 0.226 |
| consensus_4 | 0.174 | 0.152 | 0.217 | 0.197 | 0.207 | 0.190 |
| consensus_5 | 0.149 | 0.126 | 0.186 | 0.142 | 0.159 | 0.153 |
| votes | 0.237 | 0.234 | 0.270 | 0.245 | 0.273 | 0.252 |
| reader:Avi | **0.202** | 0.180 | 0.257 | 0.230 | 0.237 | 0.221 |
| reader:Benny | 0.180 | **0.158** | 0.239 | 0.207 | 0.216 | 0.200 |
| reader:Sigal | 0.210 | 0.210 | **0.260** | 0.228 | 0.246 | 0.231 |
| reader:Smadar | 0.194 | 0.181 | 0.250 | **0.219** | 0.225 | 0.214 |
| reader:Nitzan | 0.197 | 0.206 | 0.251 | 0.221 | **0.243** | 0.223 |

Own clinician's supports, scored against that clinician (diagonal mean 0.216): vs consensus supports +0.002 (-0.007 to +0.011); vs the other clinicians' supports -0.002 (-0.008 to +0.004).

## memory_continuous: supports from one clinician, scored against each clinician (n = 16)

| supports \ scored against | Avi | Benny | Sigal | Smadar | Nitzan | mean |
|---|---|---|---|---|---|---|
| consensus | 0.219 | 0.180 | 0.242 | 0.218 | 0.220 | 0.216 |
| consensus_1 | 0.247 | 0.249 | 0.293 | 0.267 | 0.298 | 0.271 |
| consensus_2 | 0.243 | 0.223 | 0.294 | 0.259 | 0.272 | 0.258 |
| consensus_4 | 0.180 | 0.138 | 0.205 | 0.186 | 0.162 | 0.174 |
| consensus_5 | 0.089 | 0.061 | 0.092 | 0.076 | 0.079 | 0.079 |
| votes | 0.241 | 0.248 | 0.291 | 0.265 | 0.293 | 0.268 |
| reader:Avi | **0.188** | 0.160 | 0.216 | 0.199 | 0.195 | 0.192 |
| reader:Benny | 0.165 | **0.136** | 0.201 | 0.178 | 0.189 | 0.174 |
| reader:Sigal | 0.251 | 0.222 | **0.276** | 0.268 | 0.262 | 0.256 |
| reader:Smadar | 0.218 | 0.187 | 0.232 | **0.227** | 0.220 | 0.217 |
| reader:Nitzan | 0.246 | 0.238 | 0.290 | 0.269 | **0.299** | 0.268 |

Own clinician's supports, scored against that clinician (diagonal mean 0.225): vs consensus supports +0.009 (-0.008 to +0.027); vs the other clinicians' supports +0.005 (-0.005 to +0.015).

![F1 per support mode](study.png)
