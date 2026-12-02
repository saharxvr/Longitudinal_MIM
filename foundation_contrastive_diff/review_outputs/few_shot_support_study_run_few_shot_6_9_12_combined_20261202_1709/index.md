# ICU support-format study: run_few_shot_6_9_12_combined

ICU-100 is a reused cohort and also serves for development (FEW_SHOT_DIFF_PLAN.md section 6, no fixed primary result): the support format and n may be chosen here, and the cross-validated table gives the F1 to expect from that choice. Heads and their epochs are chosen on synthetic validation.
Queries: all 100 pairs; supports from the other query groups (10 groups), 5 draws per n. Scoring: |score| > 0.75, components > 250 px, one-to-many F1 averaged over the clinicians; 95% pair-bootstrap CI (1000 samples). Differences are paired against the `consensus` supports (the reference format).

Heads: dcama_boolean (epoch 15, val 0.527), dcama_continuous (epoch 15, val 0.545), dcama_mixed (epoch 15, val 0.553), fsdiff_mixed (epoch 12, val 0.462), memory_continuous (epoch 21, val 0.461), none_boolean (epoch 7, val 0.213)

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

| supports | dcama_boolean | dcama_continuous | dcama_mixed | fsdiff_mixed | memory_continuous |
|---|---|---|---|---|---|
| consensus | 0.281 | 0.276 | 0.257 | 0.243 | 0.225 |
| consensus_1 | 0.355 (+0.075, +0.046 to +0.105) | 0.367 (+0.091, +0.059 to +0.128) | 0.339 (+0.081, +0.045 to +0.122) | 0.344 (+0.101, +0.069 to +0.137) | 0.305 (+0.079, +0.040 to +0.115) |
| consensus_2 | 0.314 (+0.033, +0.017 to +0.051) | 0.311 (+0.035, +0.015 to +0.058) | 0.290 (+0.033, +0.011 to +0.057) | 0.277 (+0.034, +0.017 to +0.050) | 0.238 (+0.012, -0.005 to +0.031) |
| consensus_4 | 0.265 (-0.015, -0.035 to +0.002) | 0.237 (-0.038, -0.057 to -0.020) | 0.229 (-0.029, -0.046 to -0.013) | 0.215 (-0.028, -0.044 to -0.013) | 0.206 (-0.019, -0.038 to -0.002) |
| consensus_5 | 0.188 (-0.093, -0.127 to -0.060) | 0.214 (-0.061, -0.095 to -0.031) | 0.187 (-0.070, -0.106 to -0.040) | 0.186 (-0.056, -0.084 to -0.030) | 0.145 (-0.081, -0.113 to -0.053) |
| votes | 0.295 (+0.014, +0.001 to +0.028) | 0.362 (+0.086, +0.057 to +0.120) | 0.335 (+0.077, +0.042 to +0.118) | 0.345 (+0.102, +0.072 to +0.136) | 0.297 (+0.071, +0.033 to +0.107) |
| reader:Avi | 0.275 (-0.006, -0.020 to +0.008) | 0.248 (-0.027, -0.039 to -0.016) | 0.250 (-0.007, -0.015 to +0.001) | 0.225 (-0.018, -0.035 to -0.002) | 0.220 (-0.005, -0.016 to +0.005) |
| reader:Benny | 0.256 (-0.025, -0.042 to -0.009) | 0.250 (-0.025, -0.042 to -0.012) | 0.233 (-0.024, -0.042 to -0.009) | 0.203 (-0.040, -0.059 to -0.021) | 0.191 (-0.034, -0.048 to -0.020) |
| reader:Sigal | 0.296 (+0.016, +0.002 to +0.030) | 0.285 (+0.010, -0.008 to +0.030) | 0.261 (+0.004, -0.009 to +0.015) | 0.240 (-0.003, -0.018 to +0.012) | 0.233 (+0.007, -0.006 to +0.021) |
| reader:Smadar | 0.282 (+0.001, -0.012 to +0.014) | 0.251 (-0.024, -0.044 to -0.006) | 0.245 (-0.012, -0.025 to -0.001) | 0.230 (-0.013, -0.029 to +0.005) | 0.225 (-0.000, -0.014 to +0.012) |
| reader:Nitzan | 0.354 (+0.074, +0.047 to +0.102) | 0.360 (+0.084, +0.053 to +0.119) | 0.329 (+0.072, +0.040 to +0.107) | 0.332 (+0.089, +0.060 to +0.120) | 0.296 (+0.070, +0.033 to +0.104) |

Without supports: fsdiff_mixed_n0 0.176, none_boolean 0.167, arm_a_supervised 0.507

All support sizes (mean clinician one-to-many F1):

| supports | dcama_boolean n=4 | dcama_boolean n=16 | dcama_boolean n=64 | dcama_continuous n=4 | dcama_continuous n=16 | dcama_continuous n=64 | dcama_mixed n=4 | dcama_mixed n=16 | dcama_mixed n=64 | fsdiff_mixed n=4 | fsdiff_mixed n=16 | fsdiff_mixed n=64 | memory_continuous n=4 | memory_continuous n=16 | memory_continuous n=64 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| consensus | 0.249 | 0.281 | 0.291 | 0.255 | 0.276 | 0.268 | 0.222 | 0.257 | 0.253 | 0.220 | 0.243 | 0.242 | 0.211 | 0.225 | 0.241 |
| consensus_1 | 0.331 | 0.355 | 0.354 | 0.355 | 0.367 | 0.359 | 0.325 | 0.339 | 0.335 | 0.309 | 0.344 | 0.348 | 0.277 | 0.305 | 0.304 |
| consensus_2 | 0.304 | 0.314 | 0.309 | 0.305 | 0.311 | 0.306 | 0.275 | 0.290 | 0.289 | 0.259 | 0.277 | 0.283 | 0.234 | 0.238 | 0.234 |
| consensus_4 | 0.205 | 0.265 | - | 0.231 | 0.237 | - | 0.185 | 0.229 | - | 0.193 | 0.215 | - | 0.171 | 0.206 | - |
| consensus_5 | 0.174 | 0.188 | - | 0.191 | 0.214 | - | 0.150 | 0.187 | - | 0.159 | 0.186 | - | 0.148 | 0.145 | - |
| votes | 0.279 | 0.295 | 0.295 | 0.341 | 0.362 | 0.353 | 0.322 | 0.335 | 0.332 | 0.297 | 0.345 | 0.345 | 0.269 | 0.297 | 0.296 |
| reader:Avi | 0.225 | 0.275 | 0.290 | 0.243 | 0.248 | 0.241 | 0.210 | 0.250 | 0.251 | 0.191 | 0.225 | 0.213 | 0.191 | 0.220 | 0.221 |
| reader:Benny | 0.227 | 0.256 | 0.260 | 0.233 | 0.250 | 0.235 | 0.204 | 0.233 | 0.236 | 0.176 | 0.203 | 0.178 | 0.189 | 0.191 | 0.202 |
| reader:Sigal | 0.264 | 0.296 | 0.294 | 0.258 | 0.285 | 0.280 | 0.243 | 0.261 | 0.261 | 0.217 | 0.240 | 0.231 | 0.220 | 0.233 | 0.239 |
| reader:Smadar | 0.238 | 0.282 | 0.294 | 0.239 | 0.251 | 0.252 | 0.208 | 0.245 | 0.237 | 0.194 | 0.230 | 0.218 | 0.203 | 0.225 | 0.233 |
| reader:Nitzan | 0.323 | 0.354 | 0.345 | 0.344 | 0.360 | 0.354 | 0.315 | 0.329 | 0.329 | 0.291 | 0.332 | 0.338 | 0.268 | 0.296 | 0.300 |

## Support format and n chosen on ICU, cross-validated over the 10 query groups

Per head, the support format and n with the best mean clinician F1 on the other groups' pairs are applied to each query group; the cross-validated F1 pools these held-out predictions, and the bootstrap repeats the whole choice on every resample. 'Best on all pairs' is what picking the best cell of the tables above reports; optimism = best on all pairs - cross-validated F1. A group's labels are never scored while its setting is chosen (they do serve as supports for the other groups, as in every table).

| head | settings compared | cross-validated F1 (95% CI) | best on all pairs | optimism | chosen in the folds | vs consensus n16 | vs fsdiff_mixed_n0 | vs none_boolean | vs arm_a_supervised |
|---|---|---|---|---|---|---|---|---|---|
| dcama_boolean | 31 | 0.345 (0.293 to 0.407) | consensus_1 n16 0.355 | +0.010 | consensus_1 n16 x4, reader:Nitzan n16 x3, consensus_1 n64 x3 | +0.065 (+0.035 to +0.108) | +0.170 (+0.117 to +0.239) | +0.178 (+0.128 to +0.243) | -0.161 (-0.217 to -0.096) |
| dcama_continuous | 31 | 0.367 (0.308 to 0.409) | consensus_1 n16 0.367 | +0.000 | consensus_1 n16 x10 | +0.091 (+0.043 to +0.122) | +0.191 (+0.121 to +0.246) | +0.200 (+0.140 to +0.254) | -0.140 (-0.208 to -0.089) |
| dcama_mixed | 31 | 0.334 (0.286 to 0.384) | consensus_1 n16 0.339 | +0.005 | consensus_1 n16 x9, consensus_1 n64 x1 | +0.077 (+0.035 to +0.117) | +0.158 (+0.103 to +0.218) | +0.167 (+0.112 to +0.227) | -0.173 (-0.233 to -0.115) |
| fsdiff_mixed | 31 | 0.343 (0.296 to 0.392) | consensus_1 n64 0.348 | +0.004 | consensus_1 n64 x9, votes n64 x1 | +0.100 (+0.066 to +0.139) | +0.168 (+0.119 to +0.218) | +0.176 (+0.132 to +0.227) | -0.163 (-0.231 to -0.090) |
| memory_continuous | 31 | 0.292 (0.246 to 0.356) | consensus_1 n16 0.305 | +0.012 | consensus_1 n16 x6, consensus_1 n64 x4 | +0.067 (+0.033 to +0.114) | +0.117 (+0.072 to +0.176) | +0.125 (+0.074 to +0.192) | -0.214 (-0.267 to -0.146) |

## dcama_boolean: supports from one clinician, scored against each clinician (n = 16)

| supports \ scored against | Avi | Benny | Sigal | Smadar | Nitzan | mean |
|---|---|---|---|---|---|---|
| consensus | 0.295 | 0.191 | 0.315 | 0.296 | 0.306 | 0.281 |
| consensus_1 | 0.348 | 0.292 | 0.374 | 0.352 | 0.409 | 0.355 |
| consensus_2 | 0.325 | 0.219 | 0.348 | 0.324 | 0.354 | 0.314 |
| consensus_4 | 0.280 | 0.180 | 0.294 | 0.286 | 0.287 | 0.265 |
| consensus_5 | 0.190 | 0.140 | 0.213 | 0.201 | 0.194 | 0.188 |
| votes | 0.305 | 0.207 | 0.326 | 0.314 | 0.323 | 0.295 |
| reader:Avi | **0.290** | 0.178 | 0.312 | 0.289 | 0.304 | 0.275 |
| reader:Benny | 0.265 | **0.174** | 0.297 | 0.266 | 0.277 | 0.256 |
| reader:Sigal | 0.310 | 0.211 | **0.326** | 0.311 | 0.325 | 0.296 |
| reader:Smadar | 0.291 | 0.199 | 0.311 | **0.303** | 0.305 | 0.282 |
| reader:Nitzan | 0.351 | 0.290 | 0.371 | 0.347 | **0.413** | 0.354 |

Own clinician's supports, scored against that clinician (diagonal mean 0.301): vs consensus supports +0.021 (+0.007 to +0.035); vs the other clinicians' supports +0.011 (+0.001 to +0.020).

## dcama_continuous: supports from one clinician, scored against each clinician (n = 16)

| supports \ scored against | Avi | Benny | Sigal | Smadar | Nitzan | mean |
|---|---|---|---|---|---|---|
| consensus | 0.292 | 0.204 | 0.279 | 0.282 | 0.320 | 0.276 |
| consensus_1 | 0.343 | 0.338 | 0.360 | 0.352 | 0.441 | 0.367 |
| consensus_2 | 0.320 | 0.246 | 0.306 | 0.316 | 0.366 | 0.311 |
| consensus_4 | 0.251 | 0.176 | 0.250 | 0.252 | 0.258 | 0.237 |
| consensus_5 | 0.223 | 0.160 | 0.239 | 0.223 | 0.227 | 0.214 |
| votes | 0.335 | 0.333 | 0.356 | 0.355 | 0.430 | 0.362 |
| reader:Avi | **0.266** | 0.179 | 0.261 | 0.258 | 0.278 | 0.248 |
| reader:Benny | 0.252 | **0.188** | 0.256 | 0.262 | 0.292 | 0.250 |
| reader:Sigal | 0.292 | 0.212 | **0.291** | 0.299 | 0.333 | 0.285 |
| reader:Smadar | 0.255 | 0.185 | 0.256 | **0.258** | 0.303 | 0.251 |
| reader:Nitzan | 0.334 | 0.333 | 0.352 | 0.351 | **0.431** | 0.360 |

Own clinician's supports, scored against that clinician (diagonal mean 0.287): vs consensus supports +0.011 (-0.004 to +0.027); vs the other clinicians' supports +0.009 (+0.000 to +0.019).

## dcama_mixed: supports from one clinician, scored against each clinician (n = 16)

| supports \ scored against | Avi | Benny | Sigal | Smadar | Nitzan | mean |
|---|---|---|---|---|---|---|
| consensus | 0.260 | 0.195 | 0.270 | 0.280 | 0.281 | 0.257 |
| consensus_1 | 0.310 | 0.289 | 0.346 | 0.320 | 0.428 | 0.339 |
| consensus_2 | 0.296 | 0.233 | 0.307 | 0.286 | 0.330 | 0.290 |
| consensus_4 | 0.235 | 0.166 | 0.248 | 0.248 | 0.245 | 0.229 |
| consensus_5 | 0.208 | 0.132 | 0.204 | 0.192 | 0.199 | 0.187 |
| votes | 0.311 | 0.282 | 0.342 | 0.319 | 0.419 | 0.335 |
| reader:Avi | **0.259** | 0.198 | 0.263 | 0.269 | 0.264 | 0.250 |
| reader:Benny | 0.236 | **0.174** | 0.254 | 0.247 | 0.255 | 0.233 |
| reader:Sigal | 0.266 | 0.213 | **0.265** | 0.270 | 0.290 | 0.261 |
| reader:Smadar | 0.242 | 0.186 | 0.268 | **0.259** | 0.270 | 0.245 |
| reader:Nitzan | 0.308 | 0.286 | 0.333 | 0.306 | **0.411** | 0.329 |

Own clinician's supports, scored against that clinician (diagonal mean 0.274): vs consensus supports +0.016 (+0.001 to +0.032); vs the other clinicians' supports +0.013 (+0.003 to +0.023).

## fsdiff_mixed: supports from one clinician, scored against each clinician (n = 16)

| supports \ scored against | Avi | Benny | Sigal | Smadar | Nitzan | mean |
|---|---|---|---|---|---|---|
| consensus | 0.258 | 0.172 | 0.270 | 0.226 | 0.288 | 0.243 |
| consensus_1 | 0.317 | 0.331 | 0.336 | 0.314 | 0.422 | 0.344 |
| consensus_2 | 0.269 | 0.212 | 0.307 | 0.260 | 0.335 | 0.277 |
| consensus_4 | 0.228 | 0.137 | 0.246 | 0.200 | 0.263 | 0.215 |
| consensus_5 | 0.218 | 0.107 | 0.212 | 0.172 | 0.222 | 0.186 |
| votes | 0.320 | 0.326 | 0.341 | 0.317 | 0.420 | 0.345 |
| reader:Avi | **0.230** | 0.148 | 0.252 | 0.216 | 0.276 | 0.225 |
| reader:Benny | 0.208 | **0.136** | 0.222 | 0.186 | 0.263 | 0.203 |
| reader:Sigal | 0.233 | 0.173 | **0.271** | 0.226 | 0.297 | 0.240 |
| reader:Smadar | 0.229 | 0.158 | 0.262 | **0.215** | 0.287 | 0.230 |
| reader:Nitzan | 0.307 | 0.308 | 0.336 | 0.304 | **0.404** | 0.332 |

Own clinician's supports, scored against that clinician (diagonal mean 0.251): vs consensus supports +0.008 (-0.005 to +0.023); vs the other clinicians' supports +0.007 (-0.001 to +0.015).

## memory_continuous: supports from one clinician, scored against each clinician (n = 16)

| supports \ scored against | Avi | Benny | Sigal | Smadar | Nitzan | mean |
|---|---|---|---|---|---|---|
| consensus | 0.222 | 0.158 | 0.256 | 0.233 | 0.258 | 0.225 |
| consensus_1 | 0.283 | 0.266 | 0.313 | 0.297 | 0.365 | 0.305 |
| consensus_2 | 0.237 | 0.187 | 0.260 | 0.229 | 0.276 | 0.238 |
| consensus_4 | 0.194 | 0.151 | 0.248 | 0.215 | 0.224 | 0.206 |
| consensus_5 | 0.144 | 0.121 | 0.164 | 0.147 | 0.147 | 0.145 |
| votes | 0.276 | 0.259 | 0.304 | 0.288 | 0.356 | 0.297 |
| reader:Avi | **0.219** | 0.156 | 0.252 | 0.224 | 0.249 | 0.220 |
| reader:Benny | 0.186 | **0.139** | 0.218 | 0.199 | 0.216 | 0.191 |
| reader:Sigal | 0.225 | 0.174 | **0.256** | 0.239 | 0.269 | 0.233 |
| reader:Smadar | 0.220 | 0.166 | 0.257 | **0.236** | 0.247 | 0.225 |
| reader:Nitzan | 0.276 | 0.256 | 0.302 | 0.281 | **0.364** | 0.296 |

Own clinician's supports, scored against that clinician (diagonal mean 0.243): vs consensus supports +0.018 (+0.004 to +0.030); vs the other clinicians' supports +0.012 (+0.002 to +0.023).

![F1 per support mode](study.png)
