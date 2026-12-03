# Few-shot diagnose: run_few_shot_6_9_12

Heads: dcama (best, epoch 12), fsdiff (best, epoch 22), memory (best, epoch 16), none (best, epoch 14). Training episodes: 48; validation: first query of each task, n = 4, exact supports.

## Training episodes vs validation (same heads)

Pooled signed Dice at several thresholds of |p(+) - p(-)| (0.5 = the selection threshold); act>.5 = fraction of pixels predicted changed; GT fg = fraction of target pixels.

| head / domain | images | GT fg | act>.5 | peak median | Dice@0.1 | Dice@0.3 | Dice@0.5 |
|---|---|---|---|---|---|---|---|
| dcama|train | 192 | 0.0189 | 0.0125 | 0.956 | 0.293 | 0.302 | 0.301 |
| dcama|train_any | 64 | 0.0322 | 0.0124 | 0.927 | 0.272 | 0.266 | 0.257 |
| dcama|train_compartment | 40 | 0.0160 | 0.0166 | 0.963 | 0.239 | 0.249 | 0.249 |
| dcama|train_family | 20 | 0.0116 | 0.0121 | 0.989 | 0.466 | 0.485 | 0.488 |
| dcama|train_fine | 68 | 0.0102 | 0.0103 | 0.953 | 0.328 | 0.362 | 0.377 |
| dcama|val | 114 | 0.2315 | 0.1518 | 0.970 | 0.565 | 0.570 | 0.545 |
| fsdiff|train | 192 | 0.0189 | 0.0112 | 0.930 | 0.371 | 0.368 | 0.364 |
| fsdiff|train_any | 64 | 0.0322 | 0.0123 | 0.900 | 0.330 | 0.307 | 0.295 |
| fsdiff|train_compartment | 40 | 0.0160 | 0.0123 | 0.944 | 0.340 | 0.352 | 0.352 |
| fsdiff|train_family | 20 | 0.0116 | 0.0114 | 0.958 | 0.587 | 0.597 | 0.601 |
| fsdiff|train_fine | 68 | 0.0102 | 0.0094 | 0.951 | 0.413 | 0.435 | 0.442 |
| fsdiff|val | 114 | 0.2315 | 0.1794 | 0.989 | 0.528 | 0.519 | 0.503 |
| memory|train | 192 | 0.0189 | 0.0145 | 0.928 | 0.303 | 0.333 | 0.342 |
| memory|train_any | 64 | 0.0322 | 0.0171 | 0.926 | 0.306 | 0.327 | 0.329 |
| memory|train_compartment | 40 | 0.0160 | 0.0180 | 0.938 | 0.237 | 0.271 | 0.288 |
| memory|train_family | 20 | 0.0116 | 0.0128 | 0.923 | 0.443 | 0.494 | 0.510 |
| memory|train_fine | 68 | 0.0102 | 0.0104 | 0.933 | 0.312 | 0.349 | 0.364 |
| memory|val | 114 | 0.2315 | 0.1402 | 0.952 | 0.512 | 0.531 | 0.506 |
| none|train | 192 | 0.0189 | 0.0157 | 0.932 | 0.247 | 0.262 | 0.267 |
| none|train_any | 64 | 0.0322 | 0.0115 | 0.909 | 0.273 | 0.270 | 0.262 |
| none|train_compartment | 40 | 0.0160 | 0.0198 | 0.944 | 0.202 | 0.222 | 0.230 |
| none|train_family | 20 | 0.0116 | 0.0165 | 0.946 | 0.361 | 0.411 | 0.430 |
| none|train_fine | 68 | 0.0102 | 0.0171 | 0.944 | 0.211 | 0.238 | 0.253 |
| none|val | 114 | 0.2315 | 0.0308 | 0.887 | 0.254 | 0.212 | 0.184 |

## Validation errors per task

| head / task | GT area | predicted area | Dice | precision | recall | wrong sign | GT regions found | verdict |
|---|---|---|---|---|---|---|---|---|
| dcama|consolidation|appearance | 0.068 | 0.072 | 0.578 | 0.562 | 0.595 | 0.025 | 0.381 | partial overlap |
| dcama|consolidation|disappearance | 0.117 | 0.071 | 0.541 | 0.715 | 0.435 | 0.031 | 0.311 | partial overlap |
| dcama|fluid_overload|appearance | 0.285 | 0.226 | 0.752 | 0.850 | 0.675 | 0.002 | 0.494 | partial overlap |
| dcama|fluid_overload|disappearance | 0.298 | 0.227 | 0.724 | 0.836 | 0.639 | 0.000 | 0.569 | partial overlap |
| dcama|pleural_effusion|appearance | 0.306 | 0.138 | 0.511 | 0.820 | 0.371 | 0.006 | 0.289 | too small |
| dcama|pleural_effusion|disappearance | 0.337 | 0.316 | 0.607 | 0.626 | 0.588 | 0.030 | 0.417 | partial overlap |
| dcama|pneumothorax|appearance | 0.283 | 0.060 | 0.041 | 0.117 | 0.025 | 0.669 | 0.152 | wrong sign |
| dcama|pneumothorax|disappearance | 0.194 | 0.068 | 0.162 | 0.310 | 0.109 | 0.057 | 0.195 | partial overlap |
| fsdiff|consolidation|appearance | 0.068 | 0.061 | 0.619 | 0.656 | 0.585 | 0.014 | 0.286 | partial overlap |
| fsdiff|consolidation|disappearance | 0.117 | 0.068 | 0.600 | 0.815 | 0.475 | 0.020 | 0.267 | too small |
| fsdiff|fluid_overload|appearance | 0.285 | 0.240 | 0.800 | 0.875 | 0.737 | 0.002 | 0.365 | partial overlap |
| fsdiff|fluid_overload|disappearance | 0.298 | 0.227 | 0.706 | 0.815 | 0.623 | 0.002 | 0.532 | partial overlap |
| fsdiff|pleural_effusion|appearance | 0.306 | 0.173 | 0.547 | 0.757 | 0.428 | 0.020 | 0.368 | too small |
| fsdiff|pleural_effusion|disappearance | 0.337 | 0.329 | 0.525 | 0.531 | 0.518 | 0.067 | 0.417 | partial overlap |
| fsdiff|pneumothorax|appearance | 0.283 | 0.128 | 0.022 | 0.035 | 0.016 | 0.736 | 0.167 | wrong sign |
| fsdiff|pneumothorax|disappearance | 0.194 | 0.184 | 0.077 | 0.079 | 0.075 | 0.448 | 0.276 | wrong sign |
| memory|consolidation|appearance | 0.068 | 0.086 | 0.585 | 0.523 | 0.664 | 0.009 | 0.429 | partial overlap |
| memory|consolidation|disappearance | 0.117 | 0.079 | 0.585 | 0.726 | 0.490 | 0.023 | 0.356 | partial overlap |
| memory|fluid_overload|appearance | 0.285 | 0.201 | 0.726 | 0.879 | 0.618 | 0.005 | 0.412 | partial overlap |
| memory|fluid_overload|disappearance | 0.298 | 0.235 | 0.697 | 0.789 | 0.624 | 0.000 | 0.624 | partial overlap |
| memory|pleural_effusion|appearance | 0.306 | 0.201 | 0.638 | 0.806 | 0.528 | 0.007 | 0.289 | partial overlap |
| memory|pleural_effusion|disappearance | 0.337 | 0.187 | 0.484 | 0.678 | 0.377 | 0.033 | 0.417 | too small |
| memory|pneumothorax|appearance | 0.283 | 0.067 | 0.007 | 0.019 | 0.004 | 0.826 | 0.136 | wrong sign |
| memory|pneumothorax|disappearance | 0.194 | 0.071 | 0.046 | 0.086 | 0.031 | 0.339 | 0.138 | wrong sign |
| none|consolidation|appearance | 0.068 | 0.032 | 0.514 | 0.806 | 0.377 | 0.043 | 0.238 | too small |
| none|consolidation|disappearance | 0.117 | 0.030 | 0.309 | 0.761 | 0.194 | 0.000 | 0.178 | too small |
| none|fluid_overload|appearance | 0.285 | 0.074 | 0.393 | 0.955 | 0.248 | 0.023 | 0.176 | too small |
| none|fluid_overload|disappearance | 0.298 | 0.048 | 0.250 | 0.903 | 0.145 | 0.011 | 0.183 | too small |
| none|pleural_effusion|appearance | 0.306 | 0.011 | 0.057 | 0.830 | 0.029 | 0.004 | 0.079 | too small |
| none|pleural_effusion|disappearance | 0.337 | 0.014 | 0.057 | 0.718 | 0.030 | 0.101 | 0.181 | too small |
| none|pneumothorax|appearance | 0.283 | 0.021 | 0.005 | 0.035 | 0.003 | 0.891 | 0.076 | wrong sign |
| none|pneumothorax|disappearance | 0.194 | 0.009 | 0.016 | 0.173 | 0.008 | 0.438 | 0.103 | wrong sign |

## Panels

Red = positive, blue = negative; lime = target outline (GT > 0.001). Supports show their label on the current image.

Training episodes (supports, query, target, predictions):

![training episodes](diagnose_episodes.png)

Validation tasks:

![validation tasks](diagnose_val_tasks.png)

First training / validation queries of the fsdiff (or first) head:

![examples](diagnose.png)
