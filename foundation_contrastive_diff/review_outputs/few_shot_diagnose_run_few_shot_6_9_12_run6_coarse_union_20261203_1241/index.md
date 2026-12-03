# Few-shot diagnose: run_few_shot_6_9_12_run6_coarse_union

Heads: dcama_continuous (best, epoch 12), dcama_mixed (best, epoch 12), memory_continuous (best, epoch 16), none_boolean (best, epoch 15). Training episodes: 48; validation: first query of each task, n = 4, exact supports.

## Training episodes vs validation (same heads)

Pooled signed Dice at several thresholds of |p(+) - p(-)| (0.5 = the selection threshold); act>.5 = fraction of pixels predicted changed; GT fg = fraction of target pixels.

| head / domain | images | GT fg | act>.5 | peak median | Dice@0.1 | Dice@0.3 | Dice@0.5 |
|---|---|---|---|---|---|---|---|
| dcama_continuous|train | 192 | 0.0353 | 0.0167 | 0.876 | 0.286 | 0.286 | 0.280 |
| dcama_continuous|train_any | 104 | 0.0486 | 0.0182 | 0.886 | 0.269 | 0.262 | 0.252 |
| dcama_continuous|train_compartment | 24 | 0.0275 | 0.0126 | 0.785 | 0.313 | 0.322 | 0.317 |
| dcama_continuous|train_family | 40 | 0.0196 | 0.0178 | 0.886 | 0.324 | 0.351 | 0.362 |
| dcama_continuous|train_fine | 24 | 0.0114 | 0.0124 | 0.901 | 0.315 | 0.339 | 0.344 |
| dcama_continuous|val | 114 | 0.2315 | 0.1023 | 0.928 | 0.561 | 0.522 | 0.457 |
| dcama_mixed|train | 192 | 0.0353 | 0.0167 | 0.897 | 0.292 | 0.291 | 0.283 |
| dcama_mixed|train_any | 104 | 0.0486 | 0.0173 | 0.880 | 0.271 | 0.261 | 0.249 |
| dcama_mixed|train_compartment | 24 | 0.0275 | 0.0126 | 0.806 | 0.346 | 0.347 | 0.333 |
| dcama_mixed|train_family | 40 | 0.0196 | 0.0190 | 0.903 | 0.345 | 0.385 | 0.401 |
| dcama_mixed|train_fine | 24 | 0.0114 | 0.0143 | 0.929 | 0.274 | 0.288 | 0.287 |
| dcama_mixed|val | 114 | 0.2315 | 0.1200 | 0.920 | 0.578 | 0.544 | 0.494 |
| memory_continuous|train | 192 | 0.0353 | 0.0169 | 0.870 | 0.304 | 0.305 | 0.294 |
| memory_continuous|train_any | 104 | 0.0486 | 0.0175 | 0.896 | 0.290 | 0.284 | 0.273 |
| memory_continuous|train_compartment | 24 | 0.0275 | 0.0149 | 0.705 | 0.295 | 0.299 | 0.285 |
| memory_continuous|train_family | 40 | 0.0196 | 0.0189 | 0.861 | 0.362 | 0.395 | 0.392 |
| memory_continuous|train_fine | 24 | 0.0114 | 0.0124 | 0.844 | 0.291 | 0.308 | 0.303 |
| memory_continuous|val | 114 | 0.2315 | 0.0714 | 0.921 | 0.486 | 0.409 | 0.362 |
| none_boolean|train | 192 | 0.0353 | 0.0158 | 0.845 | 0.283 | 0.276 | 0.263 |
| none_boolean|train_any | 104 | 0.0486 | 0.0135 | 0.809 | 0.303 | 0.286 | 0.268 |
| none_boolean|train_compartment | 24 | 0.0275 | 0.0160 | 0.851 | 0.266 | 0.268 | 0.260 |
| none_boolean|train_family | 40 | 0.0196 | 0.0197 | 0.906 | 0.275 | 0.273 | 0.263 |
| none_boolean|train_fine | 24 | 0.0114 | 0.0195 | 0.856 | 0.185 | 0.212 | 0.226 |
| none_boolean|val | 114 | 0.2315 | 0.0351 | 0.841 | 0.322 | 0.257 | 0.221 |

## Validation errors per task

| head / task | GT area | predicted area | Dice | precision | recall | wrong sign | GT regions found | verdict |
|---|---|---|---|---|---|---|---|---|
| dcama_continuous|consolidation|appearance | 0.068 | 0.073 | 0.599 | 0.577 | 0.623 | 0.007 | 0.365 | partial overlap |
| dcama_continuous|consolidation|disappearance | 0.117 | 0.070 | 0.527 | 0.701 | 0.423 | 0.027 | 0.333 | partial overlap |
| dcama_continuous|fluid_overload|appearance | 0.285 | 0.175 | 0.656 | 0.861 | 0.529 | 0.000 | 0.388 | partial overlap |
| dcama_continuous|fluid_overload|disappearance | 0.298 | 0.182 | 0.607 | 0.801 | 0.489 | 0.000 | 0.468 | partial overlap |
| dcama_continuous|pleural_effusion|appearance | 0.306 | 0.029 | 0.153 | 0.873 | 0.084 | 0.001 | 0.158 | too small |
| dcama_continuous|pleural_effusion|disappearance | 0.337 | 0.132 | 0.410 | 0.727 | 0.286 | 0.055 | 0.264 | too small |
| dcama_continuous|pneumothorax|appearance | 0.283 | 0.044 | 0.154 | 0.573 | 0.089 | 0.292 | 0.167 | wrong sign |
| dcama_continuous|pneumothorax|disappearance | 0.194 | 0.066 | 0.318 | 0.623 | 0.214 | 0.042 | 0.172 | too small |
| dcama_mixed|consolidation|appearance | 0.068 | 0.080 | 0.588 | 0.545 | 0.637 | 0.021 | 0.397 | partial overlap |
| dcama_mixed|consolidation|disappearance | 0.117 | 0.083 | 0.560 | 0.675 | 0.479 | 0.020 | 0.311 | partial overlap |
| dcama_mixed|fluid_overload|appearance | 0.285 | 0.178 | 0.655 | 0.853 | 0.531 | 0.001 | 0.400 | partial overlap |
| dcama_mixed|fluid_overload|disappearance | 0.298 | 0.239 | 0.712 | 0.800 | 0.642 | 0.000 | 0.523 | partial overlap |
| dcama_mixed|pleural_effusion|appearance | 0.306 | 0.033 | 0.164 | 0.850 | 0.091 | 0.000 | 0.211 | too small |
| dcama_mixed|pleural_effusion|disappearance | 0.337 | 0.213 | 0.486 | 0.628 | 0.397 | 0.037 | 0.292 | partial overlap |
| dcama_mixed|pneumothorax|appearance | 0.283 | 0.031 | 0.146 | 0.750 | 0.081 | 0.133 | 0.182 | too small |
| dcama_mixed|pneumothorax|disappearance | 0.194 | 0.044 | 0.227 | 0.616 | 0.139 | 0.029 | 0.126 | too small |
| memory_continuous|consolidation|appearance | 0.068 | 0.064 | 0.646 | 0.665 | 0.629 | 0.006 | 0.365 | partial overlap |
| memory_continuous|consolidation|disappearance | 0.117 | 0.061 | 0.489 | 0.712 | 0.372 | 0.021 | 0.278 | too small |
| memory_continuous|fluid_overload|appearance | 0.285 | 0.143 | 0.610 | 0.912 | 0.458 | 0.005 | 0.271 | too small |
| memory_continuous|fluid_overload|disappearance | 0.298 | 0.121 | 0.470 | 0.810 | 0.331 | 0.000 | 0.385 | too small |
| memory_continuous|pleural_effusion|appearance | 0.306 | 0.024 | 0.132 | 0.895 | 0.071 | 0.000 | 0.158 | too small |
| memory_continuous|pleural_effusion|disappearance | 0.337 | 0.074 | 0.280 | 0.779 | 0.171 | 0.051 | 0.250 | too small |
| memory_continuous|pneumothorax|appearance | 0.283 | 0.033 | 0.098 | 0.470 | 0.055 | 0.408 | 0.106 | wrong sign |
| memory_continuous|pneumothorax|disappearance | 0.194 | 0.023 | 0.069 | 0.321 | 0.038 | 0.196 | 0.103 | partial overlap |
| none_boolean|consolidation|appearance | 0.068 | 0.035 | 0.542 | 0.803 | 0.409 | 0.032 | 0.222 | too small |
| none_boolean|consolidation|disappearance | 0.117 | 0.037 | 0.374 | 0.771 | 0.246 | 0.005 | 0.167 | too small |
| none_boolean|fluid_overload|appearance | 0.285 | 0.093 | 0.474 | 0.966 | 0.314 | 0.004 | 0.200 | too small |
| none_boolean|fluid_overload|disappearance | 0.298 | 0.048 | 0.253 | 0.915 | 0.147 | 0.000 | 0.193 | too small |
| none_boolean|pleural_effusion|appearance | 0.306 | 0.013 | 0.083 | 0.978 | 0.043 | 0.001 | 0.105 | too small |
| none_boolean|pleural_effusion|disappearance | 0.337 | 0.020 | 0.087 | 0.767 | 0.046 | 0.070 | 0.181 | too small |
| none_boolean|pneumothorax|appearance | 0.283 | 0.015 | 0.017 | 0.168 | 0.009 | 0.648 | 0.091 | wrong sign |
| none_boolean|pneumothorax|disappearance | 0.194 | 0.009 | 0.039 | 0.433 | 0.020 | 0.082 | 0.069 | partial overlap |

## Panels

Red = positive, blue = negative; lime = target outline (GT > 0.001). Supports show their label on the current image.

Training episodes (supports, query, target, predictions):

![training episodes](diagnose_episodes.png)

Validation tasks:

![validation tasks](diagnose_val_tasks.png)

First training / validation queries of the fsdiff (or first) head:

![examples](diagnose.png)
