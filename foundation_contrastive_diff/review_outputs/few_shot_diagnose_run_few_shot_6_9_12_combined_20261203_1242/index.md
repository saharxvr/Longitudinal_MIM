# Few-shot diagnose: run_few_shot_6_9_12_combined

Heads: dcama_continuous (best, epoch 15), dcama_mixed (best, epoch 15), fsdiff_mixed (best, epoch 12), memory_continuous (best, epoch 21), none_boolean (best, epoch 7). Training episodes: 48; validation: first query of each task, n = 4, exact supports.

## Training episodes vs validation (same heads)

Pooled signed Dice at several thresholds of |p(+) - p(-)| (0.5 = the selection threshold); act>.5 = fraction of pixels predicted changed; GT fg = fraction of target pixels.

| head / domain | images | GT fg | act>.5 | peak median | Dice@0.1 | Dice@0.3 | Dice@0.5 |
|---|---|---|---|---|---|---|---|
| dcama_continuous|train | 192 | 0.0178 | 0.0139 | 0.889 | 0.303 | 0.327 | 0.330 |
| dcama_continuous|train_any | 64 | 0.0322 | 0.0136 | 0.870 | 0.281 | 0.286 | 0.280 |
| dcama_continuous|train_compartment | 40 | 0.0158 | 0.0178 | 0.924 | 0.324 | 0.371 | 0.382 |
| dcama_continuous|train_family | 20 | 0.0116 | 0.0138 | 0.941 | 0.435 | 0.473 | 0.496 |
| dcama_continuous|train_fine | 68 | 0.0073 | 0.0120 | 0.888 | 0.276 | 0.313 | 0.326 |
| dcama_continuous|val | 114 | 0.2315 | 0.1807 | 0.963 | 0.599 | 0.604 | 0.577 |
| dcama_mixed|train | 192 | 0.0178 | 0.0135 | 0.897 | 0.275 | 0.303 | 0.306 |
| dcama_mixed|train_any | 64 | 0.0322 | 0.0139 | 0.890 | 0.231 | 0.242 | 0.240 |
| dcama_mixed|train_compartment | 40 | 0.0158 | 0.0152 | 0.914 | 0.312 | 0.358 | 0.359 |
| dcama_mixed|train_family | 20 | 0.0116 | 0.0163 | 0.942 | 0.405 | 0.462 | 0.478 |
| dcama_mixed|train_fine | 68 | 0.0073 | 0.0112 | 0.857 | 0.277 | 0.318 | 0.333 |
| dcama_mixed|val | 114 | 0.2315 | 0.1824 | 0.987 | 0.593 | 0.603 | 0.586 |
| fsdiff_mixed|train | 192 | 0.0178 | 0.0152 | 0.929 | 0.281 | 0.306 | 0.313 |
| fsdiff_mixed|train_any | 64 | 0.0322 | 0.0179 | 0.923 | 0.248 | 0.257 | 0.252 |
| fsdiff_mixed|train_compartment | 40 | 0.0158 | 0.0188 | 0.923 | 0.312 | 0.359 | 0.386 |
| fsdiff_mixed|train_family | 20 | 0.0116 | 0.0126 | 0.977 | 0.458 | 0.494 | 0.505 |
| fsdiff_mixed|train_fine | 68 | 0.0073 | 0.0111 | 0.926 | 0.262 | 0.299 | 0.317 |
| fsdiff_mixed|val | 114 | 0.2315 | 0.1672 | 0.962 | 0.534 | 0.516 | 0.484 |
| memory_continuous|train | 192 | 0.0178 | 0.0105 | 0.878 | 0.327 | 0.330 | 0.320 |
| memory_continuous|train_any | 64 | 0.0322 | 0.0137 | 0.895 | 0.307 | 0.302 | 0.288 |
| memory_continuous|train_compartment | 40 | 0.0158 | 0.0118 | 0.914 | 0.293 | 0.299 | 0.289 |
| memory_continuous|train_family | 20 | 0.0116 | 0.0113 | 0.907 | 0.515 | 0.556 | 0.569 |
| memory_continuous|train_fine | 68 | 0.0073 | 0.0065 | 0.736 | 0.336 | 0.343 | 0.334 |
| memory_continuous|val | 114 | 0.2315 | 0.1118 | 0.939 | 0.602 | 0.573 | 0.509 |
| none_boolean|train | 192 | 0.0178 | 0.0111 | 0.841 | 0.209 | 0.205 | 0.191 |
| none_boolean|train_any | 64 | 0.0322 | 0.0081 | 0.774 | 0.219 | 0.186 | 0.152 |
| none_boolean|train_compartment | 40 | 0.0158 | 0.0147 | 0.894 | 0.177 | 0.180 | 0.170 |
| none_boolean|train_family | 20 | 0.0116 | 0.0149 | 0.880 | 0.346 | 0.372 | 0.385 |
| none_boolean|train_fine | 68 | 0.0073 | 0.0107 | 0.870 | 0.170 | 0.196 | 0.209 |
| none_boolean|val | 114 | 0.2315 | 0.0326 | 0.816 | 0.304 | 0.248 | 0.208 |

## Validation errors per task

| head / task | GT area | predicted area | Dice | precision | recall | wrong sign | GT regions found | verdict |
|---|---|---|---|---|---|---|---|---|
| dcama_continuous|consolidation|appearance | 0.068 | 0.067 | 0.599 | 0.601 | 0.596 | 0.019 | 0.397 | partial overlap |
| dcama_continuous|consolidation|disappearance | 0.117 | 0.080 | 0.619 | 0.758 | 0.523 | 0.016 | 0.311 | partial overlap |
| dcama_continuous|fluid_overload|appearance | 0.285 | 0.184 | 0.664 | 0.846 | 0.546 | 0.001 | 0.447 | partial overlap |
| dcama_continuous|fluid_overload|disappearance | 0.298 | 0.297 | 0.767 | 0.768 | 0.767 | 0.000 | 0.688 | partial overlap |
| dcama_continuous|pleural_effusion|appearance | 0.306 | 0.155 | 0.390 | 0.579 | 0.294 | 0.061 | 0.500 | too small |
| dcama_continuous|pleural_effusion|disappearance | 0.337 | 0.361 | 0.568 | 0.549 | 0.589 | 0.047 | 0.375 | partial overlap |
| dcama_continuous|pneumothorax|appearance | 0.283 | 0.097 | 0.404 | 0.790 | 0.272 | 0.020 | 0.273 | too small |
| dcama_continuous|pneumothorax|disappearance | 0.194 | 0.159 | 0.412 | 0.458 | 0.375 | 0.019 | 0.230 | partial overlap |
| dcama_mixed|consolidation|appearance | 0.068 | 0.073 | 0.593 | 0.572 | 0.616 | 0.035 | 0.508 | partial overlap |
| dcama_mixed|consolidation|disappearance | 0.117 | 0.095 | 0.621 | 0.692 | 0.564 | 0.038 | 0.411 | partial overlap |
| dcama_mixed|fluid_overload|appearance | 0.285 | 0.227 | 0.718 | 0.809 | 0.645 | 0.001 | 0.482 | partial overlap |
| dcama_mixed|fluid_overload|disappearance | 0.298 | 0.307 | 0.758 | 0.747 | 0.769 | 0.000 | 0.661 | partial overlap |
| dcama_mixed|pleural_effusion|appearance | 0.306 | 0.162 | 0.446 | 0.644 | 0.341 | 0.038 | 0.368 | too small |
| dcama_mixed|pleural_effusion|disappearance | 0.337 | 0.342 | 0.592 | 0.587 | 0.597 | 0.025 | 0.389 | partial overlap |
| dcama_mixed|pneumothorax|appearance | 0.283 | 0.102 | 0.400 | 0.757 | 0.272 | 0.015 | 0.273 | too small |
| dcama_mixed|pneumothorax|disappearance | 0.194 | 0.114 | 0.302 | 0.408 | 0.240 | 0.028 | 0.161 | partial overlap |
| fsdiff_mixed|consolidation|appearance | 0.068 | 0.076 | 0.529 | 0.501 | 0.561 | 0.034 | 0.317 | partial overlap |
| fsdiff_mixed|consolidation|disappearance | 0.117 | 0.056 | 0.515 | 0.797 | 0.380 | 0.025 | 0.267 | too small |
| fsdiff_mixed|fluid_overload|appearance | 0.285 | 0.297 | 0.781 | 0.765 | 0.796 | 0.003 | 0.612 | partial overlap |
| fsdiff_mixed|fluid_overload|disappearance | 0.298 | 0.195 | 0.641 | 0.810 | 0.531 | 0.000 | 0.477 | partial overlap |
| fsdiff_mixed|pleural_effusion|appearance | 0.306 | 0.159 | 0.411 | 0.602 | 0.312 | 0.038 | 0.447 | too small |
| fsdiff_mixed|pleural_effusion|disappearance | 0.337 | 0.235 | 0.325 | 0.395 | 0.276 | 0.194 | 0.389 | partial overlap |
| fsdiff_mixed|pneumothorax|appearance | 0.283 | 0.157 | 0.444 | 0.622 | 0.345 | 0.048 | 0.303 | too small |
| fsdiff_mixed|pneumothorax|disappearance | 0.194 | 0.152 | 0.119 | 0.135 | 0.106 | 0.231 | 0.437 | wrong sign |
| memory_continuous|consolidation|appearance | 0.068 | 0.058 | 0.606 | 0.660 | 0.560 | 0.023 | 0.333 | partial overlap |
| memory_continuous|consolidation|disappearance | 0.117 | 0.070 | 0.565 | 0.749 | 0.453 | 0.016 | 0.322 | partial overlap |
| memory_continuous|fluid_overload|appearance | 0.285 | 0.162 | 0.646 | 0.891 | 0.507 | 0.001 | 0.435 | too small |
| memory_continuous|fluid_overload|disappearance | 0.298 | 0.192 | 0.656 | 0.837 | 0.539 | 0.000 | 0.486 | partial overlap |
| memory_continuous|pleural_effusion|appearance | 0.306 | 0.080 | 0.301 | 0.728 | 0.189 | 0.036 | 0.368 | too small |
| memory_continuous|pleural_effusion|disappearance | 0.337 | 0.174 | 0.498 | 0.732 | 0.378 | 0.042 | 0.361 | too small |
| memory_continuous|pneumothorax|appearance | 0.283 | 0.081 | 0.391 | 0.880 | 0.252 | 0.034 | 0.288 | too small |
| memory_continuous|pneumothorax|disappearance | 0.194 | 0.054 | 0.230 | 0.529 | 0.147 | 0.064 | 0.172 | too small |
| none_boolean|consolidation|appearance | 0.068 | 0.035 | 0.494 | 0.733 | 0.373 | 0.001 | 0.222 | too small |
| none_boolean|consolidation|disappearance | 0.117 | 0.031 | 0.294 | 0.697 | 0.186 | 0.006 | 0.211 | too small |
| none_boolean|fluid_overload|appearance | 0.285 | 0.088 | 0.449 | 0.950 | 0.294 | 0.012 | 0.224 | too small |
| none_boolean|fluid_overload|disappearance | 0.298 | 0.061 | 0.305 | 0.899 | 0.184 | 0.003 | 0.183 | too small |
| none_boolean|pleural_effusion|appearance | 0.306 | 0.007 | 0.041 | 0.867 | 0.021 | 0.051 | 0.079 | too small |
| none_boolean|pleural_effusion|disappearance | 0.337 | 0.013 | 0.065 | 0.888 | 0.034 | 0.045 | 0.125 | too small |
| none_boolean|pneumothorax|appearance | 0.283 | 0.004 | 0.005 | 0.155 | 0.002 | 0.230 | 0.045 | wrong sign |
| none_boolean|pneumothorax|disappearance | 0.194 | 0.006 | 0.023 | 0.366 | 0.012 | 0.122 | 0.069 | partial overlap |

## Panels

Red = positive, blue = negative; lime = target outline (GT > 0.001). Supports show their label on the current image.

Training episodes (supports, query, target, predictions):

![training episodes](diagnose_episodes.png)

Validation tasks:

![validation tasks](diagnose_val_tasks.png)

First training / validation queries of the fsdiff (or first) head:

![examples](diagnose.png)
