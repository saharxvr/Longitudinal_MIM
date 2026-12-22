# FSDiff on CheXTemporal gold (CheXpert images)

Setting: 577 scorable label rows (530 original order, 47 reversed Resolved-as-New) in 514 pair-findings, 71 patients, sources ['chexpert']. Boxes on the short512 canvas (verified by chextemporal_images). Supports: other patient folds (5 folds), one item per support patient, 10 support sets per (mission, fold, n), shared by every predictor. Measures per row on the evidence of the row's direction (max(+S, 0) for New / Worse, max(-S, 0) for Improved / Resolved) against the union of the row's current boxes; per row the mean over support draws, then the mean over rows; 95% CIs resample patients (1000). area = share of the image whose evidence exceeds the head's fixed threshold (r7_fsdiff 0.1, r7_fsdiff_n0 0.05, arm_a_supervised 0.4). Region F1 = our ICU F1 at that threshold: evidence regions > 250 px (at 512 x 512, scaled to the canvas) against the connected regions of the row's boxes, one-to-many with the ICU review's matching, region counts pooled over the rows per support draw, then the mean over draws (pixel Dice the same way); regions on other findings' changes count as false positives.

The measures follow the paper's grounding family but are provisional implementations (chextemporal_metrics) on progression-specific boxes and CheXpert images only: not a reproduction of the paper's numbers. For context only, fine-tuned Prog-JEPA (paper protocol, all sources, text prompts): pixel_auroc 0.540, pointing_accuracy 0.251, area_matched_iou 0.158, cnr 0.507.

Heads: r7_fsdiff = run_few_shot_6_9_12_run7_wide_empty:fsdiff (epoch 14)

## Original order, mission: the finding, both directions

| predictor | pixel AUROC | pointing | area-matched IoU | CNR | energy in box | area | region F1 | pixel Dice | rows | draw SD (AUROC) |
|---|---|---|---|---|---|---|---|---|---|---|
| r7_fsdiff, n=1 | 0.648 (0.632-0.664) | 0.319 (0.244-0.390) | 0.147 (0.116-0.177) | 0.448 (0.394-0.508) | 0.272 (0.200-0.341) | 0.049 (0.043-0.055) | 0.456 (0.420-0.490) | 0.185 | 530 | 0.004 |
| r7_fsdiff, n=2 | 0.654 (0.637-0.671) | 0.343 (0.256-0.424) | 0.160 (0.126-0.191) | 0.485 (0.429-0.551) | 0.290 (0.213-0.364) | 0.041 (0.035-0.048) | 0.471 (0.425-0.514) | 0.212 | 527 | 0.007 |
| r7_fsdiff, n=4 | 0.649 (0.629-0.667) | 0.351 (0.261-0.436) | 0.160 (0.124-0.195) | 0.517 (0.461-0.588) | 0.291 (0.210-0.369) | 0.043 (0.037-0.050) | 0.482 (0.428-0.534) | 0.224 | 521 | 0.013 |
| r7_fsdiff, n=8 | 0.643 (0.622-0.664) | 0.346 (0.262-0.423) | 0.160 (0.124-0.190) | 0.554 (0.477-0.642) | 0.279 (0.202-0.350) | 0.040 (0.035-0.048) | 0.472 (0.419-0.519) | 0.214 | 488 | 0.006 |
| r7_fsdiff_n0, n=0 | 0.636 (0.611-0.660) | 0.322 (0.241-0.397) | 0.159 (0.122-0.195) | 0.387 (0.343-0.445) | 0.287 (0.210-0.355) | 0.030 (0.025-0.035) | 0.431 (0.359-0.496) | 0.168 | 530 | - |
| arm_a_supervised, n=0 | 0.692 (0.664-0.724) | 0.335 (0.242-0.429) | 0.176 (0.127-0.222) | 0.687 (0.597-0.800) | 0.271 (0.191-0.343) | 0.101 (0.085-0.120) | 0.560 (0.488-0.620) | 0.299 | 530 | - |
| random point (box share) | 0.5 | 0.099 | | | | | | | | |

## Original order, mission: the finding, New / Worse only

| predictor | pixel AUROC | pointing | area-matched IoU | CNR | energy in box | area | region F1 | pixel Dice | rows | draw SD (AUROC) |
|---|---|---|---|---|---|---|---|---|---|---|
| r7_fsdiff, n=1 | 0.728 (0.707-0.751) | 0.396 (0.320-0.470) | 0.194 (0.158-0.231) | 0.588 (0.510-0.671) | 0.321 (0.245-0.398) | 0.073 (0.065-0.085) | 0.537 (0.496-0.580) | 0.243 | 320 | 0.016 |
| r7_fsdiff, n=2 | 0.763 (0.741-0.786) | 0.404 (0.323-0.485) | 0.210 (0.170-0.250) | 0.676 (0.580-0.780) | 0.323 (0.243-0.403) | 0.073 (0.065-0.085) | 0.555 (0.510-0.600) | 0.266 | 318 | 0.011 |
| r7_fsdiff, n=4 | 0.806 (0.788-0.827) | 0.429 (0.337-0.519) | 0.231 (0.182-0.279) | 0.763 (0.673-0.880) | 0.331 (0.244-0.416) | 0.078 (0.067-0.090) | 0.591 (0.533-0.644) | 0.336 | 312 | 0.013 |
| r7_fsdiff, n=8 | 0.823 (0.801-0.845) | 0.421 (0.332-0.513) | 0.231 (0.184-0.282) | 0.814 (0.687-0.941) | 0.318 (0.233-0.409) | 0.067 (0.059-0.078) | 0.593 (0.547-0.641) | 0.294 | 298 | 0.004 |
| r7_fsdiff_n0, n=0 | 0.661 (0.636-0.691) | 0.351 (0.270-0.430) | 0.173 (0.137-0.208) | 0.363 (0.312-0.439) | 0.319 (0.243-0.395) | 0.028 (0.022-0.034) | 0.439 (0.364-0.513) | 0.171 | 321 | - |
| arm_a_supervised, n=0 | 0.711 (0.674-0.754) | 0.348 (0.247-0.453) | 0.196 (0.143-0.249) | 0.753 (0.650-0.907) | 0.278 (0.199-0.357) | 0.107 (0.086-0.133) | 0.567 (0.489-0.644) | 0.309 | 321 | - |
| random point (box share) | 0.5 | 0.101 | | | | | | | | |

## Original order, mission: the finding, Improved / Resolved only

| predictor | pixel AUROC | pointing | area-matched IoU | CNR | energy in box | area | region F1 | pixel Dice | rows | draw SD (AUROC) |
|---|---|---|---|---|---|---|---|---|---|---|
| r7_fsdiff, n=1 | 0.736 (0.704-0.766) | 0.314 (0.217-0.407) | 0.172 (0.120-0.219) | 0.569 (0.482-0.661) | 0.265 (0.180-0.343) | 0.074 (0.063-0.086) | 0.530 (0.468-0.589) | 0.250 | 207 | 0.009 |
| r7_fsdiff, n=2 | 0.777 (0.748-0.803) | 0.311 (0.211-0.399) | 0.176 (0.123-0.224) | 0.587 (0.509-0.687) | 0.267 (0.180-0.341) | 0.069 (0.062-0.077) | 0.528 (0.458-0.583) | 0.252 | 202 | 0.008 |
| r7_fsdiff, n=4 | 0.812 (0.782-0.839) | 0.327 (0.211-0.427) | 0.185 (0.129-0.235) | 0.649 (0.545-0.795) | 0.265 (0.177-0.337) | 0.062 (0.055-0.070) | 0.528 (0.461-0.586) | 0.250 | 185 | 0.008 |
| r7_fsdiff, n=8 | 0.833 (0.803-0.860) | 0.330 (0.221-0.432) | 0.197 (0.134-0.254) | 0.652 (0.558-0.764) | 0.273 (0.177-0.358) | 0.055 (0.046-0.065) | 0.533 (0.452-0.595) | 0.224 | 166 | 0.003 |
| r7_fsdiff_n0, n=0 | 0.599 (0.548-0.638) | 0.277 (0.169-0.377) | 0.139 (0.090-0.182) | 0.423 (0.368-0.484) | 0.238 (0.154-0.313) | 0.032 (0.026-0.039) | 0.418 (0.321-0.501) | 0.163 | 209 | - |
| arm_a_supervised, n=0 | 0.663 (0.633-0.697) | 0.314 (0.212-0.405) | 0.144 (0.099-0.187) | 0.584 (0.493-0.699) | 0.259 (0.175-0.331) | 0.091 (0.073-0.114) | 0.548 (0.460-0.625) | 0.284 | 209 | - |
| random point (box share) | 0.5 | 0.096 | | | | | | | | |

## Reversed order, mission: the finding, both directions

| predictor | pixel AUROC | pointing | area-matched IoU | CNR | energy in box | area | region F1 | pixel Dice | rows | draw SD (AUROC) |
|---|---|---|---|---|---|---|---|---|---|---|
| r7_fsdiff, n=1 | 0.674 (0.612-0.715) | 0.196 (0.111-0.346) | 0.108 (0.065-0.188) | 0.507 (0.404-0.650) | 0.164 (0.096-0.295) | 0.063 (0.048-0.072) | 0.399 (0.324-0.517) | 0.187 | 47 | 0.030 |
| r7_fsdiff, n=2 | 0.672 (0.613-0.733) | 0.229 (0.147-0.383) | 0.131 (0.079-0.229) | 0.521 (0.426-0.698) | 0.186 (0.108-0.336) | 0.038 (0.024-0.063) | 0.352 (0.240-0.514) | 0.303 | 47 | 0.029 |
| r7_fsdiff, n=4 | 0.660 (0.601-0.725) | 0.230 (0.131-0.400) | 0.124 (0.072-0.215) | 0.569 (0.453-0.779) | 0.160 (0.087-0.290) | 0.034 (0.022-0.055) | 0.342 (0.235-0.479) | 0.260 | 46 | 0.023 |
| r7_fsdiff, n=8 | 0.642 (0.570-0.710) | 0.232 (0.135-0.394) | 0.128 (0.072-0.225) | 0.596 (0.475-0.781) | 0.165 (0.088-0.306) | 0.031 (0.017-0.057) | 0.323 (0.184-0.509) | 0.276 | 45 | 0.021 |
| r7_fsdiff_n0, n=0 | 0.638 (0.577-0.741) | 0.170 (0.087-0.310) | 0.111 (0.055-0.216) | 0.373 (0.280-0.582) | 0.172 (0.087-0.326) | 0.024 (0.014-0.041) | 0.312 (0.192-0.472) | 0.208 | 47 | - |
| arm_a_supervised, n=0 | 0.682 (0.622-0.750) | 0.260 (0.143-0.455) | 0.126 (0.065-0.247) | 0.638 (0.438-0.983) | 0.124 (0.067-0.244) | 0.096 (0.063-0.148) | 0.396 (0.286-0.549) | 0.299 | 47 | - |
| random point (box share) | 0.5 | 0.049 | | | | | | | | |

## Reversed order, mission: the finding, New / Worse only

| predictor | pixel AUROC | pointing | area-matched IoU | CNR | energy in box | area | region F1 | pixel Dice | rows | draw SD (AUROC) |
|---|---|---|---|---|---|---|---|---|---|---|
| r7_fsdiff, n=1 | 0.697 (0.636-0.753) | 0.211 (0.121-0.376) | 0.130 (0.079-0.221) | 0.575 (0.461-0.753) | 0.172 (0.102-0.305) | 0.060 (0.047-0.079) | 0.388 (0.298-0.527) | 0.260 | 47 | 0.019 |
| r7_fsdiff, n=2 | 0.729 (0.679-0.786) | 0.208 (0.124-0.360) | 0.139 (0.084-0.239) | 0.630 (0.512-0.804) | 0.182 (0.109-0.322) | 0.057 (0.044-0.078) | 0.403 (0.328-0.524) | 0.277 | 47 | 0.020 |
| r7_fsdiff, n=4 | 0.764 (0.707-0.813) | 0.237 (0.147-0.398) | 0.143 (0.080-0.263) | 0.682 (0.560-0.933) | 0.172 (0.096-0.319) | 0.061 (0.044-0.094) | 0.403 (0.311-0.549) | 0.314 | 45 | 0.026 |
| r7_fsdiff, n=8 | 0.795 (0.740-0.838) | 0.251 (0.133-0.478) | 0.154 (0.086-0.278) | 0.767 (0.623-1.032) | 0.173 (0.092-0.320) | 0.058 (0.039-0.094) | 0.411 (0.317-0.568) | 0.319 | 45 | 0.016 |
| r7_fsdiff_n0, n=0 | 0.638 (0.577-0.741) | 0.170 (0.087-0.310) | 0.111 (0.055-0.216) | 0.373 (0.280-0.582) | 0.172 (0.087-0.326) | 0.024 (0.014-0.041) | 0.312 (0.192-0.472) | 0.208 | 47 | - |
| arm_a_supervised, n=0 | 0.682 (0.622-0.750) | 0.260 (0.143-0.455) | 0.126 (0.065-0.247) | 0.638 (0.438-0.983) | 0.124 (0.067-0.244) | 0.096 (0.063-0.148) | 0.396 (0.286-0.549) | 0.299 | 47 | - |
| random point (box share) | 0.5 | 0.049 | | | | | | | | |

## Paired differences (original order, same rows, 95% CI)

| comparison | pixel_auroc | pointing_accuracy | area_matched_iou | cnr | energy_in_box | region F1 |
|---|---|---|---|---|---|---|
| r7_fsdiff, n=1 - r7_fsdiff_n0 | +0.012 (-0.010 to +0.035) | -0.003 (-0.037 to +0.029) | -0.012 (-0.024 to +0.001) | +0.062 (+0.025 to +0.107) | -0.015 (-0.035 to +0.006) | +0.025 (-0.022 to +0.072) |
| r7_fsdiff, n=1 - arm_a_supervised | -0.044 (-0.079 to -0.009) | -0.016 (-0.071 to +0.036) | -0.029 (-0.056 to -0.003) | -0.238 (-0.332 to -0.152) | +0.003 (-0.027 to +0.029) | -0.104 (-0.156 to -0.046) |
| r7_fsdiff, n=1: direction - main | +0.083 (+0.072 to +0.094) | +0.045 (+0.027 to +0.062) | +0.038 (+0.026 to +0.048) | +0.131 (+0.099 to +0.166) | +0.026 (+0.015 to +0.039) | +0.078 (+0.058 to +0.099) |
| r7_fsdiff, n=2 - r7_fsdiff_n0 | +0.019 (-0.000 to +0.038) | +0.024 (-0.007 to +0.051) | -0.000 (-0.009 to +0.010) | +0.098 (+0.063 to +0.142) | +0.003 (-0.014 to +0.021) | +0.042 (+0.007 to +0.082) |
| r7_fsdiff, n=2 - arm_a_supervised | -0.038 (-0.072 to -0.003) | +0.007 (-0.044 to +0.054) | -0.017 (-0.041 to +0.006) | -0.203 (-0.294 to -0.123) | +0.020 (-0.008 to +0.045) | -0.090 (-0.138 to -0.038) |
| r7_fsdiff, n=2: direction - main | +0.113 (+0.099 to +0.128) | +0.024 (+0.008 to +0.039) | +0.037 (+0.024 to +0.048) | +0.153 (+0.111 to +0.193) | +0.011 (+0.003 to +0.020) | +0.073 (+0.060 to +0.088) |
| r7_fsdiff, n=4 - r7_fsdiff_n0 | +0.013 (-0.007 to +0.031) | +0.032 (+0.002 to +0.064) | -0.000 (-0.008 to +0.010) | +0.130 (+0.090 to +0.183) | +0.002 (-0.016 to +0.023) | +0.051 (+0.021 to +0.085) |
| r7_fsdiff, n=4 - arm_a_supervised | -0.043 (-0.079 to -0.008) | +0.014 (-0.035 to +0.058) | -0.016 (-0.039 to +0.005) | -0.172 (-0.265 to -0.093) | +0.022 (-0.006 to +0.048) | -0.079 (-0.127 to -0.026) |
| r7_fsdiff, n=4: direction - main | +0.158 (+0.143 to +0.178) | +0.044 (+0.027 to +0.059) | +0.054 (+0.037 to +0.069) | +0.204 (+0.167 to +0.253) | +0.018 (+0.010 to +0.027) | +0.087 (+0.069 to +0.103) |
| r7_fsdiff, n=8 - r7_fsdiff_n0 | +0.008 (-0.008 to +0.022) | +0.045 (+0.018 to +0.080) | +0.006 (-0.002 to +0.015) | +0.163 (+0.108 to +0.233) | +0.006 (-0.009 to +0.024) | +0.060 (+0.024 to +0.097) |
| r7_fsdiff, n=8 - arm_a_supervised | -0.050 (-0.090 to -0.019) | +0.021 (-0.034 to +0.070) | -0.010 (-0.037 to +0.014) | -0.146 (-0.258 to -0.056) | +0.021 (-0.007 to +0.047) | -0.086 (-0.142 to -0.040) |
| r7_fsdiff, n=8: direction - main | +0.184 (+0.167 to +0.210) | +0.035 (+0.014 to +0.051) | +0.056 (+0.039 to +0.073) | +0.217 (+0.172 to +0.276) | +0.014 (+0.004 to +0.024) | +0.094 (+0.075 to +0.120) |

## Controls at n = 4 (control - real supports, same rows)

| head and control | pixel_auroc | pointing_accuracy | area_matched_iou | cnr | energy_in_box | region F1 |
|---|---|---|---|---|---|---|
| r7_fsdiff|wrong_finding | 0.643 (0.625-0.660); -0.006 (-0.014 to +0.003) | 0.305 (0.227-0.378); -0.046 (-0.068 to -0.026) | 0.147 (0.114-0.178); -0.013 (-0.019 to -0.008) | 0.450 (0.399-0.503); -0.066 (-0.102 to -0.041) | 0.261 (0.190-0.331); -0.029 (-0.042 to -0.018) | 0.442 (0.386-0.494); -0.040 (-0.064 to -0.016) |
| r7_fsdiff|shuffled_masks | 0.633 (0.613-0.652); -0.016 (-0.022 to -0.010) | 0.303 (0.224-0.379); -0.048 (-0.071 to -0.030) | 0.141 (0.109-0.173); -0.019 (-0.026 to -0.013) | 0.449 (0.401-0.499); -0.068 (-0.101 to -0.044) | 0.259 (0.185-0.330); -0.032 (-0.045 to -0.021) | 0.442 (0.391-0.494); -0.040 (-0.059 to -0.024) |

## r7_fsdiff, n=4: by finding and by progression (original order, both directions)

| group | pixel AUROC | pointing (random) | area-matched IoU | region F1 | rows |
|---|---|---|---|---|---|
| atelectasis | 0.621 | 0.289 (0.067) | 0.119 | 0.409 | 62 |
| cardiomegaly | 0.682 | 0.788 (0.228) | 0.313 | 0.923 | 14 |
| consolidation | 0.694 | 0.458 (0.115) | 0.231 | 0.603 | 41 |
| enlarged cardiomediastinum | 0.751 | 0.400 (0.146) | 0.214 | 0.783 | 5 |
| lung lesion | 0.651 | 0.800 (0.275) | 0.253 | 0.631 | 5 |
| lung opacity | 0.671 | 0.413 (0.117) | 0.194 | 0.538 | 202 |
| pleural effusion | 0.608 | 0.221 (0.079) | 0.104 | 0.334 | 153 |
| pneumonia | 0.802 | 0.760 (0.101) | 0.313 | 0.746 | 10 |
| pneumothorax | 0.622 | 0.152 (0.027) | 0.065 | 0.256 | 29 |
| Improved | 0.622 | 0.296 (0.098) | 0.134 | 0.450 | 197 |
| New | 0.719 | 0.362 (0.087) | 0.193 | 0.549 | 95 |
| Resolved | 0.573 | 0.214 (0.038) | 0.064 | 0.213 | 7 |
| Worse | 0.645 | 0.399 (0.107) | 0.173 | 0.486 | 222 |
| finding macro | 0.678 | 0.476 | 0.201 | | |

## r7_fsdiff_n0, n=0: by finding and by progression (original order, both directions)

| group | pixel AUROC | pointing (random) | area-matched IoU | region F1 | rows |
|---|---|---|---|---|---|
| atelectasis | 0.620 | 0.223 (0.067) | 0.109 | 0.317 | 62 |
| cardiomegaly | 0.617 | 0.357 (0.228) | 0.240 | 0.812 | 14 |
| consolidation | 0.698 | 0.390 (0.115) | 0.236 | 0.532 | 41 |
| enlarged cardiomediastinum | 0.461 | 0.500 (0.152) | 0.143 | 0.364 | 8 |
| lung lesion | 0.683 | 0.648 (0.220) | 0.232 | 0.588 | 7 |
| lung opacity | 0.674 | 0.422 (0.117) | 0.210 | 0.523 | 202 |
| pleural effusion | 0.584 | 0.176 (0.079) | 0.092 | 0.283 | 153 |
| pleural other | 0.715 | 0.500 (0.048) | 0.060 | 0.500 | 4 |
| pneumonia | 0.811 | 0.800 (0.101) | 0.354 | 0.714 | 10 |
| pneumothorax | 0.570 | 0.172 (0.027) | 0.056 | 0.246 | 29 |
| Improved | 0.605 | 0.281 (0.098) | 0.141 | 0.425 | 202 |
| New | 0.726 | 0.348 (0.086) | 0.195 | 0.482 | 97 |
| Resolved | 0.411 | 0.143 (0.038) | 0.072 | 0.154 | 7 |
| Worse | 0.633 | 0.353 (0.107) | 0.163 | 0.419 | 224 |
| finding macro | 0.643 | 0.419 | 0.173 | | |

## arm_a_supervised, n=0: by finding and by progression (original order, both directions)

| group | pixel AUROC | pointing (random) | area-matched IoU | region F1 | rows |
|---|---|---|---|---|---|
| atelectasis | 0.668 | 0.230 (0.067) | 0.118 | 0.438 | 62 |
| cardiomegaly | 0.736 | 0.649 (0.228) | 0.327 | 0.633 | 14 |
| consolidation | 0.705 | 0.366 (0.115) | 0.203 | 0.520 | 41 |
| enlarged cardiomediastinum | 0.592 | 0.250 (0.152) | 0.148 | 0.650 | 8 |
| lung lesion | 0.748 | 0.429 (0.220) | 0.317 | 0.722 | 7 |
| lung opacity | 0.733 | 0.405 (0.117) | 0.218 | 0.652 | 202 |
| pleural effusion | 0.669 | 0.286 (0.079) | 0.140 | 0.533 | 153 |
| pleural other | 0.696 | 0.250 (0.048) | 0.113 | 0.000 | 4 |
| pneumonia | 0.631 | 0.442 (0.101) | 0.222 | 0.500 | 10 |
| pneumothorax | 0.580 | 0.110 (0.027) | 0.048 | 0.160 | 29 |
| Improved | 0.664 | 0.315 (0.098) | 0.145 | 0.555 | 202 |
| New | 0.710 | 0.344 (0.086) | 0.188 | 0.574 | 97 |
| Resolved | 0.638 | 0.286 (0.038) | 0.119 | 0.308 | 7 |
| Worse | 0.711 | 0.350 (0.107) | 0.199 | 0.564 | 224 |
| finding macro | 0.676 | 0.342 | 0.185 | | |

## Support sizes not available

(mission, finding, n): number of query folds without enough support patients: ('+', 'cardiomegaly', 8) x3; ('+', 'enlarged cardiomediastinum', 1) x1; ('+', 'enlarged cardiomediastinum', 2) x1; ('+', 'enlarged cardiomediastinum', 4) x1; ('+', 'enlarged cardiomediastinum', 8) x1; ('+', 'lung lesion', 4) x3; ('+', 'lung lesion', 8) x3; ('+', 'pleural other', 2) x2; ('+', 'pleural other', 4) x2; ('+', 'pleural other', 8) x2; ('+', 'pneumonia', 4) x1; ('+', 'pneumonia', 8) x4; ('-', 'cardiomegaly', 2) x1; ('-', 'cardiomegaly', 4) x2; ('-', 'cardiomegaly', 8) x2; ('-', 'consolidation', 8) x2; ('-', 'enlarged cardiomediastinum', 4) x1; ('-', 'enlarged cardiomediastinum', 8) x4; ('-', 'lung lesion', 2) x2; ('-', 'lung lesion', 4) x2; ('-', 'lung lesion', 8) x2; ('-', 'pleural other', 1) x1; ('-', 'pleural other', 2) x1; ('-', 'pleural other', 4) x1; ('-', 'pleural other', 8) x1; ('-', 'pneumonia', 4) x2; ('-', 'pneumonia', 8) x3; ('-', 'pneumothorax', 4) x1; ('-', 'pneumothorax', 8) x4; ('main', 'cardiomegaly', 8) x2; ('main', 'enlarged cardiomediastinum', 4) x1; ('main', 'enlarged cardiomediastinum', 8) x4; ('main', 'lung lesion', 4) x1; ('main', 'lung lesion', 8) x4; ('main', 'pleural other', 2) x1; ('main', 'pleural other', 4) x2; ('main', 'pleural other', 8) x2; ('main', 'pneumonia', 8) x4

Undefined CNR / energy-in-box (zero variance or constant map): {'cnr': 40, 'energy_in_box': 40}

![By support size](by_n.png)
