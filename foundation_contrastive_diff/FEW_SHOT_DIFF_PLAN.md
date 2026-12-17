# Few-shot signed change heatmaps (FSDiff) on frozen RAD-DINO blocks 6/9/12

Status (2026-12-02): **combined run 3-5 finished (28 epochs, ~58 min/epoch); run 6 next (section 4.6).**
Corpus: 29,552 scenes from 1,847 train CTs
(1,321 patients), 52,987 changes (44,763 realized), 56 families (35 T1 + 21 T2), 500-1,155 changes each.
Benchmark (RTX 4090): n_max 64 fits (8.4 GB peak), bf16 token cosine >= 0.9998. Run 1 (CE only) was
stopped after 2 epochs: hedged maps (see section 3, Loss). Run 2 (CE + Dice, density sign, 28 epochs,
~37 min/epoch) best synthetic selection score (task-macro Dice, n 1/4/16): memory 0.493 (epoch 16),
fsdiff 0.485 (22), dcama 0.484 (12), universeg 0.409, alpnet 0.380, tasktoken 0.368, panet 0.263,
none 0.200. The top three are within selection noise; every arm scores ~0 on both pneumothorax tasks
(sign reversed, section 4.4). Train Dice plateaued at epochs 23-25 (fsdiff 0.42, none 0.26) as the
learning rate decayed. Run 2 ICU review (exploratory, n = 16, consensus supports): fsdiff 0.336 one-to-many
vs arm A 0.506, supports +0.05 over fsdiff's n = 0 (section 4.6). Combined run 3-5 (semantic sign, 10 heads)
best selection scores: dcama mixed 0.553, continuous 0.545, boolean 0.527 (all epoch 15), memory mixed 0.496,
boolean 0.474, continuous 0.461, fsdiff mixed 0.462, continuous 0.452, boolean 0.443, none 0.213. Validation
peaked at epochs 11-15 and fell ~0.05 by epoch 28 while train Dice kept rising (mean of epochs 21-28: dcama
continuous 0.487, boolean 0.471, mixed 0.466; memory_boolean fell to ~0.27). Continuous / mixed labels beat
boolean for every arm, also with ellipse supports. The boolean heads vs run 2 (sign fix alone) are mixed:
dcama +0.04, fsdiff -0.04, memory -0.02 (best vs best). Head reported first (best synthetic head of runs 3-5,
section 6): dcama_mixed. No fixed primary ICU result since 2026-12-02: ICU settings may be chosen, and are
reported with their cross-validated F1 (section 6). Run 2 support study: union (>= 1 of 5) and Nitzan's
supports beat consensus by +0.06-0.12 for every head (best: 0.423 vs arm A 0.507); no reader adaptation.
Run 6 (2026-12-03): synthetic best 0.41-0.43; ICU 0.24-0.28 even with the support setting chosen on ICU.
ICU breakdown (2026-12-03, union supports, n = 16, threshold chosen on ICU and cross-validated): run 2
fsdiff / memory 0.438 / 0.441 vs arm A 0.519 (about -0.08, CI reaching 0); combined boolean heads 0.36-0.40;
run 6 0.35-0.37. The few-shot heads want low thresholds (0.05-0.5; arm A 0.6). Runs 3-6 cut F1 on resolving
(negative) findings; run 6's coarse labels gave faint maps. Label-convention audit (2026-12-03): runs 3-6
switched the label convention by tier (T1 by density, T2 by meaning), so their compartment / any missions mixed
brightening and darkening labels (section 4.7).
Next: run 7 with "pure missions" labels (every change by appearance / disappearance, missions split by
appearance direction, two-sided changes as distractors) on run 2's recipe (exact labels, boolean heads) with EMA,
empty supports from no-change pairs, larger generic changes and the near-pathology T2near families (section
4.7), optionally run 7 without T2near; few-shot heads reported at their cross-validated threshold.
Run 7 (finished 2026-12-05, best epoch 14 for every head; `review_outputs/few_shot_icu_breakdown_20261205_1904`,
union supports, n = 16, threshold chosen on ICU and cross-validated, paired with arm A choosing the same way):
dcama 0.521 (+0.002 vs arm A, CI -0.057 to +0.076), fsdiff 0.493 (-0.026, CI -0.098 to +0.054), memory 0.488
(-0.031, CI -0.084 to +0.052): every head matches arm A (the "good" band of section 6), +0.05 to +0.13 over
run 2. F1 on resolving findings kept (0.37-0.41), sign agreement in the marks 0.83-0.87 (run 2 0.77-0.79).
dcama's chosen threshold (0.05) scores 29% of the image, like the fixed both-lungs map (0.447 at 28%); fsdiff
reaches 0.50 at 10.5% (arm A 0.519 at 12.5%). Validation: pneumothorax 0.52-0.57 (run 2 0.06-0.19), the
other tasks unchanged. Not covered by the cross-validation: run 7's design used ICU results (section 4.6).
Rerun with patient-separated supports (2026-12-06, `review_outputs/few_shot_icu_breakdown_20261206_1814`): run 7
dcama 0.518 (-0.002 vs arm A, CI -0.071 to +0.062), memory 0.499, fsdiff 0.476; thresholds chosen on synthetic
validation: fsdiff 0.488 vs arm A 0.482. Without T2near (same recipe): ICU 0.443-0.478, synthetic validation the
same as run 7; T2near adds +0.03 to +0.06 per pair on ICU (paired, patient bootstrap, every CI above 0). Union
supports with both signs (majority_1, split_1): +0.001 to +0.007 at 0.75; consensus supports -0.11 to -0.14.
Declared 2026-12-16: the support-retrieval study (section 6: which pairs become the supports; a CPU check on frozen
RAD-DINO features found the CLS difference retrieves pairs with the same direction of change and the current image's CLS
pairs marked in similar places, together +0.03 to +0.08 label match over random of a possible +0.24 to +0.39), and
run 7 with ellipse labels (section 4.8: every label an ellipse on run 7's recipe, the clean ellipse-training test).
Change types are named Generic edits / Wide generic edits / Finding mimics / Near-validation mimics in text and
reports (section 4.2); the codes T1 / T1wide / T2 / T2near stay in code, configs and corpora.
The run order is in section 9.
Commands are in [configs/README.md](configs/README.md#few-shot-fsdiff-pipeline).

## 1. Question and design

Given a query pair (prior, current) and a support set of `n` pairs with signed GT maps that all
show the same kind of change (the "mission"), predict the signed heatmap of that mission in
the query. `n` ranges over 0-64 at test time. The training support size is the largest of
64/32/16 that passes the GPU benchmark. The backbone is frozen.

- Backbone: RAD-DINO, blocks 6/9/12, frozen final LayerNorm, concatenated
  (2304-d, 37x37, own-depth CLS), the same features as arm A.
- Training data: new synthetic 3D-CT "supervoxel change" scenes from train-split patients only.
  The changes are arbitrary regions and anatomy-based edits (section 4).
- Episodes are selective: support and query share one task. Queries also contain changes of
  other types that must not be marked (VECD-style).
- Validation: existing synthetic pathology pairs (consolidation / effusion / pneumothorax /
  fluid overload x direction). These are never generated for training, so they test unseen tasks
  (from run 7 the training also has near-pathology families that resemble them; section 4.7).
- Test: ICU-100, with support sets drawn from the other pairs (patient-group-disjoint).
  - Support GT: clinician consensus (>=3/5) as the reference format; >= k of 5, votes and each reader
    alone in the support-format study.
  - n in {1,2,4,8,16,32,64}, 10 draws per n, with draw SD and a pair-bootstrap 95% CI.
- ICU is a reused cohort and also serves for development (no fixed primary result, decided 2026-12-02):
  the support format and n may be chosen on it, reported with their cross-validated F1 (section 6).
  Heads and epochs are chosen on synthetic validation.

## 2. State of the art: how few-shot methods do this

### 2.1 Few-shot / in-context segmentation families

| Family | Representative work | Mechanism | Used here as |
|---|---|---|---|
| Prototypes | PANet (Wang, ICCV'19), PFENet | Masked-average class prototypes; cosine to query; PANet prototype-alignment (PAR) loss | `panet` arm (+PAR), training-free `prototype` |
| Superpixel self-supervised FSS (medical) | SSL-ALPNet (Ouyang, ECCV'20/TMI'22), ADNet (Hansen, MedIA'22) | Episodic training on superpixel/supervoxel pseudo-labels; adaptive local prototypes | Our training data lifts this idea to *changes*; `alpnet` arm |
| Dense correlation / label attention | HSNet (ICCV'21), DCAMA (Shi, ECCV'22) | Query x support pixel attention; DCAMA aggregates the support **mask** as attention values (fg and bg) | `dcama` arm, FSDiff branch M1, training-free `knn` |
| In-context universal medical | UniverSeg (Butoi, ICCV'23), Tyche (CVPR'24), MultiverSeg (ICCV'25), Neuralizer (CVPR'23) | CrossBlock query/support interaction averaged over supports; any n; synthetic tasks and task augmentation gave the largest gain; Dice rises steeply 1->16 then saturates; ensembling over support draws helps most at small n | `universeg` arm; log-uniform n curriculum; 10-draw ensemble |
| Visual in-context generalists | Painter (CVPR'23), SegGPT (ICCV'23); prompt selection (Zhang et al., NeurIPS'23) | Retrieving similar prompts helps | ICU retrieval-support arm |
| Training-free on frozen foundations | Matcher (ICLR'24), PerSAM (ICLR'24), No-Time-To-Train (2025), FSSDINO (2026) | Dense matching / prototypes of frozen features | `training_free_prototype`, `training_free_knn` |
| Set conditioning | Set Transformer (PMA/ISAB), FiLM, SAM 2 memory attention | Permutation-invariant set pooling; task-conditioned decoder; memory bank | FSDiff branches M2 and M4 |

### 2.2 Few-shot *change* detection

No benchmark or SOTA exists for few-shot, mask-supported, **signed longitudinal** change maps
(CXR or otherwise). The closest work:

- **VECD**, "Show Me the Change You Want: Visual Example-Guided Change Detection"
  ([arXiv 2611.33756](https://arxiv.org/html/2611.33756v1), Nov 2026).
  - Frozen CLIP + DINOv2. The example pair gives a change profile that selects matching
    query changes.
  - Trained on selective multi-change scenes, with an empty mask when the change is absent.
  - Tested on held-out attribute families.
  - VECD uses unannotated examples; we have support masks, which is a stronger signal.
- **AnyChange** (Zheng, NeurIPS'24): training-free bitemporal SAM latent matching plus a
  one-click "point query" for a change of interest.
- Remote-sensing few-shot change detection (IEEE 2025/2026): prototype/meta-learning
  episodes for binary change.
- Frozen-feature change heads (Lin et al. 2024): the lineage of arm A.
- Synthetic change data from single images: STAR/ChangeStar (ICCV'21), Changen (ICCV'23),
  CutPaste, DRAEM, AnatPaste.

FSDiff is therefore "UniverSeg/DCAMA for pairs". It is trained like SSL-ALPNet on
pseudo-changes, with VECD-style selective episodes. Each SOTA family is re-implemented as a
comparator on the same pair encoder, decoder, episodes and update budget.

## 3. Model ([models/few_shot_head.py](models/few_shot_head.py))

```
frozen RAD-DINO 6/9/12 tokens (2304-d, 37x37) for every query and support image
pair encoder (shared): 1x1 conv 2304->96, 2x bidirectional cross-attention,
                       z = MLP([cur-pri, cur, pri])
support labels: signed GT -> (unchanged, positive, negative) fractions per 37x37 cell
matching (permutation invariant over supports, any n, n = 0 -> learned null context):
  M1 DCAMA label attention   Q=z_q, K=z_s(+pos), V=support label fractions   (SDPA)
  M2 memory attention (2x)   Q=z_q, K=z_s(+pos), V=z_s+label embedding
  M3 prototypes              global + ALPNet local (unchanged/positive/negative) cosine maps
  M4 task tokens             per-support PMA -> set self-attention -> mean -> FiLM
fuse [z_q, M1, M2, M3] -> 96 ch -> FiLM(M4) -> existing three-class DPT decoder (512x512)
signed map = p(positive) - p(negative); CLS difference feeds the decoder as in arm A
```

- Variants on the identical encoder and decoder:
  - `fsdiff` (M1-M4), 2.98M parameters
  - `dcama` (M1), 2.51M
  - `memory` (M2 only), 2.72M
  - `panet` (global prototypes + PAR), 2.36M
  - `alpnet` (global + local prototypes), 2.36M
  - `tasktoken` (M4 only: task tokens -> FiLM, no spatial matching), 2.58M
  - `universeg` (CrossBlocks), 2.77M
  - `none` (no supports), 2.35M
  - Arm A has 2.31M.
  - Every mechanism therefore has a single-mechanism arm (M1 dcama, M2 memory, M3 panet/alpnet,
    M4 tasktoken). Leave-one-out arms (fsdiff minus one mechanism) are left for later, if fsdiff wins.
- Loss: three-class CE (arm A recipe) at GT cutoff 0.001, plus a batch soft Dice on the positive and
  negative classes (`w_dice: 1`, as the arm A `ce_dice` runs). Campus run 1 used CE only: the training
  targets cover ~1.7% of the image (0.8% for fine tasks) and half the queries contain distractors that
  must stay background, so the heads hedged (p(+) - p(-) mostly below 0.5). After 2 epochs, Dice at
  the 0.5 selection threshold was ~0-0.3 while Dice at 0.05-0.1 was up to ~0.5 (`diagnose_few_shot`).
  Ignored pixels: opposite-sign overlaps between the task change and distractors. Two auxiliary terms:
  - 0.1 x soft CE of an "all changes" token head (VECD L_change);
  - PAR for `panet`.
- Not implemented from the earlier sketch: time-role embeddings (the `[cur-pri, cur, pri]`
  mixing carries the direction instead).

## 4. Training data ([data_generation/](data_generation/))

### 4.1 Rendering and GT

- [supervoxel_render.py](data_generation/supervoxel_render.py) reproduces the existing DRR
  pipeline:
  - crop to the lungs;
  - rotate about the volume centre;
  - crop to the rotated lung box (ext 7);
  - ray-sum of HU+1000 along AP;
  - resize to 512 with antialiasing;
  - save the raw projection, which is min-max normalized at load time.
- Projection and rotation are linear, so each change's HU delta is projected separately. Its GT
  is `sign x P(delta) / max(P(base) x lung footprint)`. This is the linearized
  `calculate_diff_map`, with the same 0.015 and >50-pixel cleanup. The GT therefore matches
  the images exactly, per change.
- The prior is rendered at an independent angle. Nuisance enters only the prior render and the
  shared current/registered base, never the GT:
  - inspiration depth (both domes + lung density);
  - existing `ExternalDevices`;
  - angle.
- Tests check projection linearity and that the GT sign follows the timepoint.
- The rotation acts on voxel offsets, exactly like the existing generator, so training and
  validation DRRs share the same geometry. This is a rigid rotation only for near-isotropic CTs;
  the campus cohort is filtered to spacing <= 1 mm on every axis.

### 4.2 Change catalog ([supervoxel_tasks.py](data_generation/supervoxel_tasks.py))

- Inputs: only the existing segmentations (lungs = 5 lobes, heart, bronchi, lung vessels) and
  HU-derived compartments. No TotalSegmentator (user decision).
- HU-derived compartments: body, bone, subcutaneous fat, mediastinum, sub-diaphragm, chest wall,
  pleural rim, fissures, hila.
- Supervoxels: 3D SLIC, computed once per CT and cached. Regions are random connected supervoxel
  unions (70%) or smooth-noise blobs (30%), with log-uniform size.
- T1 regions have radius 3-18% of the lung scale (about 7-45 mm; texture 6-20%). A T1 change has
  1, 2 or 3 separate regions with p = 0.5 / 0.3 / 0.2 (mean 1.7, matching the 1.7 regions per
  ICU clinician annotation). All regions share the mechanism and its direction (density sign,
  replacement tissue, texture kind), so the change is still a single task. Lung density changes
  reach +950 HU, i.e. a region can become fully soft tissue. Large lung opacities resemble
  consolidation; they stay in the main corpus by user decision (ICU size realism over a fully
  novel synthetic validation).
- Units: every size, distance, smoothing width and rotation is in millimetres from the CT voxel
  spacing. Real CTs are strongly anisotropic (e.g. CT-RATE 0.35 x 0.35 x 1.5 mm), so voxel units
  would stretch changes along z by a different factor per CT.
- Head/foot direction comes from the heart centroid (inferior to the lung centre), then the
  trachea (superior), then +z. Lung-area profiles are not used: the diaphragm domes make the
  basal slices small.
- Sub-diaphragm and diaphragm changes use only dome columns (columns whose lowest lung voxel is
  in the bottom 40% of that lung). Chest-wall candidates are restricted to the lung projection
  footprint, because the DRR crop (lung box + 7 voxels) excludes the lateral wall.
- Visibility gate: every change must reach peak |GT| >= 0.035 and >= 80 GT pixels in an
  approximate AP projection (`CTContext.min_visibility`), otherwise it is resampled. The
  estimates are stored as `ap_peak` / `ap_area_px` in the change params.
- T1 grow/shrink/displace (and non-lung cut-paste) are seeded within 10 mm of the lung interface.
  Grow and shrink move only into tissue that differs by more than 150 HU, because edits inside
  homogeneous tissue are invisible in projection. Texture patterns are non-negative, because
  zero-mean patterns cancel along the ray.

Change types (tiers). Text, figures and reports use the names; the codes stay in code, configs and the generated
corpora (`supervoxel_tasks.TIER_NAMES`, `tier_name`), because "T1" / "T2" read as MRI weightings in a medical text
(decided 2026-12-16).

| Change type (code) | Families (`FAMILIES` keys) | Use |
|---|---|---|
| Generic edits (`T1`, 35) | `t1_{density,replace,grow,shrink,displace,texture,cutpaste}@{lungs,mediastinum,heart,chest_wall,sub_diaphragm}` | main training |
| Wide generic edits (`T1wide`, 3) | `t1w_density@lungs`, `t1w_texture@lungs`, `t1w_haze@lungs` | extra corpus; trained on from run 7 (section 4.7) |
| Finding mimics (`T2`, 21) | heart_resize, pericardial_shell, mediastinal_widening/mass/shift, tracheal_deviation, bronchial_dilation, mucus_plug, hilar_mass, pa_dilation, diaphragm_shift, free_air, gastric_bubble, subcutaneous_emphysema, chest_wall_thickening, rib_lesion, nodule, cavity, bulla, calcified_dot, lobar_hyperlucency | main training |
| Near-validation mimics (`T2near`, 6) | lobar_collapse, fissural_fluid, pleural_thickening, pneumomediastinum, bronchial_wall_thickening, vessel_change | extra corpus (`--scene_plan`); trained on from run 7 (section 4.7), semantic sign |
| Validation | consolidation, pleural_effusion, pneumothorax, fluid_overload | never generated here |
| Nuisance | inspiration depth, devices, angle | never a task, never in GT |

Scene generation (flow: edit the 3D CT, then render both DRRs):

- 1-3 voxel-disjoint changes per scene, each from a different family; 10% nuisance-only scenes.
- Each change gets a timepoint mode (`TIMEPOINT_MODES`), like the existing pathology entities
  (appear / resolve, 'both' findings, progression):

  | mode | prior | current | GT | share |
  |---|---|---|---|---|
  | appear | - | change | +P(change) | 30% |
  | resolve | change | - | -P(change) | 30% |
  | progress | smaller version | change | P(change - smaller) | 12.5% |
  | regress | change | smaller version | -P(change - smaller) | 12.5% |
  | stable | change | change | 0 (never a target) | 15% |

- The smaller version keeps 35-75% of the size or strength. Shape and position families
  (heart resize, shifts, widening, diaphragm, nodule, masses, cavity, bulla, dilations, free air,
  gastric bubble, chest wall, rib, collapse) replay the same random draws with the magnitude
  scaled, so the lesion is nested at the same place. A blend would ghost (double edges).
  - Calcified dot and hyperlucency: weaker strength.
  - Displacements, emphysema, pneumomediastinum, vessel change: the edit restricted to part of each
    focus, spreading from a random seed. Extra foci can be new at the later timepoint.
  - All other families: spatial or strength, 50/50.
- Progress/regress fall back to appear/resolve when the difference fails the visibility gate.
- Stable changes are rendered at both angles. They teach the model that a finding present in
  both images is not a change, even when it projects differently.
- Prior and current use independent rotation angles (existing distribution). Devices come from
  the existing `ExternalDevices`: independent devices on the prior; the current and the registered
  prior share theirs, so devices never enter the GT. 30% of priors get an inspiration change.
- Changes below 50 GT pixels are kept as unlabeled sub-threshold changes (`realized=false`).

Simplifications relative to the plan table:

- Heart enlargement uses centroid scaling, not the existing Cardiomegaly B-spline.
- There is no local chamber bulge.

### 4.3 Label styles (decision deferred, user request)

- Every change stores both labels:
  - the tight signed map (`changes.npz`);
  - annotation-tool ellipses (`ellipses.json`), fitted per component and drawn with the same
    `skimage.draw.ellipse` call as `load_labels_map`. Fit and draw round-trip at IoU >= 0.99.
- [episodes.py](datasets/episodes.py) supports three modes, plus on-the-fly bbox, dilate,
  erode and drop-one-component variants:
  - `tight`;
  - `coarse_support` (p=0.3 episodes have coarse supports, tight query targets);
  - `coarse_both`.
- The choice is made by a synthetic-validation comparison declared in advance, never on ICU. Runs 2-5 use
  `tight`; run 6 uses `coarse_both` (section 4.6), a choice made after the run-2 ICU review; run 7 uses `tight`,
  and its ellipse twin (section 4.8) `coarse_both` with ellipses only in every episode.

### 4.4 Sign convention (run 3)

- The GT of every change is its density change, P(current - prior): new density is positive.
- The clinicians label meaning instead (Appearance / Disappearance), and so does the synthetic
  pathology GT for pneumothorax: `Pneumothorax.add_to_CT_pair` returns current minus prior air masks,
  and `create_seg_diff_map_from_rotated` makes a new pneumothorax positive although the image darkens.
  For density-increasing findings (consolidation, effusion, edema, masses) both conventions agree.
- Run 2 used the density sign everywhere. Its heads read the sign from the image and ignored the
  supports' sign, so every arm (and `none`) predicted both pneumothorax tasks with the sign reversed
  (80% of predicted pixels on opposite-sign GT, Dice ~0).
- Run 3 (`semantic_families`) labels every anatomy-specific (T2) family by pathology meaning at load
  time, following the clinicians' rule that the label is the pathology's Appearance / Disappearance
  whatever the image does: a change whose pathology appears or progresses is positive over its whole
  extent, one that resolves or regresses is negative. A new bulla, cavity, free air, subcutaneous
  emphysema or lytic rib lesion is therefore positive although it darkens the image; mediastinal shift
  and tracheal deviation (density + on one side, - on the other) become one signed region.
  `PATHOLOGY_DIRECTION` handles edits that can undo a pathology: a shrinking heart is cardiomegaly
  resolving and diaphragm depression is elevation resolving (both negative when they appear). Generic
  T1 changes keep the density sign: from the images alone a darker area appearing cannot be told from
  a denser area resolving. No regeneration is needed.
- Run 3 trains 4 arms (dcama, fsdiff, memory, none) with run 2's recipe, so run 2 vs run 3 isolates
  the sign convention.

### 4.5 Label values: V1 boolean, V2 continuous, V3 mixed (runs 3-5)

| Variant | Config | Supports carry | Heads predict | Loss |
|---|---|---|---|---|
| V1 boolean (run 3) | `few_shot_6_9_12.yaml` | per-cell unchanged / positive / negative fractions (3 channels) | 3-class map | CE + Dice |
| V2 continuous | `few_shot_6_9_12_v2_continuous.yaml` | + mean signed strength per cell (gt / 0.25, clipped) and a style flag (6 channels) | 3-class map + strength map in [-1, 1] | CE + Dice + L1 on strength |
| V3 mixed | `few_shot_6_9_12_v3_mixed.yaml` | per episode (p = 0.5) boolean (strength = mask) or continuous | strength follows the supports' style | as V2 |

- All targets the scored output sees stay boolean (3 classes at GT > 0.001): ICU references are ellipses
  and the ICU score thresholds the map at 0.75; on ICU, arm A with CE + Dice (boolean targets) reached
  F1 0.314 vs 0.152 with L1/L2 regression. The strength map is an extra output (graded heatmap).
- Evaluation: V2 encodes every support as continuous (ICU ellipses become strength 1); V3 is evaluated
  with boolean supports, the ICU style. `diagnose_few_shot` also scores the strength output with
  continuous supports against the continuous validation GT (L1, correlation on changed pixels).
- The prototype arms (panet, alpnet) weight prototypes by class fractions only and ignore the value
  channels; they are not trained from run 3 on.
- Configs inherit run 3 through `base:` (`training/config_yaml.py`), so V1-V3 differ only in
  `label_values` and `run_root`.
- Runs 3-5 are trained as one combined run (`few_shot_6_9_12_combined.yaml`, decided 2026-12-01; the
  separate run 3 was stopped after ~4 epochs): `branches: [arm:values, ...]` trains dcama, fsdiff and
  memory each as V1, V2 and V3, plus `none` (V1), 10 heads on the same episodes with one frozen
  extraction per episode. Branches are named `arm_values` (`dcama_mixed`, ...); every checkpoint records
  its label values, and evaluation encodes each head's supports in its own style.

### 4.6 Run 6: episodes toward the ICU mission (declared 2026-12-01)

Run 2's ICU review (`review_outputs/few_shot_run_few_shot_6_9_12_20261201_1052`, exploratory): with
consensus supports, n = 16, fsdiff 0.336 one-to-many vs arm A 0.506 (same frozen features, similar head
size), and supports added only ~0.05 over fsdiff's own n = 0 output (0.291), while on synthetic validation
they add a lot (none 0.20 vs fsdiff 0.485). The panels show maps on the clinicians' regions that are
faint or smaller than the drawn region, and responses to moved electrodes/leads. Training on the
pathology pairs or starting from arm A (trained on them) was rejected: the validation and test
pathologies must stay unseen. Instead, run 6 makes the training missions look like the ICU mission:

- ICU supports are clinician ellipses, the reference is ellipses, and the mission is "every relevant
  change"; runs 2-5 trained only on exact masks (`tight`) and mostly single-family missions
  (fine/family 0.70 of episodes).
- `label_mode: coarse_both`, `coarse_prob: 0.5`: in half the episodes supports and query targets are
  coarse (ellipse 60%, bbox, dilate, erode, drop-one), so the support shape sets the output shape. With
  exact supports (synthetic validation) the target stays exact.
- `level_weights: [0.2, 0.2, 0.3, 0.3]`: more compartment / any missions (unions of changes), i.e.
  larger, mixed targets.
- Heads, epochs and weight averaging (set 2026-12-02 from the combined run's synthetic validation, not ICU):
  dcama mixed and continuous (strongest arm, real-vs-shuffled supports +0.2), memory continuous (stable in
  late epochs), none (no-support baseline); fsdiff and the boolean heads trailed. 16 epochs: validation
  peaked at epochs 11-15 of 28 and fell ~0.05 afterwards. `ema_decay: 0.9995` (about one epoch of
  updates, warmed up as min(decay, (1+t)/(10+t))): validation and `best_<name>.pt` use the averaged
  weights, which smooths the ±0.03-0.05 epoch-to-epoch swings; `last.pt` keeps both for exact resume.
  The `episode_stats` stage prints the per-level target area and coarse share of the combined and run 6
  configs next to the synthetic validation queries (CPU, before launching).
- Status in the protocol: run 6 was designed after looking at run 2's ICU panels, so its design used
  ICU-100 as a development set. It is not one of the runs 3-5 candidates of section 6; its ICU results
  are reported separately, and that design choice is not covered by the cross-validated F1.

### 4.7 Run 7: empty supports, larger generic changes, near-pathology families (declared 2026-12-02)

Run 2's recipe (changed from run 6's on 2026-12-03, see below) with "pure missions" labels, plus three
training-data additions (`few_shot_6_9_12_run7_wide_empty.yaml`): `label_rule: pure`, exact labels, run 2's
mission weights, boolean heads fsdiff / memory / dcama / none, EMA weights (0.9995), 20 epochs.

- Why run 2's recipe (ICU breakdown, `review_outputs/few_shot_icu_breakdown_*`, union supports, n = 16):
  - Runs 3-6 labels: the combined run's boolean heads differ from run 2 only in the labels.
    Sign agreement inside the clinicians' marks is unchanged (~0.76), but F1 on resolving (negative)
    findings fell (dcama 0.37 -> 0.29, fsdiff 0.38 -> 0.31, memory 0.40 -> 0.11) and the support-free fsdiff
    predicts 30 instead of 86 negative regions: the heads stopped calling darkening negative.
  - Run 6 (coarse labels, broad missions): faint maps (mean |score| inside the marks 0.17-0.20 vs 0.32-0.40
    for run 2; scored area at 0.75 under 2% of the image) and, at matched coverage, worse placement.
  - Run 2 is also the best ICU model at every threshold (cross-validated 0.44 vs 0.36-0.40 and 0.35-0.37).
- Why "pure missions" (label-convention audit, `review_outputs/few_shot_sign_audit_*`, `training/sign_audit.py`,
  29,552 train scenes; decided 2026-12-03): a label means appearance (+) / disappearance (-) of a defined change,
  and a mission must keep one convention. Runs 3-6 switched convention by tier, not by mission: T1 changes by
  density, T2 by meaning. Their "lungs, positive" mission held brightening T1 changes and darkening air
  families (bulla, lobar hyperlucency, bronchial dilation): 7% of the labels sampler-weighted sat in missions
  that mix image directions (compartment missions 15%, "any" 24%). Density (run 2) mixes no image directions but
  labels 42% of the area against its change's appearance; meaning for every family without the split mixes 22%.
  Per family: 21 T1 families and 15 T2 families have one image direction when they appear (e.g. a T1 grow of the
  lung, and every air family, darken), 14 T1 families (density +-, displacement, replacement outside the lungs)
  and 4 T2 families (mediastinal / tracheal / diaphragm shift, rib lesion) contain both.
  `label_rule: pure` (`episodes.pure_label`, applied at load): every change by appearance / disappearance of its
  own change (timepoint mode x PATHOLOGY_DIRECTION); each change also gets its appearance direction, dense
  (appearing brightens) or lucent (appearing darkens), from its density footprint and mode, and every mission
  (fine, family, compartment, any) carries that direction, so the two-direction families split and no mission
  mixes conventions; two-sided changes (density "mixed": a shift brightens one side and darkens the other) are
  never a mission, only distractors (ICU's heart-border false positives look like apparent shifts). Zero-support
  episodes only for dense missions (ICU's majority convention; a lucent mission needs an example).

- Empty supports. ICU single-clinician support pools contain pairs that clinician left unmarked (2-8%),
  but no training support was ever empty. `empty_support_prob: 0.05`: each support is independently
  replaced by a no-change pair (at least one real support is kept, so the mission stays defined).
  `nochange_query_share: 0.5`: half of the empty queries (15% of queries) are such pairs instead of
  corpus scenes without the task. No-change pairs are the **train-split** pairs of the pathology set
  whose effective anomaly is `none` (real devices / positioning / inspiration differences in the
  validation image style; target zero). The split is by patient, so these patients never appear in the
  validation or test pairs; supports and queries stay patient-disjoint across both sources.
  Store: stage `nochange_store` (`datasets.image_store pairs --split train --no_change`).
- Larger generic changes (tier `T1wide`): the T1 primitives cover 3-18% of the lung scale and the
  corpus seemed exhausted after ~12 epochs. Three generic lung families without any pathology shape
  (no gravity dependence, no lobe or pleural geometry): `t1w_density` (1-2 regions of 18-40% of the
  lung scale, soft 3-8 mm edges, strength varying smoothly by ±50%, 80-600 HU, either sign),
  `t1w_texture` (the T1 textures over such regions at 30-70% strength) and `t1w_haze` (faint 60-300 HU
  graded haze over 20-70% of one lung: a smoothstep along a random 3D direction times a broad noise
  field, exactly zero before the band so the label stops there). They carry the density sign like T1.
  On the test phantom their labels are ~3-4x the area of `t1_density@lungs`. On two real CT-RATE train
  CTs (preview, 2 samples each) the label (|GT| > 0.001) covers 5-29% of the DRR for `t1w_density`,
  7-22% for `t1w_haze` and 2-9% for `t1w_texture`.
- Near-pathology families (tier `T2near`, added to run 7 on 2026-12-02; first planned as an ablation
  only): lobar collapse, fissural fluid, pleural thickening, pneumomediastinum, peribronchial cuffing
  (`bronchial_wall_thickening`) and vascular change. Labeled like every family under the pure rule (a new
  pneumomediastinum is an appearance, +, in a lucent mission). All were realized in the real-CT preview (bronchial wall thickening
  3 of 4 samples). They are not the validation pathologies and come from a different generator; they share
  the compartment, density direction and clinical family with them (collapse ~ consolidation, fissural fluid
  / pleural thickening ~ effusion, pneumomediastinum ~ pneumothorax, cuffing / vascular change ~ fluid
  overload), not the appearance. Side by side (real-CT preview vs validation panels, 2026-12-05): collapse is a
  smooth uniform lobar wedge, validation consolidation mostly patchy and multifocal (a few are lobar wedges:
  the only visual overlap); fissural fluid is a small fissure blob and pleural thickening a thin rim, validation
  effusion a large density over most of a hemithorax or basal with a meniscus; pneumomediastinum is faint
  mediastinal streaks (~0.7% of the image), validation pneumothorax a large lateral air crescent. So validation
  stays mostly an unseen-task test for run 7, with a small optimism mainly for consolidation; the run without
  T2near measures it. ICU-100 is unaffected: no ICU or validation pair is trained on.
- Generation: a separate extra corpus folder (`fcd_fewshot_supervoxel_extra`), so the main corpus,
  its manifest and store (read by running trainings) are untouched. One pass over the 1,847 train CTs
  with `--like_corpus <main> --first_scene 16 --scene_plan T1wide:2 T2near:2 --empty_scene_prob 0
  --device_calls_per_ct 1`: per CT 2 scenes led by a T1wide change and 2 led by a T2near change
  (scene seeds differ from the main corpus's scenes 0-15; other changes of those scenes come from all
  allowed tiers). `SceneCorpus(extra_roots=...)` reads both folders; tiers are filtered per scene.
- Ablation without T2near (`few_shot_6_9_12_run7_no_t2near.yaml`, tiers `T1, T2, T1wide`, optional):
  measures what the near-pathology families add, and is the run 7 variant that still supports the
  "unseen findings" claim.
- Claim caveat: large generic density regions resemble consolidation / edema on a radiograph more than
  the small T1 regions do, although nothing about them is modelled on a pathology. Reported as such.

### 4.8 Run 7 with ellipse labels (declared 2026-12-16)

- Question: does training on ICU-style (ellipse) labels help, once the rest of the recipe is right? Run 6 tried
  `coarse_both` together with more union missions and the old tier-dependent sign convention, and lost on both
  sets: synthetic validation (pixel Dice at 0.5, exact supports) dcama continuous 0.413 / memory continuous 0.331 vs
  0.545 / 0.461 for the same heads without coarse labels (combined run); ICU (union supports, n = 16,
  cross-validated threshold) 0.344 / 0.372 vs 0.368 (combined dcama continuous). Its maps were faint and small (mean
  peak |score| 0.79-0.80 vs 0.93; scored area at 0.75 1.6-2.0% vs 3.6%; about 1 region per pair vs 2.2). Run 2's
  ellipse-support check (ellipses only as supports, tight training) scored the same as or above exact supports.
- Design (`few_shot_6_9_12_run7_ellipse.yaml`; all-ellipse decided 2026-12-16): run 7 unchanged, but every label is
  an ellipse: `label_mode: coarse_both`, `coarse_prob: 1.0`, `coarse_variants: {ellipse: 1.0}`, so in every episode
  the supports and the query targets are the stored annotation-tool ellipses of the mission's changes (one per
  signed component > 50 px; smaller components stay unlabelled, like changes a clinician does not mark), never the
  exact map, and no bbox / dilate / erode / drop variants. The stored ellipses are relabelled by the pure rule like
  the tight maps (`SceneCorpus.ellipses`), and tasks, supports and queries are drawn before the coarse draw, so every
  episode matches run 7's; only its labels differ.
- Epoch selection (`selection_supports: ellipse`): on synthetic validation with the supports redrawn as ellipses (the
  supports this head is trained on; validation queries are still scored against the exact pathology map, and the
  head without supports keeps its own score). The score with exact supports is still recorded every epoch.
- Compared with run 7 at their best epochs: validation with exact and with ellipse supports (`curves`,
  `val_sweep`, whose region F1 redraws supports and references as ellipses) and ICU (`support_kinds` with union
  supports, the same settings and threshold grid), paired per head (`--compare`). Synthetic pixel Dice against the
  exact map is expected to drop by construction (ellipses cover more than the change); region F1 and ICU decide.
- Result (2026-12-17; `few_shot_curves_20261217_0733`, `few_shot_val_sweep_20261217_0733`,
  `few_shot_support_kinds_20261217_0759`): best epochs fsdiff 15, dcama and memory 20 (the last epoch, still rising
  on ellipse-support validation). Synthetic pixel Dice best 0.609-0.617 (run 7 0.621-0.635); region F1 with ellipse
  supports and references best 0.565 / 0.631 / 0.627 (run 7 0.539 / 0.625 / 0.586), all at 0.05. ICU (union supports,
  n = 16, threshold cross-validated): fsdiff 0.520 vs 0.491 (+0.029, CI 0.002-0.083), memory 0.528 vs 0.476 (+0.052,
  CI 0.011-0.087), dcama 0.503 vs 0.500; arm A 0.517. But the ellipse heads choose lower thresholds and score wider
  maps (fsdiff 26.8% of the image vs 12.6%, pixel Dice 0.192 vs 0.255). At equal scored area (interpolated over the
  fixed thresholds) they are equal or below run 7 up to 12-15% and ahead only at 20-25%, so the gain is an area
  effect: ellipse training makes wide maps score better, not localization sharper. FSDiff without supports gains
  (0.446 vs 0.376; at 6% area 0.385 vs 0.371).

## 5. Episodes

- A task is one of four levels:
  - fine: family + GT sign;
  - family: family, either sign;
  - compartment: compartment + GT sign;
  - any: every realized change, the ICU-like mission. Only this level allows n = 0.
- Sampling weights for the four levels: 0.45 / 0.25 / 0.15 / 0.15 (run 6: 0.2 / 0.2 / 0.3 / 0.3).
- Queries:
  - 15% contain no task change (empty target);
  - 50% are drawn from scenes that also contain distractors.
- Supports always contain the task and never share a patient with the queries.
- n is log-uniform in [1, n_max].
- Episodes are deterministic per (seed, epoch, index), so resume is exact (tested).

## 6. Validation and test protocols ([evaluation/](evaluation/))

### Synthetic manifests ([few_shot_manifests.py](evaluation/few_shot_manifests.py))

- Each task's query patients are split into groups. Each (task, n, draw, group) has one support
  set that shares no patient with that group.
- Every query is scored exactly once per (n, draw).
- Manifests are hashed, so every model sees identical draws.
- Selection manifest: n in {1,4,16}, 3 draws, <=64 queries/task, 16 nuisance pairs/task.
  - Score: task-macro pooled signed Dice (GT 0.001, prediction 0.5), averaged over n.
- Final manifest: all queries, n in {1..64}, 10 draws.
- Also reported:
  - GT cutoff 0.05;
  - nuisance FP area (mean / p95 / max);
  - a support-shuffle check (supports from another task) that detects heads ignoring the supports;
  - an ellipse-support pass (`ellipse:<arm>`, `val_ellipse_check`): the same supports with their GT
    redrawn as annotation-tool ellipses (one per signed component > 50 px, as in the corpus
    `ellipses.json`), i.e. ICU-style supports. It is reported every epoch but not used for selection;
    it decides whether a `coarse_support` training run is needed.

### ICU ([evaluate_few_shot.py](evaluation/evaluate_few_shot.py))

- Supports are drawn from the other pairs, in 10 groups; pool = non-empty consensus by default.
- ICU-100 has 77 patients: the scan names carry a patient code and study number (A5>A6, A6>A7; 15
  scans appear in two pairs), and 16 patients have 2-4 pairs. The groups are made of patients
  (`evaluate_clinical.icu_patient`), so a patient's pairs never support each other. ICU results
  before 2026-12-06 used groups of pairs: at n = 16, 8% of support sets held one pair of the
  query's patient (rerun with patient groups).
- Union supports (>= 1 of 5) leave out the pixels clinicians marked with both signs (59 pairs, 6.2% of the
  marked area); a support grid cell fully inside them reads as unchanged (828 cells). Support formats
  `majority_1` (majority sign, a tie half each) and `split_1` (both signs in the vote share) keep the union
  extent without holes (2026-12-06, compared in the support study).
- Postprocessing and matching are unchanged: |score| > 0.75, sign-specific CC > 250
  (512²-equivalent), and the presentation one-to-many / one-to-one and legacy one-to-one terms
  from `rescore_subset_clinical_many`.
- Reported for each n:
  - mean over the five readers per draw, then draw mean and SD;
  - 95% pair-bootstrap CI (10,000 resamples, same resamples for all models);
  - F1 versus the consensus;
  - the 5x5 support-reader x reference matrix (`per_reference`);
  - paired difference versus the n=0 reference (arm A if `--arm_a_checkpoint` is given).
- Extra arms:
  - 10-draw ensemble;
  - retrieval supports (nearest frozen CLS-difference);
  - synthetic pathology supports;
  - arm-A few-shot fine-tuning (`--finetune_steps`);
  - training-free prototype and kNN;
  - FSDiff with n = 0.
- A threshold sweep is not automated; rerun with `--threshold` to get one.

### Support-kind study (declared 2026-12-06, [icu_support_kinds.py](evaluation/icu_support_kinds.py))

Question: how the kind of clinician labels given to the supports changes the ICU result. Run 2's support
study (one threshold, 0.75) ranked the kinds almost exactly by the area their labels mark (union 15.6% of
the image, Nitzan alone 12.5%, the other clinicians 2.9-4.7%, consensus >= 3 2.8%), and a clinician's own
labels added +0.002 to +0.009 against that clinician. So this study separates "larger labels" from "better
labels":

- Kinds: consensus >= k (k = 1..5), votes (continuous, 1/5 per clinician), majority_1 and split_1, mixed
  (every support pair labelled by one clinician, drawn per support set), reader:X (one clinician for every
  support), without:X (union of the other four, scored against X only).
- Heads: run 7 and the run without T2near (fsdiff, memory, dcama; none, FSDiff n = 0 and arm A as
  support-free comparators), paired per head (`--compare`).
- n 1/4/16/64, 5 draws, all 100 queries, supports from other patients.
- Every map scored on a threshold grid (0.02-0.9); every F1 at a threshold chosen by cross-validation over
  the patient groups, so a kind is not favoured by the strength of its maps. Reported with the scored area
  and a pixel-level signed Dice per clinician (does not reward large regions). Bootstrap over patients.
- Own labels: scored against each clinician X (threshold chosen against X): X's labels vs another
  clinician's, the union, the union without X, a majority consensus, mixed clinicians.
- The (kind, n, threshold) chosen on ICU and the cross-validated F1 to expect from that choice.
- Next phase: which pairs become supports (support-retrieval study below).

### Support-retrieval study (declared 2026-12-16, [icu_support_retrieval.py](evaluation/icu_support_retrieval.py))

Question: with the labels fixed to the union, does choosing the support pairs per query beat random pairs? Random
draws vary most at small n (run 7 review, fsdiff, union supports, threshold 0.75, 10 draws: SD of the 100-pair F1
0.027 at n = 1, 0.012 at n = 16, 0.007 at n = 64).

- CPU check without a head (2026-12-16; frozen RAD-DINO blocks 6/9/12, candidates of other patients, labels = union
  with + / - apart, signed soft Dice of the 37 x 37 label fractions, mean over the 100 queries): random supports
  0.181; nearest CLS difference 0.208 / 0.212 / 0.210 at n = 1 / 4 / 16; nearest current-image CLS 0.259 / 0.219 /
  0.202; combined (difference + image + patch-difference map) 0.258 / 0.235 / 0.214; upper bound (the query's own
  labels) 0.570 / 0.510 / 0.420. The CLS difference finds the same direction of change (share of new vs resolved
  findings 0.85 vs 0.70 at n = 1) but not the place; the current image finds the place (location Dice 0.42 vs 0.33)
  but not the direction; per-patch difference maps find neither place (the pairs are not registered).
- Strategies: random (5 draws), nearest:change, nearest:image, nearest:combined, guided (candidate labels closest to
  the head's own support-free map; `--guide` uses one support-free predictor for every head), and two controls:
  farthest:combined and upper_bound (the query's own labels; analysis only).
- Same protocol as the support-kind study: union labels, candidates from the other patient groups, n 1/4/16/64,
  threshold grid with the threshold chosen by cross-validation over the patient groups, patient bootstrap, paired
  with random supports per head and n; also the label match of the chosen supports and the (strategy, n,
  threshold) chosen on ICU with its cross-validated F1 (controls excluded).
- Literature: nearest examples beat random ones for in-context learning (Liu et al. 2022, KATE), learned retrievers
  (Rubin et al. 2022, EPR; Zhang et al. NeurIPS 2023 for visual in-context learning; Xu et al. NeurIPS 2024,
  Partial2Global), DINOv2 retrieval of supports for SAM 2 memory attention in medical images (Zhao et al. 2024,
  arXiv 2408.08813), diversity (Ye et al. ICML 2023, CEIL; Levy et al. ACL 2023). Later, if retrieval helps: a
  retriever trained on synthetic episodes only, diversity (MMR), and a synthetic pool mixing the validation tasks.
- Result (2026-12-16, `review_outputs/few_shot_support_retrieval_20261216_2224`, thresholds chosen per head x
  strategy x n on ICU): upper bound +0.07 to +0.15 F1 at n <= 16; realistic strategies mostly within noise (2 of 48
  comparisons with random exclude 0, about what chance gives); dcama's gains hold at fixed thresholds, guided's do
  not (area effect: dcama chooses 0.02-0.05 and scores ~30% of the image). Weak points of that design: thresholds
  chosen on ICU per comparison, strategies designed with ICU labels, 48 unadjusted comparisons, one support set per
  query for retrieval vs 5 for random.

### Random support sets per query (declared 2026-12-16, [icu_support_sets.py](evaluation/icu_support_sets.py))

Before redesigning retrieval: how much does one query's result depend on which random supports it gets, and do the
better sets resemble the query by the retrieval rule?

- Per ICU query and n (1 / 4 / 16), 20 random support sets from the other patient groups (union labels); each
  (query, set) scored on its own: per-pair region F1 (mean of the clinicians), signed pixel Dice, scored area.
- Fixed threshold per head from synthetic validation (pixel Dice best, `few_shot_val_sweep_20261206_1824`): fsdiff
  0.1, dcama 0.2, memory 0.1; never chosen on ICU.
- Spread: per-query SD and range over the sets, best / worst of the 20, share of the per-pair variance that is
  within queries, and the pooled F1 of one set per query across the 20 sets.
- What the better sets share: within-query Spearman correlation of F1 (and Dice, area) with the set's combined
  similarity (the retrieval rule) and its cues, label match with the query (uses the answer), label area, sign gap
  and redundancy; best minus worst quarter; within-query regression on combined, label match, label area and sign
  gap. 95% CIs resample patients.
- Result (2026-12-17, `review_outputs/few_shot_support_sets_20261217_1005`): a pair's F1 depends strongly on its
  random supports at small n (fsdiff per-pair range 0.58 at n = 1, 0.38 at n = 4, 0.23 at n = 16; share of the
  per-pair variance within queries 0.49 / 0.24 / 0.13; dcama 0.67 at n = 1). Within queries the better sets match
  the query's direction (appearing vs resolving share of the labels; rank correlation of F1 with the mismatch -0.37
  to -0.43 at n = 1, still -0.17 to -0.24 at n = 16 for dcama and memory) and its labels (+0.33 to +0.41); the
  'combined' retrieval similarity barely (+0.08 to +0.11 at n = 1, about 0 at n = 16); larger support labels raise
  F1 only through scored area (pixel Dice falls at n = 16); diversity has no effect.

### Support selection by direction (pre-declared 2026-12-17, [icu_support_selection.py](evaluation/icu_support_selection.py))

- Rules (test-time information only): direction:n0, supports whose appearing share of the union labels is closest to
  the query's share estimated from the support-free FSDiff map (sum of max(S, 0) / sum of |S|); direction:cls, nearest
  frozen RAD-DINO CLS difference. Controls: matched:true / mismatched:true by the query's own label share (uses the
  answer). Baseline: random.
- Every strategy draws 10 support sets per query and n within the same random 80% of the query's candidates (pairs
  of the other patient groups); union labels; n = 1 / 4 / 16.
- Primary: r7_fsdiff, both rules vs random at n = 1, 4 and 16 (six comparisons), pooled region F1 at the fixed
  synthetic-validation threshold 0.1, patient bootstrap (2000), Bonferroni-adjusted 99.17% intervals; a rule helps at
  an n if the adjusted interval is above 0. Secondary: dcama (0.2) and memory (0.1), pixel Dice, scored area,
  controls, the direction estimate's accuracy and what each rule chose (direction gap, label match, label area).
- Result (2026-12-17, `review_outputs/few_shot_support_selection_20261217_1109`): primary, r7_fsdiff at threshold 0.1:
  direction:n0 helps at n = 1 (+0.054, Bonferroni interval +0.017 to +0.096; 0.486 vs random 0.433, as good as 16
  random supports, 0.479), not at n = 4 (+0.021) or 16 (+0.006); direction:cls does not help at any n (+0.025 /
  +0.013 / -0.005). Controls confirm that direction is causal: matched:true +0.062 / +0.047 / +0.016, mismatched:true
  -0.120 / -0.162 / -0.062. The direction estimate from the support-free map: Spearman +0.50 with the true appearing
  share, mean absolute error 0.29. Secondary: dcama and memory gain with both rules at n = 1 and 4 (+0.02 to +0.07);
  direction:cls raises their pixel Dice more (dcama n = 1 0.196 vs 0.156) while direction:n0 also widens the maps;
  their matched:true gain stays large at n = 16 (+0.094 / +0.054). Arm A at its fixed threshold 0.4: 0.497.

### CheXTemporal gold (declared 2026-12-17, [evaluate_chextemporal.py](evaluation/evaluate_chextemporal.py))

External test on the public CheXTemporal expert boxes (CHEXTEMPORAL_EVALUATION_REVIEW.md), CheXpert images first
(MIMIC-CXR and ReXGradient images not available yet).

- Images (2026-12-17, `chextemporal_images`): all 531 CheXpert gold images found (328 raw batch-3 JPGs, 203 lossless
  transposed NIfTI copies, identical pixels); 1,121 label rows with both images. Box frame: the image resized to a
  shorter side of 512 px (`short512`; every box inside, boxes reach both edges, e.g. a 624 x 512 canvas for 2828 x
  2320 images).
- Items: pair x finding; scored rows: New / Worse (+) and Improved / Resolved with current boxes (-); Stable not scored
  (a signed change map is zero on a stable finding); reversed prior-only Resolved rows (now New) as a separate subset.
  CheXpert has 77 patients; per finding the distinct patients with + / - current boxes range from lung opacity
  (44 / 25) and pleural effusion (40 / 27) down to single patients (enlarged cardiomediastinum, pleural other).
- Missions: the finding with both directions (main) and the finding with one direction; supports = other patient
  folds' items of the finding (5 folds of the audit), one item per patient, n 1 / 2 / 4 / 8, 10 support sets per
  (mission, fold, n); support labels = the boxes, +-0.5 like the ICU ellipses. Controls at n = 4: wrong-finding
  supports, shuffled masks. Support-free: FSDiff n = 0 and arm A.
- Measures: the paper's localization family (pixel AUROC, pointing with its random baseline, area-matched IoU, CNR,
  energy in box) on the evidence of the row's direction (max(+-S, 0)) against the row's boxes on the canvas, plus the
  area above each head's synthetic-validation threshold; mean over draws per row, then over rows; patient bootstrap;
  per finding and progression. Provisional implementations on progression-specific boxes: not comparable with the
  paper's published numbers.
- Result (2026-12-17, `review_outputs/few_shot_chextemporal_20261217_1109`; 530 original-order rows, 71 patients; box
  frame from the statistics, the check by eye on overlays pending): finding with both directions (ICU-like): FSDiff
  pixel AUROC 0.643-0.654 over n = 1-8, pointing 0.32-0.35 (random point 0.10), area-matched IoU 0.15-0.16; arm A
  0.692 / 0.335 / 0.176 (FSDiff - arm A at n = 4: AUROC -0.043, CI -0.079 to -0.008); supports add little over FSDiff
  without supports (AUROC +0.01, pointing +0.03 at n = 4, CNR +0.13). Finding with one direction (supports carry only
  that direction's boxes, like the paper's class-prompted maps): FSDiff AUROC rises with n, New / Worse 0.728 / 0.763
  / 0.806 / 0.823 and Improved / Resolved 0.736 / 0.777 / 0.812 / 0.833 at n = 1 / 2 / 4 / 8; arm A 0.711 / 0.663 on
  the same rows. Wrong-finding and shuffled-mask supports lower pointing by about 0.04-0.05 and AUROC by 0.01-0.02.
  By finding (FSDiff n = 4, both directions): pneumonia 0.80, consolidation 0.69, lung opacity 0.67, atelectasis /
  pneumothorax / pleural effusion 0.61-0.62. Reversed Resolved-as-New rows (47): AUROC 0.64-0.67.

### Held-out training missions (declared 2026-12-08, [heldout_missions.py](evaluation/heldout_missions.py))

The training curves show the fit (training Dice on training scenes, seen again every epoch, with augmentation
and the non-EMA weights) and the pathology validation, which peaks at epoch 14 and then declines a little. That
decline is either memorization of scenes / CTs or specialization away from the pathology tasks. Held-out
training missions separate the two:

- Data: a held-out corpus from validation-split CTs (`generate_supervoxel_corpus --split val`, patients never
  in a training corpus): `--scene_plan base:4 T1wide:1 T2near:1` (T1 / T2 scenes like the main corpus, one
  T1wide and one T2near scene per CT).
- Episodes: fixed, seeded, drawn by the training sampler with the run's tiers, label rule and mission weights;
  tight labels, real supports only; n 1/4/16.
- Score: signed pixel Dice pooled over the queries per n, mean over n, at several thresholds; per level, tier,
  family and appearance direction.
- Evaluation of finished runs (`heldout` stage): seen (the run's own training scenes, same protocol) vs held-out,
  next to the training Dice and the pathology validation at the head's best epoch. seen - held-out =
  memorization; held-out - pathology validation = new missions.
- Training (future runs): `heldout_root` adds the held-out score per epoch (`heldout_dice`, per level) to
  metrics.csv, `heldout_epochNNN.json` and the curves; epochs are still selected on the pathology validation.

### Success criteria (recorded 2026-11-30, run 2 at epoch 3, before any ICU result)

No fixed primary result (decided 2026-12-02). ICU-100 serves as development and test set at once:

- Results are reported as the full grid (heads x support formats x n, 95% pair-bootstrap CIs). The
  support format and the support size n may be chosen on ICU.
- A setting chosen on ICU is reported with its cross-validated F1 over the 10 query groups (support
  study, `cross_validated_selection`): per head, the setting with the best mean clinician F1 on 9 groups
  is scored on the held-out group; the bootstrap repeats the whole choice on every resample. Reported
  next to the best cell on all 100 pairs; their difference is the optimism of choosing on ICU.
- Heads and their epochs stay chosen on synthetic validation (`best_<name>.pt`; the best synthetic head
  is reported first). Threshold 0.75 / CC 250, with the val-calibrated threshold as secondary.
- Not covered by the cross-validation: run designs informed by ICU results (runs 6 and 7, section 4.6).
- The outcome bands below apply to the cross-validated F1 of the head reported first, and to the
  reference configuration.

Reference configuration (declared 2026-11-30; the default of every table and paired difference):

- Head: the arm with the best synthetic `val_selection_score` at the end of the run (its
  `best_<arm>.pt`), chosen without looking at ICU. The candidates are runs 3-5 (V1 boolean, V2
  continuous, V3 mixed; all with the semantic sign of section 4.4, decided 2026-11-30 from synthetic
  validation before any ICU evaluation): the (run, arm) with the best synthetic score on the same
  selection manifest is reported first. Run 2 (density sign) is the sign-convention ablation.
- Metric: mean clinician one-to-many F1 (presentation metric), |score| > 0.75, CC > 250.
- Support size n = 16, consensus >= 3 supports, 10 draws; paired pair-bootstrap difference versus
  arm A (Rad-Dino-CXR-Diff, one-to-many F1 0.510 on the same 100 pairs).

References on ICU-100 (same cleanup): arm A one-to-many 0.510, one-to-one 0.475 (legacy 0.474);
Itamar one-to-one 0.465; each clinician vs the other four, one-to-one 0.48-0.59 (mean ~0.55).
Arm A was trained on the validation pathology families; the few-shot heads never see them.

| Outcome | Criterion (head reported first: cross-validated setting, and consensus supports at n = 16) |
|---|---|
| Works (minimum) | above its own n = 0 output and the training-free kNN/prototype baselines, and F1 rises from n = 1 to 64 |
| Good | matches arm A: bootstrap CI of the difference includes 0, point estimate >= ~0.49 |
| Great | above arm A (CI of the difference excludes 0); and, on the legacy one-to-one F1 (the metric of the clinician table, arm A 0.474), in the clinician range (0.48-0.59, mean ~0.55) |

The clinician values are one-to-one F1 (each reader vs the other four); one-to-many is more lenient
(arm A 0.510 vs 0.475), so any comparison with clinicians uses the one-to-one legacy term. Corrected
2026-11-30, still before any ICU result. Synthetic validation Dice is pixel Dice on synthetic pairs and
is not comparable to either F1 (arm A: synthetic 0.82 -> ICU one-to-many 0.51).

Secondary findings, reported whatever the outcome:

- Val-calibrated threshold (declared 2026-12-01, after run 2's ICU review, before any ICU result of
  runs 3-6): each head (and arm A) at the threshold with the best one-to-many component F1 on the
  synthetic validation tasks (selection manifest, n = 16, ellipse supports and ellipse-redrawn references,
  CC > 250, task mean; grid 0.3-0.9, ties to 0.75;
  [calibrate_threshold.py](evaluation/calibrate_threshold.py)). ICU F1 at n = 16 with consensus supports
  and the paired difference vs arm A at its own calibrated threshold. No ICU information sets the
  threshold. Reported by `eval_icu` (`--calibrate`) and `review`.

- Reader adaptation: in the 5x5 support-reader x reference matrix, supports from reader X raise
  agreement with X more than with the other readers (diagonal > off-diagonal).
- Support-format study (added 2026-12-01 after run 2's ICU review;
  [icu_support_study.py](evaluation/icu_support_study.py), stage `support_study`): the same heads and
  queries with the clinicians' labels given to the supports as >= k of 5 (k = 1..5, k = 1 = every label),
  as votes (every label, 20% per clinician: vote-weighted cell fractions for 3-class heads, strength for
  label-value heads) and as one clinician's labels, scored against that clinician vs the others (own
  supports vs consensus supports and vs other clinicians' supports, paired pair-bootstrap CIs; one
  clinician's supports come from all 100 pairs, a pair that clinician left empty being a no-change
  support). n 4/16/64, 5 draws. Since 2026-12-02 it also reports, per head, the support format and n
  chosen by cross-validation over the query groups, with paired differences vs consensus supports at
  n = 16 and vs the support-free outputs (arm A, none, fsdiff n = 0).
- Predicted area on the empty-consensus pairs (arm A: ~9-10% of the image); lower is better.
- Mechanism comparison: whether fsdiff (M1-M4) beats every single-mechanism arm (dcama M1,
  memory M2, panet/alpnet M3, tasktoken M4).

Synthetic gates checked before ICU: Dice rises with n; the support-shuffle score is clearly below
the real score; ellipse supports score about as well as exact masks. Arm A's synthetic 0.82 is an
upper bound (trained on these families); >= 0.5 is considered good for unseen families.

Reading failures: synthetic fine but ICU flat in n -> sim-to-real gap of the supports or the queries
(compare the synthetic-support arm); ICU below n = 0 -> supports mislead (compare consensus_2 and
per-reader supports); above n = 0 but below arm A -> generic training data limits (next: initialize
from arm A).

## 7. Comparators and ablations

| Ablation | How to run |
|---|---|
| Non-selective (every change labeled) | `level_weights: [0, 0, 0, 1]` |
| Label style | `label_mode: tight / coarse_support / coarse_both`; run 7 vs `few_shot_6_9_12_run7_ellipse.yaml` (section 4.8) |
| n_max | `max_support` (benchmark-limited) |
| Block 9 only | `feature_layers: [9]` |
| T2-near | run 7 includes it; `few_shot_6_9_12_run7_no_t2near.yaml` (`corpus_tiers: [T1, T2, T1wide]`) is the run without |
| T1 only | `corpus_tiers: [T1]` on a T1-only corpus |

Not yet implemented:

- 2D-DRR superpixel generator;
- "validation families seen in training" upper bound;
- initializing the encoder from arm A;
- the held-out shape/location audit of training families against the validation pathologies.

## 8. Compute

- Images are stored as float16 memmaps:
  - scenes: `[S,2,512,512]` and per-change maps;
  - validation pairs.
- Frozen features are extracted online, once per episode for supports and queries together.
  The benchmark reports bf16-vs-fp32 token cosine parity.
- `--benchmark` tries n_max 64/32/16 for all arms and picks the largest under 21 GB peak.
  Training refuses `max_support` above it. It then times `benchmark_train_episodes` real episodes
  (log-uniform n up to the chosen n_max, all arms) and one validation pass, and reports the projected
  hours for `epochs` x `episodes_per_epoch` and `epochs_within_budget` for `budget_hours`.
- Validation tokens are cached (default 1,200 pairs, about 15 GB RAM in fp16).

## 9. Campus run order

1. `bash training/run_few_shot.sh audit` (set `CLINICAL=...`). Review:
   - segmentation coverage;
   - per-family success and GT areas on sample CTs;
   - linearity error;
   - validation task pool sizes;
   - ICU non-empty consensus/reader counts.
   Tune magnitude ranges if families rarely pass 50 px.
2. Visual preview before mass generation:
   - On campus, `python -m data_generation.export_preview_cases --source_manifest
     $DATA/manifest_split.jsonl --output /cs/labs/josko/sahar_aharon/fewshot_preview_cases --count 2`
     bundles 1-2 train-split CTs. Cases come from different sources, with all segmentations and
     one existing pathology pair per type for comparison.
   - Copy the bundle to the local machine.
   - Run `python -m data_generation.preview_supervoxel_families --cases_root <bundle> --output
     review_outputs/fewshot_preview_<date>`, about 5 minutes per CT on CPU.
   - Output: one panel per family (CT before/after, DRR prior/current, image difference, tight GT,
     ellipse label), per-tier contact sheets, composed scenes with episode target vs distractors,
     the nuisance example, and `index.md` with families that were not realized.
   - Review it, adjust magnitudes, and only then generate at scale.
   - Without campus access, `python -m data_generation.fetch_ctrate_preview_cases --output <folder
     outside the repo> --totalseg <TotalSegmentator.exe> --count 2` downloads public CT-RATE CTs
     (Hugging Face login required; no redistribution). It keeps only CTs with every spacing
     <= 1 mm, the same rule as the campus cohort filter. The renderer rotates in voxel units like
     the existing DRR generator, so CTs with thicker slices are sheared by the rotation and are
     not representative.
3. Generate the corpus (one or more GPU PCs; every stage is resumable per scene):
   - `bash training/run_few_shot.sh generate_bench`: one worker, 3 CTs x 4 scenes into
     `<corpus>_bench`. It prints per-stage seconds, setup per CT, GPU and RAM peak, and a
     full-corpus projection with a suggested worker count (CPU, GPU-memory and RAM limits).
   - `bash training/run_few_shot.sh generate_launch <N> [--scenes_per_ct 8]`: N background workers
     on this PC, slice i of N each, with pid/log files in `<corpus>/logs`. `GPUS="0 1"` spreads the
     workers over GPUs, `WORKER_THREADS` sets threads per worker (default 2), and `FCD_VENV`
     selects the venv. Device nuisance needs `kornia`, `cupy-cuda12x` and the original gryds
     (`git+https://github.com/tueimage/gryds`; the PyPI `gryds` is a fork without the CUDA classes)
     in it; the generator checks this at startup. ExternalDevices deforms and dilates full CT-size
     volumes (~9 s and up to ~15 GB GPU per call on an RTX 4090), so it runs once per CT
     (`--device_calls_per_ct 1`). Its prior/current outputs are stored as sparse overlays and reused
     by that CT's scenes: as is, swapped, or one side only, with p = `--devices_prob` 0.8, the same
     as the existing pairs. At most `--gpu_slots` (default 1) insertions run at once per GPU across
     the workers of a PC: one insertion can take ~13 GB on a 24 GB RTX 4090, and two at once ran out of
     memory. The insertions therefore set the minimum time: about n_CTs x calls x ~9.4 s (RTX 4090).
     Workers free GPU memory after every scene, retry a scene after an out-of-memory error, and
     release the insertion slot while waiting to retry. Keep N fixed for one corpus; stop all workers
     before relaunching with another N.
   - `bash training/run_few_shot.sh generate_check` before launching: per source, how many train CTs
     have their CT file and lobe segmentations. The campus `CT-RATE_scans` entries are symlinks to a
     `train_fixed` copy that was deleted, so add `--ctrate_fetch_root DIR` to generation: missing CT-RATE
     CTs are re-downloaded from Hugging Face (the same HU files the segmentations were made from), the
     next CT downloads while the current one generates, each download is checked against its
     segmentations (air-like lungs, soft-tissue heart), and deleted after its scenes unless
     `--ctrate_keep`. `generate_check --ctrate_fetch_root DIR --check_fetch 3` tries 3 first. Network
     errors are retried with backoff (~35 min); if Hugging Face refuses access (logged out, token
     revoked) the worker stops with `[fatal]` in its log instead of skipping every CT-RATE CT.
   - `bash training/run_few_shot.sh generate_status`: scenes done / expected, the measured
     rate over the last 30 minutes, ETA, error count, each worker's last log line, and GPU memory.
   - Then `manifest` and `stores`.
   - Workers are CPU-bound (building the changes takes a few seconds per scene on numpy/scipy).
     Rendering runs on the GPU in depth chunks inside the lung crop, and each change is sampled
     from its own box. So a worker holds the CT, the lung mask and one prior volume on the GPU (plus
     device-insertion copies), not a full-volume grid. `generate_bench` reports the measured peak.
4. `benchmark`; set `max_support` to `chosen_max_support`, and `epochs` to at most
   `timing.epochs_within_budget` (24 h budget).
5. `train` (locked, resumable), then `eval_synthetic`.
6. Freeze the recipe, then `eval_icu` (set `ARM_A=<arm A best checkpoint>`). Publish aggregates only.
7. `review` (any finished run, e.g. `CONFIG=configs/few_shot_6_9_12_run2_density.yaml`): ICU-100
   panels and clinician F1 at n 1/4/16/64 (consensus supports, 10 draws, arm A and training-free
   baselines alongside) plus synthetic validation panels, pushed to `review_outputs/`. Run 2's review
   (2026-12-01) is the sign-convention ablation, run after the combined run 3-5 recipe was fixed; the
   head reported first stays the best synthetic head of runs 3-5 (section 6).
   `support_study` (same runs): support formats x n per head, and the cross-validated choice of both.
   `curves` (CPU): per-epoch training loss / Dice and validation scores of runs; `diagnose --best`: training
   episodes vs validation with the evaluated heads, with example panels; `icu_breakdown`: heads of several
   runs on ICU side by side (F1 over a sweep of fixed thresholds and of thresholds relative to each map's
   peak, the threshold chosen on ICU with cross-validation over the query groups and paired with arm A,
   predicted area, confidence inside / outside the clinicians' marks, sign agreement); `val_sweep`: the same
   heads on synthetic validation by threshold (pixel Dice, the selection metric, and region F1 with ellipse
   supports); all published to `review_outputs/`.
8. Run 6 (section 4.6), after the combined run: `CONFIG=configs/few_shot_6_9_12_combined.yaml bash
   training/run_few_shot.sh episode_stats configs/few_shot_6_9_12_run6_coarse_union.yaml` (CPU), copy
   `benchmark.json` and `val_selection_manifest.json` into its run root, then
   `CONFIG=configs/few_shot_6_9_12_run6_coarse_union.yaml bash training/run_few_shot.sh train` and `review`.
9. Run 7 (section 4.7). Generation needs the GPU for device insertion (up to ~13 GB), so it starts after
   run 6 has finished:
   - the new families were previewed on two real CT-RATE train CTs (section 4.7); a campus CT
     (`export_preview_cases`, then `preview_supervoxel_families --tiers T1wide T2near`) is optional;
   - `GEN_OUT=<extra> bash training/run_few_shot.sh generate_launch 5 --like_corpus <main corpus>
     --first_scene 16 --scene_plan T1wide:2 T2near:2 --empty_scene_prob 0 --device_calls_per_ct 1`
     (CT-RATE CTs are downloaded again and deleted after use; `GEN_OUT=<extra> ... generate_status`);
   - `GEN_OUT=<extra> ... manifest`, `GEN_OUT=<extra> ... scene_store`, and
     `CONFIG=configs/few_shot_6_9_12_run7_wide_empty.yaml ... nochange_store`;
   - `episode_stats`, copy `benchmark.json` and `val_selection_manifest.json` into the run root, `train`,
     `review`; optionally the run without T2near the same way with its config.
10. Support-kind study (section 6) after the run without T2near: `bash training/run_few_shot.sh support_kinds
    --heads <label>=<run>:<head> ... --compare <run 7 head> <same head without T2near>` (GPU for the heads,
    `WORKERS` CPU processes for the scoring; resumable from `<runs>/support_kinds_work`).
11. Held-out training missions (section 6), when the GPU is free:
    `GEN_OUT=<heldout> bash training/run_few_shot.sh generate_check --like_corpus <main corpus> --split val`, then
    `GEN_OUT=<heldout> ... generate_launch 5 --like_corpus <main corpus> --split val --scene_plan base:4 T1wide:1
    T2near:1`, `GEN_OUT=<heldout> ... manifest` and `scene_store`; then `HELDOUT=<heldout> ... heldout --heads
    <label>=<run>:<head> ...`. Future runs set `heldout_root: <heldout>` for the per-epoch curve.
12. Support-retrieval study (section 6; GPU for the heads, `WORKERS` CPU processes for the scoring, resumable from
    `<runs>/support_retrieval_work`): `bash training/run_few_shot.sh support_retrieval --heads
    r7_fsdiff=run_few_shot_6_9_12_run7_wide_empty:fsdiff r7_dcama=run_few_shot_6_9_12_run7_wide_empty:dcama
    r7_memory=run_few_shot_6_9_12_run7_wide_empty:memory`.
13. Run 7 with ellipse labels (section 4.8), when the GPU is free: copy `benchmark.json` and
    `val_selection_manifest.json` from run 7's run root into its run root, then
    `CONFIG=configs/few_shot_6_9_12_run7_ellipse.yaml bash training/run_few_shot.sh train`, `curves`, `val_sweep`,
    and `support_kinds --heads <run 7 and ellipse heads> --compare <run 7 head> <ellipse head> --kinds consensus_1`.

## 10. Tests and limitations

Local CPU tests:

- [models/test_few_shot_head.py](models/test_few_shot_head.py): shapes, permutation invariance,
  n = 0, gradients.
- [data_generation/test_supervoxel_tasks.py](data_generation/test_supervoxel_tasks.py):
  - all families on a phantom CT;
  - bounded HU;
  - linearity;
  - timepoint signs;
  - disjoint scenes;
  - nuisance excluded from GT;
  - ellipse round trip;
  - corpus files;
  - NIfTI load/crop;
  - audit.
- [datasets/test_episodes.py](datasets/test_episodes.py):
  - selective targets and ignore;
  - patient-disjoint supports;
  - coarse labels;
  - store parity;
  - determinism;
  - held-out (val-split) scenes and fixed, seeded validation episodes.
- [training/test_train_few_shot.py](training/test_train_few_shot.py), using a fake frozen backbone:
  - training, validation, checkpoints;
  - held-out training missions per epoch and the `heldout` evaluation (seen vs held-out);
  - exact resume;
  - benchmark;
  - manifests;
  - synthetic CLI;
  - ICU runner with ensemble/retrieval/bootstrap;
  - review stage (panels show the scored maps), val-calibrated thresholds (per-predictor scoring equals
    run_icu at that threshold);
  - coarse_both / union-mission training and episode statistics;
  - EMA weights (averaging step, validated and saved weights, exact resume, diagnose);
  - diagnose of the best heads with its example panels and index.md; training curves from metrics.csv;
  - ICU breakdown statistics (F1 by threshold, confidence inside / outside marks, sign agreement, end to end);
  - validation by threshold (reproduces training's selection score at 0.5);
  - "pure missions" labels (appearance sign, dense / lucent direction on every mission, two-sided changes never
    a mission, zero supports only for dense missions) and the label-convention audit;
  - cross-validated choice of the ICU support format and n (held-out groups scored with a setting
    chosen on the other groups; the bootstrap repeats the choice);
  - extra corpus folders and train-split no-change pairs as empty supports / queries (episodes unchanged
    when their probabilities are 0, patient-disjoint across sources, zero targets, end-to-end training);
  - T1wide families (larger labels than T1, lead-tier scenes), scene plan / first scene / like_corpus;
  - presentation-metric parity.

Not verified locally:

- the real RAD-DINO;
- real CT volumes (speed, memory, family realism, magnitudes);
- GPU memory;
- ICU loading (Benny's annotations are not in the local checkout).

Phantom success says nothing about clinical realism. Review generated scenes visually before
training.
