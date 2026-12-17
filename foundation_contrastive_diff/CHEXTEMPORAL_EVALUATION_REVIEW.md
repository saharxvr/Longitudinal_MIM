# CheXTemporal: download, translation, evaluation, and temporal encoder review

Review date: 2026-12-16. This is a proposed external-evaluation protocol, not a
claim that clinical inference or a Prog-JEPA reproduction has been completed.

## 1. Downloaded release and reproducibility

The public [annotation release](https://huggingface.co/datasets/anonaccount107240/CheXTemporal)
matches the paper's gold counts. It is hosted under an anonymized review account;
the dataset card is not an independently verified author identity.

Pinned revision: `9f228d8da0319a1a24063820191eeb3374a52d02`.

Downloaded to `external_data\chextemporal\gold_9f228d8`:

- All three gold Parquet tables, including progression-specific boxes.
- The upstream README, datasheet, and CC-BY-NC 4.0 license.
- Download provenance with source URLs and SHA256 hashes.

Only gold is needed for the proposed evaluation. Silver reports and anatomy masks
were not downloaded: those masks are not expert pathology boundaries. The public
gold tables, unchanged upstream documentation/license, and provenance are tracked
as an explicitly allowed research mirror; image downloads and generated inventories
remain ignored by Git. See [attribution and redistribution scope](external_data/chextemporal/README.md).

From `foundation_contrastive_diff`, using the project virtual environment:

```powershell
..\.venv\Scripts\python.exe -m pip install -r evaluation\requirements_chextemporal.txt
..\.venv\Scripts\python.exe -m evaluation.prepare_chextemporal download --output external_data\chextemporal\gold_9f228d8
..\.venv\Scripts\python.exe -m evaluation.prepare_chextemporal audit --gold external_data\chextemporal\gold_9f228d8 --output external_data\chextemporal\audit_9f228d8
```

The pinned gold directory is included in the repository, so the download command
is only needed to reconstruct a missing copy or download to a new directory. The
last two commands refuse to overwrite existing directories. For a repeat audit,
choose a new output directory. The downloaded copy has already been audited.
The inventory preserves raw boxes and assigns five global patient folds with seed
42, reusing the existing manifest partition helper. It explicitly marks every
record `inference_ready=false`: it does not fabricate image dimensions or masks.
The audit also writes `reversed_resolved_as_new.jsonl`: prior-only Resolved
examples with images, study IDs, and box lists swapped, relabelled New (+1).
Each derived example retains its original patient/fold and original example IDs.
Existing audit directories are immutable; rerun into a new directory to obtain
this additional file.

### Actual audit, not just paper totals

| Quantity | Downloaded gold |
|---|---:|
| Patients | 197 |
| Image pairs | 738 |
| Pair-finding groups | 1,497 |
| Progression-label rows | 1,787 |
| Labels: New / Worse / Stable / Improved / Resolved | 154 / 440 / 654 / 424 / 115 |
| All-box table rows with a current box | 1,495 |
| Progression-specific rows with a current box | 1,448 |
| Linked progression-specific boxes: prior / current | 1,664 / 1,727 |

The paper reports 1,489 current-box grounding annotations. Neither raw release
subset above reproduces that denominator without additional filtering. Request the
authors' exact evaluation keys, filtering, and transforms rather than assuming
that a raw-table score reproduces their published result.

The upstream card reports 3,420 unique boxes overall. Only 3,391 are linked to a
progression label; 29 boxes in 17 regions have no recorded label. Those unlabelled
boxes must not receive invented signs.

### Access still required

Images are NOT redistributed. Obtain them under each parent corpus's agreements:
[CheXpert](https://stanfordmlgroup.github.io/competitions/chexpert/),
[MIMIC-CXR-JPG](https://physionet.org/content/mimic-cxr-jpg/), and
ReXGradient under its distribution terms. Annotation licensing does not grant
image access. Start with one already-authorized corpus rather than downloading all
parent datasets.

Gold paths are annotation references, not always parent download paths. For example,
MIMIC gold uses `patient.../study.../<uid>.jpg`, while its parent JPG layout uses
`files/pNN/p<subject>/s<study>/<uid>.jpg`. Reuse the path-building conventions in
[download_mimic_pairs.py](../python_files/download_mimic_pairs.py) after extracting
the identifiers. Do not generate adjacent-study pairs anew: use the exact gold pair.
CheXpert additionally needs the correct parent split/root. Verify every image
mapping, record source checksums, and keep authorized images outside version control.

No `best_*.pt` few-shot weights were found under the foundation project during this
review. Run inference where the trained campus checkpoint and authorized images
exist, or explicitly provide their locations. This review does not modify or
launch shared campus jobs.

## 2. Translation to our signed task

Use `gold_bboxes_by_label.parquet`, not the union of every box in
`gold_bboxes.parquet`. The latter repeats all regions of a finding on each label
row, including regions with different progression. It remains useful for a
separately labelled reproduction of the paper's all-box grounding protocol.

| Progression | Signed meaning | Spatial handling |
|---|---|---|
| New | +1 | Use this label's current boxes. |
| Worse | +1 | Use this label's current boxes; these are disease extent, not the exact changed pixels. |
| Improved | -1 | Use current boxes when available; same disease-extent caveat. |
| Resolved | -1 originally; +1 after reversal | For prior-only cases, swap the pair and relabel New. The original prior boxes now belong to the new current image, without cross-time alignment. |
| Stable | 0 | A target-finding stability example, not proof that the entire image pair is unchanged. |

Important details:

- These are weak rectangular annotations, not segmentations or continuous change
  magnitudes. Use boolean box supports first, and label them as weak supports.
  Do not convert progression class into an arbitrary intensity-change magnitude.
- Group by source, patient, both images, and finding. Union only boxes belonging to
  the requested progression/sign. The same finding can have both signs in one pair.
- Keep positive, negative, and validity masks separately. If opposite-sign boxes
  overlap, ignore that overlap rather than silently cancelling it to zero.
- Outside annotated boxes is not verified clinical background. A support interface
  may require a background approximation, but that is a declared weak-support
  assumption, not ground truth for computing whole-image clinical specificity.
- There are 222 edema label rows and no edema boxes. Include edema in a separate
  classification experiment only, not the initial spatial few-shot benchmark.
- Of 115 Resolved rows, only 10 have progression-specific current boxes; 77 have
  only prior boxes, and 28 have neither. Review the current-box cases before
  interpreting them as genuine visible resolved lesions.
- Include the 77 prior-only Resolved rows as derived New examples by temporal
  reversal. Swap the images, study IDs, and box lists together; no cross-time
  alignment is needed because the boxes remain attached to the same image.
  Their image-to-box geometry still needs verification, like every other example.
  Report original-order and reversed subsets separately, with an optional combined
  result. This evaluates appearance in reversed time, not negative localization
  in the original current image.
- Reversal creates additional usable examples, not new independent patients.
  Original and reversed versions must stay in the same patient fold and must
  never serve as support and query for each other. Keep original IDs in exports,
  group uncertainty estimates by patient, and disclose the changed class balance.

### Geometry is a hard prerequisite

The paper describes annotation images resized to a 1024-pixel shorter side. The
released tables contain coordinates but no per-image canvas dimensions or explicit
native-to-annotation transform; the card does not explain coordinate scaling.

Observed maximum endpoints are `(x2, y2) = (623, 511)` for CheXpert,
`(1023, 998)` for MIMIC, and `(924, 839)` for ReXGradient. These are box extrema,
NOT image dimensions. They do not prove a 512 or 1024 canvas or a uniform scale.

Before rasterization:

1. Get native dimensions and orientation of the exact authorized images.
2. Obtain the annotation resize/display convention from the authors or annotation
   export code. Store the transform separately for each image/timepoint.
3. Check overlays from every source and both signs; check multifocal regions.
4. Apply the same geometric transform to images, boxes, validity masks, and
   predictions. Do not infer scale from maximum box coordinates or clip bad boxes
   until they fit.
5. Do not blindly apply the DRR/NIfTI rotation/flip to already-upright JPG/PNG
   images. Match the checkpoint's final anatomical orientation, then record the
   inverse prediction transform.

Until these gates pass, the downloaded inventory is for planning and auditing,
not numerical model evaluation.

## 3. Testing the current few-shot model

### Initial protocol to lock before inspecting predictions

- Fixed current checkpoint, frozen RAD-DINO blocks 6/9/12, frozen head at inference.
  Record checkpoint hash, config, code revision, and image/annotation provenance.
- Main mission: a named finding with both signed directions. Secondary mission:
  finding plus requested direction, for comparison with class-conditioned grounding.
- Start with support counts `n = 0, 1, 2, 4`; use larger counts only for findings
  with sufficient distinct support patients in every reported fold.
- Five global patient folds. The entire held-out query fold is excluded from
  supports across all findings, studies, and repeated pairs. Draw at most one pair
  per support patient; use ten fixed draws shared by all methods.
- Group label rows into one query pair-finding before sampling. Separate row-level
  labels are not independent support examples.
- Use synthetic-validation-selected thresholds or a separate development cohort.
  Do not select thresholds, support format, or checkpoint on these query outcomes.
- The existing inventory folds cover all gold patients. Filter image/geometry
  eligibility without moving patients between folds; report missing support
  budgets and missing images rather than silently dropping difficult missions.

### Which findings have support diversity?

Counts below are distinct patients with at least one linked box at either timepoint.
They are upper bounds for current-frame eligibility and are not additive.

| Finding | Positive | Negative | Stable |
|---|---:|---:|---:|
| Atelectasis | 41 | 37 | 29 |
| Cardiomegaly | 14 | 8 | 42 |
| Consolidation | 26 | 24 | 26 |
| Enlarged cardiomediastinum | 5 | 10 | 12 |
| Lung lesion | 10 | 8 | 9 |
| Lung opacity | 70 | 49 | 49 |
| Pleural effusion | 62 | 50 | 45 |
| Pleural other | 5 | 4 | 12 |
| Pneumonia | 21 | 15 | 10 |
| Pneumothorax | 14 | 13 | 11 |

Pneumonia, consolidation, and lung opacity are clinically overlapping. Distinguish
new label names from genuinely held-out visual changes, including near-pathology
synthetic training families. Do not claim ten wholly novel tasks.

### Reuse existing inference, not the ICU evaluator unchanged

The model already accepts external pair tokens; no retraining is required:

1. Add a CheXTemporal pair source after the image and geometry gates. Its identity
   must include finding/mission for targets, with source-qualified patient IDs.
2. Reuse `load_few_shot_heads` from
   [evaluate_few_shot.py](evaluation/evaluate_few_shot.py), and `TokenExtractor`,
   `SupportBundle`, and `HeadPredictor` from
   [few_shot_eval.py](evaluation/few_shot_eval.py).
3. Generate one hashed episode manifest from grouped pair-finding items and the
   global patient folds. Reuse that manifest for every support-based baseline.
4. Export raw signed maps `S = p(positive) - p(negative)` before postprocessing,
   with inverse geometric transforms, query IDs, support IDs, n/draw/fold, and
   checkpoint hashes. Cache image tokens by image pair, not by pathology label.
5. Score these maps with a new box-grounding protocol. The ICU runner assumes
   clinician ellipses and its component F1; invoking its `icu` mode on these
   Parquet files is not a valid external evaluation.

Controls: Arm A, no-support version of the same head, training-free feature
matching, wrong-finding supports, and shuffled support masks. Shuffle masks while
keeping images fixed; never allow a query or the same patient into its controls.

Decision (2026-12-16): use the paper's localization metric family as the primary
external-evaluation table: **pixel AUROC, pointing-game accuracy, area-matched
mean IoU, and CNR**; include energy-in-box as in the appendix. Keep signed Dice,
direction agreement, prediction area, and ICU component F1 as supplementary
analyses rather than substituting those for the shared measurements.

Report the paper-compatible annotation-weighted aggregate first, and add
per-finding, per-progression, and per-source results with finding-macro means.
Report support-draw variability separately from patient-cluster bootstrap intervals;
use identical queries and support draws for paired comparisons. Our patient-level
bootstrap is a robustness analysis, not a reproduction of their pair-level bootstrap.

The map-level functions in
[chextemporal_metrics.py](evaluation/chextemporal_metrics.py) implement this family
on already-aligned evidence maps and boolean box-union masks. No new dependencies
beyond existing NumPy/SciPy are needed. They do not load images, run the checkpoint,
or resolve the annotation geometry. These are **provisional implementations, not
validated reproductions**: the paper gives no CNR equation, zero-variance handling,
or tie policy. Before comparing headline values, confirm against author code or
hand-checkable per-case outputs. The functions record these choices:

- Min-max normalize each evidence map. Constant maps are explicitly flagged.
- AUROC uses average ranks for tied scores.
- Pointing uses the expected hit under uniform selection among tied maxima;
  for an uninformative constant map this equals box-area fraction, not an
  arbitrary top-left-pixel success.
- Area matching selects exactly the box-union area, breaking cutoff ties in
  row-major order and flagging those ties. Its per-annotation IoU is then averaged.
- Provisional CNR is `abs(mean_in - mean_out) / sqrt(var_in + var_out)`, using
  population variances. It can reward an inverted map; signed contrast and AUROC
  expose that failure. Zero denominator produces an explicit null/reason, not an
  epsilon-dependent huge score. Count undefined values rather than silently
  discarding them from an aggregate.
- Energy-in-box is the normalized activation inside the mask divided by total
  activation. Constant maps yield an explicit undefined result.

These metrics treat the rectangular complement as negative by convention, not
as an exhaustive clinical annotation. Area-matched IoU uses true box area and is an
oracle-area diagnostic, not deployable threshold selection. Report prediction
area as a guard against broadly painted lungs.

### Critical Stable-class limitation

Their Stable heatmap asks where a named stable pathology is located. Our signed
map is designed to be zero both on stable pathology and on unchanged normal tissue.
Therefore `1 - abs(S)` or our unchanged probability channel is NOT a corresponding
stable-pathology localization output. It must not be presented as one.

For the current signed head, run the shared localization metrics first on eligible
New/Worse/Improved cases (and any reviewed current-box Resolved cases), reporting
the exact exclusions. Original prior-only Resolved cases become a separately
reported reversed-New subset. Do not mix those results with the paper's full
five-class aggregate or claim a full-cohort improvement. Stable-region activation
can be a supplementary stability endpoint, but a full Stable-grounding comparison
needs a suitable finding-presence/grounding readout or a model that supports it.

## 4. Comparison with their model outputs

### What is available as of this review?

- Public gold annotation files: downloaded and audited.
- Public [BioViL-T weights](https://huggingface.co/microsoft/BiomedVLP-BioViL-T):
  available, including `biovil_t_image_model_proj_size_128.pt`. This is a useful
  baseline, NOT the silver-trained Prog-JEPA model.
- Prog-JEPA inference code, trained predictor, adapted text weights, fine-tuned image
  weights, and per-case score/map exports: not located in the paper links, dataset
  tree, GitHub repository searches, or Hugging Face model searches. This is a search
  result, not proof that no private or differently named release exists.
- `HKBU-KnowComp/Progress-JEPA` is an unrelated robotics model, not their checkpoint.

Do not compare our clinical component F1 with their published progression macro F1.
Our signed output collapses New/Worse and Improved/Resolved; it cannot directly
produce their five-class classification metric without an additional validated
readout. Also, their multi-label classification uses the reference label count to
choose top-k predictions; that oracle-cardinality convention must be disclosed.

Use two explicitly separate comparisons:

1. **Paper-protocol reproduction.** Use the authors' exact keys, all-box masks,
   448 crop, text directions, and map normalization. This permits comparison to
   the published grounding numbers, but does not measure our fine regional sign
   objective and may require the true progression class as a prompt.
2. **Shared progression-specific box protocol.** Rescore both models on exactly
   the same eligible per-label boxes and geometry, with our few-shot supports
   disjoint from query patients. Report text supervision versus mask supports as
   different input budgets. Do not present scores on this revised target as a
   reproduction of the paper's 1,489-row result.

Their primary grounding maps use the known finding AND progression class to build
the text direction. This is label-conditioned spatial grounding, not an end-to-end
test of predicting the progression. For a fair counterpart, give our model a
matching direction-defined support mission; separately evaluate predictions made
without query progression labels. Do not covertly select the correct direction
using query ground truth in the end-to-end experiment.

Request per-query five-way scores and raw spatial maps, not just predicted labels
or colored figures. Each export needs source/patient/study/image identifiers,
finding, progression prompt, model variant, checkpoint revision, original size,
crop/resize/flip transform, raw map grid and normalization, and exclusion reasons.
Never min-max normalize our signed map jointly and then interpret its zero as
unchanged; take separate positive/negative evidence for localization.

For our signed map, requested positive evidence is `max(S, 0)`, and requested
negative evidence is `max(-S, 0)`. Keep the original signed map for sign agreement
and stability measurements. A stable-class text map localizes stable disease
presence; it is not equivalent to a zero-valued signed change map.

## 5. How do they embed the delta?

Sources: [CheXTemporal v2, Section 5 and Appendix I/K](https://arxiv.org/html/2605.11304v2)
and the official BioViL-T implementation, pinned to HI-ML commit
`b67c1d27c6b17d8e8ff01f8c507f3cabdb307388`.

### Our current few-shot head

In [FewShotChangeHead.encode_pairs](models/few_shot_head.py):

```text
RAD-DINO prior/current tokens, blocks 6/9/12: 37 x 37 x 2304
    -> shared 1x1 projection to 96 channels
    -> two bidirectional cross-attention blocks
    -> concatenate [current' - prior', current', prior']
    -> linear projection + LayerNorm
    -> support matching / conditioning
    -> DPT signed-map decoder
```

Each direction uses the other image as keys and values:
`prior <- attention(prior, current, current)` and
`current <- attention(current, prior, prior)`, with residuals and feed-forward layers.
We therefore use BOTH learned correspondence and explicit subtraction; we also keep
the two contextualized streams in the few-shot pair representation.

### Their BioViL-T temporal trunk

The official
[MultiImageEncoder](https://github.com/microsoft/hi-ml/blob/b67c1d27c6b17d8e8ff01f8c507f3cabdb307388/hi-ml-multimodal/src/health_multimodal/image/model/encoder.py#L84)
and
[VisionTransformerPooler](https://github.com/microsoft/hi-ml/blob/b67c1d27c6b17d8e8ff01f8c507f3cabdb307388/hi-ml-multimodal/src/health_multimodal/image/model/transformer.py#L22)
implement:

```text
shared ResNet-50 prior/current feature maps
    -> shared 1x1 projection to 256 channels
    -> concatenate current and prior patch tokens along sequence length
    -> 2D position information + learned current/prior type embeddings
    -> three joint self-attention blocks (8 heads)
    -> keep the contextualized CURRENT tokens as learned temporal features D
    -> concatenate channels [original current features, D]
    -> local/global projection into 128-dimensional text-aligned embeddings
```

Despite the official variable name `diff_x`, this path does **not** explicitly
compute `current - prior`. The delta is an implicitly learned, prior-conditioned
representation produced by joint self-attention. It retains current static
features alongside that representation. Joint self-attention allows both
within-image and cross-image interactions, unlike a cross-attention-only block.

Prog-JEPA then projects one global plus 196 patch tokens into a Llama-derived
predictor, jointly attends to the finding-query tokens, pools the output, and
predicts one normalized 128-D progression embedding. That is a second attention
stage for a global decision, not a signed spatial decoder.

Their main localization maps bypass predictor attribution: score projected image
patches against a class text contrast with selected finding-presence directions
projected out. Fine-tuned Prog-JEPA uses its fine-tuned image encoder and adapted
text encoder for this. They are NOT Llama attention maps or our kind of decoded
signed change map.

## 6. Author request / next execution gate

Before numerical comparisons, request:

1. Native-to-annotation box transforms, image sizes, and the exact parent-image
   versions (particularly the CheXpert resized variant).
2. Exact 1,489 grounding keys and filtering, and intended use of all-box versus
   per-label boxes, including Resolved cases and the unlabelled regions.
3. Prog-JEPA frozen/fine-tuned weights and inference/preprocessing/text-adapter
   code, or keyed raw per-case maps and classification scores with transforms.
4. Their overlap/exclusion manifest for silver training and gold, to document any
   training-data advantage in a shared few-shot experiment.

Do not send local scans, annotations, credentials, or unpublished results with this
request. No message has been sent to the authors.

Remaining execution gates: authorized parent images, verified box geometry, current
trained checkpoint location, and access to their model/outputs for the direct
comparison. BioViL-T can be evaluated first once images and geometry are ready;
it must remain labelled as the pretrained baseline, not Prog-JEPA.

## 7. Status 2026-12-17: CheXpert gate passed

- Images: all 531 CheXpert gold images are available on the lab file system
  ([chextemporal_images.py](evaluation/chextemporal_images.py)); 328 raw JPGs and
  203 transposed NIfTI copies whose pixels equal the raw JPGs. MIMIC-CXR (316) and
  ReXGradient (156) images are not available yet.
- Geometry: CheXpert boxes are in the image resized to a 512 px shorter side
  (every one of 1,901 boxes inside, boxes reaching both image edges; no other
  frame fits). Overlays for a check by eye are in the campus work folder.
- The few-shot evaluation runs on CheXpert only for now
  ([evaluate_chextemporal.py](evaluation/evaluate_chextemporal.py), `chextemporal`
  stage of `training/run_few_shot.sh`; FEW_SHOT_DIFF_PLAN.md section 6).
