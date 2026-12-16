# Run configs

YAML configs for `training.train_foundation_diff`. A config's values become the arg
defaults; anything you pass on the CLI still overrides it. Each run also writes its fully
resolved parameters to `<save_folder>/run_config.json` (a record of exactly what ran).

## Few-shot FSDiff pipeline

Design, SOTA review and limitations: [../FEW_SHOT_DIFF_PLAN.md](../FEW_SHOT_DIFF_PLAN.md).
Config: [few_shot_6_9_12.yaml](few_shot_6_9_12.yaml). Launcher: `training/run_few_shot.sh`
(activates `fcd_venv`; every stage resumable; never stops processes). Run from the repo:

```bash
cd /cs/labs/josko/sahar_aharon/repos && git pull --ff-only && cd foundation_contrastive_diff
export CLINICAL="<ICU annotation-tool root with Pairs1..8 and Annotations>"
# 0) Stage-0 audit (coverage, per-family GT areas, linearity, val pools, ICU consensus counts)
bash training/run_few_shot.sh audit --sample_cts 4
# 1) Corpus (train-split CTs only), e.g. slice i of 8 on separate GPU nodes, then manifest/stores
nohup bash training/run_few_shot.sh generate 0 8 --scenes_per_ct 8 >| /dev/null 2>&1 &
bash training/run_few_shot.sh manifest
bash training/run_few_shot.sh stores
# 2) Benchmark n_max 64/32/16 (all six arms), then set max_support to chosen_max_support
bash training/run_few_shot.sh benchmark
# 3) Train (flock-protected; resumes from run_root/last.pt automatically)
nohup bash training/run_few_shot.sh train >| /dev/null 2>&1 &
tail -F /cs/labs/josko/sahar_aharon/fcd_runs/run_few_shot_6_9_12/train.log
# 4) Final synthetic evaluation (held-out pathology tasks), then the frozen-recipe ICU evaluation
bash training/run_few_shot.sh eval_synthetic
ARM_A=<layer-fusion arm A best checkpoint> bash training/run_few_shot.sh eval_icu
# 5) Viewable review (ICU-100 panels + F1 at n 1/4/16/64, synthetic val panels) -> review_outputs/, pushed;
#    CONFIG selects the run (e.g. configs/few_shot_6_9_12_run2_density.yaml); safe alongside training
CONFIG=configs/few_shot_6_9_12_run2_density.yaml nohup bash training/run_few_shot.sh review >| review.log 2>&1 &
#    ICU support-format study (consensus k = 1..5, votes at 20% per clinician, one clinician's labels), pushed too
CONFIG=configs/few_shot_6_9_12_run2_density.yaml nohup bash training/run_few_shot.sh support_study >| study.log 2>&1 &
#    Training curves of runs (CPU; default run 2, combined, run 6) and example panels of training episodes and
#    validation tasks with the evaluated heads (--best), both pushed to review_outputs/
bash training/run_few_shot.sh curves
CONFIG=configs/few_shot_6_9_12_run6_coarse_union.yaml bash training/run_few_shot.sh diagnose --best
#    Why runs differ on ICU: heads of several runs side by side (union supports, n = 16): F1 by threshold,
#    predicted area, confidence inside / outside the clinicians' marks, sign agreement, pairs that differ most
bash training/run_few_shot.sh icu_breakdown --heads r2=run_few_shot_6_9_12:dcama \
  comb=run_few_shot_6_9_12_combined:dcama_boolean --compare r2 comb
#    ICU support-kind study (plan section 6): heads of several runs, every support kind, thresholds chosen by
#    cross-validation over patient groups; WORKERS scoring processes, resumable from <runs>/support_kinds_work
bash training/run_few_shot.sh support_kinds --heads r7=run_few_shot_6_9_12_run7_wide_empty:dcama \
  r7n=run_few_shot_6_9_12_run7_no_t2near:dcama --compare r7 r7n
#    ICU support-retrieval study (plan section 6): union labels, support pairs chosen per query (random, nearest
#    frozen CLS difference / current image / combined, guided by the head's support-free map, controls);
#    resumable from <runs>/support_retrieval_work
bash training/run_few_shot.sh support_retrieval --heads r7_fsdiff=run_few_shot_6_9_12_run7_wide_empty:fsdiff \
  r7_dcama=run_few_shot_6_9_12_run7_wide_empty:dcama r7_memory=run_few_shot_6_9_12_run7_wide_empty:memory
#    Held-out training missions (plan section 6): a corpus of validation-split CTs, then each run's heads on
#    fixed episodes of their own missions from training scenes (seen) and from those CTs (held-out)
HELDOUT=/cs/labs/josko/sahar_aharon/fcd_fewshot_supervoxel_heldout
GEN_OUT=$HELDOUT bash training/run_few_shot.sh generate_launch 5 --like_corpus /cs/labs/josko/sahar_aharon/fcd_fewshot_supervoxel \
  --split val --scene_plan base:4 T1wide:1 T2near:1
GEN_OUT=$HELDOUT bash training/run_few_shot.sh manifest && GEN_OUT=$HELDOUT bash training/run_few_shot.sh scene_store
HELDOUT=$HELDOUT bash training/run_few_shot.sh heldout --heads r7=run_few_shot_6_9_12_run7_wide_empty:dcama
# 6) Run 6 (episodes toward the ICU mission, plan 4.6): compare its episodes with the combined run's (CPU),
#    then train it like step 3 with CONFIG=configs/few_shot_6_9_12_run6_coarse_union.yaml
CONFIG=configs/few_shot_6_9_12_combined.yaml bash training/run_few_shot.sh episode_stats \
  configs/few_shot_6_9_12_run6_coarse_union.yaml
# 7) Run 7 (plan 4.7): extra corpus (T1wide + T2near scenes, after run 6 frees the GPU), its store, the
#    no-change pair store; then train with CONFIG=configs/few_shot_6_9_12_run7_wide_empty.yaml
EXTRA=/cs/labs/josko/sahar_aharon/fcd_fewshot_supervoxel_extra
GEN_OUT=$EXTRA bash training/run_few_shot.sh generate_launch 5 --like_corpus /cs/labs/josko/sahar_aharon/fcd_fewshot_supervoxel \
  --first_scene 16 --scene_plan T1wide:2 T2near:2 --empty_scene_prob 0 --device_calls_per_ct 1
GEN_OUT=$EXTRA bash training/run_few_shot.sh generate_status
GEN_OUT=$EXTRA bash training/run_few_shot.sh manifest && GEN_OUT=$EXTRA bash training/run_few_shot.sh scene_store
CONFIG=configs/few_shot_6_9_12_run7_wide_empty.yaml bash training/run_few_shot.sh nochange_store
# 8) Run 7 with ellipse labels (plan 4.8; every support and query label an ellipse, epochs selected with ellipse
#    supports): run 7's run root files, then train; compare with run 7 on ICU
R=/cs/labs/josko/sahar_aharon/fcd_runs
mkdir -p $R/run_few_shot_6_9_12_run7_ellipse
cp $R/run_few_shot_6_9_12_run7_wide_empty/{benchmark.json,val_selection_manifest.json} $R/run_few_shot_6_9_12_run7_ellipse/
CONFIG=configs/few_shot_6_9_12_run7_ellipse.yaml nohup bash training/run_few_shot.sh train >| train_ellipse.log 2>&1 &
bash training/run_few_shot.sh support_kinds --kinds consensus_1 --heads r7=run_few_shot_6_9_12_run7_wide_empty:fsdiff \
  r7e=run_few_shot_6_9_12_run7_ellipse:fsdiff --compare r7 r7e
```

Change types (tier codes in configs and corpora): T1 = Generic edits, T1wide = Wide generic edits, T2 = Finding
mimics, T2near = Near-validation mimics (`supervoxel_tasks.TIER_NAMES`; text and reports use the names).

T1wide / T2near scenes live in the extra corpus of step 7; run 7 trains on both, and
`configs/few_shot_6_9_12_run7_no_t2near.yaml` is the optional run without T2near. Outputs: `benchmark.json`, `metrics.csv`,
`validation_epochNNN.json` (incl. `shuffled:<arm>` support-neglect check), `best_<arm>.pt`,
`eval_icu_*/summary.json` (per support mode: draw mean/SD, 95% pair-bootstrap CI, ensemble,
retrieval, 5x5 reader matrix, paired differences), `table_*.csv`, `curves_*.png`.
Publish aggregate JSON/CSV/PNG only; never scans, masks, identities or weights. The `review` stage's
panels show ICU-100 pairs (already tracked here) and synthetic validation DRRs, like earlier `review_outputs/`.

## Block-9 architecture x training-data sweep

Use [architecture_data_block9_aug.yaml](architecture_data_block9_aug.yaml) with
[training.train_architecture_data_ablation](../training/train_architecture_data_ablation.py).
This is a separate experiment; existing launchers/checkpoints are unchanged.

The matrix trains **36 fresh independent models**. The original launcher runs
them sequentially; the shared-backbone launcher below trains three heads together:

| Arm | Temporal head | Patch features |
| --- | --- | --- |
| B0 | Existing bidirectional cross-attention + DPT | Original |
| B1 | Joint global self-attention + learned prior/current role vectors + DPT | Original |
| B2 | Same as B1 | Fixed noise-derived subspace projection |

Each arm uses 10/25/50/100% of **training patients**, not exact percentages of
the approximately16k training pairs, with seeds42/43/44. Selected patient
prefixes are nested; all their reconstructions/variants remain together.
Validation/test are unchanged. Selection inventories, actual pair fractions,
IDs and hashes are saved per cell. Balanced-sampling weights use only the
selected subset.

All arms use frozen RAD-DINO **block9**, its own CLS and final LayerNorm,
upright preprocessing, online train-only photometric augmentation, and
equal-weight CE + positive/negative Dice at GT0.001. Augmentation is a matched
control, not a demonstrated significant improvement. No last-layer cache,
image reconstruction, reverse-map supervision, or encoder fine-tuning is used.
B1-B0 measures global attention and image-role embeddings together; it does
not isolate their individual contributions.

The original equal-compute recipe below uses
`floor(N_full / effective_batch)` optimizer updates per evaluation slot.
There are30slots, with two slots' worth of warmup, at effective batch32.
Smaller subsets are sampled repeatedly to receive **the same updates, sample
draws, LR schedule and validation frequency** as the full-data model.
Slots are not subset-specific epochs. Nonfinite outputs/gradients and partial
accumulation stop the cell; updates are never silently skipped.

### Required diagnostic and benchmark gates

RAD-DINO is DINOv2; [INSID3](https://arxiv.org/abs/2603.28480) primarily
studies DINOv3 and reports weaker bias in DINOv2. B2 removes a fixed
noise-estimated feature subspace, **not pretrained positional embeddings**.
It projects all patch features before the global head, affecting both intra-
and cross-image attention. It is INSID3-inspired, not its selective
matching/clustering pipeline. Useful anatomy may also be removed.

Before executing any command, verify dataset/storage ownership, current
training processes on every relevant node, free storage, and CUDA availability.
Run from the study folder in the existing campus environment. Do not launch
multiple sweep processes against the same run root. Commands do not connect to campus, delete old runs, or publish clinical images.
The benchmark wrapper below commits/pushes a compact metrics-only export only
when explicitly given `--publish`.
Exclusive root/cell lock files reject concurrent launches. If a machine reboot
or forced termination leaves a lock, verify the recorded host's process is
no longer running before removing **only that named lock file** and resuming.

First run the diagnostic with `debias_rank`/`diagnostic_sha256` still null:

```bash
python -u -m training.train_architecture_data_ablation \
  --config configs/architecture_data_block9_aug.yaml --mode diagnose
```

This writes the fixed basis, a JSON table/hash, and rank-vs-positional-gap/
feature-retention curves under the configured `diagnostic_file`.
Noise is seeded independent Gaussian RGB pixels clipped to[-3,3], mapped
to[0,1], then processed by the same frozen block9/preprocessing. Basis
estimation uses one noise image; positional-gap diagnostics use two independent
noise images. Feature retention uses training-only pairs, never val/test.
Rank0 is the no-projection diagnostic control.

Inspect the curves. Choose one explicitly evaluated nonzero rank and paste its
diagnostic SHA256 into the config. There is **no automatic rank choice or
claim that debiasing works**. If the evidence does not support it, revise the
experiment rather than silently substituting B1. Do not transfer INSID3's
500-component DINOv3 setting. Lock the config before benchmarking/test use.
Diagnostic output is never overwritten; use a new diagnostic path when
data, code, extraction, environment or noise settings change.

```bash
python -u -m training.train_architecture_data_ablation \
  --config configs/architecture_data_block9_aug.yaml --mode benchmark
```

For the approved rank8 pilot, the
[benchmark wrapper](../training/run_architecture_benchmark.py) reads and checks
the diagnostic hash automatically, creates `locked_rank8.yaml` under the run
root (outside Git), and runs **benchmark only**:

```bash
python -u -m training.run_architecture_benchmark \
  --config configs/architecture_data_block9_aug.yaml --rank 8 --publish
```

It preserves the source YAML and refuses to overwrite an incompatible lock.
The helper is separate from the diagnostic/training provenance source set, so
adding it does not invalidate already-generated diagnostics. Existing feature
code, data, environment and the saved basis still must match exactly.

On success, `--publish` uses the existing scoped campus publisher to commit
and push only a new `results/architecture_data_benchmark_*/summary.json`.
This includes rank curves, feature-retention metrics, benchmark timing/GPU
memory, recipe and source hashes. It excludes patient/pair IDs, paths, scans,
logs, annotations, basis and model weights. The disposable benchmark's
validation scores are **not a trained-model result**. Publication failure
stops explicitly; after resolving it, `--export-only --publish` exports the
saved benchmark without repeating GPU work.

When the benchmark is approved for the full sweep, use the generated locked
config path printed by the helper, not the original YAML with null rank/hash.
Do not launch the sweep as part of this benchmark step.

The benchmark trains a disposable B2 head with warmup followed by at least
100measured batches, actual augmentation/accumulation/diagnostics, and full
validation. It records GPU memory and code/config/data/basis provenance, but
no model checkpoint. If memory fails, reduce microbatch and increase
accumulation in the **shared config**, retaining effective batch32; use a
fresh run root and rerun the benchmark. CPU tests do not establish GPU capacity.

### Launch, resume, and outputs

#### ICU100 OV evaluation of the subset-epoch models

**Presentation-metric rescoring of the saved run (CPU only):**

```bash
bash training/rescore_subset_clinical_many.sh
```

The [rescoring helper](../evaluation/rescore_subset_clinical_many.py) reads the
existing twelve-model predictions from the completed ICU100run, without model
construction, GPU inference or training. The
[short launcher](../training/rescore_subset_clinical_many.sh) uses the known
`clinical100_subset_seed42_20261127_153538_98466` campus inference and original
OV report by default; `INFERENCE_DIR`/`ORIGINAL_REPORT` may select another
compatible saved run. It launches in the background, prints its log/output,
does not stop/restart any training, and pushes a **new** aggregate-only report.
Old predictions, checkpoint files and report outputs are never overwritten.

The presentation's0.509531score is **one-to-many pooled detection F1**, not
the original OV one-to-one metric. Rescoring keeps the same strict thresholds
0.1/0.25/0.5/0.75/0.9 and separate-sign CC>250equivalent512^2, and reports:

- `one_to_many`: each model/reference8-connected region counts once when any
  same-sign partner overlaps or touches it (including diagonal neighbours).
  Pool matched-region counts from both sides over100pairs, divide by the total
  number of model+reference regions, then average the five reader scores.
- `one_to_one_presentation`: overlap-only greedy matching, **model first**,
  reproducing the presentation's companion reference metric.
- `one_to_one_legacy`: overlap-only greedy matching, **reference first**,
  reproducing every previously exported per-reader OV score at1e-12tolerance.

These are different definitions, not interchangeable labels. The presentation
also used **fusion Arm A (blocks6/9/12, CE-only)**, not the current single-block9
CE+Dice architecture. The helper re-evaluates the committed old Arm A masks on
the same current annotations and requires exact reproduction of **0.5095313748
one-to-many** and **0.4751602245model-first one-to-one** before publishing.
Its reference-first one-to-one value is0.4739974338.

Saved inference/input hashes, geometry and original evaluator-source identities
are verified. Original annotation rasterization is retained, with runtime
warning and nonpositive-radius record counts explicitly exported; no silent
annotation cleanup is introduced. Locally, all100baseline masks and500reader
annotations reproduced the presentation values despite34rasterizer warnings
from18nonpositive-radius records. This is a reproducibility check, not proof
that those annotations are clinically valid.

The fixed headline remains0.75/CC250; threshold sweeps stay exploratory.
Results include both metrics side-by-side, exact aggregate matching counts per
reader, data-size/threshold plots and the reproduced historical baseline.
No scans, case identities, raw predictions, annotation files or weights are
published. Use `--help` on the launcher or Python helper for direct usage.

Use [evaluate_subset_clinical_ov.py](../evaluation/evaluate_subset_clinical_ov.py)
to evaluate **all 12 seed42 best checkpoints** (B0/B1/B2 at10/25/50/100%)
against the existing100ICUpairs and five clinician annotations. Checkpoints
must belong to fully completed subset-epoch groups. Their exact saved weights,
best validation score/epoch, architecture, update budget and training-source
hashes are verified before inference. No ICU score is used to select weights.

The frozen block9encoder is run once per prior/current image and shared by all
selected heads. Online photometric augmentation is disabled at evaluation.
Predictions are restored with the inverse training orientation to each current
image's native array/affine before thresholding. No crop, sharpening, smoothing,
image reconstruction or new geometric correction is added.

Operating points: **sign-specific 8-connected CC area >250**, scaled by
native image area/512^2, at signed thresholds **0.1/0.25/0.5/0.75/0.9**.
Threshold and component-area comparisons are strict. The fixed headline is
**0.75/CC250**; the remaining thresholds are an exploratory sweep, not a
confirmatory best-setting selection. Filtering uses the same shared helper as
the previous fusionOV. Every model/threshold runs the actual legacyOV script;
all positive/negative/combined per-clinician pooled component F1 values are
checked against reference-first one-to-one counts at tolerance1e-12.
Historical boosted per-pair PAI and pixel Dice are not component detection F1.
This is not exact Itamar historical cleanup.

For the short campus launch on **cas703**, use
[run_subset_clinical_ov.sh](../training/run_subset_clinical_ov.sh):

```bash
bash training/run_subset_clinical_ov.sh --stop-training
```

`--stop-training` explicitly authorizes stopping only the owned subset-epoch
sweep with the exact configured run root and its descendants. Ownership,
start time and command identity are checked before signalling individual PIDs.
Other jobs are not terminated; any remaining training job blocks evaluation.
Omit the flag if training is already stopped. Existing checkpoints are kept;
work after the latest completed epoch may be lost.

The script activates the campus environment, checks all four seed42 groups,
launches the twelve-model GPU evaluation with a unique background log, and
pushes the aggregate export on success. A launcher lock prevents duplicate
script launches. It prints PID/log/report paths and checks startup; process
liveness is not successful evaluation. No code pull or automatic training
restart is performed. Use `--help` for the short usage message.

Alternatively, run the evaluator directly from the study folder with a unique
inference/output directory:

```bash
CFG=/cs/labs/josko/sahar_aharon/fcd_runs/run_architecture_data_block9_aug/locked_rank8.yaml
SUBSET=/cs/labs/josko/sahar_aharon/fcd_runs/run_architecture_data_block9_aug_subset_epochs
PRED=/cs/labs/josko/sahar_aharon/fcd_runs/clinical100_subset_seed42_$(date +%Y%m%d_%H%M%S)_$$
OUT=results/clinical100_subset_seed42_ov_$(date +%Y%m%d_%H%M%S)_$$

python -u -m evaluation.evaluate_subset_clinical_ov \
  --config "$CFG" --run-root "$SUBSET" \
  --clinical-root "/cs/labs/josko/sahar_aharon/repos/python_files/annotation tool" \
  --inference-dir "$PRED" --out-dir "$OUT" --device cuda --publish
```

CUDA inference refuses to start while another owned training job is detected
on the same node. Do not silently kill or restart it. Use `--device cpu` to
leave GPU training running (slower), or explicitly stop the verified owned
training process tree after preserving its checkpoint. The script itself
does not stop processes or change training-source files/configs.

Raw signed-score NIfTIs, case-level identity/hash records and full legacyOV
outputs remain in the external `$PRED` directory on campus. No scan-overlay
rendering is requested. Inference completion records cover every selected
model/pair and its prediction hash. With `--reuse-inference`, an existing
complete `$PRED` is verified and scored without encoder/GPU work; use a new
`--out-dir`. Incomplete/corrupt inference, changed clinical inputs, changed
annotations or checkpoint mismatches fail explicitly rather than being skipped.

`--publish` commits/pushes only the explicit aggregate-file allowlist:
`summary.json`, `protocol.json`, `checkpoints.csv`, `per_clinician.csv`,
`threshold_summary.csv`, `threshold_sweep.png`, `data_fraction_f1.png`, and
`index.md`, with a100MiB guard. No raw image, patient/case identity, prediction,
log, annotation, basis or weight enters that export. The protocol contains
aggregate input/prediction hashes and evaluation-source hashes. Publication
does not pull or modify an active training source. A push conflict stops
explicitly; preserve the completed reports and resolve Git separately.

These100cases have been evaluated repeatedly: comparisons remain
**exploratory**, not untouched test generalization or statistical superiority.
Reader-score sampleSD is not training-seed uncertainty or a confidence interval.
The synthetic held-out test remains a separate evaluation.

Focused validation:

```bash
python -m unittest evaluation.test_subset_clinical_ov evaluation.test_evaluate_fusion_ov
```

#### Subset-sized epochs, all fractions before seed repeats (current recipe)

Use [train_subset_architecture_ablation.py](../training/train_subset_architecture_ablation.py)
for the revised data-size experiment. It reuses the unchanged shared B0/B1/B2
training, loss, sampling, diagnostics and checkpoint helpers, but changes the
epoch budget and group order:

- Seed42: **10% -> 25% -> 50% -> 100%**, then the same fractions for seed43,
  then seed44. All three architecture heads still train together in each group.
- Each epoch draws `ceil(N_selected_pairs / 32) * 32` pairs from **only the
  selected patients**, using the same balanced replacement sampler. Rounding
  adds fewer than32draws. It is not a no-replacement pass over every pair.
- Each model trains30subset-sized epochs. Warmup spans two such epochs,
  followed by cosine decay over that group's actual optimizer-update budget.
  B0/B1/B2 have identical budgets within a fraction/seed, but smaller subsets
  get fewer updates. Actual selected pair counts, not nominal patient fractions,
  determine the budget.
- Validation uses the same full clean split after every subset epoch, with
  best-checkpoint selection unchanged. Final test evaluation remains separate.
- This is **equal nominal subset exposure**, not the previous equal-compute
  experiment. Keep old results labelled and separate; do not combine them in
  one controlled learning curve or continue their weights/optimizers.

The existing external rank/hash lock and noise basis are reused unchanged.
Use a **new output directory** and a matching new benchmark. Do not stop or
edit a running experiment implicitly; first verify its owned process tree and
preserve its completed checkpoints.

```bash
CFG=/cs/labs/josko/sahar_aharon/fcd_runs/run_architecture_data_block9_aug/locked_rank8.yaml
SUBSET=/cs/labs/josko/sahar_aharon/fcd_runs/run_architecture_data_block9_aug_subset_epochs

python -u -m training.train_subset_architecture_ablation \
  --config "$CFG" --run-root "$SUBSET" --mode benchmark --publish
```

The disposable all-head benchmark validates the revised source/config/data
identity and publishes a numeric schedule table with exact pair counts,
updates/epoch, draws/epoch, warmup and total updates for all fraction/seed
groups. It does not choose a new debias rank or start full training.

After inspecting the benchmark, launch with a unique background log:

```bash
python -u -m training.train_subset_architecture_ablation \
  --config "$CFG" --run-root "$SUBSET" --mode sweep --resume --publish
```

Group checkpoints record `epoch_budget`, `group_order` and `subset_budget`
along with the three independent optimization/RNG states. Old equal-update
checkpoints and benchmarks are incompatible and are never silently reused.
Resume restores the latest completed **subset epoch** for that group.
The inherited log label `slot` now refers to a subset-sized epoch.

CPU-only progress publication uses the new entry point too:

```bash
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -u -m training.train_subset_architecture_ablation \
  --config "$CFG" --run-root "$SUBSET" --mode report --publish
```

The compact report includes exact per-group budgets, best and latest
validation metrics, sign-specific prediction areas and measured epoch timings.
Only numeric metrics/source hashes are published; patient IDs, paths, images,
features and weights remain on campus. Existing no-pull publication behavior
is retained. Smaller epochs reduce excessive repetition, **not all risk of
overfitting**; inspect validation curves before extending the study.

#### Original equal-update shared-backbone launcher

[train_shared_architecture_ablation.py](../training/train_shared_architecture_ablation.py)
trains B0/B1/B2 together for one fraction/seed, with **one frozen-backbone pass
per image and one augmentation per sampled pair**. Each head sees exactly the
same augmented features, has its own loss/optimizer/scheduler/best checkpoint,
and receives the full update budget. Head forward/backward graphs run
sequentially within a batch to limit memory; this is joint multi-head training,
not three independent CUDA processes. The four fractions and three seeds remain
sequential groups: 12 jobs, each producing three independent trained heads.

Use the existing external `locked_rank8.yaml`, but a **new shared run root**.
The old sequential run/checkpoints stay untouched and are not warm-started.
Existing noise diagnostics remain valid because no diagnostic/backbone/head
source is changed; the new shared code is additionally hashed in the benchmark
and checkpoints. The earlier single-head benchmark is not sufficient.

After confirming the old launcher and its exact owned child processes are stopped:

```bash
CFG=/cs/labs/josko/sahar_aharon/fcd_runs/run_architecture_data_block9_aug/locked_rank8.yaml
SHARED=/cs/labs/josko/sahar_aharon/fcd_runs/run_architecture_data_block9_aug_shared

python -u -m training.train_shared_architecture_ablation \
  --config "$CFG" --run-root "$SHARED" --mode benchmark --publish
```

This benchmarks all three heads with warmup, at least100measured batches and
full validation. After reviewing its GPU memory/timing, launch:

```bash
python -u -m training.train_shared_architecture_ablation \
  --config "$CFG" --run-root "$SHARED" --mode sweep --resume --publish
```

Use a unique background log/nohup for a long run. Every group logs batch1 and
every100batches, then prints all three validation Dice values at each slot.
Atomic `fraction_*/shared_last.pt` snapshots save all three optimization states
and shared RNG/sampler position together at completed slots. Resume restores
the whole group, not an individual arm. Best/last inference-compatible
checkpoints and numeric metric CSVs are exported under B0/B1/B2 separately.
An interrupted first slot without a saved group snapshot is not resumable;
preserve the artifacts and resolve the failure before choosing a new run root.

For a compact progress report while training is active:

```bash
python -u -m training.train_shared_architecture_ablation \
  --config "$CFG" --run-root "$SHARED" --mode report --publish
```

Report mode needs no GPU/encoder. It reads atomic snapshots and publishes only
aggregate numeric metrics, including positive/negative predicted areas to
help spot all-unchanged predictions. No patient IDs, images, annotations, paths,
features or weights enter the export. Benchmark/sweep `--publish` likewise
exports a compact summary after successful completion. The scoped publisher
never pulls or changes training code during a run. A push conflict fails
explicitly; preserve the saved report and resolve Git separately.

Finite losses and a successful memory benchmark do not guarantee useful
learning. Inspect signed/positive/negative Dice, prediction areas and nuisance
FPs over validation slots; do not treat early all-unchanged predictions as
either proven permanent collapse or successful localization.

#### Original sequential launcher

After inspecting a successful compatible GPU benchmark, one command starts
the sweep:

```bash
python -u -m training.train_architecture_data_ablation \
  --config configs/architecture_data_block9_aug.yaml --mode sweep
```

Each cell runs in a separate process with a unique log under `run_root/logs`.
The parent does not keep an encoder on the GPU during child training.
A failure stops orchestration with the child log path displayed. After checking
that the previous process is no longer running, resume the same unchanged
experiment:

```bash
python -u -m training.train_architecture_data_ablation \
  --config configs/architecture_data_block9_aug.yaml --mode sweep --resume
```

Resume is from the last completed evaluation slot, with full model/optimizer/
scheduler/sampler/augmentation RNG state restored. Partial-slot work is
repeated. Completed cells are skipped only after verifying identity, configured
updates, and best/last/result/CSV hashes; corrupt/incompatible artifacts fail.
No weights are carried between fractions or arms.

Every cell saves inference-compatible best/last checkpoints and a non-trainable
basis buffer for B2. Best selection uses the existing pooled signed Dice on
**pathology pairs with active GT0.001**, excluding empty-GT pairs. The final
fixed synthetic test evaluation reports signed/positive/negative change-only
Dice at GT0.001 and0.05, macro Dice, component F1 and nuisance FP mean/p95/max.
Diagnostic threshold tables are also saved; their all-pathology aggregates
can differ from active-reference-only checkpoint selection.

The root contains `results.csv`, per-seed `paired_differences.csv`,
`summary.json` (means/sampleSD), and `learning_curves.png` against actual
patient/pair counts. Seeds vary both subset membership and training randomness.
Three seeds are not proof of statistical significance.
Clinical100 is not automatically evaluated or used for tuning; any later
comparison must use one locked protocol and remain exploratory.

Focused local validation:

```bash
python -m unittest training.test_architecture_data_ablation \
  training.test_dpt_head.DPTCrossAttentionTests \
  training.test_dpt_head.SingleLayerCrossAttentionTests
```

## Compact A/B/Itamar prediction transfer

Run `bash training/export_fusion_predictions.sh` on campus after updating Git.
This exports and publishes 100 compressed NumPy files plus a JSON manifest for
making collages locally, without rendering campus collages or transferring scans.
Each `pairN.npz` contains `A`, `B`, and `Itamar` signed int8 masks in original
current-image array coordinates; transpose arrays for display. No raw scores,
scans, annotations, weights, or scan-containing PNGs are exported.

A/B use the published OV input hashes and the strict 0.75/CC250 operating point.
The historical baseline is located by the committed prediction-hash reference,
restored with the legacy crop mapping, and thresholded at zero. Historical lmm5
substitutions for pairs99/100 remain explicitly labelled in the manifest.
The two postprocessing pipelines are not equivalent. Missing or changed inputs
abort before publication; export size must stay below 100 MiB.
Pass `--baseline-root PATH` to the launcher if the historical predictions are
outside the default repository `python_files` directory.

## Clinical100 fusion OV: threshold 0.75 and CC cutoff 250

After saved inference finishes for all seven arms, use
[training/run_fusion_ov.sh](../training/run_fusion_ov.sh). It selects the latest
`clinical100_*` directory in the fusion run, or the explicit `CLINICAL_RUN`
environment variable. It does not rerun inference or require GPU access.

The fixed operating point retains scores strictly above +0.75 or below -0.75,
then keeps sign-specific 8-connected components strictly larger than250pixels
at512x512-equivalent area. Native-resolution area cutoffs scale with image area.
Original scores and annotations are unchanged. This is the requested threshold/CC
setting, **not exact Itamar legacy cleanup**: the historical `Prediction.py`
postprocess removes high-magnitude scores and applies additional intensity cleanup.
Do not label these operations equivalent.

The evaluator runs the original OV implementation on temporary filtered signed
masks in original coordinates, with further filtering disabled. It independently
verifies all15per-reader detection-F1 values per arm against the filtered masks.
Outputs include full human/model agreement matrices and aggregate plots, consensus
sensitivity, HMDR/UDPP, per-clinician F1, source hashes and a seven-arm summary.
Historical per-pair PAI retains its original empty/one-sided conventions and is
not detection F1. The reused clinical cohort remains exploratory.

Only compact OV outputs are committed/pushed under a unique
`results/clinical100_fusion_ov_thr075_cc250_*` directory, with a100MiB guard.
No raw scans, scan overlays, model weights or prediction/probability NIfTIs
are exported. Per-case image rendering is disabled. Temporary filtered maps are
removed after scoring; originals on campus are preserved.

```bash
bash <<'BASH'
set -euo pipefail
cd /cs/labs/josko/sahar_aharon/repos
git status --short --branch
test "$(git branch --show-current)" = main || { echo "Not on main"; exit 1; }
git pull --ff-only origin main
cd /cs/labs/josko/sahar_aharon/repos/foundation_contrastive_diff
source /cs/labs/josko/sahar_aharon/fcd_venv/bin/activate
export LD_LIBRARY_PATH="/usr/local/APP/nvidia/$(awk '{print $8}' /proc/driver/nvidia/version)/lib:${LD_LIBRARY_PATH:-}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
RUN=/cs/labs/josko/sahar_aharon/fcd_runs/run_layer_fusion_6_9_12_ce_30
LOG="$RUN/ov_thr075_cc250_$(date +%Y%m%d_%H%M%S)_$$.log"
nohup bash training/run_fusion_ov.sh > "$LOG" 2>&1 < /dev/null &
PID=$!
echo "PID=$PID LOG=$LOG"
sleep 5
if ! kill -0 "$PID" 2>/dev/null; then tail -n 100 "$LOG"; exit 1; fi
tail -n 60 -F "$LOG"
BASH
```

No NVIDIA diagnostic is mandatory because this evaluates saved maps on CPU.
Ctrl+C stops log viewing only. Successful completion automatically pushes the
small OV export, which can then be pulled on the development workstation.

## Joint A/B Layer Fusion (CE-only)

Implemented locally; commit and push the implementation to `main` before using
the campus block. See [the architecture/experiment record](../LAYER_FUSION_6_9_12_PLAN.md)
and [the configuration](layer_fusion_6_9_12_ce_30.yaml).

One frozen RAD-DINO pass per image extracts normalized blocks6/9/12 for all
seven independent heads:

- **A:** concatenate depths, project2304->96, temporal cross-attention, DPT.
- **B:** three768->96 projections and separate temporal attention streams;
  concatenate their signed differences and fuse288->96 before the same decoder.
- **S6/S9/S12:** fresh CE-only single-depth controls.
- **R9A/R9B:** repeat block9 features/CLS through A/B respectively, matching
  each architecture's parameter count. These are not identical-capacity controls
  for both architectures interchangeably.

All arms see the same sampled pairs and realized train-only augmentation.
Backpropagation is sequential across heads, with no retained/shared head graph;
optimizers, schedulers, best epochs and inference checkpoints are independent.
Unused output-only latent projections are frozen, not claimed as CE-trained.
Both synthetic online evaluation and clinical inference load the exact ordered
sources/normalization/fusion recorded in each checkpoint. Last-K caches cannot
stand in for these features.

The fixed recipe is30epochs, seed42, batch16/accum2, learning rate0.0003,
weight decay0.01, two-epoch warmup and cosine decay. CE-only means
`loss_mode: ce_dice`, `w_ce: 1`, `w_dice: 0`, equal class weights and GT cutoff0.001.
Select best checkpoints at prediction0.5/GT0.001. Log unfiltered0.5/0.75 sweeps
against GT0.001/0.05; CC>50/250 evaluation is separate and does not select weights.
Prior CE+Dice runs are context, not matched controls.

### Campus launch

This starts **one joint job**, not separate A/B processes. It never overwrites
the completed depth-ablation run or broad-stages unrelated campus work.

```bash
bash <<'BASH'
set -euo pipefail
cd /cs/labs/josko/sahar_aharon/repos
git status --short --branch
test "$(git branch --show-current)" = main || { echo "Not on main; stopping."; exit 1; }
git pull --ff-only origin main
cd /cs/labs/josko/sahar_aharon/repos/foundation_contrastive_diff
source /cs/labs/josko/sahar_aharon/fcd_venv/bin/activate
export LD_LIBRARY_PATH="/usr/local/APP/nvidia/$(awk '{print $8}' /proc/driver/nvidia/version)/lib:${LD_LIBRARY_PATH:-}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=name,driver_version,memory.total,memory.free --format=csv
else
    echo "nvidia-smi is not on PATH (optional diagnostic); checking CUDA with PyTorch."
fi
python -c 'import torch; print("PyTorch:", torch.__version__, "CUDA:", torch.cuda.is_available()); assert torch.cuda.is_available(), "CUDA unavailable"; print("GPU:", torch.cuda.get_device_name(0)); free,total=torch.cuda.mem_get_info(); print(f"GPU memory: {free/2**30:.2f} GiB free / {total/2**30:.2f} GiB total")'
test -f training/run_layer_fusion.sh || { echo "Fusion implementation is not checked out; commit/push it first."; exit 1; }
if pgrep -u "$USER" -af 'training[.](train_foundation_diff|train_layer_ablation|run_ce_dice_clinical|run_upright_clinical)|training/run_layer_(ablation|fusion)[.]sh'; then
    echo "Existing training/pipeline detected. Do not overlap GPU jobs."
    exit 1
fi
export HEAD_CONFIG=configs/layer_fusion_6_9_12_ce_30.yaml
RUN=/cs/labs/josko/sahar_aharon/fcd_runs/run_layer_fusion_6_9_12_ce_30
mkdir -p "$RUN"
LOG="$RUN/pipeline_$(date +%Y%m%d_%H%M%S)_$$.log"
touch "$LOG"
nohup bash training/run_layer_fusion.sh >> "$LOG" 2>&1 < /dev/null &
PID=$!
echo "PID=$PID log=$LOG"
sleep 5
if ! kill -0 "$PID" 2>/dev/null; then
    tail -n 100 "$LOG"
    exit 1
fi
tail -n 40 "$LOG"
BASH
```

The inherited launcher audits patient/group separation and image/GT availability,
then gates training on a fresh10warmup+100measured-batch benchmark. It benchmarks
the actual seven heads, includes diagnostic work and sampled validation, and
records per-arm specifications/parameter counts and training/validation peak
memory in `checkpoints/benchmark.json`. This is a timing estimate, not a speed or
memory guarantee. Warmup rounds up to complete accumulation steps if accumulation
changes. The preflight dataset must match the training config.
Real training reinitializes from the original seed after the
benchmark; benchmark updates are not warm-start weights. If resources fail,
choose a smaller common microbatch in a new config/run directory, preserving
effective batch size where practical. Do not change batch size mid-run.

For an explicitly reduced A/B-only experiment, use a copied config with
`fusion_arms: [A, B]` and distinct `save_folder`/`plots_folder`; all other settings
and provenance gates still apply. The default keeps all planned controls.

Rerunning the launch block after a stopped process resumes the shared completed
epoch. Configuration, source hashes, manifest and backbone identity must match.
Outputs are `checkpoints/arm_A`, `arm_B`, `arm_S6`, `arm_S9`, `arm_S12`,
`arm_R9A`, `arm_R9B`: each has best/last inference weights, metrics and diagnostics.
`shared_last.pt` alone owns optimizer/scheduler/RNG state and resume boundaries.
After completion the launcher publishes only scoped metrics/provenance,
diagnostics and augmentation preview into `results/layer_fusion_ablation_*`,
not weights, source NIfTIs or caches. Clinical evaluation remains a separate,
validation-selected step.

### Campus monitoring

Do not pull code while the experiment is running.

```bash
bash <<'BASH'
set -euo pipefail
cd /cs/labs/josko/sahar_aharon/repos
git status --short --branch
git --no-pager log -1 --oneline
cd /cs/labs/josko/sahar_aharon/repos/foundation_contrastive_diff
source /cs/labs/josko/sahar_aharon/fcd_venv/bin/activate
export LD_LIBRARY_PATH="/usr/local/APP/nvidia/$(awk '{print $8}' /proc/driver/nvidia/version)/lib:${LD_LIBRARY_PATH:-}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=name,driver_version,memory.total,memory.free --format=csv
else
    echo "nvidia-smi is not on PATH (optional diagnostic); checking CUDA with PyTorch."
fi
python -c 'import torch; print("PyTorch:", torch.__version__, "CUDA:", torch.cuda.is_available()); assert torch.cuda.is_available(), "CUDA unavailable"; print("GPU:", torch.cuda.get_device_name(0)); free,total=torch.cuda.mem_get_info(); print(f"GPU memory: {free/2**30:.2f} GiB free / {total/2**30:.2f} GiB total")'
RUN=/cs/labs/josko/sahar_aharon/fcd_runs/run_layer_fusion_6_9_12_ce_30
LOG=$(find "$RUN" -maxdepth 1 -name 'pipeline_*.log' -type f | sort | tail -n 1)
test -n "$LOG" || { echo "No fusion pipeline log found."; exit 1; }
tail -n 60 -F "$LOG"
BASH
```

## Completed: Single-Layer Depth Ablation

See [the experiment plan](../LAYER_DEPTH_ABLATION_PLAN.md). One frozen RAD-DINO
pass per image supplies blocks6/9/12 to three independent, identically initialized
cross-attention+DPT heads. Each head sees one depth only, including that depth's
CLS token; frozen final LayerNorm is applied consistently. Thirty epochs with a
two-epoch warmup and30-epoch cosine schedule. This is a shorter-budget screening
experiment, not proof of converged rankings.

```bash
bash <<'BASH'
set -euo pipefail
cd /cs/labs/josko/sahar_aharon/repos
git pull --ff-only
cd foundation_contrastive_diff
source /cs/labs/josko/sahar_aharon/fcd_venv/bin/activate
export LD_LIBRARY_PATH="/usr/local/APP/nvidia/$(awk '{print $8}' /proc/driver/nvidia/version)/lib:${LD_LIBRARY_PATH:-}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
if pgrep -u "$USER" -af 'training[.](train_foundation_diff|train_layer_ablation|run_ce_dice_clinical|run_upright_clinical)|training/run_layer_ablation[.]sh'; then
    echo "Existing training/pipeline detected. Do not overlap GPU jobs."
    exit 1
fi
RUN=/cs/labs/josko/sahar_aharon/fcd_runs/run_layer_depth_6_9_12_aug_30
mkdir -p "$RUN"
LOG="$RUN/pipeline_$(date +%Y%m%d_%H%M%S)_$$.log"
touch "$LOG"
nohup bash training/run_layer_ablation.sh >> "$LOG" 2>&1 < /dev/null &
PID=$!
echo "PID=$PID log=$LOG"
sleep 5
if ! kill -0 "$PID" 2>/dev/null; then
    tail -n 100 "$LOG"
    exit 1
fi
tail -n 30 "$LOG"
BASH
```

The launcher preflights data, benchmarks10warmup+100measured batches, and starts
fresh30epoch training only after benchmark success. It reports estimated epoch
time including sampled validation/diagnostics, not a guaranteed speedup.
Check `checkpoints/benchmark.json`. Do not change batch size mid-run; if the
benchmark fails due to memory, choose one smaller microbatch for all heads and
use a new matching run directory/config.

Rerunning the same command resumes `checkpoints/shared_last.pt` if present.
Resume rejects changes to training code/config/manifest/backbone identity.
Each `checkpoints/layer_06`, `layer_09`, `layer_12` has separate best/last
inference checkpoints and diagnostics. At completion the launcher automatically
publishes only metrics/provenance/diagnostic artifacts, not weights or scans.
Clinical100 evaluation remains a separate step after synthetic-validation
selection, not a clinical-driven branch-selection sweep.

### Export selected layer prediction maps after completion

The repository includes [training/export_layer_maps.sh](../training/export_layer_maps.sh);
no script needs to be saved in the home directory. It runs inference only on up to
32 validation cases: two cases per block/pathology with a Dice advantage above0.05,
one seeded control per pathology, and four high-FP nuisance cases. Change-group IDs
are not repeated; this does not guarantee distinct patients. Selection uses the
existing prediction0.5/GT0.05 diagnostics, not clinical labels.

Run the following on campus (never connect to campus automatically from another
workstation):

```bash
bash <<'BASH'
set -euo pipefail
cd /cs/labs/josko/sahar_aharon/repos
git status --short --branch
test "$(git branch --show-current)" = main || { echo "Not on main; stopping."; exit 1; }
git pull --ff-only origin main
cd /cs/labs/josko/sahar_aharon/repos/foundation_contrastive_diff
source /cs/labs/josko/sahar_aharon/fcd_venv/bin/activate
export LD_LIBRARY_PATH="/usr/local/APP/nvidia/$(awk '{print $8}' /proc/driver/nvidia/version)/lib:${LD_LIBRARY_PATH:-}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -c 'import torch; print("PyTorch:", torch.__version__, "CUDA:", torch.cuda.is_available()); assert torch.cuda.is_available(), "CUDA unavailable"; print("GPU:", torch.cuda.get_device_name(0))'
bash training/export_layer_maps.sh
cd /cs/labs/josko/sahar_aharon/repos
git status --short --branch
git --no-pager log -1 --oneline
BASH
```

The exporter validates training-source, dataset, backbone and checkpoint provenance,
and checks that saved maps reproduce diagnostic Dice and predicted area within0.001
absolute tolerance. Keep the previously reviewed campus constants variant: do not
overwrite it to remove an expected local comment-only Git difference.

Output is a new `results/layer_prediction_review_<timestamp>_<pid>` directory with
float32 NPZ maps (`gt_diff`, `pred_layer_06`, `pred_layer_09`, `pred_layer_12`) and
a manifest containing case IDs, selection reasons, checkpoint/map hashes and
preprocessing metadata. Maps use the same upright512x512 coordinates, with no
prediction thresholding or CC filtering;0.5/0.75 and CC sweeps can be applied later.
No source images, model weights or feature caches are published. A100MiB size guard
prevents unexpectedly large exports from being staged. The launcher stages, commits
and pushes only its dedicated export directory, excluding unrelated campus changes.
This enriched review subset is not a replacement for full-cohort evaluation.

Monitor:

```bash
RUN=/cs/labs/josko/sahar_aharon/fcd_runs/run_layer_depth_6_9_12_aug_30
LOG=$(ls -t "$RUN"/pipeline_*.log | head -n 1)
tail -n 60 -F "$LOG"
```

## Previous Run: Online Photometric Augmentation

The user stopped the wd0.05 run on2026-10-19 after no demonstrated validation
gain. `last1_upright_ce_dice_thr0p001_aug.yaml` starts a fresh head with the
original wd0.01, same cohort/splits, upright transform, seed,60-epoch schedule
and CE+positive/negative classwise Dice at target cutoff0.001.

Campus batch benchmark selected batch16/accum2 (effective batch32):20.44pairs/s,
5.27GiB peak allocated versus batch8/accum4:17.50pairs/s,2.82GiB and
batch32/accum1:18.65pairs/s,10.17GiB. These are32-batch timings, not sustained
epoch measurements. Use a fresh `_aug_b16` run directory; preserve the earlier
batch8 run. Effective batch size is retained, but batchwise Dice, RNG draws and
the dropped final training samples mean optimization is not exactly equivalent.

Train only: independently for each prior/current image, apply the augmentation
recipe with probability0.8: brightness offset[-0.05,0.05], mean-centered contrast
[0.9,1.1], gamma[0.9,1.1] and Gaussian noise with std sampled[0,0.01]. Values
are clamped[0,1]; no subsequent min-max renormalization undoes the perturbation.
No geometric augmentation, temporal swap or GT modification. Validation and
clinical inference are clean. The encoder stays frozen, eval-mode and no-grad.

Both training AND validation run the encoder online, bypassing the feature
cache. The launcher still audits patient/group separation and all train/val
image/GT paths, plus sampled upright tensor shapes/finiteness. Held-out test
images are not loaded. Online float32 versus cached features may introduce
numerical differences; this is not an exactly identical numerical control.

The pipeline first runs32 training batches in a separate process. It writes
`checkpoints/benchmark.json` (seconds/batch, estimated training-pass time,
training health and peak allocated CUDA bytes) and
`plots/augmentation_preview.png` (two clean/augmented image pairs with unchanged
GT/targets). The benchmark saves no model/checkpoint/run_config/metrics, and
failure stops the pipeline. The real run then starts from its original seed,
not benchmark-trained weights; an interrupted real run resumes only its own
checkpoint. The benchmark estimate excludes validation/diagnostics and includes
startup. Campus GPU speed/memory cannot be established from local CPU tests.

Run on cas703 after the previous job has stopped:

```bash
bash <<'BASH'
set -euo pipefail
cd /cs/labs/josko/sahar_aharon/repos
git pull --ff-only
cd foundation_contrastive_diff
source /cs/labs/josko/sahar_aharon/fcd_venv/bin/activate
export LD_LIBRARY_PATH="/usr/local/APP/nvidia/$(awk '{print $8}' /proc/driver/nvidia/version)/lib:${LD_LIBRARY_PATH:-}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
if pgrep -u "$USER" -af 'training[.]train_foundation_diff|training[.]run_upright_clinical|training[.]run_ce_dice_clinical'; then
    echo "Existing training/pipeline detected. Do not overlap jobs."
    exit 1
fi
export RUN=/cs/labs/josko/sahar_aharon/fcd_runs/run_last1_upright_ce_dice_thr0p001_aug_b16
mkdir -p "$RUN"
LOG="$RUN/pipeline_$(date +%Y%m%d_%H%M%S)_$$.log"
touch "$LOG"
nohup python -u -m training.run_ce_dice_clinical \
    --config configs/last1_upright_ce_dice_thr0p001_aug.yaml \
    --publish >> "$LOG" 2>&1 < /dev/null &
PID=$!
echo "PID=$PID log=$LOG"
sleep 3
if ! kill -0 "$PID" 2>/dev/null; then
    tail -n 80 "$LOG"
    exit 1
fi
tail -n 30 "$LOG"
BASH
```

Monitor the latest log:

```bash
RUN=/cs/labs/josko/sahar_aharon/fcd_runs/run_last1_upright_ce_dice_thr0p001_aug_b16
LOG=$(ls -t "$RUN"/pipeline_*.log | head -n 1)
tail -n 60 -F "$LOG"
```

Ctrl+C stops the viewer, not training. Wait for `[benchmark]` before estimating
runtime. After all60 epochs the pipeline evaluates the best target-matched signed
Dice checkpoint on clinical100, verifies native-space probability maps, computes
the existing per-clinician F1 and pushes only its dedicated result folder. This
includes the benchmark/augmentation preview, not weights/cache/source scans.
Stopping early prevents automatic clinical evaluation/publication.

### Evaluate an explicitly stopped run

After stopping both the original launcher and its trainer, keep the YAML epoch
budget unchanged and use:

```bash
python -u -m training.run_ce_dice_clinical \
    --config configs/last1_upright_ce_dice_thr0p001_aug.yaml \
    --evaluate-only --publish
```

Use the same campus environment setup and nohup/logging as above. This mode
acquires both pipeline and training locks, never launches training/benchmarking,
and evaluates `best.pt`, not `last.pt`. Missing/corrupt checkpoints or artifacts
fail explicitly. All original configuration checks and clinical probability/F1
checks still apply. Publication includes diagnostics from the selected best and
last completed checkpoint epochs, the unchanged configured budget, and explicit
early-stop/evaluation-only metadata. It does not relabel the run as completed.
The default mode still requires the full configured budget.

## Previous Run: Weight Decay Only

Run this BEFORE implementing augmentations. The new
`last1_upright_ce_dice_thr0p001_wd0p05.yaml` differs from the completed CE config
only in weight_decay=0.05 (previously0.01) and dedicated checkpoint/plot paths.
Use the SAME existing upright last-layer cache, split, seed42, head, CE/Dice,
GT0.001, prediction0.5, batch8/accum4, learning-rate schedule and60epochs.
RAD-DINO stays frozen. Start a fresh head, not the previous best25/last60 weights.
Keep the60epoch schedule for a controlled comparison; do not add early stopping
or shorten the cosine schedule in this ablation. Clinical inference uses the
BEST pooled signed-Dice checkpoint, not necessarily the final epoch.

Run on campus after confirming other sessions/nodes are not using the GPU.
The process check below sees only this node; it does not terminate any job.
The existing launcher checks cache provenance, split disjointness and CUDA.
No cache rebuild or additional orientation audit is requested.

```bash
set -e
cd /cs/labs/josko/sahar_aharon/repos
git pull --ff-only
cd foundation_contrastive_diff
source /cs/labs/josko/sahar_aharon/fcd_venv/bin/activate
export LD_LIBRARY_PATH="/usr/local/APP/nvidia/$(awk '{print $8}' /proc/driver/nvidia/version)/lib:${LD_LIBRARY_PATH:-}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
if pgrep -af 'training[.]train_foundation_diff|training[.]run_upright_clinical|training[.]run_ce_dice_clinical'; then
	echo "Existing training/pipeline detected. Wait before launching the weight-decay ablation."
else
	RUN=/cs/labs/josko/sahar_aharon/fcd_runs/run_last1_upright_ce_dice_thr0p001_wd0p05
	mkdir -p "$RUN"
	LOG="$RUN/pipeline_$(date +%Y%m%d_%H%M%S).log"
	nohup python -u -m training.run_ce_dice_clinical \
		--config configs/last1_upright_ce_dice_thr0p001_wd0p05.yaml \
		--publish > "$LOG" 2>&1 < /dev/null &
	echo "Weight-decay pipeline PID=$! log=$LOG"
fi
```

Fresh first launch; later recovery resumes only this dedicated run's last.pt
with the existing configuration guards. A missing last.pt in a populated run
fails. The launcher rejects either weight decay in the other variant's run
directory and rejects plots/checkpoints pointing outside their dedicated run.
After training, it verifies and publishes only
`results/clinical100_upright_ce_dice_thr0p001_wd0p05_TIMESTAMP` using the existing
best-checkpoint clinical100 and per-clinician detection-F1 protocol. No weights,
feature cache, source scans or review images are published. Preserve the
original CE run/results. Compare full validation curves, per-sign/per-type
Dice and nuisance FP tails, not training loss alone. Existing clinical100 is
exploratory and reused, not a new independent test set; no additional data is
requested and no thresholds are tuned on clinicians.

## Planned Next: Online Pair Augmentations

PLAN ONLY: do not implement or launch this until the weight-decay-only run
finishes and is reviewed. Use the existing dataset and unchanged patient/group
split; no additional patients or clinical data. Select and record the baseline
weight decay using synthetic validation before the augmentation comparison,
then keep it fixed between augmented and unaugmented runs.

1. Start with photometric nuisance augmentation on TRAIN images only, after
	per-image min/max normalization and before RAD-DINO mean/std normalization.
	Conservative initial candidates: gamma0.9-1.1, contrast0.9-1.1,
	brightness offset-0.03 to0.03 and Gaussian noise std0-0.005 in[0,1].
	Initially sample a single perturbation family per pair with probability0.5;
	otherwise leave the pair unchanged. Use independently drawn mild strengths
	for prior/current so the head must tolerate acquisition differences, not
	only a shared appearance change. Clamp images to[0,1]. These ranges are
	candidates to preview and test, not established clinically safe settings.
	Leave the signed GT unchanged: these are nuisance appearance transforms,
	not simulated pathology changes. Do not add devices or erase anatomy.
2. Use online frozen RAD-DINO features for TRAIN (`--no_cache`); retain eval
	mode, requires_grad=False and no_grad around feature extraction. Train only
	the existing head. Existing original-image tokens cannot represent freshly
	augmented images; do not approximate this with random token perturbations.
	The trainer supports online input, but the current shell/pipeline is
	cache-specific and needs a separate guarded online path before launch.
	Keep VAL/clinical deterministic and unaugmented. An optional unchanged VAL
	cache is possible only after demonstrating online/cache feature parity;
	simplest first implementation runs VAL online too.
3. Preserve pair/sample order and initial head weights across the comparison.
	Use an augmentation-specific reproducible RNG so augmentations and online
	backbone construction do not silently change the sampler/head seed.
	Record augmentation parameters, seeds and run provenance. Benchmark GPU
	memory/time before a full run; frozen online inference is still extra work.
	If memory requires microbatch changes, preserve effective batch and account
	for batchwise Dice being sensitive to microbatch composition.
4. Before launch: inspect original/augmented pairs with GT, test identity and
	seeded reproducibility, unchanged signs/GT and empty-map supervision,
	train-only application, finite image ranges, online/cache parity without
	augmentation, encoder weights/gradients unchanged and head gradients valid.
	Match head initialization explicitly for the parity control. Keep all loss,
	cutoff, checkpoint-selection and clinical-scoring settings fixed.
5. A later SEPARATE geometric ablation can use a small shared affine (candidate
	rotation+/-3degrees, translation+/-2%, scale0.98-1.02) applied identically to
	prior/current/GT. It needs an explicit class-resampling and valid-border
	policy in BOTH CE and Dice; padding is not automatically valid background.
	Do not independently warp the two scans against the same dense GT. Exclude
	left/right flips, large crops, elastic deformation, random erasing and fake
	devices initially. Photometric augmentation does not reproduce true 3D
	projection changes; assess it as a limited acquisition-robustness ablation.

## Next Run: CE And Classwise Dice

The separate `last1_upright_ce_dice_thr0p001.yaml` config uses the existing
upright last-layer cache and a fresh three-logit cross-attention/DPT head.
RAD-DINO remains frozen. Strict GT boundaries are unchanged=abs(GT)<=0.001,
positive=GT>0.001, negative=GT<-0.001; no GT normalization or CC removal.
The objective is CE + mean(positive Dice loss, negative Dice loss), with
coefficients1/1 and CE weights[1,1,1]. Dice pools each foreground class across
the batch and spatial dimensions; CE includes background and supervises empty
maps. No L1/L2 or sign penalty is active. This combines a new cutoff and loss,
so it is not a controlled loss-only comparison against the current run.

Seed42,60epochs,batch8/accum4,lr0.0003,weight_decay0.01,warmup2 and clip1
are retained. The new run is
`/cs/labs/josko/sahar_aharon/fcd_runs/run_last1_upright_ce_dice_thr0p001`.
Best-checkpoint selection uses signed Dice against raw GT0.001; the fixed
GT0.05 reference is still reported separately. Prediction threshold remains0.5
on p_positive-p_negative, not argmax or total foreground probability. Equal
thresholds do not imply matched false-positive rates across formulations.

Run on campus AFTER the current job finishes. This command refuses to launch
while a known training/pipeline process is visible on this node; also check
other sessions/nodes sharing the GPU. It does not stop any existing process.

```bash
set -e
cd /cs/labs/josko/sahar_aharon/repos
git pull --ff-only
cd foundation_contrastive_diff
source /cs/labs/josko/sahar_aharon/fcd_venv/bin/activate
export LD_LIBRARY_PATH="/usr/local/APP/nvidia/$(awk '{print $8}' /proc/driver/nvidia/version)/lib:${LD_LIBRARY_PATH:-}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
if pgrep -af 'training[.]train_foundation_diff|training[.]run_upright_clinical|training[.]run_ce_dice_clinical'; then
	echo "Existing training/pipeline detected. Wait for it to finish before launching CE."
else
	RUN=/cs/labs/josko/sahar_aharon/fcd_runs/run_last1_upright_ce_dice_thr0p001
	mkdir -p "$RUN"
	LOG="$RUN/pipeline_$(date +%Y%m%d_%H%M%S).log"
	nohup python -u -m training.run_ce_dice_clinical \
		--config configs/last1_upright_ce_dice_thr0p001.yaml \
		--publish > "$LOG" 2>&1 < /dev/null &
	echo "CE pipeline PID=$! log=$LOG"
fi
```

No cache rebuild or repeated orientation audit is requested. The normal cache
orientation/manifest checks remain. Resume uses only the new run's last
checkpoint, with head/loss/config guards; a populated CE run missing last.pt
must fail instead of silently restarting. Do not resume from regression weights.
The launcher locks this CE pipeline, checks completion at epoch60 and code,
configuration, manifest and clinical input hashes, then evaluates best.pt on the
same100clinical pairs and computes the existing detection F1. Training failure
prevents clinical inference and publication.

Clinical output retains output.nii.gz=p_positive-p_negative, mask.nii.gz at0.5,
and all three probability_*.nii.gz maps in original current-image geometry.
Their finiteness, ranges, sum-to-one and signed-score identity are verified.
Publishing includes only the dedicated results/clinical100_upright_ce_dice_thr0p001_*
folder: predictions/probabilities, provenance, overlap and detection F1 reports,
metrics/config and best/final train/val diagnostics. Checkpoints, feature caches,
source scans and clinical review images stay on campus. Clinical evaluation is
exploratory transfer, not a fresh held-out confirmation or threshold-tuning set.
The implementation has local CPU fixture tests, not a completed campus CE run.

## Candidate Threshold Components

The local comparison of0.001,0.01,0.02 is in
../results/gt_threshold_comparison_20261018_001_01_02_final/index.md.
Full train/val support and amplitude retention come from the saved18572pair audit;
exact sign-separated component counts/overlays currently cover only three actual
cached TRAIN examples. The old full-cohort audit lacks CC counts at these cutoffs.
Do not mistake example component counts for full-cohort measurements.

This CPU-only campus command fills that gap without model inference, cache reads,
new training, an alignment re-audit, or held-out test evaluation. It reads GT maps,
applies the current512/k3/horizontal-flip preprocessing and simulated cache float16,
and measures positive/negative area, components, tiny components under5/50pixels,
lost signs/maps, mixed-sign pairs, class balance, quantization changes, and per-type
summaries. Components are8-connected and sign-separated; exact-cutoff values are
background. The0.0001 component measurements retain a current-target baseline.
No components are removed and no normalization/targets on disk are modified.

```bash
cd /cs/labs/josko/sahar_aharon/repos
git pull --ff-only
cd foundation_contrastive_diff
source /cs/labs/josko/sahar_aharon/fcd_venv/bin/activate
export LD_LIBRARY_PATH="/usr/local/APP/nvidia/$(awk '{print $8}' /proc/driver/nvidia/version)/lib:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
AUDIT_OUT="$PWD/results/gt_cc_thresholds_$(date +%Y%m%d_%H%M%S)"
python -u -m evaluation.audit_gt \
	--dataset-root /cs/labs/josko/sahar_aharon/fcd_train \
	--out-dir "$AUDIT_OUT/audit" --splits train val \
	--img-size 512 --rotation-k 3 --flip-horizontal \
	--thresholds 0.001 0.01 0.02 \
	--component-thresholds 0.0001 0.001 0.01 0.02 \
	--overlays-per-group 0 --no-save-arrays && \
python -u -m evaluation.compare_gt_thresholds \
	--audit-dir "$AUDIT_OUT/audit" --out-dir "$AUDIT_OUT/comparison" \
	--thresholds 0.001 0.01 0.02 --publish
```

Run in a separate terminal while existing training continues. Audit issues stop
the comparison/publication. The publisher requires a dedicated parent containing
only its source audit and new comparison; it publishes ONLY that parent, not all
results. It rejects artifacts at/above95MB and requires main. No source scans,
source NIfTIs, clinical annotations, arrays, caches or checkpoints are uploaded.
The CSV contains source paths/hashes and measurements, not source image arrays.
No GPU allocation is needed, though shared-storage I/O may compete with training.
After the command pushes, pull locally and inspect comparison/index.md and
comparison/summary.csv. Do not select a cutoff using the held-out test split.

### Three-Class Cross-Entropy

Cross-entropy penalizes assigning low probability to the correct pixel class:
`loss(pixel) = -log(p_correct)` (optionally class-weighted). Correct-class
probabilities0.9 and0.1 give losses approximately0.105 and2.303. Softmax converts
three unrestricted model logits to probabilities summing to1. Train with logits,
not pre-softmaxed probabilities or the existing signed tanh score.

For a chosen threshold t, map the existing continuous GT to integer classes:
0=unchanged when abs(GT)<=t, 1=positive when GT>t, 2=negative when GT<-t.
Use the existing sign convention; these are change directions, not pathology
types. This requires a three-logit final projection without tanh, class targets
of shape[B,H,W], CrossEntropyLoss with nonzero background supervision, and new
checkpoint/config/resume guards. Start with an explicit CE-only baseline; set
any class weights from training data only. Do not copy Lin's39:1 ratio blindly.
Optionally compare classwise Dice later, separately from threshold selection.

Keep RAD-DINO frozen and reuse the unchanged input-feature cache. Use a fresh
head/run, not a mid-run target swap or overwritten regression checkpoint. Retain
all three probabilities for review; an explicit signed export can be
`p_positive - p_negative` in[-1,1]. Unchanged and uncertain opposite directions
can both produce a near-zero signed score, so review probabilities too. Preserve
the existing inverse-coordinate transform and fixed comparison references; a0.5
cutoff on this new score is not guaranteed to match the old false-positive rate.
Test class boundaries, both signs, all-background samples, finite loss/gradients,
frozen-encoder invariance, and native-coordinate export before campus training.
The separate implementation and launch command are documented above. The audit
itself does not launch training or modify the current regression run.

## Exact Input And GT Export

This is a fresh, model-free check of the CURRENT corrected cache configuration,
not a collage of the morning epoch49 model's predictions. It exports three
realized synthetic TRAIN pairs from different cases/anomaly types, and three
clinical TEST pairs (default1,2,3). The clinical cohort is not the synthetic
manifest's held-out test split. No neural weights, head, predictions or embeddings
are loaded/generated, and the existing cache and active training are untouched.

Synthetic images use the SAME LongitudinalPairDataset/DataLoader as cache creation.
Clinical images and annotations use the actual clinical inference/evaluation
loaders. The actual cache backbone factory and forward preprocessing run with
ONLY AutoModel.from_pretrained replaced by a capture-only, parameter-free sink:
the capture stops at pixel_values before any neural inference. The original
processor mean/std loading and fallback, repeat-to-RGB, resize and normalization
therefore execute unchanged. Their effective values are recorded in report.json.

Each folder includes source/model-coordinate review.png, separate prior/current
cache-input PNGs, final encoder RGB previews, exact_tensors.npz and source hashes.
Encoder PNGs are de-normalized for visibility; NPZ preserves actual normalized
pixel_values without scaling. Actual cached continuous GT is read by
CachedPairDataset and required to equal fresh GT converted through cache float16.
The actual signed training target at0.0001 is verified with change_map_loss;
checkpoint GT at0.05 is shown separately. Clinical human masks/3of5consensus
are shown in their NATIVE measurement coordinates; the model-space consensus
panel is for orientation inspection ONLY, not a replacement scoring reference.

Run on campus while training continues:

```bash
cd /cs/labs/josko/sahar_aharon/repos
git pull --ff-only
cd foundation_contrastive_diff
source /cs/labs/josko/sahar_aharon/fcd_venv/bin/activate
export LD_LIBRARY_PATH="/usr/local/APP/nvidia/$(awk '{print $8}' /proc/driver/nvidia/version)/lib:${LD_LIBRARY_PATH:-}"
python -u -m evaluation.export_cache_input_evidence \
	--config configs/last1_upright_mask_thr0p0001_fp075.yaml \
	--clinical-pairs 1 2 3 \
	--publish
```

The script checks cache/manifest/config agreement and, when present, the active
run_config.json. It writes a fresh results/cache_input_evidence_TIMESTAMP folder
and uses the existing exact-path Git publisher to pullff-only, stage/commit ONLY
that folder, and pushmain. This explicitly uploads the six requested input/GT
examples, including clinical image views and exact tensors, but no source NIfTIs,
annotation JSONs, feature caches or checkpoints. The previous large orientation
audit is NOT repeated. On completion, pull locally and inspect index.md. Existing
bound preprocessing/training files are unchanged, so this export does not replace
or invalidate the approved training preflight.

## Epoch Reporting

Each epoch prints train/validation total loss and pixel-weighted L1/L2, soft-Dice
loss and sign penalty, using the SAME active coefficients (including Dice warmup),
target transform and foreground/background weights. Coefficients are printed in
the epoch header; the component numbers are before multiplying by those
coefficients. Losses are means of batch losses, not sample-weighted epoch means.
Total/component losses are also saved in diagnostic JSON metadata and validation
checkpoint statistics. The existing metrics.csv column schema stays unchanged.

When diagnostics are enabled for an epoch, both splits print pathology-only macro
support Dice/IoU and signed Dice over pairs with active reference support, pooled
signed pixel precision/recall, and nuisance predicted-area mean/p95/max. Undefined
ratios print `n/a`; empty-reference pairs never earn a perfect diagnostic Dice.
Connected-component signed detection F1 is printed when components are enabled;
this is not pixel F1. Train values are ONLINE SAMPLED observations from updating
weights (with sampler repeats), NOT a fixed-head evaluation of the whole train set.
Validation uses the fixed end-of-epoch head. Disabled/skipped diagnostics are
explicitly marked as not collected, never printed as zero.

Prediction and raw-GT cutoffs are printed on every metric line. Signed-mask runs
always collect and print the target cutoff as well as the primary cutoff. For the
upright run these are prediction0.5, targetGT0.0001 and primaryGT0.05. The separately
labeled validation checkpoint metric retains the ORIGINAL change-only support
Dice definition and raw-GT0.05 threshold, including its existing handling of empty
pathology references. Reporting does not change losses, gradients, sampling,
checkpoint selection or the frozen encoder. Because the approved audit hashes the
trainer code, pull reporting changes BEFORE phase1; any old approval must be
regenerated or paired with an explicit hash-bound code review after a trainer edit.
An already running Python trainer will
not acquire new logging by pulling Git.

## Reuse Reviewed Audit

The user explicitly authorized skipping the repeated phase1 audit on2026-10-18.
The actual18572-pair alignment report and ALL37 DRR/GT overlays were already
reviewed. The campus constants difference was verified comment-only. A separate
results/orientation_code_review_20261018/reviewed_code_update.json binds this
decision to the ORIGINAL approval hash and the exact old/new hashes of ONLY the
trainer reporting change and launcher approval handling. The original report and
provenance are not rewritten. Configuration, manifest, report, overlays and every
other code hash must still match; later source changes require a new review.
Clinical source/annotation checks, checkpoint checks, prediction verification and
scoped publication remain enabled. The review record is included in the final
clinical verification.json. No global skip-checks flag is provided.

Run on the campus GPU node to create the corrected cache, train/resume only the
dedicated upright run, then automatically predict clinical100, evaluate F1 and
push the derived outputs/reports:

```bash
cd /cs/labs/josko/sahar_aharon/repos
git pull --ff-only
cd foundation_contrastive_diff
source /cs/labs/josko/sahar_aharon/fcd_venv/bin/activate
export LD_LIBRARY_PATH="/usr/local/APP/nvidia/$(awk '{print $8}' /proc/driver/nvidia/version)/lib:${LD_LIBRARY_PATH:-}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export RUN=/cs/labs/josko/sahar_aharon/fcd_runs/run_last1_upright_mask_thr0p0001_fp075
export PREFLIGHT="$PWD/results/orientation_preflight_20261018_104010"
export REVIEW="$PWD/results/orientation_code_review_20261018/reviewed_code_update.json"
mkdir -p "$RUN"
touch "$RUN/pipeline.log"
python -c "import torch; assert torch.cuda.is_available(); print(torch.cuda.mem_get_info())"
nohup python -u -m training.run_upright_clinical \
	--preflight-dir "$PREFLIGHT" \
	--approved-preflight-sha256 d43232afe9413a1c7957e83fb2be05f3a640273fd654511b0653da4709fa41e4 \
	--reviewed-code-update "$REVIEW" \
	--reviewed-code-update-sha256 bb5b6cca6edfd6ca1146c4ccf389dc0477ec8833849238b80c789fdb509a7fa5 \
	>> "$RUN/pipeline.log" 2>&1 &
tail -f "$RUN/pipeline.log"
```

Ctrl+C stops tail, not the job. If a retained evidence/code/data guard fails, inspect
the exception rather than editing the audit or review hashes to force approval.

## Remove Obsolete Feature Caches

The user authorized removing old last-four and last-one latent caches with the
obsolete sideways/mirrored input convention. Delete only the five exact directories
below, never a wildcard such as `fcd_cache_last*`. Preserve the new corrected cache
`fcd_cache_last1_upright_inference`, source DRRs/GT in `fcd_train`, all checkpoints,
reports and predictions. Historical head evaluation/training that depends on a
deleted cache will require regenerating those features. Check that NO job on ANY
campus node is reading/writing these shared directories before running cleanup;
the local process check below cannot inspect other nodes. The CPU orientation-only
audit does not need the old caches and can be completed before cleanup.

```bash
bash <<'BASH'
set -euo pipefail
cd /cs/labs/josko/sahar_aharon/repos
git pull --ff-only
if pgrep -u "$(id -u)" -af 'training[./](train_foundation_diff|cache_features|run_last4_dpt|run_rotated_mask)'; then
	echo "Stop or finish the cache/training jobs above before cleanup."
	exit 1
fi
BASE=/cs/labs/josko/sahar_aharon
for CACHE in \
	"$BASE/fcd_cache_last4" \
	"$BASE/fcd_cache_last1" \
	"$BASE/fcd_cache_last1_from_last4" \
	"$BASE/fcd_cache_last1_inference" \
	"$BASE/fcd_cache_last1_rot90cw_inference"
do
	if [[ -d "$CACHE" ]]; then
		du -sh "$CACHE"
		rm -rf -- "$CACHE"
	fi
done
df -h "$BASE"
BASH
```

## Corrected DRR/GT Orientation

`last1_upright_mask_thr0p0001_fp075.yaml` is an orientation-only follow-up to the
latest cutoff0.0001 experiment. Clockwise90 plus a horizontal flip equals the
normalized/resized raw-array transpose, matching the conventional chest display.
Prior, current and continuous signed GT receive the SAME transform. The frozen
RAD-DINO features must be regenerated in `fcd_cache_last1_upright_inference`;
flipping old tokens or reusing the old cache is not valid. The head starts fresh in
`run_last1_upright_mask_thr0p0001_fp075`; resume is only within that corrected run.
Loss, target cutoff0.0001, foreground11/background0.75, head, seed42,60epochs,
checkpoint selection and clinical prediction threshold0.5 are unchanged.

Phase1 checks every train/val prior/current/GT for finite2D arrays, identical source
shape/affine, unchanged signs/locations through the forward/inverse transform, and
exact equality to the intended transpose. It exports stratified GT-on-DRR overlays
with the ACTUAL0.0001 training target mask. No held-out synthetic test is evaluated.
It also checks all100 clinical pairs, their input transpose/inverse placement, source
hashes and the same500 reference annotations. Automated checks cannot prove that a
synthetic lesion is biologically correct, so the actual DRR/GT overlays MUST be
visually reviewed before training. The phase1 artifacts are automatically committed
and pushed through Git for that review, without feature extraction or training.

Complete campus phase1 command:

```bash
cd /cs/labs/josko/sahar_aharon/repos
git pull --ff-only
cd foundation_contrastive_diff
source /cs/labs/josko/sahar_aharon/fcd_venv/bin/activate
export LD_LIBRARY_PATH="/usr/local/APP/nvidia/$(awk '{print $8}' /proc/driver/nvidia/version)/lib:${LD_LIBRARY_PATH:-}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export RUN=/cs/labs/josko/sahar_aharon/fcd_runs/run_last1_upright_mask_thr0p0001_fp075
mkdir -p "$RUN"
touch "$RUN/orientation_preflight.log"
nohup python -u -m training.run_upright_clinical --preflight-only >> "$RUN/orientation_preflight.log" 2>&1 &
tail -f "$RUN/orientation_preflight.log"
```

Wait for `[publish] pushed` and `Approval SHA256`. Ctrl+C stops tail, not the job.
Failed audits also push their reports for investigation, but never issue approval
or start training. Check the log for an exception, not only a successful Git push.
Pull the published `results/orientation_preflight_<timestamp>` locally and inspect
its `index.md`, report, and all GT overlays. Only after approval, use that exact
directory and printed provenance hash in phase2 below. Do not approve a preview
only because it looks upright: check signed GT overlays against the DRRs too.
Changed configuration, source manifest, audited preprocessing code, report or
preview images invalidate approval. Clinical source scans/annotations are rehashed
after training and must match phase1. Grid checks do not establish anatomical
laterality for unmarked images or exclude every source-generation labeling error.

Complete campus phase2 template (fill the reviewed directory/hash, never guess):

```bash
cd /cs/labs/josko/sahar_aharon/repos
git pull --ff-only
cd foundation_contrastive_diff
source /cs/labs/josko/sahar_aharon/fcd_venv/bin/activate
export LD_LIBRARY_PATH="/usr/local/APP/nvidia/$(awk '{print $8}' /proc/driver/nvidia/version)/lib:${LD_LIBRARY_PATH:-}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export RUN=/cs/labs/josko/sahar_aharon/fcd_runs/run_last1_upright_mask_thr0p0001_fp075
export PREFLIGHT="/cs/labs/josko/sahar_aharon/repos/foundation_contrastive_diff/results/orientation_preflight_REVIEWED_TIMESTAMP"
export APPROVED_SHA256="REVIEWED_APPROVAL_SHA256"
mkdir -p "$RUN"
touch "$RUN/pipeline.log"
python -c "import torch; assert torch.cuda.is_available(); print(torch.cuda.mem_get_info())"
nohup python -u -m training.run_upright_clinical \
	--preflight-dir "$PREFLIGHT" --approved-preflight-sha256 "$APPROVED_SHA256" \
	>> "$RUN/pipeline.log" 2>&1 &
tail -f "$RUN/pipeline.log"
```

Phase2 automatically rebuilds frozen features, trains/resumes ONLY the corrected
head, checks training reached60epochs, and predicts all100 clinical pairs using
the new best.pt. Prediction restoration reverses the horizontal flip BEFORE
undoing the rotation; output shape and affine must match each original current
NIfTI. All100 raw maps and signed masks are validated, including finite/range and
exact strict+/-0.5 mask checks. The existing no-CC-filter one-pixel detection F1
protocol runs afterward, without tuning. After all checks succeed, the pipeline
automatically commits/pushes exactly `results/clinical100_upright_cutoff0001_<timestamp>`:
100 output.nii.gz,100 mask.nii.gz,source JSONs,clinical CSV/report/metadata,
per-clinician F1,checkpoint/prediction hashes,training config/metrics,best/final
diagnostic summaries and corrected training-input preview. It does not upload
source clinical scans,clinical review PNGs,encoder/checkpoint weights or cache.
Clinical review images remain under the campus run directory and can be rebuilt
locally from the published maps plus the existing clinical images. Both publication
steps stage/commit exact artifact paths only, never unrelated work. Git/network
failure exits nonzero and preserves artifacts; do not regenerate predictions just
to retry publication. No actual campus execution is implied by these local changes.

## GT Cutoff 0.0001 Ablation

User-selected follow-up: `last1_rot90cw_mask_thr0p0001_fp075.yaml` changes the training
signed-mask cutoff from 0.05 to 0.0001. Pixels with abs(GT)>0.0001 become +/-1;
all others remain zero. Conversion precedes tau=0.02, so tau does not remove surviving
unit-valued targets. Foreground weight11, background0.75, L1+L2, frozen encoder,
native-last1 cache, head, rotation3, seed42 and60-epoch budget are unchanged.
Reuse the rotated cache; start a fresh head in a separate run, not from the old model.

For comparison, best.pt selection and primary evaluation retain prediction threshold
0.5 and raw-GT threshold0.05. Additional diagnostic sweeps include raw-GT threshold
0.0001, but do not change checkpoint selection. Full train/val diagnostics run every
epoch, including connected-component statistics enabled in this config. Components
still use the primary evaluation thresholds; the threshold CSV contains the additional
pixelwise GT-cutoff comparisons. Expect extra CPU work for diagnostics.

Complete campus launch (check GPU availability; do not overlap another training job):

```bash
cd /cs/labs/josko/sahar_aharon/repos
git pull --ff-only
cd foundation_contrastive_diff
source /cs/labs/josko/sahar_aharon/fcd_venv/bin/activate
export LD_LIBRARY_PATH="/usr/local/APP/nvidia/$(awk '{print $8}' /proc/driver/nvidia/version)/lib:${LD_LIBRARY_PATH:-}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export DATA=/cs/labs/josko/sahar_aharon/fcd_train
export CACHE_DIR=/cs/labs/josko/sahar_aharon/fcd_cache_last1_rot90cw_inference
export HEAD_CONFIG=configs/last1_rot90cw_mask_thr0p0001_fp075.yaml
export RUN=/cs/labs/josko/sahar_aharon/fcd_runs/run_last1_rot90cw_mask_thr0p0001_fp075
python -c "import torch; f,t=torch.cuda.mem_get_info(); print(f'GPU free {f/1e9:.1f}GB / {t/1e9:.1f}GB')"
if mkdir -p "$RUN" && touch "$RUN/train.log"; then
	nohup bash training/run_rotated_mask.sh >> "$RUN/train.log" 2>&1 &
	tail -f "$RUN/train.log"
fi
```

Always set both HEAD_CONFIG and RUN as above: the shared launcher keeps its original
0.05 config/run defaults when they are not supplied. It checks cache/split metadata,
uses the existing pipeline lock, and resumes only the selected run if interrupted.
Do not copy old checkpoints into this new run. Ctrl+C stops tail, not training.
Outputs include checkpoints/best.pt, checkpoints/metrics.csv and
checkpoints/diagnostics/epoch_NNNN_{train,val}.json/.csv.gz/_thresholds.csv.gz.
No campus training is launched by editing this config locally.

## GT Audit Before Choosing a Loss

Run this CPU audit on the campus machine with the original NIfTIs. It does not train
or require a checkpoint. Default scope is all train/val records, never held-out test.
The output directory must be new. It exports actual arrays for selected examples;
PNG colors are not used to estimate GT values.

```bash
cd /cs/labs/josko/sahar_aharon/repos
git pull --ff-only
cd foundation_contrastive_diff
source /cs/labs/josko/sahar_aharon/fcd_venv/bin/activate
export LD_LIBRARY_PATH="/usr/local/APP/nvidia/$(awk '{print $8}' /proc/driver/nvidia/version)/lib:${LD_LIBRARY_PATH:-}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export DATA=/cs/labs/josko/sahar_aharon/fcd_train
export OUT="$PWD/results/gt_audit_$(date +%Y%m%d_%H%M%S)"
export LOG="${OUT}.log"
mkdir -p "$(dirname "$OUT")"
touch "$LOG"
nohup python -u -m evaluation.audit_gt --dataset-root "$DATA" --out-dir "$OUT" \
		--splits train val --img-size 512 --rotation-k 3 >> "$LOG" 2>&1 &
tail -f "$LOG"
```

Ctrl+C stops tail, not the audit. The log is outside OUT to preserve the new-directory
guard. A complete audit can take time on shared storage. `--limit 300` gives a seeded
random smoke sample, not a stratified or full-cohort result; default limit 0 audits all.

Outputs: `index.md`, `report.json`, `summary.csv`, `per_pair.csv`,
`cutoff_diagnostics.png`, and selected `cases/*.png` / `cases/*.npz`.
Each example compares prior/current, fixed-scale continuous GT, GT-only contrast,
sign(GT) without a cutoff, the current abs(GT)>0.05 mask, and support removed at 0.05.
NPZ files retain native GT, preprocessed float32 GT, simulated float16 GT, and model
input images; load with `numpy.load(path, allow_pickle=False)`. These contain medical
images: transfer privately, and do not commit them or whole audit folders by default.
`--no-save-arrays` disables NPZ export; `--overlays-per-group 0` disables examples.

Statistics separate native arrays, training resize/clip/rotation, and simulated
float16 quantization (not a read-back audit of the actual feature cache). They include
sign/support/area, magnitude quantiles, pooled log histograms, tiny connected components,
TV per edge, out-of-range/nonfinite values, support and absolute GT mass retained across
cutoffs 0 through 0.5, entirely removed maps, and float16 support/threshold flips.
Manifest and native-array hashes record provenance. Failures are listed in report.json
and cause a nonzero exit, rather than silently presenting a complete audit.

First inspect whether exact-nonzero support is anatomically plausible or consists of
tiny interpolation tails. Then compare cutoff retention and per-anomaly/group size
before deciding between continuous targets, sign targets, or region-normalized loss.
Do not infer that every nonzero pixel is true pathology, or tune on held-out test.

## Loss-Independent Epoch Diagnostics

Diagnostics are now enabled by default for both train and val, using existing forward
passes. Frozen encoder, loss, optimizer behavior, original metrics.csv, and best.pt
selection by the existing validation Dice are unchanged. The original recipe still
uses GT cutoff 0.05; this change does not launch a no-cutoff experiment.

Each recorded epoch writes `<save_folder>/diagnostics/epoch_NNNN_{train,val}.json`,
per-pair `.csv.gz`, and `_thresholds.csv.gz`. Reports contain:

- Raw-GT, sign-GT and configured-target MAE/MSE; weighted L1/L2 and separate
	foreground/background contributions; region-normalized MAE, soft support Dice and
	sign penalty even when their loss weights are zero. Sign-GT errors are observational,
	not a claim about how a model trained with that alternative objective would perform.
- Positive, negative, unsigned-support and correct-sign Dice (pixel F1), IoU,
	precision/recall, TP/FP/FN, empty predictions, pair hits, wrong-sign overlap,
	predicted area, score percentiles and saturation. Sweep defaults are prediction
	thresholds 0.1/0.25/0.5/0.75 crossed with GT thresholds 0/0.02/0.05; configured
	primary thresholds are always included. These thresholds do not alter training.
- Overall, pathology/nuisance, anomaly and GT-direction groups, unique pair/change-group
	counts, macro means with valid denominators, pooled micro scores, and FP-area tails.
	Undefined empty-reference Dice/recall are null, not automatically perfect scores;
	empty-reference FP area remains visible. This differs from the legacy selection metric.
- Optional `--diagnostics_components`: positive/negative/combined component detection
	F1, HMDR and unmatched detections per pair at the primary thresholds. Uses synthetic
	GT, 8-connectivity and legacy reference-first maximum-overlap greedy matching, without
	the clinical one-sided PAI boost or component cleanup. This is not clinician F1.
- Gradient norm, nonfinite loss/gradient counts, optimizer steps, pending accumulation
	batches, epoch duration, learning rate, peak CUDA allocation and resolved configuration.
	Health logging exposes existing behavior; it does not change step/skipping policy.

Training rows are online, augmented/sampler-observed predictions as weights change,
not fixed-model inference over every training pair; balanced sampling can repeat IDs.
Validation rows come from the usual eval pass. CPU metric sweeps and compression add
overhead; components add more. Use `--diagnostics_every 5` for epoch 1 and every fifth
epoch, customize `--diagnostics_pred_thresholds` / `--diagnostics_gt_thresholds`, or
disable with `--no-diagnostics`. No extra model evaluation pass is performed.

When a new training run is agreed, this records the unchanged baseline plus optional
component diagnostics in a separate run directory, using the existing guarded launcher:

```bash
cd /cs/labs/josko/sahar_aharon/repos
git pull --ff-only
cd foundation_contrastive_diff
source /cs/labs/josko/sahar_aharon/fcd_venv/bin/activate
export LD_LIBRARY_PATH="/usr/local/APP/nvidia/$(awk '{print $8}' /proc/driver/nvidia/version)/lib:${LD_LIBRARY_PATH:-}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export DATA=/cs/labs/josko/sahar_aharon/fcd_train
export CACHE_DIR=/cs/labs/josko/sahar_aharon/fcd_cache_last1_rot90cw_inference
export RUN="/cs/labs/josko/sahar_aharon/fcd_runs/run_last1_rot90cw_diagnostics_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$RUN"
touch "$RUN/train.log"
nohup bash training/run_rotated_mask.sh --diagnostics_components >> "$RUN/train.log" 2>&1 &
tail -f "$RUN/train.log"
```

Do not run alongside another GPU job without checking memory. Audit results should
guide the next loss ablation before launching another full training run.

## Clinical Cutoff0.0001 Best-Checkpoint Evaluation

The completed cutoff0.0001 run selects epoch49 by the unchanged original-reference
validation Dice. Evaluate that stored best checkpoint, not last.pt, with the same
100 cases, five observers, prediction threshold0.5, geometry and postprocessing as
the earlier clinical run. The command below verifies checkpoint epoch/config/head
and all500 annotation hashes against the earlier metadata before preflight. It pins
the verified new checkpoint bytes via EXPECTED_SHA256; the old launcher default is
unchanged. No clinical threshold tuning or training is performed.

```bash
cd /cs/labs/josko/sahar_aharon/repos
git pull --ff-only
cd foundation_contrastive_diff
source /cs/labs/josko/sahar_aharon/fcd_venv/bin/activate
export LD_LIBRARY_PATH="/usr/local/APP/nvidia/$(awk '{print $8}' /proc/driver/nvidia/version)/lib:${LD_LIBRARY_PATH:-}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CLINICAL_ROOT="/cs/labs/josko/sahar_aharon/repos/python_files/annotation tool"
export RUN=/cs/labs/josko/sahar_aharon/fcd_runs/run_last1_rot90cw_mask_thr0p0001_fp075
export OUT="$PWD/review_outputs/clinical100_cutoff0001_epoch49_$(date +%Y%m%d_%H%M%S)"
export LOG="${OUT}.log"
if EXPECTED_SHA256=$(python - <<'PY'
import hashlib, io, json, os
from pathlib import Path
import torch
from evaluation.evaluate_clinical import discover_cases, PHYSICIANS

reference = json.loads(Path("review_outputs/clinical100_20261017_112038/metadata.json").read_text())
payload = (Path(os.environ["RUN"]) / "checkpoints/best.pt").read_bytes()
state = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=False)
config = state["run_config"]
assert state["epoch"] == 49, "Expected the selected epoch49 checkpoint"
assert config["target_mode"] == "signed_mask" and config["target_threshold"] == 0.0001, "Training target changed"
assert json.loads(json.dumps(state["head_spec"])) == reference["head_spec"], "Head architecture changed after JSON normalization"
assert config["rotation_k"] == reference["rotation_k"] == 3, "Rotation changed"
assert config["eval_threshold"] == reference["prediction_threshold"] == 0.5, "Prediction threshold changed"
assert reference["num_pairs"] == 100, "Reference cohort size changed"
cases = discover_cases(Path(os.environ["CLINICAL_ROOT"]), 100)
annotation_hashes = {
	f"{case['pair_id']}/{doctor}": hashlib.sha256(Path(case["annotations"][doctor]).read_bytes()).hexdigest()
	for case in cases for doctor in PHYSICIANS
}
assert len(annotation_hashes) == 500 and annotation_hashes == reference["annotation_sha256"], "Clinical annotation cohort changed"
print(hashlib.sha256(payload).hexdigest())
PY
); then
	export EXPECTED_SHA256
	mkdir -p "$(dirname "$OUT")"
	touch "$LOG"
	if bash training/run_clinical100.sh --preflight; then
		nohup bash training/run_clinical100.sh >> "$LOG" 2>&1 &
		tail -f "$LOG"
	fi
fi
```

The guard loads only this trusted study checkpoint. If epoch/config/cohort validation
fails, do not bypass it; investigate the mismatch. Ctrl+C exits tail without stopping
inference. Keep per-case NIfTI/PNG outputs private. Share report.json, per_pair.csv and
metadata.json for comparison with the earlier clinical run; do not stage the whole
review directory or publish medical images. Actual campus checkpoint verification,
GPU inference and clinical comparison remain pending until this command is run there.

## One-Pixel Clinical Detection F1

Score already-saved original-space predictions, without retraining, encoder loading or
another inference pass. This uses the unchanged legacy greedy one-to-one matcher on
8-connected components: at least one same-sign overlapping pixel qualifies, with
threshold0.5 and no component filtering. Combined F1 pools positive/negative counts;
it is not pixel Dice or the boosted legacy per-pair agreement. Reports are against each
of the five clinicians, not a pixelwise consensus. Lower Dice does not establish lower
detection F1. The command selects the completed epoch49 clinical run, checking its
published metadata before scoring. If the run was moved elsewhere, set CLINICAL_RUN
to the private directory containing metadata.json and pair1/output.nii.gz.

```bash
cd /cs/labs/josko/sahar_aharon/repos
git pull --ff-only
cd foundation_contrastive_diff
source /cs/labs/josko/sahar_aharon/fcd_venv/bin/activate
export LD_LIBRARY_PATH="/usr/local/APP/nvidia/$(awk '{print $8}' /proc/driver/nvidia/version)/lib:${LD_LIBRARY_PATH:-}"
set -o pipefail
export CLINICAL_ROOT="/cs/labs/josko/sahar_aharon/repos/python_files/annotation tool"
export CLINICAL_RUN="$PWD/review_outputs/clinical100_cutoff0001_epoch49_20261018_085458"
if [ ! -f "$CLINICAL_RUN/pair1/output.nii.gz" ]; then
	export CLINICAL_RUN="$PWD/results/clinical100_cutoff0001_epoch49_20261018_085458"
fi
export OUT="$PWD/results/clinical100_f1_cutoff0001_epoch49_$(date +%Y%m%d_%H%M%S)"
export LOG="${OUT}.log"
mkdir -p "$(dirname "$OUT")"
if python - <<'PY'
import json, os
from pathlib import Path
run = Path(os.environ["CLINICAL_RUN"])
published = Path("results/clinical100_cutoff0001_epoch49_20261018_085458/metadata.json")
actual = json.loads((run / "metadata.json").read_text())
assert actual == json.loads(published.read_text()), "Saved run differs from published clinical provenance"
assert actual["checkpoint_epoch"] == 49 and actual["run_config"]["target_threshold"] == .0001, "Wrong experiment"
assert actual["num_pairs"] == 100 and actual["prediction_threshold"] == .5, "Clinical protocol changed"
PY
then
	if python -u -m evaluation.compare_clinical_models \
		--foundation-only --clinical-run "$CLINICAL_RUN" \
		--clinical-root "$CLINICAL_ROOT" --num-pairs 100 \
		--out-dir "$OUT" 2>&1 | tee -a "$LOG"
	then
		git add -- "$OUT/f1_per_clinician.csv" "$OUT/report.json" "$OUT/metadata.json"
		git commit -m "Publish cutoff 0.0001 epoch49 clinical detection F1"
		git push
	fi
fi
```

The scorer verifies all requested annotations against inference-time SHA256 values,
requires every saved output and rejects a reused output directory. It fails if the
legacy evaluator skips a case. The printed scores and f1_per_clinician.csv give F1+,
F1- and pooled F1all for each clinician. metadata.json records checkpoint identity,
annotation/prediction hashes and the actual legacy protocol. Share only the three
files explicitly staged above. Raw NIfTI, case images and logs remain private;
per-case overlays are disabled. This is a CPU scoring pass, not a GPU training job.

## Clinical 100-Case Inference

`evaluation.evaluate_clinical` applies the frozen encoder and trained head to the100 ICU
pairs in `python_files/annotation tool/Pairs1..Pairs8`, using Avi, Benny, Sigal, Smadar
and Nitzan annotations. No training, synthetic GT cutoff, clinical threshold optimization,
lung cropping, sharpening or component cleanup is performed. The launcher defaults to
the verified epoch45 best-checkpoint SHA256 and prediction threshold0.5; an explicit
EXPECTED_SHA256 override supports a separately verified checkpoint.

Inputs use the SAME raw-NIfTI resize/minmax/rotation sequence as training, NOT the
legacy predictor's transpose. The prediction is inverse-rotated and resized to the
current image's original array coordinates before masks/metrics are computed. Main
review panels are transposed for familiar upright clinical display; the model-input
panel explicitly shows the actual checkpoint input coordinates. No affine canonicalization
or registration is introduced. Scan ordering matches the existing evaluator's sorted
filenames; source paths are saved for auditing chronology.

Publish the local implementation before the campus `git pull`. Only stage the clinical
entry point, launcher, touched tests and study documentation; do not stage unrelated
clinician/LLM experiments or raw medical data. Ensure the campus CLINICAL_ROOT contains
the100 pairs and Annotations tree; these files are verified locally, not on campus.
Override CLINICAL_ROOT if that data lives elsewhere. Parent OV dependencies include
nibabel, scipy, scikit-image, matplotlib, pandas and seaborn in addition to the study
requirements.

```bash
cd /cs/labs/josko/sahar_aharon/repos
git pull --ff-only
cd foundation_contrastive_diff
source /cs/labs/josko/sahar_aharon/fcd_venv/bin/activate
export LD_LIBRARY_PATH="/usr/local/APP/nvidia/$(awk '{print $8}' /proc/driver/nvidia/version)/lib:${LD_LIBRARY_PATH:-}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CLINICAL_ROOT="/cs/labs/josko/sahar_aharon/repos/python_files/annotation tool"
export RUN=/cs/labs/josko/sahar_aharon/fcd_runs/run_last1_rot90cw_mask_fp075
export OUT="$PWD/review_outputs/clinical100_rot90cw_mask_fp075_$(date +%Y%m%d_%H%M%S)"
export LOG="${OUT}.log"
mkdir -p "$(dirname "$OUT")"
touch "$LOG"
if bash training/run_clinical100.sh --preflight; then
	nohup bash training/run_clinical100.sh >> "$LOG" 2>&1 &
	tail -f "$LOG"
fi
```

The log lives alongside OUT, not inside it, because inference refuses nonempty output
directories. Ctrl+C exits tail without stopping background inference.

Outputs: index.md, report.json, per_pair.csv, checkpoint/config/annotation-hash metadata;
each pair gets raw `output.nii.gz`, thresholded `mask.nii.gz`, source provenance and a
review.png showing both images, model input, prediction and all five clinicians.
Annotation raster warnings are retained per case. Signed Dice/recall are reported
against each clinician and sign-specific3-of-5 consensus. Empty reference masks do not
inflate Dice; their FP area is reported separately. Ellipses are coarse human regions,
not dense pathology masks, so these metrics are exploratory and not comparable to
synthetic validation Dice or the older connected-component PAI. Do not use these100
cases to select the checkpoint or tune thresholds and then call them an untouched test.

## Usage
```bash
python -u -m training.train_foundation_diff --config configs/last1_l1l2.yaml
# override anything on the CLI:
python -u -m training.train_foundation_diff --config configs/last1_l1l2.yaml --epochs 40 --lr 2e-4
```

## Available
| config | features | loss | notes |
|---|---|---|---|
| `last1_l1l2.yaml` | last-1 (90 GB cache, fast) | L1+L2 | needs `fcd_cache_last1` (re-cache with LAST_N_LAYERS=1) |
| `last4_l1l2.yaml` | last-4 (360 GB cache) | L1+L2 | NFS-bound ~20 min/epoch |
| `last4_dpt.yaml` | last-4 | L1+L2 | 2.06M-parameter DPT-style head; separate per-layer fusion |
| `last4_dpt_cross_attention.yaml` | last-4 | L1+L2 | 2.95M-parameter head; bidirectional attention before signed fusion |
| `last1_dpt_cross_attention.yaml` | native last-1 from frozen GPU inference | L1+L2 | 2.06M parameters; two bidirectional blocks, separate cache/run |
| `last1_rot90cw_mask_fp075.yaml` | native last-1, scans and GT rotated 90 degrees clockwise | signed-mask L1+L2 | foreground weight 11, background 0.75; separate cache/run |
| `overfit_l1l2.yaml` | last-4 | L1+L2 | capacity sanity test (16 pairs, 400 ep) |

Loss default here is **L1+L2 (no Dice)** — the overfit test showed Dice hurts on the faint GT.

## Rotated Signed-Mask Run

This is a combined follow-up recipe, not an isolated loss ablation. Keep the frozen
RAD-DINO encoder, single-layer cross-attention head, split, optimizer and 60-epoch
budget unchanged. Do not run it alongside another GPU training job without checking
available GPU memory first.

- `rotation_k: 3`: apply the same 90-degree clockwise quarter-turn to prior, current,
	and continuous GT before frozen feature extraction. No image resampling for rotation.
- Fresh native GPU cache: `fcd_cache_last1_rot90cw_inference`. Do not copy old features.
	Cache metadata records orientation/layers/manifest; mismatches fail. New native
	writes are atomic. Input previews show up to three distinct cases before extraction.
- Cache retains continuous signed GT. During training, `abs(GT)>0.05` becomes
	`sign(GT)` and all other pixels become zero. No-change targets stay zero.
- Signed L1+L2, averaged over all pixels, with weight **11** on masked change and
	**0.75** on background. This is a 25% background discount, not foreground/background
	region normalization. Nuisance-only pairs retain a nonzero penalty.
- Dice and extra sign terms remain off; fixed initial seed 42. Predictions are signed
	change scores, not reconstructed DRR intensities or calibrated probabilities.
- Validation prediction threshold **0.5**, original continuous GT threshold **0.05**.
	Thus the GT reference stays comparable to the old run. Evaluation/review reads both
	thresholds and rotation from checkpoint metadata; CLI overrides remain available.
- Mean, 95th-percentile and maximum nuisance FP area are printed and stored in the
	checkpoint validation dictionary. Do not select improvements using Dice alone.
- Separate run: `run_last1_rot90cw_mask_fp075`; old checkpoints are not reused.
	Relaunching the same command resumes only this run after cache checks.

Complete campus launch after these changes have been published to the remote:

```bash
cd /cs/labs/josko/sahar_aharon/repos
git pull --ff-only
cd foundation_contrastive_diff
source /cs/labs/josko/sahar_aharon/fcd_venv/bin/activate
export LD_LIBRARY_PATH="/usr/local/APP/nvidia/$(awk '{print $8}' /proc/driver/nvidia/version)/lib:${LD_LIBRARY_PATH:-}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export DATA=/cs/labs/josko/sahar_aharon/fcd_train
export CACHE_DIR=/cs/labs/josko/sahar_aharon/fcd_cache_last1_rot90cw_inference
export RUN=/cs/labs/josko/sahar_aharon/fcd_runs/run_last1_rot90cw_mask_fp075
python -c "import torch; f,t=torch.cuda.mem_get_info(); print(f'GPU free {f/1e9:.1f}GB / {t/1e9:.1f}GB')"
if mkdir -p "$RUN" && touch "$RUN/train.log"; then
	nohup bash training/run_rotated_mask.sh >> "$RUN/train.log" 2>&1 &
	tail -f "$RUN/train.log"
fi
```

The launcher writes `$RUN/input_preview.png` before inference, uses direct frozen GPU
extraction (not CPU cache conversion), then runs the audited training wrapper. Leaving
`tail` with Ctrl+C does not stop the background pipeline. Inspect the input preview
and early validation maps, ideally by epochs 3-5. Keep the test split held out.
Do not add Dice, boundary relaxation or another architecture change to this run.
If the combined recipe helps, subsequent ablations can identify which change helped.

## DPT Experiment
`training/run_last4_dpt.sh` activates the cluster venv, sets library/data paths, locks the
run directory against duplicate launches, and audits split metadata and cache coverage.
It samples three cached tensors per split for shape/finite checks, then resumes training
if `last.pt` exists. All four cached layers are required; the backbone is never trained.
The final four adjacent blocks are reassembled separately, not canonical spaced DPT taps.
Architecture metadata is saved in new checkpoints and read automatically by RQ1 evaluation.
Use evaluation threshold **0.05** for this config (the evaluator CLI default is 0.1).
The last-four cache exceeds node RAM, so training can remain NFS-bound.

Complete cluster launch (do not run alongside another GPU job without checking memory):
```bash
cd /cs/labs/josko/sahar_aharon/repos && git pull --ff-only
cd foundation_contrastive_diff
source /cs/labs/josko/sahar_aharon/fcd_venv/bin/activate
export LD_LIBRARY_PATH=/usr/local/APP/nvidia/$(awk '{print $8}' /proc/driver/nvidia/version)/lib:$LD_LIBRARY_PATH
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export DATA=/cs/labs/josko/sahar_aharon/fcd_train
export CACHE4=/cs/labs/josko/sahar_aharon/fcd_cache_last4
export RUN=/cs/labs/josko/sahar_aharon/fcd_runs/run_last4_dpt
python -c "import torch; f,t=torch.cuda.mem_get_info(); print(f'GPU free {f/1e9:.1f}GB / {t/1e9:.1f}GB')"
mkdir -p "$RUN"
nohup bash training/run_last4_dpt.sh >| "$RUN/train.log" 2>&1 &
tail -f "$RUN/train.log"
```

## Single-Layer Cross-Attention
`last1_dpt_cross_attention.yaml` reads [1369,768] tokens per image. One shared
768-to-96 projection and two bidirectional four-head attention blocks precede signed
fusion. The decoder builds its four working scales from that one feature stream, not
four distinct backbone layers. It contains 2,060,033 trainable parameters.

Generate this cache directly from the images with frozen RAD-DINO on the GPU, using
`--last_n_layers 1 --device cuda`. No encoder training or split regeneration occurs.
The wrapper reads `last_hidden_state` for native last-one extraction, rather than
`hidden_states[-1]` used by last-four slicing; do not assume normalization equivalence.
Use the new `fcd_cache_last1_inference` cache and
`run_last1_dpt_cross_attention_inference` run. Do not copy sliced files or checkpoints
into them: inference skips existing cache files and training resumes existing checkpoints.
Preserve the old last-four cache, partial sliced cache and logs for now.

To stop the earlier CPU conversion, first leave `tail -f` with Ctrl+C. On the cluster,
list the exact conversion process before terminating it (this does not target the
parent `bash -c` or unrelated Python jobs):
```bash
export DATA=/cs/labs/josko/sahar_aharon/fcd_train
export CACHE4=/cs/labs/josko/sahar_aharon/fcd_cache_last4
export SLICE_CACHE=/cs/labs/josko/sahar_aharon/fcd_cache_last1_from_last4
export STOP_PATTERN="^python -u -m training[.]cache_features --dataset_root $DATA --cache_dir $SLICE_CACHE --last_n_layers 1 --slice_last_layer_from $CACHE4 --device cpu$"
pgrep -a -u "$USER" -f "$STOP_PATTERN"
pkill -TERM -u "$USER" -f "$STOP_PATTERN"
pgrep -a -u "$USER" -f "$STOP_PATTERN"
```
Continue only when the final check shows no matching process. If none matched initially,
inspect `ps -u "$USER" -o pid,ppid,etime,args` before assuming the old pipeline is stopped.
SIGTERM makes the conversion exit unsuccessfully, preventing its `&&`-chained training
command from starting. If training already started, identify and stop that exact job
separately before launching GPU inference. No cluster process is stopped by this document.

Only the token payload shrinks fourfold; GT and metadata stay unchanged. The launcher
prints actual cache bytes. Training uses disk files and the OS page cache, not a forced
RAM preload. With enough available RAM, repeated reads can be served from memory;
residency and epoch speed are not guaranteed on a shared node. `num_workers: 0` avoids
worker replication/prefetch overhead. A separate float32 preload could double tensor RAM
and is intentionally not enabled. The existing four-layer runs remain unchanged.

This sequence generates the native last-one cache first, then trains only if inference
succeeds. Use a free GPU for both stages. Batch size 8 and four data workers are starting
settings, not a measured throughput optimum. If caching is interrupted, inspect the last
written file before resuming: unlike slicing, direct extraction does not write atomically
or validate existing files before skipping them.
The explicit `touch` permits append redirection even when zsh has `APPEND_CREATE` disabled;
it preserves existing log contents. If directory/log creation fails, resolve that error
before launching the background job.
```bash
cd /cs/labs/josko/sahar_aharon/repos && git pull --ff-only
cd foundation_contrastive_diff
source /cs/labs/josko/sahar_aharon/fcd_venv/bin/activate
export LD_LIBRARY_PATH=/usr/local/APP/nvidia/$(awk '{print $8}' /proc/driver/nvidia/version)/lib:$LD_LIBRARY_PATH
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export DATA=/cs/labs/josko/sahar_aharon/fcd_train
export CACHE1=/cs/labs/josko/sahar_aharon/fcd_cache_last1_inference
export CACHE_DIR="$CACHE1"
export HEAD_CONFIG=configs/last1_dpt_cross_attention.yaml
export RUN=/cs/labs/josko/sahar_aharon/fcd_runs/run_last1_dpt_cross_attention_inference
python -c "import torch; f,t=torch.cuda.mem_get_info(); print(f'GPU free {f/1e9:.1f}GB / {t/1e9:.1f}GB')"
if mkdir -p "$RUN" && touch "$RUN/train.log"; then
	nohup bash -c 'python -u -m training.cache_features --dataset_root "$DATA" --cache_dir "$CACHE1" --last_n_layers 1 --device cuda --batch_size 8 --num_workers 4 && exec bash training/run_last4_dpt.sh' >> "$RUN/train.log" 2>&1 &
	tail -f "$RUN/train.log"
fi
```

## Validation Output Review
Export inside this repository so the campus PC can push the review and this PC can
pull it. Use best.pt at threshold 0.05, with validation only; leave test data untouched
while choosing model/loss changes. Run after GPU training finishes. No retraining occurs.
The optional review mode scores the complete validation split, then runs only selected
pairs again to render source images. Defaults select up to 24 cases per pathology/GT-sign
group (positive, negative, mixed, or below threshold) and 48 nuisance controls:
- Low, middle, high Dice and seeded-random cases in each pathology/sign group.
- Highest-FP and seeded-random nuisance cases.
- One variant per change_group_id per review group, with pair_id fallback.

For four pathologies and both signs, this targets up to 240 panels; mixed-sign groups
can increase this to 336, and below-threshold groups can add more. Actual counts depend
on available distinct change groups. All validation-pair metrics are exported, not just
those selected for visualization. Selection is deliberately enriched, not representative.

Each panel contains prior/current images, signed GT/prediction with fixed [-1,1] limits,
matched zoom views for faint maps, signed masks and current-image overlays. Red is
positive; blue is negative. Contact sheets and index.md navigate the full panels.
Source images use the existing dataset loader's normalization and resizing.

Complete campus launch (OUT is relative to foundation_contrastive_diff):
```bash
cd /cs/labs/josko/sahar_aharon/repos && git pull --ff-only
cd foundation_contrastive_diff
source /cs/labs/josko/sahar_aharon/fcd_venv/bin/activate
export LD_LIBRARY_PATH=/usr/local/APP/nvidia/$(awk '{print $8}' /proc/driver/nvidia/version)/lib:$LD_LIBRARY_PATH
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export DATA=/cs/labs/josko/sahar_aharon/fcd_train
export CACHE_DIR=/cs/labs/josko/sahar_aharon/fcd_cache_last1_inference
export RUN=/cs/labs/josko/sahar_aharon/fcd_runs/run_last1_dpt_cross_attention_inference
export OUT="review_outputs/last1_dpt_cross_attention_val_best_$(date +%Y%m%d_%H%M%S)"
python -u -m evaluation.evaluate_rq1 --dataset_root "$DATA" --cache_dir "$CACHE_DIR" --ckpt "$RUN/checkpoints/best.pt" --split val --threshold 0.05 --device cuda --batch_size 8 --num_workers 0 --review --review_per_group 24 --review_nuisance 48 --review_seed 42 --out_dir "$OUT"
```
Outputs include index.md, contact sheets, cases/*.png, report_val.json, per_pair_val.csv,
review_cases.json and review_metadata.json. Provenance records the exact loaded checkpoint
SHA256/epoch/head specification, manifest SHA256, split, threshold and sampling seed.
No checkpoint weights, NIfTI files or feature tensors are exported. Existing nonempty
review directories are rejected to avoid mixing experiments. A missing split cache fails
before inference rather than silently reporting a partial validation set.

After the evaluator succeeds, inspect the index and size, then push only this folder:
```bash
du -sh "$OUT"
git -C .. add -- "foundation_contrastive_diff/$OUT"
git -C .. diff --cached --stat -- "foundation_contrastive_diff/$OUT"
git -C .. commit --only -m "Add single-layer attention validation output review" -- "foundation_contrastive_diff/$OUT"
git -C .. push
```
Do not use git add . or stage external cache/run directories. Each PNG is a separate
small artifact; the evaluator also reports total review size. After the campus push,
on this Windows PC run from the repository root:
```powershell
git pull --ff-only
Get-ChildItem foundation_contrastive_diff/review_outputs -Filter index.md -Recurse
```
Open the generated index in VS Code Markdown Preview and follow contact-sheet/panel
links. The original one-example-per-pathology plots remain for compatibility, but the
full review should use the index and all-pair CSV rather than those first examples.

## Cross-Attention Ablation
The optional `dpt_cross_attention` head retains the frozen last-four cache and the
DPT reassembly/decoder. At each layer, the same projection processes prior/current
features into 96 channels. Two bidirectional cross-attention blocks (four heads each,
with residual paths and feed-forward layers) run on the original 37x37 token grid.
Weights are shared between temporal directions; updates use both streams before either
is overwritten. The resulting current-minus-prior features feed the DPT decoder.
There is no absolute-difference-only path or encoder adaptation. The signed intermediate
features reverse under temporal swapping; exact antisymmetry of the final map is not
enforced. This is Lin-inspired, not a reproduction of their concatenation-based head.

All loss/optimizer/batch settings match the DPT config. The separate run directory avoids
incompatible checkpoint reuse. GPU peak memory, speed and clinical performance remain
unmeasured; full-token attention adds quadratic token cost even at reduced channel width.
Do not stop or overwrite the current DPT run merely because this variant is available.

Complete cluster launch, on a free GPU:
```bash
cd /cs/labs/josko/sahar_aharon/repos && git pull --ff-only
cd foundation_contrastive_diff
source /cs/labs/josko/sahar_aharon/fcd_venv/bin/activate
export LD_LIBRARY_PATH=/usr/local/APP/nvidia/$(awk '{print $8}' /proc/driver/nvidia/version)/lib:$LD_LIBRARY_PATH
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export DATA=/cs/labs/josko/sahar_aharon/fcd_train
export CACHE4=/cs/labs/josko/sahar_aharon/fcd_cache_last4
export CACHE1=/cs/labs/josko/sahar_aharon/fcd_cache_last1
export HEAD_CONFIG=configs/last4_dpt_cross_attention.yaml
export RUN=/cs/labs/josko/sahar_aharon/fcd_runs/run_last4_dpt_cross_attention
python -c "import torch; f,t=torch.cuda.mem_get_info(); print(f'GPU free {f/1e9:.1f}GB / {t/1e9:.1f}GB')"
mkdir -p "$RUN"
nohup bash training/run_last4_dpt.sh >| "$RUN/train.log" 2>&1 &
tail -f "$RUN/train.log"
```
