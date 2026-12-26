#!/usr/bin/env bash
# Few-shot pipeline stages (see FEW_SHOT_DIFF_PLAN.md and configs/README.md "Few-shot ...").
# Usage: bash training/run_few_shot.sh <stage> [extra args]
#   audit | generate <slice> <num_slices> | generate_bench | generate_launch <workers> | generate_status
#   | generate_check | manifest | stores | scene_store | nochange_store | benchmark | train | run_summary | diagnose
#   | episode_stats | eval_synthetic | eval_icu | review | support_study | support_kinds | support_retrieval
#   | support_sets | support_selection | support_choices | heldout | chextemporal | curves | icu_breakdown | val_sweep
#   | sign_audit
# Every stage is resumable/idempotent where possible; no process is stopped by this script.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source "${FCD_VENV:-/cs/labs/josko/sahar_aharon/fcd_venv}/bin/activate"
export LD_LIBRARY_PATH="/usr/local/APP/nvidia/$(awk '{print $8}' /proc/driver/nvidia/version 2>/dev/null || echo none)/lib:${LD_LIBRARY_PATH:-}"
# cupy (gryds B-spline CUDA, used by the DRR device insertion) compiles kernels with the venv's NVRTC.
for nvrtc in "${VIRTUAL_ENV:-}"/lib/python3*/site-packages/nvidia/cuda_nvrtc/lib; do
  [[ -d "$nvrtc" ]] && export LD_LIBRARY_PATH="$nvrtc:$LD_LIBRARY_PATH"
done
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
# --ctrate_fetch_root downloads (hf_xet): no chunk cache in ~/.cache, the home quota is small.
export HF_XET_CHUNK_CACHE_SIZE_BYTES="${HF_XET_CHUNK_CACHE_SIZE_BYTES:-0}"
CONFIG="${CONFIG:-configs/few_shot_6_9_12.yaml}"
value() { python -m training.config_yaml "$CONFIG" "$1"; }
# GEN_OUT=<folder>: the generate* / manifest / scene_store stages work on another corpus folder (the extra corpus).
CORPUS="${GEN_OUT:-$(value corpus_root)}"
RUN="$(value run_root)"
DATA="$(value val_dataset_root)"
VAL_STORE="$(value val_store)"
CLINICAL="${CLINICAL:-}"
ARM_A="${ARM_A:-}"
review_inputs() {  # review / support_study: ICU data of this repo and the layer-fusion arm A checkpoint by default
  CLINICAL="${CLINICAL:-$(cd .. && pwd)/python_files/annotation tool}"
  ARM_A="${ARM_A:-/cs/labs/josko/sahar_aharon/fcd_runs/run_layer_fusion_6_9_12_ce_30/checkpoints/arm_A/best.pt}"
  [[ -f "$ARM_A" ]] || { echo "No arm A checkpoint at $ARM_A (set ARM_A=<arm A best.pt>)"; exit 1; }
}
publish() {  # $1 folder, $2 commit title: .md/.json/.png only and < 100 MB, then commit + push (PUBLISH=0: local)
  python -c 'from pathlib import Path; import sys; files=[f for f in Path(sys.argv[1]).rglob("*") if f.is_file()]; assert files and all(f.suffix in (".md", ".json", ".png") for f in files), "Unexpected review file"; size=sum(f.stat().st_size for f in files); assert size < 100*1024**2, "Review exceeds 100 MiB"; print(f"[review] {len(files)} files, {size/1e6:.1f} MB: {sys.argv[1]}/index.md")' "$1"
  if [[ "${PUBLISH:-1}" == 1 ]]; then
    git add -- "$1"
    git commit --only -m "$2" -m "Co-authored-by: Copilot <223556219+Copilot@users.noreply.github.com>" -- "$1"
    git pull --rebase --autostash origin main
    git push origin HEAD:main
    echo "[published] $1"
  fi
}
stage="${1:?stage required}"
shift || true
mkdir -p "$RUN"
case "$stage" in
  audit)
    python -u -m data_generation.audit_fewshot_inputs --source_manifest "$DATA/manifest_split.jsonl" \
      ${CLINICAL:+--clinical_root "$CLINICAL"} --device cuda --output "$RUN/audit_fewshot.json" "$@" ;;
  generate)
    slice="${1:?slice index}"; slices="${2:?number of slices}"; shift 2
    mkdir -p "$CORPUS/logs"
    python -u -m data_generation.generate_supervoxel_corpus --source_manifest "$DATA/manifest_split.jsonl" \
      --output "$CORPUS" --slice_index "$slice" --num_slices "$slices" --device cuda "$@" \
      >> "$CORPUS/logs/generate_slice${slice}.log" 2>&1 ;;
  generate_bench)
    # One worker, 3 CTs x 4 scenes into a scratch folder: per-stage times, GPU/RAM peak, full-corpus projection.
    python -u -m data_generation.generate_supervoxel_corpus --source_manifest "$DATA/manifest_split.jsonl" \
      --output "${CORPUS}_bench" --device cuda --benchmark --scenes_per_ct 4 "$@" ;;
  generate_launch)
    # N background workers on this PC (slice i of N each; resumable). Keep N fixed for one corpus:
    # stop all workers before relaunching with another N. GPUS="0 1" spreads workers over GPUs.
    workers="${1:?number of workers}"; shift
    mkdir -p "$CORPUS/logs"
    read -r -a gpus <<< "${GPUS:-0}"
    for ((i = 0; i < workers; i++)); do
      pid_file="$CORPUS/logs/generate_slice$i.pid"
      if [[ -f "$pid_file" ]] && kill -0 "$(cat "$pid_file")" 2>/dev/null; then
        echo "worker $i already running (pid $(cat "$pid_file"))"; continue
      fi
      gpu="${gpus[$((i % ${#gpus[@]}))]}"
      echo "=== $(date '+%F %T') launched worker $i/$workers (args: $*) ===" >> "$CORPUS/logs/generate_slice$i.log"
      CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS="${WORKER_THREADS:-2}" nohup python -u \
        -m data_generation.generate_supervoxel_corpus --source_manifest "$DATA/manifest_split.jsonl" \
        --output "$CORPUS" --slice_index "$i" --num_slices "$workers" --device cuda "$@" \
        >> "$CORPUS/logs/generate_slice$i.log" 2>&1 &
      echo $! > "$pid_file"
      echo "worker $i/$workers: pid $!, GPU $gpu, log $CORPUS/logs/generate_slice$i.log"
    done
    echo "Stop all workers: kill \$(cat $CORPUS/logs/generate_slice*.pid)" ;;
  generate_check)
    # Before (re)launching: per source, how many train CTs have their CT file and lobe segmentations.
    # Missing CT-RATE CTs: add --ctrate_fetch_root DIR (downloadable count), and --check_fetch 3 to
    # download 3 of them, verify them against their segmentations and measure the download speed.
    python -u -m data_generation.generate_supervoxel_corpus --source_manifest "$DATA/manifest_split.jsonl" \
      --output "$CORPUS" --check_inputs "$@" ;;
  generate_status)
    python -u -m data_generation.generate_supervoxel_corpus --output "$CORPUS" --status
    for log in "$CORPUS"/logs/generate_slice*.log; do
      [[ -f "$log" ]] && echo "$(basename "$log"): $(tail -n 1 "$log")"
    done
    if command -v nvidia-smi > /dev/null; then
      nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader
    fi ;;
  manifest)
    python -u -m data_generation.generate_supervoxel_corpus --output "$CORPUS" --build_manifest ;;
  stores)
    [[ -z "${GEN_OUT:-}" ]] || { echo "stores also rebuilds the validation store; use scene_store with GEN_OUT"; exit 1; }
    python -u -m datasets.image_store scenes --root "$CORPUS" --destination "$CORPUS/_store"
    python -u -m datasets.image_store pairs --root "$DATA" --split val --destination "$VAL_STORE" ;;
  scene_store)
    # Only the scene store of $CORPUS (e.g. GEN_OUT=<extra corpus>); never touches a store a training reads.
    [[ -d "$CORPUS/_store" ]] && { echo "$CORPUS/_store exists; remove it first if no training reads it"; exit 1; }
    python -u -m datasets.image_store scenes --root "$CORPUS" --destination "$CORPUS/_store" ;;
  nochange_store)
    # Train-split pathology pairs without pathology (empty supports / queries); destination = config nochange_store.
    python -u -m datasets.image_store pairs --root "$DATA" --split train --no_change \
      --destination "$(value nochange_store)" ;;
  benchmark)
    python -u -m training.train_few_shot --config "$CONFIG" --benchmark "$@" | tee "$RUN/benchmark.log" ;;
  diagnose)
    # Read-only check of <run>/last.pt, or of the evaluated best_<name>.pt heads with --best (threshold sweep on
    # training episodes vs validation, per-task errors, example panels of training episodes and validation tasks);
    # safe during training. Published to review_outputs/ like review (PUBLISH=0 keeps it local).
    out="review_outputs/few_shot_diagnose_$(basename "$RUN")_$(date +%Y%m%d_%H%M)"
    python -u -m evaluation.diagnose_few_shot --config "$CONFIG" --output "$out" "$@"
    publish "$out" "Few-shot diagnose of $(basename "$RUN"): training episodes vs validation, example panels" ;;
  curves)
    # CPU: per-epoch training loss, training Dice and validation scores (exact / shuffled / ellipse supports,
    # n = 1/4/16) of run folders or names under the runs folder (default: run 2, the combined run, run 6),
    # published to review_outputs/ like review.
    runs=("$@")
    (( ${#runs[@]} )) || runs=(run_few_shot_6_9_12 run_few_shot_6_9_12_combined run_few_shot_6_9_12_run6_coarse_union)
    out="review_outputs/few_shot_curves_$(date +%Y%m%d_%H%M)"
    python -u -m evaluation.plot_few_shot_curves --runs_root "$(dirname "$RUN")" --runs "${runs[@]}" --output "$out"
    publish "$out" "Few-shot training curves: ${runs[*]}" ;;
  icu_breakdown)
    # Why the runs differ on ICU-100: heads of several runs side by side (--heads label=<run name>:<head> ...),
    # union supports at n = 16 by default; F1 at several thresholds, predicted area, confidence inside / outside the
    # clinicians' marks, sign agreement, F1 per sign, the pairs that differ most. Published like review.
    review_inputs
    out="review_outputs/few_shot_icu_breakdown_$(date +%Y%m%d_%H%M)"
    python -u -m evaluation.icu_breakdown --runs_root "$(dirname "$RUN")" --clinical_root "$CLINICAL" \
      --arm_a_checkpoint "$ARM_A" --output "$out" "$@"
    publish "$out" "Few-shot ICU breakdown: why the runs differ" ;;
  val_sweep)
    # Synthetic validation by score threshold: heads of several runs (--heads label=<run name>:<head> ...) on the
    # selection manifest; pixel Dice (the selection metric, n 1/4/16) and region F1 (the ICU rule, ellipse supports,
    # n = 16) per threshold, per task at the best threshold. Published like review.
    review_inputs
    out="review_outputs/few_shot_val_sweep_$(date +%Y%m%d_%H%M)"
    python -u -m evaluation.val_threshold_sweep --runs_root "$(dirname "$RUN")" --dataset_root "$DATA" \
      --store "$VAL_STORE" --arm_a_checkpoint "$ARM_A" --output "$out" "$@"
    publish "$out" "Few-shot synthetic validation by threshold" ;;
  sign_audit)
    # CPU: label-convention audit of CONFIG's training corpus under three rules (density / meaning as configured /
    # meaning for every family): labels against the image direction and against appearance / disappearance, and
    # how mixed each mission is. Published like review.
    out="review_outputs/few_shot_sign_audit_$(basename "$CONFIG" .yaml)_$(date +%Y%m%d_%H%M)"
    python -u -m training.sign_audit --config "$CONFIG" --output "$out" "$@"
    publish "$out" "Few-shot label-convention audit of $(basename "$CONFIG" .yaml)" ;;
  episode_stats)
    # CPU check of episode settings before a run: per-level query target area and coarse share of CONFIG and
    # of any further configs given, next to the synthetic validation queries. E.g.
    # CONFIG=configs/few_shot_6_9_12_combined.yaml ... episode_stats configs/few_shot_6_9_12_run6_coarse_union.yaml
    python -u -m training.episode_stats --config "$CONFIG" "$@" ;;
  train)
    exec 8>"$RUN/.few_shot.lock"
    flock -n 8 || { echo "Few-shot training already running for $RUN"; exit 1; }
    resume=""; [[ -f "$RUN/last.pt" ]] && resume="--resume"
    python -u -m training.train_few_shot --config "$CONFIG" $resume "$@" >> "$RUN/train.log" 2>&1 ;;
  run_summary)
    # CONFIG's training results without checkpoints (summary, identity, benchmark, validation per epoch, metrics,
    # end of train.log), published like review.
    out="review_outputs/few_shot_train_$(basename "$RUN")_$(date +%Y%m%d_%H%M)"
    python -u -m training.run_summary --run_root "$RUN" --output "$out" "$@"
    publish "$out" "Few-shot training results of $(basename "$RUN")" ;;
  eval_synthetic)
    out="$RUN/eval_synthetic_$(date +%Y%m%d_%H%M%S)"
    python -u -m evaluation.evaluate_few_shot synthetic --run_root "$RUN" --dataset_root "$DATA" \
      --split val --store "$VAL_STORE" --output "$out" "$@" ;;
  eval_icu)
    : "${CLINICAL:?set CLINICAL to the ICU annotation-tool root}"
    out="$RUN/eval_icu_$(date +%Y%m%d_%H%M%S)"
    python -u -m evaluation.evaluate_few_shot icu --run_root "$RUN" --clinical_root "$CLINICAL" \
      --support_modes consensus consensus_2 reader:Avi reader:Benny reader:Sigal reader:Smadar reader:Nitzan \
      --retrieval --synthetic_supports "$DATA" --store "$VAL_STORE" --calibrate \
      ${ARM_A:+--arm_a_checkpoint "$ARM_A" --finetune_steps 20} --output "$out" "$@" ;;
  review)
    # Viewable results of the run's best_<name>.pt (default every head; --arms a b ... to choose):
    # ICU-100 panels + clinician F1 at n 1/4/16/64 (consensus supports, 10 draws; exploratory, plan section 6),
    # secondary F1 at n=16 with thresholds chosen on synthetic val (--no-calibrate skips) and synthetic val
    # panels, into review_outputs/ (.md/.json/.png only, < 100 MB), committed and pushed
    # (PUBLISH=0 keeps it local). Shares the GPU with a running training; touches no training-hashed source.
    review_inputs
    out="review_outputs/few_shot_$(basename "$RUN")_$(date +%Y%m%d_%H%M)"
    python -u -m evaluation.review_few_shot --run_root "$RUN" --clinical_root "$CLINICAL" --dataset_root "$DATA" \
      --store "$VAL_STORE" --arm_a_checkpoint "$ARM_A" --output "$out" "$@"
    publish "$out" "Few-shot review of $(basename "$RUN"): ICU-100 and synthetic validation panels" ;;
  support_study)
    # ICU support-format study (exploratory): the clinicians' labels given to the supports as >= k of 5
    # (k = 1..5), as votes (every label, 20% per clinician), as the union with both signs where clinicians disagree
    # (majority_1, split_1) and as one clinician's labels (scored against that
    # clinician vs the others). Default every head of the run, n 4/16/64, 5 draws; same publishing as review.
    review_inputs
    out="review_outputs/few_shot_support_study_$(basename "$RUN")_$(date +%Y%m%d_%H%M)"
    python -u -m evaluation.icu_support_study --run_root "$RUN" --clinical_root "$CLINICAL" \
      --arm_a_checkpoint "$ARM_A" --output "$out" "$@"
    publish "$out" "Few-shot ICU support-format study of $(basename "$RUN")" ;;
  support_kinds)
    # ICU support-kind study, heads of several runs (--heads label=<run name>:<head> ...): consensus >= k of 5,
    # votes, union with both signs, mixed clinicians, one clinician, union without one clinician; n 1/4/16/64,
    # 5 draws; every map scored on a threshold grid, thresholds chosen by cross-validation over patient groups,
    # patient bootstrap. Scoring in WORKERS processes (default 16); finished kinds are kept in KINDS_WORK
    # (default <runs>/support_kinds_work), so a rerun resumes. Published like review.
    review_inputs
    out="review_outputs/few_shot_support_kinds_$(date +%Y%m%d_%H%M)"
    python -u -m evaluation.icu_support_kinds --runs_root "$(dirname "$RUN")" --clinical_root "$CLINICAL" \
      --arm_a_checkpoint "$ARM_A" --work_dir "${KINDS_WORK:-$(dirname "$RUN")/support_kinds_work}" \
      --workers "${WORKERS:-16}" --output "$out" "$@"
    publish "$out" "Few-shot ICU support-kind study" ;;
  support_retrieval)
    # ICU support-retrieval study, heads of several runs (--heads label=<run name>:<head> ...): union labels, the
    # support pairs chosen per query (random, nearest frozen CLS difference / current image / combined, guided by
    # the head's support-free map, farthest and an upper bound from the query's own labels as controls); n 1/4/16/64;
    # thresholds chosen by cross-validation over patient groups, patient bootstrap, paired with random supports.
    # Finished strategies are kept in RETRIEVAL_WORK (default <runs>/support_retrieval_work). Published like review.
    review_inputs
    out="review_outputs/few_shot_support_retrieval_$(date +%Y%m%d_%H%M)"
    python -u -m evaluation.icu_support_retrieval --runs_root "$(dirname "$RUN")" --clinical_root "$CLINICAL" \
      --arm_a_checkpoint "$ARM_A" --work_dir "${RETRIEVAL_WORK:-$(dirname "$RUN")/support_retrieval_work}" \
      --workers "${WORKERS:-16}" --output "$out" "$@"
    publish "$out" "Few-shot ICU support-retrieval study" ;;
  support_sets)
    # ICU random support sets (--heads label=<run name>:<head> ... --fixed label=<synthetic-validation threshold>):
    # per query and n, 20 random support sets each scored on its own; spread per query and what the better sets
    # share (similarity by the retrieval rule, label match, label area, sign). Kept in SETS_WORK (default
    # <runs>/support_sets_work). CPU works (--device cpu --precision fp32). Published like review.
    review_inputs
    out="review_outputs/few_shot_support_sets_$(date +%Y%m%d_%H%M)"
    python -u -m evaluation.icu_support_sets --runs_root "$(dirname "$RUN")" --clinical_root "$CLINICAL" \
      --work_dir "${SETS_WORK:-$(dirname "$RUN")/support_sets_work}" --workers "${WORKERS:-16}" --output "$out" "$@"
    publish "$out" "Few-shot ICU random support sets" ;;
  support_selection)
    # Pre-declared ICU support selection by direction of change (plan section 6): random vs supports matched to the
    # direction estimated from the support-free FSDiff map, nearest CLS difference, and matched / mismatched controls
    # from the true labels; fixed synthetic-validation thresholds (--fixed for every predictor), Bonferroni-adjusted
    # primary. Kept in SELECTION_WORK (default <runs>/support_selection_work). Published like review.
    review_inputs
    out="review_outputs/few_shot_support_selection_$(date +%Y%m%d_%H%M)"
    python -u -m evaluation.icu_support_selection --runs_root "$(dirname "$RUN")" --clinical_root "$CLINICAL" \
      --arm_a_checkpoint "$ARM_A" --work_dir "${SELECTION_WORK:-$(dirname "$RUN")/support_selection_work}" \
      --workers "${WORKERS:-16}" --output "$out" "$@"
    publish "$out" "Few-shot ICU support selection by direction" ;;
  support_choices)
    # Which supports the support_selection test chose and how each query scored with them (plan section 6): rebuilds
    # its support sets (sha256 checked against the cached scores in SELECTION_WORK) and reads those scores; only the
    # --panels K queries are run again. Pass support_selection's --heads / --primary / --fixed. Published like review.
    review_inputs
    out="review_outputs/few_shot_support_choices_$(date +%Y%m%d_%H%M)"
    python -u -m evaluation.icu_support_choices --runs_root "$(dirname "$RUN")" --clinical_root "$CLINICAL" \
      --work_dir "${SELECTION_WORK:-$(dirname "$RUN")/support_selection_work}" --output "$out" "$@"
    publish "$out" "Few-shot ICU support selection: chosen supports" ;;
  chextemporal)
    # CheXTemporal gold (CheXpert images first): few-shot supports from other patient folds' expert boxes, the paper's
    # localization measures (pixel AUROC, pointing, area-matched IoU, CNR, energy in box). Needs the audit and
    # images.jsonl of prepare_chextemporal / chextemporal_images in CHEXTEMPORAL_WORK; panels (CheXpert X-rays) go
    # there too with --panels N, never into the repository. Published like review (aggregates only).
    review_inputs
    W="${CHEXTEMPORAL_WORK:-/cs/labs/josko/sahar_aharon/chextemporal_work}"
    out="review_outputs/few_shot_chextemporal_$(date +%Y%m%d_%H%M)"
    python -u -m evaluation.evaluate_chextemporal --audit "$W/audit" --images "$W/images/images.jsonl" \
      --runs_root "$(dirname "$RUN")" --arm_a_checkpoint "$ARM_A" --workers "${WORKERS:-16}" \
      --panels_dir "$W/panels" --output "$out" "$@"
    publish "$out" "Few-shot CheXTemporal gold evaluation" ;;
  heldout)
    # Held-out training missions (plan section 6): heads of several runs (--heads label=<run name>:<head> ...) on
    # fixed episodes of their own training missions, drawn from their training scenes (seen) and from scenes of
    # validation-split CTs (HELDOUT; made with GEN_OUT=$HELDOUT ... generate_launch ... --split val, then
    # GEN_OUT=$HELDOUT ... manifest and scene_store). Published like review.
    out="review_outputs/few_shot_heldout_$(date +%Y%m%d_%H%M)"
    python -u -m evaluation.heldout_missions --runs_root "$(dirname "$RUN")" \
      --heldout_root "${HELDOUT:-/cs/labs/josko/sahar_aharon/fcd_fewshot_supervoxel_heldout}" --output "$out" "$@"
    publish "$out" "Few-shot held-out training missions" ;;
  *) echo "Unknown stage $stage"; exit 2 ;;
esac
