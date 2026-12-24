#!/usr/bin/env bash
# Run 7 vs run 7 with prior-conditioned current tokens (configs/few_shot_6_9_12_run7_current.yaml, plan section 4.9):
# every comparison in one chain, each stage published to review_outputs like review. The new head's fixed thresholds
# are chosen like run 7's: the best synthetic-validation pixel Dice of the val_sweep (never on ICU or CheXTemporal).
#   curves            training / validation curves of both runs
#   val_sweep         synthetic validation by threshold (gives the new head's fixed thresholds)
#   support_kinds     ICU-100, union labels, thresholds by cross-validation, paired rc_fsdiff - r7_fsdiff
#   support_selection ICU-100 at the fixed thresholds: random supports and the direction rules / controls
#   chextemporal      every mission (incl. hint-free), paired rc - r7 with and without supports
#   review            ICU-100 panels of the new run
# A failed stage is reported and the chain continues (except val_sweep, which the later stages need).
# Usage (campus): WORKERS=16 nohup bash training/compare_current_fusion.sh >| ~/compare_current.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."
R7=run_few_shot_6_9_12_run7_wide_empty
RC=run_few_shot_6_9_12_run7_current
RUNS=/cs/labs/josko/sahar_aharon/fcd_runs
STAGE=(bash training/run_few_shot.sh)
HEADS=("r7_fsdiff=$R7:fsdiff" "rc_fsdiff=$RC:fsdiff")
[[ -f "$RUNS/$RC/best_fsdiff.pt" ]] || { echo "No $RUNS/$RC/best_fsdiff.pt"; exit 1; }
step() {
  echo "[compare] $(date +%H:%M) $1"; shift
  "$@" || echo "[compare] FAILED: $*"
}
step "curves" "${STAGE[@]}" curves "$R7" "$RC"
echo "[compare] $(date +%H:%M) val_sweep"
"${STAGE[@]}" val_sweep --heads "${HEADS[@]}" || { echo "[compare] FAILED: val_sweep"; exit 1; }
sweep=$(ls -d review_outputs/few_shot_val_sweep_* | sort | tail -n 1)
read -r T T0 < <(python -c 'import json, sys; p = json.load(open(sys.argv[1] + "/summary.json"))["pixel"]
print(p["rc_fsdiff"]["best"], p["rc_fsdiff_n0"]["best"])' "$sweep")
echo "[compare] rc_fsdiff threshold $T, rc_fsdiff_n0 $T0 (best synthetic pixel Dice in $sweep)"
FIXED=(r7_fsdiff=0.1 r7_fsdiff_n0=0.05 "rc_fsdiff=$T" "rc_fsdiff_n0=$T0" arm_a_supervised=0.4)
KINDS_WORK=$RUNS/support_kinds_work_current step "ICU support_kinds" "${STAGE[@]}" support_kinds \
  --heads "${HEADS[@]}" --kinds consensus_1 --compare rc_fsdiff r7_fsdiff
SELECTION_WORK=$RUNS/support_selection_work_current step "ICU support_selection" "${STAGE[@]}" support_selection \
  --heads "${HEADS[@]}" --primary r7_fsdiff --fixed "${FIXED[@]}"
step "CheXTemporal" "${STAGE[@]}" chextemporal --heads "${HEADS[@]}" --fixed "${FIXED[@]}" \
  --compare rc_fsdiff r7_fsdiff --compare rc_fsdiff_n0 r7_fsdiff_n0
CONFIG=configs/few_shot_6_9_12_run7_current.yaml step "review of $RC" "${STAGE[@]}" review
echo "[compare] $(date +%H:%M) done"
