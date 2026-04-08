#!/bin/sh
# One-shot launcher for 3x3 ablation:
#   cases: scratch20k, finetune40k, scratch40k
#   seeds: default 1 2 3
#
# For each seed:
#   1) pretrain (for finetune init)
#   2) scratch 20k
#   3) finetune 40k (from seed-matched pretrain ckpt)
#   4) scratch 40k
#   5) full test eval via compare_ablation_eval.sh
#
# Then generate aggregated report across seeds.
#
# Usage:
#   sh scripts/run_pretrain_ablation_multiseed.sh
#
# Common overrides:
#   SEEDS="1 2 3" DATA_NAME=flower_new_dataset_small_elem11 \
#   EXP_PREFIX=ablation_3x3 SAVE_ITER=5000 \
#   sh scripts/run_pretrain_ablation_multiseed.sh
#
# Skip training and only re-eval + report:
#   SKIP_TRAIN=1 sh scripts/run_pretrain_ablation_multiseed.sh
#
# Force rerun even if checkpoints/results exist:
#   FORCE_RERUN=1 sh scripts/run_pretrain_ablation_multiseed.sh

set -eu

DATA_NAME="${DATA_NAME:-flower_new_dataset_small_elem11}"
DATA_ROOT="${DATA_ROOT:-$PWD/data/$DATA_NAME}"
SEEDS="${SEEDS:-1 2 3}"

EXP_PREFIX="${EXP_PREFIX:-ablation_3x3}"
RUN_GROUP="${RUN_GROUP:-${EXP_PREFIX}_$(date +%Y%m%d_%H%M%S)}"

CKPT_ROOT="${CKPT_ROOT:-$PWD/checkpoints/$DATA_NAME}"
RESULTS_ROOT="${RESULTS_ROOT:-$PWD/results/$DATA_NAME}"
mkdir -p "$CKPT_ROOT" "$RESULTS_ROOT"

PRETRAIN_STEPS="${PRETRAIN_STEPS:-20000}"
SCRATCH_STEPS="${SCRATCH_STEPS:-20000}"
FINETUNE_STEPS="${FINETUNE_STEPS:-40000}"
SCRATCH_LONG_STEPS="${SCRATCH_LONG_STEPS:-40000}"
SAVE_ITER="${SAVE_ITER:-5000}"
EVAL_ITER="${EVAL_ITER:-5000}"
LOG_ITER="${LOG_ITER:-100}"

SKIP_TRAIN="${SKIP_TRAIN:-0}"
SKIP_EVAL="${SKIP_EVAL:-0}"
FORCE_RERUN="${FORCE_RERUN:-0}"

PYTHON_BIN="${PYTHON_BIN:-python}"

if [ "$SAVE_ITER" -le 0 ]; then
  echo "ERROR: SAVE_ITER must be > 0"
  exit 1
fi

ckpt_name_from_steps() {
  step="$1"
  if [ $((step % SAVE_ITER)) -ne 0 ]; then
    echo "ERROR: step=$step is not divisible by SAVE_ITER=$SAVE_ITER" >&2
    exit 1
  fi
  idx=$((step / SAVE_ITER - 1))
  echo "model.${step}_${idx}.pt"
}

run_mode_if_needed() {
  mode="$1"
  exp_name="$2"
  seed="$3"
  max_steps="$4"
  expected_ckpt="$5"
  pretrain_ckpt="${6:-}"

  model_dir="$CKPT_ROOT/$exp_name"
  ckpt_path="$model_dir/$expected_ckpt"

  if [ -f "$ckpt_path" ] && [ "$FORCE_RERUN" != "1" ]; then
    echo "[skip] $mode seed=$seed exp=$exp_name (found $ckpt_path)"
    return
  fi

  if [ "$SKIP_TRAIN" = "1" ]; then
    echo "[skip] training disabled by SKIP_TRAIN=1 ($mode seed=$seed exp=$exp_name)"
    return
  fi

  echo "[run] $mode seed=$seed exp=$exp_name max_steps=$max_steps"
  if [ "$mode" = "finetune_pt" ]; then
    PRETRAIN_CKPT="$pretrain_ckpt" \
    DATA_NAME="$DATA_NAME" DATA_ROOT="$DATA_ROOT" \
    EXP_NAME="$exp_name" SEED="$seed" \
    MAX_STEPS="$max_steps" SAVE_ITER="$SAVE_ITER" EVAL_ITER="$EVAL_ITER" LOG_ITER="$LOG_ITER" \
    sh scripts/run_pretrain_ablation_small.sh "$mode"
  else
    DATA_NAME="$DATA_NAME" DATA_ROOT="$DATA_ROOT" \
    EXP_NAME="$exp_name" SEED="$seed" \
    MAX_STEPS="$max_steps" SAVE_ITER="$SAVE_ITER" EVAL_ITER="$EVAL_ITER" LOG_ITER="$LOG_ITER" \
    sh scripts/run_pretrain_ablation_small.sh "$mode"
  fi
}

assert_ckpt_exists() {
  exp_name="$1"
  ckpt_name="$2"
  ckpt_path="$CKPT_ROOT/$exp_name/$ckpt_name"
  if [ ! -f "$ckpt_path" ]; then
    echo "ERROR: expected checkpoint not found: $ckpt_path"
    echo "Hint: check training logs or set FORCE_RERUN=1 to retrain."
    exit 1
  fi
}

PRETRAIN_CKPT="$(ckpt_name_from_steps "$PRETRAIN_STEPS")"
SCRATCH20_CKPT="$(ckpt_name_from_steps "$SCRATCH_STEPS")"
FINETUNE40_CKPT="$(ckpt_name_from_steps "$FINETUNE_STEPS")"
SCRATCH40_CKPT="$(ckpt_name_from_steps "$SCRATCH_LONG_STEPS")"

RUN_DIR_LIST="$RESULTS_ROOT/$RUN_GROUP/run_dirs.txt"
mkdir -p "$RESULTS_ROOT/$RUN_GROUP"
: > "$RUN_DIR_LIST"

for seed in $SEEDS; do
  PRETRAIN_EXP="${EXP_PREFIX}_pretrain_seed${seed}"
  SCRATCH20_EXP="${EXP_PREFIX}_scratch20k_seed${seed}"
  FINETUNE40_EXP="${EXP_PREFIX}_finetune40k_seed${seed}"
  SCRATCH40_EXP="${EXP_PREFIX}_scratch40k_seed${seed}"

  run_mode_if_needed "pretrain" "$PRETRAIN_EXP" "$seed" "$PRETRAIN_STEPS" "$PRETRAIN_CKPT"
  run_mode_if_needed "scratch" "$SCRATCH20_EXP" "$seed" "$SCRATCH_STEPS" "$SCRATCH20_CKPT"

  assert_ckpt_exists "$PRETRAIN_EXP" "$PRETRAIN_CKPT"
  run_mode_if_needed "finetune_pt" "$FINETUNE40_EXP" "$seed" "$FINETUNE_STEPS" "$FINETUNE40_CKPT" \
    "$CKPT_ROOT/$PRETRAIN_EXP/$PRETRAIN_CKPT"

  run_mode_if_needed "scratch" "$SCRATCH40_EXP" "$seed" "$SCRATCH_LONG_STEPS" "$SCRATCH40_CKPT"

  assert_ckpt_exists "$SCRATCH20_EXP" "$SCRATCH20_CKPT"
  assert_ckpt_exists "$FINETUNE40_EXP" "$FINETUNE40_CKPT"
  assert_ckpt_exists "$SCRATCH40_EXP" "$SCRATCH40_CKPT"

  SEED_RUN_NAME="${RUN_GROUP}_seed${seed}"
  SEED_RUN_DIR="$RESULTS_ROOT/$SEED_RUN_NAME"
  if [ "$SKIP_EVAL" = "1" ]; then
    echo "[skip] eval disabled by SKIP_EVAL=1 (seed=$seed)"
  elif [ -f "$SEED_RUN_DIR/summary.tsv" ] && [ "$FORCE_RERUN" != "1" ]; then
    echo "[skip] eval seed=$seed (found $SEED_RUN_DIR/summary.tsv)"
  else
    echo "[run] eval seed=$seed -> $SEED_RUN_NAME"
    DATA_NAME="$DATA_NAME" \
    RUN_NAME="$SEED_RUN_NAME" \
    SCRATCH20_DIR="$CKPT_ROOT/$SCRATCH20_EXP" \
    FINETUNE40_DIR="$CKPT_ROOT/$FINETUNE40_EXP" \
    SCRATCH40_DIR="$CKPT_ROOT/$SCRATCH40_EXP" \
    SCRATCH20_CKPT="$SCRATCH20_CKPT" \
    FINETUNE40_CKPT="$FINETUNE40_CKPT" \
    SCRATCH40_CKPT="$SCRATCH40_CKPT" \
    sh scripts/compare_ablation_eval.sh
  fi

  echo "$SEED_RUN_DIR" >> "$RUN_DIR_LIST"
done

echo "[run] generating aggregated report"
"$PYTHON_BIN" scripts/report_ablation_multiseed.py \
  --run-dirs-file "$RUN_DIR_LIST" \
  --out-dir "$RESULTS_ROOT/$RUN_GROUP"

echo ""
echo "Done."
echo "Run group: $RUN_GROUP"
echo "Per-seed compare dirs list: $RUN_DIR_LIST"
echo "Aggregated report: $RESULTS_ROOT/$RUN_GROUP/report.md"
