#!/bin/sh
# Unified eval runner for ablation comparison:
#   1) scratch-20k
#   2) finetune-40k
#   3) scratch-40k
#
# It runs eval for each setup and writes a summary TSV.
#
# Usage (default directories):
#   sh scripts/compare_ablation_eval.sh
#
# Usage (custom directories/checkpoints):
#   SCRATCH20_DIR=/path/to/expA \
#   FINETUNE40_DIR=/path/to/expB \
#   SCRATCH40_DIR=/path/to/expC \
#   sh scripts/compare_ablation_eval.sh
#
# Optional explicit checkpoint filenames (basename only):
#   SCRATCH20_CKPT=model.20000_3.pt
#   FINETUNE40_CKPT=model.40000_7.pt
#   SCRATCH40_CKPT=model.40000_7.pt
#
# Optional run name:
#   RUN_NAME=ablation_eval_seed1

set -eu

DATA_NAME="${DATA_NAME:-flower_new_dataset_small_elem11}"
CKPT_ROOT="${CKPT_ROOT:-$PWD/checkpoints/$DATA_NAME}"

SCRATCH20_DIR="${SCRATCH20_DIR:-$CKPT_ROOT/ablation_small_scratch}"
FINETUNE40_DIR="${FINETUNE40_DIR:-$CKPT_ROOT/ablation_small_finetune_from_pretrain}"
SCRATCH40_DIR="${SCRATCH40_DIR:-$CKPT_ROOT/ablation_small_scratch_40k}"

SCRATCH20_CKPT="${SCRATCH20_CKPT:-}"
FINETUNE40_CKPT="${FINETUNE40_CKPT:-}"
SCRATCH40_CKPT="${SCRATCH40_CKPT:-}"

RUN_NAME="${RUN_NAME:-ablation_compare_$(date +%Y%m%d_%H%M%S)}"
OUT_DIR="$PWD/results/$DATA_NAME/$RUN_NAME"
mkdir -p "$OUT_DIR"

if [ "$SCRATCH20_DIR" = "$SCRATCH40_DIR" ] && [ -z "$SCRATCH20_CKPT" ] && [ -z "$SCRATCH40_CKPT" ]; then
  echo "ERROR: SCRATCH20_DIR and SCRATCH40_DIR are the same, but no explicit checkpoints were provided."
  echo "Set SCRATCH20_CKPT and SCRATCH40_CKPT to different checkpoint filenames."
  exit 1
fi

select_latest_ckpt() {
  dir="$1"
  explicit="$2"

  if [ -n "$explicit" ]; then
    if [ ! -f "$dir/$explicit" ]; then
      echo "ERROR: checkpoint not found: $dir/$explicit" >&2
      exit 1
    fi
    echo "$explicit"
    return
  fi

  best_file=""
  best_step=-1
  for f in "$dir"/model.*.pt; do
    [ -e "$f" ] || continue
    base="$(basename "$f")"
    step_part="${base#model.}"     # e.g. 20000_3.pt
    step="${step_part%%_*}"        # e.g. 20000
    case "$step" in
      ''|*[!0-9]*)
        continue
        ;;
    esac
    if [ "$step" -gt "$best_step" ]; then
      best_step="$step"
      best_file="$base"
    fi
  done

  if [ -z "$best_file" ]; then
    echo "ERROR: no checkpoint files found in $dir" >&2
    exit 1
  fi
  echo "$best_file"
}

run_one_eval() {
  label="$1"
  model_dir="$2"
  model_ckpt="$3"

  if [ ! -d "$model_dir" ]; then
    echo "ERROR: model directory not found: $model_dir" >&2
    exit 1
  fi

  log_file="$OUT_DIR/${label}.log"
  result_dir="$OUT_DIR/${label}_results"
  mkdir -p "$result_dir"

  echo "[$label] MODEL_DIR=$model_dir"
  echo "[$label] MODEL_NAME=$model_ckpt"

  MODEL_DIR="$model_dir" \
  MODEL_NAME="$model_ckpt" \
  RESULT_PATH="$result_dir" \
  EXP_NAME="$RUN_NAME-$label" \
  sh scripts/run_pretrain_ablation_small.sh eval 2>&1 | tee "$log_file"

  topk_line="$(grep -E 'Topk accuracies:' "$log_file" | tail -n 1 || true)"
  topk_val="$(echo "$topk_line" | sed -E 's/.*Topk accuracies:[[:space:]]*//')"
  if [ -z "$topk_val" ]; then
    topk_val="NA"
  fi

  echo "$label	$model_dir	$model_ckpt	$topk_val	$log_file" >> "$OUT_DIR/summary.tsv"
}

S20_CKPT="$(select_latest_ckpt "$SCRATCH20_DIR" "$SCRATCH20_CKPT")"
FT40_CKPT="$(select_latest_ckpt "$FINETUNE40_DIR" "$FINETUNE40_CKPT")"
S40_CKPT="$(select_latest_ckpt "$SCRATCH40_DIR" "$SCRATCH40_CKPT")"

echo "label	model_dir	model_ckpt	topk_accuracy	log_file" > "$OUT_DIR/summary.tsv"

run_one_eval "scratch20k" "$SCRATCH20_DIR" "$S20_CKPT"
run_one_eval "finetune40k" "$FINETUNE40_DIR" "$FT40_CKPT"
run_one_eval "scratch40k" "$SCRATCH40_DIR" "$S40_CKPT"

echo ""
echo "Done. Summary:"
cat "$OUT_DIR/summary.tsv"
echo ""
echo "Saved to: $OUT_DIR"
