#!/bin/sh
# Small-scale ablation runner for:
# 1) scratch training
# 2) BE-denoising pretrain -> finetune
#
# Usage:
#   sh scripts/run_pretrain_ablation_small.sh pretrain
#   sh scripts/run_pretrain_ablation_small.sh scratch
#   PRETRAIN_CKPT=/abs/path/model.5000_0.pt sh scripts/run_pretrain_ablation_small.sh finetune_pt
#   MODEL_DIR=/abs/path MODEL_NAME=model.5000_0.pt sh scripts/run_pretrain_ablation_small.sh eval

set -eu

MODE="${1:-}"
if [ -z "$MODE" ]; then
  echo "Missing MODE. Use one of: pretrain | scratch | finetune_pt | eval"
  exit 1
fi

DATA_ROOT="${DATA_ROOT:-$PWD/data/flower_new_dataset_small_elem11}"

export DATA_NAME="${DATA_NAME:-flower_new_dataset_small_elem11}"
export RBF_HIGH="${RBF_HIGH:-12}"
export RBF_GAP="${RBF_GAP:-0.2}"
export SIGMA="${SIGMA:-0.15}"

# Small model for fast ablation
export EMB_DIM="${EMB_DIM:-128}"
export ENC_NUM_LAYERS="${ENC_NUM_LAYERS:-6}"
export ENC_HEADS="${ENC_HEADS:-8}"
export ENC_FILTER_SIZE="${ENC_FILTER_SIZE:-512}"
export DROPOUT="${DROPOUT:-0.0}"
export ATTN_DROPOUT="${ATTN_DROPOUT:-0.0}"

export TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-1024}"
export VAL_BATCH_SIZE="${VAL_BATCH_SIZE:-1024}"
export TEST_BATCH_SIZE="${TEST_BATCH_SIZE:-1024}"
export NUM_WORKERS="${NUM_WORKERS:-4}"
export SEED="${SEED:-1}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export NUM_GPUS_PER_NODE="${NUM_GPUS_PER_NODE:-1}"
export NUM_NODES="${NUM_NODES:-1}"
export NODE_RANK="${NODE_RANK:-0}"
export MASTER_ADDR="${MASTER_ADDR:-localhost}"
export MASTER_PORT="${MASTER_PORT:-1235}"

# Short budget for quick comparison
export SCALE="${SCALE:-8}"
export EPOCH="${EPOCH:-20}"
export MAX_STEPS="${MAX_STEPS:-20000}"
export SAVE_ITER="${SAVE_ITER:-5000}"
export EVAL_ITER="${EVAL_ITER:-5000}"
export LOG_ITER="${LOG_ITER:-100}"
export RESUME="${RESUME:-0}"

if [ "$MODE" = "pretrain" ]; then
  export EXP_NAME="${EXP_NAME:-ablation_small_pretrain}"
  export TRAIN_FILE="${TRAIN_FILE:-$DATA_ROOT/pretrain_train.txt}"
  export VAL_FILE="${VAL_FILE:-$DATA_ROOT/pretrain_val.txt}"
  export TEST_FILE="${TEST_FILE:-$DATA_ROOT/val.txt}"
  export MODEL_PATH="${MODEL_PATH:-$PWD/checkpoints/$DATA_NAME/$EXP_NAME/}"
  export RESULT_PATH="${RESULT_PATH:-$PWD/results/$DATA_NAME/$EXP_NAME/}"
  export LOAD_FROM="${LOAD_FROM:-}"
  sh scripts/train.sh
  exit 0
fi

if [ "$MODE" = "scratch" ]; then
  export EXP_NAME="${EXP_NAME:-ablation_small_scratch}"
  export TRAIN_FILE="${TRAIN_FILE:-$DATA_ROOT/train.txt}"
  export VAL_FILE="${VAL_FILE:-$DATA_ROOT/val.txt}"
  export TEST_FILE="${TEST_FILE:-$DATA_ROOT/test.txt}"
  export MODEL_PATH="${MODEL_PATH:-$PWD/checkpoints/$DATA_NAME/$EXP_NAME/}"
  export RESULT_PATH="${RESULT_PATH:-$PWD/results/$DATA_NAME/$EXP_NAME/}"
  export LOAD_FROM=""
  sh scripts/train.sh
  exit 0
fi

if [ "$MODE" = "finetune_pt" ]; then
  : "${PRETRAIN_CKPT:?Set PRETRAIN_CKPT to an absolute checkpoint path from pretraining.}"
  export EXP_NAME="${EXP_NAME:-ablation_small_finetune_from_pretrain}"
  export TRAIN_FILE="${TRAIN_FILE:-$DATA_ROOT/train.txt}"
  export VAL_FILE="${VAL_FILE:-$DATA_ROOT/val.txt}"
  export TEST_FILE="${TEST_FILE:-$DATA_ROOT/test.txt}"
  export MODEL_PATH="${MODEL_PATH:-$PWD/checkpoints/$DATA_NAME/$EXP_NAME/}"
  export RESULT_PATH="${RESULT_PATH:-$PWD/results/$DATA_NAME/$EXP_NAME/}"
  export LOAD_FROM="$PRETRAIN_CKPT"
  sh scripts/train.sh
  exit 0
fi

if [ "$MODE" = "eval" ]; then
  : "${MODEL_DIR:?Set MODEL_DIR to checkpoint directory.}"
  : "${MODEL_NAME:?Set MODEL_NAME, e.g. model.20000_3.pt}"
  export EXP_NAME="${EXP_NAME:-ablation_small_eval}"
  export TRAIN_FILE="${TRAIN_FILE:-$DATA_ROOT/train.txt}"
  export VAL_FILE="${VAL_FILE:-$DATA_ROOT/val.txt}"
  export TEST_FILE="${TEST_FILE:-$DATA_ROOT/test.txt}"
  export MODEL_PATH="$MODEL_DIR"
  export RESULT_PATH="${RESULT_PATH:-$PWD/results/$DATA_NAME/$EXP_NAME/}"
  export DO_VALIDATE="${DO_VALIDATE:-0}"
  export LOAD_FROM=""
  sh scripts/eval_multiGPU.sh
  exit 0
fi

echo "Unknown MODE: $MODE"
exit 1
