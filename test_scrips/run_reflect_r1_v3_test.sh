#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"

MODEL_PATH="${MODEL_PATH:-/path/to/Reflect-R1-or-base-model}"
QUESTION_FILE="${QUESTION_FILE:-/path/to/questions.jsonl}"
OUTPUT_DIR="${OUTPUT_DIR:-${REPO_ROOT}/outputs/public_test_v3}"

SIGLIP_URL="${SIGLIP_URL:-grpc://127.0.0.1:52000}"
export SIGLIP_URL

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export CUDA_VISIBLE_DEVICES

IFS=',' read -r -a GPU_IDS <<< "${CUDA_VISIBLE_DEVICES}"
NPROC_PER_NODE="${NPROC_PER_NODE:-${#GPU_IDS[@]}}"
MASTER_PORT="${MASTER_PORT:-24155}"

USE_VLLM="${USE_VLLM:-True}"
NUM_DATA_WORKERS="${NUM_DATA_WORKERS:-4}"
TOTAL_VIDEO_TOKENS="${TOTAL_VIDEO_TOKENS:-24000}"
MAX_FRAMES="${MAX_FRAMES:-768}"
MIN_TOKENS="${MIN_TOKENS:-16}"
MAX_TOKENS="${MAX_TOKENS:-256}"
SAVE_VISION_INFO="${SAVE_VISION_INFO:-False}"

torchrun \
  --nproc_per_node="${NPROC_PER_NODE}" \
  --master_port="${MASTER_PORT}" \
  test_scrips/reflect_r1_v3_test.py \
  --input_path="${QUESTION_FILE}" \
  --save_path="${OUTPUT_DIR}" \
  --data_root="." \
  --model_base="${MODEL_PATH}" \
  --prompt_template="v3_test" \
  --use_env=True \
  --use_vllm="${USE_VLLM}" \
  --batch_size=1 \
  --num_data_workers="${NUM_DATA_WORKERS}" \
  --total_video_tokens="${TOTAL_VIDEO_TOKENS}" \
  --max_frames="${MAX_FRAMES}" \
  --min_tokens="${MIN_TOKENS}" \
  --max_tokens="${MAX_TOKENS}" \
  --save_vision_info="${SAVE_VISION_INFO}"
