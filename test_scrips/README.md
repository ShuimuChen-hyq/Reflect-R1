# Public Test Scripts

This directory contains the public testing entry for Reflect-R1. The runtime is dataset-agnostic and fixes the prompt to `v3_test`.

Important: the loader does not rewrite `video_path` roots at runtime. Your input file must already contain local paths that exist on the current machine.

## Required Inputs

Prepare a local JSON or JSONL file where each record contains:

```json
{
  "id": "sample-0001",
  "video_path": "/absolute/path/to/video.mp4",
  "question": "Your question here.",
  "options": ["A. ...", "B. ...", "C. ...", "D. ..."],
  "duration": 123.4
}
```

Notes:

- `video_path` or `video` is required.
- `question` is required.
- `options` can be either a newline-separated string or a list of answer candidates.
- `duration` is optional. If omitted, the loader estimates it from the video.
- The file must already contain local video paths. This entry does not rewrite prefixes.

If you want to test with the released Reflect-R1 dataset JSONs, first localize them:

```bash
python scripts/open_source/prepare_reflect_r1_data.py localize \
  --input /path/to/Reflect-R1-data/data/reflect_r1_rl_30k_short.json \
  --output /tmp/reflect_r1_rl_30k_short.local.json \
  --short-dir "${SHORT_VIDEO_DIR}" \
  --long-dir "${LONG_VIDEO_DIR}"

python scripts/open_source/prepare_reflect_r1_data.py validate \
  --input /tmp/reflect_r1_rl_30k_short.local.json \
  --must-exist
```

## Runtime Prerequisites

Before running the test entry:

1. Install the Reflect-R1 environment from the repository root.
2. Start the temporal evidence SigLIP server.
3. Make sure `SIGLIP_URL` points to the running server.

## Launch

Use the provided launcher:

```bash
bash test_scrips/run_reflect_r1_v3_test.sh
```

Set these variables before launching:

```bash
export MODEL_PATH=/path/to/model-or-checkpoint
export QUESTION_FILE=/tmp/reflect_r1_rl_30k_short.local.json
export OUTPUT_DIR=/path/to/output_dir
export SIGLIP_URL=grpc://127.0.0.1:52000
export CUDA_VISIBLE_DEVICES=0
```

Official single-GPU configuration:

```bash
export NPROC_PER_NODE=1
export USE_VLLM=True
export NUM_DATA_WORKERS=4
export TOTAL_VIDEO_TOKENS=24000
export MAX_FRAMES=768
export MAX_TOKENS=256
export MIN_TOKENS=16
export SAVE_VISION_INFO=False
```

Official 8-GPU configuration:

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export NPROC_PER_NODE=8
export USE_VLLM=True
export NUM_DATA_WORKERS=4
export TOTAL_VIDEO_TOKENS=24000
export MAX_FRAMES=768
export MAX_TOKENS=256
export MIN_TOKENS=16
export SAVE_VISION_INFO=False
```

The merged prediction file is written to:

```text
${OUTPUT_DIR}.jsonl
```

The launcher also writes one per-rank shard under `${OUTPUT_DIR}/rank*.jsonl`.
Stale rank shards and the previous merged `${OUTPUT_DIR}.jsonl` are cleared at the start of each run.
