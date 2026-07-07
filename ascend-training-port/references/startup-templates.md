# Ascend Startup Templates

Copy these patterns into task-specific scripts. Keep task hyperparameters identical to the original experiment.

## KTP-style launch script

```bash
#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="${REPO_DIR:-/models/code/project}"
OUT_ROOT="${OUT_ROOT:-/models/output/project_task}"
RUN_NAME="${RUN_NAME:-task_ascend_default}"
RUN_DIR="${OUT_ROOT}/${RUN_NAME}"
LOG_FILE="${RUN_DIR}/train.log"
TORCHRUN_LOG_DIR="${RUN_DIR}/torchrun_logs"

mkdir -p "${RUN_DIR}" "${TORCHRUN_LOG_DIR}"
cd "${REPO_DIR}"

source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null || \
source /usr/local/Ascend/cann/set_env.sh 2>/dev/null || true

export PYTHONPATH="${REPO_DIR}:${PYTHONPATH:-}"

NPROC_PER_NODE="${NPROC_PER_NODE:-4}"
EPOCHS="${EPOCHS:-300}"
BATCH_SIZE="${BATCH_SIZE:-8}"
GRAD_ACCUM_STEPS="${GRAD_ACCUM_STEPS:-1}"
PATIENCE="${PATIENCE:-30}"
EFFECTIVE_BATCH=$(( BATCH_SIZE * GRAD_ACCUM_STEPS * NPROC_PER_NODE ))

{
  echo "=== Ascend training $(date '+%F %T') ==="
  echo "REPO_DIR=${REPO_DIR}"
  echo "RUN_DIR=${RUN_DIR}"
  echo "ASCEND_VISIBLE_DEVICES=${ASCEND_VISIBLE_DEVICES:-}"
  echo "NPROC_PER_NODE=${NPROC_PER_NODE}"
  echo "EPOCHS=${EPOCHS}"
  echo "BATCH_SIZE=${BATCH_SIZE}"
  echo "GRAD_ACCUM_STEPS=${GRAD_ACCUM_STEPS}"
  echo "EFFECTIVE_BATCH=${EFFECTIVE_BATCH}"
  echo "PATIENCE=${PATIENCE}"
  # Validate required paths here.
} | tee "${LOG_FILE}"

torchrun \
  --standalone \
  --nproc_per_node "${NPROC_PER_NODE}" \
  --log_dir "${TORCHRUN_LOG_DIR}" \
  --redirects 3 \
  --tee 3 \
  path/to/train.py \
    --device npu \
    --dist_backend hccl \
    --epochs "${EPOCHS}" \
    --batch_size "${BATCH_SIZE}" \
    --grad_accum_steps "${GRAD_ACCUM_STEPS}" \
    --patience "${PATIENCE}" \
    --output_dir "${OUT_ROOT}" \
    --run_name "${RUN_NAME}" \
  2>&1 | tee -a "${LOG_FILE}"

echo "=== artifacts ===" | tee -a "${LOG_FILE}"
find "${RUN_DIR}" -maxdepth 4 -type f -printf "%p %s bytes\n" | sort | tee -a "${LOG_FILE}"
```

Submit with the site's scheduler command or existing KTP template. The job command should be:

```bash
bash /models/code/project/run_ktp_task_ascend.sh
```

Set environment variables at submission time instead of editing the script when possible:

```bash
RUN_NAME=task_full_4npu_default
NPROC_PER_NODE=4
EPOCHS=<original_epochs>
BATCH_SIZE=<per_device_batch>
GRAD_ACCUM_STEPS=<grad_accum_to_preserve_effective_batch>
PATIENCE=<original_patience>
OUT_ROOT=/models/output/project_task
```

## Single-process evaluation script

Use for embedding extraction, zero-shot evaluation, metric recomputation, and other non-training jobs:

```bash
#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="${REPO_DIR:-/models/code/project}"
RUN_DIR="${RUN_DIR:-/models/output/project_eval/run}"
LOG_FILE="${RUN_DIR}/eval.log"

mkdir -p "${RUN_DIR}"
cd "${REPO_DIR}"

source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null || \
source /usr/local/Ascend/cann/set_env.sh 2>/dev/null || true

export PYTHONPATH="${REPO_DIR}:${PYTHONPATH:-}"

python -u path/to/evaluate.py \
  --device npu \
  --output_dir "${RUN_DIR}" \
  2>&1 | tee "${LOG_FILE}"

find "${RUN_DIR}" -maxdepth 3 -type f -printf "%p %s bytes\n" | sort | tee -a "${LOG_FILE}"
```

## Local bare-metal torchrun

When not using a scheduler:

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null || true
export ASCEND_VISIBLE_DEVICES=0,1,2,3
export PYTHONPATH="$PWD:${PYTHONPATH:-}"

torchrun --standalone --nproc_per_node 4 train.py \
  --device npu \
  --dist_backend hccl \
  --epochs <original_epochs> \
  --batch_size <mapped_per_device_batch> \
  --grad_accum_steps <mapped_grad_accum>
```

## Reporting command block

Always end with a reproducible block:

```text
Launch script: /models/code/project/run_ktp_task_ascend.sh
Command: bash /models/code/project/run_ktp_task_ascend.sh
Entrypoint: /models/code/project/path/to/train.py
Output: /models/output/project_task/run_name
Log: /models/output/project_task/run_name/train.log
Backend: torchrun + HCCL
NPU: 4
Config preserved: epochs=..., lr=..., optimizer=..., loss=..., metrics=...
Effective batch: original ... = mapped per_device * grad_accum * world_size
```
