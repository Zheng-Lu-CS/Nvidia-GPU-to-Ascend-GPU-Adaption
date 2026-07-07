---
name: ascend-training-port
description: Convert CUDA/NVIDIA GPU PyTorch training, evaluation, and launch workflows to stable Huawei Ascend NPU/CANN/torch_npu/HCCL scripts without changing algorithm logic, model architecture, optimizer, loss, metrics, dataset splits, epochs, learning rates, or model hyperparameters. Use when adapting bash, torchrun, KTP, DDP, CUDA, NCCL, or evaluation scripts for Ascend 910/910B/910C and when the user needs exact training startup commands and result paths.
---

# Ascend Training Port

## Contract

Preserve the experiment. Only change hardware plumbing, runtime compatibility, and launch packaging.

Do not change:

- Model architecture, heads, hidden sizes, dropout, patch definitions, pooling, losses, optimizers, schedulers, metrics, data splits, folds, seeds, checkpoints, or preprocessing semantics.
- Configured epochs, patience, eval interval, learning rate, weight decay, batch semantics, or gradient accumulation intent.
- Evaluation definitions or result aggregation.

Allowed compatibility changes:

- Replace CUDA/NCCL device/runtime calls with backend-neutral or NPU/HCCL equivalents.
- Add small compatibility helpers such as device resolution, `torch_npu` import guards, HCCL-safe reductions, and checkpoint `map_location` handling.
- Lower per-device batch only when needed for memory, while preserving effective global batch with gradient accumulation and documenting the equality.
- Add new Ascend launch scripts. Prefer not to overwrite original NVIDIA scripts.

## Workflow

1. Inventory the source workflow.
   Run `scripts/scan_cuda_patterns.py <repo-or-files>` and inspect training entrypoints, launch scripts, config files, output paths, and metric writers.

2. Write an invariant table before editing.
   Record epochs, batch size, grad accumulation, learning rate, scheduler, patience, folds, eval interval, seed, data paths, checkpoint paths, and metrics. These must be preserved or explicitly mapped to an equivalent effective value.

3. Port device/runtime code.
   Read `references/porting-checklist.md` for the detailed patterns. Add compatibility code instead of changing model logic.

4. Create Ascend launch scripts.
   Read `references/startup-templates.md`. Use a new script name such as `run_ktp_<task>_ascend.sh` or `run_ascend_<task>.sh`. Print all resolved paths and invariants at the top of the log.

5. Validate progressively.
   First run import/data/checkpoint checks, then a short smoke run if possible, then the real default-epoch run. Record log path, output directory, checkpoints, summaries, and exact command.

6. Report reproducibly.
   Always provide the exact startup command, source entrypoint, launch script path, output directory, result files, metrics, and any compatibility edits. State whether any effective-batch preservation was used.

## Required Result Format

When finishing a port, include:

- **Code changed**: files edited or added, with a one-line reason for each.
- **Invariant preservation**: epochs, learning rate, optimizer/loss/metrics, effective batch, seed, folds, patience.
- **Startup command**: exact `bash ...` or `torchrun ...` command and required environment variables.
- **Runtime target**: Ascend device count, backend (`hccl`), image/queue if using a scheduler.
- **Outputs**: log file, metrics summary, checkpoint, predictions/embeddings, plots/tables.
- **Validation**: smoke/default run status and final metrics if available.

## Failure Policy

If the original experiment cannot run as-is on Ascend:

- Prefer compatibility fixes over algorithm changes.
- If an op falls back to CPU but training is stable, document the warning and continue.
- If HCCL rejects a dtype such as `float64` in metric reductions, reduce with an HCCL-supported dtype without changing the metric definition.
- If memory fails, preserve effective global batch with `batch_size * grad_accum_steps * world_size`; document the original and mapped values.
- If a true algorithm/model hyperparameter change seems necessary, stop and report the blocker instead of making the change silently.

## Useful Resources

- `references/porting-checklist.md`: detailed CUDA-to-Ascend compatibility checklist.
- `references/startup-templates.md`: launch script and `torchrun` templates.
- `scripts/scan_cuda_patterns.py`: scanner for CUDA/NCCL/device assumptions in code and scripts.
