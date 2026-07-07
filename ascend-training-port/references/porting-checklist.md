# Ascend Porting Checklist

Use this checklist after scanning the repo. Keep edits scoped to runtime compatibility.

## 1. Preserve experiment invariants

Before edits, capture:

- Training entrypoint and launch command.
- Dataset paths, label columns, split logic, folds, and seeds.
- Checkpoint and hyperparameter files.
- Epochs, patience, eval interval, learning rate, weight decay, optimizer, scheduler, loss, batch size, grad accumulation, and world size.
- Metrics and artifact writers.

Treat these as locked. If a hardware constraint forces a mapping, preserve the effective value and document it.

## 2. Device abstraction

Replace hard-coded CUDA assumptions with a small helper or local conditional logic:

- `torch.device("cuda")` -> resolve `npu`, `cuda`, or `cpu`.
- `.cuda()` -> `.to(device)`.
- `torch.cuda.is_available()` -> backend-aware availability.
- `torch.cuda.set_device(local_rank)` -> `torch.npu.set_device(local_rank)` for NPU, CUDA equivalent for CUDA.
- `CUDA_VISIBLE_DEVICES` -> `ASCEND_VISIBLE_DEVICES` in Ascend launch scripts.

Import `torch_npu` only when using NPU, or guard the import so CPU/CUDA import paths still work.

## 3. Distributed training

Map distributed backend by accelerator:

- CUDA: `nccl`
- Ascend NPU: `hccl`
- CPU fallback: `gloo`

Use standard `torchrun` environment variables:

- `LOCAL_RANK`
- `RANK`
- `WORLD_SIZE`

Wrap models with DDP using the resolved device. For NPU, set the NPU device before model construction and before creating tensors on device.

HCCL notes:

- Avoid `float64` tensors in `dist.all_reduce`; HCCL may reject `at::kDouble`. Use `float32` for transport and convert back to Python floats for metrics.
- Keep barriers and reductions on a valid current NPU device.

## 4. Data loading and memory

For NPU:

- Do not assume CUDA pinned memory improves transfer. Set `pin_memory` conditionally.
- Keep `num_workers`, `prefetch_factor`, and `persistent_workers` conservative for the first stable run.
- If OOM occurs, reduce per-device batch and increase gradient accumulation to preserve the original effective batch:

```text
effective_batch = per_device_batch * grad_accum_steps * world_size
```

Do not change learning rate, epochs, optimizer, dropout, or model dimensions to fix memory unless the user explicitly authorizes an algorithmic change.

## 5. Checkpoint and serialization

Use backend-safe load paths:

- `torch.load(path, map_location=device)` when supported.
- `torch.load(path, map_location="cpu")` followed by `model.to(device)` if the checkpoint loader has backend constraints.

Do not edit checkpoint contents, checkpoint selection, strictness, or architecture matching logic unless the change is purely key-prefix compatibility and is documented.

## 6. AMP and dtype

Do not introduce mixed precision if the original experiment did not use it.

If the original uses CUDA AMP:

- Convert AMP/autocast code to backend-aware usage.
- Keep the same intended precision policy.
- If Ascend AMP is unstable, disable only with explicit documentation that this is a runtime compatibility change, not a hyperparameter improvement.

## 7. Unsupported ops

Common warnings such as CPU fallback for `ArgSort` or `scatter_reduce` may be acceptable if training is stable. Do not rewrite the algorithm to avoid them unless the op crashes or makes runtime impossible.

When an op fails:

1. Find the smallest compatibility wrapper.
2. Prefer dtype/device adaptation.
3. Keep the mathematical operation identical.
4. Add a concise comment only when the reason is non-obvious.

## 8. Launch script requirements

Every Ascend launch script should:

- `set -euo pipefail`
- Source CANN/Ascend environment if available.
- Set `PYTHONPATH` for local dependencies.
- Resolve and print all important paths.
- Validate required files/directories before training.
- Print epochs, batch, grad accumulation, world size, patience, eval interval, and effective batch.
- Write logs to a run directory under an output root.
- Use `torchrun --standalone --nproc_per_node "$NPROC_PER_NODE"` for multi-NPU DDP.
- Append artifacts listing at the end.

## 9. Validation sequence

Use this order:

1. Import check: `python - <<'PY'` import torch, torch_npu, model modules.
2. Data/checkpoint existence check.
3. One tiny smoke run if the code supports it without changing the real config.
4. Full configured run with default epochs and patience.
5. Parse and summarize result artifacts.

If the full run is interrupted, report partial metrics as partial; do not present them as final.
