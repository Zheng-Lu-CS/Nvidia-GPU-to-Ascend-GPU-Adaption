#!/usr/bin/env python3
"""Scan training repos for CUDA/NVIDIA assumptions before Ascend porting."""

from __future__ import annotations

import argparse
import re
from pathlib import Path


DEFAULT_EXTENSIONS = {
    ".py",
    ".sh",
    ".bash",
    ".zsh",
    ".yaml",
    ".yml",
    ".json",
    ".toml",
    ".cfg",
    ".ini",
    ".txt",
    ".md",
}

PATTERNS = [
    ("cuda-runtime", re.compile(r"\b(torch\.cuda|CUDA_VISIBLE_DEVICES|cuda:|\.cuda\(|device\(['\"]cuda)", re.I)),
    ("nccl-backend", re.compile(r"\bnccl\b|NCCL_", re.I)),
    ("nvidia-tooling", re.compile(r"\bnvidia-smi\b|\bNVCC\b|\bcuDNN\b|torch\.backends\.cudnn", re.I)),
    ("distributed", re.compile(r"\btorchrun\b|DistributedDataParallel|init_process_group|all_reduce|LOCAL_RANK|WORLD_SIZE")),
    ("amp-dtype", re.compile(r"\bautocast\b|GradScaler|amp\.|fp16|bf16|float16|float64|double\(\)", re.I)),
    ("dataloader-memory", re.compile(r"pin_memory|prefetch_factor|persistent_workers|num_workers")),
    ("checkpoint-load", re.compile(r"torch\.load|map_location|load_state_dict")),
    ("accelerator-framework", re.compile(r"\bdeepspeed\b|\baccelerate\b|\btriton\b|\bxformers\b", re.I)),
    ("batch-hparams", re.compile(r"batch_size|grad_accum|accumulation_steps|epochs|patience|learning_rate|lr", re.I)),
]


def iter_files(paths: list[Path], extensions: set[str], max_bytes: int):
    for path in paths:
        if path.is_file():
            candidates = [path]
        elif path.is_dir():
            candidates = [p for p in path.rglob("*") if p.is_file()]
        else:
            continue
        for file_path in candidates:
            if file_path.suffix.lower() not in extensions:
                continue
            try:
                if file_path.stat().st_size > max_bytes:
                    continue
            except OSError:
                continue
            yield file_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path, help="Files or directories to scan.")
    parser.add_argument(
        "--extensions",
        default=",".join(sorted(DEFAULT_EXTENSIONS)),
        help="Comma-separated extensions to scan.",
    )
    parser.add_argument("--max-bytes", type=int, default=2_000_000, help="Skip larger files.")
    parser.add_argument("--context", type=int, default=0, help="Reserved for future use.")
    args = parser.parse_args()

    extensions = {ext if ext.startswith(".") else f".{ext}" for ext in args.extensions.split(",") if ext}
    hits = 0
    for file_path in iter_files(args.paths, extensions, args.max_bytes):
        try:
            lines = file_path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        for lineno, line in enumerate(lines, start=1):
            labels = [label for label, pattern in PATTERNS if pattern.search(line)]
            if not labels:
                continue
            hits += 1
            clean = line.strip()
            if len(clean) > 220:
                clean = clean[:217] + "..."
            print(f"{file_path}:{lineno}: {','.join(labels)}: {clean}")

    print(f"\nscan_complete: {hits} matching lines")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
