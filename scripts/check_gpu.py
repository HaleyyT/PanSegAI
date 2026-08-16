"""Validate that PyTorch can execute a basic CUDA workload."""

from __future__ import annotations

import sys

import torch


def main() -> int:
    print(f"PyTorch version: {torch.__version__}")
    print(f"PyTorch CUDA build: {torch.version.cuda}")
    print(f"CUDA available: {torch.cuda.is_available()}")

    if not torch.cuda.is_available():
        print("FAIL: PyTorch cannot access CUDA.", file=sys.stderr)
        return 1

    device = torch.device("cuda:0")
    properties = torch.cuda.get_device_properties(device)
    print(f"GPU count: {torch.cuda.device_count()}")
    print(f"GPU name: {torch.cuda.get_device_name(device)}")
    print(f"Compute capability: {torch.cuda.get_device_capability(device)}")
    print(f"Total VRAM: {properties.total_memory / 1024**3:.2f} GiB")
    x = torch.randn((1024, 1024), device=device)
    y = x @ x
    torch.cuda.synchronize(device)
    print(f"Tensor device: {y.device}")
    print(f"Tensor shape: {tuple(y.shape)}")
    print("GPU tensor operation: PASS")
    print(f"Allocated VRAM: {torch.cuda.memory_allocated(device) / 1024**2:.1f} MiB")
    print(f"Reserved VRAM: {torch.cuda.memory_reserved(device) / 1024**2:.1f} MiB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
