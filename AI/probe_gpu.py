# -*- coding: utf-8 -*-
"""
What is this card's real memory ceiling?

    python AI/probe_gpu.py

Two disagreements made this necessary. torch.cuda.max_memory_allocated()
reported 11.89 GB on a card nvidia-smi calls 6.00 GB, while other runs died
claiming "0 bytes free" and "12.63 GiB allocated". Both cannot be true, and
every VRAM verdict depends on which one is. So this allocates in increasing
chunks until it actually breaks, printing torch's view and the driver's view at
every step.
"""

import subprocess
import sys

import torch


def smi():
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used,memory.total",
         "--format=csv,noheader,nounits"],
        capture_output=True, text=True).stdout.strip()
    return out.replace("\n", " | ")


def main():
    print(f"torch {torch.__version__}, cuda {torch.version.cuda}")
    free, total = torch.cuda.mem_get_info()
    print(f"torch mem_get_info : free {free/1024**3:.2f} GB, total {total/1024**3:.2f} GB")
    print(f"nvidia-smi         : {smi()}")
    print(f"device props       : {torch.cuda.get_device_properties(0)}")
    print()

    chunks = []
    step = 512  # MB
    try:
        while True:
            chunks.append(torch.empty(step * 1024 * 1024, dtype=torch.uint8,
                                      device="cuda"))
            total_mb = sum(c.numel() for c in chunks) / 1024**2
    except torch.cuda.OutOfMemoryError:
        pass
    finally:
        used = sum(c.numel() for c in chunks) / 1024**3
        allocated = torch.cuda.memory_allocated() / 1024**3
        free_now, total_now = torch.cuda.mem_get_info()
        print(f"allocated before OOM : {used:.2f} GB "
              f"({sum(c.numel() for c in chunks)/1024**2:.0f} MB)")
        print(f"torch 'allocated'    : {allocated:.2f} GB")
        print(f"torch free now       : {free_now/1024**3:.2f} GB of {total_now/1024**3:.2f} GB")
        print(f"nvidia-smi now       : {smi()}")
        print()
        print(f"=> the card really holds about {used:.2f} GB, not "
              f"{total_now/1024**3:.2f} GB, if these agree with nvidia-smi.")
        for c in chunks:
            del c
        torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    sys.exit(main())