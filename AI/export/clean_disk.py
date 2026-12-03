"""Free disk space: report what is using it, then clear the caches.

    python AI/export/clean_disk.py            # report only, change nothing
    python AI/export/clean_disk.py --purge    # delete the caches

WHAT COUNTS AS A CACHE
----------------------
Anything that can be regenerated from something we still have:

    - the pip cache                      (pip download cache)
    - the Hugging Face download cache    (a duplicate of the model dir)
    - the llama.cpp reference GGUFs      (re-creatable in ~5 min from the
                                          HF checkpoints, and the
                                          differential verification they
                                          were the input to is already
                                          recorded in AI/MODELS.md)
    - the F16 GGUF intermediates          (re-creatable in ~5 min; the
                                          QUANTIZED files are kept)
    - ONNX / duplicate-weight exports    (never opened by this pipeline)

WHAT IS NEVER TOUCHED
---------------------
    - the HF model directories themselves
    - the QUANTIZED GGUFs (the served models)
    - the dataset (it is the corpus, and it is expensive to rebuild)
    - anything outside the model directory and the named cache paths

The rule is simple: a cache is deleted only if regenerating it needs
less disk than it occupies. That is why the F16 intermediate goes but
the Q4_K_M file stays -- the intermediate is 7.2 GB and the quantized
output is 2.2 GB, so re-quantizing needs room for the output anyway.
"""

import argparse
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(os.environ.get("SAMMONIC_ROOT") or
            str(Path(__file__).resolve().parent.parent.parent))
sys.path.insert(0, str(ROOT))

MODEL_DIR = Path(os.environ.get("SAMMONIC_MODEL_DIR") or r"D:\sammonic-models")
# Where the GGUF working files live. Override with SAMMONIC_GGUF_WORK.
GGUF_WORK = Path(os.environ.get("SAMMONIC_GGUF_WORK") or r"D:\gguf_test")

# The F16 intermediates and llama.cpp's reference conversions. The
# QUANTIZED files are the ones that get served, so they are not listed.
REGENERABLE_GGUFS = [
    "llama32_ref.gguf",   # llama.cpp's own conversion of G
    "ours_g.gguf",        # our F16 intermediate
    "rasbt_ref.gguf",     # llama.cpp's own conversion of D
    "ours_d.gguf",        # our F16 intermediate for D
    "roundtrip.gguf",     # a converter round-trip artifact
]

# Directories inside the model tree that this pipeline never opens.
DEAD_MODEL_SUBDIRS = [
    "onnx",
    "openvino",
    "tf_model",
    "flax_model",
]

# Files inside the model tree that duplicate a file we already have.
DEAD_MODEL_FILES = [
    "pytorch_model.bin",   # identical to model.safetensors
]


def dir_size(path: Path) -> int:
    if not path.exists():
        return 0
    if path.is_file():
        return path.stat().st_size
    total = 0
    for root, _dirs, files in os.walk(path):
        for f in files:
            try:
                total += (Path(root) / f).stat().st_size
            except OSError:
                pass
    return total


def mb(n: int) -> str:
    return f"{n / (1024 * 1024):,.1f} MB"


def report():
    """Print what is on disk and what could go."""
    lines = []

    for drive in ("C:", "D:"):
        p = Path(drive)
        if not p.exists():
            continue
        usage = shutil.disk_usage(p)
        lines.append(("disk", drive,
                      f"free {usage.free / 1e9:.1f} GB of {usage.total / 1e9:.1f} GB"))

    # --- the pip cache ---------------------------------------------------
    pip_cache = Path(os.environ.get("LOCALAPPDATA", "")) / "pip" / "Cache"
    if pip_cache.exists():
        lines.append(("cache", str(pip_cache), mb(dir_size(pip_cache))))

    # --- the HF download cache ------------------------------------------
    for var in ("HF_HUB_CACHE", "HF_HOME"):
        v = os.environ.get(var)
        if v:
            h = Path(v)
            if h.exists():
                lines.append(("cache", str(h), mb(dir_size(h))))
    default_hf = Path(os.environ.get("USERPROFILE", "")) / ".cache" / "huggingface"
    if default_hf.exists():
        lines.append(("cache", str(default_hf), mb(dir_size(default_hf))))

    # --- the GGUF working directory -------------------------------------
    if GGUF_WORK.exists():
        for name in REGENERABLE_GGUFS:
            f = GGUF_WORK / name
            if f.exists():
                lines.append(("gguf", str(f), mb(f.stat().st_size)))

    # --- dead weight inside the model tree ------------------------------
    if MODEL_DIR.exists():
        for d in DEAD_MODEL_SUBDIRS:
            sub = MODEL_DIR / d
            if sub.exists():
                lines.append(("model", str(sub), mb(dir_size(sub))))
        for repo in MODEL_DIR.iterdir():
            if not repo.is_dir():
                continue
            for name in DEAD_MODEL_FILES:
                f = repo / name
                if f.exists():
                    lines.append(("model", str(f), mb(f.stat().st_size)))

    for kind, what, size in lines:
        print(f"{kind:>6}  {size:>14}  {what}")
    return lines


def purge():
    """Delete the caches. Returns the bytes freed."""
    freed = 0

    pip_cache = Path(os.environ.get("LOCALAPPDATA", "")) / "pip" / "Cache"
    if pip_cache.exists():
        size = dir_size(pip_cache)
        shutil.rmtree(pip_cache, ignore_errors=True)
        print(f"removed {pip_cache}  ({mb(size)})")
        freed += size

    for var in ("HF_HUB_CACHE", "HF_HOME"):
        v = os.environ.get(var)
        if v and Path(v).exists():
            p = Path(v)
            size = dir_size(p)
            shutil.rmtree(p, ignore_errors=True)
            print(f"removed {p}  ({mb(size)})")
            freed += size

    default_hf = Path(os.environ.get("USERPROFILE", "")) / ".cache" / "huggingface"
    if default_hf.exists():
        size = dir_size(default_hf)
        shutil.rmtree(default_hf, ignore_errors=True)
        print(f"removed {default_hf}  ({mb(size)})")
        freed += size

    for name in REGENERABLE_GGUFS:
        f = GGUF_WORK / name
        if f.exists():
            size = f.stat().st_size
            f.unlink()
            print(f"removed {f}  ({mb(size)})")
            freed += size

    if MODEL_DIR.exists():
        for d in DEAD_MODEL_SUBDIRS:
            sub = MODEL_DIR / d
            if sub.exists():
                size = dir_size(sub)
                shutil.rmtree(sub, ignore_errors=True)
                print(f"removed {sub}  ({mb(size)})")
                freed += size
        for repo in MODEL_DIR.iterdir():
            if not repo.is_dir():
                continue
            for name in DEAD_MODEL_FILES:
                f = repo / name
                if f.exists():
                    size = f.stat().st_size
                    f.unlink()
                    print(f"removed {f}  ({mb(size)})")
                    freed += size

    print(f"\ntotal freed: {freed / (1024 * 1024):,.1f} MB")
    return freed


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--purge", action="store_true",
                    help="actually delete the caches (default: report only)")
    args = ap.parse_args(argv)

    print("== DISK REPORT ==")
    report()
    print()

    if not args.purge:
        print("nothing was deleted. re-run with --purge to clear the caches.")
        return 0

    print("== PURGING ==")
    purge()
    print()
    print("== DISK AFTER ==")
    report()
    return 0


if __name__ == "__main__":
    sys.exit(main())
