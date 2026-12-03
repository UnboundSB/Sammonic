"""Download the models this project needs onto D:.

C: only has ~6 GB free and the HF cache already lives there, so the big
weights go to D: instead. D: has 43 GB free.

    python AI/export/fetch_models.py --generator
    python AI/export/fetch_models.py --discriminator
    python AI/export/fetch_models.py --all --dry-run

THE IGNORE LIST IS NOT COSMETIC
-------------------------------
A snapshot download of `answerdotai/ModernBERT-large` pulls EIGHT ONNX
exports (4,474 MB) and a duplicate `pytorch_model.bin` (1,510 MB) that
this pipeline never opens -- it loads the model with transformers and
serves it through llama.cpp. On a drive with 3.7 GB free, that is not a
detail; it is the emergency. IGNORE_PATTERNS below keeps the
discriminator at 1,512 MB instead of 6,004 MB.

Set SAMMONIC_MODEL_DIR to put the models somewhere else.
Set HF_HOME to move the DOWNLOAD CACHE off C: -- the cache is a
duplicate of the model directory and is the first thing to purge when
disk runs short.
"""

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(os.environ.get("SAMMONIC_ROOT") or
            str(Path(__file__).resolve().parent.parent.parent))
sys.path.insert(0, str(ROOT))

# D: because C: is nearly full. Override with SAMMONIC_MODEL_DIR.
MODEL_DIR = Path(os.environ.get("SAMMONIC_MODEL_DIR") or r"D:\sammonic-models")


def emit_progress(payload):
    print("@@PROGRESS " + json.dumps(payload), flush=True)


def emit_result(payload):
    print("@@RESULT " + json.dumps(payload), flush=True)


def note(message):
    print(f"[fetch] {message}", flush=True)


# What we need, and why.
TARGETS = {
    "generator": {
        "repo": "huihui-ai/Llama-3.2-3B-Instruct-abliterated",
        # 7.21 GB of safetensors. This is G.
        "why": "G, the generator. Abliterated so it does not refuse on this corpus.",
    },
    "discriminator": {
        "repo": "answerdotai/ModernBERT-large",
        # 1.58 GB. This is D's base.
        "why": "D, the discriminator. 395M, bidirectional, 8192 ctx.",
    },
    "discriminator_fallback": {
        "repo": "rasbt/ai-text-detector-modernbert",
        # 299 MB. D's fallback -- cheaper to train, has a working binary head.
        "why": "D's fallback. 149M, trains at 1.59 GB instead of 4.04 GB.",
    },
}

# WHAT NOT TO DOWNLOAD. This is not tidiness; it is the difference
# between a 1.5 GB download and a 6 GB one.
#
#   answerdotai/ModernBERT-large ships EIGHT ONNX exports:
#       model.onnx (1.51 GB), model_fp16.onnx (755 MB),
#       model_q4.onnx, model_bnb4.onnx, model_int8.onnx,
#       model_q4f16.onnx, model_quantized.onnx, model_uint8.onnx
#   -- 4,474 MB in total, for a pipeline that loads the model with
#   transformers and serves it through llama.cpp. Not one of them is
#   ever opened. They cost 4.5 GB of a drive that had 3.7 GB free.
#
#   The repo also ships BOTH model.safetensors and pytorch_model.bin,
#   byte-for-byte the same weights. transformers prefers the
#   safetensors; the .bin is 1.5 GB of nothing.
#
#   MEASURED, after the fix: the discriminator is 1,512 MB instead of
#   6,004 MB.
IGNORE_PATTERNS = [
    "*.gguf",
    "*.md",
    ".gitattributes",
    "*.pth",
    # ONNX and every other runtime export. We use transformers and
    # llama.cpp; ONNX is not in the pipeline.
    "onnx/*",
    "*.onnx",
    "openvino/*",
    "tf_model*",
    "flax_model*",
    # The duplicate PyTorch pickle. safetensors is the one we load.
    "pytorch_model.bin",
    # Documentation and figures.
    "figures/*",
    "*.svg",
    "*.png",
    "*.jpg",
]


def fetch(repo, dest, dry_run=False):
    """Download a repo into dest/<repo-with-dashes>/ via huggingface_hub."""
    from huggingface_hub import snapshot_download

    target = dest / repo.replace("/", "--")
    if dry_run:
        note(f"would download {repo} -> {target}")
        note(f"  ignoring: {', '.join(IGNORE_PATTERNS)}")
        return target

    target.parent.mkdir(parents=True, exist_ok=True)
    note(f"downloading {repo} -> {target}")
    path = snapshot_download(
        repo_id=repo,
        local_dir=str(target),
        ignore_patterns=list(IGNORE_PATTERNS),
    )
    note(f"done: {path}")
    return Path(path)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--generator", action="store_true", help="fetch G")
    ap.add_argument("--discriminator", action="store_true", help="fetch D + fallback")
    ap.add_argument("--all", action="store_true", help="fetch everything")
    ap.add_argument("--dry-run", action="store_true",
                    help="print what would be downloaded and where")
    args = ap.parse_args(argv)

    wanted = []
    if args.all or args.generator:
        wanted.append("generator")
    if args.all or args.discriminator:
        wanted += ["discriminator", "discriminator_fallback"]
    if not wanted:
        ap.error("choose --generator, --discriminator, or --all")

    print("== DRY RUN ==" if args.dry_run else "== FETCH ==")
    note(f"model dir: {MODEL_DIR}")
    free = shutil.disk_usage(MODEL_DIR.parent if MODEL_DIR.exists() else
                             MODEL_DIR.anchor).free / 1e9
    note(f"free space on {MODEL_DIR.drive or MODEL_DIR.anchor}: {free:.1f} GB")

    for key in wanted:
        spec = TARGETS[key]
        note(f"{key}: {spec['repo']} -- {spec['why']}")
        fetch(spec["repo"], MODEL_DIR, args.dry_run)

    emit_result({"model_dir": str(MODEL_DIR), "fetched": wanted})
    return 0


if __name__ == "__main__":
    sys.exit(main())
