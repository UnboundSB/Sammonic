# -*- coding: utf-8 -*-
"""
Front end for the GGUF export pipeline.

    python AI/export/export_gguf.py merge    --base <hf> --adapter <lora> [--out <dir>]
    python AI/export/export_gguf.py convert  --model <hf> --out <file.gguf>
    python AI/export/export_gguf.py quantize --in <f16.gguf> --out <q4.gguf>
    python AI/export/export_gguf.py export   --model <hf> [--qtype Q4_K_M] [--out <file.gguf>]
    python AI/export/export_gguf.py verify   --in <file.gguf>

`export` is the one command most people want: it converts a checkpoint to
F16 GGUF and then quantizes it, in one go, into a predictable output path.

WHY `export` IS TWO STEPS UNDERNEATH
-------------------------------------
Quantization is done by llama.cpp's `llama-quantize.exe`, not by the
Python `gguf` package. That is not a preference: Q4_K_M is a MIXED recipe
(Q4_K for most tensors, Q6_K for a few sensitive ones), and the Python
package's `gguf.quants` only knows single-type quantizers. The binary is
the only thing that can produce the mixed recipe.

The F16 intermediate is kept by default, because:
  - re-quantizing from F16 is exact and reproducible, whereas
    re-quantizing from Q4_K_M compounds the loss;
  - you can compare the F16 file against the PyTorch model directly when
    something looks wrong.

PREDICTABLE OUTPUT PATHS
------------------------
    G (llama)       AI/model/gguf/<name>-<qtype>.gguf
    D (modern-bert) AI/discriminator/gguf/<name>-<qtype>.gguf

Override with --out, or set SAMMONIC_MODEL_DIR to relocate the models.
"""

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(os.environ.get("SAMMONIC_ROOT") or
            str(Path(__file__).resolve().parent.parent.parent))
sys.path.insert(0, str(ROOT))

from AI.export.gguf_export import (  # noqa: E402
    ExportError,
    cmd_convert,
    cmd_merge,
    cmd_quantize,
    cmd_verify,
    emit_result,
    note,
)

MODEL_DIR = Path(os.environ.get("SAMMONIC_MODEL_DIR") or r"D:\sammonic-models")


def _default_out(model_dir, qtype, arch):
    """Where an exported model lands when --out is not given."""
    stem = Path(model_dir).name
    if arch == "modern-bert":
        folder = ROOT / "AI" / "discriminator" / "gguf"
    else:
        folder = ROOT / "AI" / "model" / "gguf"
    return folder / f"{stem}-{qtype}.gguf"


def cmd_export(args):
    """Convert to F16 GGUF, then quantize."""
    model_dir = Path(args.model)
    if not model_dir.exists():
        raise ExportError(f"model dir not found: {model_dir}")

    arch = args.arch
    if arch == "auto":
        import json
        cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        mt = cfg.get("model_type", "")
        arch = "modern-bert" if mt == "modernbert" else "llama"

    out_file = Path(args.out) if args.out else _default_out(
        model_dir, args.qtype, arch)
    f16_file = out_file.with_name(out_file.stem + "-f16.gguf")

    note(f"export {model_dir.name} -> {out_file}")
    note(f"  arch={arch} qtype={args.qtype}")

    if args.dry_run:
        note(f"  would convert -> {f16_file}")
        note(f"  would quantize {f16_file} -> {out_file}")
        return {"model": str(model_dir), "out": str(out_file),
                "f16": str(f16_file), "arch": arch, "qtype": args.qtype,
                "dry_run": True}

    if args.skip_convert and not f16_file.exists():
        raise ExportError(
            f"--skip-convert was given but {f16_file} does not exist")

    if not args.skip_convert:
        convert_args = argparse.Namespace(
            model=str(model_dir), out=str(f16_file), arch=arch,
            outtype="f16", dry_run=False)
        cmd_convert(convert_args)

    quant_args = argparse.Namespace(
        infile=str(f16_file), out=str(out_file), qtype=args.qtype,
        dry_run=False)
    cmd_quantize(quant_args)

    result = {"model": str(model_dir), "out": str(out_file),
              "f16": str(f16_file), "arch": arch, "qtype": args.qtype,
              "size_mb": round(out_file.stat().st_size / 1e6, 1)}
    emit_result(result)
    return result


def main(argv=None):
    try:
        from AI.console import safe_console
        safe_console()
    except Exception:
        pass

    ap = argparse.ArgumentParser(
        description="HF checkpoint -> quantized GGUF, for G and D.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("merge", help="merge a LoRA adapter into its base")
    p.add_argument("--base", required=True)
    p.add_argument("--adapter", required=True)
    p.add_argument("--out", default=None)
    p.add_argument("--dtype", default="float32",
                   choices=["float32", "float16", "bfloat16"])
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(func=cmd_merge)

    p = sub.add_parser("convert", help="HF checkpoint -> F16 GGUF")
    p.add_argument("--model", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--arch", default="auto",
                   choices=["auto", "llama", "modern-bert"])
    p.add_argument("--outtype", default="f16")
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(func=cmd_convert)

    p = sub.add_parser("quantize", help="GGUF -> quantized GGUF")
    p.add_argument("--in", dest="infile", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--qtype", default="Q4_K_M")
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(func=cmd_quantize)

    p = sub.add_parser("export", help="convert + quantize in one step")
    p.add_argument("--model", required=True)
    p.add_argument("--out", default=None)
    p.add_argument("--arch", default="auto",
                   choices=["auto", "llama", "modern-bert"])
    p.add_argument("--qtype", default="Q4_K_M")
    p.add_argument("--skip-convert", action="store_true",
                   help="reuse an existing -f16.gguf instead of reconverting")
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(func=cmd_export)

    p = sub.add_parser("verify", help="read a GGUF and report its structure")
    p.add_argument("--in", dest="infile", required=True)
    p.add_argument("--expect-arch", default=None,
                   choices=["llama", "modern-bert"])
    p.set_defaults(func=cmd_verify)

    args = ap.parse_args(argv)
    try:
        args.func(args)
    except ExportError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
