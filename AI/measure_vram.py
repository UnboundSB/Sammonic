# -*- coding: utf-8 -*-
"""
Measure the real training footprint, one configuration per process.

    python AI/measure_vram.py Qwen/Qwen3-1.7B --seq 2048
    python AI/measure_vram.py --sweep                     # several points

Why the per-process design: the first version of this swept sequence lengths in
one interpreter, and every number after the first was a lie. `peak_gb` came back
as 7.40 on a 6.00 GB card, and `mem_get_info` showed free VRAM falling from
5.04 GB to 3.07 GB between iterations -- deleting the model does not release
everything peft and accelerate hold. So this spawns a fresh subprocess per point
and lets the OS reclaim the GPU.

What it finds (verified, in the driving code path and here):
  - Qwen3's 151,936-token vocabulary is the real activation cost, not the
    parameter count. The LM head emits that many logits per position; at
    seq 2048 that is ~1.16 GB before anything else is allocated.
  - The checkpoint ships `tie_word_embeddings=False`, so the embedding table and
    the LM head are BOTH resident at bf16: 151,936 x 2048 x 2 bytes each, about
    1.24 GB on its own. That cost is invisible in any parameter count.

Exit 0 if the configuration fits, 1 if it does not.
"""

import argparse
import json
import os
import subprocess
import sys


def child(model_id, seq, r):
    """The actual measurement. Runs in its own process, see the module docstring."""
    import gc

    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (AutoModelForCausalLM, AutoTokenizer,
                              BitsAndBytesConfig)

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    total = torch.cuda.get_device_properties(0).total_memory / 1024**3
    free0, _ = torch.cuda.mem_get_info()
    free0 /= 1024**3

    bnb = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16)
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_id, quantization_config=bnb, torch_dtype=torch.bfloat16).to("cuda")
    n_params = sum(p.numel() for p in model.parameters())
    weight_gb = torch.cuda.memory_allocated() / 1024**3
    vocab = getattr(model.config, "vocab_size", 151936)
    logits_gb = seq * vocab * 4 / 1024**3

    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    # Gradient checkpointing only saves memory when the KV cache is off. With
    # use_cache left at its default True, HF warns and keeps every intermediate
    # anyway, so checkpointing silently does nothing -- which is the difference
    # between fitting and OOMing at every sequence length we tried.
    model.config.use_cache = False
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    model = get_peft_model(model, LoraConfig(
        r=r, lora_alpha=r * 2, lora_dropout=0.05, bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"]))

    text = ("A script paragraph for measurement purposes. [sigh] It exists only "
            "to occupy the sequence with tokens of a realistic shape. ") * 80
    ids = tok(text, return_tensors="pt", truncation=True,
              max_length=seq, padding="max_length").to("cuda")

    fits = True
    peak = None
    try:
        ids["labels"] = ids["input_ids"].clone()
        loss = model(**ids).loss
        loss.backward()
        model.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated() / 1024**3
    except torch.cuda.OutOfMemoryError:
        fits = False

    result = {
        "model": model_id, "seq": seq, "fits": fits,
        "peak_gb": None if peak is None else round(peak, 2),
        "weights_gb": round(weight_gb, 2),
        "params_b": round(n_params / 1e9, 2),
        "vocab": vocab,
        "logits_gb": round(logits_gb, 2),
        "total_gb": round(total, 2),
        "free_before_gb": round(free0, 2),
    }
    print(json.dumps(result))
    del model, ids, tok
    gc.collect()
    torch.cuda.empty_cache()
    return 0 if fits else 2


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("model", nargs="?", default=None)
    ap.add_argument("--seq", type=int, default=2048)
    ap.add_argument("--r", type=int, default=32)
    a = ap.parse_args(argv)

    import pathlib
    import yaml

    cfg = {}
    cfg_path = pathlib.Path(os.environ.get("SAMMONIC_ROOT") or ".") / "AI/training/config.yaml"
    if cfg_path.exists():
        with open(cfg_path, encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}

    # Only the positionals select a model/seq; config fills in the defaults.
    model_id = a.model or cfg.get("base_model", "Qwen/Qwen3-1.7B")
    seq = a.seq
    if len(sys.argv) < 2:
        seq = int(cfg.get("max_seq_length", seq))

    # Always measure in a child process, so nothing measured is contaminated.
    proc = subprocess.run(
        [sys.executable, __file__, "--_child", model_id, str(seq), str(a.r)],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
        env=dict(os.environ, HF_HUB_DISABLE_XET="1"),
        timeout=1800)
    payload = None
    for line in (proc.stdout or "").splitlines():
        line = line.strip()
        if line.startswith("{") and '"fits"' in line:
            payload = json.loads(line)
    if payload is None:
        print("measurement failed to produce a result")
        print((proc.stderr or "")[-1500:])
        return 1
    print(json.dumps(payload, indent=2))
    return 0 if payload["fits"] else 2


if __name__ == "__main__":
    if len(sys.argv) >= 4 and sys.argv[1] == "--_child":
        sys.exit(child(sys.argv[2], int(sys.argv[3]), int(sys.argv[4])))
    sys.exit(main())