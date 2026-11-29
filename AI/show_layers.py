# -*- coding: utf-8 -*-
"""
Show a model's real layer structure without downloading its weights.

    python AI/show_layers.py                                    # config default
    python AI/show_layers.py OehmJoa/Llama-3.2-3B-Instruct-abliterated
    python AI/show_layers.py --tree                             # every module

Instantiating the architecture from the config on the meta device costs a few
seconds and no bytes, but gives the exact shapes, so this is what to read before
deciding anything about layer surgery: which layers exist, what each contains,
and what they cost.
"""

import argparse
import os
import sys
from pathlib import Path


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("model", nargs="?", default=None)
    ap.add_argument("--tree", action="store_true",
                    help="print every named submodule, not just the decoder stack")
    ap.add_argument("--limit", type=int, default=0,
                    help="only show the first N decoder layers (0 = all)")
    a = ap.parse_args(argv)

    import torch
    import yaml
    from transformers import AutoConfig

    model_id = a.model
    if model_id is None:
        cfg_path = Path(os.environ.get("SAMMONIC_ROOT") or ".") / "AI/training/config.yaml"
        with open(cfg_path, encoding="utf-8") as f:
            model_id = (yaml.safe_load(f) or {}).get("base_model")

    print(f"model: {model_id}\n")
    cfg = AutoConfig.from_pretrained(model_id)

    def g(name, default="-"):
        return getattr(cfg, name, default)

    layers = int(g("num_hidden_layers"))
    hidden = int(g("hidden_size"))
    heads = int(g("num_attention_heads"))
    kv_heads = int(g("num_key_value_heads", heads))
    inter = int(g("intermediate_size", 0))
    vocab = int(g("vocab_size"))
    ctx = g("max_position_embeddings")

    # Parameter cost per layer, in bf16.
    head_dim = hidden // heads
    q = hidden * heads * head_dim
    k = hidden * kv_heads * head_dim
    v = hidden * kv_heads * head_dim
    o = hidden * heads * head_dim
    attn = q + k + v + o
    gate_up = hidden * inter * 2
    down = inter * hidden
    mlp = gate_up + down
    per_layer = attn + mlp
    tied = bool(getattr(cfg, "tie_word_embeddings", False))
    # With tied weights the LM head IS the embedding, so it is counted once.
    embed_params = hidden * vocab * (1 if tied else 2)
    total_trainable = (per_layer * layers + embed_params) / 1e9

    print("config")
    print(f"  layers            : {layers}")
    print(f"  hidden            : {hidden}")
    print(f"  attention heads   : {heads}")
    print(f"  kv heads          : {kv_heads}  "
          f"({'GQA' if kv_heads != heads else 'MHA'}, group size "
          f"{heads // kv_heads if kv_heads else '-'})")
    print(f"  head_dim          : {head_dim}")
    print(f"  intermediate (MLP): {inter}")
    print(f"  vocab             : {vocab}   <- logits per position; the memory cost")
    print(f"  context           : {ctx}")
    print(f"  rope_theta        : {g('rope_theta')}")
    print(f"  tie_word_embeddings: {tied}   "
          f"{'True: lm_head shares the embedding, so it is counted once' if tied else 'False: embed + lm_head are BOTH resident'}")
    print(f"  torch_dtype       : {g('dtype', g('torch_dtype'))}")
    print(f"  architectures     : {g('architectures')}")
    print()
    print("cost per decoder layer (bf16)")
    print(f"  attention         : {attn / 1e6:8.1f} M params  "
          f"(q {q/1e6:.0f}M, k {k/1e6:.0f}M, v {v/1e6:.0f}M, o {o/1e6:.0f}M)")
    print(f"  mlp               : {mlp / 1e6:8.1f} M params  "
          f"(gate+up {gate_up/1e6:.0f}M, down {down/1e6:.0f}M)")
    print(f"  layer total       : {per_layer / 1e6:8.1f} M params "
          f"({per_layer * 4 / 1024**2:.1f} MB bf16)")
    print(f"  all {layers} layers      : {per_layer * layers / 1e9:8.2f} B params")
    print(f"  embedding         : {hidden * vocab / 1e9:8.2f} B params"
          f"{'' if tied else ' x2 (untied)'}")
    print(f"  model total       : {total_trainable:8.2f} B params")
    print()
    print("decoder layers")
    print(f"  {'#':>3}  {'name':<44} {'attn M':>9} {'mlp M':>9} {'total M':>9}")
    for i in range(layers):
        if a.limit and i >= a.limit:
            print(f"       ... {layers - a.limit} more")
            break
        print(f"  {i:>3}  {'model.layers.' + str(i):<44} "
              f"{attn/1e6:>9.1f} {mlp/1e6:>9.1f} {per_layer/1e6:>9.1f}")
    print()
    print("other modules")
    if tied:
        print(f"  {'model.embed_tokens / lm_head':<44} "
              f"{hidden * vocab / 1e6:>9.1f} M ({vocab} x {hidden}, shared)")
    else:
        print(f"  {'model.embed_tokens':<44} {hidden * vocab / 1e6:>9.1f} M "
              f"({vocab} x {hidden})")
        print(f"  {'lm_head':<44} {hidden * vocab / 1e6:>9.1f} M "
              f"({vocab} x {hidden})")
    print(f"  {'model.norm':<44} {hidden / 1e6:>9.1f} M")
    print()
    print("decoder layers")
    print(f"  {'#':>3}  {'name':<44} {'attn M':>9} {'mlp M':>9} {'total M':>9}")
    for i in range(layers):
        if a.limit and i >= a.limit:
            print(f"       ... {layers - a.limit} more")
            break
        print(f"  {i:>3}  {'model.layers.' + str(i):<44} "
              f"{attn/1e6:>9.1f} {mlp/1e6:>9.1f} {per_layer/1e6:>9.1f}")
    print()
    # Parameter cost per layer, in bf16.
    head_dim = hidden // heads
    q = hidden * heads * head_dim
    k = hidden * kv_heads * head_dim
    v = hidden * kv_heads * head_dim
    o = hidden * heads * head_dim
    attn = q + k + v + o
    gate_up = hidden * inter * 2
    down = inter * hidden
    mlp = gate_up + down
    per_layer = attn + mlp
    tied = bool(getattr(cfg, "tie_word_embeddings", False))
    embed_gb = hidden * vocab * 2 / 1024**3
    # With tied weights the LM head IS the embedding, so it is counted once.
    embed_params = hidden * vocab * (1 if tied else 2)
    total_trainable = (per_layer * layers + embed_params) / 1e9

    if a.tree:
        print("\nfull module tree (skeleton, no weights)")
        from transformers import AutoModelForCausalLM
        model = AutoModelForCausalLM.from_config(cfg)
        n = 0
        for name, mod in model.named_modules():
            n += 1
            print(f"  {name or '<root>'}")
        print(f"  ({n} modules total)")
    return 0


if __name__ == "__main__":
    sys.exit(main())