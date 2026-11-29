# -*- coding: utf-8 -*-
"""
Show a model's layers in the order data actually flows through them.

    python AI/show_layers.py                                  # config default
    python AI/show_layers.py OehmJoa/Llama-3.2-3B-Instruct-abliterated
    python AI/show_layers.py --table                          # cost table instead
    python AI/show_layers.py --layers 4                       # show N decoder layers

A table of parameter counts answers "how big is each layer", which is not what
you need when planning surgery, merges, or a mergekit recipe. This prints the
forward pass: what receives the tokens, what each of the repeated blocks
contains in execution order, where the residual connections bypass, and what
produces logits. Built from the config on the meta device, so nothing downloads.
"""

import argparse
import os
import sys
from pathlib import Path


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("model", nargs="?", default=None)
    ap.add_argument("--table", action="store_true",
                   help="print the per-layer cost table instead of the flow")
    ap.add_argument("--layers", type=int, default=2,
                   help="how many decoder layers to draw in full (0 = none)")
    ap.add_argument("--connections", action="store_true",
                   help="list every edge: from module -> to module")
    a = ap.parse_args(argv)

    import yaml
    from transformers import AutoConfig

    model_id = a.model
    if model_id is None:
        cfg_path = Path(os.environ.get("SAMMONIC_ROOT") or ".") / "AI/training/config.yaml"
        with open(cfg_path, encoding="utf-8") as f:
            model_id = (yaml.safe_load(f) or {}).get("base_model")

    cfg = AutoConfig.from_pretrained(model_id)
    g = lambda n, d=None: getattr(cfg, n, d)

    layers = int(g("num_hidden_layers"))
    hidden = int(g("hidden_size"))
    heads = int(g("num_attention_heads"))
    kv_heads = int(g("num_key_value_heads", heads))
    inter = int(g("intermediate_size", 0))
    vocab = int(g("vocab_size"))
    tied = bool(g("tie_word_embeddings", False))
    head_dim = hidden // heads

    print(f"\nmodel: {model_id}")
    print(f"arch : {g('architectures')}   {layers} decoder layers")

    if a.table:
        attn = hidden * (heads + 2 * kv_heads + heads) * head_dim
        mlp = hidden * inter * 3
        print(f"\n  {'#':>3}  {'name':<28} {'attn M':>9} {'mlp M':>9} {'total M':>9}")
        for i in range(layers):
            print(f"  {i:>3}  {'model.layers.' + str(i):<28} "
                  f"{attn/1e6:>9.1f} {mlp/1e6:>9.1f} {(attn+mlp)/1e6:>9.1f}")
        print(f"\n  embed_tokens{' / lm_head (tied)' if tied else '':<17}"
              f"{hidden * vocab / 1e6:>9.1f} M   norm {hidden/1e6:.0f}M")
        return 0

    if a.connections:
        # Every directed edge in the forward pass, including the two residual
        # additions that bypass each sublayer. This is the answer to "what is
        # connected to what"; the flow diagram shows the shape, this shows the
        # edges, and only this makes the residual paths explicit as data.
        print()
        print("CONNECTIONS (from -> to)")
        print("  token_ids                        -> model.embed_tokens")
        print("  model.embed_tokens               -> R0  (residual stream)")
        for i in range(layers):
            print(f"  --- layer {i} ---")
            print(f"  R{i} -> model.layers.{i}.input_layernorm")
            print(f"  model.layers.{i}.input_layernorm  -> self_attn.q_proj")
            print(f"  model.layers.{i}.input_layernorm  -> self_attn.k_proj")
            print(f"  model.layers.{i}.input_layernorm  -> self_attn.v_proj")
            print(f"  self_attn.q_proj                 -> attention (q @ k^T)")
            print(f"  self_attn.k_proj                 -> attention (q @ k^T) + KV cache")
            print(f"  self_attn.v_proj                 -> attention (softmax @ v)")
            print(f"  attention                        -> self_attn.o_proj")
            print(f"  self_attn.o_proj                 -> ADD R{i}        (residual 1)")
            print(f"  R{i} -> model.layers.{i}.post_attention_layernorm")
            print(f"  model.layers.{i}.post_attention_layernorm -> mlp.gate_proj")
            print(f"  model.layers.{i}.post_attention_layernorm -> mlp.up_proj")
            print(f"  mlp.gate_proj                    -> SiLU(gate) * up")
            print(f"  mlp.up_proj                      -> SiLU(gate) * up")
            print(f"  SiLU(gate) * up                  -> mlp.down_proj")
            print(f"  mlp.down_proj                    -> ADD R{i}        (residual 2)")
            if i + 1 < layers:
                print(f"  R{i} -> model.layers.{i + 1}")
            else:
                print(f"  R{i} -> model.norm")
        print("  --- head ---")
        print(f"  model.norm                       -> model.lm_head")
        print(f"  model.lm_head                    -> logits [batch, seq, {vocab:,}]")
        if tied:
            print("  model.lm_head                    <- SHARED WEIGHTS with model.embed_tokens")
        else:
            print("  model.lm_head                    <- separate weights")
        print()
        return 0

    # ---- the forward pass -------------------------------------------
    show = a.layers if layers > 0 else 0
    if show > layers:
        show = layers

    print("\n" + "=" * 68)
    print("FORWARD PASS (data flow, execution order)")
    print("=" * 68)
    print("  token ids  [batch, seq]")
    print("     |")
    print("     v")
    print(f"  [embed_tokens]   {vocab:,} x {hidden}   "
          f"<- lookup {'shared with lm_head' if tied else 'separate'}")
    print("     |  hidden states [batch, seq, %d]" % hidden)
    print("     v")

    indent = "  "
    for i in range(show):
        last = i == show - 1
        print(f"{indent}+- decoder layer {i} " + "-" * (46 - len(str(i))))
        print(f"{indent}|  [input_layernorm]      RMSNorm {hidden}")
        print(f"{indent}|     |")
        print(f"{indent}|     v")
        print(f"{indent}|  [self_attn]  {heads} heads, head_dim {head_dim}")
        print(f"{indent}|     +- [q_proj] {hidden} x {heads * head_dim}")
        print(f"{indent}|     +- [k_proj] {hidden} x {kv_heads * head_dim}   "
              f"({kv_heads} KV heads, GQA {heads // kv_heads}:1)")
        print(f"{indent}|     +- [v_proj] {hidden} x {kv_heads * head_dim}")
        print(f"{indent}|     +- [o_proj] {heads * head_dim} x {hidden}")
        print(f"{indent}|     |  attn out + per-head causal mask")
        print(f"{indent}|     +------------> (+ residual) ---------+")
        print(f"{indent}|     v                                      |")
        print(f"{indent}|  [post_attention_layernorm] RMSNorm {hidden}")
        print(f"{indent}|     |                                      |")
        print(f"{indent}|     v                                      |")
        print(f"{indent}|  [mlp]  SwiGLU, intermediate {inter}")
        print(f"{indent}|     +- [gate_proj] {hidden} x {inter}")
        print(f"{indent}|     +- [up_proj]   {hidden} x {inter}")
        print(f"{indent}|     +- act(SwiGLU)")
        print(f"{indent}|     +- [down_proj] {inter} x {hidden}")
        print(f"{indent}|     +------------> (+ residual) <--------+")
        print(f"{indent}+- out " + "-" * 48)
        print(f"{indent}|")

    if layers > show:
        print(f"{indent}|   ... x{layers - show} more identical layers "
              f"(model.layers.{show} .. {layers - 1})")
        print(f"{indent}|")

    print(f"{indent}v")
    print(f"  [norm]           final RMSNorm {hidden}")
    print("     |")
    print("     v")
    if tied:
        print(f"  [lm_head]         {vocab:,} x {hidden}   SAME WEIGHTS as embed_tokens")
    else:
        print(f"  [lm_head]         {vocab:,} x {hidden}   separate weights")
    print("     |")
    print("     v")
    print(f"  logits           [batch, seq, {vocab:,}]")
    print("=" * 68)

    # ---- the three skip paths worth naming -------------------------
    print("\nCONNECTIONS THAT MATTER")
    print(f"  residual x2 per layer   embed -> attn out -> mlp out, so a layer's "
          f"residual stream is {hidden} wide and survives all {layers} layers")
    if tied:
        print(f"  lm_head <- embed_tokens  TIED: one {vocab:,} x {hidden} table "
              f"serves both ends, so it is counted once")
    else:
        print(f"  lm_head <- embed_tokens  UNTIED: two tables, both resident")
    print(f"  KV cache                {2 * layers * kv_heads * head_dim * 2} bytes/token fp16 "
          f"({2 * layers * kv_heads * head_dim * 2 / 1024:.0f} KB), the per-token "
          f"cost of {heads // kv_heads}:1 grouped-query attention")
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())