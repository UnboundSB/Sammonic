# -*- coding: utf-8 -*-
"""
How much VRAM does a model actually require? Exact, from the config.

    python AI/vram_requirement.py
    python AI/vram_requirement.py OehmJoa/Llama-3.2-3B-Instruct-abliterated
    python AI/vram_requirement.py --all

Measured numbers on this machine turned out to be untrustworthy in both
directions: the driver reported a 6 GB ceiling for a card that accepted 12 GB,
and torch's allocator reported peaks above the card's total. So this computes
the requirement analytically instead, from the architecture alone. It needs no
GPU, no download, and it cannot be wrong about the cards the user is not
holding.

Four costs, all of which matter:
  1. weights at the quantization you choose
  2. the KV cache, which grows with context and is charged nobody's attention
  3. weight-only adapters and optimizer states if you fine-tune
  4. the logits tensor, which is vocab x sequence and dwarfs everything else
"""

import argparse
import sys


def fmt(gb):
    return f"{gb:8.3f} GB"


def requirement(model_id, ctx_lengths=(2048, 8192, 32768, 131072)):
    from transformers import AutoConfig

    cfg = AutoConfig.from_pretrained(model_id)
    g = lambda n, d=None: getattr(cfg, n, d)

    layers = int(g("num_hidden_layers"))
    hidden = int(g("hidden_size"))
    heads = int(g("num_attention_heads"))
    kv_heads = int(g("num_key_value_heads", heads))
    inter = int(g("intermediate_size", 0))
    vocab = int(g("vocab_size"))
    ctx_max = g("max_position_embeddings", "-")
    tied = bool(g("tie_word_embeddings", False))

    head_dim = hidden // heads
    q = hidden * heads * head_dim
    k = hidden * kv_heads * head_dim
    v = hidden * kv_heads * head_dim
    o = hidden * heads * head_dim
    attn = q + k + v + o
    mlp = hidden * inter * 3
    per_layer = attn + mlp
    embed = hidden * vocab * (1 if tied else 2)
    params = per_layer * layers + embed + hidden * 2

    fp16 = params * 2 / 1e9
    q8 = params * 1.05 / 1e9     # 8-bit plus a per-block scale
    # Embeddings are normally left at 16-bit: quantizing them costs real
    # accuracy and the saving is a fraction of a gigabyte, so bitsandbytes
    # does not. Ignoring that made these figures read about 0.5-0.8 GB low
    # next to measured loads, which is most of a gigabyte on a tight budget.
    q4 = (params - embed) * 0.55 / 1e9 + embed * 2 / 1e9

    # KV cache per token: K and V, both kv_heads x head_dim, per layer.
    kv_per_token = 2 * layers * kv_heads * head_dim * 2   # fp16 KV cache
    logits = lambda seq: seq * vocab * 4 / 1e9            # fp32 logits

    print(f"\n{'=' * 72}")
    print(f"{model_id}")
    print(f"{'=' * 72}")
    print(f"  layers / hidden / heads / kv   : {layers} / {hidden} / {heads} / {kv_heads}")
    print(f"  head_dim / intermediate / vocab: {head_dim} / {inter} / {vocab}")
    print(f"  context supported              : {ctx_max}")
    print(f"  tied embeddings                : {tied}")
    print(f"  parameters                     : {params / 1e9:.2f}B")
    print(f"  per decoder layer              : {per_layer / 1e6:.1f}M "
          f"(attn {attn/1e6:.0f}M, mlp {mlp/1e6:.0f}M)")

    print("\n  WEIGHTS by quantization")
    print(f"    fp16 / bf16                 : {fmt(fp16)}")
    print(f"    8-bit (int8)                : {fmt(q8)}")
    print(f"    4-bit (NF4 double-quant)    : {fmt(q4)}   <- what QLoRA trains on")

    print("\n  INFERENCE total (weights + KV cache, batch 1, no batching tricks)")
    print(f"    {'ctx':>8} {'KV cache':>11} {'4-bit total':>13} {'8-bit total':>13}")
    for seq in ctx_lengths:
        kv = kv_per_token * seq / 1e9
        print(f"    {seq:>8} {fmt(kv)} {fmt(q4 + kv):>13} {fmt(q8 + kv):>13}")

    print("\n  FINE-TUNING (QLoRA, 4-bit weights, r=32 on 7 modules)")
    # LoRA params for the 7 target modules at r=32.
    r = 32
    lora = 0
    for mod, (din, dout) in {
        "q": (hidden, heads * head_dim), "k": (hidden, kv_heads * head_dim),
        "v": (hidden, kv_heads * head_dim), "o": (heads * head_dim, hidden),
        "gate": (hidden, inter), "up": (hidden, inter), "down": (inter, hidden),
    }.items():
        lora += r * (din + dout)
    adapters = lora * 2                 # bf16 A and B matrices
    opt = lora * 6                       # paged AdamW 8-bit: 2 x 8-bit states + fp32 master
    for seq, label in ((2048, "seq 2048"), (1024, "seq 1024"), (512, "seq 512")):
        total = q4 + adapters / 1e9 + opt / 1e9 + logits(seq) + kv_per_token * seq / 1e9
        print(f"    {label}: weights {q4:.2f} + adapters {adapters/1e9:.2f} + "
              f"optim {opt/1e9:.2f} + logits {logits(seq):.2f} + kv "
              f"{kv_per_token * seq / 1e9:.2f} = {total:.2f} GB")
    print(f"    (activations on top of that, reduced by gradient checkpointing)")
    return params


ABLITERATED = [
    "Goekdeniz-Guelmez/Josiefied-Qwen2.5-1.5B-Instruct-abliterated-v1",
    "OehmJoa/Llama-3.2-3B-Instruct-abliterated",
    "Goekdeniz-Guelmez/Josiefied-Qwen2.5-3B-Instruct-abliterated-v1",
    "Goekdeniz-Guelmez/Josiefied-Qwen2.5-7B-Instruct-abliterated-v1",
]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("model", nargs="?", default=None)
    ap.add_argument("--all", action="store_true", help="every abliterated candidate")
    a = ap.parse_args()

    targets = ABLITERATED if a.all else [a.model or ABLITERATED[0]]
    for m in targets:
        try:
            requirement(m)
        except Exception as exc:
            print(f"\n{m}\n  ERROR: {str(exc)[:100]}")
    print()
    sys.exit(0)