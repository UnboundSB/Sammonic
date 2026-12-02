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


def requirement(model_id, ctx_lengths=(2048, 8192, 32768, 131072), head="both",
                summary=None):
    """Compute the requirement for one model.

    `head` selects what sits on top of the backbone:
      "causal" -- an LM head. Emits vocab x seq logits; this is the cost
                  that makes a generative discriminator expensive.
      "value"  -- a scalar scoring head. No LM head, so no vocab logits
                  tensor at all. This is the shape a reward-model
                  discriminator wants.
      "both"   -- print both, because the difference between them is the
                  whole reason a discriminator can fit on this card.

    Pass a list as `summary` to collect rows for a comparison table.
    """
    from transformers import AutoConfig

    cfg = AutoConfig.from_pretrained(model_id)

    # Qwen3.5 and later wrap the text stack in a multimodal container, and
    # moved rope_theta out of a flat key into a `rope_parameters` dict. Both
    # changes silently produced None for values this tool needs, so unwrap
    # and fall back explicitly rather than trusting the flat layout.
    if hasattr(cfg, "text_config") and cfg.text_config is not None:
        cfg = cfg.text_config
    rope = getattr(cfg, "rope_parameters", None) or {}

    def g(n, d=None):
        v = getattr(cfg, n, None)
        if v is None and isinstance(rope, dict):
            v = rope.get(n)
        return v if v is not None else d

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

    # The vocab logits tensor is the single largest activation cost, and it
    # only exists if something projects hidden states out to vocab space. A
    # scalar value head projects hidden -> 1 instead, so it costs ~nothing and
    # the vocab logits term drops to zero. That is the difference between a
    # discriminator that fits on a 6 GB card and one that does not.
    value_logits = lambda seq: hidden * 4 / 1e9   # fp32 hidden -> 1 scalar

    def total_for(seq, kind):
        lg = logits(seq) if kind == "causal" else value_logits(seq)
        return q4 + adapters / 1e9 + opt / 1e9 + lg + kv_per_token * seq / 1e9, lg

    for seq, label in ((2048, "seq 2048"), (1024, "seq 1024"), (512, "seq 512")):
        if head in ("causal", "both"):
            total, lg = total_for(seq, "causal")
            print(f"    LM head  {label}: weights {q4:.2f} + adapters "
                  f"{adapters/1e9:.2f} + optim {opt/1e9:.2f} + logits "
                  f"{lg:.2f} + kv {kv_per_token * seq / 1e9:.2f} = {total:.2f} GB")
        if head in ("value", "both"):
            total, lg = total_for(seq, "value")
            print(f"    VALUE hd {label}: weights {q4:.2f} + adapters "
                  f"{adapters/1e9:.2f} + optim {opt/1e9:.2f} + logits "
                  f"{lg:.2f} + kv {kv_per_token * seq / 1e9:.2f} = {total:.2f} GB")
    print(f"    (activations on top of that, reduced by gradient checkpointing)")

    if summary is not None:
        t_causal, _ = total_for(2048, "causal")
        t_value, _ = total_for(2048, "value")
        summary.append({
            "model": model_id,
            "params_b": round(params / 1e9, 2),
            "q4_weights": round(q4, 3),
            "train_causal_2048": round(t_causal, 2),
            "train_value_2048": round(t_value, 2),
            "infer_4bit_2048": round(q4 + kv_per_token * 2048 / 1e9, 2),
        })
    return params


ABLITERATED = [
    "Goekdeniz-Guelmez/Josiefied-Qwen2.5-1.5B-Instruct-abliterated-v1",
    "OehmJoa/Llama-3.2-3B-Instruct-abliterated",
    "Goekdeniz-Guelmez/Josiefied-Qwen2.5-3B-Instruct-abliterated-v1",
    "Goekdeniz-Guelmez/Josiefied-Qwen2.5-7B-Instruct-abliterated-v1",
]

# Discriminator candidates. Kept separate from ABLITERATED because the
# generator and the discriminator are different decisions:
#
#   - the generator wants abliteration (refusals block the content)
#   - the discriminator wants intact judgment AND weights the generator does
#     not share, or it cannot see the generator's blind spots
#
# The 0.5B non-abliterated is here because it is the only candidate that
# differs from the generator's base in anything other than size.
DISCRIMINATORS = [
    "Qwen/Qwen2.5-0.5B-Instruct",
    "Qwen/Qwen2.5-1.5B-Instruct",
    "Qwen/Qwen2.5-3B-Instruct",
    "Goekdeniz-Guelmez/Josiefied-Qwen2.5-0.5B-Instruct-abliterated-v1",
    "Goekdeniz-Guelmez/Josiefied-Qwen2.5-1.5B-Instruct-abliterated-v1",
    "Goekdeniz-Guelmez/Josiefied-Qwen2.5-3B-Instruct-abliterated-v1",
]


def table(rows):
    """Compact comparison across candidates."""
    if not rows:
        return
    print(f"\n{'=' * 96}")
    print("DISCRIMINATOR COMPARISON  (4-bit NF4, r=32 LoRA, seq 2048)")
    print(f"{'=' * 96}")
    print(f"{'model':<52} {'params':>7} {'weights':>8} "
          f"{'train LM':>9} {'train VAL':>10} {'infer':>7}")
    print("-" * 96)
    for r in rows:
        name = r["model"].split("/")[-1]
        print(f"{name:<52} {r['params_b']:>6.2f}B {r['q4_weights']:>7.2f}G "
              f"{r['train_causal_2048']:>8.2f}G {r['train_value_2048']:>9.2f}G "
              f"{r['infer_4bit_2048']:>6.2f}G")
    print("-" * 96)
    print("train LM  = LM head, pays vocab logits (seq x vocab x 4 bytes)")
    print("train VAL = scalar value head, no vocab logits tensor")
    print("infer     = weights + KV cache at ctx 2048, batch 1")
    print(f"{'=' * 96}\n")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("model", nargs="?", default=None)
    ap.add_argument("--all", action="store_true", help="every abliterated candidate")
    ap.add_argument("--discriminators", action="store_true",
                    help="every discriminator candidate, plus a comparison table")
    ap.add_argument("--head", default="both",
                    choices=("causal", "value", "both"),
                    help="which head sits on the backbone")
    a = ap.parse_args()

    rows = []
    if a.discriminators:
        targets = DISCRIMINATORS
    elif a.all:
        targets = ABLITERATED
    else:
        targets = [a.model or ABLITERATED[0]]
    for m in targets:
        try:
            requirement(m, head=a.head,
                        summary=rows if a.discriminators else None)
        except Exception as exc:
            print(f"\n{m}\n  ERROR: {str(exc)[:100]}")
    if a.discriminators:
        table(rows)
    print()
    sys.exit(0)