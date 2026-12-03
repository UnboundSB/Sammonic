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
import json
import os
import sys
from pathlib import Path


# ------------------------------------------------------------------ weights
def _tensor_index(model_path):
    """Map tensor name -> file, for a local safetensors checkpoint.

    Returns None if the path is not a local checkpoint with safetensors.
    """
    p = Path(model_path)
    if not p.is_dir():
        return None

    index = p / "model.safetensors.index.json"
    if index.exists():
        try:
            data = json.loads(index.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return {name: p / shard for name, shard in data.get("weight_map", {}).items()}

    single = p / "model.safetensors"
    if single.exists():
        from safetensors import safe_open
        with safe_open(str(single), framework="pt") as f:
            return {name: single for name in f.keys()}
    return None


def inspect_weights(model_id):
    """Is the LM head REALLY tied to the embedding table?

    `config.json` says `tie_word_embeddings: true`, and for most Llama
    3 checkpoints that is the whole story: one 128,256 x 3072 table
    serves both ends, and the model has 3.21B parameters, not 3.6B.

    IT IS NOT THE WHOLE STORY FOR AN ABLITERATED CHECKPOINT.
    Abliteration works by editing the output projection, so this
    checkpoint ships a `lm_head.weight` that genuinely DIFFERS from
    `model.embed_tokens.weight` while the config still claims they are
    tied. Two consequences, and both of them matter:

      - the parameter count is UNDER-REPORTED by 394M if you trust the
        config (3.21B vs the real 3.61B), and so is the VRAM cost;
      - dropping `lm_head` on the way to GGUF UNDOES THE ABLITERATION
        and gives back a model that refuses.

    So the tie has to be MEASURED, not read off the config. This returns
    the measurement.
    """
    out = {"state": "unknown", "params": None, "rel_fro_err": None,
           "min_row_cos": None, "rows_differing": None, "detail": ""}

    index = _tensor_index(model_id)
    if index is None:
        out["detail"] = "not a local safetensors checkpoint; not measured"
        return out

    out["params"] = 0
    # Count each shard ONCE. Iterating the weight_map and summing every
    # shard's contents counts each tensor as many times as there are
    # tensors in its shard, which reports 540B for a 3.6B model.
    seen_shards = set()
    for shard in index.values():
        if str(shard) in seen_shards:
            continue
        seen_shards.add(str(shard))
        try:
            from safetensors import safe_open
            with safe_open(str(shard), framework="pt") as f:
                for key in f.keys():
                    shape = f.get_slice(key).get_shape()
                    n = 1
                    for d in shape:
                        n *= d
                    out["params"] += n
        except Exception:
            pass

    head = "lm_head.weight"
    emb = "model.embed_tokens.weight"
    if head not in index or emb not in index:
        out["state"] = "untied"
        out["detail"] = f"checkpoint has no {head}; the head is not stored"
        return out

    try:
        import torch
        from safetensors import safe_open

        with safe_open(str(index[head]), framework="pt") as fh:
            h = fh.get_tensor(head)
        with safe_open(str(index[emb]), framework="pt") as fe:
            e = fe.get_tensor(emb)

        hf = h.to(torch.float32)
        ef = e.to(torch.float32)

        rel = float((hf - ef).norm() / ef.norm())

        cos = torch.nn.functional.cosine_similarity(hf, ef, dim=1)
        min_cos = float(cos.min())
        rows_differing = int((cos < 0.9999).sum())

        out["state"] = "tied" if rel < 1e-6 else "untied"
        out["rel_fro_err"] = rel
        out["min_row_cos"] = min_cos
        out["rows_differing"] = rows_differing
        out["detail"] = (f"rel Frobenius error {rel:.3e}, min per-row cosine "
                         f"{min_cos:.4f}, {rows_differing:,} rows differ")
        del hf, ef, h, e
    except Exception as exc:
        out["state"] = "unknown"
        out["detail"] = f"measurement failed: {exc}"

    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("model", nargs="?", default=None)
    ap.add_argument("--table", action="store_true",
                   help="print the per-layer cost table instead of the flow")
    ap.add_argument("--layers", type=int, default=2,
                   help="how many decoder layers to draw in full (0 = none)")
    ap.add_argument("--connections", action="store_true",
                   help="list every edge: from module -> to module")
    ap.add_argument("--weights", action="store_true",
                   help="measure the real weights: is lm_head actually tied "
                        "to embed_tokens? (loads two tensors)")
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
    cfg_tied = bool(g("tie_word_embeddings", False))
    head_dim = hidden // heads

    print(f"\nmodel: {model_id}")
    print(f"arch : {g('architectures')}   {layers} decoder layers")

    # --- the tie, measured rather than believed ----------------------
    weights = None
    if a.weights or Path(str(model_id)).is_dir():
        weights = inspect_weights(model_id)
    if weights and weights["state"] != "unknown":
        tied = weights["state"] == "tied"
    else:
        tied = cfg_tied
    tie_note = ""
    if weights and weights["state"] == "untied":
        tie_note = "  (MEASURED: separate weights -- not tied)"

    if weights and weights["params"]:
        print(f"params: {weights['params']:,} measured from the checkpoint"
              + (f"   [{weights['params'] / 1e9:.2f}B]" if weights["params"] > 1e9 else ""))
    if weights and weights["detail"]:
        print(f"tie   : {weights['detail']}")
    if cfg_tied and weights and weights["state"] == "untied":
        print("        ^ config.json says tie_word_embeddings: true. IT IS NOT TIED.")
        print("          The difference IS the abliteration: dropping lm_head")
        print("          on the way to GGUF would undo it.")

    if a.weights:
        return 0

    if a.table:
        attn = hidden * (heads + 2 * kv_heads + heads) * head_dim
        mlp = hidden * inter * 3
        print(f"\n  {'#':>3}  {'name':<28} {'attn M':>9} {'mlp M':>9} {'total M':>9}")
        for i in range(layers):
            print(f"  {i:>3}  {'model.layers.' + str(i):<28} "
                  f"{attn/1e6:>9.1f} {mlp/1e6:>9.1f} {(attn+mlp)/1e6:>9.1f}")
        print(f"\n  embed_tokens{' / lm_head (tied)' if tied else '':<17}"
              f"{hidden * vocab / 1e6:>9.1f} M   norm {hidden/1e6:.0f}M")
        if not tied:
            print(f"  lm_head (separate)            {hidden * vocab / 1e6:>9.1f} M")
        return 0

    if a.connections:
        # Every directed edge in the forward pass, including the two residual
        # additions that bypass each sublayer. This is the answer to "what is
        # connected to what"; the flow diagram shows the shape, this shows the
        # edges, and only this makes the residual paths explicit as data.
        #
        # `--layers` bounds it. All 28 layers have the IDENTICAL edge set, so
        # printing all 28 is 28 copies of the same 17 lines and buries the
        # thing the reader came for. The elision line says exactly what was
        # skipped, so the output is still complete as a description.
        show = a.layers if layers > 0 else 0
        if show > layers:
            show = layers

        print()
        print("CONNECTIONS (from -> to)")
        print("  token_ids                        -> model.embed_tokens")
        print("  model.embed_tokens               -> R0  (residual stream)")
        for i in range(layers):
            if show and i >= show:
                print(f"  ... layers {i}..{layers - 1} have the IDENTICAL edge "
                      f"set (17 edges each, layer {i - 1} shown above) ...")
                break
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
            print("  model.lm_head                    <- SEPARATE weights "
                  "(measured; not tied)")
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
    if tied:
        print(f"  [embed_tokens]   {vocab:,} x {hidden}   "
              f"<- lookup, SHARED with lm_head")
    else:
        print(f"  [embed_tokens]   {vocab:,} x {hidden}   <- lookup")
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
        print(f"  [lm_head]         {vocab:,} x {hidden}   SEPARATE weights"
              f"{tie_note}")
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
        print(f"  lm_head <- embed_tokens  NOT TIED: two {vocab:,} x {hidden} "
              f"tables, both resident")
        if weights and weights["rel_fro_err"] is not None:
            print(f"                         ({weights['detail']})")
            print("                         The difference is the abliteration.")
            print("                         Do NOT drop lm_head on export.")
    print(f"  KV cache                {2 * layers * kv_heads * head_dim * 2} bytes/token fp16 "
          f"({2 * layers * kv_heads * head_dim * 2 / 1024:.0f} KB), the per-token "
          f"cost of {heads // kv_heads}:1 grouped-query attention")
    if weights and weights["params"]:
        print(f"  real parameter count    {weights['params']:,} measured from the "
              f"checkpoint")
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())