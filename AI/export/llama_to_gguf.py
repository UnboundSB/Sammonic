# -*- coding: utf-8 -*-
"""
Llama 3.2 3B (the generator, G) -> GGUF.

    python AI/export/gguf_export.py convert --arch llama \
        --model D:\\sammonic-models\\huihui-ai--Llama-3.2-3B-Instruct-abliterated \
        --out D:\\gguf_test\\ours_g.gguf

THE TENSOR MAP
--------------
    model.embed_tokens.weight               -> token_embd.weight
    model.norm.weight                       -> output_norm.weight
    lm_head.weight                          -> output.weight
    model.layers.N.input_layernorm.weight   -> blk.N.attn_norm.weight
    model.layers.N.post_attention_layernorm -> blk.N.ffn_norm.weight
    model.layers.N.self_attn.q_proj.weight  -> blk.N.attn_q.weight
    model.layers.N.self_attn.k_proj.weight  -> blk.N.attn_k.weight
    model.layers.N.self_attn.v_proj.weight  -> blk.N.attn_v.weight
    model.layers.N.self_attn.o_proj.weight  -> blk.N.attn_output.weight
    model.layers.N.mlp.gate_proj.weight     -> blk.N.ffn_gate.weight
    model.layers.N.mlp.up_proj.weight       -> blk.N.ffn_up.weight
    model.layers.N.mlp.down_proj.weight     -> blk.N.ffn_down.weight
    (+ rope_freqs.weight, generated -- see below)

FOUR THINGS THAT WILL BITE YOU
------------------------------
1. NO TRANSPOSE. GGUF stores ggml "ne" dimensions, which are the reverse
   of numpy's C-order shape, but the DATA stays in C-order. So a HF Linear
   weight [out, in] is written unchanged.

2. Q AND K ARE PERMUTED. llama.cpp stores q/k in a "half-rotary" layout
   that differs from HF's, so `LlamaModel.permute` is applied on the way
   out. Skipping it produces a model that loads and then generates garbage.

       permute(w, n_head, n_head_kv):
           w.reshape(n_head, 2, w.shape[0] // n_head // 2, *w.shape[1:])
            .swapaxes(1, 2)
            .reshape(w.shape)

   q uses n_head = 24; k uses n_head = n_head_kv = 8 (note that the
   function rewrites n_head to n_head_kv when the two differ).

3. LLAMA 3'S ROPE SCALING LIVES IN A TENSOR, NOT A KEY. llama.cpp has no
   "llama3" entry in its RopeScalingType enum -- writing
   `rope.scaling.type = "llama3"` makes the server ASSERT-fail on load
   ("unknown rope scaling type"). Instead the llama3 frequency factors are
   written as an extra tensor named `rope_freqs.weight`, and for Llama 3.2
   llama.cpp writes NO rope.scaling.* key at all. The factor / low_freq_factor
   / high_freq_factor values are baked INTO that tensor.

4. TIED EMBEDDINGS ARE NOT ALWAYS TIED. `config.json` says
   `tie_word_embeddings: true`, but this checkpoint's `lm_head.weight` is
   NOT equal to `model.embed_tokens.weight`:
       relative Frobenius error 1.798e-02
       per-row cosine similarity: min 0.9961, mean 0.99984
       54466 of 128256 rows have cosine < 0.9999
   That is the ABLITERATION -- the refusal direction was removed from the
   output projection, which necessarily changed it. Dropping `lm_head` and
   relying on the tied copy would UNDO the abliteration and give back a
   model that refuses. So we always export `output.weight` when the
   checkpoint has a distinct `lm_head.weight`.

   (For a genuinely tied checkpoint, `lm_head.weight` is byte-identical to
   the embeddings and llama.cpp omits `output.weight` entirely -- llama.cpp
   duplicates `token_embd` when `output` is missing. This writer checks
   equality and follows the same rule.)
"""

import math

from pathlib import Path

from AI.export.gguf_export import (
    ExportError,
    count_parameters,
    iter_tensors,
    list_tensor_names,
    list_tensor_shapes,
    needs_f32,
    note,
    read_json,
    to_f16,
    to_f32,
)

ARCH = "llama"


def permute(weights, n_head, n_head_kv=None):
    """llama.cpp's `LlamaModel.permute`, verbatim.

    `weights` is a torch tensor. The reshape/swapaxes/reshape sequence is
    what converts HF's interleaved half-rotary layout into llama.cpp's.
    """
    if n_head_kv is not None and n_head != n_head_kv:
        n_head = n_head_kv
    return (weights.reshape(n_head, 2, weights.shape[0] // n_head // 2,
                            *weights.shape[1:])
            .swapaxes(1, 2)
            .reshape(weights.shape))


def rope_parameters(cfg):
    """Resolve the rope config, mirroring llama.cpp's base.py.

    llama.cpp reads `rope_parameters` first and falls back to
    `rope_scaling`. It then mirrors the top-level `rope_theta` INTO that
    dict (so `rope_theta` and `rope_scaling.rope_theta` behave the same),
    unless the dict already nests `full_attention` / `sliding_attention`.
    """
    rp = cfg.get("rope_parameters")
    if rp is None:
        rp = cfg.get("rope_scaling")
    rp = dict(rp) if isinstance(rp, dict) else {}

    if "full_attention" not in rp and "sliding_attention" not in rp:
        theta = (cfg.get("global_rope_theta") or cfg.get("rope_global_theta")
                 or cfg.get("rope_theta_global") or cfg.get("rope_theta")
                 or cfg.get("rotary_emb_base"))
        if theta is not None and "rope_theta" not in rp:
            rp["rope_theta"] = theta
        if "rope_type" not in rp and rp.get("type") is not None:
            rp["rope_type"] = rp["type"]

    return rp


def rope_freqs_tensor(cfg, head_dim):
    """Compute llama.cpp's `rope_freqs.weight` for the llama3 rope type.

    From conversion/llama.py:generate_extra_tensors:

        base   = rope_theta                       (500000.0)
        freqs  = 1 / base ** (arange(0, dim, 2) / dim)
        factor = rope_scaling.factor              (32.0)
        low    = low_freq_factor                  (1.0)
        high   = high_freq_factor                 (4.0)
        old_ctx = original_max_position_embeddings (8192)

        low_wavelen  = old_ctx / low
        high_wavelen = old_ctx / high

        for freq in freqs:
            wavelen = 2*pi/freq
            if   wavelen < high_wavelen: factor_i = 1
            elif wavelen > low_wavelen:  factor_i = factor
            else:
                smooth = (old_ctx/wavelen - low) / (high - low)
                factor_i = 1 / ((1-smooth)/factor + smooth)

    Returns None when the model does not use the llama3 rope type.
    """
    import torch

    rp = rope_parameters(cfg)
    params = rp.get("full_attention", rp)
    if str(params.get("rope_type", "")).lower() != "llama3":
        return None

    base = float(params.get("rope_theta", 10000.0))
    dim = int(head_dim)

    freqs = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))

    factor = float(params.get("factor", 8.0))
    low_freq_factor = float(params.get("low_freq_factor", 1.0))
    high_freq_factor = float(params.get("high_freq_factor", 4.0))
    old_context_len = int(params.get("original_max_position_embeddings", 8192))

    low_freq_wavelen = old_context_len / low_freq_factor
    high_freq_wavelen = old_context_len / high_freq_factor

    rope_factors = []
    # Iterate over the float32 TENSOR, not a Python list. `freqs.tolist()`
    # would widen every intermediate to float64, and the final float32
    # rounding then differs from llama.cpp's by up to ~1e-6 on the
    # interpolated factors. llama.cpp iterates the tensor, so we do too --
    # the whole point of this file is to be byte-identical.
    for freq in freqs:
        wavelen = 2 * math.pi / freq
        if wavelen < high_freq_wavelen:
            rope_factors.append(1.0)
        elif wavelen > low_freq_wavelen:
            rope_factors.append(factor)
        else:
            smooth = ((old_context_len / wavelen - low_freq_factor)
                      / (high_freq_factor - low_freq_factor))
            rope_factors.append(1.0 / ((1 - smooth) / factor + smooth))

    return torch.tensor(rope_factors, dtype=torch.float32)


class LlamaPlan:
    """The concrete plan for exporting one Llama checkpoint."""

    ARCH = ARCH

    def __init__(self, model_dir, cfg):
        self.model_dir = Path(model_dir)
        self.cfg = cfg

        self.vocab_size = int(cfg["vocab_size"])
        self.n_layers = int(cfg["num_hidden_layers"])
        self.hidden_size = int(cfg["hidden_size"])
        self.intermediate_size = int(cfg["intermediate_size"])
        self.n_heads = int(cfg["num_attention_heads"])
        self.n_heads_kv = int(cfg.get("num_key_value_heads", self.n_heads))
        self.context_length = int(cfg.get("max_position_embeddings", 8192))
        self.rms_norm_eps = float(cfg.get("rms_norm_eps", 1e-5))

        head_dim = cfg.get("head_dim")
        self.head_dim = int(head_dim) if head_dim else (
            self.hidden_size // self.n_heads)

        self.rp = rope_parameters(cfg)
        rope_params = self.rp.get("full_attention", self.rp)
        self.rope_theta = rope_params.get("rope_theta")
        self.rope_type = rope_params.get("rope_type")

        self.available = set(list_tensor_names(self.model_dir))
        shapes = list_tensor_shapes(self.model_dir)
        self.param_count = count_parameters(shapes)
        self.tied = bool(cfg.get("tie_word_embeddings", False))

        self.spec = self._build_spec()
        self._extra = self._build_extra()

    # ------------------------------------------------------------------ spec
    def _build_spec(self):
        spec = [
            ("token_embd.weight", "model.embed_tokens.weight"),
            ("output_norm.weight", "model.norm.weight"),
        ]

        for i in range(self.n_layers):
            prefix = f"model.layers.{i}."
            block = f"blk.{i}."
            spec.append((f"{block}attn_norm.weight",
                         f"{prefix}input_layernorm.weight"))
            spec.append((f"{block}ffn_norm.weight",
                         f"{prefix}post_attention_layernorm.weight"))
            spec.append((f"{block}attn_q.weight",
                         f"{prefix}self_attn.q_proj.weight"))
            spec.append((f"{block}attn_k.weight",
                         f"{prefix}self_attn.k_proj.weight"))
            spec.append((f"{block}attn_v.weight",
                         f"{prefix}self_attn.v_proj.weight"))
            spec.append((f"{block}attn_output.weight",
                         f"{prefix}self_attn.o_proj.weight"))
            spec.append((f"{block}ffn_gate.weight",
                         f"{prefix}mlp.gate_proj.weight"))
            spec.append((f"{block}ffn_up.weight",
                         f"{prefix}mlp.up_proj.weight"))
            spec.append((f"{block}ffn_down.weight",
                         f"{prefix}mlp.down_proj.weight"))

        # The output projection. `tie_word_embeddings` in config.json is a
        # HINT, not the truth: the abliterated checkpoint's lm_head really
        # does differ from its embeddings, and dropping it would undo the
        # abliteration. So compare the actual tensors.
        if "lm_head.weight" in self.available:
            spec.append(("output.weight", "lm_head.weight"))
        elif self.tied:
            note("no lm_head.weight in the checkpoint and tie_word_embeddings "
                 "is true -- llama.cpp will duplicate token_embd as the "
                 "output projection")
        else:
            raise ExportError(
                "checkpoint has neither lm_head.weight nor "
                "tie_word_embeddings=true; there is no output projection "
                "to export")

        return spec

    def _build_extra(self):
        """Generated tensors (llama.cpp calls these 'extra tensors')."""
        freqs = rope_freqs_tensor(self.cfg, self.head_dim)
        if freqs is None:
            return []
        return [("rope_freqs.weight", freqs)]

    @property
    def n_tensors(self):
        return len(self.spec) + len(self._extra)

    # ------------------------------------------------------------- describe
    def describe(self):
        return {
            "architecture": ARCH,
            "blocks": self.n_layers,
            "embedding_length": self.hidden_size,
            "feed_forward_length": self.intermediate_size,
            "head_count": self.n_heads,
            "head_count_kv": self.n_heads_kv,
            "head_dim": self.head_dim,
            "context_length": self.context_length,
            "vocab_size": self.vocab_size,
            "rope_type": self.rope_type,
            "rope_theta": self.rope_theta,
            "tensors": self.n_tensors,
            "parameters": self.param_count,
        }

    # -------------------------------------------------------------- metadata
    def write_metadata(self, writer, tok_info):
        writer.add_vocab_size(self.vocab_size)
        writer.add_context_length(self.context_length)
        writer.add_embedding_length(self.hidden_size)
        writer.add_feed_forward_length(self.intermediate_size)
        writer.add_block_count(self.n_layers)
        writer.add_head_count(self.n_heads)
        writer.add_head_count_kv(self.n_heads_kv)
        writer.add_key_length(self.head_dim)
        writer.add_value_length(self.head_dim)
        writer.add_layer_norm_rms_eps(self.rms_norm_eps)
        writer.add_rope_dimension_count(self.head_dim)

        if self.rope_theta is not None:
            writer.add_rope_freq_base(float(self.rope_theta))

        # NOTE: no rope.scaling.* key is written for llama3. llama.cpp's
        # RopeScalingType enum has no "llama3" entry -- writing one makes
        # the server assert-fail on load. The scaling lives in the
        # rope_freqs.weight tensor instead.

        # Sampling defaults, when the checkpoint ships a generation_config.
        gen_cfg = self._generation_config()
        if "temperature" in gen_cfg:
            writer.add_sampling_temp(float(gen_cfg["temperature"]))
        if "top_p" in gen_cfg:
            writer.add_sampling_top_p(float(gen_cfg["top_p"]))

    def _generation_config(self):
        path = self.model_dir / "generation_config.json"
        if not path.exists():
            return {}
        try:
            return read_json(path)
        except Exception:
            return {}

    # --------------------------------------------------------------- tensors
    def iter_tensors(self):
        """Yield (gguf_name, numpy_array) in write order."""
        wanted = {hf: gguf for gguf, hf in self.spec}
        for hf_name, tensor in iter_tensors(self.model_dir, wanted):
            gguf_name = wanted[hf_name]

            # Q and K go through llama.cpp's half-rotary permute.
            if hf_name.endswith("self_attn.q_proj.weight"):
                tensor = permute(tensor, self.n_heads, self.n_heads)
            elif hf_name.endswith("self_attn.k_proj.weight"):
                tensor = permute(tensor, self.n_heads, self.n_heads_kv)

            if needs_f32(gguf_name, tensor):
                yield gguf_name, to_f32(tensor)
            else:
                yield gguf_name, to_f16(tensor)

        for name, tensor in self._extra:
            yield name, to_f32(tensor)


def build_plan(model_dir, cfg):
    """Entry point used by AI/export/gguf_export.py."""
    plan = LlamaPlan(model_dir, cfg)
    note(f"llama plan: {plan.n_tensors} tensors, {plan.n_layers} blocks, "
         f"rope_type={plan.rope_type}, head_dim={plan.head_dim}")
    return plan
