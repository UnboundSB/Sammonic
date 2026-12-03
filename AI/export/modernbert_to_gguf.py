# -*- coding: utf-8 -*-
"""
ModernBERT (the discriminator, D) -> GGUF.

    python AI/export/gguf_export.py convert --arch modern-bert \
        --model D:\\sammonic-models\\rasbt--ai-text-detector-modernbert \
        --out D:\\gguf_test\\ours_d.gguf

WHAT THIS MODEL IS
------------------
D is a bidirectional encoder, architecturally independent of G. It is not a
smaller G: it sees the whole (prior paragraph, candidate section) pair in
one forward pass and emits a single scalar.

THE OUTPUT IS A RAW LOGIT
-------------------------
transformers' `ModernBertForSequenceClassification` returns
`self.classifier(hidden_states)` -- a plain linear projection, NO softmax
and NO sigmoid. llama.cpp agrees: its `llama-graph.cpp` applies softmax in
the RANK pooling branch ONLY for LLM_ARCH_QWEN3/QWEN3VL, so modern-bert
returns the raw `cls_out` projection.

`sigmoid(logit)` is the probability, and the chain applies sigmoid at the
decision point. Both sides agree, which is the important part.

THE TENSOR MAP (the part that is easy to get wrong)
---------------------------------------------------
    model.embeddings.tok_embeddings.weight -> token_embd.weight
    model.embeddings.norm.weight           -> token_embd_norm.weight
    model.final_norm.weight                -> output_norm.weight
    model.layers.N.attn.Wqkv.weight        -> blk.N.attn_qkv.weight
    model.layers.N.attn.Wo.weight          -> blk.N.attn_output.weight
    model.layers.N.attn_norm.weight        -> blk.N.attn_norm.weight
    model.layers.N.mlp.Wi.weight           -> blk.N.ffn_up.weight
    model.layers.N.mlp.Wo.weight           -> blk.N.ffn_down.weight
    model.layers.N.mlp_norm.weight         -> blk.N.ffn_norm.weight
    head.dense.weight                      -> cls.weight
    head.norm.weight                       -> cls.norm.weight
    classifier.weight                      -> cls.output.weight
    classifier.bias                        -> cls.output.bias

Three traps in there, all of which produce a file that loads fine and
scores nonsense:

1. NO TRANSPOSE. GGUF stores ggml "ne" dimensions, which are the reverse
   of numpy's C-order shape, but the DATA stays in C-order. So a HF Linear
   weight [out, in] is written unchanged.

2. `head.norm.weight` maps to `cls.norm.weight`, NOT `cls_norm.weight`.
   And `model.embeddings.norm.weight` maps to `token_embd_norm.weight`,
   NOT `output_norm`. Swapping the two norms swaps the embedding LayerNorm
   with the final LayerNorm -- the model still runs, and is subtly wrong.

3. Layer 0 has NO `attn_norm`. llama.cpp marks it TENSOR_NOT_REQUIRED and
   uses the identity there, so the checkpoint simply does not contain it.
   Writing one would be harmless but would not match the reference.

THE CLASSIFIER HEAD
-------------------
llama.cpp DROPS the head when the labels look like AutoConfig's dummy
placeholders:

    if len(cls_out_labels) == 2 and cls_out_labels[0] == "LABEL_0":
        cls_out_labels = None

Measured: {'0':'LABEL_0','1':'LABEL_1'} -> head exported: False  BAD
          {'0':'score'}                  -> head exported: True
          {'0':'LABEL_0'}                -> head exported: True

A headless discriminator scores nothing at all, so this converter REFUSES
to silently drop a head that the checkpoint actually has. If you are
exporting D, set `config.id2label = {"0": "score"}` before exporting.
"""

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

ARCH = "modern-bert"

# Pooling types, matching gguf.PoolingType.
POOLING_MEAN = 1
POOLING_CLS = 2


def _rope_theta(cfg, section):
    """Read a rope theta out of ModernBERT's `rope_parameters`.

    ModernBERT nests its rope config:
        "rope_parameters": {
            "full_attention":   {"rope_theta": 160000.0, "rope_type": "default"},
            "sliding_attention":{"rope_theta": 10000.0,  "rope_type": "default"}
        }
    Older checkpoints use a flat `rope_scaling` dict instead.
    """
    rp = cfg.get("rope_parameters") or cfg.get("rope_scaling") or {}
    if isinstance(rp, dict):
        sub = rp.get(section)
        if isinstance(sub, dict):
            theta = sub.get("rope_theta")
            if theta is not None:
                return float(theta)
        if section == "full_attention":
            theta = rp.get("rope_theta")
            if theta is not None:
                return float(theta)
    return None


def classifier_labels(cfg):
    """Return the classifier's output labels, or None if the head is dropped.

    Mirrors llama.cpp's BertModel.__init__ exactly, including the dummy-label
    drop rule. Returns None when the head would not be exported.
    """
    id2label = cfg.get("id2label")
    if not id2label:
        return None
    labels = [v for _k, v in sorted(id2label.items(), key=lambda kv: int(kv[0]))]
    if len(labels) == 2 and labels[0] == "LABEL_0":
        return None
    return labels


class ModernBertPlan:
    """The concrete plan for exporting one ModernBERT checkpoint."""

    ARCH = ARCH

    def __init__(self, model_dir, cfg):
        self.model_dir = Path(model_dir)
        self.cfg = cfg

        self.vocab_size = int(cfg["vocab_size"])
        self.n_layers = int(cfg["num_hidden_layers"])
        self.hidden_size = int(cfg["hidden_size"])
        self.intermediate_size = int(cfg["intermediate_size"])
        self.n_heads = int(cfg["num_attention_heads"])
        self.context_length = int(cfg.get("max_position_embeddings", 8192))
        self.local_attention = int(cfg.get("local_attention", 128))
        self.global_attn_every_n = cfg.get("global_attn_every_n_layers")

        self.norm_eps = float(cfg.get("norm_eps",
                                      cfg.get("layer_norm_eps", 1e-5)))
        self.layer_norm_eps = float(cfg.get("layer_norm_eps", 1e-5))
        self.hidden_activation = cfg.get("hidden_activation", "gelu")
        self.classifier_pooling = cfg.get("classifier_pooling", "mean")
        self.classifier_activation = cfg.get("classifier_activation", "gelu")

        self.rope_freq_base = _rope_theta(cfg, "full_attention")
        self.rope_freq_base_swa = _rope_theta(cfg, "sliding_attention")

        self.labels = classifier_labels(cfg)

        # Which HF tensors exist. The classifier head is optional (a
        # MaskedLM checkpoint has none), but if it exists AND the labels
        # look like dummy placeholders we must not silently drop it.
        self.available = set(list_tensor_names(self.model_dir))
        shapes = list_tensor_shapes(self.model_dir)
        self.param_count = count_parameters(shapes)
        self.has_classifier = "classifier.weight" in self.available
        if self.has_classifier and self.labels is None:
            raise ExportError(
                "this checkpoint HAS a classifier head, but its id2label "
                f"({self.cfg.get('id2label')!r}) is the dummy pair that "
                "llama.cpp drops -- exporting it would produce a "
                "headless discriminator that scores nothing.\n"
                "Set config.id2label to a single real label, e.g. "
                '{"0": "score"}, and export again.')

        self.spec = self._build_spec()

    # ------------------------------------------------------------------ spec
    def _build_spec(self):
        """The ordered list of (gguf_name, hf_name) pairs to write."""
        spec = [
            ("token_embd.weight", "model.embeddings.tok_embeddings.weight"),
            ("token_embd_norm.weight", "model.embeddings.norm.weight"),
            ("output_norm.weight", "model.final_norm.weight"),
        ]

        for i in range(self.n_layers):
            prefix = f"model.layers.{i}."
            block = f"blk.{i}."
            # Layer 0 has no attn_norm: llama.cpp uses the identity there.
            if f"{prefix}attn_norm.weight" in self.available:
                spec.append((f"{block}attn_norm.weight",
                             f"{prefix}attn_norm.weight"))
            spec.append((f"{block}attn_qkv.weight",
                         f"{prefix}attn.Wqkv.weight"))
            spec.append((f"{block}attn_output.weight",
                         f"{prefix}attn.Wo.weight"))
            spec.append((f"{block}ffn_norm.weight",
                         f"{prefix}mlp_norm.weight"))
            spec.append((f"{block}ffn_up.weight", f"{prefix}mlp.Wi.weight"))
            spec.append((f"{block}ffn_down.weight", f"{prefix}mlp.Wo.weight"))

        spec.append(("cls.weight", "head.dense.weight"))
        spec.append(("cls.norm.weight", "head.norm.weight"))

        if self.has_classifier and self.labels:
            spec.append(("cls.output.weight", "classifier.weight"))
            if "classifier.bias" in self.available:
                spec.append(("cls.output.bias", "classifier.bias"))

        return spec

    @property
    def n_tensors(self):
        return len(self.spec)

    # ------------------------------------------------------------- describe
    def describe(self):
        return {
            "architecture": ARCH,
            "blocks": self.n_layers,
            "embedding_length": self.hidden_size,
            "feed_forward_length": self.intermediate_size,
            "head_count": self.n_heads,
            "context_length": self.context_length,
            "vocab_size": self.vocab_size,
            "sliding_window": self.local_attention,
            "classifier_pooling": self.classifier_pooling,
            "classifier_activation": self.classifier_activation,
            "classifier_labels": self.labels,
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
        writer.add_causal_attention(False)
        writer.add_sliding_window(self.local_attention)
        if self.global_attn_every_n is not None:
            writer.add_sliding_window_pattern(int(self.global_attn_every_n))
        writer.add_layer_norm_rms_eps(self.norm_eps)
        writer.add_layer_norm_eps(self.layer_norm_eps)

        if self.rope_freq_base is not None:
            writer.add_rope_freq_base(self.rope_freq_base)
        if self.rope_freq_base_swa is not None:
            writer.add_rope_freq_base_swa(self.rope_freq_base_swa)

        # ModernBERT has no rope scaling at all. llama.cpp writes the key
        # explicitly as "none" -- its loader requires the key to be present.
        writer.add_rope_scaling_type(_rope_scaling_none())

        # The FFN activation: ModernBERT's base model uses GELU (-> GeGLU);
        # some derivatives (IBM Granite) use SiLU (-> SwiGLU). Persisting it
        # lets llama.cpp's graph pick the matching activation.
        writer.add_hidden_act(self.hidden_activation)

        # The classifier's pooling and activation. These are DIFFERENT keys
        # from the generic `{arch}.pooling_type`; only the `.classifier.`
        # one drives the classification head.
        if self.classifier_pooling == "mean":
            writer.add_classifier_pooling_type(POOLING_MEAN)
        elif self.classifier_pooling == "cls":
            writer.add_classifier_pooling_type(POOLING_CLS)
        else:
            raise ExportError(
                f"unsupported classifier_pooling {self.classifier_pooling!r} "
                "(llama.cpp supports only 'mean' and 'cls')")

        if self.classifier_activation not in ("gelu", "silu", "tanh"):
            raise ExportError(
                f"unsupported classifier_activation "
                f"{self.classifier_activation!r} "
                "(llama.cpp supports only 'gelu', 'silu' and 'tanh')")
        writer.add_classifier_activation(self.classifier_activation)

        if self.labels:
            writer.add_classifier_output_labels(self.labels)

    # --------------------------------------------------------------- tensors
    def iter_tensors(self):
        """Yield (gguf_name, numpy_array) in write order."""
        wanted = {hf: gguf for gguf, hf in self.spec}
        for hf_name, tensor in iter_tensors(self.model_dir, wanted):
            gguf_name = wanted[hf_name]
            array = tensor
            if needs_f32(gguf_name, array):
                yield gguf_name, to_f32(array)
            else:
                yield gguf_name, to_f16(array)


def _rope_scaling_none():
    """gguf.RopeScalingType.NONE, resolved lazily so the import is local."""
    from gguf.constants import RopeScalingType
    return RopeScalingType.NONE


def build_plan(model_dir, cfg):
    """Entry point used by AI/export/gguf_export.py."""
    plan = ModernBertPlan(model_dir, cfg)
    note(f"modern-bert plan: {plan.n_tensors} tensors, "
         f"{plan.n_layers} blocks, labels={plan.labels}")
    return plan
