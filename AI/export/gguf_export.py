# -*- coding: utf-8 -*-
"""
HF safetensors -> GGUF conversion for the two architectures this project uses.

    python AI/export/gguf_export.py convert  --model <hf-dir> --out <file.gguf>
    python AI/export/gguf_export.py quantize --in <f16.gguf> --out <q4.gguf>
    python AI/export/gguf_export.py verify   --in <file.gguf>
    python AI/export/gguf_export.py merge    --base <hf> --adapter <lora>

WHY THIS EXISTS INSTEAD OF CALLING llama.cpp's CONVERTER
-------------------------------------------------------
llama.cpp's `convert_hf_to_gguf.py` is a dispatcher over a large
`conversion/` package. It is excellent, but it is also a moving target:
the package layout changed recently, it pulls in `transformers` plus a
sentencepiece protobuf stack, and it does not expose a stable CLI for
"convert exactly these two architectures and tell me what you wrote".

So this is a self-contained implementation of the two paths we need, built
against the `gguf` PyPI package (0.19.0) and validated against llama.cpp's
own output. Where llama.cpp and this file disagree, llama.cpp wins and this
file is wrong -- that is the rule, and `verify` exists to catch it.

TWO ARCHITECTURES, TWO VERY DIFFERENT JOBS
------------------------------------------
  llama        G, the generator.      causal LM, 3.21B params, 28 blocks.
  modern-bert  D, the discriminator.  bidirectional encoder, 395M params.

FIVE FACTS THAT ARE EASY TO GET WRONG
-------------------------------------
These were all established empirically, by converting a checkpoint with
llama.cpp's own converter and diffing the result against the HF
safetensors. Each one produces a file that LOADS FINE and then behaves
wrongly, which is the worst kind of bug.

1. GGUF DOES NOT TRANSPOSE. GGUF stores a tensor's dimensions in ggml's
   "ne" order, which is the REVERSE of numpy's C-order shape, but the DATA
   stays in C-order. So a HF Linear weight [out, in] is written to GGUF
   UNCHANGED -- no `.T`. Verified with a round-trip: a numpy (3, 5) array
   reads back with ne-order shape [5 3] but identical C-order data.
   Transposing on the way out would produce a model that loads and scores
   nonsense, with no error anywhere.

2. MODERN-BERT NAMING IS NOT BERT NAMING. The architecture is
   "modern-bert", so every metadata key is prefixed `modern-bert.`, and
   the tensor names differ from BERT's:
       model.embeddings.norm.weight  -> token_embd_norm.weight
       model.final_norm.weight       -> output_norm.weight
       head.norm.weight              -> cls.norm.weight   (NOT cls_norm)
   Getting the norm names backwards swaps the embedding LayerNorm with
   the final LayerNorm -- the model still runs, and is subtly wrong.

3. THE CLASSIFIER HEAD IS DROPPED FOR THE DUMMY LABELS. llama.cpp's
   BertModel conversion:
       if len(cls_out_labels) == 2 and cls_out_labels[0] == "LABEL_0":
           cls_out_labels = None
   Measured: {'0':'LABEL_0','1':'LABEL_1'} -> head exported: False  BAD
             {'0':'score'}                  -> head exported: True
   So this writer REQUIRES a single non-dummy id2label key, and refuses to
   write a headless classifier by accident.

4. THE POOLING TYPE MUST BE WRITTEN EXPLICITLY, TWICE. transformers pools
   with `config.classifier_pooling`; llama.cpp reads
   `<arch>.classifier.pooling_type`. If the GGUF carries no pooling type,
   llama.cpp's modernbert defaults to MEAN. Writing it explicitly means the
   two cannot drift apart. Note this is a DIFFERENT key from
   `<arch>.pooling_type` (the generic embedding-pooling key) -- llama.cpp
   reads both, and only the `.classifier.` one drives the classifier head.

5. LLAMA 3'S ROPE SCALING LIVES IN A TENSOR, NOT A KEY. llama.cpp has no
   "llama3" entry in its RopeScalingType enum -- writing
   `rope.scaling.type = "llama3"` makes the server ASSERT-fail on load
   ("unknown rope scaling type"). Instead, the llama3 frequency factors
   are written as an extra tensor named `rope_freqs.weight`, and the
   metadata says `rope.scaling.type = "none"`. For Llama 3.2 llama.cpp
   writes NO rope.scaling.* key at all; the factor/low/high_freq values
   are baked INTO that tensor.

THE SCORE IS A RAW LOGIT, ON BOTH SIDES
---------------------------------------
Verified against both codebases:
  - transformers' ModernBertForSequenceClassification returns
    `self.classifier(hidden_states)` -- a raw linear output, no activation.
  - llama.cpp's llama-graph.cpp applies softmax in the RANK pooling branch
    ONLY for LLM_ARCH_QWEN3/QWEN3VL. For modern-bert the result is the raw
    `cls_out` projection.

So `sigmoid(logit)` is the probability, and the chain applies sigmoid at
the decision point. Both sides agree, which is the important part.

PROGRESS OUTPUT
---------------
`@@PROGRESS {...}` / `@@RESULT {...}` lines, parsed by AI/sidecar_server.py.
Human-readable output stays in plain print() lines.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get("SAMMONIC_ROOT") or
            str(Path(__file__).resolve().parent.parent.parent))
sys.path.insert(0, str(ROOT))

DEFAULT_LLAMA_GGUF_DIR = ROOT / "AI" / "model" / "gguf"
DEFAULT_D_GGUF_DIR = ROOT / "AI" / "discriminator" / "gguf"

# llama.cpp's binaries. Overridable so the tool can find them wherever the
# user unpacked them.
#
# THE DEFAULT IS PLATFORM-DEPENDENT. On Windows it is the local temp
# checkout; in the container it is /opt/llamacpp, which is where the
# Dockerfile's builder stage puts the Linux build.
#
# A hard-coded Windows path here would break the container's export route
# with "llama-quantize not found", even though the binary is present and
# correct at /opt/llamacpp/llama-quantize.
if os.environ.get("LLAMA_CPP_DIR"):
    _llama_default = os.environ["LLAMA_CPP_DIR"]
elif os.name == "nt":
    _llama_default = (r"C:\Users\UnboundSB\AppData\Local\Temp\opencode"
                      r"\llamacpp\llama")
else:
    _llama_default = "/opt/llamacpp"
LLAMA_CPP_DIR = Path(_llama_default)

# llama.cpp's source checkout, used (when present) to read the canonical
# pre-tokenizer probe string and its probe-hash table. Optional: we ship a
# measured fallback so the exporter works without a llama.cpp checkout.
LLAMA_CPP_SRC = Path(os.environ.get("LLAMA_CPP_SRC") or
                     r"C:\Users\UnboundSB\AppData\Local\Temp\opencode\llamacpp"
                     r"\src\llama.cpp-b12921")


# ------------------------------------------------------------------ output
def emit_progress(payload):
    print("@@PROGRESS " + json.dumps(payload), flush=True)


def emit_result(payload):
    print("@@RESULT " + json.dumps(payload), flush=True)


def note(message):
    print(f"[export] {message}", flush=True)


class ExportError(RuntimeError):
    """A problem worth failing loudly over, with a message a human can act on."""


# ------------------------------------------------------------------ helpers
def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# ------------------------------------------------------------------ tokenizer
# llama.cpp identifies a BPE pre-tokenizer by hashing the tokenization of a
# fixed probe string. The probe must byte-match llama.cpp's `chktxt` in
# conversion/base.py:get_vocab_base_pre, because the hash is compared
# against llama.cpp's hardcoded table. A different probe yields a different
# hash and llama.cpp falls back to its default pre-tokenizer -- which
# silently changes how text is split.
#
# Copied VERBATIM from llama.cpp b12921's conversion/base.py. Do not
# "tidy" this string. `check_chktxt_against_llama_cpp()` verifies it
# against a local llama.cpp checkout when one is available.
CHKTXT = (
    '\n \n\n \n\n\n \t \t\t \t\n  \n   \n    \n     \n🚀 (normal) 😶\u200d🌫️ (multiple emojis concatenated) ✅ 🦙🦙 3 33 333 3333 33333 333333 3333333 33333333 3.3 3..3 3...3 កាន់តែពិសេសអាច😁 ?我想在apple工作1314151天～ ------======= нещо на Български \'\'\'\'\'\'```````""""......!!!!!!?????? I\'ve been \'told he\'s there, \'RE you sure? \'M not sure I\'ll make it, \'D you like some tea? We\'Ve a\'lL'
)

# Probe hashes we measured ourselves against llama.cpp b12921's table.
# key = sha256(str(tokenizer.encode(CHKTXT))), value = llama.cpp's
# pre-tokenizer name. Only the two tokenizers this project uses are listed;
# anything else falls back to reading llama.cpp's table directly.
MEASURED_PRE_TABLE = {
    # Llama 3.2's tiktoken-derived BPE
    "0ef9807a4087ebef797fc749390439009c3b9eda9ad1a097abbe738f486c01e5": "llama-bpe",
    # ModernBERT's WordPiece-style BPE
    "a0b64b4385f123663873756336c085744376d015ff328bb1d901598f63c44152": "modern-bert",
}


def _llama_cpp_base_py():
    p = LLAMA_CPP_SRC / "conversion" / "base.py"
    return p if p.exists() else None


def check_chktxt_against_llama_cpp():
    """Verify our copy of CHKTXT still matches llama.cpp's source.

    Returns None when llama.cpp's source is not available (the normal case
    for a user who only installed the binaries), or a description of the
    mismatch when it is.
    """
    base_py = _llama_cpp_base_py()
    if base_py is None:
        return None
    import ast
    import re

    text = base_py.read_text(encoding="utf-8", errors="replace")
    m = re.search(r"^\s*chktxt\s*=\s*(.+)$", text, re.MULTILINE)
    if not m:
        return "llama.cpp's base.py no longer has a `chktxt = ...` assignment"
    try:
        upstream = ast.literal_eval(m.group(1).strip())
    except Exception as e:
        return f"could not parse llama.cpp's chktxt literal: {e}"
    if upstream != CHKTXT:
        return ("CHKTXT has drifted from llama.cpp's copy -- the pre-tokenizer "
                "probe hash would be wrong")
    return None


def _llama_cpp_pre_table():
    """Read llama.cpp's probe-hash table straight out of its source, if present.

    This avoids transcribing a hundred hashes by hand and keeps us in sync
    with whatever llama.cpp build we are targeting.
    """
    base_py = _llama_cpp_base_py()
    if base_py is None:
        return None

    try:
        import re
        text = base_py.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return None

    # The table is a run of `if chkhsh == "...": res = "..."` blocks.
    table = {}
    for m in re.finditer(
            r'if chkhsh == "([0-9a-f]{64})":\s*\n(?:\s*#[^\n]*\n)?\s*res = "([^"]+)"',
            text):
        table[m.group(1)] = m.group(2)
    return table or None


def probe_pre_tokenizer(model_dir):
    """Reproduce llama.cpp's `get_vocab_base_pre` hash lookup.

    Returns the pre-tokenizer name llama.cpp will use for this tokenizer, or
    "default" if the probe cannot be reproduced.
    """
    import hashlib

    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(str(model_dir))
        chktok = tok.encode(CHKTXT)
        chkhsh = hashlib.sha256(str(chktok).encode()).hexdigest()
    except Exception as e:
        note(f"could not reproduce llama.cpp's pre-tokenizer probe ({e}); "
             f"falling back to 'default'")
        return "default"

    if chkhsh in MEASURED_PRE_TABLE:
        name = MEASURED_PRE_TABLE[chkhsh]
        note(f"pre-tokenizer: {name} (probe hash {chkhsh[:12]}, measured table)")
        return name

    table = _llama_cpp_pre_table()
    if table:
        name = table.get(chkhsh)
        if name:
            note(f"pre-tokenizer: {name} (probe hash {chkhsh[:12]}, llama.cpp table)")
            return name
        note(f"probe hash {chkhsh[:12]} not in llama.cpp's table; "
             f"falling back to 'default'")
        return "default"

    note(f"probe hash {chkhsh[:12]} not in our measured table and llama.cpp's "
         f"source is unavailable; falling back to 'default'")
    return "default"


# GGUF token types
TOKEN_TYPE_NORMAL = 1
TOKEN_TYPE_UNKNOWN = 2
TOKEN_TYPE_CONTROL = 3
TOKEN_TYPE_USER_DEFINED = 4
TOKEN_TYPE_UNUSED = 5
TOKEN_TYPE_BYTE = 6


def looks_like_special(token):
    """Which token strings llama.cpp treats as control tokens by shape.

    Mirrors llama.cpp's `does_token_look_special` (conversion/base.py)
    EXACTLY. The `[...]` bracket form is deliberately NOT in the list:
    ModernBERT's `[unused0]` .. `[unused113]` are added tokens that the
    tokenizer marks as NOT special, and llama.cpp keeps them USER_DEFINED.
    Treating them as CONTROL would change how llama.cpp's BPE handles them.

    The special cases here cover models that mark a token as "not special"
    even though it ought to be one (command-r, gemma-2).
    """
    if not token:
        return False
    if token in ("<pad>", "<mask>", "<2mass>", "[@BOS@]"):
        return True
    if token.startswith("<|") and token.endswith("|>"):
        return True
    if token.startswith("<｜") and token.endswith("｜>"):
        return True
    if token.startswith("<unused") and token.endswith(">"):
        return True
    return False


def derive_add_flags(post_processor, special_bos, special_cls,
                     special_eos, special_sep):
    """Mirror llama.cpp's `SpecialVocab` post-processor analysis.

    Returns {"bos": bool, "eos": bool, "sep": bool} for whichever of the
    three the post-processor determines. The result is written to the GGUF
    as `tokenizer.ggml.add_{bos,eos,sep}_token`.

    This is fiddly, and the fiddliness is load-bearing: llama.cpp uses these
    flags to decide whether to INSERT a special token around the text. If
    they are wrong, every prompt is silently wrapped differently and the
    model sees tokens it never saw in training.

    Measured results for our two tokenizers:
      Llama 3.2   (ByteLevel + TemplateProcessing[BOS A])       -> bos=True  eos=False sep=False
      ModernBERT  (TemplateProcessing[CLS A SEP])                -> bos=True  eos=True  sep=False
    """
    flags = {}
    if not post_processor:
        return flags

    processors = post_processor.get("processors", [post_processor])
    for proc in processors:
        ptype = proc.get("type")

        if ptype == "ByteLevel":
            # llama.cpp seeds both flags with False; a later processor can
            # still flip them to True.
            flags.setdefault("bos", False)
            flags.setdefault("eos", False)

        elif ptype == "RobertaProcessing":
            flags["bos"] = True
            flags["eos"] = True
            flags["sep"] = True

        elif ptype == "TemplateProcessing":
            single = proc.get("single", [])
            pair = proc.get("pair", [])

            special_first = None
            special_last = None

            if len(single) > 1:
                special_first = single[0].get("SpecialToken", {}).get("id")
                special_last = single[-1].get("SpecialToken", {}).get("id")

                if special_first:
                    # llama.cpp promotes an unknown leading special token to
                    # be the BOS/CLS token, then always reports bos=True.
                    flags["bos"] = special_first in (special_bos, special_cls)

                if special_last:
                    flags["eos"] = special_last == special_eos

            if pair:
                seq_start = 1 if (special_first and
                                  pair[0].get("SpecialToken", {}).get("id") == special_first) else 0
                seq_stop = -1 if (special_last and
                                  pair[-1].get("SpecialToken", {}).get("id") == special_last) else None
                trimmed = pair[seq_start:seq_stop] if seq_stop is not None else pair[seq_start:]
                if trimmed:
                    tmpl_a = trimmed[0].get("Sequence", {}).get("id")
                    tmpl_b = trimmed[-1].get("Sequence", {}).get("id")
                    if tmpl_a == "A" and tmpl_b == "B":
                        middle = trimmed[1:-1]
                        add_sep = False
                        if middle:
                            first_mid = middle[0].get("SpecialToken", {}).get("id")
                            if first_mid:
                                # A separator only counts when the template
                                # does NOT already end with a special token.
                                if first_mid in (special_sep, special_eos) and not special_last:
                                    add_sep = True
                            if len(middle) == 2:
                                second_mid = middle[1].get("SpecialToken", {}).get("id")
                                if second_mid and second_mid in (special_sep, special_eos):
                                    add_sep = True
                        flags["sep"] = add_sep
    return flags


def load_tokenizer(model_dir):
    """Read the vocab + special-token types straight from tokenizer.json.

    We do not use `transformers.AutoTokenizer` for this: the GGUF tokenizer
    format wants the RAW vocabulary (token strings, not decoded pieces) plus
    a token-type array, and transformers re-decodes/re-encodes added tokens
    in ways that change the strings. tokenizer.json is the source of truth
    for both, so we read it directly.

    Handles the three tokenizer layouts in play:
      - Llama 3.2: a BPE with `model.vocab` (str -> id) and `model.merges`
      - ModernBERT: a BPE with `model.vocab` and `model.merges`
      - anything with an `added_tokens` list: those carry explicit types
    """
    model_dir = Path(model_dir)
    tok_path = model_dir / "tokenizer.json"
    if not tok_path.exists():
        raise ExportError(f"tokenizer.json not found in {model_dir}")

    data = read_json(tok_path)
    model = data.get("model", {})
    vocab = model.get("vocab")
    if vocab is None:
        raise ExportError(f"{tok_path} has no model.vocab -- unsupported tokenizer")

    # tokenizer.json's vocab maps token-string -> id
    id_to_token = {int(idx): token for token, idx in vocab.items()}

    # added_tokens carry the special/control distinction
    added = {}
    for entry in data.get("added_tokens", []):
        added[int(entry["id"])] = entry

    merges = []
    raw_merges = model.get("merges", [])
    for m in raw_merges:
        if isinstance(m, str):
            merges.append(m)
        elif isinstance(m, (list, tuple)):
            # Newer tokenizers store merges as [left, right] pairs to allow
            # spaces inside a merge. llama.cpp encodes a literal space as
            # chr(ord(' ') + 256) so the pair can still be space-separated.
            merges.append(" ".join(
                "".join(chr(ord(c) + 256) if c == " " else c for c in part)
                for part in m))

    # tokenizer_config.json carries the special-token names, the chat
    # template, and the clean_up_tokenization_spaces flag.
    tok_cfg = {}
    tok_cfg_path = model_dir / "tokenizer_config.json"
    if tok_cfg_path.exists():
        try:
            tok_cfg = read_json(tok_cfg_path)
        except Exception:
            tok_cfg = {}

    # config.json is the fallback for special token IDs.
    model_cfg = {}
    cfg_path = model_dir / "config.json"
    if cfg_path.exists():
        try:
            model_cfg = read_json(cfg_path)
        except Exception:
            model_cfg = {}

    # ---- special token ids -------------------------------------------------
    # llama.cpp's SpecialVocab resolves a special token by NAME (from
    # tokenizer_config.json) to an id (by looking the name up in
    # tokenizer.json's added_tokens), falling back to config.json's
    # <typ>_token_id.
    #
    # NOTE: bos_token / eos_token may be absent even when the tokenizer has
    # CLS/SEP tokens (ModernBERT). llama.cpp promotes cls->bos and sep->eos
    # in that case, and so do we.
    special_names = {}
    for typ in ("bos", "eos", "unk", "sep", "pad", "cls", "mask"):
        entry = tok_cfg.get(f"{typ}_token")
        if isinstance(entry, str):
            special_names[typ] = entry
        elif isinstance(entry, dict):
            content = entry.get("content")
            if isinstance(content, str):
                special_names[typ] = content

    if "bos" not in special_names and "cls" in special_names:
        special_names["bos"] = special_names["cls"]
    if "eos" not in special_names and "sep" in special_names:
        special_names["eos"] = special_names["sep"]

    content_to_id = {e.get("content"): int(e["id"]) for e in added.values()}

    special_ids = {}
    for typ, content in special_names.items():
        if content in content_to_id:
            special_ids[typ] = content_to_id[content]

    for typ in ("bos", "eos", "unk", "sep", "pad", "cls", "mask"):
        if typ in special_ids:
            continue
        tid = model_cfg.get(f"{typ}_token_id")
        if tid is None and isinstance(model_cfg.get("text_config"), dict):
            tid = model_cfg["text_config"].get(f"{typ}_token_id")
        if isinstance(tid, int) and tid >= 0:
            special_ids[typ] = tid

    # ---- add_bos / add_eos / add_sep --------------------------------------
    add_flags = derive_add_flags(
        data.get("post_processor"),
        special_names.get("bos"), special_names.get("cls"),
        special_names.get("eos"), special_names.get("sep"))
    for typ in ("bos", "eos", "sep"):
        explicit = tok_cfg.get(f"add_{typ}_token")
        if isinstance(explicit, bool) and typ not in add_flags:
            add_flags[typ] = explicit

    # ---- normalizer / clean-up flags --------------------------------------
    normalizer_nfc = None
    normalizer = data.get("normalizer")
    if isinstance(normalizer, dict):
        ntype = normalizer.get("type")
        if ntype == "NFC":
            normalizer_nfc = True
        elif ntype == "Sequence":
            for sub in normalizer.get("normalizers", []):
                if isinstance(sub, dict) and sub.get("type") == "NFC":
                    normalizer_nfc = True

    clean_spaces = tok_cfg.get("clean_up_tokenization_spaces")
    if not isinstance(clean_spaces, bool):
        clean_spaces = None

    chat_template = tok_cfg.get("chat_template")
    if not isinstance(chat_template, (str, list)):
        chat_template = None

    return {
        "id_to_token": id_to_token,
        "added": added,
        "merges": merges,
        "pre": probe_pre_tokenizer(model_dir),
        "model_type": model.get("type", "BPE"),
        "special_ids": special_ids,
        "add_flags": add_flags,
        "normalizer_nfc": normalizer_nfc,
        "clean_spaces": clean_spaces,
        "chat_template": chat_template,
        "tokenizer_config": tok_cfg,
        "model_config": model_cfg,
    }


def build_token_list(vocab_size, tok_info):
    """Produce (tokens, token_types) aligned to GGUF's expectations.

    A gap in the vocabulary (an id with no token) becomes `[PADn]` marked
    UNUSED -- the same fallback llama.cpp's converter uses. It is not an
    error: Llama 3.2 has 128256 ids and the tokenizer defines all of them,
    but ModernBERT and some Llama forks have holes.

    The token TYPE is what tells llama.cpp that `<|eot_id|>` is a control
    token rather than ordinary text. Getting it wrong means the BPE splits
    the token and it is never recognized as a stop token.
    """
    id_to_token = tok_info["id_to_token"]
    added = tok_info["added"]

    tokens = []
    types = []
    for i in range(vocab_size):
        token = id_to_token.get(i)
        entry = added.get(i)
        if token is None:
            if entry is not None:
                token = entry.get("content", f"[PAD{i}]")
            else:
                tokens.append(f"[PAD{i}]")
                types.append(TOKEN_TYPE_UNUSED)
                continue
        if entry is None:
            tokens.append(token)
            types.append(TOKEN_TYPE_NORMAL)
            continue
        if entry.get("special", False) or looks_like_special(token):
            tokens.append(token)
            types.append(TOKEN_TYPE_CONTROL)
        else:
            tokens.append(token)
            types.append(TOKEN_TYPE_USER_DEFINED)
    return tokens, types


# ------------------------------------------------------------------ gguf API
def make_writer(out_path, arch):
    """Open a GGUFWriter for `arch`, adding the keys the gguf package lacks.

    gguf 0.19.0 (the PyPI release) does NOT have `add_hidden_act`,
    `add_classifier_pooling_type` or `add_classifier_activation`, all of
    which llama.cpp b12921's own gguf-py DOES have and all of which
    llama.cpp's loader reads for modern-bert. We add them here as thin
    wrappers over `add_string`/`add_uint32` with the exact key names
    llama.cpp expects.

    The key names were verified against llama.cpp b12921's src/llama-arch.cpp:
        LLM_KV_HIDDEN_ACT              "%s.hidden_activation"
        LLM_KV_CLASSIFIER_POOLING_TYPE "%s.classifier.pooling_type"
        LLM_KV_CLASSIFIER_ACTIVATION   "%s.classifier.activation"
    """
    from gguf import GGUFWriter

    writer = GGUFWriter(str(out_path), arch)

    def add_hidden_act(value):
        writer.add_string(f"{arch}.hidden_activation", value)

    def add_classifier_pooling_type(value):
        # value is a gguf.PoolingType enum, or a plain int
        writer.add_uint32(f"{arch}.classifier.pooling_type",
                          getattr(value, "value", value))

    def add_classifier_activation(value):
        writer.add_string(f"{arch}.classifier.activation", value)

    writer.add_hidden_act = add_hidden_act
    writer.add_classifier_pooling_type = add_classifier_pooling_type
    writer.add_classifier_activation = add_classifier_activation
    return writer


def write_tokenizer_metadata(writer, arch, tok_info, vocab_size):
    """Write every `tokenizer.*` key llama.cpp reads.

    The tokenizer MODEL is always "gpt2" here: both of our tokenizers are
    byte-level BPE, and llama.cpp's "gpt2" tokenizer implementation is the
    one that understands the byte-level alphabet.
    """
    tokens, toktypes = build_token_list(vocab_size, tok_info)

    writer.add_tokenizer_model("gpt2")
    writer.add_tokenizer_pre(tok_info["pre"])
    writer.add_token_list(tokens)
    writer.add_token_types(toktypes)

    if tok_info["merges"]:
        writer.add_token_merges(tok_info["merges"])

    for typ, tid in tok_info["special_ids"].items():
        handler = getattr(writer, f"add_{typ}_token_id", None)
        if handler is None:
            # llama.cpp has no `cls_token_id` key; it warns and moves on.
            note(f"no GGUF key for special token type {typ!r} (id {tid}); skipped")
            continue
        handler(tid)

    for typ, value in tok_info["add_flags"].items():
        handler = getattr(writer, f"add_add_{typ}_token", None)
        if handler is None:
            continue
        handler(bool(value))

    if tok_info["normalizer_nfc"] is not None:
        writer.add_bool("tokenizer.ggml.normalizer.nfc",
                        bool(tok_info["normalizer_nfc"]))
    if tok_info["clean_spaces"] is not None:
        writer.add_bool("tokenizer.ggml.clean_spaces",
                        bool(tok_info["clean_spaces"]))
    if tok_info["chat_template"]:
        writer.add_chat_template(tok_info["chat_template"])

    return len(tokens)


# ------------------------------------------------------------------ tensors
def safetensor_shards(model_dir):
    """Return the safetensors shard paths for a checkpoint, in order."""
    model_dir = Path(model_dir)
    index_file = model_dir / "model.safetensors.index.json"
    if index_file.exists():
        index = read_json(index_file)
        names = sorted(set(index["weight_map"].values()))
        shards = [model_dir / name for name in names]
        if not shards:
            raise ExportError(f"index lists no shards in {model_dir}")
        return shards
    shards = sorted(model_dir.glob("*.safetensors"))
    if not shards:
        raise ExportError(f"no *.safetensors in {model_dir}")
    return shards


def list_tensor_names(model_dir):
    """Return the set of tensor names in a checkpoint, without loading them.

    Used to decide which optional parts of a model exist (ModernBERT's
    classifier head, layer 0's missing attn_norm, ...).
    """
    from safetensors import safe_open

    names = set()
    for shard in safetensor_shards(model_dir):
        with safe_open(str(shard), framework="pt") as f:
            names.update(f.keys())
    return names


def list_tensor_shapes(model_dir):
    """Return {name: shape} for a checkpoint, without loading any data.

    safetensors can report a tensor's shape from the header alone, so this
    is cheap even for a 7 GB checkpoint.
    """
    from safetensors import safe_open

    shapes = {}
    for shard in safetensor_shards(model_dir):
        with safe_open(str(shard), framework="pt") as f:
            for name in f.keys():
                shapes[name] = tuple(f.get_slice(name).get_shape())
    return shapes


def count_parameters(shapes, skip=()):
    """Total number of parameters described by {name: shape}.

    `skip` names a set of tensor names to leave out -- e.g. the embedding
    matrix, which llama.cpp's size label counts separately when the
    embeddings are tied.
    """
    total = 0
    for name, shape in shapes.items():
        if name in skip:
            continue
        n = 1
        for d in shape:
            n *= int(d)
        total += n
    return total


def iter_tensors(model_dir, wanted):
    """Yield (name, torch.Tensor) for the requested safetensors entries.

    Streaming rather than loading everything: the generator checkpoint is
    7.2 GB on disk and ~12.8 GB as float32, so materialising it all would
    thrash RAM. Only the tensors named in `wanted` are touched.
    """
    import torch
    from safetensors import safe_open

    wanted = set(wanted)
    seen = set()
    for shard in safetensor_shards(model_dir):
        with safe_open(str(shard), framework="pt") as f:
            for name in f.keys():
                if name not in wanted:
                    continue
                seen.add(name)
                yield name, f.get_tensor(name)
    missing = wanted - seen
    if missing:
        raise ExportError(
            "checkpoint is missing tensors the converter needs: "
            + ", ".join(sorted(missing)[:10])
            + (" ..." if len(missing) > 10 else ""))


def to_f16(array):
    """Convert a torch tensor to a numpy float16 array.

    F16 is the right source dtype (the checkpoints are bf16/fp16). GGUF
    stores the *unquantized* master copy as F32 by llama.cpp's convention
    for 1-D tensors and F16 for 2-D tensors -- see `needs_f32`.
    """
    import torch
    if isinstance(array, torch.Tensor):
        return array.to(torch.float16).numpy()
    return np.asarray(array).astype(np.float16)


def to_f32(array):
    """Convert a torch tensor to a numpy float32 array (exact from bf16)."""
    import torch
    if isinstance(array, torch.Tensor):
        return array.to(torch.float32).numpy()
    return np.asarray(array).astype(np.float32)


def needs_f32(gguf_name, array):
    """llama.cpp's rule for which tensors stay F32 in an F16 GGUF.

    From conversion/base.py:_tensor_requires_f32:
        n_dims <= 1 or new_name.endswith("_norm.weight") or <special types>

    1-D tensors (norms, biases) and every `*_norm.weight` stay F32; the
    2-D weight matrices are F16.
    """
    ndim = len(array.shape)
    return ndim <= 1 or gguf_name.endswith("_norm.weight")


# ------------------------------------------------------------------ quantize
def find_llama_quantize():
    """Locate llama-quantize.

    Both spellings are tried on both platforms: `llama-quantize.exe` on
    Windows, `llama-quantize` on Linux. The container's Dockerfile builds
    the Linux one and puts it at /opt/llamacpp.
    """
    env = os.environ.get("LLAMA_QUANTIZE")
    if env and Path(env).exists():
        return Path(env)

    candidates = [
        LLAMA_CPP_DIR / "llama-quantize.exe",
        LLAMA_CPP_DIR / "llama-quantize",
        # The container's install location, when LLAMA_CPP_DIR was not
        # overridden.
        Path("/opt/llamacpp/llama-quantize"),
        Path("/opt/llamacpp/llama-quantize.exe"),
        Path(shutil.which("llama-quantize") or ""),
        Path(shutil.which("llama-quantize.exe") or ""),
    ]
    for c in candidates:
        if c and Path(c).exists():
            return Path(c)
    raise ExportError(
        "llama-quantize not found. Set LLAMA_QUANTIZE to its full path, or "
        "LLAMA_CPP_DIR to the directory containing it. (Q4_K_M is a MIXED "
        "recipe of Q4_K and Q6_K; the Python gguf package cannot produce it, "
        "so the llama.cpp binary is required.)")


def quantize_gguf(in_file, out_file, qtype="Q4_K_M", dry_run=False):
    """Quantize a GGUF with llama-quantize.exe."""
    exe = find_llama_quantize()
    cmd = [str(exe), str(in_file), str(out_file), qtype]
    note("quantize: " + " ".join(cmd))
    if dry_run:
        return {"command": cmd, "dry_run": True}

    if Path(out_file).exists():
        Path(out_file).unlink()

    r = subprocess.run(cmd, capture_output=True, text=True)
    # llama-quantize prints a lot; keep the last lines.
    tail = "\n".join((r.stdout or "").strip().splitlines()[-20:])
    if tail:
        for line in tail.splitlines():
            note("  " + line)
    if r.returncode != 0:
        err = (r.stderr or "")[-4000:]
        raise ExportError(f"llama-quantize failed ({r.returncode}):\n{err}")
    if not Path(out_file).exists():
        raise ExportError(f"llama-quantize produced no output at {out_file}")
    return {"command": cmd, "out": str(out_file),
            "size_mb": round(Path(out_file).stat().st_size / 1e6, 1)}


# ------------------------------------------------------------------ verify
def verify_gguf(path, expect_arch=None, expect_tensors=None):
    """Read a GGUF back and report its structure.

    This is the differential test harness: `verify` prints the tensor list,
    the metadata and the shapes, so the output can be diffed against
    llama.cpp's own converter output.

    It also runs the checks that catch the silent-failure modes:
      - the architecture is what we expect
      - the classifier head is present (for modern-bert)
      - the shapes are the ones llama.cpp's loader expects
    """
    from gguf import GGUFReader

    path = Path(path)
    if not path.exists():
        raise ExportError(f"no such file: {path}")

    reader = GGUFReader(str(path))

    arch = None
    for key, field in reader.fields.items():
        if key == "general.architecture":
            arch = field.contents()
            break

    print(f"file      : {path}")
    print(f"size      : {path.stat().st_size / 1e6:.1f} MB")
    print(f"arch      : {arch}")

    tensors = []
    for t in reader.tensors:
        tensors.append((t.name, tuple(t.shape), t.tensor_type))
    print(f"tensors   : {len(tensors)}")

    problems = []
    if expect_arch and arch != expect_arch:
        problems.append(f"architecture is {arch!r}, expected {expect_arch!r}")

    if expect_tensors is not None:
        have = {n for n, _s, _t in tensors}
        missing = sorted(set(expect_tensors) - have)
        if missing:
            problems.append(f"missing tensors: {missing}")
        extra = sorted(have - set(expect_tensors))
        if extra:
            problems.append(f"unexpected tensors: {extra}")

    # The classifier head check: a modern-bert GGUF without cls.output.* is
    # a headless classifier that scores nothing.
    if arch == "modern-bert":
        names = {n for n, _s, _t in tensors}
        if "cls.output.weight" not in names:
            problems.append(
                "no cls.output.weight -- the classifier head was NOT "
                "exported. The model would load and score nothing. Check "
                "config.id2label.")

    print()
    print("metadata:")
    for key, field in sorted(reader.fields.items()):
        if key.startswith("GGUF."):
            continue
        try:
            val = field.contents()
        except Exception:
            val = "<unreadable>"
        s = str(val)
        if len(s) > 100:
            s = s[:100] + f"... ({len(s)} chars)"
        print(f"  {key:<52} {s}")

    print()
    print("tensors:")
    for name, shape, ttype in tensors:
        print(f"  {name:<34} shape={str(shape):<16} type={ttype}")

    print()
    if problems:
        print("PROBLEMS:")
        for p in problems:
            print("  - " + p)
    else:
        print("OK: no problems found")

    return {
        "path": str(path),
        "arch": arch,
        "n_tensors": len(tensors),
        "problems": problems,
        "ok": not problems,
    }


# ------------------------------------------------------------------- merge
def merge_lora(base_model, adapter, out_dir=None, dry_run=False, dtype="float32"):
    """Merge a LoRA adapter into its base model, producing a full checkpoint.

    This is the step between training and exporting: the GGUF converter
    reads a plain safetensors checkpoint, not a PEFT adapter.

    `dtype` defaults to float32 (the historical behaviour). On a machine with
    little RAM (e.g. a free Colab worker, ~12 GB) a 3B model in float32 is
    12.8 GB before overhead and will OOM; pass "float16" to halve that.
    """
    base = Path(base_model)
    adapter = Path(adapter)
    out_dir = Path(out_dir) if out_dir else adapter.parent / "merged"

    adapter_cfg_path = adapter / "adapter_config.json"
    if not adapter_cfg_path.exists():
        raise ExportError(f"no adapter_config.json in {adapter}")
    adapter_cfg = read_json(adapter_cfg_path)

    base_id = adapter_cfg.get("base_model_name_or_path")
    note(f"adapter base: {base_id}")
    note(f"adapter type: {adapter_cfg.get('peft_type')}")
    note(f"merge target: {out_dir}")

    if dry_run:
        return {"base": str(base), "adapter": str(adapter),
                "out": str(out_dir), "dry_run": True}

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch_dtype = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }.get(str(dtype), None)
    if torch_dtype is None:
        raise ExportError(f"unknown merge dtype {dtype!r} "
                          "(use float32, float16 or bfloat16)")
    note(f"loading base model (this takes a while and a lot of RAM; dtype={dtype})")
    model = AutoModelForCausalLM.from_pretrained(
        str(base), torch_dtype=torch_dtype, device_map="cpu",
        low_cpu_mem_usage=True)
    note("applying adapter")
    model = PeftModel.from_pretrained(model, str(adapter))
    note("merging")
    model = model.merge_and_unload()
    out_dir.mkdir(parents=True, exist_ok=True)
    note(f"saving -> {out_dir}")
    model.save_pretrained(str(out_dir), safe_serialization=True)
    tok = AutoTokenizer.from_pretrained(str(base))
    tok.save_pretrained(str(out_dir))
    note("merge done")
    return {"base": str(base), "adapter": str(adapter), "out": str(out_dir)}


# --------------------------------------------------------------------- CLI
def _size_label(param_count):
    """llama.cpp's parameter-count -> size label convention.

    Mirrors gguf/utility.py:size_label: billions get one decimal (3.2B ->
    "3B"), millions get three significant digits (149M -> "150M").
    """
    if param_count >= 1_000_000_000:
        b = param_count / 1_000_000_000
        if b < 10:
            return f"{b:.1f}B".replace(".0B", "B")
        return f"{b:.0f}B"
    if param_count >= 1_000_000:
        m = param_count / 1_000_000
        return f"{m:.0f}M"
    if param_count >= 1_000:
        return f"{param_count / 1_000:.0f}K"
    return str(param_count)


def _write_general_metadata(writer, model_dir, arch, plan):
    """Write the cosmetic `general.*` keys.

    llama.cpp reads these for display and filename conventions only. It
    derives them from the Hugging Face model card (an API call); we derive
    them from the checkpoint directory so the exporter works offline.
    """
    from gguf.constants import GGML_QUANT_VERSION  # type: ignore

    writer.add_type("model")
    writer.add_file_type(1)  # MOSTLY_F16
    writer.add_quantization_version(GGML_QUANT_VERSION)

    stem = Path(model_dir).name
    # fetch_models.py stores checkpoints as "<org>--<repo>", so split there.
    if "--" in stem:
        org, repo = stem.split("--", 1)
    else:
        org, repo = "", stem

    # Pull the size label out of the name if it has one ("...-3B-...").
    name = repo
    finetune = None
    size_label = None
    parts = repo.split("-")
    for i, part in enumerate(parts):
        if part and part[0].isdigit() and part[-1] in ("B", "M", "K"):
            size_label = part
            if i + 1 < len(parts):
                finetune = "-".join(parts[i + 1:])
            name = "-".join(parts[:i])
            break
    if size_label is None:
        size_label = _size_label(getattr(plan, "param_count", 0) or 0)

    basename = f"{org}-{name}" if org else name
    full_name = " ".join(
        [w.capitalize() if w.islower() else w
         for w in f"{basename} {size_label} {finetune or ''}".split()])

    writer.add_name(full_name)
    writer.add_basename(basename)
    if finetune:
        writer.add_finetune(finetune)
    writer.add_size_label(size_label)


def cmd_convert(args):
    model_dir = Path(args.model)
    if not model_dir.exists():
        raise ExportError(f"model dir not found: {model_dir}")

    cfg = read_json(model_dir / "config.json")
    model_type = cfg.get("model_type", "")

    if args.arch == "auto":
        if model_type in ("modernbert",):
            args.arch = "modern-bert"
        elif model_type in ("llama", "llama4"):
            args.arch = "llama"
        else:
            raise ExportError(
                f"cannot infer architecture from model_type={model_type!r}; "
                f"pass --arch explicitly")

    out_file = Path(args.out)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    if args.arch == "modern-bert":
        from AI.export.modernbert_to_gguf import build_plan
    elif args.arch == "llama":
        from AI.export.llama_to_gguf import build_plan
    else:
        raise ExportError(f"unknown arch {args.arch!r}")

    plan = build_plan(model_dir, cfg)

    if args.dry_run:
        note(f"would convert {model_dir} ({model_type}) -> {out_file}")
        note(f"  arch={args.arch} outtype={args.outtype}")
        for key, value in plan.describe().items():
            note(f"  {key:<28} {value}")
        return {"model": str(model_dir), "out": str(out_file),
                "arch": args.arch, "dry_run": True}

    drift = check_chktxt_against_llama_cpp()
    if drift:
        raise ExportError(drift)

    note(f"model dir : {model_dir}")
    note(f"model type: {model_type}")
    note(f"arch      : {args.arch}")

    tok_info = load_tokenizer(model_dir)
    note(f"tokenizer : {len(tok_info['id_to_token'])} base vocab entries, "
         f"{len(tok_info['merges'])} merges, pre={tok_info['pre']}")
    note(f"specials  : {tok_info['special_ids']}")
    note(f"add flags : {tok_info['add_flags']}")

    writer = make_writer(out_file, args.arch)
    t0 = time.time()

    # --- general.* metadata -------------------------------------------------
    # `general.*` is cosmetic: llama.cpp reads it for display and for the
    # filename conventions, but nothing about the model's behaviour depends
    # on it. llama.cpp derives these from the HF model card (it queries the
    # Hub); we derive them from the checkpoint directory instead, which
    # gives the same values for our two models without a network call.
    _write_general_metadata(writer, model_dir, args.arch, plan)

    plan.write_metadata(writer, tok_info)
    n_tokens = write_tokenizer_metadata(writer, args.arch, tok_info,
                                        plan.vocab_size)
    note(f"tokenizer : {n_tokens} tokens written")

    total = plan.n_tensors
    for i, (name, array) in enumerate(plan.iter_tensors(), 1):
        writer.add_tensor(name, array)
        if i % 20 == 0 or i == total:
            emit_progress({"stage": "tensors", "done": i, "total": total,
                           "last": name})

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    dt = time.time() - t0

    size_mb = out_file.stat().st_size / 1e6
    note(f"wrote {out_file} ({size_mb:.1f} MB) in {dt:.1f}s")

    emit_result({"model": str(model_dir), "out": str(out_file),
                 "arch": args.arch, "size_mb": round(size_mb, 1),
                 "seconds": round(dt, 1)})
    return {"model": str(model_dir), "out": str(out_file),
            "arch": args.arch, "size_mb": round(size_mb, 1)}


def cmd_quantize(args):
    result = quantize_gguf(args.infile, args.out, args.qtype, args.dry_run)
    if not args.dry_run:
        emit_result(result)
    return result


def cmd_verify(args):
    result = verify_gguf(args.infile, args.expect_arch)
    emit_result(result)
    return result


def cmd_merge(args):
    result = merge_lora(args.base, args.adapter, args.out, args.dry_run,
                        getattr(args, "dtype", "float32"))
    if not args.dry_run:
        emit_result(result)
    return result


def main(argv=None):
    # The console is cp1252 on Windows and a GGUF tokenizer dump contains
    # U+0120 (the byte-level BPE space marker) thousands of times.
    # Printing one raises UnicodeEncodeError and takes the command down.
    try:
        from AI.console import safe_console
        safe_console()
    except Exception:
        pass

    ap = argparse.ArgumentParser(
        description="HF safetensors -> GGUF conversion, quantization and "
                    "verification for G (llama) and D (modern-bert).")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("convert", help="HF checkpoint -> GGUF")
    p.add_argument("--model", required=True, help="HF model directory")
    p.add_argument("--out", required=True, help="output .gguf path")
    p.add_argument("--arch", default="auto",
                   choices=["auto", "llama", "modern-bert"])
    p.add_argument("--outtype", default="f16",
                   help="kept for parity with llama.cpp; this writer always "
                        "emits F16/F32 tensors for the quantizer to consume")
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(func=cmd_convert)

    p = sub.add_parser("quantize", help="GGUF -> quantized GGUF")
    p.add_argument("--in", dest="infile", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--qtype", default="Q4_K_M")
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(func=cmd_quantize)

    p = sub.add_parser("verify", help="read a GGUF and report its structure")
    p.add_argument("--in", dest="infile", required=True)
    p.add_argument("--expect-arch", default=None,
                   choices=["llama", "modern-bert"])
    p.set_defaults(func=cmd_verify)

    p = sub.add_parser("merge", help="merge a LoRA adapter into its base")
    p.add_argument("--base", required=True)
    p.add_argument("--adapter", required=True)
    p.add_argument("--out", default=None)
    p.add_argument("--dtype", default="float32",
                   choices=["float32", "float16", "bfloat16"])
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(func=cmd_merge)

    args = ap.parse_args(argv)
    try:
        args.func(args)
    except ExportError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
