# AI/export — GGUF export pipeline for G and D

Converts the fine-tuned checkpoints to GGUF so they can be served by
llama.cpp's `llama-server` (which is what the LangChain chains talk to).

```
python AI/export/export_gguf.py export --model D:\sammonic-models\rasbt--ai-text-detector-modernbert
python AI/export/export_gguf.py export --model D:\sammonic-models\huihui-ai--Llama-3.2-3B-Instruct-abliterated
```

| file | what it does |
|---|---|
| `gguf_export.py` | shared core + CLI: `convert` / `quantize` / `verify` / `merge` |
| `llama_to_gguf.py` | G's converter (Llama 3.2 3B) |
| `modernbert_to_gguf.py` | D's converter (ModernBERT) |
| `export_gguf.py` | front end: `merge` / `convert` / `quantize` / `export` / `verify` |
| `check_serving.py` | serves a GGUF and diffs it against the PyTorch model |
| `fetch_models.py` | downloads G, D and D's fallback to `SAMMONIC_MODEL_DIR` |
| `clean_disk.py` | reports (and optionally purges) what is reclaimable |

## Disk

`fetch_models.py` used to snapshot-download whole repos. For
`answerdotai/ModernBERT-large` that means **eight ONNX exports (4,474
MB)** and a duplicate `pytorch_model.bin` (1,510 MB) — 6,004 MB for a
model that is 1,512 MB of actual weights, on a drive that had 3.7 GB
free.

`IGNORE_PATTERNS` now excludes them. The discriminator downloads at
**1,512 MB instead of 6,004 MB**.

`clean_disk.py` is the repeatable version of the emergency cleanup:

```powershell
python AI/export/clean_disk.py           # report only
python AI/export/clean_disk.py --purge   # delete the caches
```

It only deletes what can be regenerated — the pip cache, the HF
download cache, the F16 GGUF intermediates, llama.cpp's reference
conversions, and the dead ONNX / duplicate-weight exports. It never
touches the model directories, the **quantized** GGUFs (the served
models), or the dataset.

The quantized GGUFs live in `D:\sammonic-models\gguf\`, not in the
scratch directory, so clearing the scratch space cannot take the
served models with it.

## Why we wrote our own converter

llama.cpp's `convert_hf_to_gguf.py` is a dispatcher over a large
`conversion/` package. It works, but the package layout moves, it pulls in
`transformers` plus a sentencepiece protobuf stack, and it does not expose a
stable "convert exactly these two architectures and tell me what you wrote"
interface.

So this is a self-contained implementation of the two paths we need, built
against the `gguf` PyPI package (0.19.0) — and **validated against llama.cpp's
own output**. Where the two disagree, llama.cpp wins and this code is wrong.

## Verification status

The ModernBERT path was differential-tested against llama.cpp b12921's own
converter on `rasbt/ai-text-detector-modernbert`:

```
reference : D:\gguf_test\rasbt_ref.gguf   (llama.cpp's converter)
ours      : D:\gguf_test\ours_d.gguf      (this converter)

tensor names  : 138/138 identical
tensor shapes : 138/138 identical
tensor dtypes : 138/138 identical
tensor DATA   : 138/138 byte-identical
tokenizer.ggml.tokens      : 50368/50368 identical
tokenizer.ggml.token_type  : 50368/50368 identical
tokenizer.ggml.merges      : 50009/50009 identical
```

The Llama path was differential-tested the same way on
`huihui-ai/Llama-3.2-3B-Instruct-abliterated`:

```
tensor names  : 256/256 identical
tensor shapes : 256/256 identical
tensor DATA   : 256/256 byte-identical
tokenizer.ggml.tokens / token_type / merges : identical
```

The only metadata differences are the cosmetic `general.name` /
`general.basename` / `general.size_label` strings, which llama.cpp derives
from the Hugging Face model card over the network and we derive from the
checkpoint directory instead.

To reproduce the comparison:

```
python AI/export/gguf_export.py convert --arch modern-bert \
    --model D:\sammonic-models\rasbt--ai-text-detector-modernbert \
    --out D:\gguf_test\ours_d.gguf

python AI/export/gguf_export.py convert --arch llama \
    --model D:\sammonic-models\huihui-ai--Llama-3.2-3B-Instruct-abliterated \
    --out D:\gguf_test\ours_g.gguf
```

And to prove the *served* scores agree with the PyTorch model:

```
python AI/export/check_serving.py --gguf D:\sammonic-models\gguf\ours_d_q4km.gguf \
    --model D:\sammonic-models\rasbt--ai-text-detector-modernbert --arch modern-bert
```

## The five traps

Every one of these produces a GGUF that **loads fine and then behaves
wrongly**, which is the worst kind of bug.

### 1. GGUF does not transpose

GGUF stores a tensor's dimensions in ggml's "ne" order, which is the
*reverse* of numpy's C-order shape, but the **data stays in C-order**. A HF
Linear weight `[out, in]` is written to GGUF unchanged — no `.T`.

Verified by round-trip: a numpy `(3, 5)` array reads back with ne-order
shape `[5 3]` but identical C-order data. `GGUFReader` reports `t.shape`
reversed; `t.data` is not.

Every `.T` in an earlier draft of this converter was wrong.

### 2. ModernBERT naming is not BERT naming

The architecture string is **`modern-bert`**, so every metadata key is
prefixed `modern-bert.`, and the tensor names differ from BERT's:

| HF | GGUF |
|---|---|
| `model.embeddings.norm.weight` | `token_embd_norm.weight` |
| `model.final_norm.weight` | `output_norm.weight` |
| `head.norm.weight` | `cls.norm.weight` (not `cls_norm.weight`) |
| `head.dense.weight` | `cls.weight` |
| `classifier.weight` | `cls.output.weight` |
| `classifier.bias` | `cls.output.bias` |

Swapping the two norms swaps the embedding LayerNorm with the final
LayerNorm — the model still runs, and is subtly wrong.

ModernBERT layer 0 has **no `attn_norm`** (llama.cpp uses the identity
there, and marks the tensor `TENSOR_NOT_REQUIRED`).

### 3. The classifier head is dropped for dummy labels

llama.cpp's `BertModel`:

```python
if len(cls_out_labels) == 2 and cls_out_labels[0] == "LABEL_0":
    cls_out_labels = None       # -> the head is not exported at all
```

Measured:

| `config.id2label` | head exported? |
|---|---|
| `{"0": "LABEL_0", "1": "LABEL_1"}` | **no** — scores nothing |
| `{"0": "score"}` | yes |
| `{"0": "LABEL_0"}` | yes |

`answerdotai/ModernBERT-large` is a `ModernBertForMaskedLM`, so loading it
as a classifier gives a **randomly initialised** head. After fine-tuning D,
set `config.id2label = {"0": "score"}` before exporting. This converter
**refuses to silently drop a head that the checkpoint actually has**.

### 4. The pooling type is a different key from the one you'd guess

transformers pools with `config.classifier_pooling`; llama.cpp reads
**`<arch>.classifier.pooling_type`**. That is a *different* key from
`<arch>.pooling_type` (the generic embedding-pooling key) — llama.cpp reads
both, and only the `.classifier.` one drives the classification head.

`classifier_pooling` is `mean` for every ModernBERT candidate we checked,
which matches llama.cpp's default for modern-bert anyway, but it is written
explicitly so the two cannot drift.

### 5. Llama 3's rope scaling lives in a tensor, not a key

llama.cpp b12921's `LLAMA_ROPE_SCALING_TYPES` has **no `"llama3"` entry**:

```cpp
{ LLAMA_ROPE_SCALING_TYPE_NONE,     "none"     },
{ LLAMA_ROPE_SCALING_TYPE_LINEAR,   "linear"   },
{ LLAMA_ROPE_SCALING_TYPE_YARN,     "yarn"     },
{ LLAMA_ROPE_SCALING_TYPE_LONGROPE, "longrope" },
```

Writing `rope.scaling.type = "llama3"` makes the server **assert-fail on
load**. The llama3 frequency factors are written instead as an extra tensor
named **`rope_freqs.weight`**, and for Llama 3.2 llama.cpp writes **no
`rope.scaling.*` key at all**. The `factor` / `low_freq_factor` /
`high_freq_factor` values are baked *into* that tensor.

## Two more Llama-specific facts

**Q and K are permuted.** llama.cpp stores q/k in a half-rotary layout that
differs from HF's, so `LlamaModel.permute` runs on the way out:

```python
w.reshape(n_head, 2, w.shape[0] // n_head // 2, *w.shape[1:])
 .swapaxes(1, 2)
 .reshape(w.shape)
```

q uses `n_head = 24`; k uses `n_head = n_head_kv = 8` (the helper rewrites
`n_head` to `n_head_kv` when the two differ).

**Tied embeddings are not always tied.** `config.json` says
`tie_word_embeddings: true`, but this checkpoint's `lm_head.weight` is *not*
equal to `model.embed_tokens.weight`:

```
relative Frobenius error : 1.798e-02
per-row cosine similarity: min 0.9961, mean 0.99984
rows with cosine < 0.9999: 54466 of 128256
```

That is the **abliteration** — the refusal direction was removed from the
output projection, which necessarily changed it. Dropping `lm_head` and
relying on the tied copy would **undo the abliteration** and give back a
model that refuses. So `output.weight` is always exported when the
checkpoint has a distinct `lm_head.weight`.

## The score is a raw logit, on both sides

Verified in both codebases:

* transformers' `ModernBertForSequenceClassification` returns
  `self.classifier(hidden_states)` — a plain linear projection, **no
  softmax, no sigmoid**.
* llama.cpp's `llama-graph.cpp` applies softmax in the RANK pooling branch
  **only** for `LLM_ARCH_QWEN3` / `LLM_ARCH_QWEN3VL`. For modern-bert the
  result is the raw `cls_out` projection.

So `sigmoid(logit)` is the probability, and **the chain applies sigmoid at
the decision point**. Both sides agree, which is the important part.

## Other gotchas carried over from the model survey

* **bf16, never fp16.** ModernBERT in fp16 produces NaNs at long context
  (7,355 tokens). bf16 stays finite.
* **4-bit does not work for ModernBERT** in this environment (bitsandbytes
  0.50.2 + transformers 5.2.0): `AssertionError: FP4 quantization state not
  initialized`. Qwen3-0.6B 4-bit works fine, so it is model-specific.
* **LoRA target leaf names are `Wqkv`, `Wo`, `Wi`** — not Qwen's
  `q_proj` / `gate_proj`.
* **`Q4_K_M` needs the binary.** It is a mixed recipe (Q4_K + Q6_K); the
  Python `gguf.quants` package only knows single-type quantizers. Use
  `llama-quantize.exe`.
* **Llama 3.2's vocab is 128256, which is not divisible by 256**, so
  `token_embd` must stay F16 when quantizing to Q4_K / Q5_K / Q6_K.

## Environment

```
LLAMA_CPP_DIR   directory holding llama-quantize.exe and llama-server.exe
LLAMA_CPP_SRC   optional llama.cpp source checkout; used to re-read the
                canonical pre-tokenizer probe string and its hash table
SAMMONIC_MODEL_DIR   where the HF checkpoints live (default D:\sammonic-models)
SAMMONIC_ROOT        the project root
```

If `LLAMA_CPP_SRC` points at a llama.cpp checkout, `convert` verifies that
our copy of the probe string still matches upstream and **fails loudly** if
it has drifted — the probe hash is what selects the pre-tokenizer
implementation, and a drifted probe silently changes how text is split.

`gguf` 0.19.0 (PyPI) is missing four methods that llama.cpp's vendored
`gguf-py` has — `add_hidden_act`, `add_classifier_pooling_type`,
`add_classifier_activation`, `add_normalizer_nfc` / `add_clean_spaces`. They
are shimmed in `make_writer()` with the exact key names llama.cpp reads.
