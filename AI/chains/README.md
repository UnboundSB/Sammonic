# AI/chains — the LangChain pipeline

G writes, D judges, the memory layer remembers.

```
AI/chains/
    memory.py         G's memory: the reference tier and the facts tier
    generator.py      G, over llama-server's OpenAI-compatible chat endpoint
    discriminator.py  D, over llama-server's /v1/rerank endpoint
    pipeline.py       the loop: memory read -> generate -> lint -> score -> revise
```

## The two memory tiers

G has **two** memories, and they do different jobs. Confusing them is
the most common way to get continuity wrong.

| | tier | holds | lifetime | carries |
|---|---|---|---|---|
| `ReferenceMemory` | **local** | the VERBATIM previous section | one section (dump → clear) | voice, rhythm, local continuity |
| `MemoryLayer` | **long-range** | compressed `[kind] statement` facts | bounded buffer, evicted by score | facts, metaphors, promises |

A compressed fact says **what** happened. It does not say **how the
script sounds**. "The listener's name is Mara" tells the model a name,
not a voice — the sentence length, the register, the recurring phrase.
The paragraph itself carries both, so the local tier is verbatim.

The long-range tier exists because the raw text has to scroll away
eventually. A 30-minute script is ~20,000 tokens of prose; the prompt
cannot hold all of it and still be useful.

### The reference memory's lifecycle

```
   section N is generated
        |
        v
   reference.dump(section_N_text)      <- the decoder's output becomes the reference
        |
   section N+1 starts
        |
        v
   reference.clear()  -> the bounded tail, into the prompt
        |
   section N+1 is generated ...
```

`dump()` takes the decoder's **raw output** and bounds it. `clear()`
hands it over and empties the slot, so a reference cannot be injected
twice and a stale one cannot leak forward.

**`clear()` is called once per SECTION, not once per attempt.** A
revision is the same generation with a complaint appended, so it must
see the same context the first attempt saw. If `clear()` were called
per attempt, the revision would generate with no continuity at all.

The **last paragraph** survives the hand-off. It is D's continuity
anchor, and D scores every attempt of the section, so it has to
outlive the prompt.

### The bound is the DATASET's bound

`ReferenceMemory` bounds the reference with `build_dataset.tail_of()`,
which is the *same function* the dataset builder uses to build the
training prompt. Both use `CONTEXT_CHARS` (700).

This is not tidiness. The chain used to pass the **entire** previous
section while the dataset carried at most 700 characters. With the
default `section_chars` of 1800, that is a **2.6× train/serve
mismatch** — at the highest-attention position in the prompt, which is
where a mismatch costs the most. The model was trained to continue from
a 700-character tail and was served an 1800-character one.

`selftest_chains.py` asserts the parity directly: the reference the
chain serves is *exactly* what the dataset trains on.

### Pinned memory items

The facts buffer is bounded, so something has to go when it overflows.
By default the lowest-scoring item goes, which is right for facts: a
forgotten detail is recoverable.

But an **image** is the script's metaphor. If the lighthouse drops out
of the buffer and section 12 describes a forest, the script has
silently changed its central image — and **nothing in the system will
notice**. The linter cannot see it. D scores it as a plausible
continuation of its own prior paragraph. The listener hears two
different scenes.

So `image` and `promise` items are **pinned**: exempt from score-based
eviction, and always included in a read. The pin count is bounded too
(`max_pinned`, default 4) — a buffer of nothing but pinned images
cannot learn anything new — and when the cap is hit, the *oldest*
pinned item goes, because a script's current metaphor supersedes the
one it started with.

### Where the memory sits

**After the encoder, before the decoder** — in the sense that the
reference memory decides what goes *into* the prompt, after the text
has been encoded and before the decoder runs.

It does **not** sit inside the transformer, between the embedding and
the first decoder block, and it could not:

- bitsandbytes quantizes every `nn.Linear`. A new Linear added to a
  4-bit QLoRA model comes out as a **frozen random 4-bit layer**, so it
  would need excluding from quantization *and* putting in peft's
  `modules_to_save` — a footgun that only shows up as "the model
  produces nonsense after training".
- llama.cpp implements a **fixed set of architectures**. A novel module
  type has no representation in GGUF. The fallback is transformers +
  vLLM, which is a different serving story on a 6 GB card.
- Llama 3.2 has **131,072 tokens of context**. The whole 32k-char
  script is ~7,400 tokens. Nothing does not fit. The real problem is
  **selection**, and selection is a Python problem.

What lives inside the transformer is the residual stream. The
reference memory's job is to decide what goes into that stream's
prompt — same job, one layer earlier, and it survives quantization.

## The two servers

G and D are different architectures and llama.cpp exposes different
endpoints for them, so they run as **two separate `llama-server`
processes on two ports**.

| | binary | port | endpoint | flags |
|---|---|---|---|---|
| G | `llama-server` | 8080 | `POST /v1/chat/completions` | `--jinja` |
| D | `llama-server` | 8081 | `POST /v1/rerank` | `--pooling rank --reranking` |

```powershell
# G
llama-server.exe --model AI/model/gguf/<g>-Q4_K_M.gguf `
  --host 127.0.0.1 --port 8080 --ctx-size 8192 --n-gpu-layers 99 --jinja

# D
llama-server.exe --model AI/discriminator/gguf/<d>-Q4_K_M.gguf `
  --host 127.0.0.1 --port 8081 --ctx-size 4096 --n-gpu-layers 99 `
  --pooling rank --reranking
```

`--jinja` is **not optional** for G: it makes the server apply the
model's own chat template (Llama 3.2's) instead of a built-in one that
does not match what the model was trained on.

`--pooling rank --reranking` is **not optional** for D: it attaches the
classifier head to the graph and enables `/v1/rerank`. Without them the
server starts, serves `/v1/chat/completions`, and scores nothing.

D's endpoint is **not** the chat endpoint. A ModernBERT has no chat
template and no generation loop.

## Using it

```python
from AI.chains.pipeline import ScriptPipeline, ScriptRequest, build_pipeline

pipe = build_pipeline(
    generator_base_url="http://127.0.0.1:8080/v1",
    discriminator_endpoint="http://127.0.0.1:8081/rerank",
    generator_model="generator",
    discriminator_model="discriminator",
)

result = pipe.run(ScriptRequest(theme="a lighthouse at dusk", minutes=12))
print(result.text)
print(result.to_dict())          # includes the memory snapshot
```

`build_pipeline` is the convenient path. `ScriptPipeline` can also be
assembled by hand from a `GeneratorChain`, a `DiscriminatorChain` (or a
`TorchDiscriminator`) and a `MemoryLayer` — all three implement the same
surface, so the pipeline does not care which it has.

## The loop, per section

1. **REFERENCE CLEAR** — hand the previous section's bounded tail to
   the prompt. Once per section, before the attempt loop.
2. **MEMORY READ** — pull the durable facts this section must respect.
   Ranked by priority + relevance + recency, with pinned items always
   included.
3. **GENERATE** — ask G for one section, under a running character
   budget.
4. **LINT** — deterministic format check: the nine cue tags, the
   paragraph rules, no emoji, no stage directions.
5. **SCORE** — ask D to judge (prior paragraph + candidate) as ONE pair.
   One number.
6. **REVISE** — if the lint failed or the score was too low, send the
   offending text back with the specific complaint and try again. The
   same reference is reused.
7. **REFERENCE DUMP + MEMORY WRITE** — the accepted text becomes the
   next section's reference, and is compressed into durable facts.

## The things that are easy to get wrong

### The generator and the pipeline must share ONE memory layer

`GeneratorChain` creates a `MemoryLayer` in its constructor. The
pipeline creates one too. **They were two different objects**: the
generator read from its own (always empty) layer and the pipeline wrote
to its own.

The symptom was the worst kind — nothing looked wrong. The buffer
filled up, the snapshot listed the facts, every item had `uses: 0`
because nothing was ever read, and the model generated as if it had no
memory at all.

`ScriptPipeline.__init__` now wires them together
(`self.generator.memory = self.memory`), so **every** construction path
is correct, including a caller that assembles the generator and the
pipeline separately. `selftest_chains.py` asserts the identity, and the
live run asserts that items have `uses > 0`.

### A section may legitimately end with a cue tag

The script grammar's root is `text (tag text?)*` — the trailing `text?`
is optional, so the section may end with a tag (`"... [laugh]"`), and
the model naturally does. That is a deliberate sound, **not** a
truncation.

The sentence-boundary check strips trailing allowed tags before
looking at the last character, so it still catches a mid-word cut
without firing on a cue. A mid-word cut is what a token limit or a
broken stop condition looks like, and it is audible in the TTS output.

### The format contract is a grammar, not a hope

Nine cue tags are allowed: `[laugh] [chuckle] [sigh] [gasp] [cough]
[clear throat] [sniff] [groan] [shush]`. Everything else in square
brackets is a violation, which means an SFX cue like `[SFX: rain]`
must be **out-of-band** — carried in a separate channel, not inline.

`llama-server` accepts a GBNF grammar on the request, which makes the
model physically unable to emit a disallowed tag. `GeneratorChain`
sends it as the request's `grammar` field via `extra_body`. The linter
is the backstop for the case where the server is not llama.cpp.

**The memory compressor gets its own grammar** (`MEMORY_GRAMMAR`).
Without it the model answers a compression request with "Compressing
the section..." or "Sure! Here are the key facts:", and those lines
become *memory items* — the buffer fills with the model's commentary
about the task instead of with the task's facts.

### A grammar that cannot complete forbids EOS

llama.cpp's grammar sampler only allows the end-of-generation token
when some grammar stack is empty, i.e. when the root rule can
complete. A grammar stuck inside a `+` repetition can never complete,
so EOS is forbidden and the generation runs to `max_tokens` and gets
cut off **mid-word**.

The script grammar's root is `text (tag text?)*` — the trailing
`text?` is optional, so the section may end with a tag and the root
can complete. Verified: `finish_reason: "stop"`, `truncated = 0`, and
the completion ends on a sentence boundary.

### The training prompt and the served prompt must be the SAME prompt

The dataset builder and the chain build their user turns from the same
two functions in `AI/datapipeline/build_dataset.py`:

| | function | used by |
|---|---|---|
| section 0 | `opening_prompt(theme)` | the dataset's first sample **and** the chain's first section |
| section n | `continuation_prompt(tail)` | the dataset's continuations **and** the chain's later sections |

The chain's prompt is the dataset's prompt **extended** with the
section brief — a strict prefix relationship, asserted by
`selftest_chains.py`.

Getting this wrong is expensive and invisible. A model trained on a
stateless "continue" prompt and served a carried one sees a request
shape it was never trained on, and the mismatch costs more than the
memory gains. And because the last thing in a prompt is the
highest-attention position, the shared instruction has to come
*before* the brief, not be replaced by it.

### D's score is a raw logit

`relevance_score` from `/v1/rerank` **is** the logit. `sigmoid(logit)`
is the probability, and the chain applies the sigmoid **at the decision
point, exactly once**. A sigmoid applied twice is the classic way to
turn a working discriminator into one that never rejects anything.

### D sees the pair, not a concatenation

llama.cpp's rerank endpoint builds `[CLS] query [SEP] document [SEP]`
for ModernBERT. That is transformers' **pair** encoding,
`tokenizer(prior, candidate)`. The single-string form
`prior + "\n\n" + candidate` is a *different* token sequence, so the
trainer uses pair encoding and the two sides agree.

### A down server must not stop the pipeline

`DiscriminatorChain.accepts()` returns `True` when the server is
unreachable: D is a quality gate, not a safety gate. The error is still
reported, so a run that quietly accepted everything is visible in the
log.

### The duration budget is a running remainder

One number in minutes → a character budget at **22.84 chars/sec**
(measured, not estimated) times the render tempo → sections generated
one at a time against what is *left*. A section that comes out long
shortens the next one instead of pushing the script past its length.

Trimming a finished script is not an option: the tail of a hypnosis
script is the waking close.

### `ChatOpenAI.invoke` takes the messages FIRST

```python
llm.invoke(messages, temperature=..., max_tokens=...,
           extra_body={"grammar": ...})
```

Passing a dict of options as the first argument looks right and fails
with `ValueError: Invalid input type <class 'dict'>` — `messages` is
not a parameter of `invoke`, so the whole dict silently becomes the
input.

## Verifying the wiring

```powershell
# Offline: no server, no GPU, no model. Under a second.
python AI/chains/selftest_chains.py

# Live: drive a served G through the whole loop.
python AI/chains/selftest_chains.py --live --minutes 4
```

The offline checks cover the duration arithmetic, the memory layer's
write/buffer/read behaviour, the memory parser, both grammars, the
dataset↔chain prompt contract, the **pipeline↔generator memory
wiring**, the reference memory's dump/clear lifecycle, and the pinned
items. **84 offline checks, under a second.**

The live run adds: a real script comes out with no illegal tag, a clean
sentence-boundary ending, a filled and bounded memory buffer that was
actually *read*, one dump and one clear per section, and a budget that
was respected. **101 checks total.**

To check the served **D** against the PyTorch model:

```powershell
python AI/export/check_serving.py --gguf <d>.gguf `
    --model D:\sammonic-models\answerdotai--ModernBERT-large `
    --arch modern-bert
```

A mismatch means the tokenization, the pooling type, or the sigmoid
placement is wrong — all three produce a server that answers
confidently and wrongly.
