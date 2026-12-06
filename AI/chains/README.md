# AI/chains — the LangChain pipeline

G writes, D judges, the memory layer remembers.

```
AI/chains/
    memory.py         G's memory: the reference tier and the facts tier
    generator.py      G, over llama-server's OpenAI-compatible chat endpoint
    discriminator.py  D, over llama-server's /v1/rerank endpoint
    pipeline.py       the loop: memory read -> generate -> lint -> score -> revise
    serve.py          starts, health-checks and stops the two llama-servers
    run_script.py     THE ENTRY POINT: theme + minutes -> a finished script
    probe_length.py   a measurement tool: which length instruction G obeys
```

## Running it end to end

```powershell
# a script, from nothing but a theme and a duration
python AI/chains/run_script.py --theme "a lighthouse at dusk" --minutes 10

# a script AND the audio, with the ambience bed mixed in
python AI/chains/run_script.py --theme "a lighthouse at dusk" --minutes 10 --render

# what would happen, without doing it
python AI/chains/run_script.py --theme "..." --minutes 10 --dry-run

# just the script, no audio
python AI/chains/run_script.py --theme "..." --minutes 10 --out my_script.txt
```

`run_script.py` owns the whole path:

```
theme + minutes
     |
     v
  llama-server for G (and for D, if a trained checkpoint exists)
     |
     v
  the chain: plan -> memory read -> generate -> lint -> score -> revise
     -> reference dump + memory write, section by section
     |
     v
  script.txt                                    <- the durable artefact
     |
     v
  the servers are STOPPED, the card is handed over
     |
     v
  Chatterbox TTS -> trim -> normalize -> stitch -> tempo 0.5
     |
     v
  the FX bed is mixed under the finished master
     |
     v
  output.wav + output.mp3
```

**Each stage frees what it does not need.** G holds 2.8 GB of the card
and Chatterbox needs most of the rest, so the servers go down *before*
the render starts. The script is written and checked long before any
audio exists, which is the point: the script is the thing you edit.

The FX layer runs **after** the tempo pass, and that order is not a
preference. `atempo` changes the voice's length, so the ambience has to
be as long as the *final* audio or the bed ends early and the last
minute of a 30-minute session plays in silence. And tempo is applied to
the voice only — a slowed sea sounds like a slowed recording, not like a
sea. See `AI/fx.py`.

### The servers are started and stopped by the pipeline

`serve.py` owns the two `llama-server` processes. It:

- finds `llama-server.exe` (`SAMMONIC_LLAMA_SERVER`, `SAMMONIC_LLAMACPP`,
  the local temp checkout, or `PATH`);
- finds the CUDA runtime beside it, because llama.cpp's Windows CUDA
  build loads `ggml-cuda.dll` from the exe's own directory;
- **adopts** a server that is already listening instead of starting a
  second one, and leaves it running on the way out;
- waits for `/health` to report **ready**, not merely for the port to
  open (see the 503 trap below);
- sizes both servers to fit the 6 GB card together.

```powershell
python AI/chains/serve.py --check      # what is serving, and where the files are
python AI/chains/serve.py --dry-run    # the exact command lines
python AI/chains/serve.py --d-on-cpu   # D on the CPU, G owns the whole card
```

The VRAM budget, measured:

| | weights | KV cache | total |
|---|---|---|---|
| G, Q4_K_M, ctx 4096 | 2.77 GB | 0.47 GB | ~3.24 GB |
| D, ModernBERT, ctx 2048 | 0.80 GB | — | ~0.80 GB |
| CUDA context + activations | | | ~0.5 GB |

That is ~4.5 GB on a card with ~5.9 GB usable. Tight, and it is why the
defaults are 4096 and 2048 rather than the 8192 that would be
comfortable on a bigger card. D never sees a whole script — it scores
one section at a time, ~1,700 tokens as a pair.

### The sidecar route

`POST /script` on the sidecar runs the same pipeline, so the GUI can
reach it:

```json
{"theme": "a lighthouse at dusk", "minutes": 10, "render": false}
```

It takes the GPU lock (it starts llama-server), and with `render: true`
it also runs Chatterbox. The two are sequential inside the one job, so
one lock covers it.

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

## The GPU is leased, not just hoped for

The card is 6 GB. Everything Sammonic does on it is a large fraction:

| job | VRAM |
|---|---|
| G server (Q4_K_M) | 2.77 GB + 0.47 GB KV at ctx 4096 |
| D server (bf16) | 0.80 GB |
| G training (QLoRA) | 2.78 GB |
| D training (bf16) | 4.04 GB at seq 2048 |

Two at once does not fit. Not "is slow" — **does not fit**. The pairs
add to 6.8, 7.3 and 8.8 GB against ~5.9 GB usable.

`AI/gpu_lock.py` takes a **cross-process lease** on the card before any
of that happens:

```powershell
python AI/gpu_lock.py          # who holds it, what is on the card
python AI/gpu_lock.py --wait   # block until it is free
```

Every GPU-touching entry point claims it: `serve.py` (and therefore
`run_script.py`), `train_qlora.py`, `discriminator/train.py`,
`model/inference.py`, the in-process Torch scorer, and the sidecar's
`/train`, `/generate` and `/script` routes.

**The lock is an OS file lock, not a sentinel file.** The kernel
releases it when the holder dies, so a crashed run cannot leave the
card locked until somebody deletes a file by hand. Measured: a
SIGKILLed holder releases the lease immediately.

**The check is free memory, not "is someone else using it".** Each
operation declares what it needs (`NEED_SERVERS_MB`, `NEED_D_FULL_MB`,
…) and the preflight asks `free >= need`. An earlier version summed
per-process usage, which was wrong in both directions: Windows reports
per-process VRAM as `N/A`, so a game holding 3 GB looked like 0 MB and
the check passed right before the OOM; and an idle DaVinci Resolve
holds ~800 MB permanently, so a blanket threshold would refuse every job
and train the person to always pass `--force-gpu`.

**The sidecar's own lock was the wrong kind.** It was a
`threading.Lock`, which serializes jobs inside one sidecar process and
cannot see a `llama-server` from a terminal, a trainer run directly, or
a second copy of the sidecar. It passed every in-process test and
still let two jobs collide. The file lock is now the real one.

When the card is busy, the message names the holder:

```
the GPU lease is held by a_terminal_job (pid 19744, since 12:47:04).
Wait for it to finish, or raise the timeout if you expected it to be short.
```

`--force-gpu` skips the free-memory check for a deliberate test. It is
opt-in and never the default.

### The Windows byte-offset trap

`msvcrt.locking` locks a byte range starting at the **raw OS file
position**, and Python's buffered `seek()` does *not* move that
position:

```python
fh = open(path, 'a+b')
fh.seek(0)                          # python pos = 0
fh.read(1); fh.seek(0)              # python pos = 0
os.lseek(fh.fileno(), 0, SEEK_CUR)  # RAW OS pos = 10  <-- !
```

So the lock was taken at byte 10 — and because the file grew on every
write, **each process locked a different byte**. The first two-process
test passed (both saw the same file size) and then the lock silently
stopped working. The fix is a raw `os.open` descriptor with an
explicit `os.lseek(fd, 0, SEEK_SET)`, and a one-byte lock file so byte
0 is the only possible range. `selftest_chains.py` covers this with
real subprocesses, because a lock tested only in-process is exactly the
kind of lock that does not work.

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

### A listening port is not a READY server

llama.cpp opens the socket and starts answering `/health` while the
model is still being loaded, and it answers a **503** with the body
`"loading model"` until the load finishes:

```
GET /health  ->  503 {"status":"loading model"}   (still loading)
GET /health  ->  200 {"status":"ok"}              (ready)
```

The first version of `serve.py` treated *any* HTTP error as "healthy",
so it returned success the instant the port opened, and the first
generation request failed with `503 - Loading model`.

**A 503 is not ready. A 200 with `"ok"` is ready.** A timeout is a
failure, not a slow success.

### The length instruction is in PARAGRAPHS, not characters

A character count is not an instruction a language model can follow. It
cannot count to 2,000, and "2000 characters" means nothing to it in
terms of what it is about to write.

Measured against the base model, same prompt, three budgets
(`AI/logs/probe_length*.json`, written by `probe_length.py`):

| budget | instruction | produced | ratio |
|---|---|---|---|
| 1200 | `Keep it under 1200 characters.` | 720 | **0.60** |
| 2400 | `Keep it under 2400 characters.` | 1424 | **0.59** |
| 1200 | `Write 1200 characters.` | 1143 | 0.95 |
| 1200 | `Write exactly 1200 characters.` | 911 | 0.76 |
| 1200 | `Write about 4 paragraphs.` | 1157 | **0.96** |
| 2400 | `Write about 8 paragraphs.` | 1827 | 0.76 |

The old wording — "Keep it under N characters" — was the **worst** of
the lot. A ceiling is an invitation to stop early, and the model took
the invitation. That is why the live hit rate was 0.59 and a "5 minute
script" came out at 3.3 minutes.

A paragraph count is also the **right unit for the fine-tune**. The
model is trained on the corpus's paragraphs, so the instruction has to
be in the unit the corpus is measured in. The corpus's real average is
**622 characters a paragraph** (32,375 chars over 52 paragraphs in the
seed script) — note that the system prompt says "200 to 500
characters", which the corpus does not match.

`build_dataset.length_hint()` is shared: the dataset builder puts the
hint in every training sample, and the chain sends the same hint. The
dataset's hint is the sample's **actual** paragraph count, so the
instruction and the target agree exactly.

### The budget is calibrated by the model's YIELD, not a hit rate

The character budget is a hint, and models do not hit hints. The
pipeline measures how many characters the model writes **per paragraph
asked for** and requests `fair_share / chars_per_para` paragraphs.

That formula converges to the corpus unit **on its own**: once the
model is fine-tuned and writes 622-character paragraphs, the
measurement becomes 622 and the calibration stops scaling. Nothing has
to be retuned when the model changes.

It also means the budget has to be carried in **both** units. A
calibration that nudges the character budget by 30% and lands in the
same paragraph bucket does nothing at all.

Measured, base model, 5-minute request:

| | produced | of the 3,426-char budget |
|---|---|---|
| "under N characters", no calibration | 2,253 | 66% |
| paragraph hint, hit-rate calibration | 3,024 | 88% |
| paragraph hint, yield calibration | **3,370** | **98%** |

### The plan must ALWAYS close

The old planner walked the arc in order and stopped when it ran out of
budget:

```
 2 min  ->  ['induction']                no close
 4 min  ->  ['induction', 'deepening']   no close
10 min  ->  four phases                 no close
20 min  ->  all seven                   close
30 min  ->  all seven                   close   (and 6 minutes unspent)
```

A script with no close leaves the listener in the trance forever. That
is not a shorter session, it is a broken one, and **nothing in the
generated text says so** — the text just stops.

So the planner puts the induction FIRST and the close LAST, always, and
spends the extra sections on the repeatable middle. The section count
scales with the duration, so 30 minutes gets more sections than 20.

`selftest_chains.py` asserts the open-and-close property at twelve
durations from 0.5 minutes to 120.

### The close gets a BOOST over a fair share, not a fraction of the total

It is tempting to write "the close gets 18% of the budget". That is
**under** a fair share as soon as the script has few sections: a
10-minute script is four sections, so a fair share is 25% each.

The close gets `1.5 × fair_share` at every duration. The waking close
is the part the listener actually remembers.

### Lint messages have to be ACTIONABLE

The lint text is fed back to the model verbatim when a section is
rejected. "para 6 under 150 chars (3)" is useless if the actual
problem is a markdown divider — the model cannot turn "3 chars" into
"not a divider", and it "fixes" it by deleting text.

So markdown rules (`---`, `###`) have their **own** rule with their own
message, and every length complaint says what to do about it.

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

### The name is in the prompt AND in the weights

G is called **Sammonic**, and the name has to be in two places
because they do different jobs:

| | where | what it does |
|---|---|---|
| in context | `SYSTEM_PROMPT` opens with `You are Sammonic` | the model is *told* who it is at serve time |
| in the weights | `AI/datapipeline/identity.py` — the name is in the **assistant** turn | the model *knows* who it is |

A system prompt can only show a model a fact. Only a fine-tune can
put one in the weights, and only an assistant turn is trained on —
the trainer masks everything outside that span. So the identity rows
are the part that actually teaches the name; the prompt is what
makes it consistent at serve time.

The identity rows get their own system prompt on purpose. The script
prompt carries the format contract, and an identity answer violates
every clause of it — an assistant turn that contradicts its own system
prompt teaches the model to ignore the contract.

**The leak to watch for:** teaching a name creates a failure mode
that did not exist before — the model says *"I am Sammonic"* inside a
script. That text is spoken aloud by the TTS, mid-trance, and it
breaks the session. `IDENTITY_LEAK_RE` in `build_dataset.py` catches
it, and reports it as its own actionable problem. The pattern is
narrow on purpose: the name next to a first-person frame is a leak,
the bare word is not.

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
dataset↔chain prompt contract, the **plan's open-and-close property**
at twelve durations, the **adaptive budget's convergence**, the
**pipeline↔generator memory wiring**, the reference memory's
dump/clear lifecycle, and the pinned items. **200 offline checks, under
a second.**

The live run adds: a real script comes out with no illegal tag, a clean
sentence-boundary ending, a filled and bounded memory buffer that was
actually *read*, one dump and one clear per section, and a budget that
was respected.

To check the served **D** against the PyTorch model:

```powershell
python AI/export/check_serving.py --gguf <d>.gguf `
    --model D:\sammonic-models\answerdotai--ModernBERT-large `
    --arch modern-bert
```

A mismatch means the tokenization, the pooling type, or the sigmoid
placement is wrong — all three produce a server that answers
confidently and wrongly.
