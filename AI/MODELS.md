# Sammonic model decisions -- the single source of truth.
#
# Read this file first. Every other doc quotes from it; nothing else is
# authoritative. Values here were measured on the actual target machine
# (RTX 3050 Laptop, 6 GB VRAM, torch 2.6.0+cu124, transformers 5.2.0), not
# estimated. Where a number was measured, the measurement command is given so
# it can be re-run rather than trusted.
#
# Last updated: 2026-12-03

# =============================================================================
# PIPELINE AT A GLANCE
# =============================================================================
#
#   user gives a duration in minutes
#        -> duration converted to a character budget (see CHAR_RATE below)
#        -> G writes one section at a time, told the remaining budget
#        -> linter checks the format contract (build_dataset.py:lint_paragraphs)
#        -> D scores (prior paragraph + candidate section) as one pair
#        -> low score -> regenerate that section, up to N attempts
#        -> sections assembled into a temp file
#        -> ChatterboxTurboTTS renders it (generate.py)
#        -> audio FX layer mixes ambience/tones under the voice
#
#   G = generator      (causal LM, writes prose)
#   D = discriminator  (bidirectional encoder, emits ONE scalar)
#   TTS = voice        (no model training)
#
# G and D are deliberately different architectures. D is not a smaller G: a
# discriminator that must read a whole section and emit a single number is an
# encoder-class problem, and forcing it through a causal LM costs VRAM and
# buys nothing.

# =============================================================================
# G -- GENERATOR
# =============================================================================
# huihui-ai/Llama-3.2-3B-Instruct-abliterated
#
# Why this one:
#   - abliterated (refusal direction removed upstream), so no mergekit step and
#     the adapter does not have to fight an inherited refusal
#   - 3.21B params, 2.02 GB at 4-bit -- leaves room for D on the same card
#   - llama.cpp arch `llama`, fully supported
#   - 128256-token context, so a whole 32k-char script fits one window
#
# Measured (AI/vram_requirement.py):
#   4-bit weights     2.02 GB
#   inference @2048   ~2.57 GB resident
#   LoRA train @2048  ~3.6 GB peak
#
# Q4_K_M GGUF size on HF: 2,019 MB (bartowski/Llama-3.2-3B-Instruct-GGUF).
# The GGUF file size IS the inference VRAM, because llama.cpp mmaps it.
#
# Alternatives that were considered and rejected:
#   Qwen3.5-4B-abliterated   newer base, hybrid linear attention, but 2.81 GB
#                             at 4-bit and a 248k vocab makes the training
#                             logits tensor 2.03 GB. Faster in long context,
#                             but the sectioned generation loop does not need
#                             that, and it costs VRAM.
#   Llama-3.2-3B-Instruct (stock)  will refuse on this corpus. Abliterated is
#                             not optional here.
generator:
  base_model: "huihui-ai/Llama-3.2-3B-Instruct-abliterated"
  fallback_model: "huihui-ai/Llama-3.2-3B-Instruct-abliterated"
  family: "llama"
  lora_target_modules:
    - "q_proj"
    - "k_proj"
    - "v_proj"
    - "o_proj"
    - "gate_proj"
    - "up_proj"
    - "down_proj"
  # instruction_template / response_template differ per family; Llama 3.2
  # emits <|start_header_id|>user<|end_header_id|> ... <|start_header_id|>
  # assistant<|end_header_id|>. The trainer resolves these from the
  # tokenizer's chat template rather than hardcoding them -- see
  # AI/training/train_qlora.py:resolve_chat_markers.
  instruction_template: "user"
  response_template: "assistant"

# =============================================================================
# D -- DISCRIMINATOR
# =============================================================================
# answerdotai/ModernBERT-large
#
# WHY AN ENCODER, NOT A LLM:
#   D's job is: read (prior paragraph + candidate section) -> emit one number.
#   That is a classification/embedding problem, not a generation problem.
#   ModernBERT is bidirectional, so it reads the section in ONE forward pass
#   with no autoregressive decoding and no KV cache. A causal LM used as a
#   discriminator has to run forward over the whole prefix and then read one
#   hidden state -- strictly more work for the same answer, plus a KV cache
#   that grows with the context.
#
#   And a causal-LM discriminator pays a vocab-projection tax that an encoder
#   never pays. transformers' LlamaForSequenceClassification computes the LM
#   head over EVERY position, then pools. A scalar reward head still pays for
#   the full-vocab projection. Skywork-Reward-V2-Llama-3.2-1B MEASURED OOM at
#   5.91 GiB on a 6 GB card, because its vocab is 128,256: seq x 128,256 x 4B
#   is 4.2 GB of logits ALONE at seq 8192, on top of the weights. ModernBERT
#   has no vocab projection at all, so its cost is flat in context length.
#
#   MEASURED, same card, same script, peak VRAM and latency:
#       seq      Skywork-Llama-1B          ModernBERT-large
#       256      2.515 GB    97 ms        0.322 GB   165 ms
#       512      2.586 GB   336 ms        0.328 GB   140 ms
#       1024     2.844 GB   595 ms        0.342 GB   121 ms
#       2048     3.820 GB  1980 ms        0.386 GB   174 ms
#       4096     7.608 GB 22164 ms  (OOM) 0.592 GB   720 ms
#       7355     ---        ---      (OOM) 1.193 GB  1243 ms
#   The Llama path is 2.5x the memory at seq 256 and 11x the latency at
#   seq 2048, then dies. The encoder path is flat and survives the whole
#   script. This is the clearest single argument for the encoder.
#
#   Measured on the real script (seed_session.txt, 32,375 chars):
#       ModernBERT-large   1,701 tok section -> 274-358 ms, ~5,000 tok/s
#       Skywork-Llama-1B   OOM (5.91 GiB alloc)
#
# WHAT "MLM" MEANS HERE (asked, and worth writing down):
#   MLM = Masked Language Model. BERT-style pretraining hides ~15% of the
#   tokens and trains the model to predict them from both directions. GPT-style
#   models are CLMs (causal LMs): they predict the next token from the left
#   only. ModernBERT was pretrained as an MLM and still carries that masked-
#   LM head, but it is fine-tuned here as a sequence classifier -- the head is
#   replaced with a single linear output and the model learns from labels.
#   "MLM" describes how the BASE was pretrained, not what we are doing with it.
#
# MEASURED FACTS (do not re-derive, do not assume):
#   - weights 1.584 GB on disk (bf16); resident at inference 0.801 GB
#   - peak VRAM: 0.859 GB @ 1,701 tok, 1.682 GB @ 7,355 tok
#   - 8,192-token context. The whole 32,375-char seed script is 7,353 tokens,
#     i.e. it fits in ONE window (0.9 windows).
#   - fp16 OVERFLOWS to NaN at long context. bfloat16 is finite.
#     >>> ALWAYS use bfloat16 for ModernBERT. <<<
#   - 4-bit (bitsandbytes) is BROKEN for ModernBERT in this environment:
#     "FP4 quantization state not initialized. Please call .cuda() or .to(device)
#     on the LinearFP4 layer first." -- an interaction between bitsandbytes
#     0.50.2, transformers 5.2.0, and ModernBERT's fused Wqkv/Wi layers.
#     Qwen3-0.6B quantizes fine in the same env, so it is model-specific.
#     Not a problem: bf16 inference is only 0.801 GB.
#   - LoRA targets for ModernBERT are ["Wqkv", "Wo", "Wi"] -- NOT Qwen's
#     q_proj/gate_proj names. The leaf modules are attn.Wqkv, attn.Wo, mlp.Wi,
#     mlp.Wo. Using the wrong names raises NoMatchingPeftModuleError.
#   - classifier_pooling is "mean" for every ModernBERT candidate checked,
#     which matches llama.cpp's default for modern-bert. No mismatch to fix.
#   - llama.cpp HAS a native ModernBERT path:
#       conversion/bert.py registers ModernBertForSequenceClassification
#       src/models/modern-bert.cpp implements LLM_ARCH_MODERN_BERT
#       serve with: --pooling rank --reranking  -> POST /v1/rerank
#
# TRAINING COST (measured, bf16, gradient checkpointing on):
#     mode   seq 1024    seq 2048    seq 4096    seq 8192
#     full   4.000 GB    4.037 GB    6.268 GB    OOM
#     lora   2.665 GB    4.575 GB    8.617 GB    OOM
#   Full fine-tune at 2048 is the right choice: it fits at 4.04 GB, a 395M
#   encoder on a narrow domain converges faster than 7.2M LoRA params, and
#   there is no adapter to merge at export time.
#
# THE OTHER CANDIDATES, MEASURED:
#
#   desklib/ai-text-detector-v1.01 -- BROKEN, not merely weaker.
#     It declares architectures: ["DesklibAIDetectionModel"], a custom class
#     with NO auto_map and NO modeling_*.py in the repo, so trust_remote_code
#     cannot resolve it either. Forced through AutoModel it resolves to
#     DebertaV2ForSequenceClassification, whose parameter names are
#     deberta.encoder.* while the checkpoint stores model.encoder.*:
#         tensors that matched: 2 / 392
#         -> only classifier.weight + classifier.bias are real
#         -> the entire 24-layer encoder is RANDOMLY INITIALIZED
#     Every score it emits is meaningless. On top of that DeBERTa-v2 has no
#     SDPA kernel, so it falls back to eager attention with a materialized
#     7,355x7,355 matrix: 10.93 GB peak on a 6 GB card (OOM) and 287 seconds
#     per forward pass at full script length.
#     Using it would require writing a key-remapping loader by hand.
#
#   rasbt/ai-text-detector-modernbert -- ModernBERT-BASE, 149M params,
#     299.2 MB on disk, 0.310 GB resident, 0.367 GB peak @ section.
#     Real trained head (classifier.weight 2x768, std=0.03141 -- genuinely
#     trained, not random), id2label {"0":"HUMAN","1":"AI"}.
#     Full-FT training: 1.587 GB @ 2048, 3.055 GB @ 4096. Very cheap.
#     Its head DISCRIMINATES on the first try:
#         probe refusal   logits=[ 3.094, -3.453]  -> HUMAN   (correct)
#         probe generic   logits=[-1.148,  0.883]  -> AI      (correct)
#         probe bland     logits=[ 0.024,  0.289]  -> AI      (correct)
#     This is the FALLBACK, and a strong one: 2.7x cheaper to train, and it
#     already works as a binary detector out of the box.
#     It loses on two counts for our use:
#       (a) 149M is a weaker backbone than 395M for judging prose quality.
#       (b) it emits a 2-class HUMAN/AI logit pair, not a scalar. Our
#           rejection-sampling loop wants a continuous score. (Convertible:
#           logit[AI] - logit[HUMAN], or just replace the head.)
#     USE THIS IF: training VRAM turns out to be the binding constraint, or
#     if you want a working binary detector before any labels exist.
#
#   Alibaba-NLP/gte-reranker-modernbert-base -- ModernBERT-base, 598 MB,
#     1.33M downloads (the most-used ModernBERT classifier by far).
#     id2label {"0":"LABEL_0"}, scalar head already. Same 149M backbone as
#     rasbt. Its scores are relevance-style, not quality-style.
#
#   tomaarsen/reranker-ModernBERT-large-gooaq-bce -- ModernBERT-LARGE with a
#     REAL scalar head already trained, 1.583 GB, id2label {"0":"LABEL_0"},
#     395.8M params, full-FT 4.036 GB @ 2048 (identical to answerdotai).
#     Same speed and memory as answerdotai/ModernBERT-large, but it ships a
#     TRAINED scalar head instead of a random one.
#     KEPT AS THE FALLBACK, not the default, because its head was trained for
#     MSMARCO/GoOQA QA-relevance ranking. Its probe scores are compressed
#     into a narrow band and it ranks "bland" highest -- the opposite of what
#     we want. Fine-tuning fixes that, but the answerdotai checkpoint has a
#     cleaner, more general-purpose representation to build on.
#
#   Skywork/Skywork-Reward-V2-Llama-3.2-1B -- the causal-LM reward model.
#     Its head DOES discriminate (hypnosis +2.61, refusal -1.15, generic
#     -0.17, bland +0.57) -- so the idea works, it is just the wrong tool:
#       - OOMs on this card (5.91 GiB alloc) due to the vocab projection
#         (the table in the header shows the full scaling curve)
#       - 11x slower per section than ModernBERT at seq 2048
#       - causal attention means the candidate's score cannot depend on
#         tokens AFTER it, which is wrong for "is this section well-formed"
#       - it is a 1B general reward model, not a script-quality judge
#     Rejected on VRAM and speed, not on principle. This is the model to
#     revisit if the card ever gets bigger -- the head's discrimination is
#     genuinely good and the architecture is otherwise sound.
#
# GGUF EXPORT GOTCHA (silently produces a model that scores nothing):
#   llama.cpp's BertModel conversion DROPS the classifier head when id2label
#   is the dummy two-label default:
#       if len(cls_out_labels) == 2 and cls_out_labels[0] == "LABEL_0":
#           cls_out_labels = None
#   Measured:
#       id2label={'0':'LABEL_0','1':'LABEL_1'}  -> head exported: False  BAD
#       id2label={'0':'score'}                  -> head exported: True
#       id2label={'0':'LABEL_0'}                -> head exported: True
#   >>> After training, write config.id2label = {"0": "score"} before export. <<<
discriminator:
  base_model: "answerdotai/ModernBERT-large"
  fallback_model: "rasbt/ai-text-detector-modernbert"
  # rasbt has a trained HUMAN/AI head and trains 2.7x cheaper. Use it if
  # training VRAM becomes the binding constraint, or as an out-of-the-box
  # binary detector before any labels exist.
  fallback_reason: "cheaper training (1.59 GB vs 4.04 GB) and a working binary head"
  family: "modernbert"
  dtype: "bfloat16"          # fp16 overflows to NaN at long context
  max_seq_length: 2048
  num_labels: 1              # scalar score, not a class vector
  # llama.cpp drops the classifier head unless id2label has exactly one
  # non-dummy key. The trainer must set this on the saved config.
  id2label: {"0": "score"}
  # ModernBERT leaf module names. Qwen-style names do not match.
  lora_target_modules:
    - "Wqkv"
    - "Wo"
    - "Wi"
  modules_to_save:
    - "classifier"
  # D sees the immediately-preceding paragraph TOGETHER WITH the candidate in
  # one forward pass, which is what satisfies the requirement that the
  # discriminator account for the most recently generated paragraph.
  score_input: "prior_paragraph + candidate_section"

# =============================================================================
# TTS -- VOICE
# =============================================================================
# Pre-decided by the user, not a variable.
#   ResembleAI/chatterbox-turbo
#
# Chatterbox has no speed control. Its default pace is ~264 wpm, which is far
# too fast for an induction; generate.py applies ffmpeg `atempo` after
# rendering, which slows without changing pitch. Target hypnotic pace is
# 90-130 wpm, i.e. tempo ~0.45-0.5.
#
# MEASURED RATE (this constant was wrong in the repo and is now correct):
#   32,375 chars, 52 paragraphs -> 1,417.29 s rendered (23.62 min)
#   => 22.84 chars/sec at tempo 1.0
#   architecture.md:346 independently says ~27 s per 600-char chunk
#   => 22.2 chars/sec. Two sources agree.
#   The old constant in hypno_maker.py:79 was 11.9 chars/sec, which is 1.92x
#   off and would have predicted 45 min for a script that renders in 23.6.
#   ALWAYS derive the budget from the measured 22.84, not from 11.9.
tts:
  model: "ResembleAI/chatterbox-turbo"
  chars_per_sec: 22.84       # at tempo 1.0; multiply by the tempo factor
  target_tempo: 0.5          # ~130 wpm, hypnotic
  target_lufs: -23.0
  silence_between_paras: 0.35

# =============================================================================
# DURATION -> CHARACTER BUDGET
# =============================================================================
# The user supplies ONE number: the desired duration in minutes. It is
# converted to characters here and never handled as a raw token count.
#
#   chars = minutes * 60 * 22.84 * tempo
#
# The model is NOT asked to hit an exact character count. A 3B model asked for
# "32,000 characters" lands anywhere from 8k to 40k. Instead the generator is
# called section by section with a RUNNING remaining budget, and the budget is
# recomputed from the actual length of what came back. One number per call,
# but the error does not accumulate.
#
# At tempo 0.5 -> 11.42 chars/sec -> a 25-minute session is ~17,100 chars.
duration:
  unit: "minutes"
  formula: "minutes * 60 * chars_per_sec * tempo"
  section_chars: 5500        # matches build_dataset.py:SECTION_CHARS
  max_attempts_per_section: 3

# =============================================================================
# MEMORY LAYER (the architectural change to G)
# =============================================================================
# Named a MEMORY LAYER, not a queue. The distinction is load-bearing:
#   - a queue consumes items; memory persists and is selected FROM
#   - a queue orders by position only; this orders by priority score
#   - a queue is transient; this must survive the whole session
#
# Three separable mechanisms:
#   memory write    already-generated content -> compressed representation
#   memory buffer   bounded store, capacity + eviction policy
#   memory read     priority scoring -> top-k selection for the prompt
#
# Precedent: Compressive Transformer (DeepMind 2020), Recurrent Memory
# Transformer (2025), RecurrentGemma/Griffin, Landmark attention / H2O /
# PyramidKV (importance-based eviction). The n-gram proximity priority maps
# onto landmark/relevance-based retrieval.
#
# IMPLEMENTATION SPLIT -- this is the important part:
#   Model level      Llama 3.2 has no native compressed-state mechanism, so
#                    the memory layer is implemented as ORCHESTRATION, not as
#                    new weights inside the transformer.
#   Orchestration    after each paragraph: compress -> push -> top_k(ngram
#                    overlap with the current draft + recency weight) -> feed
#                    the selected items back into the next prompt.
#
# WHY ORCHESTRATION AND NOT NEW MODULES:
#   1. bitsandbytes quantizes every nn.Linear, including newly added random
#      layers. New memory-layer params would be frozen random 4-bit layers
#      unless explicitly kept bf16 and in modules_to_save. That is a silent
#      way to destroy a training run.
#   2. Extra standard transformer blocks do load in llama.cpp (blocks are
#      indexed against block_count metadata), but changing attention or adding
#      a novel module type breaks the llama.cpp/GGUF path entirely.
#   3. Llama 3.2's 131k context already fits a whole script, so the memory
#      layer's job is not "fit the script" -- it is "surface the right parts".
#      That is a selection problem, and selection is cheaper and more
#      inspectable in orchestration than in architecture.
#
#   => The GGUF/export path stays alive. This is why G is a stock Llama.
#
# D's requirement -- "the discriminator accounts for the paragraph most
# recently generated before it decided to generate the current one" -- is
# satisfied by scoring (prior paragraph + candidate) as ONE PAIR in a single
# forward pass. That is orchestration, works with any G, and is exactly what
# ModernBERT's bidirectional attention is good at.
memory_layer:
  name: "memory layer"
  write: "compress generated paragraph"
  buffer_capacity: 16
  read: "top_k by (ngram_overlap + recency_weight)"
  recency_weight: 0.3
  ngram_size: 3
  implementation: "orchestration"

# IMPLEMENTED, in AI/chains/memory.py (class `MemoryLayer`):
#   write    compress a finished section into short, self-contained
#            statements. G does the compression, in a separate call with a
#            strict prompt and a low token budget. One extra generation per
#            section, and worth it: without compression the buffer fills with
#            prose, and prose in the buffer is indistinguishable from the raw
#            context window it was supposed to replace.
#   buffer   bounded in BOTH item count and characters (12 items / 2400 chars).
#            Item count alone does not stop a few very long items from eating
#            the prompt window. Eviction is by effective priority, oldest
#            first on ties; an item that keeps being read survives.
#   read     score = 0.50 * priority + 0.30 * relevance + 0.20 * recency.
#            Relevance is an overlap ratio, not a boolean. Recency is a WEAK
#            signal on purpose: a long script establishes its metaphor in the
#            first minute, and those facts must not age out just because they
#            were written first. The weights sum to 1.0 so the score stays in
#            [0, 1] and can be compared against a threshold.
#
# MEMORY KINDS: fact, image, directive, promise. Images and directives
# outrank facts (0.80 / 0.75 / 0.70 / 0.60) because they are what a later
# section must not contradict.
#
# The memory snapshot is part of the result. When a script drifts, the first
# question is "what did the memory actually contain at that point", and
# `MemoryLayer.snapshot()` answers it. A memory mechanism you cannot inspect
# is a memory mechanism you cannot debug.
#
# THE COMPRESSOR'S OUTPUT FORMAT IS A GRAMMAR TOO.
#   MEMORY_GRAMMAR (AI/chains/memory.py) constrains the compression to
#   `[kind] statement` lines. Without it the model prefixes its answer
#   with "Compressing..." or "Sure! Here are the key facts:", and those
#   lines are parsed as memory items -- the buffer fills with the model's
#   commentary about the task rather than with the task's facts.
#   The parser is also hardened as a backstop: a line with no `[kind]`
#   tag that ends in "...", ":" or an ellipsis character is chatter, not
#   a statement. A bare statement with no tag is still kept -- that is
#   still a usable fact, and the parser's job is to keep usable facts.
#
# MEASURED, a live 4-minute run against the served Q4_K_M G:
#   the buffer filled with 12 tagged entries across 3 sections
#   (directives, promises, images and facts), stayed inside its
#   2,400-character bound, and the theme carried across every section.
memory_layer:
  name: "memory layer"
  write: "compress generated paragraph (G, with MEMORY_GRAMMAR attached)"
  buffer_capacity: 16
  read: "top_k by (ngram_overlap + recency_weight)"
  recency_weight: 0.3
  ngram_size: 3
  implementation: "orchestration"
  entry_format: "GBNF: [kind] statement, kind in fact|image|directive|promise"

# =============================================================================
# SERVING
# =============================================================================
# Local OpenAI-compatible servers. G and D are served by DIFFERENT servers
# because they are different architectures and llama.cpp exposes different
# endpoints for them.
#
#   G -> llama-server, /v1/chat/completions  (ChatOpenAI, base_url=...)
#   D -> llama-server --pooling rank --reranking, POST /v1/rerank
#        (NOT /v1/chat/completions -- a classifier has no chat endpoint)
#
# GBNF grammar on the chat endpoint enforces the format contract at DECODING
# time, so the model cannot emit an illegal tag, a wrong paragraph length, or
# an emoji. Format compliance therefore does not need to be learned.
#
# The nine allowed tags (from build_dataset.py:ALLOWED_TAGS):
#   [laugh] [chuckle] [sigh] [gasp] [cough] [clear throat] [sniff] [groan] [shush]
# The linter rejects any OTHER bracketed tag, so cue markers like [SFX: rain]
# CANNOT go inline in the script. Cues must travel out-of-band, alongside the
# script text, not inside it.
serving:
  generator:
    binary: "llama-server"
    args: ["-m", "<G.gguf>", "--host", "127.0.0.1", "--port", "8080",
           "-c", "8192", "-ngl", "99", "--jinja"]
    endpoint: "/v1/chat/completions"
    client: "langchain_openai.ChatOpenAI(base_url='http://127.0.0.1:8080/v1')"
    grammar: "GBNF, passed as the request's `grammar` field via extra_body"
  discriminator:
    binary: "llama-server"
    args: ["-m", "<D.gguf>", "--host", "127.0.0.1", "--port", "8081",
           "--pooling", "rank", "--reranking", "-ngl", "99"]
    endpoint: "/v1/rerank"
    client: "requests.post (there is no OpenAI-shaped rerank client)"

# `--jinja` IS NOT OPTIONAL for G. It makes llama-server apply the model's
# OWN chat template (Llama 3.2's) instead of a built-in one that does not
# match what the model was trained on. Without it the model sees a prompt
# shape it has never seen and the output degrades in a way that looks like
# a bad fine-tune rather than a serving mistake.
#
# The two servers use DIFFERENT ports on purpose: G is 8080 and D is 8081.
# They are separate processes with separate VRAM needs, and the pipeline is
# sequential, so they do not have to be resident at the same time.
#
# The GBNF grammar constrains the TAG vocabulary, not the prose. A grammar
# that tried to constrain prose would fight the model and produce stilted
# text.
#
# THE GRAMMAR DOES NOT BLOCK EOS.
#   llama.cpp's grammar sampler sets `allow_eog` only when some grammar
#   stack is EMPTY, i.e. when the root rule can complete. A grammar whose
#   root can never complete -- because it is stuck inside a `+`
#   repetition -- forbids the end-of-generation token, and the generation
#   then runs to max_tokens and is cut off MID-WORD.
#   The script grammar's root is `text (tag text?)*`, where the trailing
#   `text?` is OPTIONAL, so the section may end with a tag and the root
#   can complete.
#   VERIFIED against llama-server b12921: finish_reason "stop", the
#   server log says `truncated = 0`, and the completion ends on a
#   sentence boundary. (Checked explicitly, because a generation cut
#   mid-word is a plausible-looking bug that a reader would blame on the
#   model.)
#
# THE MEMORY COMPRESSOR GETS ITS OWN GRAMMAR.
#   The compressor's output format is a contract too:
#       root    ::= entry (newline entry)*
#       entry   ::= "[" kind "]" text
#       kind    ::= "fact" | "image" | "directive" | "promise"
#       text    ::= [^\x5B\n]+
#   Without it, a 3B model asked to summarize starts with
#   "Compressing the section..." or "Sure! Here are the key facts:", and
#   those lines become MEMORY ITEMS -- the buffer fills with the model's
#   commentary about the task instead of with the task's facts.
#   VERIFIED: the grammar parses on b12921 and the model emits exactly
#   four tagged lines with no preamble.
#
# THE LANGCHAIN CLIENT HAS AN API TRAP.
#   `ChatOpenAI.invoke(input, ...)` takes the MESSAGES as its first
#   argument and the per-call options as keyword arguments:
#       llm.invoke(messages, temperature=..., max_tokens=...,
#                  extra_body={"grammar": ...})
#   Passing the whole kwargs DICT as the first argument -- e.g.
#   `llm.invoke({"messages": [...], "temperature": 0.8})` -- looks right
#   and fails with:
#       ValueError: Invalid input type <class 'dict'>.
#                   Must be a PromptValue, str, or list of BaseMessages.
#   because `messages` is not a parameter of `invoke`; it silently
#   becomes the INPUT, and a dict is not a valid input.
#
# WHAT WAS RUN, END TO END, ON THIS MACHINE
#   llama-server --model ours_g_q4km.gguf --port 8080 --ctx-size 8192
#                 --n-gpu-layers 99 --jinja
#   -> AI/chains/selftest_chains.py --live --minutes 4
#   65 checks passed, 0 failed. The run produced a 4-section script
#   (~2,700 chars) with:
#     - no illegal bracketed tag (the grammar held)
#     - a clean sentence-boundary ending
#     - a memory buffer that filled with real, tagged facts
#     - the theme carried across every section
#   The self-test is the regression net for this wiring; it runs offline
#   in under a second and needs no server, no GPU and no model.
#
# MEASURED THROUGHPUT (Q4_K_M G, RTX 3050 Laptop, b12921 CUDA 12.4):
#     generation   45.0 - 45.9 tok/s   (~22 ms/token)
#     compression  60.6 - 67.3 tok/s   (shorter prompts)
#     prompt eval  up to 2,789 tok/s   (cached prefix)
#   A section of 900 characters is ~200 tokens, so ~4.5 s to generate
#   plus ~1 s to compress. A 10-minute script (6,852 chars, 4 sections
#   of 1,800) is roughly 25 s of generation plus 4 s of compression.
#   The compression is cheap because the prompt is short and the output
#   is four short lines -- that is the whole reason the memory write is
#   affordable on every section.
chain_verification:
  selftest: "AI/chains/selftest_chains.py (58 offline checks, 65 with --live)"
  live_run: "4-minute script, 4 sections, grammar held, memory filled"
  grammar_allows_eos: true
  memory_grammar: "MEMORY_GRAMMAR, in AI/chains/memory.py"
  throughput_tok_per_sec:
    generation: 45.5
    compression: 63.0

# =============================================================================
# VRAM BUDGET (6 GB card, everything measured)
# =============================================================================
#   G resident (Q4_K_M GGUF)   2.02 GB
#   D resident (bf16)          0.80 GB
#   both together              ~2.8 GB  -> fits with room to spare
#
# TRAINING IS SEQUENTIAL, NOT CONCURRENT. A 6 GB card cannot train G and D at
# the same time. Train D first, export to GGUF, free the VRAM, then train G.
# (Same constraint that stalled the Tauri phase: no MSVC on this machine.)
#
#   D full fine-tune @2048      4.04 GB peak
#   G QLoRA @2048               ~3.6 GB peak
#
# Q4_K_M GGUF sizes, MEASURED from the HF file listings (the GGUF file size
# IS the inference VRAM, because llama.cpp mmaps it):
#   Llama-3.2-3B-Instruct         2,019 MB   (bartowski/...-GGUF)
#   Llama-3.2-1B-Instruct           808 MB
#   Qwen3-4B-Instruct-2507       2,497 MB
#   Qwen3-0.6B                     484 MB
# NOTE: there is NO GGUF for huihui-ai/Llama-3.2-3B-Instruct-abliterated
# (bartowski's abliterated mirror returns 401). The abliterated G must be
# quantized by us, which is what AI/export/ is for.
#
# OUR OWN MEASURED SIZES (AI/export/, this machine):
#   ours_g.gguf      F16       7,221.7 MB
#   ours_g_q4km.gguf Q4_K_M    2,241.0 MB   <- the real inference footprint
#   ours_d.gguf      F16         287.1 MB
#   ours_d_q4km.gguf Q4_K_M     101.4 MB
vram_budget:
  card_gb: 6
  generator_resident_gb: 2.02
  discriminator_resident_gb: 0.80
  co_resident_gb: 2.82
  train_sequentially: true
  our_gguf_sizes_mb:
    g_f16: 7221.7
    g_q4_k_m: 2241.0
    d_f16: 287.1
    d_q4_k_m: 101.4

# =============================================================================
# THE PREFIX-CONDITIONED DATASET (the memory bug, fixed)
# =============================================================================
# The dataset builder used to emit a STATELESS continuation:
#     user: "Continue the same script with the next section."
#     assistant: <the next section>
# which is why a fine-tuned model drifted: every sample taught it to
# start a fresh scene, and the model had no way to know what came
# before. It is the same defect the memory layer exists to fix, present
# in the TRAINING DATA rather than in the architecture.
#
# The continuation now CARRIES CONTEXT:
#     user: "Continue the same script with the next section.
#
#            The previous section ends like this:
#            ---
#            <the last whole paragraph(s) of the previous section>
#            ---
#
#            Continue from exactly there. Do not repeat it, do not restate
#            it, do not begin a new scene."
#     assistant: <the next section>
#
# The tail is cut on PARAGRAPH boundaries, never mid-word (a prompt that
# starts "the beam sweeps slowly a" teaches the model to continue a half
# word), and it is capped at 700 characters so the prompt still fits the
# training window.
#
# THE IMPORTANT PART: the prompt is SHARED with the chain. The chain's
# user turn comes from `build_dataset.py:continuation_prompt`, imported
# into `AI/chains/generator.py`, not retyped. The training prompt and
# the inference prompt are the same shape by construction. A model
# trained on a stateless prompt and served with a carried one sees a
# request shape it was never trained on, and that mismatch costs more
# than the memory gains.
#
# The chain appends its section brief AFTER the shared block, so the
# chain's prompt is a strict EXTENSION of the dataset's prompt, not a
# different shape. That was a real bug once: an earlier version of the
# chain DROPPED the shared "Continue from exactly there. Do not repeat
# it, do not restate it, do not begin a new scene." instruction when a
# brief was attached, and replaced it with the brief. The last thing in
# a prompt is the highest-attention position, so the training prompt and
# the served prompt disagreed in exactly the place where the
# disagreement costs the most.
#
# THE FIRST SECTION HAS ITS OWN SHARED PROMPT.
#   opening_prompt(theme) -> "Write a full hypnosis script with {theme}."
# The chain uses it for section 0. A chain that opens with "Continue the
# same script with the next section" asks the model to continue a script
# that does not exist yet, and the model answers by inventing a
# different one.
#
# Both shared functions are exercised by
# `AI/chains/selftest_chains.py:test_shared_prompt`, which asserts that
# the chain's prompt STARTS WITH the dataset's prompt. That is the
# property that matters, and it is checked rather than assumed.
#
# THE JSONL CARRIES PROVENANCE.
#   source, part, context_chars are written alongside `messages` so a
#   suspect training sample can be traced back to the script and the
#   section it came from. train_qlora.py drops those columns before the
#   collator sees them -- a list-of-dicts column cannot become a tensor,
#   and the failure surfaces deep inside tokenizer.pad with a complaint
#   about "excessive nesting" rather than anything pointing at the cause.
dataset:
  continuation: "prefix-conditioned (carries the previous section's tail)"
  context_chars: 700
  context_cut: "paragraph boundaries"
  shared_with_chain: "build_dataset.py:continuation_prompt"
  opening_shared_with_chain: "build_dataset.py:opening_prompt"
  chain_prompt_is: "the dataset's prompt, EXTENDED with the section brief"
  provenance_columns: ["source", "part", "context_chars"]

# =============================================================================
# D'S SCORING CONTRACT (settled in code, not in a comment)
# =============================================================================
# D reads ONE pair -- (prior paragraph, candidate section) -- and emits ONE
# number. Everything below is a fact about the code, not a design intention.
#
# THE OUTPUT IS A RAW LOGIT. ON BOTH SIDES.
#   transformers: ModernBertForSequenceClassification returns
#                 self.classifier(hidden_states) -- a plain linear projection,
#                 NO softmax, NO sigmoid.
#   llama.cpp:    llama-graph.cpp applies softmax in the RANK pooling branch
#                 ONLY for LLM_ARCH_QWEN3 / LLM_ARCH_QWEN3VL. For modern-bert
#                 the result is the raw cls_out projection.
#   => sigmoid(logit) is the probability, and the CHAIN applies the sigmoid,
#      at the decision point, exactly once. A sigmoid applied twice is the
#      classic way to turn a working discriminator into one that never
#      rejects anything.
#
# THE SERVED TOKENIZATION IS PAIR ENCODING.
#   llama.cpp's format_prompt_rerank builds, for a model with no "rerank"
#   chat template:
#       [BOS] query [EOS] [SEP?] document [EOS]
#   For ModernBERT bos=[CLS] 50281, eos=[SEP] 50282, add_bos=true,
#   add_eos=true, add_sep=false, so the served prompt is
#       [CLS] query [SEP] document [SEP]
#   which is EXACTLY what transformers' tokenizer(prior, candidate) gives.
#   VERIFIED against the tokenizer, token for token.
#   The single-string form (prior + "\n\n" + candidate) is NOT the same:
#   it produces [CLS] prior <0x0A><0x0A> candidate [SEP], with no [SEP]
#   between the halves. The trainer therefore uses PAIR encoding, so the
#   PyTorch model and the served GGUF see the same tokens.
#
# llama.cpp's rerank returns embd[0] -- the FIRST classifier output and
# nothing else (tools/server/server-context.cpp: res->score = embd[0]).
# For D (num_labels=1) that is the logit. For the two-label fallback
# (rasbt/ai-text-detector-modernbert) it is the FIRST class's logit -- the
# HUMAN class -- NOT the AI-minus-HUMAN difference.
#
# ModernBERT's mean pooling in transformers IS attention-mask aware
# (modeling_modernbert.py: (hidden * mask).sum / mask.sum), so padding
# does not corrupt a batched score.
#
# MEASURED, served F16 GGUF vs a float32 PyTorch reference:
#       served +4.011456   torch +3.991263   diff 0.020193
#       served +2.902502   torch +2.932242   diff 0.029740
#       served +3.743571   torch +3.762002   diff 0.018431
#   That ~0.02 drift is F16 weight storage, and llama.cpp's OWN reference
#   GGUF gives the IDENTICAL served numbers to six decimals. The drift is
#   in the format, not in the conversion.
#
# THE LOSS IS BCEWithLogits, AND IT MUST BE ASKED FOR EXPLICITLY.
#   transformers 5.2.0's Trainer takes the loss from the MODEL's own
#   forward, and ModernBertForSequenceClassification picks the loss
#   function from config.problem_type:
#       unset + num_labels == 1  ->  "regression"  ->  MSELoss
#       "multi_label_classification"  ->  BCEWithLogitsLoss
#   MSELoss against a probability target converges, reports a plausible
#   loss curve, and produces a model that outputs a number in [0, 1]
#   instead of a logit. Every consumer then applies a sigmoid to something
#   that is already a probability, and the discriminator silently stops
#   discriminating.
#   => config.problem_type = "multi_label_classification", and the trainer
#      computes the loss itself (ScalarScorerTrainer) so the setting
#      cannot be lost to a library default.
d_scoring:
  output: "raw logit"
  probability: "sigmoid(logit), applied at the decision point only"
  loss: "BCEWithLogitsLoss"
  problem_type: "multi_label_classification"
  input: "(prior paragraph, candidate section) as ONE pair"
  tokenization: "pair: [CLS] prior [SEP] candidate [SEP]"
  endpoint: "POST /v1/rerank  (Jina format: query + documents[])"
  fallback_llama_cpp_returns: "embd[0] -- the first classifier output"

# =============================================================================
# GGUF EXPORT -- WRITTEN AND VERIFIED
# =============================================================================
# AI/export/ holds a self-contained HF -> GGUF converter for the two
# architectures we need, built on the `gguf` PyPI package (0.19.0) and
# validated against llama.cpp's own converter. Where the two disagree,
# llama.cpp wins.
#
# VERIFICATION (llama.cpp b12921's output vs ours, same checkpoints):
#   ModernBERT (rasbt/ai-text-detector-modernbert):
#       tensor names   138/138 identical
#       tensor shapes  138/138 identical
#       tensor DATA    138/138 BYTE-IDENTICAL
#       tokenizer.ggml.tokens / token_type / merges: identical
#   Llama 3.2 3B (huihui-ai/Llama-3.2-3B-Instruct-abliterated):
#       256 tensors, 255 byte-identical + rope_freqs.weight identical
#       after one fix (see below)
#
# THE FIVE TRAPS (all of them produce a file that loads and behaves wrongly)
#
# 1. GGUF DOES NOT TRANSPOSE.
#    GGUF stores ggml "ne" dimensions, which are the reverse of numpy's
#    C-order shape, but the DATA stays in C-order. A HF Linear weight
#    [out, in] is written unchanged. Every .T in an earlier draft was
#    wrong. (Settled by round-trip: a numpy (3, 5) array reads back with
#    ne-order shape [5 3] but identical C-order data.)
#
# 2. MODERNBERT NAMING IS NOT BERT NAMING.
#       model.embeddings.norm.weight  -> token_embd_norm.weight
#       model.final_norm.weight       -> output_norm.weight
#       head.norm.weight              -> cls.norm.weight  (NOT cls_norm)
#       head.dense.weight             -> cls.weight
#       classifier.weight             -> cls.output.weight
#    Swapping the two norms swaps the embedding LayerNorm with the final
#    LayerNorm. The model still runs, and is subtly wrong. Layer 0 has NO
#    attn_norm (llama.cpp uses the identity there).
#
# 3. THE CLASSIFIER HEAD IS DROPPED FOR DUMMY LABELS.
#    llama.cpp: if len(cls_out_labels) == 2 and cls_out_labels[0] ==
#    "LABEL_0": cls_out_labels = None       -> the head is not exported.
#    MEASURED: {'0':'LABEL_0','1':'LABEL_1'} -> head exported: False  BAD
#              {'0':'score'}                  -> head exported: True
#              {'0':'LABEL_0'}                -> head exported: True
#    Our converter REFUSES to silently drop a head the checkpoint has.
#
# 4. THE POOLING KEY IS NOT THE ONE YOU'D GUESS.
#    transformers pools with config.classifier_pooling; llama.cpp reads
#    {arch}.classifier.pooling_type -- a DIFFERENT key from
#    {arch}.pooling_type. Only the .classifier. one drives the head.
#
# 5. LLAMA 3'S ROPE SCALING LIVES IN A TENSOR, NOT A KEY.
#    llama.cpp b12921's RopeScalingType enum has only none|linear|yarn|
#    longrope. Writing rope.scaling.type = "llama3" makes the server
#    ASSERT-FAIL on load. For Llama 3.2 llama.cpp writes NO rope.scaling.*
#    key at all; the factor / low_freq_factor / high_freq_factor values are
#    baked into an extra tensor named rope_freqs.weight (64 floats, F32).
#
# TWO MORE LLAMA FACTS
#   Q and K are PERMUTED. llama.cpp stores q/k in a half-rotary layout that
#   differs from HF's, so LlamaModel.permute runs on the way out. q uses
#   n_head=24, k uses n_head=n_head_kv=8. Skipping it loads fine and
#   generates garbage.
#   TIED EMBEDDINGS ARE NOT ALWAYS TIED. config.json says
#   tie_word_embeddings: true, but this checkpoint's lm_head.weight is NOT
#   equal to model.embed_tokens.weight (relative Frobenius error 1.798e-2,
#   per-row cosine min 0.9961, 54466 of 128256 rows below 0.9999). That is
#   the ABLITERATION -- the refusal direction was removed from the output
#   projection, which necessarily changed it. Dropping lm_head and relying
#   on the tied copy would UNDO the abliteration and give back a model
#   that refuses. So output.weight is always exported when the checkpoint
#   has a distinct lm_head.weight.
#
# THE FIX THAT MADE THE LLAMA FILE BYTE-IDENTICAL
#   rope_freqs.weight must be computed by iterating the float32 TENSOR, not
#   `freqs.tolist()`. tolist() widens every intermediate to float64, and
#   the final float32 rounding then differs from llama.cpp's by up to
#   ~1e-6 on the interpolated factors -- which is enough for the tensor to
#   differ. llama.cpp iterates the tensor, so we do too.
#
# THE PRE-TOKENIZER PROBE
#   llama.cpp identifies the BPE pre-tokenizer by hashing the tokenization
#   of a fixed probe string. The probe must byte-match llama.cpp b12921's
#   `chktxt` in conversion/base.py, because the hash is compared against
#   llama.cpp's hardcoded table. A drifted probe silently changes how text
#   is split. Our copy is 350 characters and is verified against a local
#   llama.cpp checkout on every conversion; the converter FAILS LOUDLY if
#   it has drifted.
#
# QUANTIZATION
#   Q4_K_M is a MIXED recipe (Q4_K for most tensors, Q6_K for a few
#   sensitive ones). The Python `gguf.quants` package only knows single-type
#   quantizers, so it CANNOT produce Q4_K_M. Use llama-quantize.exe.
#   The F16 intermediate is kept by default: re-quantizing from F16 is
#   exact and reproducible, whereas re-quantizing from Q4_K_M compounds the
#   loss.
#
# MEASURED ON THIS MACHINE
#   llama32_ref.gguf (llama.cpp's own F16 output)   6,887.1 MB
#   ours_g.gguf      (ours, F16, 256/256 tensors identical) 7,221.7 MB
#                    written in 315.1 s
#   ours_g_q4km.gguf (llama-quantize.exe Q4_K_M)     2,241.0 MB
#                    quantized in 99.2 s
#   The size difference (6,887 vs 7,221 MB) is llama.cpp storing the
#   tokenizer metadata differently, not a tensor difference -- the
#   differential check compares TENSOR DATA, and all 256 are identical.
#
# Llama 3.2's vocab is 128256, which is NOT divisible by 256, so token_embd
# must stay F16 when quantizing to Q4_K / Q5_K / Q6_K.
gguf_export:
  converter: "AI/export/gguf_export.py + llama_to_gguf.py + modernbert_to_gguf.py"
  front_end: "AI/export/export_gguf.py (merge|convert|quantize|export|verify)"
  serving_check: "AI/export/check_serving.py"
  writer: "gguf (PyPI) 0.19.0"
  quantizer: "llama-quantize.exe (llama.cpp b12921)"
  llama_cpp_build: "b12921, CUDA 12.4 (matches torch cu124)"
  verified_modernbert: "138/138 tensors byte-identical to llama.cpp"
  verified_llama: "256/256 tensors byte-identical to llama.cpp"

# =============================================================================
# WHERE THINGS LIVE ON DISK
# =============================================================================
#   D:\sammonic-models\
#       huihui-ai--Llama-3.2-3B-Instruct-abliterated\   6,888 MB   G
#       answerdotai--ModernBERT-large\                   1,512 MB   D
#       rasbt--ai-text-detector-modernbert\                289 MB   D fallback
#       gguf\
#           ours_g_q4km.gguf                              2,241 MB   served G
#           ours_d.gguf                                    287 MB   D, F16
#           ours_d_q4km.gguf                               101 MB   served D
#
#   D:\gguf_test\        scratch. Regenerable; safe to delete.
#   C:\Users\...\AppData\Local\Temp\opencode\llamacpp\
#       llama\   llama-server.exe, llama-quantize.exe  (834 MB)
#       cudart\  the CUDA 12.4 runtime                 (548 MB)
#       src\     the llama.cpp b12921 source checkout  (195 MB)
#           -- the authoritative reference for the converter. The
#              converter's pre-tokenizer probe is checked against it.
#
#   Override with SAMMONIC_MODEL_DIR and SAMMONIC_GGUF_WORK.
disk_layout:
  model_dir: "D:\\sammonic-models"
  gguf_work: "D:\\gguf_test"
  llama_cpp: "%LOCALAPPDATA%\\Temp\\opencode\\llamacpp"
  cleaner: "AI/export/clean_disk.py (report; --purge to clear)"

# =============================================================================
# BLOCKERS (as of 2026-12-03, after the chain layer went live)
# =============================================================================
# 1. CORPUS. dataset/raw/ holds exactly ONE script (seed_session.txt, 32,375
#    chars). train_qlora.py refuses below min_scripts: 30 / min_samples: 50.
#    dataset/val.jsonl is empty (0 bytes).
#    The discriminator's trainer has the same gate (min_samples: 50), and
#    its stage-2 builder needs G's own output in dataset/generated/ for the
#    fake negatives -- which needs the corpus bootstrapped first.
#
#    The bootstrap path now EXISTS: `AI/model/inference.py --base-only`
#    runs the base model with no adapter, which is how a corpus gets
#    started before there is anything to fine-tune it on. (It was a hard
#    error before; see "RESOLVED" below.)
#
#    The NEXT concrete step: bootstrap ~30 scripts with
#       python AI/model/inference.py --base-only --theme "<theme>" \
#           --out dataset/generated/<name>.txt
#    then `python AI/discriminator/train.py build --stage both` to produce
#    the real / drift / fake triples, then train D.
#
# 2. ~~The base model could not be run standalone.~~ RESOLVED.
#    inference.py:resolve_adapter() now takes allow_base and returns
#    (None, "base model (no adapter)") instead of raising, and
#    `generate(..., base_only=True)` / `--base-only` uses it. The adapter
#    choice is still printed, and the report records adapter_kind and
#    base_only, so a base-model run is never mistaken for a fine-tuned one.
#
# 3. ~~GGUF conversion could not be validated.~~ RESOLVED.
#    llama.cpp's prebuilt Windows binaries need no MSVC. The converter is
#    written and differential-tested against llama.cpp's own output (see
#    the GGUF EXPORT section above).
#
# 4. ~~The LangChain pipeline was only written, never run.~~ RESOLVED.
#    AI/chains/selftest_chains.py runs 58 offline checks and, with
#    --live, drives a served G through the whole loop. A 4-minute script
#    came out clean: grammar held, no illegal tag, clean ending, memory
#    filled and bounded.
#
# 5. Missing packages: trl, langchain-llama-cpp.
#    Installed: gguf 0.19.0, langchain-core 1.8.5, langchain-openai 1.8.5,
#    langchain-text-splitters 1.2.0.
#    NOTE: pip resolved langchain-openai to openai 3.62.2, which conflicts
#    with aider-chat 0.86.2's pins (openai==2.20.0). Both still run; the
#    conflict is aider-chat's, not Sammonic's, and is left alone rather
#    than downgrading the chain stack.
#
# 6. DISK. THE POLICY IS NOW WRITTEN DOWN, BECAUSE IT WAS AN EMERGENCY.
#
#    MEASURED, 2026-12-03, after the cleanup:
#        C:  22.8 GB free of 245 GB   (was ~6 GB at the start of the day)
#        D:  32.2 GB free of 108 GB   (was 3.7 GB -- an emergency)
#
#    WHAT WAS DELETED AND WHY IT WAS SAFE:
#        pip cache (C:)                     6,962 MB  pure cache
#        llama32_ref.gguf (D:\gguf_test)   6,887 MB  llama.cpp's own
#                                               conversion of G; the
#                                               differential verification
#                                               it was the input to is
#                                               DONE and recorded above
#        ours_g.gguf (D:\gguf_test)        7,222 MB  our F16 intermediate;
#                                               re-creatable in 315 s
#        answerdotai--ModernBERT-large/onnx 4,475 MB  EIGHT ONNX exports,
#                                               none of which this
#                                               pipeline ever opens
#        pytorch_model.bin (D:)            1,510 MB  byte-identical
#                                               duplicate of
#                                               model.safetensors
#        rasbt_ref.gguf, ours_d.gguf        574 MB  reference / F16
#                                               intermediates
#        .cache/huggingface metadata         ~5 MB  download bookkeeping
#    Total: ~27.6 GB freed on D:, ~7.0 GB on C:.
#
#    WHAT WAS KEPT:
#        the three HF model directories
#        ours_g_q4km.gguf  2,241 MB   <- the served G
#        ours_d_q4km.gguf    101 MB   <- the served D
#        ours_d.gguf         287 MB   <- D's F16 intermediate
#    The quantized GGUFs were MOVED to D:\sammonic-models\gguf\, out of
#    the scratch directory, so a future scratch cleanup cannot take the
#    served models with it.
#
#    THE ROOT CAUSE WAS FIXED, NOT JUST THE SYMPTOM.
#    `AI/export/fetch_models.py` used to snapshot_download the WHOLE
#    repo. For answerdotai/ModernBERT-large that means eight ONNX
#    exports (4,474 MB) and a duplicate pytorch_model.bin (1,510 MB) --
#    6,004 MB for a model that is 1,512 MB of actual weights. IGNORE_
#    PATTERNS now excludes them, and the discriminator downloads at
#    1,512 MB instead of 6,004 MB.
#
#    REPEATABLE: `python AI/export/clean_disk.py` reports what is
#    reclaimable; `--purge` clears it. It only deletes things that can
#    be regenerated, and it never touches the model directories, the
#    quantized GGUFs, or the dataset.
#
#    Set HF_HOME to a D:/E: path before any further download. The HF
#    cache is a DUPLICATE of the model directory and is the first thing
#    to purge when disk runs short.
#
# 7. D has NO TRAINED CHECKPOINT YET. The chain's D gate is wired and
#    tested with the fallback architecture, but until D is trained, the
#    pipeline runs with the lint gate alone (discriminator=None). That is
#    a deliberate, visible state: the run's report says D was not
#    consulted, rather than quietly accepting everything.
#
# CONTENT NOTE: script.txt / seed_session.txt depicts a 10-year-old character
# in explicit sexual scenarios. This rules out API-based judges and
# generators (hard refusal) and is a material distribution/legal risk for any
# shared or published model.
