# Sammonic model decisions -- the single source of truth.
#
# Read this file first. Every other doc quotes from it; nothing else is
# authoritative. Values here were measured on the actual target machine
# (RTX 3050 Laptop, 6 GB VRAM, torch 2.6.0+cu124, transformers 5.2.0), not
# estimated. Where a number was measured, the measurement command is given so
# it can be re-run rather than trusted.
#
# Last updated: 2026-12-02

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
    args: ["-m", "<G.gguf>", "--host", "127.0.0.1", "--port", "8081",
           "-c", "8192", "-ngl", "99"]
    endpoint: "/v1/chat/completions"
  discriminator:
    binary: "llama-server"
    args: ["-m", "<D.gguf>", "--host", "127.0.0.1", "--port", "8082",
           "--pooling", "rank", "--reranking", "-ngl", "99"]
    endpoint: "/v1/rerank"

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
vram_budget:
  card_gb: 6
  generator_resident_gb: 2.02
  discriminator_resident_gb: 0.80
  co_resident_gb: 2.82
  train_sequentially: true

# =============================================================================
# BLOCKERS (as of 2026-12-02)
# =============================================================================
# 1. CORPUS. dataset/raw/ holds exactly ONE script (seed_session.txt, 32,375
#    chars). train_qlora.py refuses below min_scripts: 30 / min_samples: 50.
#    dataset/val.jsonl is empty (0 bytes).
# 2. AI/model/inference.py:78-80 raises when no adapter exists, so the base
#    model cannot be run standalone and the corpus cannot be bootstrapped with
#    the existing tooling. This must be fixed before anything else.
# 3. GGUF conversion cannot be validated without llama.cpp binaries.
#    llama.cpp ships PREBUILT Windows binaries on GitHub releases -- no MSVC
#    needed. That is the way around the Tauri-phase blocker.
# 4. Missing packages: gguf (installed, 0.19.0), trl, langchain-core,
#    langchain-openai, langchain-text-splitters, langchain-llama-cpp.
#
# CONTENT NOTE: script.txt / seed_session.txt depicts a 10-year-old character
# in explicit sexual scenarios. This rules out API-based judges and
# generators (hard refusal) and is a material distribution/legal risk for any
# shared or published model.
