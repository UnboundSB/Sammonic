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
#        -> the PLAN: induction first, close last, the middle repeats
#        -> G writes one section at a time, told how many PARAGRAPHS to write
#        -> linter checks the format contract (build_dataset.py:lint_paragraphs)
#        -> D scores (prior paragraph + candidate section) as one pair
#        -> low score -> regenerate that section, up to N attempts
#        -> the section's budget is recalibrated from the model's measured yield
#        -> sections assembled into the script file
#        -> the llama-servers are STOPPED and the card is handed over
#        -> ChatterboxTurboTTS renders it (generate.py)
#        -> the tempo pass runs (atempo 0.5)
#        -> the audio FX layer mixes ambience/tones under the finished master
#
#   G = generator      (causal LM, writes prose)
#   D = discriminator  (bidirectional encoder, emits ONE scalar)
#   TTS = voice        (no model training)
#
# G and D are deliberately different architectures. D is not a smaller G: a
# discriminator that must read a whole section and emit a single number is an
# encoder-class problem, and forcing it through a causal LM costs VRAM and
# buys nothing.
#
# ONE COMMAND PRODUCES THE WHOLE THING:
#
#   python AI/chains/run_script.py --theme "a lighthouse at dusk" --minutes 10
#   python AI/chains/run_script.py --theme "..." --minutes 10 --render
#
# See AI/chains/README.md for the wiring, the VRAM budget and the traps.
#
# =============================================================================
# THE GPU IS LEASED -- AND THE FIRST VERSION OF THE LEASE DID NOT WORK
# =============================================================================
#
# The card is 6 GB. Everything Sammonic does on it is a large fraction of it:
#
#     G server (Q4_K_M)      2.77 GB weights + 0.47 GB KV at ctx 4096
#     D server (bf16)        0.80 GB weights
#     G training (QLoRA)     2.78 GB
#     D training (bf16)      4.04 GB at seq 2048
#
# Two at once does not fit. Not "is slow" -- DOES NOT FIT. The pairs add to
# 6.8, 7.3 and 8.8 GB against ~5.9 GB usable.
#
# AI/gpu_lock.py takes a CROSS-PROCESS lease before any of that happens.
# Every GPU entry point claims it: serve.py (and so run_script.py),
# train_qlora.py, discriminator/train.py, model/inference.py, the in-process
# Torch scorer, and the sidecar's /train, /generate and /script routes.
#
# WHY IT IS AN OS FILE LOCK AND NOT A SENTINEL FILE
# --------------------------------------------------
# A sentinel file (create-if-not-exists, delete on release) survives a crash.
# A crashed training run would then leave the card locked until somebody
# noticed and deleted a file by hand. An OS lock is released by the kernel
# when the process dies. MEASURED: a SIGKILLed holder releases the lease
# immediately, and the next process acquires it.
#
# THE SIDE'S ORIGINAL LOCK WAS THE WRONG KIND
# -------------------------------------------
# The sidecar had a `threading.Lock`. It serializes jobs inside ONE sidecar
# process. It cannot see a llama-server started from a terminal, a trainer
# run directly, a run_script.py run directly, or a second copy of the
# sidecar. It passed every in-process test and still let two jobs collide.
# A lock that is only tested in-process is exactly the kind of lock that
# does not work -- so the selftest now spawns real subprocesses.
#
# THE WINDOWS BYTE-OFFSET TRAP (this one bit, and it was invisible)
# ----------------------------------------------------------------
# `msvcrt.locking` locks a byte range starting at the RAW OS file position.
# Python's buffered `seek()` does not move that position:
#
#     fh = open(path, 'a+b')
#     fh.seek(0)                          # python pos = 0
#     fh.read(1); fh.seek(0)              # python pos = 0
#     os.lseek(fh.fileno(), 0, SEEK_CUR)  # RAW OS pos = 10  <-- !
#
# So the lock was taken at byte 10. And because the lock file was opened in
# append mode and grew on every write, EVERY PROCESS LOCKED A DIFFERENT
# BYTE. The first two-process test passed -- both saw the same file size --
# and then the lock silently stopped working: a second process was ALLOWED
# to take the lease while the first held it.
#
# THE FIX IS A RAW `os.open` DESCRIPTOR WITH AN EXPLICIT `os.lseek(fd, 0,
# SEEK_SET)`, AND A ONE-BYTE LOCK FILE so byte 0 is the only possible range.
#
# THE PARENT-CHILD DEADLOCK (found by the container deployment)
# ------------------------------------------------------------
# The sidecar takes the lease and then SPAWNS the process that actually
# touches the GPU. The child took the lease AGAIN -- and an OS file lock
# is held per open-file-description, so the child's attempt blocked
# against its OWN PARENT'S lock, forever.
#
# The symptom was a job at 0% CPU with /proc/<pid>/wchan reading
# `locks_lock_inode_wait`, and nothing anywhere saying "lock". It reads
# like a hang in the pipeline, and the pipeline is the last place anybody
# looks. On the laptop it was invisible because the laptop's runs went
# straight to run_script.py, which takes the lease exactly once.
#
# It shipped because the sidecar's /script HAPPY PATH had never been
# driven -- only its 400-validation cases had been tested, and those
# return before the GPU work starts. A route that has only ever been
# tested on its error path is not tested.
#
# The fix: the parent sets SAMMONIC_GPU_LEASE_HELD=1 in the child's
# environment. The child then runs the free-memory preflight (so it
# still checks the card) but does NOT take the file lock, does not write
# the owner metadata, and does not release anything on the way out. The
# child is a WORKER, not a second coordinator.
#
# It is an environment variable rather than an inherited file descriptor
# because msvcrt's byte-range locks are PER-PROCESS on Windows: a child
# does not inherit them. Descriptor inheritance would work on Linux and
# deadlock on Windows, which is the opposite of what this repo needs.
#
# There is a regression test for it in AI/chains/selftest_chains.py: a
# parent that holds the lease and a child that tries to take it, both
# with and without the hand-off. 234 checks, 0 failing.
#
# THE CHECK IS FREE MEMORY, NOT "IS SOMEONE ELSE USING IT"
# ----------------------------------------------------------
# An earlier version summed per-process usage. That was wrong in BOTH
# directions:
#
#   - Windows reports per-process VRAM as "N/A". A game holding 3 GB looked
#     like 0 MB, so the check passed right before the OOM.
#   - An idle DaVinci Resolve holds ~800 MB permanently. A blanket
#     "someone else is using more than 512 MB" threshold would refuse every
#     job and train the person to always pass --force-gpu. A guard that
#     cries wolf is worse than no guard.
#
# So each operation declares what it needs (NEED_SERVERS_MB 4500,
# NEED_D_FULL_MB 4400, NEED_G_LORA_MB 3000, NEED_INFERENCE_MB 1600) and
# the preflight asks `free >= need`. `memory.used` from nvidia-smi is
# authoritative and does not care about attribution; the process list is
# collected only to make the ERROR MESSAGE good.
#
# The holder is named in the refusal, which is the whole point:
#
#     the GPU lease is held by a_terminal_job (pid 19744, since 12:47:04).
#
# =============================================================================
# THE CONTAINER SHAPE -- ONE POD, ONE GPU
# =============================================================================
#
# The container and Kubernetes manifests are in Dockerfile/, docker/ and k8s/.
# The architectural decision that matters is recorded here, because it is
# FORCED BY THE HARDWARE and not by taste.
#
# THE CARD IS 6 GB, AND EVERYTHING THAT WANTS IT IS A LARGE FRACTION:
#
#     G server (Q4_K_M)      2.77 GB + 0.47 GB KV at ctx 4096
#     D server (bf16)        0.80 GB
#     Chatterbox TTS         ~2.5 GB
#     G training (QLoRA)     2.78 GB
#     D training (bf16)      4.04 GB at seq 2048
#
# G + D + TTS at once is 6.5 GB and does not fit. G + D fits (4.04 GB) --
# which is why the pipeline runs the two servers together and STOPS them
# before the renderer starts. That sequencing is the design.
#
# So the pod runs the SIDECAR, and the sidecar spawns the servers and the
# renderer as child processes, sequentially. The container is the unit of
# deployment; the GPU work is the unit of scheduling.
#
# WHY NOT ONE POD PER MODEL
# --------------------------
# It looks cleaner and it does not work. Three pods on one 6 GB card means
# three CUDA contexts (~500 MB each) plus their models, and Kubernetes does
# not know that G and TTS cannot be resident at the same time. The failure
# is an OOM in whichever container lost the race, and the OOM message names
# the container, not the cause.
#
# `nvidia.com/gpu: 1` is EXCLUSIVE. A second pod asking for a GPU waits
# for the first. That is the behaviour we want, and the cluster enforces it
# rather than our lease doing it. The lease (AI/gpu_lock.py) still matters,
# because it serializes jobs WITHIN the pod -- two /script requests at
# once, or a /train during a /script.
#
# The consequence worth stating out loud: while a training Job runs, the
# API pod cannot serve /script or /generate. On a laptop the workflow is
# finish-then-train-then-wait. Sharing the card via time-slicing makes the
# training run's speed unpredictable and lets a render push it over the edge
# at hour two.
#
# LLAMA.CPP IS BUILT FROM SOURCE AT A PINNED COMMIT
# -------------------------------------------------
# The Windows build the repo uses is `llama-server.exe` with a CUDA runtime
# DLL beside it. Neither exists on Linux, and there is no prebuilt Linux
# +CUDA binary guaranteed to match the llama.cpp revision the GGUF
# converters were validated against (b12921).
#
# Building at a PINNED COMMIT is the only way to get a server guaranteed to
# agree with AI/export/. If the two disagree on a tensor layout, the symptom
# is a model that scores differently from the one that was measured -- the
# kind of bug that is invisible until the output is wrong.
#
# The pin is a commit SHA, not a branch and not a tag: a branch changes
# silently, and a tag can be force-pushed.
#
# WHAT IS NOT IN THE IMAGE
# ------------------------
# The models (8+ GB, and they change on every training run) and the dataset
# (the user's own story content). Both are mounted. See .dockerignore.
#
# =============================================================================
# THE LENGTH INSTRUCTION -- MEASURED, NOT GUESSED
# =============================================================================
#
# The pipeline tells G how long a section should be. HOW it says it decides
# whether the script is the requested length or 60% of it.
#
# A character count is not an instruction a language model can follow. It
# cannot count to 2,000, and "2000 characters" means nothing to it in terms
# of what it is about to write.
#
# MEASURED against the base model, same prompt, three budgets
# (AI/logs/probe_length*.json, written by AI/chains/probe_length.py):
#
#   budget  instruction                        produced  ratio
#   ------  ------------------------------    --------  -----
#    600    "Keep it under 600 characters."       530    0.88
#   1200    "Keep it under 1200 characters."      720    0.60
#   2400    "Keep it under 2400 characters."     1424    0.59
#   1200    "Write 1200 characters."             1143    0.95
#   1200    "Write exactly 1200 characters."      911    0.76
#   1200    "Write about 4 paragraphs."          1157    0.96
#   2400    "Write about 8 paragraphs."          1827    0.76
#
# The wording that was in use -- "Keep it under N characters" -- was the
# WORST of the lot. A ceiling is an invitation to stop early, and the model
# took the invitation.
#
# A PARAGRAPH COUNT is the instruction, for two reasons:
#
#   1. the model honours it. Asking for 4 paragraphs got 4; asking for 8
#      got 8. The residual error is the model's per-paragraph length, which
#      the pipeline's calibration absorbs.
#
#   2. it is the unit the fine-tune needs. The model is trained on the
#      corpus's paragraphs, so the instruction has to be in the unit the
#      corpus is measured in. The corpus's real average is 622 characters a
#      paragraph (32,375 chars over 52 paragraphs in the seed script) --
#      note that SYSTEM_PROMPT says "200 to 500 characters", which the
#      corpus does not match.
#
# build_dataset.length_hint() is SHARED: the dataset builder puts the hint
# in every training sample (using the sample's ACTUAL paragraph count, so
# the instruction and the target agree) and the chain sends the same hint.
#
# =============================================================================
# THE BUDGET IS CALIBRATED BY THE MODEL'S YIELD
# =============================================================================
#
# The character budget is a hint, and models do not hit hints. The pipeline
# measures how many characters the model writes PER PARAGRAPH ASKED FOR and
# requests `fair_share / chars_per_para` paragraphs.
#
# That formula converges to the corpus unit ON ITS OWN: once the model is
# fine-tuned and writes 622-character paragraphs, the measurement becomes
# 622 and the calibration stops scaling. Nothing has to be retuned when the
# model changes.
#
# MEASURED, base model, a 5-minute request (3,426 characters):
#
#   "under N characters", no calibration     2,253 chars   66%
#   paragraph hint, hit-rate calibration     3,024 chars   88%
#   paragraph hint, yield calibration        3,370 chars   98%
#
# The budget is therefore carried in BOTH units. A calibration that nudges
# the character budget by 30% and lands in the same paragraph bucket does
# nothing at all.
#
# =============================================================================
# THE PLAN MUST ALWAYS CLOSE
# =============================================================================
#
# The old planner walked the arc in order and stopped when it ran out of
# budget:
#
#    2 min  ->  ['induction']                no close
#    4 min  ->  ['induction', 'deepening']   no close
#   10 min  ->  four phases                 no close
#   20 min  ->  all seven                   close
#   30 min  ->  all seven                   close  (6 minutes unspent)
#
# A script with no close leaves the listener in the trance forever. That is
# not a shorter session, it is a broken one, and nothing in the generated
# text says so -- the text just stops.
#
# The planner now puts the induction FIRST and the close LAST, always, and
# spends the extra sections on the repeatable middle. The section count
# scales with the duration, so 30 minutes gets more sections than 20.
#
# The close gets 1.5x a FAIR SHARE of the budget, not a fixed fraction of
# the total. As a fraction of the total, 18% sounds generous until you
# divide a 10-minute script into four sections: a fair share is 25% each,
# so an 18% close is UNDER a fair share.
#
# =============================================================================
# THE MODEL'S NAME IS SAMMONIC -- AND IT IS TRAINED, NOT PROMPTED
# =============================================================================
#
# G is called Sammonic. Getting the model to KNOW that needs two things, and
# they do different jobs:
#
#   1. THE NAME IN CONTEXT. `SYSTEM_PROMPT` opens with "You are Sammonic, a
#      hypnosis script writer for Chatterbox TTS." That is one constant, and
#      it is the SAME one the dataset builder writes into every training
#      sample, the chain sends at serve time, `AI/model/inference.py` sends,
#      and `AI/chains/probe_length.py` sends. There is no second copy, so
#      there is nothing to drift.
#
#   2. THE NAME IN THE WEIGHTS. `AI/datapipeline/identity.py` holds 12
#      question/answer pairs whose ASSISTANT turn says the name:
#
#          user: "Who are you?"
#          assistant: "I am Sammonic, a local script writer for long-form
#                      hypnosis sessions."
#
#      A system prompt can only SHOW a model a fact. Only a fine-tune can put
#      one in the weights, and only an assistant turn is trained on (the
#      trainer masks everything outside the assistant span -- see
#      `tokenize_and_mask` in AI/training/train_qlora.py). So the identity
#      rows are the part that actually teaches the name.
#
# WHY THE IDENTITY ROWS ARE A SEPARATE KIND
# -----------------------------------------
# An identity answer is ONE short paragraph, so it fails every script rule:
# "fewer than 2 paragraphs", "para 1 under 150 chars", "no sound tags". If
# the trainer's audit linted them as scripts it would reject the very rows
# that teach the name. So each row carries `kind`:
#
#   "script"    linted against the format contract
#   "identity"  audited for SHAPE only (system turn, user turn, non-empty
#               assistant turn), not linted
#
# and `audit_dataset` in AI/training/train_qlora.py branches on it. An
# UNKNOWN kind is a hard problem, not a silent pass -- a typo in the builder
# must not quietly skip the linter.
#
# The `kind` column is also dropped before the collator sees it, alongside the
# other provenance columns. It is a STRING, and a string column cannot become
# a tensor at all; it would fail deep inside tokenizer.pad with a complaint
# about "excessive nesting" rather than anything pointing at the cause.
#
# WHY THE IDENTITY ROWS GET THEIR OWN SYSTEM PROMPT
# --------------------------------------------------
# `identity.IDENTITY_SYSTEM_PROMPT` is NOT `build_dataset.SYSTEM_PROMPT`, and
# that is deliberate. The script system prompt carries the format contract
# ("paragraphs of 200 to 500 characters", "the nine sound tags", "no stage
# directions"), and an identity answer violates every clause of it. Training
# an assistant turn that contradicts its own system prompt teaches the model
# to ignore the contract -- the one thing the script fine-tune must not do.
#
# The NAME appears in both prompts. That is what binds them: the model hears
# "You are Sammonic" and then has to produce "I am Sammonic" from the same
# word. The rules do not cross over.
#
# THE LEAK RULE
# -------------
# Teaching the model a name creates a failure mode that did not exist before:
# the model says "I am Sammonic" INSIDE a script. That text is spoken aloud
# by the TTS, in the middle of a trance, and it breaks the session.
#
# `IDENTITY_LEAK_RE` in build_dataset.py catches it, and the linter reports
# it as its own actionable problem -- it falls through every other rule and
# lands in "para 7 under 150 chars", which the model cannot act on.
#
# The pattern is deliberately NARROW. It matches the name next to a
# first-person or possessive frame ("I am Sammonic", "my name is Sammonic",
# "Sammonic is here") and NOT the bare word. A script that happens to contain
# "Sammonic" as a noun is not broken; a script that introduces ITSELF as
# Sammonic is. The word boundary matters too: "Sammonica" is a different
# word and must not trip the rule.
#
# EVERY IDENTITY ANSWER SAYS THE NAME
# -----------------------------------
# Not a stylistic choice. These rows are the only place the name appears in
# an assistant turn, so every row that omits it is a row teaching the model
# to answer a question about itself without naming itself. An answer like
# "I write scripts" is correct on its own and it is exactly the wrong
# lesson: it binds the ROLE to the question and leaves the NAME unbound.
#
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
  # The completion-only mask is TEMPLATE-DRIVEN, not marker-driven. The
  # trainer renders the conversation with the model's own chat template,
  # tokenizes it once, and masks every token outside the assistant span.
  #
  # There used to be `instruction_template` / `response_template` keys here
  # ("Qwen instruct response markers") and a reference to a
  # `resolve_chat_markers` function in train_qlora.py. BOTH were wrong:
  # the keys were never read by any code, and the function never existed.
  # Llama 3.2 emits <|start_header_id|>user<|end_header_id|> ...
  # <|start_header_id|>assistant<|end_header_id|>, so a hardcoded
  # "user"/"assistant" marker match would have silently failed to mask
  # anything. They are removed rather than left looking load-bearing.
  #
  # MEASURED on the current dataset (7 section samples):
  #     full sequence  721..1624 tokens  (max 1624 -- fits in 2048)
  #     assistant span 367..1192 tokens
  # so max_seq_length 2048 truncates nothing.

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
# HOW TO FINE-TUNE G AND D. THE STRATEGY, SETTLED 2026-12-03.
# =============================================================================
#
# This is the operating plan. Everything else in this file is evidence.
#
# THE ONE-LINE VERSION
# ---------------------
#   D first (small, 4.0 GB, trains in minutes), export it, free the VRAM,
#   then G (2.8 GB, trains in hours). Never both at once.
#
# ORDER AND WHY
# -------------
#   1. corpus bootstrap  ->  2. train D  ->  3. export D  ->  4. free VRAM
#   ->  5. train G  ->  6. merge + export G
#
#   D goes first because D is the cheap experiment that validates the
#   DATA. If D cannot rank a true continuation above a drifted one on the
#   corpus, the corpus is the problem, and finding that out costs 20
#   minutes and 4 GB -- not 8 hours and 3.6B parameters. D's ranking
#   accuracy is the canary. G's loss curve is not.
#
#   They also cannot be co-resident. Measured resident sums:
#       D (ModernBERT-large, bf16)   0.801 GB inference / 4.037 GB training
#       G (Llama-3.2-3B, 4-bit NF4)  2.770 GB inference / 2.780 GB training
#   Co-residency at ctx 8192 (a whole 32k-char script in D's window) is
#   5.68 GB on a 6 GB card -- OOM risk with zero headroom for activations.
#   The mitigation is NOT to shrink the models: it is to never put a whole
#   script in D's context. D scores per SECTION (~1,400 tokens), which is
#   what the rejection-sampling loop actually needs.
#
# ---------------------------------------------------------------- G: the plan
#
# METHOD: QLoRA, 4-bit NF4, double-quant, bf16 compute.
#   Already implemented in AI/training/train_qlora.py. Nothing new needed.
#
#   rank 32 / alpha 64 / dropout 0.05
#   targets: q,k,v,o,gate,up,down (all seven projections)
#   seq 2048, micro-batch 1, grad-accum 16 (effective batch 16)
#   lr 1e-4, cosine, warmup 3%, 2-3 epochs, paged_adamw_8bit
#   loss: completion-only, template-driven masking
#
# WHY THIS EXACT CONFIGURATION
#   r=32 over r=16: the format contract alone is learnable at r=16, but
#   VOICE is not, and voice is what the corpus actually teaches. r=32 on
#   all seven projections is 63M trainable params -- 1.7% of the model.
#   The adapter is ~250 MB, small enough to keep in git.
#
#   All seven projections, not just attention: in an instruct model the
#   MLP carries most of the stylistic signal. Attention-only adapters
#   learn format; they do not learn prose.
#
#   lr 1e-4, not 1e-5: that is a full-fine-tune learning rate. 1e-4 is
#   the right scale for a LoRA on a 3B model at effective batch 16. 1e-5
#   under-trains a LoRA by roughly an order of magnitude.
#
#   2-3 epochs, and STOP at 2 if the val loss rises. A 3B model on ~30
#   scripts will happily memorize 3 epochs of 30 scripts and produce a
#   generator that only works on those 30 themes. The val split is the
#   only thing standing between a fine-tune and a lookup table.
#
# WHAT G IS ACTUALLY BEING TAUGHT
#   Not the format. The format is enforced by the GBNF grammar at
#   inference -- a grammar the model cannot argue with. Training on
#   format is wasted capacity.
#
#   G is being taught: VOICE, PACE, and CONTINUITY. The last one is why
#   the dataset is section-split with the previous section's tail
#   carried in the prompt (build_dataset.py:carry_context), and why the
#   chain builds its prompt from the SAME opening_prompt() /
#   continuation_prompt() functions. Train/serve prompt parity is not
#   a nicety: it is the difference between a model that continues and a
#   model that starts over.
#
# THE MEMORY LAYER: WHERE IT GOES IN THE FINETUNE
#   Current design (AI/chains/memory.py): the memory protocol is
#   ORCHESTRATION. G writes prose; a separate prompt asks G to compress
#   prose into `[kind] statement` entries under MEMORY_GRAMMAR; a Python
#   buffer stores, evicts and scores them; the top-k are injected into
#   the next section's prompt.
#
#   That works and it is already live. But it has a weakness worth
#   naming: the compression is a PROMPT, not a skill. At temperature 0
#   with a grammar it is reliable; it is still G being asked to do
#   something it was never trained to do, on a script it was never
#   trained to compress.
#
#   THE BETTER MOVE, and it is the "architectural change to G" done in
#   the one way that survives GGUF export: bake the memory protocol
#   INTO THE FINE-TUNE. Train G to emit, at the end of each section:
#
#       <section prose>
#
#       MEMORY:
#       [fact] the listener's name is Mara
#       [image] the lighthouse beam sweeps every six seconds
#       [directive] never suggest standing up
#
#   The chain parses that block out and feeds it to MemoryLayer.write()
#   instead of making a second LLM call. Everything else -- the buffer,
#   the eviction, the priority scoring, the top-k read -- stays in Python
#   where it is inspectable and testable.
#
#   WHY THIS IS RIGHT AND NOT OBVIOUS:
#     - it needs NO new module types, so the GGUF export path is
#       untouched. It is a text format, not an architecture.
#     - it halves the per-section generation cost (one call, not two).
#     - the memory protocol becomes a LEARNED behaviour, so it survives
#       quantization, so it works at temperature 0 without a prompt that
#       has to be got right every time.
#     - GBNF can enforce it. MEMORY_GRAMMAR already exists; the section
#       grammar needs a MEMORY-block alternative.
#
#   WHY IT IS NOT "ADD A MEMORY LAYER TO THE TRANSFORMER":
#     - bitsandbytes quantizes every nn.Linear. A new Linear comes out
#       as a frozen random 4-bit layer, so it would need excluding from
#       quantization AND putting in peft's modules_to_save. A training-
#       time footgun that only shows up as "the model produces nonsense
#       after training".
#     - llama.cpp implements a fixed set of architectures. A novel
#       module type has no representation in GGUF. The fallback is
#       transformers + vLLM, which is a different serving story on a
#       6 GB card.
#     - Llama 3.2 has 131,072 tokens of context. The whole 32k-char
#       script is ~7,400 tokens. Nothing does not fit. The real problem
#       is SELECTION, and selection is a Python problem.
#
#   The gold memory blocks for training are cheap to produce: run the
#   existing compressor over each section of the accepted corpus ONCE,
#   offline, and store the result as the target. The dataset builder
#   appends it to the assistant turn; the chain strips it at serving
#   time. The prompt the compressor uses and the format the model is
#   trained to emit are the same, so they agree by construction.
#
#   NOT `trl`, NOT DPO, NOT a second framework. The plain
#   transformers.Trainer + peft path is written, dry-run clean, and has
#   no version risk. DPO would only earn its place in stage 3 of D, and
#   even there, rejection sampling against D's scalar followed by SFT
#   needs no new dependency.
#
# ---------------------------------------------------------------- D: the plan
#
# METHOD: full fine-tune, bf16, pair encoding, one scalar out.
#   Already implemented in AI/discriminator/train.py. Nothing new needed.
#
#   seq 2048, micro-batch 1, grad-accum 16, lr 1e-5, cosine, 3 epochs
#   num_labels 1, problem_type multi_label_classification
#   BCEWithLogits against the rubric's SOFT target
#   encoding: tokenizer(prior, candidate) -- the pair form, verified
#             token-for-token against llama.cpp's format_prompt_rerank
#
# WHY FULL FINE-TUNE AND NOT LoRA
#   MEASURED (bf16, gradient checkpointing on):
#       mode   seq 1024    seq 2048    seq 4096    seq 8192
#       full   4.000 GB    4.037 GB    6.268 GB    OOM
#       lora   2.665 GB    4.575 GB    8.617 GB    OOM
#   Full fine-tune at 2048 is 4.04 GB -- it fits, with room to spare on a
#   6 GB card. And it is the better model: D's task is narrow (one
#   scalar on a narrow domain) and its classifier head starts RANDOM
#   (answerdotai/ModernBERT-large is a MaskedLM checkpoint). A 7.2M-param
#   LoRA on top of a random head is a weaker fit for that than 395M
#   trainable params. There is also no adapter to merge before export,
#   which removes a whole class of silent bugs.
#
#   LoRA mode is still in the trainer, for the fallback model when VRAM
#   is the binding constraint (rasbt/ai-text-detector-modernbert is 149M
#   and trains at 1.59 GB).
#
# THE THREE STAGES, IN ORDER
#   stage 1  rubric distillation. Free labels: run the zero-shot judge
#            over the accepted corpus, collapse GOOD/FIX/BAD to 1.0/0.5/0.0
#            with the documented penalties, and train D against the soft
#            target. Soft targets are why BCEWithLogits is right here.
#   stage 2  real vs fake vs drift. Positives are real sections; the
#            DRIFT negatives are the same section paired with a prior
#            from a DIFFERENT script; the fake negatives are G's own
#            sections.
#   stage 3  D's scalar becomes the reward for rejection sampling.
#
#   WHY THE DRIFT NEGATIVES ARE THE POINT
#   Without them D learns "is this human prose?" -- an easier question
#   than "does this section continue the one before it?". A script can
#   be flawless human prose that picks up a scene from a different
#   script entirely, and only the drift negatives say no. The pipeline
#   asks D exactly that question, so the training data must ask it too.
#
# THE METRIC THAT MATTERS IS RANKING, NOT LOSS
#   Loss is not the question. The pipeline uses D to RANK a candidate
#   against a drifted alternative, so evaluate_ranking() measures exactly
#   that on the held-out split: pairwise ranking accuracy (is the true
#   pair scored above the drifted one?) and AUC.
#
#   Interpretation:
#       AUC >= 0.95  D separates real continuations from drifted ones
#       AUC >= 0.80  usable, but not sharp -- more data or a bigger head
#       AUC <  0.80  NOT USABLE AS A GATE YET. Do not wire D into the
#                    pipeline until this improves.
#
#   This is the canary for the corpus. If AUC is low, the fix is more
#   and better scripts, not more epochs and not a bigger D.
#
# ---------------------------------------------------------------- the corpus
#
# THE BINDING CONSTRAINT IS NOT VRAM. IT IS CORPUS.
#
#   dataset/raw/ has ONE script (seed_session.txt, 32,540 chars).
#   train_qlora.py refuses below min_scripts 30 / min_samples 50.
#   The D trainer's stage 1 yields 7 rows, stage 2 yields 7 more.
#   Everything else is ready; nothing can train until this changes.
#
# WHY 30 SCRIPTS AND NOT 5
#   One script is memorized, not generalized. The seed script alone has
#   7 sections and a distinct style; a model trained on it will emit
#   that script's themes regardless of the prompt. The gate is a
#   quality floor, not a token-count target, and it should stay.
#
# WHERE THE 30 COME FROM
#   Three sources, in decreasing value:
#     1. HUMAN-WRITTEN scripts in the corpus's own voice. This is the
#        only source that teaches a voice rather than imitating one.
#     2. G's own base-model output, kept ONLY when it passes the rubric
#        judge AND the linter. This is self-distillation: it teaches
#        format and structure, which is worth something, but it can
#        only imitate G's own priors. Bootstrapping 30 scripts this way
#        and training on them makes a better G, but not a better
#        WRITER -- that requires source 1.
#     3. G's output as stage-2 NEGATIVES, unfiltered. These are worth
#        more than filtered ones for D, because D's job is to recognize
#        the failure mode.
#
#   The honest sequencing: use source 3 to get D trained first (it needs
#   unfiltered negatives, which are free), use source 1 for the corpus
#   that actually shapes G's voice, and use source 2 to make the
#   pipeline runnable end to end while the real scripts are written.
#
# WHAT "30 SCRIPTS" MEANS IN PRACTICE
#   30 scripts x 7 sections = 210 section samples. At seq 2048 and
#   effective batch 16, that is ~13 optimizer steps per epoch. Two
#   epochs is ~26 steps. That is FEW steps, and it means the LoRA will
#   be undertrained at 2 epochs -- raise the epoch count to 4-6 for G
#   specifically, and keep watching the val loss. This is a consequence
#   of the corpus size, and it is the strongest argument for writing
#   more scripts rather than more clever training.
#
# ---------------------------------------------------------------- the traps
#
#   - ModernBERT fp16 -> NaN at long context. Use bf16. Silent failure:
#     NaN scores, no error.
#   - ModernBERT 4-bit -> cannot initialize the fused Wqkv/Wi layers in
#     this env. Use bf16. Model-specific, not a bitsandbytes bug.
#   - ModernBERT LoRA targets are Wqkv / Wo / Wi, NOT q_proj / gate_proj.
#   - id2label must be a single key ({"0": "score"}) or llama.cpp drops
#     the classifier head and the GGUF scores nothing.
#   - classifier_pooling is "mean" for every ModernBERT candidate; the
#     exporter must still write it explicitly.
#   - The abliterated checkpoint's lm_head is NOT tied to embed_tokens
#     despite config.json saying so. MEASURED: rel Frobenius error
#     1.798e-02, min per-row cosine 0.9961, 54,466 rows differ. Dropping
#     lm_head on export UNDOES THE ABLITERATION.
#   - A GBNF grammar that cannot complete forbids EOS, and generation
#     runs to max_tokens and gets cut off mid-word. The script grammar's
#     root is `text (tag text?)*`, which CAN complete. Verified:
#     finish_reason "stop", server log truncated = 0.
#   - ChatOpenAI.invoke takes the MESSAGES as the first positional
#     argument and the options as kwargs. `messages` is not a parameter
#     of invoke.
#
# =============================================================================
# G'S MEMORY: TWO TIERS, AND WHY IT IS NOT INSIDE THE TRANSFORMER
# =============================================================================
# SETTLED 2026-12-03.
#
# THE TWO TIERS
# -------------
#   ReferenceMemory   LOCAL. The VERBATIM previous section. dump -> clear.
#                    Carries VOICE: sentence length, register, recurring
#                    phrase. A compressed fact cannot carry voice.
#   MemoryLayer       LONG-RANGE. Compressed [kind] statement facts.
#                    Score-ranked, top-k, bounded buffer. Carries FACTS
#                    that must survive past the point where the raw text
#                    has scrolled out of the window.
#
#   A 30-minute script is ~20,000 tokens of prose. The prompt cannot
#   hold all of it and still be useful, which is why the long-range
#   tier exists. The local tier exists because the long-range tier
#   alone loses the sound of the writing.
#
# THE REFERENCE MEMORY'S LIFECYCLE
# --------------------------------
#   dump(section_text)   the decoder finished; that text becomes the
#                        reference for the NEXT section.
#   clear()              the next generation starts; hand the reference
#                        over and empty the slot, so a stale reference
#                        cannot leak forward.
#
#   clear() IS CALLED ONCE PER SECTION, NOT ONCE PER ATTEMPT. A
#   revision is the same generation with a complaint appended, so it
#   must see the same context the first attempt saw. Per-attempt
#   clearing would make every revision generate with no continuity.
#
#   The LAST PARAGRAPH survives the hand-off: it is D's continuity
#   anchor, and D scores every attempt of the section.
#
# THE BOUND IS THE DATASET'S BOUND -- AND IT WAS A 2.6x BUG
# ---------------------------------------------------------
#   ReferenceMemory bounds the reference with build_dataset.tail_of(),
#   the SAME function the dataset builder uses for the training prompt.
#   Both use CONTEXT_CHARS (700).
#
#   Before this, the chain passed the ENTIRE previous section while the
#   dataset carried at most 700 characters. With the default
#   section_chars of 1800, that is a 2.6x train/serve mismatch, at the
#   highest-attention position in the prompt. The model was trained to
#   continue from a 700-char tail and was served an 1800-char one.
#
#   selftest_chains.py now asserts the parity directly: the reference
#   the chain serves is EXACTLY what the dataset trains on.
#
# WHY IT IS NOT INSIDE THE TRANSFORMER
# ------------------------------------
#   - bitsandbytes quantizes every nn.Linear. A new Linear added to a
#     4-bit QLoRA model comes out as a FROZEN RANDOM 4-bit layer, so
#     it would need excluding from quantization AND putting in peft's
#     modules_to_save. A training-time footgun that only shows up as
#     "the model produces nonsense after training".
#   - llama.cpp implements a fixed set of architectures. A novel module
#     type has no representation in GGUF. The fallback is transformers
#     + vLLM, which is a different serving story for a 6 GB card.
#   - Llama 3.2 has 131,072 tokens of context. The whole 32k-char
#     script is ~7,400 tokens. Nothing does not fit. The real problem
#     is SELECTION, and selection is a Python problem.
#
#   The memory sits AFTER the encoder and BEFORE the decoder -- it
#   decides what goes INTO the prompt. What lives inside the
#   transformer is the residual stream; the reference memory's job is
#   to decide what goes into that stream's prompt. Same job, one layer
#   earlier, and it survives quantization.
#
# PINNED MEMORY ITEMS
# -------------------
#   The facts buffer is bounded, so something has to go when it
#   overflows. Score-based eviction is right for facts: a forgotten
#   detail is recoverable.
#
#   But an IMAGE is the script's metaphor. If the lighthouse drops out
#   and section 12 describes a forest, the script has silently changed
#   its central image -- and NOTHING in the system notices. The linter
#   cannot see it. D scores it as a plausible continuation of its own
#   prior paragraph. The listener hears two different scenes.
#
#   So image and promise items are PINNED: exempt from score-based
#   eviction, and always included in a read. The pin count is bounded
#   (max_pinned, default 4), and the OLDEST pinned item goes first --
#   a script's current metaphor supersedes the one it started with.
#
# A SILENT BUG THAT THE REFERENCE WORK EXPOSED
# ---------------------------------------------
#   GeneratorChain creates a MemoryLayer in its constructor. The
#   pipeline creates one too. THEY WERE TWO DIFFERENT OBJECTS. The
#   generator read from its own (always empty) layer; the pipeline
#   wrote to its own.
#
#   The symptom was the worst kind -- nothing looked wrong. The buffer
#   filled up, the snapshot listed the facts, every item had uses: 0
#   because nothing was ever read, and the model generated as if it had
#   no memory at all.
#
#   ScriptPipeline.__init__ now does `self.generator.memory =
#   self.memory`, so EVERY construction path is correct. The offline
#   self-test asserts the identity; the live run asserts that items
#   have uses > 0.
#
# MEASURED, LIVE, 4-minute script, 3 sections:
#   "The gentle ripples caused by a lone leaf create a subtle dance"
#       ->
#   "The leaf that created the ripples earlier has now settled"
#
#   A long-range callback the memory layer actually enabled.
#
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
