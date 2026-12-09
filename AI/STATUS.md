# =============================================================================
# WHERE THE APP ACTUALLY STANDS -- 2026-12-09
# =============================================================================
#
# Read this before promising anything about completeness. The pipeline works.
# The APP around it does not exist yet, and the difference between those two
# sentences is the whole remaining work.
#
# AND IT IS NOW CONTAINERIZED AND DEPLOYED
# -----------------------------------------
# The whole thing -- API, pipeline, GGUF export, training -- builds into a
# Docker image and runs on Kubernetes as ONE POD, ONE GPU. See
# docker/README.md for the runbook and the reasoning.
#
# The one-pod shape is forced by the hardware, not by taste: the card is 6 GB,
# and G (2.77) + D (0.80) + TTS (2.5) is 6.1 GB of weights before a single
# CUDA context. The sidecar spawns the servers and the renderer as child
# processes, sequentially, exactly as on the laptop.
#
# DEPLOYED, NOT JUST WRITTEN. A real kind cluster runs it: three pods
# Running and Ready, the API answering on http://localhost:8765, the web UI
# on http://localhost:8080, and the API answering through nginx's /api
# proxy -- which is the browser's path.
#
# Containerizing required fixing four Windows assumptions in the runtime
# paths (the models directory, the binary name, the CUDA runtime lookup, and
# the piece-table library's extension). All four were verified under real
# Linux in a container, not eyeballed. And kubeconform caught three real
# schema errors in the manifests that would otherwise have failed on apply.
#
# AND THE DEPLOYMENT FOUND A BUG THE LAPTOP NEVER COULD
# -----------------------------------------------------
# The sidecar takes the GPU lease and then spawns the process that touches
# the GPU. The child took the lease AGAIN, and an OS file lock is held per
# open-file-description -- so the child's attempt blocked against its own
# parent's lock, FOREVER.
#
# The symptom was a job at 0% CPU with /proc/<pid>/wchan reading
# `locks_lock_inode_wait`, and nothing anywhere saying "lock". It reads
# like a hang in the pipeline, and the pipeline is the last place anybody
# looks.
#
# It shipped because the sidecar's /script HAPPY PATH had never been
# driven -- only its 400-validation cases had been tested, and those return
# before the GPU work starts. A route that has only ever been tested on its
# error path is not tested.
#
# Fixed, with a regression test (234 checks, 0 failing). See AI/MODELS.md.
#
# AND THE IMAGE WAS BROKEN IN A WAY THE HEALTH CHECK COULD NOT SEE
# --------------------------------------------------------------
# The pod started, the API answered /health, and every pipeline job died
# at the first model call with:
#
#   llama-server: error while loading shared libraries:
#   libllama-common.so.1: cannot open shared object file
#
# Two bugs. The builder copied `build/bin/*.so`, which matches
# `libllama-common.so` and NOT the versioned symlink
# `libllama-common.so.1` -- which is the SONAME the binary actually asks
# the loader for. And even with every file present, /opt/llamacpp was
# not on the loader's search path, so `ldd` said
# `libllama-server-impl.so => not found`.
#
# The health check was green the whole time, because the sidecar does not
# need llama-server to answer /health. The pipeline was dead and nothing
# was red.
#
# Both are fixed, and the class of bug is now IMPOSSIBLE TO SHIP: the
# runtime stage of the Dockerfile runs `ldd` on both binaries and FAILS
# THE BUILD if anything says "not found". A broken image cannot reach a
# cluster.
#
# =============================================================================
# THE INTAKE PHASE AND BOTH UIs NOW EXIST
# =============================================================================
#
# The two things this file listed as "does not exist yet" -- the intake
# phase and the UIs that call the pipeline -- are both built.
#
# THE INTAKE PHASE (AI/chains/intake.py)
# --------------------------------------
# Freeform context -> a brief -> an outline -> the section briefs the
# pipeline writes from.
#
#   context ---> brief (scene, opening image, closing image, tone,
#   |                   prohibitions)
#   |         -> outline (one instruction per section)
#   |         -> the planner uses the outline's briefs
#   v
# the script
#
# It has two layers, and the split is the design:
#
#   - DETERMINISTIC. Parses the context by rule: the duration ("about
#     twenty minutes"), the prohibitions ("no counting"), the tone, the
#     scene. Never fails, costs nothing, and is the FLOOR.
#
#   - MODEL-ASSISTED. One call to G that finds the images in what the
#     user wrote. It is the only layer that can read "the smell of wet
#     earth after rain" and know it is an IMAGE rather than a topic.
#
# The model layer is NEVER a dependency. When it fails the run continues
# with the deterministic brief, because an intake phase that can take the
# pipeline down is worse than no intake phase at all -- the pipeline
# worked before it.
#
# THE OUTLINE CHANGES THE WORDS, NOT THE ARITHMETIC. The section count,
# the budgets and the paragraph counts still come from the duration alone.
# That calibration is measured, delicate and heavily tested, and a feature
# that quietly altered the budgets would break the duration guarantee
# without breaking a single other test. There is a test that compares the
# plan with and without an outline at twelve durations.
#
# Verified offline: 318 chain checks, 0 failing (81 of them new).
# Verified through the sidecar: 20 checks, 0 failing
# (AI/selftest_intake_wiring.py).
#
# NOT yet verified: the intake's LIVE model layer -- the one call to G
# that finds the images. It needs the card, and it was written while the
# machine was low on RAM. Run `python AI/chains/selftest_chains.py --live`
# when there is room.
#
# THE UIs NOW CALL THE PIPELINE
# -----------------------------
#   - app/web/src/script-panel.ts: a new Lit panel. The user's words go
#     in a textarea; the panel posts /script, follows the job, and shows
#     the BRIEF and the OUTLINE back -- because when a script is wrong,
#     the first question is "what did the brief actually say?", and the
#     brief has to be visible.
#   - hypno_maker.py: a "WRITE SCRIPT" panel that does the same through
#     the sidecar with stdlib urllib, a background thread and the
#     existing message queue.
#
# Both are wired to /script, and /script/read is the editor's way in
# (the editor's document lives in the sidecar's piece table, so opening
# a file means re-opening the session with it as the seed).
#
# The two GPU paths -- the script job (llama-server, ~3 GB) and the TTS
# render (Chatterbox, ~2.5 GB) -- are MUTUALLY EXCLUSIVE in the Tkinter
# GUI, because 6 GB of card cannot hold both.
#
# =============================================================================
# WHAT WORKS, PROVEN ON THIS MACHINE
# =============================================================================
#
#   python AI/chains/run_script.py --theme "a lighthouse at dusk" \
#          --minutes 5 --render --bed sea
#
#   -> a 5-minute script, in the right format, that lints clean
#   -> Chatterbox renders it to 379 seconds of audio
#   -> the FX layer mixes a procedural sea bed under it at -20 dB
#   -> the deliverable mp3 is written
#
# Every part of that chain is measured, not assumed:
#
#   - the section plan ALWAYS closes (induction first, close last) at every
#     duration from 0.5 to 120 minutes
#   - the length instruction is a PARAGRAPH COUNT, because the base model
#     obeys a character ceiling only 60% of the time and a paragraph count
#     96% of the time
#   - the budget is calibrated by the model's measured YIELD, so the script
#     lands within 2-6% of the requested duration
#   - the two memory tiers work: the reference memory carried
#     "The gentle ripples caused by a lone leaf create a subtle dance" into
#     "The leaf that created the ripples earlier has now settled"
#   - the GGUF export is BYTE-IDENTICAL to llama.cpp's own converter for
#     both Llama (256/256 tensors) and ModernBERT (138/138 tensors)
#   - the GPU is leased across processes, and a killed holder releases the
#     lease automatically
#
# WHAT DOES NOT EXIST YET
# -----------------------
#
# 1. THE INTAKE'S LIVE MODEL LAYER
#    The deterministic layer is proven and the model layer is written, but
#    the model layer has not been run against a served G. It needs the card.
#
# 2. THE TRAINED MODELS
#    - D (the discriminator): NOT TRAINED. The pipeline runs on the lint
#      gate alone. The whole point of D -- catching drift and blandness
#      that the linter cannot see -- is not yet in the loop.
#    - G (the generator): NOT TRAINED. Running the base model, so the
#      paragraphs are 27% shorter than the corpus and the duration drifts.
#
# 3. THE ADVERSARIAL LOOP (G + frozen D, rejection sampling / DPO)
#    Not started. It needs a trained D first.
#
# 4. THE CORPUS
#    dataset/raw has ONE script (seed_session.txt, 32 KB). The gate wants
#    30 scripts and 50 samples. dataset/generated is EMPTY, so D's stage 2
#    (real-vs-fake) has no negatives to learn from.
#
# THE ORDER THAT MAKES SENSE
# ---------------------------
#
# The user's priority is explicit: "build the pipeline that produces the
# script first we will tune models thereafter." The pipeline IS built and
# proven, and the app around it now exists. So the tuning phase can start
# -- and it is BLOCKED on the corpus, and the corpus is BLOCKED on...
# nothing, actually. Bootstrap is ready to run.
#
# So the recommendation is:
#
#   1. CORPUS BOOTSTRAP        -- 30+ generated scripts, unattended
#   2. TRAIN D, then G         -- now unblocked by 1
#   3. THE ADVERSARIAL LOOP    -- needs 2
#   4. LIVE-VERIFY THE INTAKE  -- one card-minute, closes the last gap
#
# Steps 1-3 are the tuning. The user said the tuning comes after, and
# that is exactly the order this is in.
#
# =============================================================================
# THE CORPUS BOOTSTRAP IS THE ONE LONG POLE
# =============================================================================
#
# It is unattended and it takes a while, which means it can run WHILE
# other things are being finished. It should start first.
#
#   for i in $(seq 1 30); do
#     python AI/model/inference.py --base-only \
#       --theme "<distinct theme>" \
#       --out "dataset/generated/script_$i.txt"
#   done
#
# Each run holds the GPU for a minute or two, so 30 runs is 30-60 minutes
# of card time -- and the card is the thing the user is annoyed about
# having taken without warning. It is the one job worth asking about
# before starting.
#
# The themes have to be DISTINCT. The gate counts scripts, but the model
# learns from their variety: thirty variations on "a lighthouse at dusk"
# teaches it one scene.
#
# =============================================================================
