# =============================================================================
# Sammonic -- containerized
# =============================================================================
#
# WHAT IS HERE
# ------------
#
#   Dockerfile              the API + pipeline image
#   docker/Dockerfile.web   the frontend image
#   docker/entrypoint.sh    the runtime checks and the mode dispatch
#   docker/nginx.conf       the static server + the /api proxy
#   docker-compose.yml      local GPU run
#   k8s/                    the Kubernetes manifests
#
# THE ARCHITECTURAL DECISION, AND WHY IT IS FORCED BY THE HARDWARE
# =============================================================================
#
# ONE POD, ONE GPU.
# ===============
#
# The card is 6 GB. Everything that wants it:
#
#     G server (Q4_K_M)      2.77 GB + 0.47 GB KV at ctx 4096
#     D server (bf16)        0.80 GB
#     Chatterbox TTS         ~2.5 GB
#     G training (QLoRA)     2.78 GB
#     D training (bf16)      4.04 GB
#
# G + D + TTS at once is 6.5 GB and does not fit. G + D fits (4.04 GB),
# which is why the pipeline runs the two servers together and stops them
# before the renderer starts -- see AI/chains/run_script.py.
#
# So the pod runs the SIDECAR, and the sidecar spawns the servers and the
# renderer as child processes, sequentially, exactly as it does on the
# laptop. The container is the unit of deployment; the GPU work is the
# unit of scheduling.
#
# WHY NOT ONE POD PER MODEL
# --------------------------
# It looks cleaner and it does not work. Three pods on one 6 GB card means
# three CUDA contexts (~500 MB each) plus their models, and Kubernetes
# does not know that G and TTS cannot be resident at the same time. The
# failure is an OOM in whichever container lost the race, and the OOM
# message names the container, not the cause.
#
# The pod boundary is where the SEQUENCING lives. Keeping it here means
# the sequencing the code already implements is the sequencing that runs.
#
# WHAT IS IN THE IMAGE
# --------------------
#   - Python 3.11 + the full stack (torch CUDA, transformers, peft,
#     chatterbox-tts, langchain)
#   - llama.cpp's llama-server and llama-quantize, BUILT FROM SOURCE for
#     Linux with CUDA support, at a PINNED commit
#   - the C++ piece-table core, built as a .so
#   - ffmpeg (the tempo pass and the mp3 encode both need it)
#
# WHAT IS NOT IN THE IMAGE
# ------------------------
#   - the models. They are 8+ GB and they change (a new adapter, a new
#     quant). They are mounted at /models from a volume instead. Baking
#     them in would make every image push 8 GB and every model change a
#     rebuild.
#   - the dataset. It is the user's own story content. It is mounted at
#     /app/dataset, and it is git-ignored for a reason.
#
# WHY LLAMA.CPP IS BUILT HERE RATHER THAN COPIED
# ----------------------------------------------
# The Windows build the repo uses is `llama-server.exe` with a CUDA
# runtime DLL beside it. Neither of those exists on Linux, and there is
# no official prebuilt Linux+CUDA binary guaranteed to match the llama.cpp
# revision the GGUF converters were validated against (b12921).
#
# Building from source at a PINNED commit is the only way to get a server
# guaranteed to agree with the converters in AI/export/. If the two
# disagree on a tensor layout, the symptom is a model that scores
# differently from the one that was measured -- the kind of bug that is
# invisible until the output is wrong.
#
# THE ARGUMENT IS THE PIN, NOT A BRANCH
# -------------------------------------
# A branch would silently change under you. A tag can be force-pushed. A
# commit SHA cannot.
#
# =============================================================================
# RUNNING IT LOCALLY
# =============================================================================
#
# 1. BUILD
#
#    docker compose build
#
#    The first build is slow: it compiles llama.cpp with CUDA, which is
#    the expensive part. After that it is cached.
#
# 2. POPULATE THE MODELS VOLUME
#
#    The named volume starts EMPTY. On first run:
#
#    docker run --rm \
#      -v sammonic-models:/models \
#      -v D:\sammonic-models:/src:ro \
#      alpine sh -c "cp -rn /src/. /models/ && mkdir -p /models/hf-cache"
#
#    The Chatterbox weights live in the HF cache on the host, so also:
#
#    docker run --rm \
#      -v sammonic-models:/models \
#      -v C:\Users\<you>\.cache\huggingface:/hf:ro \
#      alpine sh -c "cp -rn /hf/hub /models/hf-cache/ 2>/dev/null; true"
#
# 3. RUN
#
#    docker compose up -d
#
#    The API is on http://localhost:8765, the web UI on
#    http://localhost:8080.
#
# 4. CHECK
#
#    docker compose exec sidecar python3 /app/AI/chains/selftest_chains.py
#
#    A one-off pipeline run, without the API:
#
#    docker compose run --rm sidecar script \
#      --theme "a lighthouse at dusk" --minutes 5
#
# =============================================================================
# RUNNING IT ON KUBERNETES
# =============================================================================
#
# THE ORDER MATTERS, BECAUSE THE API POD CANNOT START WITHOUT THE MODELS.
#
#   1. the models volume
#        kubectl apply -f k8s/hostpath-pvc.yaml     # the laptop route
#        # or
#        kubectl apply -f k8s/models-pvc.yaml       # a real cluster
#
#   2. the API and the frontend
#        kubectl apply -f k8s/api.yaml
#        kubectl apply -f k8s/web.yaml
#
#   3. the training jobs (one at a time -- they want the same GPU)
#        kubectl apply -f k8s/training-job.yaml
#        kubectl logs -f job/sammonic-train-d
#
# THE GPU IS EXCLUSIVE
# --------------------
# `nvidia.com/gpu: 1` means a second pod asking for a GPU waits for the
# first. So while a training job is running, the API pod cannot serve
# /script or /generate. That is CORRECT -- sharing a 6 GB card between a
# training run and a render produces an OOM at hour two -- but it is worth
# being explicit about the consequence.
#
# The alternative, time-slicing the card, makes the training run's speed
# unpredictable and lets a render push it over the edge. On a laptop the
# workflow is: finish what you are doing, then run the job, then wait.
#
# =============================================================================
# WHAT HAD TO CHANGE IN THE CODE
# =============================================================================
#
# Containerizing meant fixing four Windows assumptions that were baked
# into the runtime paths. All four are now platform-aware, and all four
# were VERIFIED under real Linux (a python:3.11-slim container), not
# eyeballed.
#
# 1. THE MODELS DIRECTORY
#    `D:\sammonic-models` was hardcoded. On Linux there is no drive
#    letter, so it would resolve to a RELATIVE path -- a directory named
#    "D:\sammonic-models" in the current working directory -- and the
#    failure would be "G's GGUF not found", which says nothing about the
#    real cause. Now: Windows keeps the D: path, everything else gets
#    /models.
#
# 2. THE BINARY NAME
#    `llama-server.exe` was hardcoded. In the Linux image the binary is
#    `llama-server`, and a hard-coded .exe would fail with "llama-server.exe
#    not found" -- a message that is actively misleading, because there is
#    no .exe anywhere in the image. Both spellings are now tried on both
#    platforms.
#
# 3. THE CUDA RUNTIME LOOKUP
#    The Windows build loads ggml-cuda.dll from the exe's own directory.
#    On Linux the NVIDIA container runtime injects the libraries and
#    patches the loader's cache, so there is nothing to find. The lookup
#    now returns None on Linux, which is correct -- the loader finds them
#    where the runtime put them.
#
# 4. THE PIECETABLE LIBRARY
#    The editor's C++ core is a .dll on Windows and a .so on Linux. Only
#    the Windows spellings were searched, so /edit/* would have returned
#    503 in the container with the frontend silently dead.
#
# =============================================================================
# VERIFIED, NOT ASSUMED
# =============================================================================
#
#   - the Dockerfile passes `docker build --check` with no warnings, and
#     both CUDA base images resolve
#   - all 12 Kubernetes resources pass `kubeconform -strict` against the
#     1.29 API schema. This caught three REAL errors: terminationGrace-
#     PeriodSeconds was under the container instead of the pod, which is
#     a schema violation.
#   - the sidecar starts under real Linux and serves:
#       /health  -> 200 {"status": "ok", ...}
#       /lint    -> 200, ok=True, no errors on a clean script
#       /script  -> 400 on a negative duration (a clean refusal, not a
#                   crash)
#   - the platform-aware paths resolve correctly under Linux:
#       MODEL_DIR      -> /models
#       DEFAULT_G_GGUF -> /models/gguf/ours_g_q4km.gguf
#       LLAMA_CPP_DIR  -> /opt/llamacpp
#
# =============================================================================
