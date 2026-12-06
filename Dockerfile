# syntax=docker/dockerfile:1.7
# =============================================================================
# Sammonic -- the API + pipeline container
# =============================================================================
#
# WHAT THIS IMAGE IS
# ------------------
# One container that runs the sidecar (the HTTP API) and can run the whole
# pipeline: G -> lint -> D -> memory -> script -> TTS -> FX.
#
# WHAT IS IN THE IMAGE
# --------------------
#   - Python 3.11 + the training/generation stack (torch, transformers,
#     peft, chatterbox-tts, langchain)
#   - llama.cpp's `llama-server` and `llama-quantize`, BUILT FROM SOURCE
#   - the C++ piece-table core, built as a .so
#   - ffmpeg (the tempo pass and the mp3 encode both need it)
#
# WHAT IS NOT IN THE IMAGE
# ------------------------
#   - the models. They are 8+ GB and they change (a new adapter, a new
#     quant). They are mounted at /models from a volume instead. Baking
#     them in would make every image push 8 GB and every model change a
#     rebuild.
#
# WHY LLAMA.CPP IS BUILT HERE RATHER THAN COPIED
# ----------------------------------------------
# The Windows build the repo uses is `llama-server.exe` with a CUDA
# runtime DLL beside it. Neither of those exists on Linux, and there is no
# official prebuilt Linux+CUDA binary that is guaranteed to match the
# llama.cpp revision the GGUF converters were validated against (b12921).
#
# Building from source at a PINNED revision is the only way to get a
# server that is guaranteed to agree with the converters in AI/export/.
# If the two disagree on a tensor layout, the symptom is a model that
# scores differently from the one that was measured -- which is the kind
# of bug that is invisible until the output is wrong.
#
# THE ARGUMENT IS THE PIN, NOT A BRANCH
# -------------------------------------
# A branch would silently change under you. A tag can be force-pushed. A
# commit SHA cannot.
#
# =============================================================================
# THE TWO FLAVOURS
# =============================================================================
#
# This image has two build flavours, selected by build args, because the
# deployment target decides:
#
#   GPU (the default)   the card exists. CUDA llama.cpp, CUDA torch.
#                       This is what goes on a real cluster.
#
#   CPU                 no card. Plain llama.cpp, CPU torch, ~50x slower
#                       but entirely functional. This is what goes on a
#                       kind cluster, a CPU node in a mixed cluster, or a
#                       CI runner.
#
#   docker build -f Dockerfile \\
#       --build-arg LLAMA_CUDA=ON \\
#       --build-arg BUILDER_BASE=nvidia/cuda:12.4.1-devel-ubuntu22.04 \\
#       --build-arg RUNTIME_BASE=nvidia/cuda:12.4.1-runtime-ubuntu22.04 \\
#       --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cu124 \\
#       --build-arg TORCH_VERSION=2.6.0+cu124 \\
#       -t sammonic:gpu .
#
#   docker build -f Dockerfile \\
#       --build-arg LLAMA_CUDA=OFF \\
#       --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cpu \\
#       --build-arg TORCH_VERSION=2.6.0+cpu \\
#       -t sammonic:cpu .
#
# The two flavours share every line of the app layer, so they cannot
# drift apart in behaviour -- only in the accelerator.
#
# =============================================================================

ARG BUILDER_BASE=ubuntu:22.04
ARG RUNTIME_BASE=ubuntu:22.04

# ---------------------------------------------------------------- builder
# The CUDA toolkit is needed to COMPILE llama.cpp, and it is 5 GB. It is
# not needed to RUN it -- the runtime is injected by the NVIDIA container
# runtime. So the build happens in a stage that never ships.
FROM ${BUILDER_BASE} AS llamacpp-builder

ARG LLAMA_CUDA=OFF
ARG LLAMA_CPP_REV=b12921
# The GPU architectures to compile for. 86 is the RTX 3050 Laptop's
# compute capability (Ampere). On a server you want more:
#   --build-arg CUDA_ARCHS="80;86;89;90"
# Each extra architecture costs build time and image size.
ARG CUDA_ARCHS=86

RUN apt-get update && apt-get install -y --no-install-recommends \
        git ca-certificates build-essential cmake \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src
RUN git clone --filter=blob:none https://github.com/ggml-org/llama.cpp.git \
    && cd llama.cpp \
    && git checkout ${LLAMA_CPP_REV} \
    && git rev-parse HEAD > /src/llamacpp_commit.txt

# -DGGML_CUDA=ON is the whole point: without it the server runs on CPU and
# a 3B model at 4-bit takes minutes per section instead of seconds.
# CUBLAS and CUBLASLT are separate archives in the CUDA toolkit and both
# are needed; omitting CUBLASLT fails at runtime with a confusing
# "cublasLtMatmul not found" rather than at build time.
#
# THE CUDA CHECK IS DELIBERATE: if the build was asked for CUDA but the
# toolkit is not in the base image, the build must FAIL HERE, loudly.
# Otherwise the build silently produces a CPU binary, the image is
# tagged as a GPU image, and the failure appears much later as a pod
# that is 50x slower than anyone expected.
RUN cd /src/llama.cpp && \
    if [ "${LLAMA_CUDA}" = "ON" ]; then \
        command -v nvcc >/dev/null 2>&1 || { \
            echo "FATAL: LLAMA_CUDA=ON but nvcc is not in the builder image." >&2; \
            echo "       BUILDER_BASE must be a CUDA devel image, e.g." >&2; \
            echo "       nvidia/cuda:12.4.1-devel-ubuntu22.04" >&2; \
            exit 1; }; \
        cmake -B build \
            -DCMAKE_BUILD_TYPE=Release \
            -DGGML_CUDA=ON \
            -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCHS}" \
            -DLLAMA_CURL=OFF \
            -DLLAMA_BUILD_TESTS=OFF \
            -DLLAMA_BUILD_EXAMPLES=OFF \
    ; else \
        cmake -B build \
            -DCMAKE_BUILD_TYPE=Release \
            -DGGML_CUDA=OFF \
            -DLLAMA_CURL=OFF \
            -DLLAMA_BUILD_TESTS=OFF \
            -DLLAMA_BUILD_EXAMPLES=OFF \
    ; fi \
    && cmake --build build --config Release -j"$(nproc)" \
        --target llama-server llama-quantize \
    && mkdir -p /out \
    && cp build/bin/llama-server /out/ \
    && cp build/bin/llama-quantize /out/ \
    && cp build/bin/*.so /out/ 2>/dev/null || true

# --------------------------------------------------------------- runtime
FROM ${RUNTIME_BASE} AS runtime

# The NVIDIA container runtime injects the driver libraries and the CUDA
# runtime at container start. The image only needs the user-space runtime
# libraries, which this base already has.
#
# Why Ubuntu 22.04 and not the slim image: the python slim variants do not
# have the shared libraries torch's C extensions link against, and the
# failure is an ImportError at runtime that looks like a torch bug.
ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    # The models live on a volume, not in the image.
    SAMMONIC_MODEL_DIR=/models \
    # llama.cpp's binaries are in the image now.
    SAMMONIC_LLAMACPP=/opt/llamacpp \
    SAMMONIC_LLAMA_SERVER=/opt/llamacpp/llama-server \
    SAMMONIC_LLAMA_QUANTIZE=/opt/llamacpp/llama-quantize \
    # Where the HuggingFace cache goes. On a laptop the default (~/.cache)
    # is on C:, which is the drive that is always nearly full.
    HF_HOME=/models/hf-cache \
    # Keep HF from trying to phone home on every model load.
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1

# PYTHON 3.11 IS NOT IN UBUNTU 22.04's DEFAULT REPOSITORIES
# -----------------------------------------------------------
# 22.04 ships python3.10. The repo is developed and tested on 3.11.
#
# The universe repo DOES carry python3.11, but only as 3.11.0~rc1 --
# a release candidate. Installing an rc1 in a production image is how
# you get a bug that only reproduces on one machine, so the deadsnakes
# PPA is used instead for a real 3.11.
#
# gnupg IS INSTALLED FIRST, AND THAT IS NOT OPTIONAL
# ---------------------------------------------------
# add-apt-repository imports the PPA's key with gpg, and gpg shells out
# to gpg-agent. Without gnupg there is no agent binary and the import
# fails with:
#
#   gpg: error running '/usr/bin/gpg-agent': probably not installed
#   gpg: failed to start agent ... Configuration error
#   ShortcutException: ... returned non-zero exit status 2
#
# The error mentions gpg-agent but not the missing package, so it reads
# like a key problem rather than a missing dependency. Installing gnupg
# first is the fix.
#
# The PPA is pinned to jammy explicitly -- without the codename the
# PPA silently does not match on a different release and apt-get update
# fails in a way that reads like a network problem.
RUN apt-get update && apt-get install -y --no-install-recommends \
        software-properties-common \
        gnupg \
        ca-certificates \
    && add-apt-repository -y ppa:deadsnakes/ppa \
    && apt-get update && apt-get install -y --no-install-recommends \
        python3.11 python3.11-venv python3.11-dev \
        ffmpeg \
        libsndfile1 \
        git ca-certificates \
        curl \
    && rm -rf /var/lib/apt/lists/*

# THE APPLICATION LIVES IN A VIRTUALENV
# -------------------------------------
# deadsnakes' python3.11 has no pip (`python3.11 -m pip` -> "No module
# named pip"), and Debian/Ubuntu mark the system python as
# EXTERNALLY-MANAGED, which makes a plain `pip install` into it fail
# with a refusal rather than an error you can read.
#
# A venv solves both at once: `python3.11 -m venv` bootstraps pip from
# the ensurepip wheel that python3.11-venv provides, and the venv is
# not externally managed, so packages install into it normally.
#
# It also matches how the repo is run on the host -- requirements.txt
# says "Prefer a virtualenv" for exactly the same reason: installing
# the training stack globally shifts versions that other tools pin.
#
# Putting the venv FIRST on PATH means `python` and `pip` in every
# later RUN and in the entrypoint are the venv's, and the system
# python is out of the way.
RUN python3.11 -m venv /opt/venv
ENV PATH="/opt/venv/bin:${PATH}"
RUN python --version && pip --version

# --- llama.cpp ---------------------------------------------------------
COPY --from=llamacpp-builder /out/ /opt/llamacpp/
RUN chmod +x /opt/llamacpp/llama-server /opt/llamacpp/llama-quantize \
    && ldconfig

# --- the app -----------------------------------------------------------
WORKDIR /app

# The dependency layer is copied and installed BEFORE the source, so a
# code change does not reinstall 4 GB of wheels. This is the single
# biggest build-time win and it is why the requirements are a separate
# COPY.
COPY requirements.txt /app/requirements.txt

# TORCH AND CHATTERBOX ARE INSTALLED SEPARATELY
# ----------------------------------------------
# requirements.txt pins `torch==2.6.0+cu124`, because that is the build
# the laptop uses. That exact pin cannot be satisfied on the CPU
# flavour, and pip does not have an "exclude" -- so the two torch lines
# are filtered out and torch is installed explicitly from the index that
# matches the flavour.
#
# chatterbox-tts is filtered out for a different reason: its dependency
# list includes gradio, a web framework this container has no use for,
# which drags in a dozen more packages. It is installed with --no-deps
# further down, with its real dependencies listed explicitly.
#
# The filter is done IN THE BUILD rather than with a second requirements
# file because requirements.txt is the host's contract too: on Windows
# the same file must keep its exact pins, or the laptop and the
# container stop being the same application.
ARG TORCH_INDEX=https://download.pytorch.org/whl/cu124
ARG TORCH_VERSION=2.6.0+cu124

RUN set -eux; \
    grep -v -E '^(torch|torchaudio|chatterbox-tts)[=<>]' \
        /app/requirements.txt > /tmp/requirements.txt; \
    python -m pip install --upgrade pip setuptools wheel; \
    python -m pip install --extra-index-url "${TORCH_INDEX}" \
        "torch==${TORCH_VERSION}" "torchaudio==${TORCH_VERSION}"; \
    python -m pip install -r /tmp/requirements.txt; \
    rm -f /tmp/requirements.txt

# chatterbox-tts IS on PyPI (0.1.7), so it is a plain pinned dependency
# rather than a git checkout. Verified: `pip index versions chatterbox-tts`
# lists 0.1.7 as the current release, and that is the version this repo
# was developed and rendered against.
#
# It is installed HERE rather than being left to requirements.txt because
# it needs --no-deps: it pins `torch==2.6.0` exactly, and pip resolving
# that from PyPI DOWNLOADS THE CPU BUILD and replaces the cu124 one that
# is already installed. The symptom is a 2-minute render becoming a
# 2-hour one, with no error anywhere. --no-deps keeps the torch that
# requirements.txt installed from the cu124 index.
#
# The dependency list below is chatterbox-tts 0.1.7's OWN metadata, read
# with `importlib.metadata.requires('chatterbox-tts')` -- not guessed.
# Two of them are deliberately NOT installed:
#
#   - gradio: chatterbox imports it for its demo UI. It is not used by
#     generate.py, it is a large dependency, and it pulls in a web
#     framework the container has no use for.
#   - torch/torchaudio: already installed from the flavour's index.
#
# transformers is pinned to 5.2.0 because that is the version this repo
# was measured against (see AI/MODELS.md) and the version the ModernBERT
# problem_type trap was observed on.
RUN python -m pip install --no-cache-dir --no-deps chatterbox-tts==0.1.7 \
    && python -m pip install --no-cache-dir \
        "numpy<2.0.0,>=1.24.0" \
        "librosa==0.11.0" \
        "s3tokenizer" \
        "transformers==5.2.0" \
        "diffusers==0.29.0" \
        "resemble-perth>=1.0.0" \
        "conformer==0.3.2" \
        "safetensors==0.5.3" \
        "spacy-pkuseg" \
        "pykakasi==2.3.0" \
        "pyloudnorm" \
        "omegaconf"

COPY . /app

# The entrypoint must be executable INSIDE the image.
#
# It is chmod'd here rather than relying on the file's mode on the build
# host. That is not tidiness: on Windows the filesystem has no execute
# bit, Docker Desktop synthesizes one in the copy, and the synthesized
# bit is not something the git index can carry. A `git clone` on Linux
# would therefore get a non-executable entrypoint.sh and the container
# would fail with "permission denied" -- a failure that only appears on
# someone else's machine.
RUN chmod +x /app/docker/entrypoint.sh /app/docker/*.sh 2>/dev/null || true

# --- the C++ piece-table core -----------------------------------------
# It is a .so on Linux, not a .dll. It is built here rather than
# committed, because a committed binary is a binary nobody can patch.
RUN apt-get update && apt-get install -y --no-install-recommends \
        cmake g++ make \
    && cmake -S /app/app/cpp -B /app/app/cpp/build -DCMAKE_BUILD_TYPE=Release \
    && cmake --build /app/app/cpp/build -j"$(nproc)" \
    && apt-get purge -y cmake g++ make \
    && apt-get autoremove -y \
    && rm -rf /var/lib/apt/lists/*

# --- the models mount point -------------------------------------------
# The volume is mounted HERE. It holds:
#   /models/gguf/ours_g_q4km.gguf     the generator
#   /models/gguf/ours_d_q4km.gguf     the discriminator (once trained)
#   /models/hf-cache/                 the Chatterbox + HF weights
RUN mkdir -p /models/gguf /models/hf-cache

# --- a non-root user ---------------------------------------------------
# The container writes to /app/AI/logs and to the model's directory.
RUN useradd --create-home --uid 10001 sammonic \
    && mkdir -p /app/AI/logs \
    && chown -R sammonic:sammonic /app /models
USER sammonic

EXPOSE 8765

# The health check is the sidecar's own /health route. It answers 200
# only once the server can serve, and it does NOT touch the GPU -- so a
# liveness probe on a GPU node cannot itself cause an OOM.
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8765/health || exit 1

ENTRYPOINT ["/app/docker/entrypoint.sh"]
CMD ["sidecar"]
