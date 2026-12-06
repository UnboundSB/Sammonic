#!/usr/bin/env bash
# =============================================================================
# Sammonic container entrypoint
# =============================================================================
#
# WHAT THIS DOES
# --------------
# Three modes, chosen by the first argument:
#
#   sidecar    run the HTTP API (the default)
#   script     run the pipeline once: theme + minutes -> script
#   render     render an existing script to audio
#   shell      drop into a shell (for debugging)
#
# WHY THE CHECKS ARE HERE AND NOT IN THE PYTHON
# ----------------------------------------------
# Every one of these failures has a DIFFERENT cause and a DIFFERENT fix.
# A container that starts and then dies with a Python traceback three
# minutes later tells the operator nothing about which of these it was.
# Failing here, with the actual path and the actual reason, is the
# difference between "the pod is CrashLoopBackOff" and "the pod is
# CrashLoopBackOff because SAMMONIC_MODEL_DIR points at a directory that
# is not mounted".
#
# =============================================================================
set -euo pipefail

MODE="${1:-sidecar}"
shift || true

MODELS_DIR="${SAMMONIC_MODEL_DIR:-/models}"
GGUF_DIR="${MODELS_DIR}/gguf"

# --- the model directory must exist and be mounted ----------------------
#
# A missing mount is the single most common container failure, and it is
# silent: the directory exists in the image (it was mkdir'd there), it is
# simply EMPTY. The image creating the mount point is what makes this
# failure possible at all -- and checking for it is what makes it
# diagnosable.
if [ ! -d "${MODELS_DIR}" ]; then
    echo "FATAL: SAMMONIC_MODEL_DIR=${MODELS_DIR} does not exist." >&2
    echo "       Mount the models volume there." >&2
    exit 78   # EX_CONFIG
fi

if [ -z "$(ls -A "${MODELS_DIR}" 2>/dev/null)" ]; then
    echo "FATAL: ${MODELS_DIR} is EMPTY." >&2
    echo "       The models volume is not mounted, or it is mounted but empty." >&2
    echo "       It must contain:" >&2
    echo "         ${GGUF_DIR}/ours_g_q4km.gguf   the generator" >&2
    echo "         ${GGUF_DIR}/ours_d_q4km.gguf   the discriminator (optional)" >&2
    echo "         ${MODELS_DIR}/hf-cache/         the Chatterbox weights" >&2
    exit 78
fi

# --- the generator is the one model that is not optional ---------------
if [ ! -f "${SAMMONIC_G_GGUF:-${GGUF_DIR}/ours_g_q4km.gguf}" ]; then
    echo "FATAL: the generator GGUF is missing." >&2
    echo "       expected: ${SAMMONIC_G_GGUF:-${GGUF_DIR}/ours_g_q4km.gguf}" >&2
    echo "       found   : $(ls -1 "${GGUF_DIR}" 2>/dev/null | tr '\n' ' ')" >&2
    exit 78
fi

# --- llama.cpp ----------------------------------------------------------
if [ ! -x "${SAMMONIC_LLAMA_SERVER:-/opt/llamacpp/llama-server}" ]; then
    echo "FATAL: llama-server not found at ${SAMMONIC_LLAMA_SERVER:-/opt/llamacpp/llama-server}" >&2
    echo "       The image is broken -- the binary is built in the builder stage." >&2
    exit 78
fi

# --- CUDA ---------------------------------------------------------------
# A CUDA-less container is not fatal on its own: the code falls back to
# CPU, and a CPU run is slow but correct. But it is a 50x slowdown, so
# it is worth saying out loud -- otherwise the operator waits four hours
# for a render and never learns why.
if command -v nvidia-smi >/dev/null 2>&1; then
    if nvidia-smi >/dev/null 2>&1; then
        echo "[entrypoint] GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1)"
    else
        echo "[entrypoint] WARNING: nvidia-smi is present but the GPU is not accessible." >&2
        echo "[entrypoint]          The NVIDIA container runtime is probably not" >&2
        echo "[entrypoint]          configured for this pod. Falling back to CPU." >&2
    fi
else
    echo "[entrypoint] WARNING: no nvidia-smi. Running on CPU -- expect a ~50x slowdown." >&2
fi

# --- the piecetable shared library -------------------------------------
# The editor's C++ core is optional at START time. If it is missing, the
# /edit/* routes return 503 and the rest of the app works. That is the
# right behaviour: the editing core is not needed to make a script, and
# refusing to start because of it would take down the whole app for a
# missing optional feature.
PIECE_SO="$(ls /app/app/cpp/build/*.so 2>/dev/null | head -1 || true)"
if [ -n "${PIECE_SO}" ]; then
    echo "[entrypoint] piecetable: ${PIECE_SO}"
else
    echo "[entrypoint] WARNING: the piecetable .so was not found. /edit/* will 503." >&2
fi

echo "[entrypoint] mode: ${MODE}"

case "${MODE}" in
    sidecar)
        # The sidecar is the API. It serves /health (which does not touch
        # the GPU), /script, /generate, /train, /lint and the edit routes.
        #
        # `python`, not `python3.11`: the application's packages live in
        # the virtualenv at /opt/venv, which is first on PATH. The system
        # python cannot see them.
        exec python /app/AI/sidecar_server.py "$@"
        ;;

    script)
        # One pipeline run: theme + minutes -> script (and optionally
        # audio). This is the mode that exercises the whole chain inside
        # the container.
        exec python /app/AI/chains/run_script.py "$@"
        ;;

    render)
        exec python /app/generate.py "$@"
        ;;

    export)
        exec python /app/AI/export/export_gguf.py "$@"
        ;;

    train)
        exec python /app/AI/training/train_qlora.py "$@"
        ;;

    shell)
        exec /bin/bash "$@"
        ;;

    *)
        echo "FATAL: unknown mode '${MODE}'." >&2
        echo "       expected one of: sidecar, script, render, export, train, shell" >&2
        exit 64   # EX_USAGE
        ;;
esac
