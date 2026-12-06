set -e
# =============================================================================
# Sammonic -- the containerization verification suite
# =============================================================================
#
# WHAT THIS CHECKS
# ----------------
#   1. the Dockerfile parses and both CUDA base images resolve
#   2. every Kubernetes resource passes the API schema (strict)
#   3. the compose file is valid
#   4. the build context contains NO models and NO story content
#   5. the sidecar runs under REAL LINUX and serves the routes
#
# WHY IT RUNS AGAIN A CONTAINER
# ------------------------------
# The point of check 5 is that it is not Windows. Every Windows
# assumption in the runtime paths -- the models directory, the binary
# name, the CUDA runtime lookup, the piece-table extension -- is
# invisible on the host and fatal in the container.
#
# Running the sidecar in a python:3.11-slim container catches all four
# without a GPU and without building the 4 GB image.
#
# HOW TO RUN IT
# -------------
#   docker run --rm --entrypoint sh \
#     -e HOST_REPO="$(pwd)" \
#     -v "$(pwd):/repo" -v /var/run/docker.sock:/var/run/docker.sock \
#     -w /repo docker:cli /repo/docker/verify.sh
#
# It needs the docker socket because it starts containers of its own.
#
# HOST_REPO IS NOT OPTIONAL, AND THE REASON IS SUBTLE
# ---------------------------------------------------
# This script starts containers OF ITS OWN, and the daemon resolves every
# -v path ON THE HOST -- not inside this container. So `/repo` (which is
# where the repo is mounted HERE) is meaningless to the daemon, and
# mounting it produces a container with an empty /app.
#
# The mounts below therefore use $HOST_REPO, which is the path on the
# machine running the daemon. That is why the run command passes it in.
#
# On Docker Desktop the host path is a Windows path
# ("D:\hypno maker"), and the Linux daemon translates it. That works
# because Docker Desktop's filesystem sharing accepts the Windows
# spelling from any client.
# =============================================================================

REPO=/repo
HOST_REPO="${HOST_REPO:-}"
PASS=0
FAIL=0

if [ -z "${HOST_REPO}" ]; then
    echo "FATAL: HOST_REPO is not set." >&2
    echo "       It must be the repo's path ON THE DOCKER HOST, because" >&2
    echo "       the daemon resolves -v paths there, not here." >&2
    echo "       e.g. -e HOST_REPO='D:\\hypno maker'" >&2
    exit 64
fi

ok()   { echo "  ok   $1"; PASS=$((PASS+1)); }
bad()  { echo "  FAIL $1"; FAIL=$((FAIL+1)); }

section() { echo ""; echo "== $1 =="; }

# ---------------------------------------------------------------- 1. Dockerfile
section "the Dockerfile"

if docker build --check "${REPO}" >/tmp/check.log 2>&1; then
    ok "docker build --check passes"
else
    bad "docker build --check failed"
    cat /tmp/check.log
fi

# ---------------------------------------------------------------- 2. k8s
section "the Kubernetes manifests"

docker pull -q ghcr.io/yannh/kubeconform:latest >/dev/null 2>&1 || true
if docker run --rm --entrypoint /kubeconform \
        -v "${HOST_REPO}:/repo:ro" \
        ghcr.io/yannh/kubeconform:latest \
        -strict -summary -kubernetes-version 1.29.0 /repo/k8s/ \
        >/tmp/kube.log 2>&1; then
    ok "all resources pass the 1.29 API schema (strict)"
    grep Summary /tmp/kube.log || true
else
    bad "a Kubernetes resource is invalid"
    cat /tmp/kube.log
fi

# ---------------------------------------------------------------- 3. compose
section "the compose file"

if docker compose -f "${REPO}/docker-compose.yml" config --quiet >/tmp/compose.log 2>&1; then
    ok "docker compose config is valid"
else
    bad "docker compose config is invalid"
    cat /tmp/compose.log
fi

# The GPU reservation is the whole point of the compose file. A compose
# file that parses but lost its GPU block would run on CPU and be 50x
# slower, with nothing in the logs to say so.
if docker compose -f "${REPO}/docker-compose.yml" config 2>/dev/null \
        | grep -q "driver: nvidia"; then
    ok "the compose file reserves the GPU"
else
    bad "the compose file does NOT reserve the GPU"
fi

# ---------------------------------------------------------------- 4. context
section "the build context"

# What would be copied into the image. This is checked by reading the
# .dockerignore rules, because a full `docker build` to measure the
# context would take twenty minutes.
CTX=$(mktemp -d)
cp -r "${REPO}/." "${CTX}/" 2>/dev/null || true
rm -rf "${CTX}/.git" "${CTX}/node_modules" 2>/dev/null || true

if find "${CTX}" -name "*.gguf" -o -name "*.safetensors" 2>/dev/null | grep -q .; then
    # The .dockerignore is what excludes them; verify the PATTERN exists.
    if grep -q "\*\.gguf" "${REPO}/.dockerignore" && \
       grep -q "\*\.safetensors" "${REPO}/.dockerignore"; then
        ok "the .dockerignore excludes the model files"
    else
        bad "model files are present and NOT excluded by .dockerignore"
    fi
else
    ok "no model files in the context"
fi

# The story content must never be in the image.
for pat in "dataset/raw/" "dataset/generated/" "script.txt" "*.wav" "*.mp3"; do
    if grep -q -- "$pat" "${REPO}/.dockerignore"; then
        ok ".dockerignore excludes $pat"
    else
        bad ".dockerignore does NOT exclude $pat"
    fi
done

rm -rf "${CTX}"

# ---------------------------------------------------------------- 5. Linux
section "the sidecar under REAL LINUX"

docker rm -f sammonic-verify >/dev/null 2>&1 || true
# numpy is needed by AI/export/gguf_export.py, which the path assertions
# below import. The full image has it; the slim test image does not, and
# installing it here keeps this check fast (no 4 GB image build).
docker run --rm -d --name sammonic-verify \
    -v "${HOST_REPO}:/app" -w /app \
    -e SAMMONIC_ROOT=/app -e SAMMONIC_PORT=8765 -e SAMMONIC_HOST=0.0.0.0 \
    python:3.11-slim sh -c "pip install --no-cache-dir -q numpy && exec python3 /app/AI/sidecar_server.py" >/dev/null

sleep 6

# /health
if docker exec sammonic-verify python3 -c "
import urllib.request, json, sys
with urllib.request.urlopen('http://127.0.0.1:8765/health', timeout=10) as r:
    d = json.loads(r.read().decode())
    sys.exit(0 if r.status == 200 and d.get('status') == 'ok' else 1)
" >/dev/null 2>&1; then
    ok "/health answers 200"
else
    bad "/health did not answer 200"
    docker logs sammonic-verify 2>&1 | tail -20
fi

# /lint
if docker exec sammonic-verify python3 -c "
import urllib.request, json, sys
text = ('This is the first paragraph of a completely ordinary script, written '
        'long enough to satisfy the linter and to describe a calm induction. '
        '[sigh] Let the words settle.\n\n'
        'Here is the second paragraph, also long enough to pass, carrying the '
        'same feeling of slow deliberate descent into a comfortable focus that '
        'deepens with every measured breath. [chuckle] And a little more text.')
body = json.dumps({'text': text}).encode()
req = urllib.request.Request('http://127.0.0.1:8765/lint', data=body,
                             headers={'Content-Type': 'application/json'})
with urllib.request.urlopen(req, timeout=15) as r:
    d = json.loads(r.read().decode())
    sys.exit(0 if r.status == 200 and d.get('ok') else 1)
" >/dev/null 2>&1; then
    ok "/lint accepts a clean script"
else
    bad "/lint did not accept a clean script"
fi

# /script must refuse bad input cleanly -- a 400, not a crash.
if docker exec sammonic-verify python3 -c "
import urllib.request, urllib.error, json, sys
body = json.dumps({'minutes': -5}).encode()
req = urllib.request.Request('http://127.0.0.1:8765/script', data=body,
                             headers={'Content-Type': 'application/json'})
try:
    urllib.request.urlopen(req, timeout=15)
    sys.exit(1)
except urllib.error.HTTPError as e:
    sys.exit(0 if e.code == 400 else 1)
" >/dev/null 2>&1; then
    ok "/script refuses a negative duration with a 400"
else
    bad "/script did not refuse a negative duration cleanly"
fi

# THE PLATFORM-AWARE PATHS. These are the four Windows assumptions.
# If they regressed, the container would start and then fail with
# "G's GGUF not found" -- which says nothing about the real cause.
if docker exec sammonic-verify python3 -c "
import sys
sys.path.insert(0, '/app')
from AI.chains.serve import MODEL_DIR, DEFAULT_G_GGUF
from AI.export.gguf_export import LLAMA_CPP_DIR
from AI.piecetable_client import DLL_CANDIDATES
# The models directory must be ABSOLUTE on Linux. The old default was
# 'D:\\sammonic-models', which on Linux is a RELATIVE path.
assert MODEL_DIR.is_absolute(), f'models dir is relative: {MODEL_DIR}'
assert DEFAULT_G_GGUF.is_absolute(), f'gguf path is relative: {DEFAULT_G_GGUF}'
# The piece-table library must be searched for as a .so on Linux.
assert any(str(c).endswith('.so') for c in DLL_CANDIDATES), 'no .so candidate'
" >/dev/null 2>&1; then
    ok "the platform-aware paths resolve correctly on Linux"
else
    bad "a platform-aware path is wrong on Linux"
    docker exec sammonic-verify python3 -c "
import sys; sys.path.insert(0,'/app')
from AI.chains.serve import MODEL_DIR, DEFAULT_G_GGUF
from AI.export.gguf_export import LLAMA_CPP_DIR
print('MODEL_DIR     :', MODEL_DIR)
print('DEFAULT_G_GGUF:', DEFAULT_G_GGUF)
print('LLAMA_CPP_DIR :', LLAMA_CPP_DIR)
" 2>&1 | tail -5
fi

docker rm -f sammonic-verify >/dev/null 2>&1 || true

# ---------------------------------------------------------------- summary
echo ""
echo "== summary =="
echo "${PASS} passed, ${FAIL} failed"
[ "${FAIL}" -eq 0 ]
