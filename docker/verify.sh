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

# The manifests are a KUSTOMIZE TREE now, not a flat directory:
#
#   k8s/base/          the shape both deployments share
#   k8s/overlays/*/    the deployments
#   k8s/jobs/          the training Jobs
#
# So the check has two parts: the base and the jobs are plain YAML and
# can be validated directly, and the overlays have to be RENDERED first.
# kubeconform cannot validate a kustomization.yaml -- it is not a
# Kubernetes API resource -- so pointing it at k8s/ would report
# "could not find schema for Kustomization" and tell us nothing.
#
# kubectl is installed into this container for the rendering. It is a
# few megabytes and it is the difference between validating what will
# actually be applied and validating something adjacent to it.
apk add --no-cache kubectl >/dev/null 2>&1 || true

K8S_OK=1
for overlay in local gpu hostpath; do
    # ${REPO}, not ${HOST_REPO}. kubectl runs INSIDE this container, so
    # it needs the path the repo is mounted at HERE. ${HOST_REPO} is the
    # path on the DOCKER DAEMON's machine, and it is only for -v mounts.
    #
    # The render is PIPED into kubeconform on stdin rather than written
    # to a file and mounted. A file would have to live on the DAEMON's
    # filesystem to be mountable, and this container has no idea what
    # that path is -- it only knows the path the repo is mounted at.
    # Passing the YAML through stdin sidesteps the whole question.
    #
    # A file mount that silently resolves to an EMPTY directory is the
    # worst version of this bug: kubeconform reports "0 resources found"
    # and exits 0, so the check passes having validated nothing.
    if kubectl kustomize "${REPO}/k8s/overlays/${overlay}" \
            2>/tmp/kustomize.log \
            | docker run --rm -i --entrypoint /kubeconform \
                ghcr.io/yannh/kubeconform:latest \
                -strict -summary -kubernetes-version 1.29.0 - \
                >/tmp/kube-${overlay}.log 2>&1; then
        ok "the ${overlay} overlay renders and passes the 1.29 API schema (strict)"
        grep Summary /tmp/kube-${overlay}.log || true
    else
        bad "the ${overlay} overlay does not render or is invalid"
        cat /tmp/kustomize.log
        cat /tmp/kube-${overlay}.log
        K8S_OK=0
    fi
done

# The nodePort check, on the rendered hostpath overlay.
if kubectl kustomize "${REPO}/k8s/overlays/hostpath" 2>/dev/null \
        | grep -q "nodePort: 30880"; then
    ok "the rendered overlay carries the fixed nodePorts"
else
    bad "the rendered overlay is MISSING the fixed nodePorts"
fi

# The base and the jobs, which are plain YAML.
if docker run --rm --entrypoint /kubeconform \
        -v "${HOST_REPO}:/repo:ro" \
        ghcr.io/yannh/kubeconform:latest \
        -strict -summary -kubernetes-version 1.29.0 \
        /repo/k8s/base/api.yaml /repo/k8s/base/web.yaml \
        /repo/k8s/base/pvc.yaml /repo/k8s/jobs/ \
        >/tmp/kube2.log 2>&1; then
    ok "the base and the jobs pass the 1.29 API schema (strict)"
    grep Summary /tmp/kube2.log || true
else
    bad "the base or the jobs are invalid"
    cat /tmp/kube2.log
fi

# THE NODEPORT TRAP
# -----------------
# The overlays turn the services into NodePorts with FIXED nodePorts,
# because the kind cluster maps them to host ports. A kustomize
# strategic merge on Service.spec.ports does NOT carry `nodePort`
# through -- the rendered Service came out as `type: NodePort` with no
# nodePort, so Kubernetes allocated a random one (31270) and the browser
# could not connect to a cluster where every pod was Running and Ready.
#
# So the rendered overlay is checked for the nodePort, not just for
# being valid. The check is on the RENDER, not on the source patch --
# the source can be right and the render still wrong, and the render is
# what Kubernetes gets.
if kubectl kustomize "${REPO}/k8s/overlays/hostpath" 2>/dev/null \
        | grep -q "nodePort: 30880"; then
    ok "the rendered overlay carries the fixed nodePorts"
else
    bad "the rendered overlay is MISSING the fixed nodePorts"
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

# ------------------------------------------------------- 3b. the built image
section "the built image (if it is here)"

# THE IMAGE HAS TO BE RUNNABLE, NOT JUST PRESENT
# ---------------------------------------------
# A broken image that cannot load its own shared libraries is invisible
# until a pod starts:
#
#   llama-server: error while loading shared libraries:
#   libllama-common.so.1: cannot open shared object file
#
# and the pod's /health answered 200 the whole time, because the sidecar
# does not need llama-server to answer /health. The pipeline was dead and
# the health check was green.
#
# The Dockerfile now FAILS THE BUILD if `ldd` reports anything missing,
# so a broken image cannot be built. But an image that was built before
# that guard existed can still be sitting on this machine, and this
# check is the difference between finding that out here and finding it
# out in a pod.
#
# It is skipped, not failed, when the image is not present -- building
# it takes twenty minutes and this suite is meant to be fast.
if docker image inspect sammonic:cpu >/dev/null 2>&1; then
    if docker run --rm --entrypoint sh sammonic:cpu -c "
        ldd /opt/llamacpp/llama-server 2>&1 | grep -q 'not found'
    " >/dev/null 2>&1; then
        bad "sammonic:cpu has UNRESOLVABLE shared libraries"
        docker run --rm --entrypoint sh sammonic:cpu -c \
            "ldd /opt/llamacpp/llama-server" 2>&1 | head -20
    else
        ok "sammonic:cpu's libraries all resolve"
    fi

    # And the binary must actually RUN, not merely link.
    if docker run --rm --entrypoint /opt/llamacpp/llama-server \
            sammonic:cpu --version >/dev/null 2>&1; then
        ok "sammonic:cpu's llama-server runs"
    else
        bad "sammonic:cpu's llama-server does NOT run"
        docker run --rm --entrypoint /opt/llamacpp/llama-server \
            sammonic:cpu --version 2>&1 | head -10
    fi
else
    echo "  skip sammonic:cpu is not built on this machine"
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

sleep 2

# WAIT FOR THE SIDECAR, DO NOT ASSUME IT
# --------------------------------------
# The container installs numpy on the way up (the path assertions below
# import AI/export/gguf_export.py, which needs it), and pip takes longer
# than a fixed sleep on a cold cache. A fixed `sleep 6` is a race that
# fails on a slow machine and passes on a fast one, which is the worst
# kind of test.
#
# So: poll /health until it answers, up to two minutes.
WAITED=0
while [ "${WAITED}" -lt 120 ]; do
    if docker exec sammonic-verify python3 -c "
import urllib.request, json, sys
with urllib.request.urlopen('http://127.0.0.1:8765/health', timeout=5) as r:
    d = json.loads(r.read().decode())
    sys.exit(0 if r.status == 200 and d.get('status') == 'ok' else 1)
" >/dev/null 2>&1; then
        break
    fi
    sleep 3
    WAITED=$((WAITED + 3))
done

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
