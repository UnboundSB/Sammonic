set -e
# =============================================================================
# Sammonic -- deploy to a local kind cluster
# =============================================================================
#
# WHAT THIS DOES
# --------------
# Takes a laptop from "nothing is running" to "the pipeline is serving on
# http://localhost:8765, and the UI is on http://localhost:8080", in one
# command.
#
# It is the EXECUTABLE version of docker/README.md. Everything it does is
# documented there, with the reasoning; this script is just the steps in
# order, so that the next person (or the next you) does not have to
# rediscover them.
#
# THE ORDER MATTERS, AND HERE IS WHY
# ==================================
#
#   1. the cluster       -- kind creates a single-node cluster
#   2. the app image     -- 15 minutes, mostly the llama.cpp compile
#   3. the web image     -- 30 seconds
#   4. the models        -- staged on the host and mounted in
#   5. load the images   -- the node has its own image store
#   6. apply             -- and watch the pods come up
#
# Step 4 is a MOUNT, not a copy, and that is deliberate: the models are
# 6.4 GB, and copying them into the node's image store AND into a
# volume would need 13 GB of disk the laptop does not have. The
# hostPath route mounts the files the laptop already has.
#
# HOW TO RUN IT
# -------------
#   bash docker/deploy.sh                # the whole thing
#   bash docker/deploy.sh --skip-build   # just re-apply
#   bash docker/deploy.sh --teardown     # remove the cluster
#
# It needs THREE things on PATH: docker, kind and kubectl. It is a
# POSIX shell script (Git Bash, WSL, or a Linux box), because the whole
# point is to drive the Docker daemon, the cluster and the manifests
# from one place.
#
# It is NOT meant to run inside the `docker:cli` image -- that image has
# docker but neither kind nor kubectl, and installing them there means
# fetching two more binaries to run a script that already has them.
#
# On this Windows host the cluster's tools live in:
#
#   C:\Users\UnboundSB\AppData\Local\Temp\opencode\kind\kind.exe
#
# so from Git Bash:
#
#   KIND=/c/Users/UnboundSB/AppData/Local/Temp/opencode/kind/kind.exe \
#     bash docker/deploy.sh
#
# =============================================================================

CLUSTER="${CLUSTER:-sammonic}"
REPO="${REPO:-$(cd "$(dirname "$0")/.." && pwd)}"
KIND="${KIND:-kind}"
KUBECTL="${KUBECTL:-kubectl}"
SKIP_BUILD=0
TEARDOWN=0

for arg in "$@"; do
    case "$arg" in
        --skip-build) SKIP_BUILD=1 ;;
        --teardown)   TEARDOWN=1 ;;
        *) echo "unknown argument: $arg" >&2; exit 64 ;;
    esac
done

step() { echo ""; echo "=== $* ==="; }

# ---------------------------------------------------------------- teardown
if [ "${TEARDOWN}" = "1" ]; then
    step "removing the cluster"
    ${KIND} delete cluster --name "${CLUSTER}" || true
    echo "gone"
    exit 0
fi

# ---------------------------------------------------------------- 1. cluster
step "1. the cluster"
if ${KIND} get clusters 2>/dev/null | grep -q "^${CLUSTER}$"; then
    echo "the cluster '${CLUSTER}' already exists"
else
    ${KIND} create cluster --config "${REPO}/docker/kind-cluster.yaml" \
        --wait 300s
fi
${KUBECTL} config use "kind-${CLUSTER}"
${KUBECTL} cluster-info --context "kind-${CLUSTER}"

# ---------------------------------------------------------------- 2. images
if [ "${SKIP_BUILD}" = "0" ]; then
    step "2. the app image (this takes a while: llama.cpp is compiled)"
    # The CPU flavour. A kind node has no GPU, and the GPU flavour
    # would be a CUDA compile for a device the cluster cannot use.
    docker build -f "${REPO}/Dockerfile" \
        --build-arg LLAMA_CUDA=OFF \
        --build-arg BUILDER_BASE=ubuntu:22.04 \
        --build-arg RUNTIME_BASE=ubuntu:22.04 \
        --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cpu \
        --build-arg TORCH_VERSION=2.6.0+cpu \
        -t sammonic:cpu "${REPO}"

    step "3. the web image"
    docker build -f "${REPO}/docker/Dockerfile.web" \
        -t sammonic-web:local "${REPO}"
fi

# ---------------------------------------------------------------- 4. models
step "4. the models"

# The models live on the HOST and the node MOUNTS them. The mount is
# configured in docker/kind-cluster.yaml, and the path depends on the
# host: Docker Desktop translates D:\... to /mnt/host/d/..., while on
# Linux it is just /mnt/sammonic-models.
#
# So the path is DETECTED rather than assumed, because a wrong guess
# here produces a pod that starts cleanly and then fails to find its
# generator -- with a message that names a missing file and not the
# missing mount.
MODELS_HOST="${MODELS_HOST:-}"
if [ -z "${MODELS_HOST}" ]; then
    for candidate in /mnt/host/d/sammonic-models /mnt/sammonic-models \
                     "${HOME}/sammonic-models"; do
        if [ -f "${candidate}/gguf/ours_g_q4km.gguf" ]; then
            MODELS_HOST="${candidate}"
            break
        fi
    done
fi

if [ -z "${MODELS_HOST}" ] || \
   [ ! -f "${MODELS_HOST}/gguf/ours_g_q4km.gguf" ]; then
    echo "FATAL: the generator GGUF was not found on the host." >&2
    echo "       Looked for gguf/ours_g_q4km.gguf under:" >&2
    echo "         /mnt/host/d/sammonic-models" >&2
    echo "         /mnt/sammonic-models" >&2
    echo "         \$HOME/sammonic-models" >&2
    echo "       The models must be on the HOST, because the cluster" >&2
    echo "       MOUNTS them rather than copying them." >&2
    echo "       Point MODELS_HOST at them:" >&2
    echo "         MODELS_HOST=/path/to/models bash docker/deploy.sh" >&2
    exit 78
fi
echo "the models are on the host at ${MODELS_HOST}"

# AND THE MOUNT MUST ACTUALLY BE IN THE NODE
# ------------------------------------------
# The host has the files and the node does NOT -- that is the whole
# failure mode of a hostPath deployment, and it is invisible from the
# host. kind CANNOT add a mount to a running cluster; the cluster has
# to be recreated. So this check says so, plainly, instead of leaving
# the operator to stare at a pod that cannot find its model.
NODE_MODELS="${MODELS_HOST}"
if ! docker exec "${CLUSTER}-control-plane" \
        test -f "${NODE_MODELS}/gguf/ours_g_q4km.gguf" 2>/dev/null; then
    echo "" >&2
    echo "FATAL: the models are on the host but NOT visible inside the node." >&2
    echo "       kind cannot add a mount to a running cluster, so the" >&2
    echo "       cluster has to be RECREATED:" >&2
    echo "" >&2
    echo "         ${KIND} delete cluster --name ${CLUSTER}" >&2
    echo "         ${KIND} create cluster --config ${REPO}/docker/kind-cluster.yaml" >&2
    echo "" >&2
    echo "       The mount is configured in docker/kind-cluster.yaml." >&2
    exit 78
fi
echo "the node can see them too"

# ---------------------------------------------------------------- 5. load
step "5. loading the images into the node"
# The node has its OWN image store. A locally built image is not in it
# until it is loaded, and a pod that references a missing image fails
# with ErrImagePull -- which looks like a registry problem, not a
# "this image was built on the host" problem.
${KIND} load docker-image sammonic:cpu --name "${CLUSTER}"
${KIND} load docker-image sammonic-web:local --name "${CLUSTER}"

# ---------------------------------------------------------------- 6. apply
step "6. applying"
${KUBECTL} apply -k "${REPO}/k8s/overlays/hostpath" --context "kind-${CLUSTER}"

step "waiting for the pods"
${KUBECTL} wait --for=condition=Ready pod -l app.kubernetes.io/name=sammonic \
    --timeout=300s --context "kind-${CLUSTER}" || true
${KUBECTL} get pods -o wide --context "kind-${CLUSTER}"

# ---------------------------------------------------------------- 7. check
step "7. checking"
sleep 3
echo "the API:"
curl -fsS http://127.0.0.1:8765/health && echo ""
echo "the API through the web proxy (the browser's path):"
curl -fsS http://127.0.0.1:8080/api/health && echo ""
echo "the UI:"
curl -fsS -o /dev/null -w "  http://localhost:8080/ -> %{http_code}\n" \
    http://127.0.0.1:8080/

echo ""
echo "===================================================="
echo " DEPLOYED"
echo "   the API : http://localhost:8765"
echo "   the UI  : http://localhost:8080"
echo ""
echo " a script (CPU inference -- expect it to take minutes):"
echo "   curl -s -X POST http://localhost:8765/script \\"
echo "     -H 'Content-Type: application/json' \\"
echo "     -d '{\"theme\": \"a lighthouse at dusk\", \"minutes\": 2}'"
echo ""
echo " the logs:"
echo "   kubectl logs -f -l app.kubernetes.io/component=api --context kind-${CLUSTER}"
echo "===================================================="
