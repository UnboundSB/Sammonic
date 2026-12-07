# =============================================================================
# Sammonic -- containerized and deployed
# =============================================================================
#
# WHAT IS HERE
# ------------
#
#   Dockerfile               the API + pipeline image
#   docker/Dockerfile.web    the frontend image
#   docker/Dockerfile.models the models carrier image
#   docker/entrypoint.sh     the runtime checks and the mode dispatch
#   docker/nginx.conf        the static server + the /api proxy
#   docker-compose.yml       local GPU run
#   docker/kind-cluster.yaml the local cluster
#   docker/deploy.sh         the one-command deployment
#   docker/verify.sh         the containerization test suite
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
# three containers each holding a CUDA context (~500 MB each) plus their
# models, and Kubernetes does not know that G and TTS cannot be resident
# at the same time. The failure is an OOM in whichever container lost the
# race, and the OOM message names the container, not the cause.
#
# The pod boundary is where the SEQUENCING lives. Keeping it here means
# the sequencing the code already implements is the sequencing that runs.
#
# WHAT IS IN THE IMAGE
# --------------------
#   - Python 3.11 + the full stack (torch, transformers, peft,
#     chatterbox-tts, langchain)
#   - llama.cpp's llama-server and llama-quantize, BUILT FROM SOURCE,
#     at a PINNED commit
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
# THE TWO IMAGE FLAVOURS
# =============================================================================
#
# The deployment target decides, so the image has two flavours:
#
#   GPU (the default)   the card exists. CUDA llama.cpp, CUDA torch.
#                       This is what goes on a real cluster.
#
#   CPU                 no card. Plain llama.cpp, CPU torch, ~50x slower
#                       but entirely functional. This is what goes on a
#                       kind cluster, a CPU node in a mixed cluster, or a
#                       CI runner.
#
#   # the GPU image -- what production uses
#   docker build -f Dockerfile \
#       --build-arg LLAMA_CUDA=ON \
#       --build-arg BUILDER_BASE=nvidia/cuda:12.4.1-devel-ubuntu22.04 \
#       --build-arg RUNTIME_BASE=nvidia/cuda:12.4.1-runtime-ubuntu22.04 \
#       --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cu124 \
#       --build-arg TORCH_VERSION=2.6.0+cu124 \
#       -t sammonic:gpu .
#
#   # the CPU image -- what the laptop cluster uses
#   docker build -f Dockerfile \
#       --build-arg LLAMA_CUDA=OFF \
#       --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cpu \
#       --build-arg TORCH_VERSION=2.6.0+cpu \
#       -t sammonic:cpu .
#
# The two flavours share every line of the app layer, so they cannot
# drift apart in behaviour -- only in the accelerator.
#
# =============================================================================
# DEPLOYING IT -- THE LAPTOP CLUSTER
# =============================================================================
#
# ONE COMMAND
# -----------
#
#   bash docker/deploy.sh
#
# It creates the cluster, builds the images, loads them into the node,
# applies the manifests and checks the result.
#
# It needs THREE things on PATH: docker, kind and kubectl. It is a POSIX
# shell script (Git Bash, WSL, or a Linux box), because the whole point is
# to drive the Docker daemon, the cluster and the manifests from one place.
#
# It is NOT meant to run inside the `docker:cli` image -- that image has
# docker but neither kind nor kubectl.
#
# On this Windows host kind lives in:
#
#   C:\Users\UnboundSB\AppData\Local\Temp\opencode\kind\kind.exe
#
# so from Git Bash:
#
#   KIND=/c/Users/UnboundSB/AppData/Local/Temp/opencode/kind/kind.exe \
#     bash docker/deploy.sh
#
# The script DETECTS where the models are (the Windows Docker Desktop
# translation /mnt/host/d/sammonic-models, the Linux /mnt/sammonic-models,
# or $HOME/sammonic-models) and can be told with MODELS_HOST=...
#
# It also checks that the models are visible INSIDE the node, not just on
# the host, and says plainly that kind cannot add a mount to a running
# cluster -- the cluster has to be recreated. That is the one failure a
# hostPath deployment has, and it is invisible from the host.
#
# THE STEPS, AND WHY EACH ONE IS THERE
# -------------------------------------
#
# 1. THE CLUSTER
#
#    kind create cluster --config docker/kind-cluster.yaml
#
#    A REAL single-node Kubernetes cluster: the same API server, the
#    same scheduler, the same volume machinery and the same device-plugin
#    semantics a production cluster has. The manifests applied here are
#    the manifests that go to production, through the overlays.
#
#    The config mounts the models from the host:
#
#        extraMounts:
#          - hostPath: /mnt/host/d/sammonic-models
#            containerPath: /mnt/host/d/sammonic-models
#
#    /mnt/host/d/... is Docker Desktop's translation of D:\... on this
#    Windows host. On Linux it is just /mnt/sammonic-models.
#
#    WHY THE MOUNT AND NOT A COPY: the models are 6.4 GB. Copying them
#    into the node's image store AND into a volume would need 13 GB of
#    disk the laptop does not have. The mount uses the files that are
#    already there.
#
#    It also maps two ports to the host, so a browser and a curl work
#    without a kubectl port-forward:
#
#        8765 -> the API        8080 -> the web UI
#
# 2. THE IMAGES
#
#    See "THE TWO IMAGE FLAVOURS" above. The first build compiles
#    llama.cpp, which is the expensive part (~8 minutes). After that it
#    is cached.
#
# 3. LOADING THEM INTO THE NODE
#
#    kind load docker-image sammonic:cpu --name sammonic
#
#    The node has its OWN image store. A locally built image is not in
#    it until it is loaded, and a pod that references a missing image
#    fails with ErrImagePull -- which reads like a registry problem
#    rather than "this image was built on the host".
#
# 4. THE MANIFESTS
#
#    kubectl apply -k k8s/overlays/hostpath
#
#    The overlays are:
#
#      k8s/overlays/hostpath/  a single-node cluster, models already on
#                              the host disk. THE LAPTOP ROUTE.
#      k8s/overlays/local/      a cluster with no card and no host
#                              paths: the models arrive in an init
#                              container that carries them in an image.
#                              For CI, and for a self-contained
#                              deployment.
#      k8s/overlays/gpu/        a real cluster with an NVIDIA GPU. This
#                              is the production shape: it requests
#                              nvidia.com/gpu: 1, which is EXCLUSIVE.
#
#    The BASE (k8s/base/) is the shape they share. It deliberately does
#    NOT request a GPU and does NOT set a node selector: whether there is
#    a card is a property of the cluster, not of the application.
#
# 5. CHECKING
#
#    curl http://localhost:8765/health
#    curl http://localhost:8080/api/health
#
#    The second one is the browser's path: the frontend talks to
#    /api, and nginx proxies it to the sidecar. That is why the
#    frontend's API origin is the RELATIVE path /api -- a static
#    bundle cannot read an environment variable at runtime, and baking
#    in `http://sammonic:8765` would be a name only the cluster network
#    can resolve. The browser is outside it.
#
# 6. RUNNING A SCRIPT
#
#    curl -s -X POST http://localhost:8765/script \
#      -H 'Content-Type: application/json' \
#      -d '{"theme": "a lighthouse at dusk", "minutes": 2}'
#
#    It returns a job id immediately. Watch it:
#
#    curl -s http://localhost:8765/status/<job-id>
#
#    On the CPU flavour this takes MINUTES, not seconds. A 2-minute
#    script is a few hundred tokens, and the CPU does maybe 5-15 tok/s
#    on a 3B model at 4 bits. The GPU flavour is ~50x faster.
#
# =============================================================================
# DEPLOYING IT -- A REAL CLUSTER
# =============================================================================
#
#   1. the models volume
#        kubectl apply -f k8s/base/pvc.yaml
#        # then populate it out of band:
#        kubectl cp <models-dir>/. <ns>/<pod>:/models/ -c <container>
#
#   2. the API and the frontend
#        kubectl apply -k k8s/overlays/gpu
#        kubectl apply -k k8s/base    # the frontend and the PVCs
#
#   3. the training jobs (ONE AT A TIME -- they want the same GPU)
#        kubectl apply -f k8s/jobs/training-job.yaml
#        kubectl logs -f job/sammonic-train-d
#
# THE GPU IS EXCLUSIVE
# --------------------
# `nvidia.com/gpu: 1` means a second pod asking for a GPU waits for the
# first. So while a training Job runs, the API pod cannot serve /script
# or /generate. That is CORRECT -- sharing a 6 GB card between a
# training run and a render produces an OOM at hour two -- but it is
# worth being explicit about the consequence.
#
# The alternative, time-slicing the card, makes the training run's speed
# unpredictable and lets a render push it over the edge. On a laptop the
# workflow is: finish what you are doing, then run the job, then wait.
#
# =============================================================================
# THE COMPOSE ROUTE (a local GPU run, no cluster)
# =============================================================================
#
#   docker compose build
#   docker compose up -d
#
# The API is on http://localhost:8765 and the web UI on
# http://localhost:8080.
#
# THE MODELS VOLUME HAS TO BE POPULATED
# --------------------------------------
# A named volume starts EMPTY. On first run:
#
#   docker run --rm \
#     -v sammonic-models:/models \
#     -v D:\sammonic-models:/src:ro \
#     alpine sh -c "cp -rn /src/. /models/ && mkdir -p /models/hf-cache"
#
# The entrypoint refuses to start with an empty models volume, and says
# exactly which files it wanted.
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
#    not found" -- a message that is actively misleading, because there is no
#    .exe anywhere in the image. Both spellings are now tried on both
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
# AND THE BUGS A LINUX BUILD FOUND
# --------------------------------
#
# Five more that only a Linux build (or a real cluster) could find:
#
# 1. THE GPU LEASE DEADLOCKED ITS OWN CHILDREN
#    The sidecar takes the lease and then spawns the process that
#    actually touches the GPU. The child took the lease AGAIN, and an OS
#    file lock is held per open-file-description -- so the child's
#    attempt blocked against its own parent's lock, forever.
#
#    The symptom was a job at 0% CPU with /proc/<pid>/wchan reading
#    `locks_lock_inode_wait`, and nothing anywhere saying "lock". It
#    reads like a hang in the pipeline, and the pipeline is the last
#    place anybody looks.
#
#    It shipped because the /script happy path had never been driven --
#    only its 400-validation cases had been tested, and those return
#    before the GPU work starts.
#
#    The fix: the parent sets SAMMONIC_GPU_LEASE_HELD=1 for the child,
#    and the child runs the free-memory preflight but does not re-lock.
#    It is an environment variable rather than an inherited file
#    descriptor because msvcrt's byte-range locks are PER-PROCESS on
#    Windows: a child does not inherit them, so descriptor inheritance
#    would work on Linux and deadlock on Windows.
#
#    There is now a regression test for it in AI/chains/selftest_chains.py
#    (234 checks, 0 failing).
#
# 2. requirements.txt WAS UNSATISFIABLE
#    It demanded transformers>=5.6 while the host ran 5.2.0, and
#    chatterbox-tts 0.1.7 pins transformers to exactly 5.2.0. The two
#    cannot both be satisfied, and pip had been quietly ignoring it
#    because the host was never reinstalled. Now pinned to the version
#    the repo was measured against.
#
# 3. THE C++ CORE COULD NOT LINK ON LINUX
#    app/cpp/CMakeLists.txt applied MinGW's -static to a shared library
#    on ELF, which cannot link, and never passed -fPIC. The container is
#    the first thing that ever compiled it on Linux.
#
# 4. THE DOCKERFILE'S PYTHON WAS NOT INSTALLABLE
#    `apt-get install python3.11` would have failed: jammy/universe only
#    carries 3.11.0~rc1, so deadsnakes is used -- and deadsnakes' python
#    has no pip, so the application lives in a venv.
#
# 5. THE WEB IMAGE BAKED IN A VARIABLE NOTHING READS
#    It used VITE_API_ORIGIN; app/web/src/api.ts reads
#    VITE_SAMMONIC_API. The frontend would have fallen back to its
#    hard-coded default and talked to 127.0.0.1:8765 -- the API on the
#    developer's machine, and nothing at all in a cluster.
#
# 6. LLAMA-SERVER COULD NOT LOAD ITS OWN LIBRARIES
#    The pod started, the API answered /health, and then every pipeline
#    job died at the first model call with:
#
#      llama-server: error while loading shared libraries:
#      libllama-common.so.1: cannot open shared object file
#
#    TWO bugs, and the first hid the second.
#
#    The first was the copy: the builder used `cp build/bin/*.so`, which
#    matches `libllama-common.so` and NOT the versioned symlink
#    `libllama-common.so.1` beside it. CMake gives the library a SONAME
#    of `libllama-common.so.1`, so that is the name the binary asks the
#    loader for -- and the name the image did not have. The copy is now
#    `cp -a build/bin/*.so*`, so the symlinks come along.
#
#    The second was the search path: even with every file present,
#    `ldd` said `libllama-server-impl.so => not found`, because
#    /opt/llamacpp is not one of the loader's default directories and
#    the binary carries no RPATH. A bare `ldconfig` does not help --
#    it only indexes directories listed in ld.so.conf. The directory is
#    now added to /etc/ld.so.conf.d/ and the cache is rebuilt.
#
#    It is NOT `ENV LD_LIBRARY_PATH`, because the NVIDIA container
#    runtime sets that variable when it starts a GPU container, to point
#    at the injected driver libraries. An ENV in the Dockerfile would
#    overwrite it and the CUDA driver would stop being found -- a bug
#    that only appears on a real GPU node, which is the worst place to
#    find one.
#
#    And the class of bug is now IMPOSSIBLE TO SHIP: the runtime stage
#    runs `ldd` on both binaries and FAILS THE BUILD if anything says
#    "not found". A broken image cannot reach a cluster.
#
# =============================================================================
# VERIFIED, NOT ASSUMED
# =============================================================================
#
#   - the Dockerfile passes `docker build --check` with no warnings, and
#     both CUDA base images resolve
#   - sammonic:cpu builds, end to end, including the C++ core
#   - all 29 rendered Kubernetes resources pass `kubeconform -strict`
#     against the 1.29 API schema. This caught three REAL errors:
#     terminationGracePeriodSeconds was under the container instead of
#     the pod, which is a schema violation.
#   - a REAL kind cluster runs it: three pods Running and Ready, the API
#     answering on http://localhost:8765, the web UI on
#     http://localhost:8080, and the API answering through nginx's /api
#     proxy -- which is the browser's path
#   - the sidecar runs under real Linux: /health 200, /lint 200 on a
#     clean script, /script a clean 400 on a negative duration
#   - the platform-aware paths resolve correctly under Linux
#   - 234 offline chain checks, 0 failing
#
# =============================================================================
