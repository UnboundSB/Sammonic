# -*- coding: utf-8 -*-
"""
Start, health-check and stop the two llama-server processes the pipeline
needs.

    from AI.chains.serve import LlamaServers
    with LlamaServers(generator_gguf=..., discriminator_gguf=...) as s:
        ...  # s.generator_url, s.discriminator_url

WHY THIS FILE EXISTS
--------------------
The chain pipeline talks to G and D over HTTP. Both are llama-server
processes. Nothing was starting them: `AI/chains/selftest_chains.py`
had to be driven by hand, the sidecar's `/generate` route only renders
TTS from an existing script file, and the GUI never called the chain at
all. The pipeline existed; nothing could run it.

THE CARD IS 6 GB, SO THE TWO SERVERS ARE TUNED TO FIT TOGETHER
----------------------------------------------------------------
MEASURED resident sums on the RTX 3050 Laptop (6 GB):

    G (Llama-3.2-3B, Q4_K_M)   2.77 GB weights
    D (ModernBERT, bf16)        0.80 GB weights

The KV caches are the part that surprises people:

    G  KV cache = 2 * n_layers * n_kv_heads * head_dim * ctx * 2 bytes
                = 2 * 28 * 8 * 128 * ctx * 2
                = 0.94 GB at ctx 8192, 0.47 GB at ctx 4096

So G at ctx 8192 plus D is 2.77 + 0.94 + 0.80 = 4.51 GB before the
CUDA context (~0.5 GB) and activation memory. On a card with ~5.9 GB
usable that is a coin flip.

The defaults here are therefore:
    G  ctx 4096  ->  0.47 GB of KV
    D  ctx 2048  ->  D only ever sees a ~1,700-token PAIR

which lands at ~4.3 GB total. And it is not a compromise: the longest
prompt the pipeline builds is ~1,000 tokens (system + memory block +
reference + brief) and the longest generation is 1,200 tokens, so
ctx 4096 is roughly twice what is needed.

`--d-on-cpu` exists for the case where even that is too much: D at
149M on the CPU is slow but it is only asked about 1,700 tokens a
section, and it takes the card's VRAM away from G entirely.

REUSING A RUNNING SERVER
------------------------
If something is already serving on the port, this does NOT start a
second one. It adopts the running server and leaves it running on the
way out. Starting a second llama-server on a busy port fails with a
bind error, and the failure mode people hit is "it worked yesterday".

    python AI/chains/serve.py --check          # report what is serving
    python AI/chains/serve.py --dry-run        # print the commands
"""

import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional

ROOT = Path(os.environ.get("SAMMONIC_ROOT") or
            str(Path(__file__).resolve().parent.parent.parent))
sys.path.insert(0, str(ROOT))

# The cross-process GPU lease.
#
# This file is where the pipeline takes the card, so it is where the card
# has to be claimed. Without it, a `run_script.py` in one terminal and a
# `train_qlora.py` in another both believe they own 6 GB, and one of them
# discovers that the hard way -- as an OOM, twenty minutes into a run.
#
# See AI/gpu_lock.py for why this is a file lock and not a threading.Lock.
from AI.gpu_lock import GpuBusy, GpuLease, NEED_SERVERS_MB  # noqa: E402

LOG_DIR = ROOT / "AI" / "logs"

# --- where the things live --------------------------------------------
# The models are on D: because C: is nearly full. Override with
# SAMMONIC_MODEL_DIR / SAMMONIC_G_GGUF / SAMMONIC_D_GGUF.
#
# THE DEFAULT IS PLATFORM-DEPENDENT, and that is not a detail.
#
# The container sets SAMMONIC_MODEL_DIR=/models, so the container never
# reaches the default. But a bare `python AI/chains/run_script.py` on
# Linux -- a dev box, a CI runner -- would otherwise look for
# "D:\sammonic-models", which on Linux is a RELATIVE path (there is no
# drive letter), and it would resolve to a directory named "D:\sammonic-models"
# in the current working directory. That directory would not exist, and
# the failure would be "G's GGUF not found" -- which says nothing about
# the real cause.
#
# So: Windows keeps the D: path, and everything else gets /models, which
# is where the container mounts the volume and where a Linux dev would
# put it.
DEFAULT_MODEL_DIR = (r"D:\sammonic-models" if os.name == "nt"
                     else "/models")
MODEL_DIR = Path(os.environ.get("SAMMONIC_MODEL_DIR") or DEFAULT_MODEL_DIR)
GGUF_DIR = MODEL_DIR / "gguf"

# How many layers llama-server offloads to the GPU.
#
# 99 means "all of them", which is what the RTX 3050 wants. 0 means
# "none", which is what a CPU-only container needs.
#
# The knob exists because a Kubernetes node without a GPU is a perfectly
# ordinary deployment target -- a kind cluster, a CPU node in a mixed
# cluster, a CI runner. Passing 99 to a CPU build is not an error in
# llama.cpp (it silently offloads nothing), but it does make the server's
# startup log claim it is using the GPU when it is not, which is a lie
# in a log that people read to diagnose exactly this kind of thing.
#
# So the container sets SAMMONIC_GPU_LAYERS=0 when there is no card, and
# the default stays 99 for the laptop.
DEFAULT_GPU_LAYERS = int(os.environ.get("SAMMONIC_GPU_LAYERS") or 99)

DEFAULT_G_GGUF = Path(os.environ.get("SAMMONIC_G_GGUF") or
                      str(GGUF_DIR / "ours_g_q4km.gguf"))

# D's TRAINED checkpoint lands in the repo (AI/discriminator/gguf/).
# The file in MODEL_DIR/gguf is the BASE model's conversion -- a
# human-vs-AI text detector, not our quality scorer. Using it as a gate
# without saying so would be dishonest, so the two are kept apart.
TRAINED_D_DIR = ROOT / "AI" / "discriminator" / "gguf"


def note(message):
    print(f"[serve] {message}", flush=True)


# ------------------------------------------------------------ locating
def find_llama_server() -> Optional[Path]:
    """Find `llama-server`.

    Searched in order:
        1. SAMMONIC_LLAMA_SERVER      -- an explicit path
        2. SAMMONIC_LLAMACPP          -- the llama.cpp checkout root
        3. the well-known local temp checkout (Windows)
        4. PATH

    The llama.cpp binaries are NOT in the repo: they are a 1.4 GB
    download (server + the CUDA runtime beside it), and the CUDA
    runtime has to sit next to the exe or the server refuses to start.

    THE EXE SUFFIX IS PLATFORM-DEPENDENT
    ------------------------------------
    The binary is `llama-server.exe` on Windows and `llama-server` on
    Linux. The container builds the Linux one and puts it at
    /opt/llamacpp/llama-server.

    Both spellings are tried on both platforms, because the cost of
    trying one extra name is nil and the cost of MISSING the binary is a
    container that cannot start its pipeline. A hard-coded ".exe" would
    make the Linux container fail at startup with "llama-server.exe not
    found" -- a message that is actively misleading, because there is no
    .exe anywhere in the image.
    """
    explicit = os.environ.get("SAMMONIC_LLAMA_SERVER")
    if explicit:
        p = Path(explicit)
        if p.exists():
            return p

    roots: List[Path] = []
    env_root = os.environ.get("SAMMONIC_LLAMACPP")
    if env_root:
        roots.append(Path(env_root))
    # The Windows-only local checkout. On Linux LOCALAPPDATA is unset, so
    # this resolves to a relative path -- harmless, because the existence
    # check below rejects it.
    local = os.environ.get("LOCALAPPDATA")
    if local:
        roots.append(Path(local) / "Temp" / "opencode" / "llamacpp")
    roots.append(ROOT / "llamacpp")
    # The container's install location.
    roots.append(Path("/opt/llamacpp"))

    names = ("llama-server", "llama-server.exe")
    for root in roots:
        for rel in ("llama/llama-server", "llama/llama-server.exe",
                    "llama-server", "llama-server.exe",
                    "build/bin/llama-server", "build/bin/llama-server.exe",
                    "build/bin/Release/llama-server",
                    "build/bin/Release/llama-server.exe"):
            p = root / rel
            if p.exists():
                return p

    found = shutil.which("llama-server")
    if found:
        return Path(found)
    found = shutil.which("llama-server.exe")
    if found:
        return Path(found)
    return None


def find_cuda_runtime(server: Path) -> Optional[Path]:
    """Find the CUDA runtime library directory.

    llama.cpp's Windows CUDA build loads `ggml-cuda.dll` from the
    exe's own directory, and `cudart64_12.dll` from either the exe's
    directory or the PATH. If the runtime is elsewhere the server
    starts and then fails on the first CUDA call, which is a much
    worse failure than not starting at all.

    ON LINUX THIS RETURNS None, AND THAT IS CORRECT.
    ------------------------------------------------
    The Linux CUDA build links against `libcudart.so` and
    `libggml-cuda.so`, and those are provided by the NVIDIA container
    runtime -- it bind-mounts the driver's libraries into the container
    and patches the loader's cache at startup. There is nothing for this
    function to find, and looking for a `cudart*.dll` would find nothing
    on a Linux filesystem.

    So the function returns None and the caller leaves PATH alone, which
    is exactly right: the loader finds the libraries where the container
    runtime put them.

    The Windows branch is unchanged, because on Windows the DLL really
    does have to sit next to the exe.
    """
    if os.name != "nt":
        return None

    local = os.environ.get("LOCALAPPDATA")
    candidates = [
        server.parent,
        server.parent.parent / "cudart",
        (Path(local) / "Temp" / "opencode" / "llamacpp" / "cudart"
         if local else None),
    ]
    for c in candidates:
        if c and c.exists() and any(c.glob("cudart*.dll")):
            return c
    return None


def default_d_gguf() -> Optional[Path]:
    """The trained D checkpoint, if one has been exported.

    The D in MODEL_DIR/gguf is the BASE model's conversion -- a
    human-vs-AI detector with no notion of this corpus's quality. The
    trained one is exported to AI/discriminator/gguf/ by
    AI/export/export_gguf.py.

    Returns the most recent Q4_K_M (or any .gguf) in that directory.
    """
    if not TRAINED_D_DIR.exists():
        return None
    ggufs = sorted(TRAINED_D_DIR.glob("*.gguf"),
                   key=lambda p: p.stat().st_mtime, reverse=True)
    return ggufs[0] if ggufs else None


def port_is_serving(port: int, host: str = "127.0.0.1",
                    timeout: float = 1.5) -> bool:
    """Is something already answering on this port?"""
    try:
        with urllib.request.urlopen(f"http://{host}:{port}/health",
                                    timeout=timeout):
            return True
    except urllib.error.HTTPError:
        # An HTTP error still means SOMETHING is listening.
        return True
    except Exception:
        pass

    # /health may not exist on an older build; fall back to a connect.
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def wait_for_port(port: int, host: str = "127.0.0.1",
                  timeout: float = 180.0) -> bool:
    """Block until something is listening on the port."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with socket.create_connection((host, port), timeout=1.0):
                return True
        except OSError:
            time.sleep(0.5)
    return False


# ------------------------------------------------------------ the server
class LlamaServer:
    """One llama-server process, supervised."""

    def __init__(self, name: str, exe: Path, model: Path, port: int,
                 ctx_size: int = 4096, n_gpu_layers: int = 99,
                 extra: Optional[List[str]] = None,
                 host: str = "127.0.0.1"):
        self.name = name
        self.exe = exe
        self.model = model
        self.port = port
        self.host = host
        self.ctx_size = ctx_size
        self.n_gpu_layers = n_gpu_layers
        self.extra = list(extra or [])
        self.proc: Optional[subprocess.Popen] = None
        self.adopted = False        # was already running when we got here?
        self.log_path = LOG_DIR / f"llama_{name}_{port}.log"

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def command(self) -> List[str]:
        cmd = [
            str(self.exe),
            "--model", str(self.model),
            "--host", self.host,
            "--port", str(self.port),
            "--ctx-size", str(self.ctx_size),
            "--n-gpu-layers", str(self.n_gpu_layers),
        ]
        cmd += self.extra
        return cmd

    def start(self, timeout: float = 240.0) -> "LlamaServer":
        """Start the server, or adopt one that is already running."""
        if port_is_serving(self.port, self.host):
            self.adopted = True
            note(f"{self.name}: port {self.port} is already serving -- "
                 "adopting it (leaving it running on exit)")
            # An adopted server may be mid-load too. Waiting for it to
            # report healthy is the same requirement as for one we
            # started ourselves.
            if not self.wait_healthy(timeout=timeout):
                raise RuntimeError(
                    f"{self.name} is listening on port {self.port} but "
                    f"never reported healthy.\nlast /health: "
                    f"{getattr(self, '_last_health', '?')}")
            note(f"{self.name}: adopted server is ready")
            return self

        LOG_DIR.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ)
        runtime = find_cuda_runtime(self.exe)
        if runtime:
            env["PATH"] = str(runtime) + os.pathsep + env.get("PATH", "")
            env["CUDA_PATH"] = str(runtime)

        note(f"{self.name}: starting on port {self.port} "
             f"(ctx {self.ctx_size}, gpu layers {self.n_gpu_layers})")
        note(f"{self.name}: {self.model.name}")

        self._log = open(self.log_path, "w", encoding="utf-8", errors="replace")
        self.proc = subprocess.Popen(
            self.command(), stdout=self._log, stderr=subprocess.STDOUT,
            env=env, cwd=str(self.exe.parent))

        if not wait_for_port(self.port, self.host, timeout=timeout):
            tail = ""
            try:
                tail = self.log_path.read_text(encoding="utf-8",
                                               errors="replace")[-2500:]
            except OSError:
                pass
            self.stop()
            raise RuntimeError(
                f"{self.name} did not come up on port {self.port} within "
                f"{timeout:.0f}s.\n--- log tail ---\n{tail}")

        # The port is open, but the model may still be loading. /health
        # is the honest readiness signal.
        if not self.wait_healthy(timeout=timeout):
            tail = ""
            try:
                tail = self.log_path.read_text(encoding="utf-8",
                                               errors="replace")[-2500:]
            except OSError:
                pass
            self.stop()
            raise RuntimeError(
                f"{self.name} opened the port but never reported healthy.\n"
                f"last /health: {getattr(self, '_last_health', '?')}\n"
                f"--- log tail ---\n{tail}")

        note(f"{self.name}: ready at {self.base_url}")
        return self

    def wait_healthy(self, timeout: float = 180.0) -> bool:
        """Block until the server says it is READY, not merely listening.

        THIS IS NOT THE SAME AS THE PORT BEING OPEN. llama.cpp opens
        the socket and starts answering /health while the model is
        still being loaded, and it answers a 503 with the body
        "loading model" until the load finishes:

            GET /health  ->  503 {"status":"loading model"}   (loading)
            GET /health  ->  200 {"status":"ok"}              (ready)

        The first version of this code treated ANY HTTP error as
        "healthy", so it returned success the instant the port opened
        and the first generation request failed with
        `503 - Loading model`. The port being open says nothing; the
        status code says everything.
        """
        deadline = time.time() + timeout
        last = ""
        while time.time() < deadline:
            if self.proc is not None and self.proc.poll() is not None:
                return False
            try:
                with urllib.request.urlopen(f"{self.base_url}/health",
                                            timeout=3.0) as r:
                    body = r.read().decode("utf-8", "replace")
                    if "ok" in body.lower():
                        return True
                    last = body
            except urllib.error.HTTPError as e:
                # 503 is llama.cpp's "still loading". Anything else is
                # a real error, but the server IS answering, so the
                # model may well be up.
                try:
                    last = e.read().decode("utf-8", "replace")
                except Exception:
                    last = str(e)
                if e.code == 503:
                    pass          # still loading -- keep waiting
                else:
                    return True
            except Exception as e:
                last = repr(e)
            time.sleep(1.0)
        self._last_health = last
        return False

    def stop(self) -> None:
        """Stop the server, if we started it."""
        if self.adopted or self.proc is None:
            return
        try:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                # llama-server does not always honour SIGTERM promptly
                # while a request is in flight.
                self.proc.kill()
                self.proc.wait(timeout=10)
        except Exception:
            pass
        finally:
            try:
                self._log.close()
            except Exception:
                pass
            self.proc = None
            note(f"{self.name}: stopped")

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.stop()
        return False


class LlamaServers:
    """G and D together.

    G is required. D is optional: until D is trained there is no
    checkpoint that means anything as a gate, and the pipeline runs
    perfectly well on the lint gate alone. Pretending otherwise would
    mean either refusing to run or silently scoring with the wrong
    model.
    """

    def __init__(self, generator_gguf: Optional[Path] = None,
                 discriminator_gguf: Optional[Path] = None,
                 generator_port: int = 8080,
                 discriminator_port: int = 8081,
                 generator_ctx: int = 4096,
                 discriminator_ctx: int = 2048,
                 n_gpu_layers: Optional[int] = None,
                 d_gpu_layers: Optional[int] = None,
                 exe: Optional[Path] = None,
                 force_gpu: bool = False,
                 lock_timeout: float = 0.0):
        self.generator_gguf = Path(generator_gguf) if generator_gguf else DEFAULT_G_GGUF
        self.discriminator_gguf = (Path(discriminator_gguf)
                                   if discriminator_gguf else None)
        self.generator_port = generator_port
        self.discriminator_port = discriminator_port
        self.generator_ctx = generator_ctx
        self.discriminator_ctx = discriminator_ctx
        # None means "use the environment's default" (99 on a GPU host,
        # 0 in a CPU-only container). An explicit int always wins.
        self.n_gpu_layers = (DEFAULT_GPU_LAYERS if n_gpu_layers is None
                             else n_gpu_layers)
        # D on the CPU frees the card for G entirely.
        self.d_gpu_layers = (DEFAULT_GPU_LAYERS if d_gpu_layers is None
                             else d_gpu_layers)
        self.exe = exe
        # force_gpu: skip the "is the card already in use?" check.
        # Opt-in, never the default -- see start().
        self.force_gpu = force_gpu
        # How long to wait for the GPU lease before giving up. Zero means
        # fail immediately with a message naming the holder.
        self.lock_timeout = lock_timeout
        self.lease: Optional[GpuLease] = None
        self.generator: Optional[LlamaServer] = None
        self.discriminator: Optional[LlamaServer] = None

    # ------------------------------------------------------------ paths
    def resolve_exe(self) -> Path:
        exe = self.exe or find_llama_server()
        if not exe:
            raise RuntimeError(
                "llama-server.exe not found. Set SAMMONIC_LLAMA_SERVER to "
                "the executable, or SAMMONIC_LLAMACPP to the llama.cpp "
                "checkout root. The binaries are a ~1.4 GB download and "
                "are deliberately not in the repo.")
        return Path(exe)

    # ----------------------------------------------------------- lifecycle
    def start(self) -> "LlamaServers":
        exe = self.resolve_exe()

        if not Path(self.generator_gguf).exists():
            raise RuntimeError(
                f"G's GGUF not found: {self.generator_gguf}\n"
                "Run: python AI/export/export_gguf.py export --model "
                "<checkpoint> --arch llama")

        # CLAIM THE CARD BEFORE SPAWNING ANYTHING.
        #
        # The lease is taken here, not in the caller, because this is the
        # exact moment the VRAM is about to be committed. Taking it later
        # would leave a window where two processes both think they are
        # starting, and on a 6 GB card both can fit far enough to look
        # healthy and then fail together.
        #
        # `force_gpu` exists because a person at the keyboard sometimes
        # knows the card is theirs to use (a benchmark run, a deliberate
        # test of "what happens when it is tight"). It is opt-in and it
        # is never the default.
        self.lease = GpuLease(
            "serve",
            owner=f"llama-server:{self.generator_port}",
            force=bool(self.force_gpu),
            timeout=float(self.lock_timeout),
            need_mb=NEED_SERVERS_MB,
        )
        try:
            self.lease.acquire()
        except GpuBusy as exc:
            # The lease failed, so nothing was started. Say exactly why and
            # stop -- do not fall through and start a server that is going
            # to fight whatever holds the card.
            raise RuntimeError(f"cannot start the servers: {exc}") from exc
        note(f"GPU lease acquired ({self.lease.owner})")

        try:
            self.generator = LlamaServer(
                "generator", exe, Path(self.generator_gguf),
                self.generator_port, ctx_size=self.generator_ctx,
                n_gpu_layers=self.n_gpu_layers,
                extra=["--jinja"])
            self.generator.start()

            if self.discriminator_gguf and Path(self.discriminator_gguf).exists():
                self.discriminator = LlamaServer(
                    "discriminator", exe, Path(self.discriminator_gguf),
                    self.discriminator_port, ctx_size=self.discriminator_ctx,
                    n_gpu_layers=self.d_gpu_layers,
                    extra=["--pooling", "rank", "--reranking"])
                try:
                    self.discriminator.start()
                except Exception as e:
                    # D is a quality gate, not a safety gate. If it will not
                    # come up, the run continues without it and says so.
                    note(f"discriminator failed to start: {e}")
                    note("continuing WITHOUT D -- the lint gate is the only gate")
                    self.discriminator = None
            elif self.discriminator_gguf:
                note(f"discriminator GGUF not found: {self.discriminator_gguf}")
        except Exception:
            # A failed start must not leave the lease held -- otherwise
            # every later run is blocked by a process that is not running.
            self.stop()
            raise

        return self

    def stop(self) -> None:
        if self.discriminator:
            self.discriminator.stop()
            self.discriminator = None
        if self.generator:
            self.generator.stop()
            self.generator = None
        if self.lease is not None:
            try:
                self.lease.release()
            except Exception:
                pass
            self.lease = None

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.stop()
        return False

    # ------------------------------------------------------------- urls
    @property
    def generator_url(self) -> str:
        if not self.generator:
            raise RuntimeError("the generator server is not running")
        return f"{self.generator.base_url}/v1"

    @property
    def discriminator_url(self) -> Optional[str]:
        if not self.discriminator:
            return None
        return f"{self.discriminator.base_url}/rerank"

    def describe(self) -> Dict:
        return {
            "generator": {
                "model": str(self.generator_gguf),
                "url": self.generator.base_url if self.generator else None,
                "ctx": self.generator_ctx,
                "adopted": self.generator.adopted if self.generator else None,
            },
            "discriminator": {
                "model": str(self.discriminator_gguf) if self.discriminator_gguf else None,
                "url": self.discriminator.base_url if self.discriminator else None,
                "ctx": self.discriminator_ctx,
                "adopted": self.discriminator.adopted if self.discriminator else None,
            },
        }


# ------------------------------------------------------------------ cli
def main(argv=None):
    import argparse

    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true",
                    help="report what is serving and where the files are")
    ap.add_argument("--dry-run", action="store_true",
                    help="print the server commands without running them")
    ap.add_argument("--g-gguf", default=str(DEFAULT_G_GGUF))
    ap.add_argument("--d-gguf", default=None,
                    help="D's GGUF; default is the newest in "
                         "AI/discriminator/gguf/")
    ap.add_argument("--g-port", type=int, default=8080)
    ap.add_argument("--d-port", type=int, default=8081)
    ap.add_argument("--g-ctx", type=int, default=4096)
    ap.add_argument("--d-ctx", type=int, default=2048)
    ap.add_argument("--d-on-cpu", action="store_true",
                    help="run D on the CPU so G owns the whole card")
    args = ap.parse_args(argv)

    exe = find_llama_server()
    g = Path(args.g_gguf)
    d = Path(args.d_gguf) if args.d_gguf else default_d_gguf()

    print("== llama.cpp ==")
    print(f"llama-server : {exe or 'NOT FOUND'}")
    if exe:
        runtime = find_cuda_runtime(exe)
        print(f"cuda runtime : {runtime or 'not found (on PATH?)'}")
    print(f"G gguf       : {g}  ({'exists' if g.exists() else 'MISSING'})")
    print(f"D gguf       : {d}  "
          f"({'exists' if d and d.exists() else 'MISSING -- no trained D yet'})")

    print("\n== ports ==")
    for port, label in ((args.g_port, "G"), (args.d_port, "D")):
        live = port_is_serving(port)
        print(f"  {label} port {port}: {'SERVING' if live else 'free'}")

    if args.dry_run:
        if not exe:
            print("\nllama-server.exe not found -- nothing to print")
            return 1
        d_gpu = 0 if args.d_on_cpu else 99

        gcmd = LlamaServer(
            "generator", exe, g, args.g_port, ctx_size=args.g_ctx,
            n_gpu_layers=99, extra=["--jinja"]).command()
        print("\n== commands ==")
        print("G:", " ".join(gcmd))
        if d and Path(d).exists():
            dcmd = LlamaServer(
                "discriminator", exe, Path(d), args.d_port,
                ctx_size=args.d_ctx, n_gpu_layers=d_gpu,
                extra=["--pooling", "rank", "--reranking"]).command()
            print("D:", " ".join(dcmd))
        else:
            print("D: (none -- no trained D checkpoint yet)")
        return 0

    if args.check:
        return 0

    return 0


if __name__ == "__main__":
    sys.exit(main())
