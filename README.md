# Sammonic

Local-first toolkit for building long-form hypnosis sessions with neural TTS —
script format enforcement, dataset contraction, QLoRA training config, and a
C++ piece-table editing core.

**No story content lives in this repo.** Scripts, audio, logs, checkpoints,
`node_modules` and build output are git-ignored by design; this repository
holds only tooling.

## Components

### 1. Chatterbox TTS pipeline (`generate.py`)
Paragraph-chunked generation for Chatterbox-Turbo, LUFS-matched seams, silence
trimming, peak guard, and MP3 export via ffmpeg. Reads `script.txt` + a
reference WAV clip; writes `output.wav` / `output.mp3`. Emits
`@@PROGRESS` / `@@RESULT` heartbeat lines so progress is machine-readable.

### 2. Format linter (`AI/datapipeline/build_dataset.py`)
Enforces the TTS-safe format contract on every script:
- 200–500 char paragraphs (1,000 hard max)
- only the nine paralinguistic tags: `[laugh] [chuckle] [sigh] [gasp] [cough] [clear throat] [sniff] [groan] [shush]`
- ellipses for pauses (never brackets), no SSML, no emojis, no stage directions
- violators quarantined to `dataset/rejected/` with reasons
- no self-introduction: a script must never say "I am Sammonic"

`SYSTEM_PROMPT` in this file is the single source of the format contract — the
dataset builder, the sidecar's `/lint`, and the inference harness all import it
rather than keeping copies that could drift. It opens with `You are Sammonic`,
which puts the model's name in context at train and serve time; the name is
also *trained* into the weights by the identity rows in
`AI/datapipeline/identity.py`. See `AI/MODELS.md` for the full reasoning.

### 3. Dataset builder (`AI/datapipeline/build_dataset.py`)
`dataset/raw/*.txt` → SFT JSONL (`train.jsonl`, `val.jsonl`) with long scripts
split into continuation samples. Schema + sourcing plan in `dataset/SCHEMA.md`.
Paths resolve from `SAMMONIC_ROOT` or the project root, so it runs from
anywhere.

### 4. Session builder GUI (`hypno_maker.py`)
Tkinter front-end: reference-audio manager with duration validation, script
editor, one-click lint, threaded generation with per-chunk progress. It also
**writes scripts now**: a "WRITE SCRIPT" panel takes your own words, sends them
to the sidecar's intake phase, and follows the job to the finished script.
This is the interim UI; the Lit frontend below is the real one.

### 4b. Intake phase (`AI/chains/intake.py`)
Turns freeform context into a structured brief and an outline:

```
your words -> brief (scene, opening image, closing image, tone, prohibitions)
           -> outline (one instruction per section)
           -> the section briefs the pipeline writes from
```

Two layers. The deterministic one parses the context by rule — the duration
("about twenty minutes"), the prohibitions ("no counting"), the tone, the
scene — and never fails. The model layer is one call to G that finds the
images in what you wrote. **The model layer is never a dependency:** if it
fails, the run continues with the deterministic brief.

The outline replaces the *words* in the section briefs and nothing else. The
number of sections, their character budgets and their paragraph counts still
come from the duration alone — that calibration is measured and heavily
tested, and there is a test that says the outline changes it by nothing.

### 5. Piece-table editing core (`app/cpp/`)
Append-only-buffer piece table in C++ with a C ABI, for O(log n) edits on
multi-megabyte scripts with undo/redo. Two test binaries cover the engine
(233 checks) and the ABI (46 checks, including null handles and 64 concurrent
handles). Built with CMake:

```
cmake -S app/cpp -B app/cpp/build && cmake --build app/cpp/build
```

MinGW builds statically link their runtimes, because a dynamically-linked DLL
carries hidden dependencies on the MSYS2 runtimes and fails to load on a
machine without them.

### 6. Sidecar service (`AI/sidecar_server.py`)
A stdlib-only HTTP server that fronts every heavy operation. Long jobs run as
child processes so torch is never loaded by the server and a crashed job cannot
take it down. The GPU is serialized: `train` and `generate` both need it, and a
request arriving while one runs gets `409` naming the job holding it rather than
sitting in a queue the caller cannot see.

| Route | Purpose |
|---|---|
| `POST /lint` | format gate (in-process, pure stdlib) |
| `POST /dataset/build` | rebuild the SFT JSONL |
| `POST /train` | start a QLoRA run |
| `POST /script` | write a script: context → intake → outline → G → lint → memory |
| `POST /script/read` | read a script file so the editor can open it |
| `POST /generate` | render a session to MP3 |
| `POST /edit/open` … `/edit/close` | editing against the C++ core |
| `GET /status/:id`, `POST /job/:id/cancel`, `GET /jobs` | job control |

The editing core is reachable from Python through stdlib `ctypes`
(`AI/piecetable_client.py`), so the UI needs no bridge process and no Node
addon. **All offsets are byte offsets**, and the header's "chars" wording is
misleading — the engine is byte-correct, as its UTF-8 tests prove.

### 7. Frontend (`app/web/`)
Lit 3 + Vite, six panels (script editor bound to the piece table, script
writer, lint, dataset, train, generate). One origin: it talks only to the
sidecar.

```
cd app/web && npm install && npm run dev
```

### 8. Training and inference
- `AI/training/config.yaml` — every hyperparameter, commented with its reason.
  Sized for a 6 GB laptop GPU.
- `AI/training/train_qlora.py` — 4-bit QLoRA, completion-only loss, and a
  dataset gate that refuses to train below 30 accepted scripts.
- `AI/model/inference.py` — loads base + adapter, samples, and lints its own
  output before handing it back.

Both trainers have a `--dry-run` that verifies config, dataset, the gate, and
paths without loading weights, so a broken config is caught before an hour of
GPU time is spent.

### 9. GPU lease (`AI/gpu_lock.py`)
The card is 6 GB and every Sammonic job needs 2.8–4.5 GB of it, so **two at
once does not fit**. `AI/gpu_lock.py` takes a cross-process lease before any
GPU work begins — an OS file lock, so a crashed run cannot leave the card
locked until someone deletes a file by hand.

```powershell
python AI/gpu_lock.py          # who holds the card, what is on it
python AI/gpu_lock.py --wait   # block until it is free
```

Every GPU entry point claims it: the servers, both trainers, the inference
harness, the in-process scorer, and the sidecar's `/train`, `/generate` and
`/script` routes. When the card is busy the refusal names the holder:

```
the GPU lease is held by a_terminal_job (pid 19744, since 12:47:04).
```

The check is *free memory* (`free >= what this job needs`), not "is someone
else using it" — Windows reports per-process VRAM as `N/A`, and an idle
DaVinci Resolve holds ~800 MB permanently, so both a per-process sum and a
blanket threshold are wrong. `--force-gpu` skips the check for a deliberate
test; it is opt-in and never the default.

### 10. Containers (`Dockerfile`, `docker/`, `k8s/`)
The whole thing — API, pipeline, GGUF export, training — in a container, with
the models on a mounted volume rather than baked into the image.

```bash
docker compose build && docker compose up -d      # API on :8765, web on :8080
docker compose run --rm sidecar script --theme "a lighthouse at dusk" --minutes 5
```

llama.cpp is **built from source at a pinned commit** inside the image, because
the Windows build has no Linux equivalent and the GGUF converters were
validated against a specific llama.cpp revision.

On Kubernetes it is **one pod, one GPU** — the sidecar spawns the servers and
the renderer as child processes, sequentially, exactly as on the laptop.
Splitting G, D and TTS into separate pods looks cleaner and does not work:
Kubernetes does not know that G and TTS cannot be resident at once, so you
get an OOM in whichever container lost the race.

It is **deployed**, not just written: a real kind cluster runs it, three pods
Running and Ready, serving on `http://localhost:8765` and `http://localhost:8080`.

```bash
bash docker/deploy.sh          # cluster + images + apply + check
```

See `docker/README.md` for the full runbook, the four Windows assumptions that
had to be fixed, and the six bugs only a Linux build could find — including a
GPU-lease deadlock in the sidecar that hung every pipeline job at 0% CPU, and
an image whose `llama-server` could not load its own shared libraries.

## Layout

```
generate.py            TTS generation pipeline
hypno_maker.py         session builder GUI (interim UI)
writer.py              line-by-line script drafting
script.txt             (git-ignored) your current script
reference_audio.wav    (git-ignored) voice clone reference
output.mp3             (git-ignored) generated session
verify.py              run everything that can be checked without a GPU
architecture.md        the full system design
dataset/SCHEMA.md      dataset contract + sourcing plan
app/cpp/               piece-table engine + C ABI + tests
app/web/               Lit frontend
AI/                    sidecar, dataset pipeline, training, model
Dockerfile             the API + pipeline image
docker/                entrypoint, nginx, the web image, the runbook
k8s/                   the Kubernetes manifests
```

## Requirements

- Python 3.11+, `chatterbox-tts`, torch (CUDA recommended), `pyloudnorm`, `pyyaml`
- `peft`, `bitsandbytes`, `accelerate` — required only for a real training run
- ffmpeg on PATH
- C++17 compiler and CMake (for the piece-table core)
- Node + npm (only for the Lit frontend)

**Install the training stack in a virtualenv if you can.** Installing
`peft`/`accelerate`/`datasets` globally shifted several versions that
`aider-chat` and `streamlit` pin, so `pip check` now reports conflicts. Both
tools still run (verified), but the global environment is fragile and it is not
Sammonic's business what else it breaks. Sammonic's sidecar, linter, and
verification suite are stdlib-only and need none of this — only the training
scripts do:

```
python -m venv .venv && .venv\Scripts\activate && pip install -r requirements.txt
```

## Can this machine train?

`python AI/check_4bit.py` answers it by actually running a 4-bit layer forward
and backward on your GPU. It reports peak VRAM, so the 6 GB budget is judged
against measurement rather than assumption. On the RTX 3050 Laptop it passes:
bitsandbytes 0.50.2's CUDA kernels do work on Windows, and one 4-bit layer costs
~0.04 GB.

## Verify it works

```
python verify.py                      # fast: syntax, C++ tests, sidecar self-test
python AI/integration_generate.py     # slow: real TTS render through the sidecar
```

`verify.py` runs Python syntax checks, both C++ test binaries (building them if
needed), and the full sidecar self-test against a live server on a scratch port.
It deliberately does *not* run a TTS render or a training run.

`integration_generate.py` exercises the one seam the fast tests cannot: it starts
a real job through the sidecar and confirms the parsed `@@RESULT` duration
against `ffprobe`. It writes to `AI/logs/`, never the project's `output.mp3`.

## Status

Working and verified: TTS pipeline, linter, dataset builder, piece-table core
and ABI, ctypes bridge, sidecar service, the intake phase, and the Lit
frontend. A full session has been rendered end to end *through* the sidecar, so
every layer between a click and an MP3 has been executed at least once.

The intake phase is verified offline (318 chain checks, including the
guarantee that an outline changes no budget) and through the sidecar's
validation paths (20 checks). Its **live** model layer — the one call to G
that finds the images in your words — has not been run against a served G
yet: that needs the card, and it was written while the machine was low on
RAM. Run `python AI/chains/selftest_chains.py --live` (or
`python AI/selftest_sidecar.py` with `SAMMONIC_TEST_SCRIPT=1`) when there is
room for it.

Still open: a real QLoRA run (needs `peft`, `bitsandbytes`, `accelerate`), enough
scripts to clear the 30-script training gate, browser automation for the frontend,
and the Tauri shell (no Rust toolchain is installed on the target machine).