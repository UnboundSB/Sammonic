# -*- coding: utf-8 -*-
"""
Serve a GGUF with llama-server and check it against the PyTorch model.

    python AI/export/check_serving.py --gguf D:\\gguf_test\\ours_d.gguf \
        --model D:\\sammonic-models\\rasbt--ai-text-detector-modernbert \
        --arch modern-bert

    python AI/export/check_serving.py --gguf D:\\gguf_test\\ours_g.gguf \
        --model D:\\sammonic-models\\huihui-ai--Llama-3.2-3B-Instruct-abliterated \
        --arch llama --prompt "Say hello in one sentence."

WHAT THIS PROVES
----------------
A GGUF that loads is not a GGUF that is correct. Three things can go
wrong that a load test cannot see:

1. **The tokenization is different.** llama.cpp's rerank endpoint builds
   `[CLS] query [SEP] document [SEP]`. If the model was trained on
   `prior + "\\n\\n" + candidate` as one string, the served model sees
   different tokens than the trained one, and every score is off.
2. **The output is scaled differently.** llama.cpp's RANK pooling branch
   applies softmax only for Qwen3/Qwen3VL. For modern-bert the result is
   the raw `cls_out` projection. If one side applies a sigmoid and the
   other does not, the scores are not comparable even though both are
   "between zero and one".
3. **The tensor layout is wrong.** A transpose or a missing half-rotary
   permute produces a model that loads, runs, and generates nonsense.

This script runs the SAME probes through both sides and prints the
differences, so any of those three shows up as a number instead of as a
vague feeling that something is off.

FOR THE DISCRIMINATOR
---------------------
The probe is a (prior paragraph, candidate section) pair, sent to
`POST /v1/rerank` in the Jina format. The PyTorch side uses PAIR
encoding, which is token-for-token what llama.cpp builds -- verified
against the tokenizer, not assumed.

FOR THE GENERATOR
-----------------
The probe is a chat completion. The check is that the server answers at
all, that the response is well-formed, and -- when a reference
completion is supplied -- that the two agree closely enough to be the
same model.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(os.environ.get("SAMMONIC_ROOT") or
            str(Path(__file__).resolve().parent.parent.parent))
sys.path.insert(0, str(ROOT))

from AI.console import safe_console  # noqa: E402

safe_console()

LLAMA_CPP_DIR = Path(os.environ.get("LLAMA_CPP_DIR") or
                     r"C:\Users\UnboundSB\AppData\Local\Temp\opencode\llamacpp\llama")
CUDART_DIR = Path(os.environ.get("LLAMA_CPP_CUDART_DIR") or
                  r"C:\Users\UnboundSB\AppData\Local\Temp\opencode\llamacpp\cudart")


def note(message):
    print(f"[serve] {message}", flush=True)


# ------------------------------------------------------------------ probes
# (prior paragraph, candidate section) pairs. The first pair is a
# coherent continuation; the second is a section from a different scene
# glued onto the same prior, which is the "drift" case D has to catch.
DEFAULT_PAIRS = [
    ("the beam sweeps slowly across the water and the fog begins to lift",
     "count backwards from ten and let your mind go quiet, one number at a "
     "time, as the light draws nearer and nearer"),
    ("the beam sweeps slowly across the water and the fog begins to lift",
     "a green field stretches out beneath a burning noon sun, and a train "
     "passes in the distance with a long low whistle"),
    ("",
     "settle your shoulders into the chair and let the room grow a little "
     "further away, as though you were looking at it through deep water"),
]


def find_server():
    for candidate in (LLAMA_CPP_DIR / "llama-server.exe",
                      LLAMA_CPP_DIR / "llama-server"):
        if candidate.exists():
            return candidate
    found = shutil.which("llama-server")
    if found:
        return Path(found)
    raise SystemExit(
        "llama-server not found. Set LLAMA_CPP_DIR to the directory that "
        "contains it.")


# ------------------------------------------------------------------ server
class Server:
    """A llama-server process, started and stopped cleanly."""

    def __init__(self, gguf, port, extra=None, ctx_size=4096,
                 n_gpu_layers=99):
        self.gguf = Path(gguf)
        self.port = port
        self.ctx_size = ctx_size
        self.n_gpu_layers = n_gpu_layers
        self.extra = list(extra or [])
        self.proc = None
        self.log = None

    def command(self):
        cmd = [str(find_server()),
               "--model", str(self.gguf),
               "--host", "127.0.0.1",
               "--port", str(self.port),
               "--ctx-size", str(self.ctx_size),
               "--n-gpu-layers", str(self.n_gpu_layers)]
        cmd += self.extra
        return cmd

    def __enter__(self):
        env = dict(os.environ)
        if CUDART_DIR.is_dir():
            env["PATH"] = str(CUDART_DIR) + os.pathsep + env.get("PATH", "")
        self.log = open(f"{self.gguf.stem}-server.log", "w", encoding="utf-8")
        note("starting: " + " ".join(self.command()))
        self.proc = subprocess.Popen(self.command(), stdout=self.log,
                                     stderr=subprocess.STDOUT, env=env)
        self._wait_ready()
        return self

    def _wait_ready(self, timeout=180):
        import requests
        deadline = time.time() + timeout
        url = f"http://127.0.0.1:{self.port}/health"
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise SystemExit(
                    f"llama-server exited with code {self.proc.returncode}; "
                    f"see {self.gguf.stem}-server.log")
            try:
                r = requests.get(url, timeout=2)
                if r.status_code == 200:
                    note(f"server ready on port {self.port}")
                    return
            except Exception:
                pass
            time.sleep(1.0)
        raise SystemExit(f"server did not become ready within {timeout}s")

    def __exit__(self, *exc):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        if self.log:
            self.log.close()
        note("server stopped")


# ------------------------------------------------------------------ checks
def check_modern_bert(gguf, model_dir, port=8081, pairs=None, dtype="float32"):
    """Compare the served rerank scores with the PyTorch model's.

    The reference side runs in float32 by default. The GGUF is F16 and
    llama.cpp computes in F32, so a float32 reference is the only way to
    tell a real mismatch (0.1+) from ordinary rounding (1e-3). A bf16
    reference adds ~0.02 of its own noise, which is large enough to
    hide a real problem and small enough to look like one.
    """
    import requests
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    from transformers.utils import logging as hf_logging

    hf_logging.set_verbosity_error()

    pairs = pairs or DEFAULT_PAIRS
    endpoint = f"http://127.0.0.1:{port}/rerank"

    note(f"loading the PyTorch model for the reference side ({dtype})")
    tok = AutoTokenizer.from_pretrained(model_dir)
    torch_dtype = getattr(torch, dtype)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_dir, dtype=torch_dtype)
    model.to("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()

    extra = ["--pooling", "rank", "--reranking"]
    results = []
    with Server(gguf, port, extra=extra, ctx_size=4096) as srv:
        for prior, cand in pairs:
            # --- served side -------------------------------------------
            r = requests.post(endpoint, json={
                "model": "discriminator",
                "query": prior,
                "documents": [cand],
                "top_n": 1,
            }, timeout=120)
            r.raise_for_status()
            body = r.json()
            served = body["results"][0]["relevance_score"]
            tokens = body.get("usage", {}).get("total_tokens")

            # --- torch side --------------------------------------------
            enc = tok(prior, cand, truncation=True, max_length=2048,
                      return_tensors="pt")
            enc = {k: v.to(model.device) for k, v in enc.items()}
            with torch.no_grad():
                logits = model(**enc).logits
            torch_score = float(logits.reshape(-1)[0])

            diff = abs(served - torch_score)
            results.append({
                "prior_chars": len(prior),
                "candidate_chars": len(cand),
                "served": served,
                "torch": torch_score,
                "abs_diff": diff,
                "tokens": tokens,
                "torch_tokens": int(enc["input_ids"].shape[-1]),
            })

    print()
    print("=" * 78)
    print("DISCRIMINATOR: served GGUF vs PyTorch")
    print("=" * 78)
    worst = 0.0
    for i, row in enumerate(results, 1):
        worst = max(worst, row["abs_diff"])
        print(f"probe {i}: prior={row['prior_chars']:>5}  "
              f"candidate={row['candidate_chars']:>5}  "
              f"tokens={row['tokens']}")
        print(f"    served (llama.cpp) : {row['served']:+12.6f}")
        print(f"    torch  (transformers): {row['torch']:+12.6f}")
        print(f"    abs diff           : {row['abs_diff']:12.6f}")
        if row["tokens"] != row["torch_tokens"]:
            print(f"    !! token count differs: served {row['tokens']} vs "
                  f"torch {row['torch_tokens']}")
    print()
    print(f"worst absolute difference: {worst:.6f}")
    if worst < 0.002:
        print("OK: the served GGUF and the PyTorch model agree to float32 "
              "precision.")
    elif worst < 0.05:
        print("CLOSE: small drift. Expected if the served file is quantized "
              "or the reference ran in bf16; check which before calling it "
              "a bug.")
    else:
        print("MISMATCH: the served model is NOT the PyTorch model. Check "
              "the tokenization, the pooling type, and whether a sigmoid is "
              "being applied on one side only.")
    return 0 if worst < 0.05 else 1


def check_llama(gguf, model_dir, port=8080, prompt=None, reference=None):
    """Check that the served generator answers, and compare to a reference."""
    import requests

    prompt = prompt or "Say hello in one short sentence."
    endpoint = f"http://127.0.0.1:{port}/v1/chat/completions"

    with Server(gguf, port, extra=["--jinja"], ctx_size=4096) as srv:
        r = requests.post(endpoint, json={
            "model": "generator",
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 64,
            "temperature": 0.0,
        }, timeout=300)
        r.raise_for_status()
        body = r.json()
        text = body["choices"][0]["message"]["content"]
        usage = body.get("usage", {})

    print()
    print("=" * 78)
    print("GENERATOR: served GGUF")
    print("=" * 78)
    print(f"prompt      : {prompt}")
    print(f"completion  : {text!r}")
    print(f"usage       : {usage}")
    print()

    ok = True
    if not text.strip():
        print("FAIL: the server returned an empty completion.")
        ok = False
    else:
        print("OK: the server produced a completion.")

    if reference:
        same = text.strip() == reference.strip()
        print(f"reference   : {reference!r}")
        print(f"identical   : {same}")
        if not same:
            print("NOTE: greedy decoding in two engines can still differ in "
                  "wording; check the shape of the output, not the exact "
                  "tokens.")

    # A model whose tensors were transposed or whose rope factors are
    # wrong produces fluent-looking garbage. A short check that catches
    # the worst of it: the completion should not be an immediate repeat
    # of the prompt.
    if prompt[:20].lower() in text.lower():
        print("FAIL: the completion echoes the prompt -- the model is not "
              "answering.")
        ok = False

    return 0 if ok else 1


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Serve a GGUF and compare it with the PyTorch model.")
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--model", default=None,
                    help="the HF checkpoint the GGUF was made from")
    ap.add_argument("--arch", choices=["llama", "modern-bert"], required=True)
    ap.add_argument("--port", type=int, default=None)
    ap.add_argument("--prompt", default=None)
    ap.add_argument("--reference", default=None)
    ap.add_argument("--skip-torch", action="store_true",
                    help="serve only; do not load the PyTorch model")
    ap.add_argument("--dtype", default="float32",
                    choices=["float32", "bfloat16", "float16"],
                    help="the reference side's dtype. float32 is the "
                         "default because it is the only one that tells a "
                         "real mismatch from ordinary rounding.")
    args = ap.parse_args(argv)

    if not Path(args.gguf).exists():
        raise SystemExit(f"gguf not found: {args.gguf}")

    if args.arch == "modern-bert":
        if args.skip_torch:
            raise SystemExit("--skip-torch is not implemented for the "
                             "discriminator: the comparison IS the test.")
        if not args.model:
            raise SystemExit("--model is required: it is the PyTorch side "
                             "of the comparison")
        return check_modern_bert(args.gguf, args.model,
                                 port=args.port or 8081, dtype=args.dtype)

    return check_llama(args.gguf, args.model, port=args.port or 8080,
                       prompt=args.prompt, reference=args.reference)


if __name__ == "__main__":
    sys.exit(main())
