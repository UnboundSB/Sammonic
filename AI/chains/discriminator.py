# -*- coding: utf-8 -*-
"""
D's chain: the discriminator, served by llama.cpp's reranking endpoint.

    from AI.chains.discriminator import DiscriminatorChain
    d = DiscriminatorChain(endpoint="http://127.0.0.1:8081/rerank")
    logit = d.score_pair(prior_paragraph, candidate_section)
    prob  = d.score(prior_paragraph, candidate_section)

HOW D IS SERVED
---------------
D is a ModernBERT sequence classifier with ONE output. llama.cpp exposes
it through the reranking endpoint:

    llama-server.exe --model AI/discriminator/gguf/<name>-Q4_K_M.gguf \
        --host 127.0.0.1 --port 8081 \
        --pooling rank --reranking --ctx-size 4096

The endpoint is `POST /v1/rerank` (aliases: `/rerank`, `/reranking`,
`/v1/reranking`). It is NOT the chat endpoint -- a ModernBERT has no
chat template and no generation loop, so `/v1/chat/completions` on this
server is a mistake that returns an error or, worse, an empty completion.

REQUEST FORMAT (Jina style)
---------------------------
    {
      "model": "discriminator",
      "query": "<the prior paragraph>",
      "documents": ["<the candidate section>"],
      "top_n": 1
    }

RESPONSE FORMAT
---------------
    {
      "model": "...",
      "object": "list",
      "usage": {"prompt_tokens": 1701, "total_tokens": 1701},
      "results": [{"index": 0, "relevance_score": 0.1553}]
    }

The results are sorted by score descending and truncated to `top_n`.
llama.cpp also accepts the TEI shape (`{"query": ..., "texts": [...]}`),
which returns a bare JSON array with the key `score` instead of
`relevance_score`; this client uses the Jina shape because it is the one
that carries the `usage` block, which is how we keep an eye on the token
cost of the rejection loop.

THE SCORE IS A RAW LOGIT -- ON BOTH SIDES
------------------------------------------
This is the single most important thing about D's contract, and it is
settled in code, not in a comment:

* transformers' `ModernBertForSequenceClassification` returns
  `self.classifier(hidden_states)` -- a plain linear projection. No
  softmax, no sigmoid.
* llama.cpp's `llama-graph.cpp` applies a softmax in the RANK pooling
  branch ONLY for `LLM_ARCH_QWEN3` / `LLM_ARCH_QWEN3VL`. For modern-bert
  the result is the raw `cls_out` projection.

So `relevance_score` IS the logit, and `sigmoid(relevance_score)` is the
probability. **The sigmoid is applied here, at the decision point**, and
nowhere else -- not in the model, not in the exporter, not in the
trainer. A sigmoid applied twice is the classic way to turn a working
discriminator into one that never rejects anything.

TRAINING MUST MATCH THE SERVED TOKENIZATION
--------------------------------------------
llama.cpp's rerank endpoint builds the prompt as:

    [CLS] query [SEP] document [SEP]

(for ModernBERT: `add_bos` is true, `add_eos` is true, `add_sep` is
false, and the EOS token IS the `[SEP]` token).

That is exactly what `tokenizer(text=prior, text_pair=candidate)`
produces in transformers. The trainer therefore uses PAIR encoding, not
a single concatenated string, and the trainer and the server see the
same token sequence for the same pair. See `AI/discriminator/train.py`.

Note the consequence: the prior paragraph and the candidate section are
NOT one continuous passage to the model -- there is a `[SEP]` between
them. The separator in the config (`score_input.separator`) is used
when the prior paragraph is folded into the *document* for scoring a
candidate without a prior (the first section of a script); the pair form
is the normal path.
"""

import json
import math
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

ROOT = Path(os.environ.get("SAMMONIC_ROOT") or
            str(Path(__file__).resolve().parent.parent.parent))
sys.path.insert(0, str(ROOT))

# The cross-process GPU lease. The in-process scorer shares the card with
# whatever else is running -- a training run, a server from another
# terminal -- and on a 6 GB card the collision is an OOM with no
# explanation. See AI/gpu_lock.py.
from AI.gpu_lock import GpuLease, NEED_TORCH_D_MB  # noqa: E402

# The pair separator. Must match the script's paragraph delimiter so the
# two halves read as one continuous passage.
PAIR_SEPARATOR = "\n\n"


def note(message):
    print(f"[chain:d] {message}", flush=True)


def sigmoid(x: float) -> float:
    """Numerically stable logistic function.

    `exp(-x)` overflows for x < -709, and `exp(x)` for x > 709. The
    branch is not decoration: ModernBERT's raw logits are unbounded and
    a large-magnitude logit is exactly the case where the score matters
    most.
    """
    x = float(x)
    if x >= 0.0:
        return 1.0 / (1.0 + math.exp(-x))
    z = math.exp(x)
    return z / (1.0 + z)


@dataclass
class ScoreResult:
    """One discriminator verdict."""

    logit: float
    probability: float
    tokens: int = 0
    prior_chars: int = 0
    candidate_chars: int = 0
    error: Optional[str] = None

    def __bool__(self):
        """A result is truthy when it is a usable verdict."""
        return self.error is None

    def to_dict(self) -> Dict:
        return {
            "logit": round(self.logit, 6),
            "probability": round(self.probability, 6),
            "tokens": self.tokens,
            "prior_chars": self.prior_chars,
            "candidate_chars": self.candidate_chars,
            "error": self.error,
        }


class DiscriminatorChain:
    """D, over HTTP, through llama.cpp's reranking endpoint."""

    def __init__(self, endpoint: str = "http://127.0.0.1:8081/rerank",
                 model: str = "discriminator", timeout: float = 120.0,
                 max_chars: int = 12000):
        self.endpoint = endpoint
        self.model = model
        self.timeout = timeout
        # A hard cap on the candidate's size. D's context is 8192 tokens;
        # a 5,500-char section is ~1,272 tokens, and the prior paragraph
        # adds ~465, so the pair is ~1,700. Anything beyond this is a bug
        # upstream, and truncating is better than a 400 that stalls the
        # whole run.
        self.max_chars = max_chars

    # ------------------------------------------------------------- request
    def _payload(self, prior: str, candidate: str) -> Dict:
        return {
            "model": self.model,
            "query": prior or "",
            "documents": [candidate or ""],
            "top_n": 1,
        }

    def score_pair(self, prior: str, candidate: str) -> ScoreResult:
        """Score (prior paragraph, candidate section) as ONE pair.

        Returns the raw logit AND the sigmoid'd probability. The logit is
        kept because it is the thing the model actually produces and the
        thing you calibrate against; the probability is kept because it
        is what the accept threshold is expressed in.
        """
        import requests

        candidate = (candidate or "")[: self.max_chars]
        prior = (prior or "")[: self.max_chars]

        try:
            resp = requests.post(self.endpoint, json=self._payload(prior, candidate),
                                 timeout=self.timeout)
            resp.raise_for_status()
            body = resp.json()
        except Exception as e:
            return ScoreResult(logit=0.0, probability=0.5, error=str(e),
                               prior_chars=len(prior),
                               candidate_chars=len(candidate))

        logit = self._extract_score(body)
        if logit is None:
            return ScoreResult(logit=0.0, probability=0.5,
                               error=f"unexpected rerank response: {body!r}",
                               prior_chars=len(prior),
                               candidate_chars=len(candidate))

        tokens = 0
        usage = body.get("usage") if isinstance(body, dict) else None
        if isinstance(usage, dict):
            tokens = int(usage.get("total_tokens") or usage.get("prompt_tokens") or 0)

        return ScoreResult(logit=logit, probability=sigmoid(logit),
                           tokens=tokens, prior_chars=len(prior),
                           candidate_chars=len(candidate))

    @staticmethod
    def _extract_score(body) -> Optional[float]:
        """Pull the score out of either response shape.

        Jina:  {"results": [{"index": 0, "relevance_score": 0.15}]}
        TEI:   [{"index": 0, "score": 0.15}]
        """
        if isinstance(body, list):
            items = body
        elif isinstance(body, dict):
            items = body.get("results")
            if items is None:
                items = body.get("data")
            if items is None:
                items = []
        else:
            return None

        if not items:
            return None

        first = items[0]
        if not isinstance(first, dict):
            return None

        for key in ("relevance_score", "score"):
            if key in first:
                try:
                    return float(first[key])
                except (TypeError, ValueError):
                    return None
        return None

    # ------------------------------------------------------------ shortcuts
    def score(self, prior: str, candidate: str) -> float:
        """The probability, in [0, 1]."""
        return self.score_pair(prior, candidate).probability

    def accepts(self, prior: str, candidate: str, threshold: float = 0.5) -> bool:
        """Does the candidate pass the gate?

        On a transport error the answer is **yes**: D is a quality gate,
        not a safety gate, and a server that is down must not silently
        stop the pipeline from producing scripts. The error is still
        reported, so a run that quietly accepted everything is visible
        in the log.
        """
        result = self.score_pair(prior, candidate)
        if result.error:
            note(f"D unavailable ({result.error}); accepting by default")
            return True
        return result.probability >= threshold


class TorchDiscriminator:
    """D in-process, in PyTorch.

    This exists for one reason: D is trained in PyTorch and only becomes
    a GGUF after training. Between "trained" and "exported" the pipeline
    still needs to score sections, and the GGUF round-trip is a step that
    can lag behind a training run.

    It implements the same `score_pair` / `score` / `accepts` surface as
    `DiscriminatorChain`, so the pipeline does not care which one it has.

    IT USES THE SAME TOKENIZATION AS THE SERVER: pair encoding, so the
    model sees `[CLS] prior [SEP] candidate [SEP]`.
    """

    def __init__(self, model_path: str, device: str = "cuda",
                 dtype: str = "bfloat16", max_length: int = 2048,
                 threshold: float = 0.5, force_gpu: bool = False,
                 lock_timeout: float = 0.0):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.threshold = threshold

        # CLAIM THE CARD BEFORE LOADING THE WEIGHTS.
        #
        # This scorer lives in the SAME process as the generator chain, and
        # the pipeline runs them one after another -- but a second process
        # (a training run, a server started from a terminal) can be on the
        # card at the same time. On a 6 GB card, D at 0.80 GB on top of
        # G's 2.77 GB is 3.57 GB and fits; D on top of a 4.04 GB
        # training run is 4.84 GB and does not.
        #
        # The lease is released when the scorer is closed. The pipeline
        # closes it after the run; if it is never closed, the OS releases
        # the lock when the process exits, so a forgotten scorer cannot
        # block the card forever.
        self._lease = None
        if str(device).startswith("cuda"):
            self._lease = GpuLease("discriminator", owner="torch_discriminator",
                                   force=force_gpu, timeout=lock_timeout,
                                   need_mb=NEED_TORCH_D_MB)
            self._lease.acquire()

        torch_dtype = getattr(torch, dtype)
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_path, dtype=torch_dtype)
        self.model.to(device)
        self.model.eval()
        self.device = device
        self.max_length = max_length

    def close(self):
        """Give the card back. Safe to call more than once."""
        if self._lease is not None:
            try:
                self._lease.release()
            except Exception:
                pass
            self._lease = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def score_pair(self, prior: str, candidate: str) -> ScoreResult:
        torch = self.torch
        prior = prior or ""
        candidate = candidate or ""

        # PAIR encoding -- this is what makes the PyTorch score and the
        # llama.cpp rerank score the same number.
        enc = self.tokenizer(prior, candidate, truncation=True,
                             max_length=self.max_length, return_tensors="pt")
        enc = {k: v.to(self.device) for k, v in enc.items()}

        with torch.no_grad():
            out = self.model(**enc)

        logits = out.logits
        # llama.cpp's rerank endpoint returns `embd[0]` -- the FIRST
        # classifier output and nothing else
        # (tools/server/server-context.cpp: res->score = embd[0]).
        #
        # For D (num_labels=1) that is the logit, and it matches the
        # served number exactly. For the two-label fallback
        # (rasbt/ai-text-detector-modernbert) it is the FIRST class's
        # logit -- the HUMAN class -- NOT the AI-minus-HUMAN difference.
        # Taking the difference here would make the PyTorch score and
        # the served score differ by a constant and a sign, which is
        # exactly the kind of drift that makes a threshold meaningless.
        logit = float(logits.reshape(-1)[0])

        return ScoreResult(logit=logit, probability=sigmoid(logit),
                           tokens=int(enc["input_ids"].shape[-1]),
                           prior_chars=len(prior),
                           candidate_chars=len(candidate))

    def score(self, prior: str, candidate: str) -> float:
        return self.score_pair(prior, candidate).probability

    def accepts(self, prior: str, candidate: str, threshold: Optional[float] = None) -> bool:
        result = self.score_pair(prior, candidate)
        return result.probability >= (self.threshold if threshold is None else threshold)


def serve_command(gguf_path, port: int = 8081, ctx_size: int = 4096,
                  n_gpu_layers: int = 99, extra: Optional[Sequence[str]] = None):
    """The `llama-server` command line for D.

    `--pooling rank --reranking` is what attaches the classifier head to
    the graph and enables the `/v1/rerank` route. Without them the server
    starts, serves `/v1/chat/completions`, and scores nothing.
    """
    cmd = [
        "llama-server.exe",
        "--model", str(gguf_path),
        "--host", "127.0.0.1",
        "--port", str(port),
        "--ctx-size", str(ctx_size),
        "--n-gpu-layers", str(n_gpu_layers),
        "--pooling", "rank",
        "--reranking",
    ]
    if extra:
        cmd += list(extra)
    return cmd
