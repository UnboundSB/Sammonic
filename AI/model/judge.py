# -*- coding: utf-8 -*-
"""
Score a hypnosis script with a small untrained model acting as a judge.

    python AI/model/judge.py script.txt
    python AI/model/judge.py draft.txt --out verdict.json
    python AI/model/judge.py --dry-run

The judge is deliberately NOT trained. It is a small model plus a rubric
(AI/judge_rubric.txt) scored zero-shot. Training a judge would need labeled
good/bad examples, which is the same corpus gate the generator is behind, so
the whole point of this file is to work without that.

Two judges, on purpose:
  1. the format linter, which is deterministic and catches the nine-tag
     contract and paragraph rules -- no model involved
  2. this, which catches the thing the linter cannot: well-formed text that
     says nothing. Grammatically perfect, correctly tagged, semantically empty
     filler passes the linter and produces a useless session.

The rubric asks five literal questions rather than asking for an aesthetic
opinion, because a small model given a vague brief gives a vague answer, and
the concrete questions are what make a 0.5B judge usable at all.

Exit 0 and prints ACCEPT when the script passes; 3 for REVISE, 4 for REJECT,
so a caller can gate on it without parsing prose.
"""

import argparse
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(os.environ.get("SAMMONIC_ROOT") or str(Path(__file__).resolve().parent.parent.parent))
sys.path.insert(0, str(ROOT))

from AI.datapipeline.build_dataset import lint_paragraphs  # noqa: E402

RUBRIC = ROOT / "AI" / "judge_rubric.txt"

# The judge runs the generator's own base model, so it can generate scripts it
# is allowed to judge. It used to hardcode the Qwen2.5-0.5B here, which had
# already drifted out of sync with AI/training/config.yaml -- two sources of
# truth for one model, and the wrong one won. Read the config instead.
#
# The config is the single source of truth for which model is G:
#     AI/training/config.yaml -> base_model
#     AI/MODELS.md             -> why, plus every measured alternative
def _default_model():
    try:
        import yaml
        cfg = yaml.safe_load(
            (ROOT / "AI" / "training" / "config.yaml").read_text(encoding="utf-8"))
        model = cfg.get("base_model")
        if model:
            return model
    except Exception:
        pass
    # Last resort so the judge still runs if the config is unreadable.
    return "huihui-ai/Llama-3.2-3B-Instruct-abliterated"


DEFAULT_MODEL = _default_model()

VERDICT_EXIT = {"GOOD": 0, "FIX": 3, "BAD": 4}


def load_rubric():
    if not RUBRIC.exists():
        raise SystemExit(f"rubric not found: {RUBRIC}")
    return RUBRIC.read_text(encoding="utf-8")


def parse_verdict(text):
    """Pull the structured verdict out of the judge's answer.

    The first version of the rubric ended with a blank template, and the model
    copied that template instead of filling it in -- answering
    "VERDICT: ACCEPT or REVISE or REJECT" with literal "N" for every score. The
    parser then regex-matched ACCEPT out of that string and reported a pass on
    a judge that had answered nothing. Two guards now:

      - a line containing "or" between options is a template echo, not a verdict
      - a missing REPEATS count means the model did not engage with the script

    Both are treated as a format failure, because a judge that returns the
    shape of an answer without the answer is worse than one that fails loudly.
    """
    lines = [l.strip() for l in text.splitlines() if l.strip()]

    repeats = None
    for l in lines:
        m = re.match(r"REPEATS:\s*(\d+)", l)
        if m:
            repeats = int(m.group(1))
            break

    def yes_no(label):
        for l in lines:
            m = re.match(label + r":\s*(YES|NO)\b", l, re.I)
            if m:
                return m.group(1).upper()
        return None

    specific = yes_no("SPECIFIC")
    shape = yes_no("SHAPE")

    verdict = None
    for l in lines:
        # "GOOD or FIX or BAD" is the echoed template, never a real verdict.
        if "VERDICT:" in l:
            tail = l.split("VERDICT:", 1)[1].strip().upper()
            if re.search(r"\bOR\b", tail):
                continue
            m = re.search(r"\b(GOOD|FIX|BAD)\b", tail)
            if m:
                verdict = m.group(1)
                break

    malformed = []
    if repeats is None:
        malformed.append("no REPEATS count")
    if specific is None:
        malformed.append("no SPECIFIC yes/no")
    if shape is None:
        malformed.append("no SHAPE yes/no")
    if verdict is None:
        malformed.append("no VERDICT, or a template echo")

    return {
        "repeats": repeats,
        "specific": specific,
        "shape": shape,
        "verdict": verdict,
        "malformed": malformed,
    }


# The rubric verdicts, collapsed into a soft target in [0, 1].
#
# This is the label function for the discriminator's stage 1 (rubric
# distillation). BCEWithLogits takes a soft target natively, so a
# section that is "mostly fine" can be labelled 0.8 instead of being
# forced into a 0/1 bucket -- which is what lets the model learn an
# ordering instead of a cliff.
VERDICT_SCORE = {"GOOD": 1.0, "FIX": 0.5, "BAD": 0.0}

# How much each rubric axis costs.
REPEAT_PENALTY = 0.05       # per filler paragraph
REPEAT_PENALTY_CAP = 0.30
AXIS_PENALTY = 0.20         # SPECIFIC: NO, or SHAPE: NO


def verdict_to_score(parsed):
    """Map a parsed verdict to a soft label in [0, 1].

    A malformed verdict -- the model echoed the template, or answered
    nothing -- counts as BAD. That matches `judge()`, which already
    treats a judge that returns the shape of an answer without the
    answer as a failure rather than a pass.
    """
    verdict = (parsed or {}).get("verdict")
    if verdict not in VERDICT_SCORE:
        return 0.0

    score = VERDICT_SCORE[verdict]

    repeats = (parsed or {}).get("repeats") or 0
    if repeats > 0:
        score -= min(REPEAT_PENALTY_CAP, REPEAT_PENALTY * repeats)

    if (parsed or {}).get("specific") == "NO":
        score -= AXIS_PENALTY
    if (parsed or {}).get("shape") == "NO":
        score -= AXIS_PENALTY

    return max(0.0, min(1.0, score))


class RubricJudge:
    """The rubric judge, loaded once and reused over many sections.

    `judge()` below is the one-shot CLI version: it loads the model,
    judges one file, prints a report, and exits. This class is the
    reusable version, for the discriminator's stage 1, which has to
    judge every section of every script and must not reload a 3B model
    for each one.
    """

    def __init__(self, model_id=None, max_new_tokens=400,
                 max_input_tokens=8192):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.model_id = model_id or DEFAULT_MODEL
        self.max_new_tokens = int(max_new_tokens)
        self.max_input_tokens = int(max_input_tokens)

        self.tok = AutoTokenizer.from_pretrained(self.model_id)
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_id,
            dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32)
        self.model.eval()

    def answer(self, text):
        """The judge's raw answer for one piece of text."""
        messages = [
            {"role": "system", "content": load_rubric()},
            {"role": "user", "content": "Judge this script.\n\n" + text},
        ]
        prompt = self.tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tok(prompt, return_tensors="pt", truncation=True,
                          max_length=self.max_input_tokens).to(self.model.device)
        with self.torch.no_grad():
            out_ids = self.model.generate(
                **inputs, max_new_tokens=self.max_new_tokens, do_sample=False,
                temperature=None, top_p=None, top_k=None,
                pad_token_id=self.tok.eos_token_id)
        return self.tok.decode(out_ids[0][inputs["input_ids"].shape[1]:],
                               skip_special_tokens=True).strip()

    def score(self, text):
        """Judge one piece of text. Returns the parsed verdict plus the raw
        answer."""
        raw = self.answer(text)
        parsed = parse_verdict(raw)
        parsed["raw"] = raw
        return parsed


class ServedRubricJudge:
    """The same rubric judge, backed by a running llama-server.

    `RubricJudge` loads a 3B model in transformers. On a 6 GB card that
    does not fit in VRAM undivided and loads CPU-resident, so judging a
    whole corpus takes hours. When G is already being served by
    llama-server (for example while the discriminator's stage-1 labels
    are built), this class answers in seconds with the same prompt and
    the same parser -- only the transport differs.

    OpenAI-compatible chat endpoint: POST {base_url}/v1/chat/completions.
    """

    def __init__(self, base_url, model="generator", max_new_tokens=400,
                 timeout=600.0):
        self.url = base_url.rstrip("/")
        if not self.url.endswith("/v1"):
            self.url = self.url + "/v1"
        self.model = model
        self.max_new_tokens = int(max_new_tokens)
        self.timeout = float(timeout)

    def answer(self, text):
        """The judge's raw answer for one piece of text."""
        import urllib.request

        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": load_rubric()},
                {"role": "user", "content": "Judge this script.\n\n" + text},
            ],
            "temperature": 0.0,
            "max_tokens": self.max_new_tokens,
            "stream": False,
        }
        req = urllib.request.Request(
            self.url + "/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json",
                     "Authorization": "Bearer sk-local"},
            method="POST")
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        msg = data["choices"][0]["message"]["content"]
        if isinstance(msg, list):
            msg = "".join(
                part.get("text", "") if isinstance(part, dict) else str(part)
                for part in msg)
        return (msg or "").strip()

    def score(self, text):
        raw = self.answer(text)
        parsed = parse_verdict(raw)
        parsed["raw"] = raw
        return parsed


def dry_run():
    print("== DRY RUN (no weights loaded) ==")
    problems = []
    rubric = load_rubric()
    print(f"rubric        : {RUBRIC} ({len(rubric)} chars, "
          f"{rubric.count('Q')} questions)")
    if "VERDICT:" not in rubric:
        problems.append("rubric does not define a VERDICT line")
    if len(re.findall(r"^Q\d\.", rubric, re.M)) != 5:
        problems.append("rubric does not ask exactly five questions")

    model = DEFAULT_MODEL
    try:
        from transformers import AutoConfig
        AutoConfig.from_pretrained(model)
        print(f"judge model   : {model} (reachable)")
    except Exception as exc:
        problems.append(f"judge model unreachable: {exc}")

    libs = []
    for mod in ("torch", "transformers"):
        try:
            __import__(mod)
        except ImportError:
            libs.append(mod)
    if libs:
        print(f"missing       : {', '.join(libs)} (install to run the judge)")
    else:
        print("libraries     : all import cleanly")

    # The linter half needs nothing at all and works today.
    print("linter        : built in, deterministic, no model needed")

    if problems:
        print("\n== DRY RUN: NOT READY ==")
        for p in problems:
            print("  -", p)
        return 1
    print("\n== DRY RUN: READY (rubric valid, model reachable) ==")
    return 0


def judge(path, model_id, out=None):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    text = Path(path).read_text(encoding="utf-8")
    paras = [p.strip() for p in text.split("\n\n") if p.strip()]
    print(f"script        : {path}")
    print(f"paragraphs    : {len(paras)}")
    print(f"chars         : {len(text)}")

    # --- judge 1: the format linter, deterministic and free -------------
    problems = lint_paragraphs(text)
    blocking = [p for p in problems if not p.startswith(("para ", "no sound tags"))]
    print(f"\nformat gate   : {'PASS' if not blocking else 'FAIL'}")
    for p in blocking or ["(no violations)"]:
        print(f"  - {p}")

    # --- judge 2: the untrained model with a rubric ----------------------
    print(f"\nloading judge : {model_id}")
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32)
    model.eval()
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    messages = [
        {"role": "system", "content": load_rubric()},
        {"role": "user", "content": "Judge this script.\n\n" + text},
    ]
    prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tok(prompt, return_tensors="pt", truncation=True,
                 max_length=8192).to(model.device)
    with torch.no_grad():
        out_ids = model.generate(
            **inputs, max_new_tokens=700, do_sample=False,
            temperature=None, top_p=None, top_k=None,
            pad_token_id=tok.eos_token_id)
    answer = tok.decode(out_ids[0][inputs["input_ids"].shape[1]:],
                        skip_special_tokens=True).strip()

    parsed = parse_verdict(answer)
    verdict = parsed["verdict"]

    print("\n--- judge answer ---")
    print(answer)
    print("--- end ---")

    report = {
        "script": str(path),
        "paragraphs": len(paras),
        "chars": len(text),
        "format_problems": problems,
        "format_ok": not blocking,
        "judge_model": model_id,
        "judge_raw": answer,
        "judge_repeats": parsed["repeats"],
        "judge_specific": parsed["specific"],
        "judge_shape": parsed["shape"],
        "judge_verdict": verdict,
        "judge_malformed": parsed["malformed"],
    }

    if out:
        p = Path(out)
        if not p.is_absolute():
            p = ROOT / p
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print(f"\nreport        : {p}")

    if verdict is None:
        # The model echoed the template, or ignored it. Either way it did not
        # judge anything, and treating that as a pass is how filler gets in.
        print("\nJUDGE DID NOT ANSWER: " + "; ".join(parsed["malformed"]))
        print("treating this as BAD -- a judge that returns the shape of an")
        print("answer without the answer is worse than one that fails loudly")
        return 4

    print(f"\nrepeats       : {parsed['repeats']} filler paragraph(s)")
    print(f"specific      : {parsed['specific']} (concrete instructions present)")
    print(f"shape         : {parsed['shape']} (distinct beginning, middle, end)")
    print(f"verdict       : {verdict}")
    return {"GOOD": 0, "FIX": 3, "BAD": 4}[verdict]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("script", nargs="?", help="script to judge")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--out", default=None, help="write a JSON report here")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)

    try:
        if a.dry_run:
            return dry_run()
        if not a.script:
            print("give a script to judge, or --dry-run")
            return 2
        return judge(a.script, a.model, a.out)
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())