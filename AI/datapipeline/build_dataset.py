# -*- coding: utf-8 -*-
"""
Dataset builder: raw scripts -> SFT-ready JSONL with strict format enforcement.

Input : <root>/dataset/raw/*.txt   (one complete script per file)
Output: <root>/dataset/train.jsonl, <root>/dataset/val.jsonl
        <root>/dataset/rejected/  (failed scripts + reasons)

Run directly to rebuild (reads SAMMONIC_ROOT, defaults to the project root):

    python AI/datapipeline/build_dataset.py [--raw DIR]

Training format (completion-only SFT on the assistant turn):
{"messages": [
  {"role": "system",    "content": "<fixed system prompt: the format contract>"},
  {"role": "user",      "content": "<theme request>"},
  {"role": "assistant", "content": "<chatterbox-format script>"}
]}

Long scripts are split into continuation samples so every sample fits a
2048-token training window:
- first sample: user asks for the script's opening, assistant writes section 1
- later samples: user says "continue", assistant writes next section
Every sample is lint-validated before use.

THE CONTINUATION CARRIES CONTEXT
---------------------------------
The continuation user turn is NOT the stateless "Continue the same script
with the next section." it used to be. It now carries the tail of the
previous section:

    Continue the same script with the next section.

    The previous section ends like this:
    ---
    <the last whole paragraph(s) of the previous section>
    ---

    Continue from exactly there. Do not repeat it, do not restate it, do
    not begin a new scene.

Two reasons, and the second is the important one:

1. A stateless continuation teaches the model to start a fresh scene every
   time, which is exactly the drift the memory layer exists to prevent.
2. **The training prompt must match the inference prompt.** The chain
   (`AI/chains/generator.py:GeneratorChain._messages`) puts the previous
   section's tail in the user turn, and the memory layer's selected facts
   in the system turn. A model trained on a stateless prompt and served
   with a carried one sees a different shape of request than it was
   trained on, and the mismatch costs more than the memory gains.

The tail is cut on paragraph boundaries, never mid-word, and it is
capped so the prompt still fits the training window.
"""

import os
import re
import json
import random
import glob

# Paths. This file lives at AI/datapipeline/, two levels below the project
# root, so the root must be resolved upward (or overridden by the sidecar via
# SAMMONIC_ROOT). Deriving paths from this file's own directory would silently
# point dataset/raw at AI/datapipeline/dataset/raw and lose every script.
ROOT = os.environ.get("SAMMONIC_ROOT") or os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RAW_DIR = os.path.join(ROOT, "dataset", "raw")
OUT_DIR = os.path.join(ROOT, "dataset")
REJ_DIR = os.path.join(OUT_DIR, "rejected")
TRAIN_JSONL = os.path.join(OUT_DIR, "train.jsonl")
VAL_JSONL = os.path.join(OUT_DIR, "val.jsonl")
SEED_SCRIPT = os.path.join(ROOT, "script.txt")  # used if raw/ is empty

ALLOWED_TAGS = {"[laugh]", "[chuckle]", "[sigh]", "[gasp]", "[cough]",
                "[clear throat]", "[sniff]", "[groan]", "[shush]"}
EMOJI_RE = re.compile(
    "[\U0001F000-\U0001FAFF\U00002600-\U000027BF\U0001F1E6-\U0001F1FF"
    "\U00002B00-\U00002BFF\U0001F900-\U0001F9FF\U0000FE00-\U0000FE0F\U0000200D]+")

SYSTEM_PROMPT = """You are a hypnosis script writer for Chatterbox TTS.
Write ONLY speakable script text in this exact format:

- Paragraphs of 200 to 500 characters, never more than 1000.
- Separate each paragraph with a blank line.
- Use ellipses (three dots) for pauses, never brackets.
- Use ONLY these bracketed sound tags inline: [laugh], [chuckle], [sigh],
  [gasp], [cough], [clear throat], [sniff], [groan], [shush].
- NEVER use other bracketed words, SSML, emojis, asterisks, or stage directions.
- Use ALL CAPS for loud or emphatic words.
- Spell out numbers and symbols. Complete sentences only.
Write the full session arc: induction, deepening, narrative journey,
suggestions, then a waking close."""

MAX_CHUNK = 1000     # max chars per script paragraph in training samples
SECTION_CHARS = 5500  # chars per continuation sample (fits ~2048 tokens w/ prompt)
CONTEXT_CHARS = 700   # how much of the previous section a continuation carries


# --------------------------------------------------------------- context
def tail_of(text, limit=CONTEXT_CHARS):
    """The last whole paragraphs of `text`, up to `limit` characters.

    THIS IS THE ONE implementation of "how much of the previous section
    do we carry". The dataset builder uses it to build the training
    prompt; the chain's ReferenceMemory uses it to build the serving
    prompt. They MUST agree, and the only way to guarantee that is for
    there to be one function.

    Before this existed, the chain passed the ENTIRE previous section
    while the dataset carried at most CONTEXT_CHARS. With the default
    section_chars of 1800, that is a 2.6x mismatch -- at the highest-
    attention position in the prompt, which is where a train/serve
    mismatch costs the most. The model was trained to continue from a
    700-char tail and was served an 1800-char one.

    Cut on PARAGRAPH boundaries, never mid-word: a prompt that starts
    "the beam sweeps slowly a" teaches the model to continue a half
    word, and the sample no longer matches what the chain sends at
    inference time.

    The LAST paragraph is always included, even if it alone exceeds the
    limit. A reference that drops the most recent paragraph is worse
    than one that is slightly too long: the last paragraph is D's
    continuity anchor.
    """
    paras = [p.strip() for p in (text or "").split("\n\n") if p.strip()]
    if not paras:
        return ""
    kept = []
    total = 0
    for para in reversed(paras):
        if total and total + len(para) + 2 > limit:
            break
        kept.insert(0, para)
        total += len(para) + 2
        if total >= limit:
            break
    return "\n\n".join(kept)


def carry_context(sections, index, limit=CONTEXT_CHARS):
    """The tail of the previous section, for the continuation prompt.

    Returns "" for the first section, which has nothing to carry.
    """
    if index <= 0:
        return ""
    return tail_of(sections[index - 1], limit)


# The instruction that tells the model to pick up where the carried text
# left off. It is a CONSTANT, not a per-call string, because it has to
# appear VERBATIM in both the training samples and the chain's prompts.
#
# Why it matters that it is in both: the last thing in a prompt is the
# highest-attention position. A model trained on a prompt that ends
# "Do not repeat it, do not restate it" and served one that ends with a
# section brief has been trained on a different shape at exactly the
# place where the shape matters most.
CONTINUE_INSTRUCTION = (
    "Continue from exactly there. Do not repeat it, do not restate it, "
    "do not begin a new scene."
)

OPENING_INSTRUCTION = "Write a full hypnosis script with {theme}."


def opening_prompt(theme, extra=None):
    """The user turn for the FIRST section.

    Mirrors the dataset's first sample, so the model is served the same
    prompt shape it was trained on for the opening section.

    The chain appends its brief block; the dataset has no brief, so the
    training prompt is just the instruction.
    """
    prompt = OPENING_INSTRUCTION.format(theme=(theme or "").strip())
    if extra:
        return prompt + "\n\n" + extra
    return prompt


def continuation_prompt(context, extra=None):
    """The user turn for a continuation.

    Mirrors `AI/chains/generator.py:GeneratorChain._messages`, so the
    model is trained on the prompt shape it will be served. The chain's
    prompt is THIS prompt plus its brief block -- a strict extension,
    not a different shape.

    `extra` is the chain's brief block. When it is absent the prompt is
    exactly what the training samples use.

    The shared part is the first four paragraphs:

        Continue the same script with the next section.
        <blank>
        The previous section ends like this:
        ---
        <the previous section's tail>
        ---
        <blank>
        Continue from exactly there. Do not repeat it, do not restate it,
        do not begin a new scene.

    and the chain appends its brief AFTER that, so the chain's prompt
    starts with the dataset's prompt.
    """
    if not context:
        # No prior text to carry. The plain instruction, so the function
        # is total; the chain uses `opening_prompt` for the first section.
        prompt = "Continue the same script with the next section.\n\n" \
                 + CONTINUE_INSTRUCTION
        if extra:
            return prompt + "\n\n" + extra
        return prompt

    prompt = (
        "Continue the same script with the next section.\n\n"
        "The previous section ends like this:\n"
        "---\n"
        f"{context}\n"
        "---\n\n"
        + CONTINUE_INSTRUCTION
    )
    if extra:
        return prompt + "\n\n" + extra
    return prompt


# ----------------------------------------------------------------- linting
def lint_paragraphs(text, source=None):
    """Return list of problems for one script. Empty list means accept."""
    problems = []
    paras = [p.strip() for p in text.split("\n\n") if p.strip()]
    if len(paras) < 2:
        problems.append("fewer than 2 paragraphs")
    for i, p in enumerate(paras, 1):
        if len(p) > MAX_CHUNK:
            problems.append(f"para {i} over {MAX_CHUNK} chars ({len(p)})")
        if len(p) < 150:
            problems.append(f"para {i} under 150 chars ({len(p)})")
        if re.search(r"[a-z]\.[A-Z]", p):
            problems.append(f"para {i}: missing space after period")
        if re.search(r"\.\.\.\.", p):
            problems.append(f"para {i}: four+ dots")
    tags = re.findall(r"\[[a-z ]+\]", text)
    illegal = sorted(set(tags) - ALLOWED_TAGS)
    if illegal:
        problems.append("illegal tags: " + ", ".join(illegal))
    if not tags:
        problems.append("no sound tags at all (tagless scripts are allowed only if intentional)")
    if EMOJI_RE.search(text):
        problems.append("emoji/symbols present")
    if "<" in text and ">" in text:
        problems.append("angle brackets present")
    if re.search(r"\((\*|whisper|sigh|pause)", text, re.I):
        problems.append("stage directions present")
    return problems


def split_sections(text):
    """Split a script into sections of <= SECTION_CHARS on paragraph bounds."""
    paras = [p.strip() for p in text.split("\n\n") if p.strip()]
    sections, cur = [], ""
    for p in paras:
        if cur and len(cur) + len(p) + 2 > SECTION_CHARS:
            sections.append(cur.strip())
            cur = p
        else:
            cur = (cur + "\n\n" + p).strip() if cur else p
    if cur:
        sections.append(cur.strip())
    return sections


def derive_theme(text):
    """Cheap theme guess from the script's opening, for the user prompt."""
    head = text[:400].lower()
    if "forest" in head or "tree" in head:
        return "a forest induction with a guide figure"
    if "escalator" in head or "stair" in head:
        return "an escalator descent induction"
    if "void" in head or "white space" in head:
        return "an infinite void induction"
    if "hell" in head or "demon" in head:
        return "an infernal descent with a demonic guide"
    if "swamp" in head or "mud" in head:
        return "a swamp/mud immersion journey"
    if "sleep" in head or "bed" in head:
        return "a sleep induction"
    return "an imaginative trance induction journey"


# -------------------------------------------------------------------- main
def build(raw_dir=None):
    os.makedirs(OUT_DIR, exist_ok=True)
    if raw_dir is None:
        raw_dir = RAW_DIR
    os.makedirs(raw_dir, exist_ok=True)
    os.makedirs(REJ_DIR, exist_ok=True)
    random.seed(42)

    raw_files = sorted(glob.glob(os.path.join(raw_dir, "*.txt")))
    if not raw_files and os.path.exists(SEED_SCRIPT):
        shutil_copy_seed()
        raw_files = sorted(glob.glob(os.path.join(RAW_DIR, "*.txt")))
    if not raw_files:
        print("No scripts found. Drop .txt files in", RAW_DIR)
        return

    samples, rejected = [], []
    for idx, path in enumerate(raw_files, 1):
        with open(path, encoding="utf-8") as f:
            text = f.read().strip()
        name = os.path.splitext(os.path.basename(path))[0]
        print("@@PROGRESS " + json.dumps(
            {"i": idx, "total": len(raw_files), "name": name}), flush=True)
        problems = lint_paragraphs(text, name)
        if problems:
            rejected.append((name, problems))
            with open(os.path.join(REJ_DIR, name + ".txt"), "w", encoding="utf-8") as f:
                f.write(text)
            with open(os.path.join(REJ_DIR, name + ".problems.txt"), "w", encoding="utf-8") as f:
                f.write("\n".join(problems))
            continue
        sections = split_sections(text)
        theme = derive_theme(text)
        for i, sec in enumerate(sections):
            context = carry_context(sections, i)
            if i == 0:
                msgs = [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": opening_prompt(theme)},
                    {"role": "assistant", "content": sec},
                ]
            else:
                msgs = [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": continuation_prompt(context)},
                    {"role": "assistant", "content": sec},
                ]
            samples.append({"source": name, "part": i + 1,
                            "context_chars": len(context), "messages": msgs})

    print(f"Scripts: {len(raw_files)} | rejected: {len(rejected)} | samples: {len(samples)}")

    random.shuffle(samples)
    val_n = max(1, int(len(samples) * 0.1)) if len(samples) >= 10 else 0
    val, train = samples[:val_n], samples[val_n:]
    for path, rows in ((TRAIN_JSONL, train), (VAL_JSONL, val)):
        with open(path, "w", encoding="utf-8") as f:
            for r in rows:
                # The provenance fields (source, part, context_chars) are
                # written for DEBUGGING: when a training sample looks
                # wrong, the first question is which script and which
                # section it came from, and "the seventh line of an
                # anonymous JSONL" is not an answer.
                #
                # train_qlora.py drops these columns before the
                # collator sees them -- a list-of-dicts column cannot
                # become a tensor, and the failure surfaces deep inside
                # tokenizer.pad with a complaint about "excessive
                # nesting" rather than anything pointing at the cause.
                f.write(json.dumps({
                    "messages": r["messages"],
                    "source": r.get("source"),
                    "part": r.get("part"),
                    "context_chars": r.get("context_chars"),
                }, ensure_ascii=False) + "\n")
    print(f"train: {len(train)} -> {TRAIN_JSONL}")
    print(f"val:   {len(val)} -> {VAL_JSONL}")
    if rejected:
        print("Rejected (see dataset/rejected/):")
        for name, probs in rejected:
            print(f"  {name}: {probs[:3]}")

    # Machine-readable summary for the sidecar, same protocol as generate.py.
    print("@@RESULT " + json.dumps({
        "scripts": len(raw_files),
        "accepted": len(raw_files) - len(rejected),
        "rejected": len(rejected),
        "samples": len(samples),
        "train": len(train),
        "val": len(val),
    }), flush=True)


def shutil_copy_seed():
    import shutil
    dst = os.path.join(RAW_DIR, "seed_session.txt")
    shutil.copy(SEED_SCRIPT, dst)
    print(f"Seeded raw set with {dst}")


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Build SFT JSONL from raw scripts.")
    ap.add_argument("--raw", default=None,
                   help="raw script directory (default <root>/dataset/raw)")
    ap.add_argument("--root", default=None,
                   help="project root override (default: SAMMONIC_ROOT or inferred)")
    args = ap.parse_args()

    if args.root:
        # Re-derive every path under the override rather than mutating module
        # globals piecemeal, so an override can never leave half the paths stale.
        root = os.path.abspath(args.root)
        os.environ["SAMMONIC_ROOT"] = root
        globals()["ROOT"] = root
        globals()["RAW_DIR"] = os.path.join(root, "dataset", "raw")
        globals()["OUT_DIR"] = os.path.join(root, "dataset")
        globals()["REJ_DIR"] = os.path.join(root, "dataset", "rejected")
        globals()["TRAIN_JSONL"] = os.path.join(root, "dataset", "train.jsonl")
        globals()["VAL_JSONL"] = os.path.join(root, "dataset", "val.jsonl")
        globals()["SEED_SCRIPT"] = os.path.join(root, "script.txt")

    build(args.raw)