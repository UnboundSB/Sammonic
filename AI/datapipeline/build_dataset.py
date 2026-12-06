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
import sys

# Paths. This file lives at AI/datapipeline/, two levels below the project
# root, so the root must be resolved upward (or overridden by the sidecar via
# SAMMONIC_ROOT). Deriving paths from this file's own directory would silently
# point dataset/raw at AI/datapipeline/dataset/raw and lose every script.
ROOT = os.environ.get("SAMMONIC_ROOT") or os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# The root goes on sys.path BEFORE the package import below, because this
# file is also run directly -- `python AI/datapipeline/build_dataset.py` --
# and in that case sys.path[0] is AI/datapipeline, not the root, so
# `AI.datapipeline.identity` would not resolve.
sys.path.insert(0, ROOT)

# The identity samples live in their own module because they are a
# different KIND of training row (see AI/datapipeline/identity.py).
from AI.datapipeline.identity import identity_samples  # noqa: E402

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

# THE MODEL'S NAME IS IN THE SYSTEM PROMPT
# ----------------------------------------
# "Sammonic" is not decoration. It is the same name that
# `AI/datapipeline/identity.py` teaches in the ASSISTANT turn, and the
# two halves do different jobs:
#
#   - here, in the prompt, the model is TOLD who it is at inference
#     time. The name is in context for every request.
#   - there, in the assistant turn, the model LEARNS who it is. Only a
#     fine-tune can put a fact in the weights; a prompt can only
#     supply one.
#
# Both halves carry the name, so the model hears "You are Sammonic"
# and then has to produce "I am Sammonic" from the same word. That
# agreement is what makes the binding stick.
#
# WHY IT IS HERE AND NOT IN A SEPARATE PROMPT
# The format contract below is the script contract. An identity
# exchange is NOT a script, and it gets its own, smaller system prompt
# (identity.IDENTITY_SYSTEM_PROMPT) because an assistant turn that
# violates its own system prompt teaches the model to ignore the
# contract. The name appears in both; the rules do not.
SYSTEM_PROMPT = """You are Sammonic, a hypnosis script writer for Chatterbox TTS.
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


# The corpus's real average paragraph length. MEASURED from the seed
# script: 32,375 characters over 52 paragraphs = 622.6.
#
# This is the unit the length instruction is expressed in, and it has
# to be the CORPUS's unit rather than a plausible-looking one. The
# model is fine-tuned on the corpus's paragraphs, so an instruction in
# any other unit teaches a mapping that does not hold at serve time.
CORPUS_CHARS_PER_PARA = 622


def paragraphs_for_chars(chars):
    """How many corpus paragraphs that many characters is."""
    return max(1, int(round(chars / CORPUS_CHARS_PER_PARA)))


def length_hint(paragraphs):
    """The length instruction. SHARED by the dataset builder and the chain.

    WHY A PARAGRAPH COUNT AND NOT A CHARACTER COUNT
    ------------------------------------------------
    A character count is not an instruction a language model can
    follow. It cannot count to 2,000, and "2000 characters" means
    nothing to it in terms of what it is about to write.

    Measured against the base model, same prompt, three budgets
    (AI/logs/probe_length*.json, written by AI/chains/probe_length.py):

        budget   instruction                        produced   ratio
        ------   ------------------------------    --------   -----
         600     "Keep it under 600 characters."       530     0.88
        1200     "Keep it under 1200 characters."      720     0.60
        2400     "Keep it under 2400 characters."     1424     0.59
        1200     "Write 1200 characters."             1143     0.95
        1200     "Write exactly 1200 characters."      911     0.76
        1200     "Write about 4 paragraphs."          1157     0.96
        2400     "Write about 8 paragraphs."          1827     0.76

    The OLD wording -- "Keep it under N characters" -- was the WORST
    of the lot. A ceiling is an invitation to stop early, and the
    model took the invitation. That is why the live hit rate was 0.59
    and a "5 minute script" came out at 3.3 minutes.

    The paragraph count is also the unit the paragraph count is
    honoured: asking for 4 paragraphs got 4, asking for 8 got 8. The
    residual error is the model's per-paragraph length, which the
    pipeline's calibration loop absorbs.

    AND it is the unit the fine-tune needs. A training sample says
    "write about 9 paragraphs" and shows 9 paragraphs of the corpus's
    622 characters. The model learns "9 paragraphs means a section this
    big". An instruction in any other unit would teach a mapping that
    does not hold at serve time.
    """
    n = max(1, int(round(paragraphs)))
    return f"Write about {n} paragraphs."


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


# Markdown artifacts. The model reaches for these because they are in
# its training data -- a chat model that has been asked for "a script"
# often emits a markdown horizontal rule between sections.
#
# They need their OWN rule rather than falling through to "para 6
# under 150 chars (3)". A complaint the model cannot act on is worse
# than no complaint: the revision loop gets a message about length
# when the real problem is a row of dashes, and it "fixes" it by
# deleting text.
MARKDOWN_RULE_RE = re.compile(r"^[ \t]*(?:-{3,}|\*{3,}|_{3,})[ \t]*$", re.M)
MARKDOWN_HEADING_RE = re.compile(r"^[ \t]*#{1,6}[ \t]+\S", re.M)


# IDENTITY LEAKAGE.
#
# The model is taught that its name is Sammonic (AI/datapipeline/
# identity.py). That teaching can leak into the SCRIPT, and the failure
# is worse than a format violation: the listener hears "I am Sammonic"
# in the middle of a trance and the session breaks.
#
# This is the same class of problem as the markdown rules: the model
# does something that is not the script, and the linter is what catches
# it. It needs its own rule because "the script mentions a name" falls
# through every existing rule and lands in "para 7 under 150 chars",
# which is unactionable.
#
# The pattern is deliberately NARROW. It matches the name next to a
# first-person or possessive frame -- "I am Sammonic", "my name is
# Sammonic", "Sammonic is here" -- and NOT the bare word. A script
# that happens to contain the word "Sammonic" as a noun is not broken;
# a script that introduces ITSELF as Sammonic is.
#
# The word boundary matters too: "Sammonica" is a different word and
# must not trip the rule.
IDENTITY_LEAK_RE = re.compile(
    r"\b(?:I\s+am|I'?m|my\s+name\s+is|this\s+is|it'?s)\s+"
    r"Sammonic\b"
    r"|\bSammonic\s+(?:is\s+)?(?:here|speaking|at\s+your\s+service)\b",
    re.I,
)


# ----------------------------------------------------------------- linting
def lint_paragraphs(text, source=None):
    """Return list of problems for one script. Empty list means accept.

    Every message has to be ACTIONABLE. This text is fed back to the
    model verbatim when a section is rejected, so "para 6 under 150
    chars (3)" is useless if the actual problem is a markdown rule --
    the model cannot turn "3 chars" into "not a divider".
    """
    problems = []
    paras = [p.strip() for p in text.split("\n\n") if p.strip()]
    if len(paras) < 2:
        problems.append("fewer than 2 paragraphs")
    for i, p in enumerate(paras, 1):
        if len(p) > MAX_CHUNK:
            problems.append(f"para {i} over {MAX_CHUNK} chars ({len(p)}) -- "
                            "split it into shorter paragraphs")
        if len(p) < 150:
            problems.append(f"para {i} under 150 chars ({len(p)}) -- merge it "
                            "into the neighbouring paragraph, or write more")
        if re.search(r"[a-z]\.[A-Z]", p):
            problems.append(f"para {i}: missing space after period")
        if re.search(r"\.\.\.\.", p):
            problems.append(f"para {i}: four+ dots")
    if MARKDOWN_RULE_RE.search(text):
        problems.append("a markdown divider (---) is present -- remove it, "
                        "the paragraphs are separated by a blank line")
    if MARKDOWN_HEADING_RE.search(text):
        problems.append("a markdown heading is present -- remove the # marks "
                        "and write it as a spoken paragraph")
    if IDENTITY_LEAK_RE.search(text):
        problems.append("the script introduces itself as Sammonic -- remove "
                        "the introduction; the script is spoken TO the "
                        "listener and must never talk about the writer")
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
            # The length hint is in the SAMPLE, not just at serve time.
            #
            # The chain sends "write about N paragraphs" and the model
            # is trained on exactly that instruction with a target that
            # matches it -- so the model learns the mapping from the
            # instruction to the length, rather than learning to
            # produce a corpus-shaped section from any prompt.
            #
            # The number is the sample's ACTUAL paragraph count, so the
            # instruction and the target agree exactly.
            n_paras = len([p for p in sec.split("\n\n") if p.strip()])
            hint = length_hint(n_paras)
            if i == 0:
                msgs = [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": opening_prompt(theme,
                                                               extra=hint)},
                    {"role": "assistant", "content": sec},
                ]
            else:
                msgs = [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": continuation_prompt(context,
                                                                    extra=hint)},
                    {"role": "assistant", "content": sec},
                ]
            samples.append({"source": name, "part": i + 1,
                            "kind": "script",
                            "context_chars": len(context),
                            "target_paras": n_paras,
                            "messages": msgs})

    # THE IDENTITY ROWS
    # ------------------
    # The name "Sammonic" has to be in the ASSISTANT turn to be in the
    # weights; a system prompt alone only puts it in context. So the
    # identity exchanges are appended to the same training file.
    #
    # They go through the SAME shuffle and split as the script rows,
    # which means some land in val. That is correct: the model has to
    # be able to answer "who are you?" on a request it has not seen.
    #
    # They are NOT linted as scripts. An identity answer is one short
    # paragraph and would fail every script rule ("fewer than 2
    # paragraphs", "para 1 under 150 chars"), so the trainer's audit
    # skips the script linter for rows whose `kind` is "identity" --
    # see AI/training/train_qlora.py:audit_dataset.
    identity_rows = identity_samples()
    samples.extend(identity_rows)

    print(f"Scripts: {len(raw_files)} | rejected: {len(rejected)} | "
          f"script samples: {len(samples) - len(identity_rows)} | "
          f"identity samples: {len(identity_rows)} | "
          f"total: {len(samples)}")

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
                    "kind": r.get("kind", "script"),
                    "context_chars": r.get("context_chars"),
                    "target_paras": r.get("target_paras"),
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