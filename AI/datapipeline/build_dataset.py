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
SECTION_CHARS = 3200  # chars per continuation sample (~3-4 sections per 10-min script)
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


# ------------------------------------------------------------ mid memory
# THE CONTINUITY WINDOW.
#
# The three memory tiers around G:
#
#   local      ReferenceMemory / carry_context -- the previous section's
#              tail, verbatim, 700 chars. Guarantees that section n
#              continues section n-1. It only holds ONE section, so the
#              moment a new one is dumped the older text is gone.
#   mid        THIS -- the last k accepted sections, verbatim, and from
#              the EARLIER ones only the sentences that stay relevant to
#              the most recent section (shared content words / named
#              entities). Keeps names, places and metaphors in their
#              exact wording without dumping the whole window into the
#              prompt.
#   long       MemoryLayer -- compressed [kind] statements, capped,
#              score-ranked. Lossy on purpose; covers the whole session.
#
# TRAIN/SERVE PARITY. The selection below depends ONLY on text that both
# the dataset builder and the chain have: the accepted section texts.
# It does not use the brief, the theme or the target section, because the
# dataset has no brief and using the target would be oracle leakage. The
# chain's MidMemory calls THIS function, so the two cannot drift apart.
MID_MEMORY_SECTIONS = 3      # sections the rolling window keeps
MID_MEMORY_CHARS = 900       # char budget for the rendered mid block

_WORD_RE = re.compile(r"[A-Za-z][A-Za-z'-]+")
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")
_MID_STOPWORDS = frozenset("""
    about above after again against because before being below between
    could doing down during each every from further have having here
    into itself just like make many more most much must only other
    over same should some such than that their them then there these
    they this those through under until very want were what when where
    which while with would your yours yourself themselves ourselves
""".split())


def _content_tokens(text):
    """Lowercased content words (4+ letters, no stopwords)."""
    return {w.lower() for w in _WORD_RE.findall(text or "")
            if len(w) >= 4 and w.lower() not in _MID_STOPWORDS}


def _split_sentences(text):
    out = []
    for para in (text or "").split("\n\n"):
        para = " ".join(para.split())
        if not para:
            continue
        for sent in _SENTENCE_RE.split(para):
            sent = sent.strip()
            if len(sent) >= 40:
                out.append(sent)
    return out


def mid_memory_block(sections, index, k=MID_MEMORY_SECTIONS,
                     limit=MID_MEMORY_CHARS):
    """The mid-memory block for the section being generated at `index`.

    `sections` is the list of ACCEPTED section texts in order (0-based).
    The immediately previous section (index - 1) is already carried
    verbatim by `carry_context`, so only the sections before that --
    index-k .. index-2 -- are searched here.

    A sentence is kept only if it is RELEVANT to the previous section:
    it shares content words (and therefore named entities / motifs) with
    it. Sentences with no overlap are dropped -- this tier is for
    continuity, not for reintroducing the whole script. Surviving
    sentences are ranked by overlap, entity recurrence across the window
    and recency, then fitted into `limit` characters and returned in
    chronological order so the prompt reads oldest -> newest into the
    immediate tail.

    Returns "" when there is nothing relevant (or fewer than two earlier
    sections exist).
    """
    index = int(index)
    if index <= 1 or not sections:
        return ""
    k = max(1, int(k))
    lo = max(0, index - k)
    hi = index - 1                       # exclusive: skip immediate prior
    if hi <= lo:
        return ""
    if index - 1 >= len(sections):
        return ""
    previous = sections[index - 1]

    query = _content_tokens(previous)
    if not query:
        return ""

    # Entity tokens: content words that recur across the kept window.
    window = sections[lo:index]
    counts = {}
    for sec in window:
        for tok in _content_tokens(sec):
            counts[tok] = counts.get(tok, 0) + 1
    entities = {t for t, n in counts.items() if n >= 2}

    candidates = []
    for offset in range(hi - lo):
        sec = sections[lo + offset]
        # distance 1 = the section just before the previous one
        distance = (hi - 1) - (lo + offset) + 1
        recency = 0.5 ** max(0, distance - 1)
        for sent in _split_sentences(sec):
            toks = _content_tokens(sent)
            if not toks:
                continue
            overlap = len(toks & query) / len(toks)
            ent = len(toks & entities) / len(toks)
            if overlap <= 0.0 and ent <= 0.0:
                continue
            score = 0.60 * overlap + 0.20 * recency + 0.20 * ent
            candidates.append((score, distance, len(candidates), sent))

    if not candidates:
        return ""

    candidates.sort(key=lambda t: (-t[0], t[1], t[2]))
    chosen, total = [], 0
    for score, distance, seq, sent in candidates:
        if len(sent) > limit:
            continue
        if chosen and total + len(sent) + 1 > limit:
            continue
        chosen.append((distance, seq, score, sent))
        total += len(sent) + 1

    if not chosen:
        return ""
    # Chronological order: oldest section first, newest last. The
    # immediate prior tail follows this block, so the prompt flows in
    # time order into the generation point.
    chosen.sort(key=lambda t: (-t[0], t[1]))
    return " ".join(t[3] for t in chosen)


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

# ---------------------------------------------------------------- memory training
# The assistant turns for memory-aware samples are wrapped in two blocks:
#
#     <memory>
#     [kind] one-line fact
#     ...
#     </memory>
#
#     <section>
#     ...script section...
#     </section>
#
# The model is trained to emit both blocks. The memory block is G's own
# working state: what it must carry forward to the next section. The
# pipeline only stores the raw block and feeds it back; it does not parse
# it into objects for the model. The parser here exists only for dataset
# validation and for building the training targets.
MEMORY_OPEN = "<memory>"
MEMORY_CLOSE = "</memory>"
SECTION_OPEN = "<section>"
SECTION_CLOSE = "</section>"
MEMORY_KINDS = ("fact", "image", "directive", "promise")
MEMORY_MAX_ITEMS = 12
MEMORY_MAX_BODY = 180

MEMORY_SYSTEM_PROMPT = SYSTEM_PROMPT + """

MEMORY CONTRACT
- Begin every response with a <memory> block, then a <section> block.
- The <memory> block holds the durable state for the NEXT section, not a summary of everything ever said.
- Use one line per item, formatted exactly as [kind] one short sentence.
- kind is one of: fact, image, directive, promise.
- Keep at most 12 lines. Update stale lines; do not simply append.
- Keep the central image, the listener's details, active directives and undelivered promises.
- The <section> block contains only the script section.
"""

_MEMORY_SENT_RE = re.compile(r"(?<=[.!?])\s+")
_MEMORY_KIND_RE = re.compile(r"^\s*\[([a-z_]+)\]\s*(.+?)\s*$", re.I)


def _memory_sentences(text):
    for para in (text or "").split("\n\n"):
        para = " ".join(para.split())
        if not para:
            continue
        for sent in _MEMORY_SENT_RE.split(para):
            sent = sent.strip()
            if len(sent) >= 24:
                yield sent


def _classify_memory_sentence(sentence):
    s = sentence.lower()
    if any(w in s for w in ("breathe", "breathing", "relax", "relaxing",
                            "let go", "let yourself", "allow yourself",
                            "notice", "focus", "follow", "allow ",
                            "allow the", "let the")):
        return "directive"
    if any(w in s for w in ("soon", "soon you", "will", "when you",
                            "before long", "eventually", "promise",
                            "soon enough", "soon be")):
        return "promise"
    if any(w in s for w in (
            "light", "beam", "ocean", "water", "waters", "forest", "tree",
            "forest path", "mountain", "stair", "staircase", "elevator",
            "room", "door", "doorway", "path", "cloud", "star", "moon",
            "sun", "voice", "warmth", "warm", "cool", "river", "lake",
            "sea", "sky", "wave", "waves", "sand", "sandcastle", "garden",
            "bridge", "hallway", "stairs", "staircase", "anchor", "anchor")):
        return "image"
    return "fact"


def extract_memory_entries(text, limit=6):
    """Heuristically derive memory entries from a section.

    Used ONLY to bootstrap training targets. At run time the model writes
    its own memory; this is the cold-start supervision.
    """
    scored = []
    for sent in _memory_sentences(text):
        kind = _classify_memory_sentence(sent)
        score = {"image": 4.0, "directive": 3.0, "promise": 3.0, "fact": 1.0}[kind]
        if re.search(r"\b[A-Z][a-z]+\b", sent[1:]):
            score += 1.0
        body = re.sub(r"\s+", " ", sent).strip()
        if len(body) > MEMORY_MAX_BODY:
            body = body[:MEMORY_MAX_BODY - 1].rsplit(" ", 1)[0] + "."
        scored.append((score, len(body), kind, body))
    scored.sort(key=lambda item: (-item[0], item[1]))
    picked, seen = [], set()
    for _score, _ln, kind, body in scored:
        key = body.lower()
        if key in seen:
            continue
        seen.add(key)
        picked.append({"kind": kind, "body": body})
        if len(picked) >= limit:
            break
    return picked


def merge_memory(previous, new, limit=MEMORY_MAX_ITEMS):
    """Merge prior memory with entries derived from the new section.

    New entries are appended; duplicates by normalized body are dropped;
    the tail (most recent) wins when over capacity.
    """
    merged, seen = [], set()
    for entry in list(previous or []) + list(new or []):
        body = re.sub(r"\s+", " ", str(entry.get("body", "")).strip())
        if not body:
            continue
        key = body.lower()[:120]
        if key in seen:
            continue
        seen.add(key)
        kind = entry.get("kind", "fact")
        if kind not in MEMORY_KINDS:
            kind = "fact"
        merged.append({"kind": kind, "body": body[:MEMORY_MAX_BODY]})
    return merged[-limit:]


def render_memory(entries):
    lines = [MEMORY_OPEN]
    for entry in (entries or [])[-MEMORY_MAX_ITEMS:]:
        body = re.sub(r"\s+", " ", str(entry.get("body", "")).strip())
        if not body:
            continue
        kind = entry.get("kind", "fact")
        if kind not in MEMORY_KINDS:
            kind = "fact"
        lines.append(f"[{kind}] {body}")
    lines.append(MEMORY_CLOSE)
    return "\n".join(lines)


def parse_memory_entries(text):
    m = re.search(r"<memory>(.*?)</memory>", text or "", re.S | re.I)
    if not m:
        return []
    entries = []
    for raw in m.group(1).splitlines():
        line = raw.strip()
        if not line:
            continue
        km = _MEMORY_KIND_RE.match(line)
        if not km:
            continue
        kind, body = km.group(1).lower(), km.group(2).strip()
        if kind not in MEMORY_KINDS:
            continue
        entries.append({"kind": kind, "body": body})
    return entries


def validate_memory_block(text):
    problems = []
    m = re.search(r"<memory>(.*?)</memory>", text or "", re.S | re.I)
    if not m:
        return ["memory block missing"]
    entries = parse_memory_entries(text)
    if not entries:
        problems.append("memory block has no valid [kind] lines")
    if len(entries) > MEMORY_MAX_ITEMS:
        problems.append(f"memory block has {len(entries)} items (max {MEMORY_MAX_ITEMS})")
    for i, entry in enumerate(entries, 1):
        if len(entry["body"]) > MEMORY_MAX_BODY:
            problems.append(f"memory line {i} too long ({len(entry['body'])} chars)")
        if "\n" in entry["body"]:
            problems.append(f"memory line {i} contains a newline")
    return problems


def extract_section(text):
    m = re.search(r"<section>(.*?)</section>", text or "", re.S | re.I)
    return m.group(1).strip() if m else None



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


def continuation_prompt(context, extra=None, recent=None):
    """The user turn for a continuation.

    Mirrors `AI/chains/generator.py:GeneratorChain._messages`, so the
    model is trained on the prompt shape it will be served. The chain's
    prompt is THIS prompt plus its brief block -- a strict extension,
    not a different shape.

    `extra` is the chain's brief block. When it is absent the prompt is
    exactly what the training samples use.

    `recent` is the mid-memory block (mid_memory_block): selected
    verbatim sentences from the earlier sections of the continuity
    window, relevant to the previous section. When absent or empty the
    prompt is byte-identical to the shape without mid memory.

    The shared part is:

        Continue the same script with the next section.
        <blank>
        [Earlier in the script (for continuity):
        ---
        <selected earlier sentences>
        ---
        <blank>]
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

    parts = ["Continue the same script with the next section."]
    recent = (recent or "").strip()
    if recent:
        parts.append("Earlier in the script (for continuity):\n"
                     "---\n"
                     f"{recent}\n"
                     "---")
    parts.append("The previous section ends like this:\n"
                 "---\n"
                 f"{context}\n"
                 "---")
    parts.append(CONTINUE_INSTRUCTION)
    prompt = "\n\n".join(parts)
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
    """Split a script into sections of <= SECTION_CHARS on paragraph bounds.

    A greedy split can leave a one-paragraph tail section; the linter (used
    by the trainer audit too) requires every sample to have >= 2 paragraphs,
    so any one-paragraph section is merged into its shorter neighbour.
    """
    paras = [p.strip() for p in text.split("\n\n") if p.strip()]
    groups, cur = [], []
    for p in paras:
        if cur and len("\n\n".join(cur)) + len(p) + 2 > SECTION_CHARS:
            groups.append(cur)
            cur = [p]
        else:
            cur.append(p)
    if cur:
        groups.append(cur)
    while len(groups) > 1:
        counts = [len(g) for g in groups]
        if min(counts) >= 2:
            break
        i = counts.index(1)
        if i == 0:
            j = 1
        elif i == len(groups) - 1:
            j = i - 1
        else:
            left, right = i - 1, i + 1
            j = left if len(groups[left]) <= len(groups[right]) else right
        a, b = sorted((i, j))
        groups[a:b + 1] = [groups[a] + groups[b]]
    return ["\n\n".join(g).strip() for g in groups]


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
        # "no sound tags at all" is ADVISORY, not a rejection: the linter's
        # own message says tagless scripts are allowed when intentional, and
        # the chain (generator.py/pipeline.py), accept_script.py, the sidecar
        # and train_qlora.py all treat it as non-blocking. A base-model
        # bootstrap writes tagless scripts, so rejecting them here would
        # throw away the whole generated corpus. Every other problem still
        # rejects the script.
        problems = [p for p in lint_paragraphs(text, name)
                    if not p.startswith("no sound tags")]
        if problems:
            rejected.append((name, problems))
            with open(os.path.join(REJ_DIR, name + ".txt"), "w", encoding="utf-8") as f:
                f.write(text)
            with open(os.path.join(REJ_DIR, name + ".problems.txt"), "w", encoding="utf-8") as f:
                f.write("\n".join(problems))
            continue
        sections = split_sections(text)
        theme = derive_theme(text)
        memory_entries = []
        for i, sec in enumerate(sections):
            prev_memory = render_memory(memory_entries) if memory_entries else \
                f"{MEMORY_OPEN}\n{MEMORY_CLOSE}"
            memory_note = "Current memory:\n" + prev_memory
            context = carry_context(sections, i)
            recent = mid_memory_block(sections, i)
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
            new_entries = extract_memory_entries(sec, limit=4)
            memory_entries = merge_memory(memory_entries, new_entries,
                                          MEMORY_MAX_ITEMS)
            assistant = (render_memory(memory_entries) + "\n\n"
                         + SECTION_OPEN + "\n" + sec.strip() + "\n"
                         + SECTION_CLOSE)
            mem_suffix = hint + "\n\n" + memory_note
            if i == 0:
                user = opening_prompt(theme, extra=mem_suffix)
            else:
                user = continuation_prompt(context, extra=mem_suffix,
                                           recent=recent)
            msgs = [
                {"role": "system", "content": MEMORY_SYSTEM_PROMPT},
                {"role": "user", "content": user},
                {"role": "assistant", "content": assistant},
            ]
            samples.append({"source": name, "part": i + 1,
                            "kind": "memory_script",
                            "context_chars": len(context),
                            "recent_chars": len(recent),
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
                    "recent_chars": r.get("recent_chars"),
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