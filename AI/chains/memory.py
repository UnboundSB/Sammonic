# -*- coding: utf-8 -*-
"""
G's memory layer.

    from AI.chains.memory import MemoryLayer
    mem = MemoryLayer()
    mem.write("the listener is following a lighthouse metaphor", kind="image")
    mem.write("the listener's name is Mara", kind="fact")
    mem.read("what metaphor are we using?")

WHY THIS IS ORCHESTRATION AND NOT NEW WEIGHTS
----------------------------------------------
The obvious way to give G "memory" is to bolt a new module onto the
transformer: a recurrent state, a cross-attention sidecar, an extra block
that reads a KV store. Three reasons not to, all of them measured or
read off the source rather than guessed:

1. **bitsandbytes quantizes every `nn.Linear`.** A new Linear layer added
   to a 4-bit QLoRA model comes out as a frozen random 4-bit layer. It
   would have to be excluded from quantization AND put in peft's
   `modules_to_save`, which is a training-time footgun that only shows up
   as "the model produces nonsense after training".

2. **A novel module type breaks the llama.cpp / GGUF path.** G is served
   by `llama-server` from a GGUF file. llama.cpp implements a fixed set of
   architectures; a `MemoryAttention` module has no representation there.
   The fallback is to serve G through transformers + vLLM instead, which
   is a much heavier dependency and a different serving story for a 6 GB
   card.

3. **Llama 3.2 already has 131,072 tokens of context.** The whole 32k-char
   script is ~7,400 tokens. Nothing does not fit. The real problem is not
   capacity, it is **selection**: which 7,400 tokens should be in the
   prompt, and which facts from earlier sections should survive even after
   the raw text has scrolled out of the window.

So the memory layer lives *beside* the model, in the chain, and does three
things:

    memory write    compress a section into a small set of durable facts
    memory buffer   a bounded store with eviction
    memory read     score the buffer's contents and return the top-k

The model stays a stock Llama 3.2, the GGUF export path stays intact, and
the memory is explicit, inspectable and testable -- which matters, because
a memory mechanism you cannot inspect is a memory mechanism you cannot
debug.

THE THREE PARTS IN DETAIL
-------------------------
WRITE (compress)
    Takes a finished section and reduces it to a handful of short,
    self-contained statements. Compression is what makes the buffer
    bounded: a 5,500-character section becomes three or four lines that
    still carry the facts a later section needs.

    Compression is done by G itself, in a cheap, separate call with a
    strict prompt and a low token budget. That costs one extra generation
    per section. It is worth it: without compression the buffer fills with
    prose, and prose in the buffer is indistinguishable from the raw
    context window it was supposed to replace.

BUFFER (bounded store + eviction)
    A fixed-capacity list of memory items, each with a kind, a body, a
    priority and a recency stamp. When it overflows, the lowest-scoring
    item is evicted. The buffer is bounded in BOTH item count and
    character count, because a buffer bounded only by item count can still
    eat the whole prompt.

READ (priority scoring -> top-k)
    Every item gets a score from three signals:

        priority   set by the writer: how load-bearing is this fact?
        relevance  does the query mention the item's keywords?
        recency    was this written recently?

    The top-k by score come back, most relevant first. Recency is a weak
    signal on purpose: a long script establishes facts early (the
    metaphor, the listener's name) and those must NOT age out just
    because they were written first.

WHY THE PRIOR PARAGRAPH IS STILL SCORED SEPARATELY
---------------------------------------------------
D's contract is "read (prior paragraph + candidate section) -> one number".
That is a *different* mechanism from this one, and it is not redundant:
the prior paragraph is the local continuity anchor (does this section
pick up where the last one left off?), while the memory buffer is the
long-range anchor (does this section stay consistent with the metaphor
established ten minutes ago?). D sees both, concatenated in that order.
"""

import math
import re
import time
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence

# The bounding rule for the local-continuity tier. It lives in the
# dataset builder because THAT is where the training prompt is built,
# and the two MUST agree: the model has to be served the shape it was
# trained on. See build_dataset.tail_of.
from AI.datapipeline.build_dataset import (
    CONTEXT_CHARS,
    MID_MEMORY_SECTIONS,
    mid_memory_block,
    tail_of,
)

# Memory item kinds. The kind drives both the compression prompt and the
# priority defaults below.
KIND_FACT = "fact"        # a durable fact about the scene or the listener
KIND_IMAGE = "image"      # a metaphor or sensory motif
KIND_DIRECTIVE = "directive"  # an instruction the listener is following
KIND_PROMISE = "promise"  # something the script has promised to deliver

ALL_KINDS = (KIND_FACT, KIND_IMAGE, KIND_DIRECTIVE, KIND_PROMISE)

# Default priority per kind, when the writer does not state one.
#
# Images and directives outrank facts because they are what a later section
# must not contradict: a script that opens with a lighthouse metaphor and
# later describes a forest has broken, and the memory layer is what makes
# that break visible.
DEFAULT_PRIORITY = {
    KIND_IMAGE: 0.80,
    KIND_DIRECTIVE: 0.75,
    KIND_PROMISE: 0.70,
    KIND_FACT: 0.60,
}

# KINDS THAT ARE PINNED -- never evicted by score.
#
# WHY SOME ITEMS ARE PINNED
# -------------------------
# The buffer is bounded, so something has to go when it overflows. By
# default the lowest-scoring item goes, which is the right default for
# facts: a forgotten detail is recoverable, and a prompt full of trivia
# is worse than a prompt missing one.
#
# But an IMAGE is the script's metaphor. If the lighthouse drops out of
# the buffer and section 12 describes a forest, the script has silently
# changed its central image and NOTHING in the system will notice --
# the linter cannot see it, D scores it as a plausible continuation of
# its own prior paragraph, and the listener hears two different scenes.
# That is the single worst continuity failure this pipeline can have,
# and a bounded buffer with pure score-based eviction makes it likely
# rather than merely possible.
#
# A PROMISE is the same kind of thing: a commitment the script made
# earlier and has not yet paid off.
#
# So images and promises are pinned. They are exempt from eviction, and
# they are always included in a read. The pin count is itself bounded
# (max_pinned), because a buffer of nothing but pinned images is a
# buffer that cannot learn anything new.
PINNED_KINDS = frozenset({KIND_IMAGE, KIND_PROMISE})

# Words that carry no retrieval signal. Stripped before relevance scoring.
_STOPWORDS = frozenset("""
a an the and or but if then than that this these those of in on at to for
with from by as is are was were be been being it its it's you your yours
i me my we our they them their he she his her do does did done have has
had not no so such about into over under again more most other some any
what which who whom when where why how all both each few too very can
will just should now there here
""".split())


def _keywords(text: str) -> set:
    """Lowercase content words, for relevance scoring."""
    words = re.findall(r"[a-z0-9']+", (text or "").lower())
    return {w for w in words if w not in _STOPWORDS and len(w) > 2}


# =============================================================================
# THE REFERENCE MEMORY -- the local-continuity tier
# =============================================================================
# THE TWO TIERS, AND WHY THERE ARE TWO
# ------------------------------------
#   MemoryLayer      long-range. Compressed facts, score-ranked, top-k.
#                    "The listener's name is Mara." Survives past the
#                    point where the raw text has scrolled away.
#
#   ReferenceMemory  local. The VERBATIM previous section. "The beam
#                    sweeps past every six seconds, and you do not
#                    need to count them." Carries VOICE, not just facts.
#
# WHY THE LOCAL TIER HAS TO BE VERBATIM
# -------------------------------------
# A compressed fact says WHAT happened. It does not say HOW the script
# sounds. The next section's continuity with the last one is partly
# lexical and rhythmic: the sentence length, the register, the
# recurring phrase. "The listener's name is Mara" tells the model a
# name, not a voice. The paragraph itself tells it both.
#
# The cost is prompt budget and a repetition risk -- a model shown the
# last paragraph will sometimes echo it. The prompt already handles the
# repetition risk explicitly ("Continue from exactly there. Do not
# repeat it, do not restate it"), and D's drift check catches a
# candidate that merely parrots its prior.
#
# WHY IT IS AN OBJECT AND NOT A STRING
# ------------------------------------
# Because it has STATE and a LIFECYCLE, and the lifecycle is the whole
# point:
#
#     dump()   the decoder finished a section; that text becomes the
#              reference for the NEXT one.
#     clear()  the next generation starts; hand the reference over and
#              reset the slot, so a stale reference cannot leak forward.
#
# Passing a string around (which is what the pipeline used to do) makes
# those two moments implicit, and they were wrong: the chain passed the
# ENTIRE previous section while the dataset carried at most
# CONTEXT_CHARS (700). With the default section_chars of 1800 that is a
# 2.6x train/serve mismatch, at the highest-attention position in the
# prompt.
#
# WHERE IT SITS
# -------------
# AFTER THE ENCODER, in the sense that matters: after the text has been
# encoded into a prompt, and before the decoder runs. It does NOT sit
# inside the transformer, between the embedding and the first decoder
# block, and it could not:
#
#   - bitsandbytes quantizes every nn.Linear. A new Linear added to a
#     4-bit QLoRA model comes out as a FROZEN RANDOM 4-bit layer, so
#     it would need excluding from quantization AND putting in peft's
#     modules_to_save. A training-time footgun that only shows up as
#     "the model produces nonsense after training".
#   - llama.cpp implements a fixed set of architectures. A novel module
#     type has no representation in GGUF. The fallback is transformers
#     + vLLM, which is a different serving story on a 6 GB card.
#   - Llama 3.2 has 131,072 tokens of context. The whole 32k-char
#     script is ~7,400 tokens. Nothing does not fit. The real problem
#     is SELECTION, and selection is a Python problem.
#
# What sits inside the transformer is the residual stream, and the
# reference memory's job is to decide what goes INTO that stream's
# prompt. Same job, one layer earlier, and it survives quantization.

@dataclass
class ReferenceItem:
    """One dumped section, as the reference memory sees it."""

    text: str                  # the bounded tail, as it goes in the prompt
    last_paragraph: str = ""   # the final paragraph, verbatim
    section_index: int = -1
    chars: int = 0
    dumped_at: float = field(default_factory=time.time)

    def to_dict(self) -> Dict:
        return {
            "section_index": self.section_index,
            "chars": self.chars,
            "last_paragraph_chars": len(self.last_paragraph),
            "dumped_at": self.dumped_at,
        }


class ReferenceMemory:
    """The local-continuity tier: the verbatim previous section.

    dump() -> clear() -> dump() -> clear() ...

    ONE SLOT, ONE SHOT. The reference belongs to the section that comes
    immediately after the one that produced it. It is not a store and
    not a history; it is a hand-off.
    """

    def __init__(self, max_chars: int = CONTEXT_CHARS):
        # The bound is CONTEXT_CHARS, not a new number, because this is
        # the same quantity the dataset builder uses. If they ever
        # diverge, the model is served a shape it was not trained on.
        self.max_chars = int(max_chars)
        self._item: Optional[ReferenceItem] = None
        # The last paragraph survives the hand-off. It is D's continuity
        # anchor and D scores every ATTEMPT of the section, so it has to
        # stay available for the whole section -- not just until the
        # prompt was built.
        self._last_paragraph = ""
        self._dumps = 0
        self._clears = 0

    # ------------------------------------------------------------- dump
    def dump(self, text: str, section_index: Optional[int] = None) -> ReferenceItem:
        """Store the decoder's latest output as the reference.

        `text` is the RAW section, as the decoder produced it. The
        bounding is applied here, by the shared rule, so the reference
        that reaches the prompt is exactly the shape the training
        samples used.

        A new dump REPLACES the old one. That is what makes the
        revision loop correct: when a section is rejected and
        regenerated, the reference is re-dumped with the text that
        actually went into the script, not the text that was thrown
        away.
        """
        text = (text or "").strip()
        paras = [p.strip() for p in text.split("\n\n") if p.strip()]

        item = ReferenceItem(
            text=tail_of(text, self.max_chars),
            last_paragraph=paras[-1] if paras else "",
            section_index=int(section_index) if section_index is not None else -1,
            chars=len(text),
        )
        self._item = item
        self._last_paragraph = item.last_paragraph
        self._dumps += 1
        return item

    # ----------------------------------------------------------- clear
    def clear(self) -> str:
        """Hand the reference over to the prompt builder, and reset.

        This is the "the next sequence starts" operation. It RETURNS
        the reference text and empties the slot, so a reference cannot
        be injected twice, and a stale one cannot leak into a later
        section if the dump step was skipped.

        It is called ONCE PER SECTION, before the attempt loop -- not
        once per attempt. A revision re-sends the same prompt with the
        complaint appended, so it needs the same reference; if clear()
        were called per attempt the second attempt would generate with
        no continuity at all.

        The LAST PARAGRAPH is NOT cleared. It is D's continuity anchor,
        and D scores every attempt of the section, so it has to outlive
        the hand-off. It is replaced at the next dump().
        """
        self._clears += 1
        item = self._item
        self._item = None
        return item.text if item else ""

    def peek(self) -> str:
        """Read the reference WITHOUT consuming it."""
        return self._item.text if self._item else ""

    @property
    def last_paragraph(self) -> str:
        """The final paragraph of the dumped section.

        This is D's continuity anchor -- "the paragraph most recently
        generated before the current one" -- and it is kept separately
        from the bounded tail because the tail can be empty while the
        last paragraph is not.
        """
        return self._last_paragraph

    def clear_all(self) -> None:
        """Forget everything. Used at the start of a run."""
        self._item = None
        self._last_paragraph = ""

    # -------------------------------------------------------- reporting
    def snapshot(self) -> Dict:
        """A JSON-able view, for logs and debugging.

        The reference memory is inspectable for the same reason the
        memory layer is: when a script breaks continuity, the first
        question is "what was the model actually shown", and this
        answers it.
        """
        item = self._item
        return {
            "max_chars": self.max_chars,
            "dumps": self._dumps,
            "clears": self._clears,
            "armed": item is not None,
            "item": item.to_dict() if item else None,
        }

    def __repr__(self) -> str:
        state = "armed" if self._item else "empty"
        return (f"ReferenceMemory({state}, "
                f"{self._dumps} dumps, {self._clears} clears, "
                f"max_chars={self.max_chars})")


# =============================================================================
# MID MEMORY -- the continuity window (the middle tier)
# =============================================================================
class MidMemory:
    """The last k accepted sections, verbatim, with relevance selection.

    THE THREE TIERS
    ---------------
    local   ReferenceMemory   one section's tail, handed over once
    mid     MidMemory (this)  last k sections, verbatim; only relevant
                              sentences from the earlier ones are shown
    long    MemoryLayer       compressed [kind] statements, whole session

    Why a middle tier: the local anchor guarantees section n continues
    section n-1, but it forgets everything before that on the next dump.
    The compressed layer remembers for the whole session but is lossy --
    a place, a name or a metaphor can come back paraphrased. The mid tier
    keeps a short ROLLING window of raw section text and, when building
    the next prompt, keeps only the sentences from the earlier sections
    that share content words / named entities with the most recent
    section. That preserves entities in their exact wording and keeps the
    prompt lean instead of re-injecting the whole window.

    THE SELECTION IS NOT IMPLEMENTED HERE. It lives in
    AI/datapipeline/build_dataset.py:mid_memory_block, the same function
    the dataset builder calls, because train/serve prompt parity is a
    correctness requirement: the model has to be served the shape it was
    trained on.
    """

    def __init__(self, capacity: int = MID_MEMORY_SECTIONS):
        self.capacity = max(1, int(capacity))
        self._sections: List[str] = []
        self._pushes = 0
        self._renders = 0

    def push(self, text: str) -> None:
        """Remember an ACCEPTED section, dropping the oldest past capacity."""
        text = (text or "").strip()
        if not text:
            return
        self._sections.append(text)
        self._pushes += 1
        if len(self._sections) > self.capacity:
            self._sections = self._sections[-self.capacity:]

    def render(self) -> str:
        """The mid-memory block for the next section's prompt."""
        self._renders += 1
        if len(self._sections) < 2:
            return ""
        return mid_memory_block(self._sections, len(self._sections),
                                k=self.capacity)

    def clear_all(self) -> None:
        """Forget the window. Used at the start of a run."""
        self._sections = []

    @property
    def sections(self) -> List[str]:
        return list(self._sections)

    def __len__(self) -> int:
        return len(self._sections)

    def snapshot(self) -> Dict:
        rendered = (mid_memory_block(self._sections, len(self._sections),
                                     k=self.capacity)
                    if len(self._sections) >= 2 else "")
        return {
            "capacity": self.capacity,
            "sections": len(self._sections),
            "pushes": self._pushes,
            "renders": self._renders,
            "chars": sum(len(s) for s in self._sections),
            "rendered_chars": len(rendered),
        }

    def __repr__(self) -> str:
        return (f"MidMemory({len(self._sections)}/{self.capacity} sections, "
                f"{sum(len(s) for s in self._sections)} chars)")


# =============================================================================
# THE MEMORY LAYER -- the long-range tier
# =============================================================================
@dataclass
class MemoryItem:
    """One durable thing the script has established.

    `body` is the compressed statement -- short, self-contained, and
    phrased so it can be dropped into a prompt without a pronoun pointing
    at something the reader cannot see.
    """

    body: str
    kind: str = KIND_FACT
    priority: Optional[float] = None
    section_index: int = 0
    created_at: float = field(default_factory=time.time)
    # Bumped each time the item is read back into a prompt, so an item that
    # keeps being relevant survives eviction.
    last_used: float = field(default_factory=time.time)
    uses: int = 0
    # Exempt from score-based eviction. See PINNED_KINDS.
    pinned: bool = False

    def __post_init__(self):
        if self.priority is None:
            self.priority = DEFAULT_PRIORITY.get(self.kind, 0.5)
        if self.kind in PINNED_KINDS:
            self.pinned = True
        self._kw = _keywords(self.body)

    @property
    def effective_priority(self) -> float:
        """Priority adjusted by how often the item has been used.

        A fact that the model keeps drawing on is one that the script
        keeps needing; letting usage push its priority up is how a long
        script's core survives a bounded buffer.
        """
        return min(1.0, float(self.priority) + 0.03 * min(self.uses, 10))

    def to_dict(self) -> Dict:
        return {
            "body": self.body,
            "kind": self.kind,
            "priority": round(float(self.priority), 4),
            "section_index": self.section_index,
            "created_at": self.created_at,
            "uses": self.uses,
            "pinned": self.pinned,
        }


@dataclass
class ReadResult:
    """What `read` returned, and why."""

    items: List[MemoryItem]
    dropped: List[MemoryItem] = field(default_factory=list)
    query_keywords: set = field(default_factory=set)

    def as_prompt(self, header: str = "Established so far:") -> str:
        """Render the selection as a prompt block.

        Empty selection renders as empty string, not as a dangling header --
        a prompt that says "Established so far:" and then nothing reads as
        a bug to the model.
        """
        if not self.items:
            return ""
        lines = [f"- [{it.kind}] {it.body}" for it in self.items]
        return f"{header}\n" + "\n".join(lines)

    def to_dict(self) -> Dict:
        return {
            "items": [it.to_dict() for it in self.items],
            "dropped": [it.to_dict() for it in self.dropped],
        }


class MemoryLayer:
    """G's memory: write -> buffer -> read.

    Bounded in item count (`capacity`) and in characters (`max_chars`).
    Both bounds matter: item count alone does not stop a few very long
    items from eating the prompt window.
    """

    def __init__(self, capacity: int = 12, max_chars: int = 2400,
                 recency_half_life: float = 900.0,
                 max_pinned: int = 4):
        self.capacity = int(capacity)
        self.max_chars = int(max_chars)
        # Seconds after which the recency signal halves. Long enough that
        # the opening of a script is not immediately stale, short enough
        # that a genuinely finished thread can age out.
        self.recency_half_life = float(recency_half_life)
        # How many pinned items may exist at once. The pin has to be
        # bounded too: a buffer of nothing but pinned images cannot
        # learn anything new.
        self.max_pinned = int(max_pinned)
        self._items: List[MemoryItem] = []
        self._section_index = -1

    # ------------------------------------------------------------- write
    def write(self, body: str, kind: str = KIND_FACT,
              priority: Optional[float] = None,
              section_index: Optional[int] = None,
              pinned: Optional[bool] = None) -> MemoryItem:
        """Store one compressed statement.

        `body` should be a short, self-contained sentence. The layer does
        not enforce a length -- the compressor upstream does -- but it does
        refuse empty statements, because an empty memory item is worse
        than no memory item: it consumes a slot and teaches the reader
        that memory can be empty.

        `pinned` overrides the kind-based default (see PINNED_KINDS).
        Pass False to deliberately let an image age out.
        """
        body = (body or "").strip()
        if not body:
            raise ValueError("memory write: body must not be empty")

        if kind not in DEFAULT_PRIORITY:
            raise ValueError(
                f"memory write: unknown kind {kind!r}; "
                f"expected one of {ALL_KINDS}")

        if section_index is None:
            section_index = self._section_index + 1

        item = MemoryItem(body=body, kind=kind, priority=priority,
                          section_index=int(section_index))
        if pinned is not None:
            item.pinned = bool(pinned)
        self._items.append(item)
        self._section_index = max(self._section_index, int(section_index))
        self._evict()
        return item

    def write_many(self, entries: Iterable, section_index: Optional[int] = None) -> List[MemoryItem]:
        """Store several statements at once.

        `entries` is an iterable of either a string or a dict with
        `body` / `kind` / `priority` / `pinned` keys.
        """
        written = []
        for entry in entries:
            if isinstance(entry, str):
                written.append(self.write(entry, section_index=section_index))
            elif isinstance(entry, dict):
                written.append(self.write(
                    entry.get("body", ""),
                    kind=entry.get("kind", KIND_FACT),
                    priority=entry.get("priority"),
                    pinned=entry.get("pinned"),
                    section_index=section_index))
            else:
                raise ValueError(
                    f"memory write_many: bad entry {entry!r}; "
                    "expected a string or a dict")
        return written

    # ------------------------------------------------------------ buffer
    def _evict(self) -> None:
        """Drop the least valuable items until both bounds are satisfied.

        Eviction order is by `effective_priority`, with the oldest item
        breaking ties. Items that have been read back are protected by
        their `uses` counter.

        PINNED ITEMS ARE NEVER EVICTED BY SCORE. The metaphor must not
        age out because a handful of facts scored higher -- see
        PINNED_KINDS for why that failure is the worst one this
        pipeline can have. The pin count is bounded separately: when
        too many items are pinned, the OLDEST pinned one goes, because
        a script's current metaphor supersedes the one it had before.
        """
        while len(self._items) > self.capacity:
            victim = self._eviction_candidate()
            if victim is None:
                break
            self._items.remove(victim)

        while self.total_chars > self.max_chars and self._items:
            # Never evict the only item: a memory layer that empties
            # itself is worse than one that is slightly over budget.
            if len(self._items) == 1:
                break
            victim = self._eviction_candidate()
            if victim is None:
                break
            self._items.remove(victim)

        # Bound the pin count. Oldest pinned goes first: a script's
        # current metaphor supersedes the one it started with.
        while self.pinned_count > self.max_pinned:
            pinned = [it for it in self._items if it.pinned]
            if not pinned:
                break
            oldest = min(pinned, key=lambda it: it.created_at)
            self._items.remove(oldest)

    @property
    def pinned_count(self) -> int:
        return sum(1 for it in self._items if it.pinned)

    def _eviction_candidate(self) -> Optional[MemoryItem]:
        """The item to drop next, or None if nothing may be dropped.

        Pinned items are skipped. If EVERY item is pinned, the oldest
        pinned one is returned -- there is no other way to make room,
        and refusing to evict would silently break the character bound.
        """
        unpinned = [it for it in self._items if not it.pinned]
        if unpinned:
            return min(unpinned,
                       key=lambda it: (it.effective_priority, it.created_at))
        if self._items:
            return min(self._items, key=lambda it: it.created_at)
        return None

    @property
    def total_chars(self) -> int:
        return sum(len(it.body) for it in self._items)

    @property
    def items(self) -> List[MemoryItem]:
        return list(self._items)

    def __len__(self) -> int:
        return len(self._items)

    def clear(self) -> None:
        self._items = []
        self._section_index = -1

    # -------------------------------------------------------------- read
    def score(self, item: MemoryItem, query_keywords: set, now: Optional[float] = None) -> float:
        """Score one item against a query.

        Three signals, added with weights that add to 1.0 so the score
        stays in [0, 1] and can be compared against a threshold:

            priority    0.50   how load-bearing the fact is
            relevance   0.30   does the query mention it
            recency     0.20   was it written recently

        Relevance is a Jaccard-style overlap, not a boolean: an item that
        shares one word with the query is weakly relevant, an item that
        shares most of the query's content words is strongly relevant.
        """
        now = time.time() if now is None else now

        if query_keywords and item._kw:
            overlap = len(query_keywords & item._kw)
            relevance = overlap / max(1, min(len(query_keywords), len(item._kw)))
        else:
            relevance = 0.0

        age = max(0.0, now - item.created_at)
        recency = 0.5 ** (age / self.recency_half_life)

        return (0.50 * item.effective_priority
                + 0.30 * relevance
                + 0.20 * recency)

    def read(self, query: str = "", top_k: int = 4,
             kinds: Optional[Sequence[str]] = None) -> ReadResult:
        """Return the top-k items for a query.

        `query` is usually the section's brief or the user's instruction
        for this section -- the thing the section has to be consistent
        with. `kinds` optionally restricts the selection (e.g. only images,
        when the section is supposed to develop a metaphor).

        PINNED ITEMS ARE ALWAYS INCLUDED, before the scored ones, and
        they do not consume the top_k budget against the scored
        candidates -- they consume it against the total, because a pin
        that is not read is not a pin. If there are more pinned items
        than top_k, the highest-priority pinned ones win.

        The scored items then fill whatever room is left.
        """
        if top_k <= 0:
            return ReadResult(items=[], query_keywords=set())

        query_keywords = _keywords(query)
        now = time.time()

        pool = [it for it in self._items
                if kinds is None or it.kind in kinds]
        if not pool:
            return ReadResult(items=[], query_keywords=query_keywords)

        pinned = sorted([it for it in pool if it.pinned],
                        key=lambda it: (-it.effective_priority, it.created_at))
        rest = [it for it in pool if not it.pinned]

        scored = [(self.score(it, query_keywords, now), it) for it in rest]
        scored.sort(key=lambda pair: (-pair[0], pair[1].created_at))

        chosen = list(pinned[:top_k])
        dropped = pinned[top_k:]
        room = top_k - len(chosen)
        if room > 0:
            chosen += [it for _s, it in scored[:room]]
            dropped += [it for _s, it in scored[room:]]

        for it in chosen:
            it.uses += 1
            it.last_used = now

        return ReadResult(items=chosen, dropped=dropped,
                          query_keywords=query_keywords)

    # --------------------------------------------------------- reporting
    def snapshot(self) -> Dict:
        """A JSON-able view of the buffer, for logs and debugging.

        The memory layer is deliberately inspectable: when a script drifts,
        the first question is "what did the memory actually contain at
        that point", and this answers it.
        """
        return {
            "capacity": self.capacity,
            "max_chars": self.max_chars,
            "total_chars": self.total_chars,
            "section_index": self._section_index,
            "pinned_count": self.pinned_count,
            "max_pinned": self.max_pinned,
            "items": [it.to_dict() for it in self._items],
        }

    def __repr__(self) -> str:
        return (f"MemoryLayer({len(self._items)}/{self.capacity} items, "
                f"{self.total_chars}/{self.max_chars} chars, "
                f"{self.pinned_count} pinned, "
                f"section={self._section_index})")


# ------------------------------------------------------------------ parsing
# The compressor's output is parsed by these helpers. They are tolerant of
# the shapes a language model actually produces, because a strict parser
# that throws away a perfectly good memory because of one stray character
# would quietly disable the whole mechanism.

# THE COMPRESSOR'S OUTPUT FORMAT IS A GRAMMAR, NOT A HOPE
# ------------------------------------------------------
# Exactly like the script's cue tags, the memory's entry format is
# enforced by a GBNF grammar attached to the compression request:
#
#     root    ::= entry (newline entry)*
#     entry   ::= "[" kind "]" text
#     kind    ::= "fact" | "image" | "directive" | "promise"
#     text    ::= [^\x5B\n]+
#
# The grammar makes the model physically unable to emit a preamble
# ("Compressing...") or an explanation, which is what the tolerant parser
# below was invented to clean up after. The grammar is the primary
# enforcement; the parser is the backstop for a server that is not
# llama.cpp.
#
# The text class excludes "[" so a compressed statement can never smuggle
# a bracketed tag into the prompt, and excludes the newline so one
# statement is one line.
MEMORY_GRAMMAR = (
    'root    ::= entry (newline entry)*\n'
    'entry   ::= "[" kind "]" text\n'
    'kind    ::= "fact" | "image" | "directive" | "promise"\n'
    'text    ::= [^\\x5B\\n]+\n'
    'newline ::= "\\n"'
)


_LINE_RE = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s*(.+?)\s*$")
_KIND_RE = re.compile(r"^\s*\[([a-z_]+)\]\s*(.+?)\s*$", re.I)

# A line that is chatter rather than a statement: it carries no `[kind]`
# tag and it ends in a colon or an ellipsis. A compressed statement is a
# complete sentence, and a sentence does not end in "..." -- but a
# model's preamble ("Compressing...", "Here are the facts:") does.
#
# The rule is deliberately narrow. It does NOT throw away a bare
# statement with no `[kind]` tag: that is still a usable fact, and the
# parser's job is to keep usable facts.
_CHATTER_RE = re.compile(r"(?:\.\.\.|…|:)\s*$")


def _is_chatter(line: str) -> bool:
    """True for a preamble line that is not a memory statement."""
    if _KIND_RE.match(line):
        return False
    return bool(_CHATTER_RE.search(line))


def parse_memory_entries(text: str) -> List[Dict]:
    """Parse a compressor's output into memory entries.

    Accepts, per line:
        - a bare statement              -> kind defaults to "fact"
        - "[image] a lighthouse beam"   -> kind from the bracket
        - "- [fact] the listener's name is Mara"

    Lines that are empty, or that are a heading (all-caps, no sentence), are
    skipped.
    """
    entries: List[Dict] = []
    for raw in (text or "").splitlines():
        line = raw.strip()
        if not line:
            continue

        m = _LINE_RE.match(line)
        if m:
            line = m.group(1).strip()
        if not line:
            continue

        kind = KIND_FACT
        km = _KIND_RE.match(line)
        if km:
            candidate = km.group(1).lower()
            if candidate in DEFAULT_PRIORITY:
                kind = candidate
                line = km.group(2).strip()
                if not line:
                    continue

        # A heading like "SUMMARY:" or "KEY FACTS:" is not a memory item.
        if line.endswith(":") and len(line) < 40:
            continue
        # A bare all-caps line is a heading, not a statement.
        if line.isupper() and " " not in line:
            continue
        # Preamble chatter ("Compressing...", "Here is the summary:") is
        # not a memory item either. The grammar should prevent it; this
        # is the backstop for a server that is not llama.cpp.
        if _is_chatter(line):
            continue

        entries.append({"body": line, "kind": kind})
    return entries


def estimate_tokens(text: str) -> int:
    """A rough token count, for budget arithmetic without a tokenizer.

    Deliberately crude: it is used to decide how much room a prompt has
    left, where being 10% wrong is fine and loading a tokenizer would not
    be. Llama 3's byte-level BPE averages about 4.4 characters per token on
    English prose, so 4.0 is a slightly conservative divisor.
    """
    return max(1, int(math.ceil(len(text or "") / 4.0)))
