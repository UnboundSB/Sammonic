# -*- coding: utf-8 -*-
"""The intake phase: freeform context -> a structured brief -> an outline.

WHAT THIS IS
------------
Before this existed, the pipeline took a THEME and a DURATION and went
straight to generating sections. The section briefs were fixed strings
("Open the session. Slow the listener down..."), so the user's own
material could only ever reach the model as one theme line.

That is a small thing to say and a large thing to be true of. A user who
writes three paragraphs about their grandmother's garden in autumn gets
a script whose SHAPE ignores all of it -- the same induction, the same
journey, the same close, with only the theme line different. The
material is in the script as a noun phrase; it is not in the script as
a STRUCTURE.

The intake phase is the step that turns freeform context into a
structured brief: what the scene is, what the opening image is, what
the listener must never hear, and -- the part that actually matters --
a specific brief for each section.

THE TWO LAYERS, AND WHY THERE ARE TWO
-------------------------------------
1. DETERMINISTIC. The context is parsed by rule: the duration, the
   prohibitions ("no counting"), the scene, the tone. This never fails,
   needs no model, costs nothing, and is the FLOOR.

2. MODEL-ASSISTED. One call to G turns the freeform context into an
   opening image, a closing image and a scene description. This is where
   the quality comes from, because it is the only layer that can read
   "the smell of wet earth after rain" and know that it is an IMAGE and
   not a topic.

Layer 2 can fail, and when it does the run continues with layer 1. A
brief is an improvement, never a dependency. That is the whole design
principle: an intake phase that can take the pipeline down is worse than
no intake phase at all, because the pipeline worked before it.

WHAT THE INTAKE DOES NOT DO
---------------------------
It does not change the SHAPE of the script. The number of sections, the
character budgets, the paragraph counts, the induction-first / close-last
shape -- all of that is still decided by the duration alone, in
ScriptPipeline.plan(). The intake supplies WORDS, not arithmetic.

That split is deliberate and it is the reason this is safe to add. The
length calibration in this repo is measured, delicate, and heavily
tested; a feature that quietly altered the budgets would break the
duration guarantee without breaking a single test. So the outline's
budgets are byte-for-byte the budgets the planner would have produced
anyway, and there is a test that says so.
"""

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional

__all__ = [
    "Brief",
    "MIDDLE_PHASES",
    "parse_duration",
    "extract_avoid",
    "extract_tone",
    "first_sentence",
    "build_brief",
    "refine_brief",
    "brief_from_dict",
]


# ------------------------------------------------------------------ parsing
# THE DURATION
# ------------
# A user writes "about 20 minutes" or "half an hour" or "45 min". If the
# intake cannot read the duration out of the freeform context, the
# duration the caller asked for is used -- the context NEVER overrides an
# explicit request, it only fills in a blank one.
#
# The units are minutes internally, because that is what the planner and
# the render both speak.
_DURATION_PATTERNS = [
    # "2 hours", "1.5 hours"
    (re.compile(r"(\d+(?:\.\d+)?)\s*(?:hours?|hrs?)\b", re.I), 60.0),
    # "90 minutes", "20 mins", "20 m"
    (re.compile(r"(\d+(?:\.\d+)?)\s*(?:minutes?|mins?|m)\b", re.I), 1.0),
    # "45 seconds" -- a script, not a session, but it is a number
    (re.compile(r"(\d+(?:\.\d+)?)\s*(?:seconds?|secs?|s)\b", re.I), 1.0 / 60.0),
]

# The spelled-out fractions. These are common enough in real requests
# ("half an hour") that a rule-based parser that misses them looks
# broken rather than literal.
#
# The value is in the table, not in a capture group, so these are checked
# as a separate list from the numeric ones.
_DURATION_WORDS = [
    # "an hour and a half" has to come before "an hour", or the
    # shorter phrase wins and the session is 60 minutes instead of 90.
    (re.compile(r"\b(?:an?|one)\s+hour\s+and\s+a\s+half\b", re.I), 90.0),
    (re.compile(r"\b(?:a|one)\s+and\s+a\s+half\s+hours?\b", re.I), 90.0),
    (re.compile(r"\bhalf\s+(?:an?\s+)?hours?\b", re.I), 30.0),
    (re.compile(r"\bquarter\s+(?:of\s+an?\s+)?hours?\b", re.I), 15.0),
    (re.compile(r"\b(?:a|one)\s+hours?\b", re.I), 60.0),
    (re.compile(r"\b(?:a|one)\s+minutes?\b", re.I), 1.0),
]


def parse_duration(text: str) -> Optional[float]:
    """Read a duration in minutes out of freeform text.

    Returns None when there is no duration to be found, which is NOT the
    same as zero: zero is a duration nobody wants, and None means "the
    caller decides".
    """
    if not text:
        return None

    for pattern, value in _DURATION_WORDS:
        if pattern.search(text):
            return float(value)

    for pattern, multiplier in _DURATION_PATTERNS:
        m = pattern.search(text)
        if m:
            try:
                return float(m.group(1)) * multiplier
            except (TypeError, ValueError):
                continue
    return None


# THE PROHIBITIONS
# -----------------
# "no counting", "don't mention my sister", "without any chanting",
# "avoid the word journey".
#
# These are the MOST valuable thing to extract, because they are the one
# part of freeform context that is easy to honour exactly. A brief that
# says "do not mention counting" produces a script that does not count.
# A theme that merely mentions the topic produces a script that does.
#
# The patterns are deliberately conservative: they capture a short span
# after the negation, and they stop at a clause boundary. A rule that
# captured half the paragraph would put nonsense into the brief.
_AVOID_PATTERNS = [
    re.compile(r"\b(?:no|not|never)\s+(?:any\s+)?([a-z][a-z' -]{2,40}?)(?=[.,;!?\n]|$)", re.I),
    re.compile(r"\b(?:without|avoiding?|excluding)\s+(?:any\s+)?([a-z][a-z' -]{2,40}?)(?=[.,;!?\n]|$)", re.I),
    re.compile(r"\b(?:don'?t|do\s+not|dont)\s+(?:want\s+|like\s+|mention\s+|use\s+|say\s+)?([a-z][a-z' -]{2,40}?)(?=[.,;!?\n]|$)", re.I),
]

# These are the words that carry no content. A captured phrase is
# TRIMMED of them at both ends, and what is left is the prohibition.
#
# The trim is what makes "don't mention my sister" come out as "sister"
# rather than "my sister", and it is what makes "no not really just
# something" come out as nothing at all instead of as the phrase "not
# really just something".
_AVOID_STOPWORDS = {
    # determiners, pronouns and quantifiers
    "a", "an", "the", "this", "that", "these", "those", "my", "your", "his",
    "her", "its", "our", "their", "them", "it", "they", "he", "she", "we",
    "you", "i", "one", "ones", "some", "any", "all", "both", "each", "few",
    "many", "much", "more", "most", "other", "others", "such", "same",
    "own", "something", "anything", "everything", "nothing",
    # prepositions and conjunctions
    "of", "in", "on", "at", "to", "for", "with", "from", "by", "about",
    "into", "onto", "over", "under", "out", "up", "down", "off", "through",
    "and", "or", "but", "so", "because", "as", "if", "when", "while", "than",
    "then", "too", "very", "just", "really", "quite", "rather", "only",
    "even", "maybe", "perhaps", "probably", "please",
}

# A phrase that still contains one of these after the trim is a double
# negation, not a prohibition. "no not really" means nothing, and
# putting "not really" into a brief's prohibition list would tell the
# writer to avoid the phrase "not really", which is worse than saying
# nothing at all.
_AVOID_NEGATIONS = {"no", "not", "never", "nor", "without", "avoid",
                    "avoiding", "excluding"}


def _trim_phrase(phrase: str) -> str:
    """Strip the contentless words off both ends of a captured phrase."""
    words = phrase.split()
    while words and words[0].lower() in _AVOID_STOPWORDS:
        words.pop(0)
    while words and words[-1].lower() in _AVOID_STOPWORDS:
        words.pop()
    return " ".join(words)


def extract_avoid(text: str) -> List[str]:
    """The things the listener must NOT hear, read out of freeform text."""
    if not text:
        return []

    found: List[str] = []
    seen = set()
    for pattern in _AVOID_PATTERNS:
        for m in pattern.finditer(text):
            phrase = " ".join(m.group(1).split()).strip(" -'")
            if not phrase:
                continue
            phrase = _trim_phrase(phrase)
            if not phrase:
                continue
            # A double negation is not a prohibition.
            if any(w.lower() in _AVOID_NEGATIONS for w in phrase.split()):
                continue
            key = phrase.lower()
            if key in seen:
                continue
            seen.add(key)
            found.append(phrase)
    return found


# THE TONE
# ---------
# A small, closed lexicon. The point is not to understand the tone -- it
# is to notice that the user said one, and to carry the word into the
# brief so the model hears "slow" or "warm" or "austere" instead of
# nothing at all.
#
# It is a CLOSED list on purpose. An open list would need a model, and
# the model layer already exists for that.
_TONE_WORDS = [
    # slow / warm / bright / cold / formal / playful / tender / stark
    "slow", "slowly", "gentle", "gently", "warm", "warmly", "cold",
    "cool", "bright", "dim", "dark", "soft", "sharp", "stark", "austere",
    "plain", "simple", "rich", "deep", "formal", "casual", "playful",
    "serious", "tender", "urgent", "calm", "quiet", "loud", "heavy",
    "light", "ancient", "modern", "childlike", "solemn",
]


def extract_tone(text: str) -> str:
    """The first tone word in the text, lowercased. Empty if there is none."""
    if not text:
        return ""
    lowered = text.lower()
    for word in _TONE_WORDS:
        # A whole word, not a substring: "slowly" is a tone, "slower" is
        # a different word that happens to contain it.
        if re.search(rf"\b{re.escape(word)}\b", lowered):
            return word
    return ""


# THE SCENE
# ----------
# The deterministic fallback for the scene is the FIRST sentence of the
# context. That is a crude rule, and it is the right one: the first
# sentence of what somebody typed is overwhelmingly the part they meant
# first, and a crude rule that is always right about ordering beats a
# clever rule that is sometimes wrong.
#
# The abbreviation guard matters more than it looks. "Dr. Ellis's garden"
# must not be cut to "Dr." -- a scene that ends in an abbreviation is
# nonsense, and the user would see it in the outline.
_ABBREVIATIONS = (
    "mr", "mrs", "ms", "dr", "prof", "st", "sr", "jr", "vs", "etc",
    "e.g", "i.e", "no", "fig", "approx",
)


def first_sentence(text: str) -> str:
    """The first sentence of the text, cleaned up. Empty if there is none."""
    if not text:
        return ""
    cleaned = " ".join(text.split())

    # A sentence ends at . ! ? followed by whitespace or the end of the
    # string. The dot of a decimal number ("3.5") is not a boundary
    # because a digit follows it.
    for m in re.finditer(r"[.!?](?=\s|$)", cleaned):
        head = cleaned[:m.start()]
        last = head.split()[-1].lower().rstrip(".") if head.split() else ""
        if last in _ABBREVIATIONS:
            continue
        return cleaned[:m.end()].strip().rstrip(".,;:")

    # No terminator at all: the whole thing is the sentence.
    return cleaned.strip().rstrip(".,;:")


# ------------------------------------------------------------------- the brief
# THE MIDDLE PHASES
# ------------------
# These are the planner's repeatable middle, in the planner's order:
#
#     deepening -> journey -> journey -> suggestion -> suggestion
#
# The two journeys and the two suggestions are NOT a mistake. The first
# suggestion makes a suggestion and the second lets it settle; the first
# journey carries the listener forward and the second moves the scene on
# one step. They are different instructions in the same phase.
#
# This list mirrors AI/chains/pipeline.py:MIDDLE, and a self-test asserts
# that the two agree. It is duplicated rather than imported so that this
# module stays a leaf -- it must be importable without dragging in the
# whole pipeline.
MIDDLE_PHASES = ("deepening", "journey", "journey", "suggestion", "suggestion")


@dataclass
class Brief:
    """The structured output of the intake phase.

    `opening_brief`, `middle_briefs` and `closing_brief` are the three
    things the planner needs. Everything else in here is for the person
    reading it -- the UI shows it, and it is what makes the intake
    debuggable when the script is not what the user wanted.
    """

    context: str = ""
    theme: str = ""
    minutes: float = 10.0

    # What the scene IS.
    scene: str = ""
    opening_image: str = ""
    closing_image: str = ""
    tone: str = ""

    # What the listener must never hear.
    avoid: List[str] = field(default_factory=list)

    # The briefs themselves.
    opening_brief: str = ""
    middle_briefs: List[str] = field(default_factory=list)
    closing_brief: str = ""

    # "context" (deterministic), "model" (the model layer succeeded), or
    # "fallback" (the model layer failed and the deterministic values
    # were kept).
    source: str = "context"

    # Free-form notes for the reader: what the intake decided and why.
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict:
        return {
            "context": self.context,
            "theme": self.theme,
            "minutes": self.minutes,
            "scene": self.scene,
            "opening_image": self.opening_image,
            "closing_image": self.closing_image,
            "tone": self.tone,
            "avoid": list(self.avoid),
            "opening_brief": self.opening_brief,
            "middle_briefs": list(self.middle_briefs),
            "closing_brief": self.closing_brief,
            "source": self.source,
            "notes": list(self.notes),
        }

    @classmethod
    def from_dict(cls, data: Optional[Dict]) -> "Brief":
        """Rebuild a brief from its dict form.

        Tolerant on purpose: this is how a brief survives a round trip
        through JSON, through the sidecar, and back. A brief that loses
        a field in transit should lose the field, not raise.
        """
        data = data or {}
        return cls(
            context=str(data.get("context", "") or ""),
            theme=str(data.get("theme", "") or ""),
            minutes=float(data.get("minutes", 10.0) or 10.0),
            scene=str(data.get("scene", "") or ""),
            opening_image=str(data.get("opening_image", "") or ""),
            closing_image=str(data.get("closing_image", "") or ""),
            tone=str(data.get("tone", "") or ""),
            avoid=[str(a) for a in (data.get("avoid") or [])],
            opening_brief=str(data.get("opening_brief", "") or ""),
            middle_briefs=[str(b) for b in (data.get("middle_briefs") or [])],
            closing_brief=str(data.get("closing_brief", "") or ""),
            source=str(data.get("source", "context") or "context"),
            notes=[str(n) for n in (data.get("notes") or [])],
        )

    def to_outline(self) -> List[Dict]:
        """The outline, in the planner's own order.

        The shape is exactly the planner's shape -- induction, the
        repeatable middle, close -- so the planner can consume this
        without knowing that the briefs came from an intake rather than
        from the static ARC.

        The middle is emitted once per MIDDLE_PHASES entry, so the two
        journeys and the two suggestions keep their distinct briefs.
        """
        outline: List[Dict] = []
        if self.opening_brief:
            outline.append({"phase": "induction", "brief": self.opening_brief})
        for i, phase in enumerate(MIDDLE_PHASES):
            if i < len(self.middle_briefs) and self.middle_briefs[i]:
                outline.append({"phase": phase, "brief": self.middle_briefs[i]})
        if self.closing_brief:
            outline.append({"phase": "close", "brief": self.closing_brief})
        return outline


def brief_from_dict(data: Optional[Dict]) -> Brief:
    """Module-level alias for Brief.from_dict, for callers that prefer it."""
    return Brief.from_dict(data)


# THE BRIEF TEXT
# ---------------
# The briefs are written so that the model's prompt gets the user's
# material in EVERY section, not just the first.
#
# The prohibition clause is deliberately phrased as an instruction to the
# writer ("Do not mention...") rather than as a list of banned words. A
# banned-word list in a prompt makes a model think about the banned word;
# an instruction to avoid a topic makes it write about something else.
def _prohibition_clause(avoid: List[str]) -> str:
    if not avoid:
        return ""
    if len(avoid) == 1:
        return f" Do not mention {avoid[0]} anywhere in this section."
    listed = ", ".join(avoid[:-1]) + " or " + avoid[-1]
    return f" Do not mention {listed} anywhere in this section."


# The five middle briefs, one per MIDDLE_PHASES slot. Each is a
# different instruction in the same phase, matching the ARC's own
# distinctions.
_MIDDLE_TEMPLATES = [
    # deepening
    "Deepen the trance inside {scene}. Narrow the listener's attention to "
    "one point of {opening}, and let everything outside {scene} fade.",
    # journey
    "Carry the listener forward through {scene}. Keep the imagery "
    "concrete and sensory, and let it unfold at the pace the listener can "
    "breathe at.",
    # journey (one step on)
    "Move one step further into {scene}, without breaking the metaphor. "
    "Let the listener feel the distance they have travelled.",
    # suggestion
    "Make the first suggestion. It must be small, plausible, and easy for "
    "the listener to accept, and it must belong to {scene}.",
    # suggestion (it settles)
    "Add another suggestion, consistent with the first, and let the "
    "listener feel it settle inside {scene}.",
]

# The ARC's close asks the writer to "count them awake". That is the
# standard waking close and it is in the training data, so it is not
# something to drop lightly -- but it CONTRADICTS a prohibition on
# counting, and a brief that says "count them awake" and "do not mention
# counting" in the same paragraph asks the model to obey two
# incompatible instructions.
#
# When counting is prohibited the count is dropped and the rest of the
# close stands. The prohibition wins, because the prohibition is what
# the user actually asked for.
_COUNT_WORDS = {"count", "counting", "counts", "countdown", "numbers",
                "numbered"}


def _counting_is_prohibited(avoid: List[str]) -> bool:
    for phrase in avoid or []:
        if any(w.lower().strip(".,") in _COUNT_WORDS
               for w in phrase.split()):
            return True
    return False


def _compose_briefs(brief: Brief) -> None:
    """Fill in the three brief groups from the brief's other fields."""
    scene = brief.scene or brief.theme or "the scene the listener is entering"
    opening = brief.opening_image or scene
    closing = brief.closing_image or scene
    avoid = _prohibition_clause(brief.avoid)
    tone = f" The tone is {brief.tone}." if brief.tone else ""

    brief.opening_brief = (
        f"Open the session on {opening}. Settle the listener into a comfortable "
        f"position and begin the descent, staying entirely inside {scene}.{tone}"
        f"{avoid}"
    )

    brief.middle_briefs = [
        template.format(scene=scene, opening=opening, closing=closing) +
        f"{tone}{avoid}"
        for template in _MIDDLE_TEMPLATES
    ]

    if _counting_is_prohibited(brief.avoid):
        wake = "Leave the scene behind and end the session cleanly."
    else:
        wake = ("Count them awake, leave the scene behind, and end the "
                "session cleanly.")

    brief.closing_brief = (
        f"Bring the listener back up slowly out of {scene}. Let {closing} be "
        f"the last thing they see. {wake}{tone}{avoid}"
    )


# THE DETERMINISTIC BUILD
# -----------------------
def build_brief(context: str = "", minutes: Optional[float] = None,
                theme: str = "") -> Brief:
    """Turn freeform context into a brief, with no model involved.

    This is the floor. It always succeeds, and it is what the model
    layer refines rather than replaces.
    """
    context = (context or "").strip()
    theme = (theme or "").strip()

    notes: List[str] = []

    # The duration: the context can fill in a blank, never override an
    # explicit request.
    parsed = parse_duration(context)
    if parsed is not None and minutes is None:
        minutes = parsed
        notes.append(f"the duration was read out of the context: {parsed:g} minutes")
    elif parsed is not None and abs(parsed - float(minutes)) > 0.01:
        notes.append(
            f"the context mentions {parsed:g} minutes, but the request asked for "
            f"{float(minutes):g} -- the request wins")

    if minutes is None:
        minutes = 10.0
    minutes = float(minutes)

    scene = first_sentence(context) or theme
    if scene:
        notes.append(f"the scene is the first thing said: {scene[:80]}")

    avoid = extract_avoid(context)
    if avoid:
        notes.append("the listener must never hear: " + ", ".join(avoid))

    tone = extract_tone(context)
    if tone:
        notes.append(f"the tone is {tone}")

    brief = Brief(context=context, theme=theme or scene, minutes=minutes,
                  scene=scene, opening_image=scene, closing_image=scene,
                  tone=tone, avoid=avoid, source="context", notes=notes)
    _compose_briefs(brief)
    return brief


# THE MODEL LAYER
# ----------------
# One call. The output format is four labelled lines, because a 3B model
# asked for JSON produces JSON with thoughts in it, and a 3B model asked
# for prose produces prose. Four labelled lines is the narrowest thing
# that can still be parsed.
#
# The grammar is NOT applied here. The script grammar constrains the
# model to the script format, and an intake answer is not a script. If
# the grammar were applied the model would answer with paragraphs of
# script text, which is the opposite of what is wanted.
#
# The model is NOT asked for the five middle briefs. It is asked for the
# four things it is actually good at -- the scene, the two images and the
# tone -- and the five briefs are composed from those. Asking a 3B model
# for five different briefs produces five mediocre near-duplicates;
# asking it for a scene and two images produces three good sentences that
# then go into five briefs that are each distinct by construction.
INTAKE_PROMPT = """The listener has described what they want from a \
guided relaxation session. Read their words and write down the four \
things a writer would need.

Write EXACTLY these four lines, in this order, and nothing else:
SCENE: <the one place or situation the session happens in>
OPENING: <one concrete sensory image the session opens on>
CLOSING: <one concrete image that lets the listener leave>
TONE: <three words for the mood>

The listener's words:
{context}

SCENE:"""


def refine_brief(llm, brief: Brief) -> Brief:
    """Refine a brief with one model call. NEVER raises.

    The whole point of the fallback is that this function cannot fail
    the run, so every failure path returns the brief it was given.
    """
    if llm is None or not brief.context.strip():
        return brief

    prompt = INTAKE_PROMPT.format(context=brief.context[:2000])

    try:
        response = llm.invoke(
            [{"role": "user", "content": prompt}],
            max_tokens=220,
            temperature=0.7,
        )
        text = getattr(response, "content", response)
        if isinstance(text, list):
            text = "".join(
                part.get("text", "") if isinstance(part, dict) else str(part)
                for part in text)
        if not isinstance(text, str):
            text = str(text)
    except Exception as exc:  # noqa: BLE001 -- a brief must not break a run
        brief.source = "fallback"
        brief.notes.append(f"the model layer failed ({exc.__class__.__name__}), "
                           f"so the brief is the deterministic one")
        return brief

    parsed = _parse_intake_answer(text)
    if not parsed:
        brief.source = "fallback"
        brief.notes.append("the model layer returned nothing usable, "
                           "so the brief is the deterministic one")
        return brief

    scene = parsed.get("scene") or brief.scene
    opening = parsed.get("opening") or brief.opening_image
    closing = parsed.get("closing") or brief.closing_image
    tone = parsed.get("tone") or brief.tone

    # A model that returns a one-word scene has not understood the
    # request, and a brief built on it would be worse than the
    # deterministic one. There is a floor on the length of each field.
    if len(scene) < 12 or len(opening) < 12:
        brief.source = "fallback"
        brief.notes.append("the model layer was too thin to use, "
                           "so the brief is the deterministic one")
        return brief

    brief.scene = scene
    brief.opening_image = opening
    brief.closing_image = closing
    brief.tone = tone
    brief.source = "model"
    brief.notes.append("the scene, the images and the tone came from the model")
    _compose_briefs(brief)
    return brief


def _parse_intake_answer(text: str) -> Dict[str, str]:
    """Read the four labelled lines out of the model's answer."""
    out: Dict[str, str] = {}
    for line in (text or "").splitlines():
        line = line.strip()
        if not line:
            continue
        for key in ("SCENE", "OPENING", "CLOSING", "TONE"):
            prefix = key + ":"
            if line.upper().startswith(prefix):
                value = line[len(prefix):].strip()
                # The first line is a prompt continuation in some answers
                # ("SCENE: the listener is in a lighthouse" after the
                # model's own "SCENE:"), so the FIRST occurrence wins.
                out.setdefault(key.lower(), value)
                break
    # Anything that came back empty is not a field.
    out = {k: v for k, v in out.items() if v}
    if len(out) < 2:
        return {}
    return out
