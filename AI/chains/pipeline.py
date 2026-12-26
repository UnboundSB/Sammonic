# -*- coding: utf-8 -*-
"""
The pipeline: G generates, D judges, the memory layer remembers.

    from AI.chains.pipeline import ScriptPipeline
    pipe = ScriptPipeline(generator=gen, discriminator=disc)
    result = pipe.run(theme="a lighthouse at dusk", minutes=12)
    print(result.text)

THE LOOP, PER SECTION
----------------------
    1. MEMORY READ    pull the durable facts that this section must
                      respect, ranked by priority + relevance + recency
    2. GENERATE       ask G for one section, under a running character
                      budget
    3. LINT           deterministic format check (the nine tags, the
                      paragraph rules, no emoji, no stage directions)
    4. SCORE          ask D to judge (prior paragraph + candidate) as
                      ONE pair -> one number
    5. REVISE         if the lint failed or the score was too low, send
                      the offending text back with the specific complaint
                      and try again
    6. MEMORY WRITE   compress the accepted section into a few durable
                      statements and put them in the buffer

WHY THE COMPRESSION IS DONE BY G
--------------------------------
Step 6 could be a summarizer model. It is not, for two reasons: one more
model does not fit in the VRAM budget next to G and D, and G has already
read the section, so asking it is cheap in latency and costs no extra
resident memory.

The risk is obvious -- a 3B model asked to summarize can invent facts.
That is why the compression prompt says "do not add anything that is not
in the text", and why every compressed statement keeps a `kind` and a
`section_index`: a bad compression is visible in the memory snapshot
rather than silently poisoning the rest of the script.

WHY THE BUDGET IS A RUNNING REMAINDER
-------------------------------------
The user asks for N minutes. N becomes a character budget
(N * 60 * 22.84 * TEMPO). Each section takes a slice of what is LEFT,
not of the total. A section that comes out long therefore shortens the
next one instead of pushing the script past its length.

Trimming a finished script is not an option: the tail of a hypnosis
script is the waking close, and cutting it leaves a session that never
ends.
"""

import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

ROOT = Path(os.environ.get("SAMMONIC_ROOT") or
            str(Path(__file__).resolve().parent.parent.parent))
sys.path.insert(0, str(ROOT))

from AI.chains.generator import (  # noqa: E402
    EFFECTIVE_CHARS_PER_SEC,
    GeneratorChain,
    SectionRequest,
    SectionResult,
)
from AI.chains.memory import (  # noqa: E402
    MEMORY_GRAMMAR,
    MemoryLayer,
    MidMemory,
    ReferenceMemory,
    parse_memory_entries,
)
from AI.datapipeline.build_dataset import (  # noqa: E402
    CORPUS_CHARS_PER_PARA,
    paragraphs_for_chars,
)

# The session arc, from the system prompt's own description. The briefs
# are the pipeline's interpretation of it; the system prompt is the
# model's interpretation. Keeping the arc in one list makes the section
# plan inspectable.
#
# THE ARC IS A SPINE WITH A REPEATABLE MIDDLE
# --------------------------------------------
# The first phase and the last phase are BOOKENDS: induction opens the
# session and close brings the listener back up. They happen exactly
# once, at the ends. The middle phases repeat as the script gets
# longer.
#
# This matters because the previous planner walked the arc in order
# and stopped when it ran out of budget:
#
#     2 min  ->  ['induction']                    NO CLOSE
#     4 min  ->  ['induction', 'deepening']       NO CLOSE
#     10 min ->  ['induction', 'deepening',
#                 'journey', 'journey']           NO CLOSE
#     20 min ->  all seven                        close
#     30 min ->  all seven                        close  (and 6 minutes
#                                                      of budget unspent)
#
# A script with no close leaves the listener in the trance forever.
# That is not a shorter session, it is a broken one. So the planner
# now puts induction FIRST and close LAST, always, and spends the
# extra sections on the repeatable middle.
ARC = [
    ("induction", "Open the session. Slow the listener down, settle them "
                  "into a comfortable position, and begin the descent."),
    ("deepening", "Deepen the trance. Narrow the listener's attention to "
                  "a single point, and let the world outside fade."),
    ("journey", "Carry the listener through the scene. Keep the imagery "
                "concrete and sensory, and let it unfold at the pace the "
                "listener can breathe at."),
    ("journey", "Continue the journey. Move the scene forward one step "
                "without breaking the metaphor."),
    ("suggestion", "Make the first suggestion. It must be small, "
                   "plausible, and easy for the listener to accept."),
    ("suggestion", "Add another suggestion, consistent with the first, "
                   "and let the listener feel it settle."),
    ("close", "Bring the listener back up slowly. Count them awake, "
              "leave the scene behind, and end the session cleanly."),
]

# The bookends and the repeatable middle, taken apart from the spine.
OPENING = ARC[0]
MIDDLE = ARC[1:-1]
CLOSING = ARC[-1]

# How the section COUNT scales with the requested duration.
#
# The count is what decides the shape of the script, so it is fixed
# BEFORE any generation: a duration that changed halfway through
# would change the shape halfway through, and a script that
# deepens for eight sections then suddenly has to close is a worse
# script than one that was planned to close.
MIN_SECTIONS = 3        # even a one-minute script opens, moves, closes
MAX_SECTIONS = 14       # a hard ceiling, not a guess
# How the close is sized relative to a FAIR share of the budget.
#
# It is a multiplier of the fair share, not a fraction of the total,
# and the difference matters. As a fraction of the total, 18% sounds
# generous until you divide a 10-minute script into four sections:
# the fair share is 25% each, so an 18% close is UNDER a fair share.
#
# As a multiplier, the close gets 1.5 of a fair share at every
# duration -- the waking close is the part the listener actually
# remembers, and it is worth more than a mid-journey section.
CLOSE_BOOST = 1.5
# A section shorter than this is a paragraph, not a section.
MIN_SECTION_CHARS = 400
# A section longer than this is a chapter. The base model plateaus
# around 1,800 characters per generation whatever it is asked for, so
# asking for more paragraphs than this does not produce more text --
# it produces the same text with more instructions in the prompt.
MAX_SECTION_PARAS = 14

COMPRESS_PROMPT = """Compress this script section into the facts a later \
section must not contradict.

Output at most four lines. One statement per line, in this form:
[kind] statement

`kind` is one of: fact, image, directive, promise.
- fact: a durable detail about the scene or the listener.
- image: the metaphor or sensory motif the script is using.
- directive: an instruction the listener is currently following.
- promise: something the script has promised to deliver later.

Rules:
- Each statement is one short sentence, under 120 characters.
- Each statement stands alone. No pronouns that point outside it.
- Keep the metaphor, the listener's details, and any promise.
- Add nothing that is not in the text.
- Output nothing else. No heading, no explanation."""


def note(message):
    print(f"[chain:p] {message}", flush=True)


@dataclass
class ScriptRequest:
    """What the caller wants."""

    theme: str
    minutes: float = 10.0
    # How many characters a single section may take. The default is
    # comfortably under the 5,500-char training section size, so a
    # generated section is roughly the size the model was trained on.
    section_chars: int = 1800
    max_attempts: int = 3
    accept_threshold: float = 0.5
    # Stop when this much of the budget is left unspent.
    tail_reserve_chars: int = 400
    # The intake phase's outline: a list of {"phase", "brief"} entries in
    # the planner's own order.
    #
    # It is OPTIONAL, and when it is absent the planner uses the static
    # ARC briefs -- exactly as it did before the intake phase existed.
    # An outline replaces the WORDS in the briefs and nothing else: the
    # section count, the character budgets and the paragraph counts are
    # still decided by the duration alone.
    outline: Optional[List[Dict]] = None

    @property
    def total_chars(self) -> int:
        return int(self.minutes * 60.0 * EFFECTIVE_CHARS_PER_SEC)


@dataclass
class ScriptResult:
    """The finished script, and everything that happened on the way."""

    theme: str
    text: str = ""
    sections: List[SectionResult] = field(default_factory=list)
    minutes_requested: float = 0.0
    chars: int = 0
    memory: Dict = field(default_factory=dict)
    # The reference memory's final state. Kept next to the memory
    # snapshot so a continuity failure can be diagnosed from one log:
    # "what facts did it have" AND "what was it shown".
    reference: Dict = field(default_factory=dict)
    # The mid-memory (continuity window) snapshot.
    mid_memory: Dict = field(default_factory=dict)
    stopped_early: bool = False
    stop_reason: str = ""
    # What the pipeline ASKED for, and what it GOT. The ratio is the
    # model's hit rate on the length hint, and it is the number that
    # says whether a "10 minute script" was actually ten minutes.
    requested_chars: int = 0
    hit_rate: float = 0.0

    @property
    def minutes_produced(self) -> float:
        return self.chars / (EFFECTIVE_CHARS_PER_SEC * 60.0)

    def to_dict(self) -> Dict:
        return {
            "theme": self.theme,
            "minutes_requested": self.minutes_requested,
            "minutes_produced": round(self.minutes_produced, 2),
            "chars": self.chars,
            "requested_chars": self.requested_chars,
            "hit_rate": round(self.hit_rate, 3),
            "sections": len(self.sections),
            "stopped_early": self.stopped_early,
            "stop_reason": self.stop_reason,
            "memory": self.memory,
            "mid_memory": self.mid_memory,
            "reference": self.reference,
        }


class ScriptPipeline:
    """G + D + memory, wired together."""

    def __init__(self, generator: GeneratorChain,
                 discriminator=None,
                 memory: Optional[MemoryLayer] = None,
                 reference: Optional[ReferenceMemory] = None,
                 mid_memory: Optional[MidMemory] = None,
                 compress: bool = True,
                 state_file: Optional[str] = None):
        self.generator = generator
        self.discriminator = discriminator
        self.memory = memory if memory is not None else MemoryLayer()
        # The local-continuity tier. The VERBATIM previous section, with
        # a dump/clear lifecycle. See AI/chains/memory.py:ReferenceMemory.
        self.reference = reference if reference is not None else ReferenceMemory()
        # The mid-continuity tier: the last k accepted sections, verbatim,
        # with only the relevant earlier sentences shown. See MidMemory.
        self.mid_memory = mid_memory if mid_memory is not None else MidMemory()
        self.compress = compress
        self.state_file = state_file

        # THE GENERATOR MUST READ THE SAME MEMORY LAYER THE PIPELINE
        # WRITES.
        #
        # This was a real bug, and it failed SILENTLY. GeneratorChain
        # creates its own MemoryLayer in its constructor, and the
        # pipeline creates another one. The generator read from ITS
        # layer (always empty) and the pipeline wrote to ITS layer. The
        # memory block in the prompt was therefore ALWAYS empty -- while
        # the snapshot showed a perfectly healthy buffer full of facts.
        #
        # The symptom is the worst kind: everything looks right. The
        # buffer fills, the snapshot lists the facts, the items have
        # `uses: 0` because nothing was ever read, and the model
        # generates as if it had no memory at all.
        #
        # Wiring it here rather than in build_pipeline() means EVERY
        # construction path is correct, including a caller that builds
        # the generator and the pipeline separately.
        self.generator.memory = self.memory

    # ------------------------------------------------------------ planning
    def _split_outline(self, outline):
        """Split an outline into the planner's three brief groups.

        Returns (opening, middle, closing), or None when the outline is
        absent or is not in the shape the planner expects.

        The middle must line up with MIDDLE POSITIONALLY -- the first
        journey brief and the second journey brief are different
        instructions, so they cannot be looked up by phase name. The
        outline is therefore checked against MIDDLE and is IGNORED
        WHOLE if it does not match, rather than half-applied: a
        partially applied outline would give one section the user's
        words and the next section the default, which is worse than
        either one on its own.
        """
        entries = [e for e in (outline or [])
                   if isinstance(e, dict) and str(e.get("brief", "")).strip()]
        if not entries:
            return None

        opening = entries[0]
        closing = entries[-1] if len(entries) > 1 else None
        middle = entries[1:-1] if len(entries) > 2 else []

        if len(middle) != len(MIDDLE):
            return None
        for (phase, _), entry in zip(MIDDLE, middle):
            if str(entry.get("phase", "")) != phase:
                return None
        return opening, middle, closing

    def plan(self, req: ScriptRequest) -> List[Dict]:
        """The section briefs and their character budgets.

        The plan is built BEFORE any generation, from the requested
        duration alone. That is deliberate: the number of sections is a
        function of the duration, and a duration that changes halfway
        through would change the shape of the script.

        The shape is always:

            induction  ->  [middle, middle, ...]  ->  close

        with the middle repeating as the script gets longer. See the
        ARC comment for why the close is not optional.

        THE OUTLINE CHANGES THE WORDS, NOT THE ARITHMETIC. When the
        request carries an intake outline, the briefs come from it
        instead of the static ARC. The budgets below are computed
        exactly as they were before the intake phase existed, which is
        what keeps the duration guarantee intact.
        """
        total = req.total_chars
        if total <= 0:
            return []

        split = self._split_outline(req.outline)
        opening_brief = split[0]["brief"] if split else OPENING[1]
        middle_briefs = [e["brief"] for e in split[1]] if split else None
        closing_brief = split[2]["brief"] if split else CLOSING[1]

        # How many sections the duration calls for. `section_chars` is
        # the TARGET size of a section, so the count is the budget
        # divided by the target -- 10 minutes at 1,800 chars a section
        # is four sections, 30 minutes is eleven.
        n = int(round(total / max(1, req.section_chars)))
        n = max(MIN_SECTIONS, min(MAX_SECTIONS, n))

        # The close is reserved out of the total before the body is
        # divided up, so the body cannot spend the waking close.
        fair_share = total // n
        close_budget = max(MIN_SECTION_CHARS, int(fair_share * CLOSE_BOOST))
        body_total = max(0, total - close_budget)

        n_body = n - 2            # minus the induction and the close
        n_body = max(1, n_body)
        body_take = max(MIN_SECTION_CHARS, body_total // n_body)
        # The budget is carried in BOTH units. Characters are the
        # contract -- they are what the duration is measured in. But
        # the INSTRUCTION is in paragraphs, so the paragraph count has
        # to be exact: a calibration that nudges the character budget
        # by 30% and lands in the same paragraph bucket does nothing
        # at all.
        body_paras = paragraphs_for_chars(body_take)
        close_paras = paragraphs_for_chars(close_budget)

        plans: List[Dict] = []
        plans.append({"index": 0, "phase": OPENING[0], "brief": opening_brief,
                      "budget_chars": body_paras * CORPUS_CHARS_PER_PARA,
                      "budget_paras": body_paras})

        for i in range(n_body):
            phase, default_brief = MIDDLE[i % len(MIDDLE)]
            if middle_briefs:
                brief = middle_briefs[i % len(middle_briefs)]
            else:
                brief = default_brief
            plans.append({"index": len(plans), "phase": phase, "brief": brief,
                          "budget_chars": body_paras * CORPUS_CHARS_PER_PARA,
                          "budget_paras": body_paras})

        plans.append({"index": len(plans), "phase": CLOSING[0],
                      "brief": closing_brief,
                      "budget_chars": close_paras * CORPUS_CHARS_PER_PARA,
                      "budget_paras": close_paras})
        return plans

    # ---------------------------------------------------------- generation
    def _score(self, prior: str, candidate: str):
        if self.discriminator is None:
            return None
        return self.discriminator.score_pair(prior, candidate)

    def _generate_one(self, req: ScriptRequest, plan: Dict,
                      reference: str,
                      recent_block: str = "") -> SectionResult:
        """Generate one section, with the lint gate and the D gate.

        `reference` is the local-continuity block: the bounded tail of
        the previous accepted section, already handed over by
        ReferenceMemory.clear(). `recent_block` is the mid-memory block
        (selected sentences from the earlier sections of the window).
        Both are read ONCE here and then reused for every attempt,
        because a revision is the same generation with a complaint
        appended -- it must see the same context the first attempt saw,
        or the model is being asked to fix a draft from a different
        scene.
        """
        sreq = SectionRequest(index=plan["index"], brief=plan["brief"],
                               budget_chars=plan["budget_chars"],
                               budget_paras=plan.get("budget_paras", 0),
                               query=plan["brief"], theme=req.theme)

        best: Optional[SectionResult] = None
        text = ""
        problems: List[str] = []
        blocking: List[str] = []
        feedback: Optional[Dict] = None

        for attempt in range(1, req.max_attempts + 1):
            result = self.generator.generate_section(
                sreq, prior_tail=reference, max_attempts=1,
                feedback=feedback, recent_block=recent_block)
            text = result.text
            problems = result.problems
            blocking = [p for p in problems
                        if not p.startswith("no sound tags")]

            scored = self._score(self.reference.last_paragraph, text)
            logit = scored.logit if scored else None
            probability = scored.probability if scored else None

            candidate = SectionResult(
                index=plan["index"], text=text,
                accepted=False, problems=problems, attempts=attempt,
                score=probability, raw_logit=logit)

            if scored is not None:
                candidate.accepted = (not blocking and
                                      probability >= req.accept_threshold)
            else:
                # No discriminator wired in: the lint is the only gate.
                candidate.accepted = not blocking

            if candidate.accepted:
                return candidate

            note(f"section {plan['index']} attempt {attempt}: "
                 f"lint={len(blocking)} problem(s), "
                 f"D={probability if probability is not None else 'n/a'}")

            # Keep the best attempt so a section is never empty just
            # because every attempt had a different problem.
            if best is None or (probability is not None and
                                best.score is not None and
                                probability > best.score):
                best = candidate
            elif best is None:
                best = candidate

            if attempt < req.max_attempts:
                complaints = list(blocking)
                if probability is not None and probability < req.accept_threshold:
                    complaints.append(
                        f"a quality judge scored this {probability:.2f}, "
                        f"below the {req.accept_threshold:.2f} threshold")
                feedback = {"text": text, "complaints": complaints}

        return best if best is not None else SectionResult(
            index=plan["index"], text=text, accepted=False,
            problems=problems, attempts=req.max_attempts)

    # ------------------------------------------------------------- memory
    def _compress(self, text: str, section_index: int) -> List[Dict]:
        """Compress an accepted section into memory entries.

        Compression is G's own work. A failure here is NOT fatal: the
        section still stands, it just does not contribute to the memory.
        Losing one section's worth of memory is much better than losing
        the section.

        The output format is enforced by MEMORY_GRAMMAR, a GBNF grammar
        attached to the call, exactly like the script's cue tags. A 3B
        model asked to summarize will otherwise start with "Compressing
        the section..." or "Sure! Here are the key facts:", and those
        lines become memory items -- the buffer fills with the model's
        commentary about the task instead of with the task's facts.
        """
        if not self.compress or not text.strip():
            return []

        try:
            content = self.generator.invoke([
                {"role": "system", "content": COMPRESS_PROMPT},
                {"role": "user", "content": text[:6000]},
            ], grammar=MEMORY_GRAMMAR)
            parsed = parse_memory_entries(content or "")
        except Exception as e:
            note(f"memory compression failed for section {section_index}: {e}")
            return []

        # Keep the buffer small. Four statements per section, 12 slots
        # total, means the buffer spans roughly the last three sections
        # of facts -- long enough to hold the arc, short enough to leave
        # the prompt room for the actual text.
        return parsed[:4]

    # --------------------------------------------------------------- run
    def run(self, req: ScriptRequest, on_section=None) -> ScriptResult:
        """Run the whole script.

        `on_section(index, total, section_result)` is called after each
        section is finished, for the caller that wants a live
        heartbeat. It is a callback rather than a return value because
        a 10-minute script is several minutes of generation and a
        caller that only learns the result at the end has no way to
        show progress.
        """
        plans = self.plan(req)
        total = len(plans)
        result = ScriptResult(theme=req.theme,
                              minutes_requested=req.minutes)
        note(f"plan: {len(plans)} sections, "
             f"{req.total_chars} chars budget "
             f"({req.minutes:.1f} min at "
             f"{EFFECTIVE_CHARS_PER_SEC:.2f} chars/sec delivered)")

        self.memory.clear()
        self.reference.clear_all()
        self.mid_memory.clear_all()
        accepted_texts: List[str] = []
        # What is LEFT of the budget, in characters. It is recomputed
        # from the ACTUAL text produced, not from the plan, because the
        # budget is a hint to the model and models do not hit hints.
        #
        # A section that comes in short leaves more for the next one; a
        # section that comes in long eats into the close. That is the
        # behaviour a "10 minute script" means.
        remaining = req.total_chars
        # The model's YIELD: how many characters it writes per paragraph
        # asked for.
        #
        # This is the number that says how big a section the model will
        # actually produce, and it is measured rather than assumed. The
        # corpus's paragraphs average CORPUS_CHARS_PER_PARA (622), but
        # a model that has not been tuned to the corpus writes shorter
        # ones -- measured at 363 characters a paragraph against the
        # base model, which is why asking for 2 corpus paragraphs got
        # 875 characters and not 1,244.
        #
        # Asking for `fair_chars / chars_per_para` paragraphs is
        # therefore the request that actually lands the target.
        #
        # And it converges to the corpus unit ON ITS OWN: once the model
        # is fine-tuned and writes 622-character paragraphs, the
        # measurement becomes 622 and the calibration stops scaling.
        # Nothing has to be retuned when the model changes.
        requested_paras = 0
        produced_total = 0

        for plan_index, plan in enumerate(plans):
            # ---- the budget for THIS section -------------------------
            # A fair share of what is left, over the sections that are
            # left, sized by the measured yield.
            sections_left = len(plans) - plan_index
            fair_chars = int(remaining / max(1, sections_left))

            if requested_paras > 0:
                chars_per_para = produced_total / requested_paras
            else:
                chars_per_para = CORPUS_CHARS_PER_PARA
            # A yield outside this band is a mis-measurement, not a
            # model behaviour: below 100 characters a paragraph the
            # model wrote almost nothing, and above twice the corpus
            # unit it is writing paragraphs that do not match the
            # format contract.
            chars_per_para = min(max(chars_per_para, 100.0),
                                 CORPUS_CHARS_PER_PARA * 2)

            paras = max(1, int(round(fair_chars / chars_per_para)))
            paras = min(paras, MAX_SECTION_PARAS)

            if plan["phase"] == "close":
                # The close never gets LESS than the plan reserved for
                # it, because the close is the one part of a hypnosis
                # script that cannot be cut.
                paras = max(paras, plan["budget_paras"])
                # ...unless the body already blew the budget. A script
                # that is two minutes over is as wrong as one with no
                # close, and at that point the only thing left is to
                # keep the overshoot as small as possible.
                if remaining <= 0:
                    paras = 1

            budget_chars = paras * CORPUS_CHARS_PER_PARA
            plan = dict(plan, budget_chars=budget_chars,
                        budget_paras=paras)

            # ---- CLEAR: hand the reference over to this section --------
            # The previous section was dumped at the end of the last
            # iteration. Clearing here means the reference is consumed
            # exactly once, and a stale one cannot leak forward if a
            # dump was skipped.
            #
            # It is called ONCE PER SECTION, before the attempt loop.
            # If it were called per attempt, the second attempt -- the
            # revision -- would generate with no continuity at all.
            reference = self.reference.clear()

            # ---- MID: relevant sentences from the earlier window -----
            # Rendered once per section, like the reference: a revision
            # must see the same context the first attempt saw.
            recent_block = self.mid_memory.render()

            section = self._generate_one(req, plan, reference,
                                         recent_block)

            if not section.text.strip():
                result.stopped_early = True
                result.stop_reason = f"section {plan['index']} produced no text"
                note(result.stop_reason)
                break

            accepted_texts.append(section.text.strip())
            result.sections.append(section)
            produced = len(section.text.strip())
            remaining -= produced
            requested_paras += plan["budget_paras"]
            produced_total += produced

            # The heartbeat fires HERE, not at the end of the run. A
            # section is the unit of work, so a section finishing is
            # the only honest progress signal there is.
            if on_section is not None:
                try:
                    on_section(plan["index"], total, section)
                except Exception as e:
                    # A broken progress callback must not kill the run.
                    note(f"progress callback failed: {e}")

            # ---- DUMP: the decoder's output becomes the next reference -
            # Whatever text actually went into the script is what the
            # next section must continue. Dumping the accepted text
            # rather than the best-attempt text is what keeps the
            # reference and the script from diverging.
            self.reference.dump(section.text, section_index=plan["index"])
            # The mid tier keeps a rolling window of accepted sections.
            # Pushed here, after acceptance, for the same reason the
            # reference is dumped here: what actually went into the script
            # is what later sections must stay continuous with.
            self.mid_memory.push(section.text)

            for entry in self._compress(section.text, plan["index"]):
                try:
                    self.memory.write(entry["body"], kind=entry["kind"],
                                      section_index=plan["index"])
                except Exception as e:
                    note(f"memory write failed: {e}")

            if plan["phase"] == "close":
                break

        result.text = "\n\n".join(accepted_texts)
        result.chars = len(result.text)
        result.requested_chars = requested_paras * CORPUS_CHARS_PER_PARA
        result.hit_rate = (produced_total / result.requested_chars
                           if result.requested_chars else 0.0)
        result.memory = self.memory.snapshot()
        result.mid_memory = self.mid_memory.snapshot()
        result.reference = self.reference.snapshot()

        if result.stopped_early:
            note(f"stopped early: {result.stop_reason}")
        note(f"done: {len(result.sections)} sections, {result.chars} chars, "
             f"{result.minutes_produced:.2f} min "
             f"(asked for {req.minutes:.1f} min, "
             f"hit rate {result.hit_rate:.2f})")

        if self.state_file:
            self._save_state(result)

        return result

    def _save_state(self, result: ScriptResult) -> None:
        path = Path(self.state_file)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({
            "script": result.text,
            "summary": result.to_dict(),
        }, ensure_ascii=False, indent=2), encoding="utf-8")


def build_pipeline(generator_base_url: str = "http://127.0.0.1:8080/v1",
                   discriminator_endpoint: str = "http://127.0.0.1:8081/rerank",
                   generator_model: str = "generator",
                   discriminator_model: str = "discriminator",
                   memory_capacity: int = 12,
                   memory_max_chars: int = 2400,
                   state_file: Optional[str] = None) -> ScriptPipeline:
    """Wire the whole thing up from two URLs.

    G and D run in SEPARATE llama-server processes, on separate ports.
    They are separate models with separate VRAM needs, and a 6 GB card
    cannot hold both models plus two KV caches at once -- the pipeline
    is sequential, not concurrent, so the two servers are started and
    stopped around the run (or share the card with G loaded and D
    loaded on demand).
    """
    from AI.chains.discriminator import DiscriminatorChain
    from AI.chains.generator import build_llm

    llm = build_llm(generator_base_url, generator_model)
    memory = MemoryLayer(capacity=memory_capacity, max_chars=memory_max_chars)
    # The SAME layer goes to both. The pipeline writes into it and the
    # generator reads out of it. ScriptPipeline also wires them
    # together in its constructor, so this is belt and braces -- but
    # belt and braces is the right amount of care for a failure that
    # is invisible from the outside.
    generator = GeneratorChain(llm, memory=memory)
    discriminator = DiscriminatorChain(endpoint=discriminator_endpoint,
                                      model=discriminator_model)
    # The reference memory's bound is CONTEXT_CHARS by default -- the
    # same number the dataset builder uses. Do not tune it separately:
    # the chain and the dataset have to agree.
    reference = ReferenceMemory()
    return ScriptPipeline(generator=generator, discriminator=discriminator,
                          memory=memory, reference=reference,
                          state_file=state_file)
