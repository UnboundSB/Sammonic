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
    ReferenceMemory,
    parse_memory_entries,
)

# The session arc, from the system prompt's own description. The briefs
# are the pipeline's interpretation of it; the system prompt is the
# model's interpretation. Keeping the arc in one list makes the section
# plan inspectable.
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
    stopped_early: bool = False
    stop_reason: str = ""

    @property
    def minutes_produced(self) -> float:
        return self.chars / (EFFECTIVE_CHARS_PER_SEC * 60.0)

    def to_dict(self) -> Dict:
        return {
            "theme": self.theme,
            "minutes_requested": self.minutes_requested,
            "minutes_produced": round(self.minutes_produced, 2),
            "chars": self.chars,
            "sections": len(self.sections),
            "stopped_early": self.stopped_early,
            "stop_reason": self.stop_reason,
            "memory": self.memory,
            "reference": self.reference,
        }


class ScriptPipeline:
    """G + D + memory, wired together."""

    def __init__(self, generator: GeneratorChain,
                 discriminator=None,
                 memory: Optional[MemoryLayer] = None,
                 reference: Optional[ReferenceMemory] = None,
                 compress: bool = True,
                 state_file: Optional[str] = None):
        self.generator = generator
        self.discriminator = discriminator
        self.memory = memory if memory is not None else MemoryLayer()
        # The local-continuity tier. The VERBATIM previous section, with
        # a dump/clear lifecycle. See AI/chains/memory.py:ReferenceMemory.
        self.reference = reference if reference is not None else ReferenceMemory()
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
    def plan(self, req: ScriptRequest) -> List[Dict]:
        """The section briefs and their character budgets.

        The plan is built BEFORE any generation, from the requested
        duration alone. That is deliberate: the number of sections is a
        function of the duration, and a duration that changes halfway
        through would change the shape of the script.
        """
        remaining = req.total_chars
        plans: List[Dict] = []
        i = 0
        while remaining > req.tail_reserve_chars:
            phase, brief = ARC[i % len(ARC)]
            # The closing phase gets the last slice, whatever is left.
            if phase == "close":
                take = remaining
            else:
                take = min(req.section_chars, remaining)
            take = max(200, take)
            plans.append({"index": len(plans), "phase": phase, "brief": brief,
                          "budget_chars": take})
            remaining -= take
            i += 1
            if len(plans) > 64:      # a hard ceiling, not a guess
                break
        return plans

    # ---------------------------------------------------------- generation
    def _score(self, prior: str, candidate: str):
        if self.discriminator is None:
            return None
        return self.discriminator.score_pair(prior, candidate)

    def _generate_one(self, req: ScriptRequest, plan: Dict,
                      reference: str) -> SectionResult:
        """Generate one section, with the lint gate and the D gate.

        `reference` is the local-continuity block: the bounded tail of
        the previous accepted section, already handed over by
        ReferenceMemory.clear(). It is read ONCE here and then reused
        for every attempt, because a revision is the same generation
        with a complaint appended -- it must see the same context the
        first attempt saw, or the model is being asked to fix a draft
        from a different scene.
        """
        sreq = SectionRequest(index=plan["index"], brief=plan["brief"],
                               budget_chars=plan["budget_chars"],
                               query=plan["brief"], theme=req.theme)

        best: Optional[SectionResult] = None
        text = ""
        problems: List[str] = []
        blocking: List[str] = []
        feedback: Optional[Dict] = None

        for attempt in range(1, req.max_attempts + 1):
            result = self.generator.generate_section(
                sreq, prior_tail=reference, max_attempts=1,
                feedback=feedback)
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
    def run(self, req: ScriptRequest) -> ScriptResult:
        plans = self.plan(req)
        result = ScriptResult(theme=req.theme,
                              minutes_requested=req.minutes)
        note(f"plan: {len(plans)} sections, "
             f"{req.total_chars} chars budget "
             f"({req.minutes:.1f} min at "
             f"{EFFECTIVE_CHARS_PER_SEC:.2f} chars/sec delivered)")

        self.memory.clear()
        self.reference.clear_all()
        accepted_texts: List[str] = []

        for plan in plans:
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

            section = self._generate_one(req, plan, reference)

            if not section.text.strip():
                result.stopped_early = True
                result.stop_reason = f"section {plan['index']} produced no text"
                note(result.stop_reason)
                break

            accepted_texts.append(section.text.strip())
            result.sections.append(section)

            # ---- DUMP: the decoder's output becomes the next reference -
            # Whatever text actually went into the script is what the
            # next section must continue. Dumping the accepted text
            # rather than the best-attempt text is what keeps the
            # reference and the script from diverging.
            self.reference.dump(section.text, section_index=plan["index"])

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
        result.memory = self.memory.snapshot()
        result.reference = self.reference.snapshot()

        if result.stopped_early:
            note(f"stopped early: {result.stop_reason}")
        note(f"done: {len(result.sections)} sections, {result.chars} chars, "
             f"{result.minutes_produced:.2f} min")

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
