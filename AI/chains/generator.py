# -*- coding: utf-8 -*-
"""
G's chain: the generator, served by llama.cpp behind an OpenAI-compatible
endpoint.

    from AI.chains.generator import GeneratorChain
    gen = GeneratorChain(base_url="http://127.0.0.1:8080/v1")
    text = gen.generate("a lighthouse at dusk", budget_chars=1800)

HOW G IS SERVED
---------------
G is a GGUF file served by `llama-server`:

    llama-server.exe --model AI/model/gguf/<name>-Q4_K_M.gguf \
        --host 127.0.0.1 --port 8080 --ctx-size 8192 --jinja

`llama-server` exposes an OpenAI-compatible API, so `ChatOpenAI` talks to it
with a `base_url` and an API key it does not check. That is the whole
point of using LangChain here: the chain is written against a contract, and
the contract is "an OpenAI-compatible chat endpoint", which happens to be
served locally.

`--jinja` matters: it makes llama-server apply the model's own chat
template (Llama 3.2's), so the prompt formatting matches what the model
was trained on. Without it, llama-server uses a built-in template that
does not match, and the model sees a prompt shape it never saw.

THE FORMAT CONTRACT IS A GRAMMAR, NOT A HOPE
--------------------------------------------
The script format has exactly nine allowed cue tags:

    [laugh] [chuckle] [sigh] [gasp] [cough] [clear throat] [sniff]
    [groan] [shush]

Everything else in square brackets is a violation. The linter
(`AI/datapipeline/build_dataset.py:lint_paragraphs`) rejects any other
bracketed tag -- which means an SFX cue like `[SFX: rain]` must be
OUT-OF-BAND, carried in a separate channel, not inline in the text.

llama.cpp's `llama-server` accepts a GBNF grammar on the request, which
makes the model *unable* to emit a disallowed tag. The grammar below is
therefore the primary format enforcement, and the linter is the backstop
for the case where the server is not llama.cpp (or the grammar was not
passed).

THE DURATION BUDGET
-------------------
One number in minutes -> a character budget -> sections generated one at a
time against a RUNNING remaining budget.

The conversion constant is **22.84 characters per second**, measured, not
guessed:

    AI/logs/generate_103515_096338.log
        32,375 characters -> 1,417.29 seconds of audio
        32,375 / 1,417.29 = 22.84 chars/sec

An earlier constant of 11.9 chars/sec was wrong by 1.92x and made every
script twice as long as requested. `architecture.md` independently puts it
at ~22.2.

The budget is applied per SECTION, not by asking for one giant script and
trimming it. A giant request produces a giant generation that overshoots,
and trimming the tail of a hypnosis script removes its ending -- the one
part that has to be there.
"""

import json
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

ROOT = Path(os.environ.get("SAMMONIC_ROOT") or
            str(Path(__file__).resolve().parent.parent.parent))
sys.path.insert(0, str(ROOT))

from AI.chains.memory import MemoryLayer  # noqa: E402

# The nine cue tags the format allows. Imported from the dataset builder
# rather than retyped: a second copy would drift, and a model tuned to a
# drifted prompt produces scripts the linter then rejects.
from AI.datapipeline.build_dataset import (  # noqa: E402
    ALLOWED_TAGS,
    SYSTEM_PROMPT,
    continuation_prompt,
    length_hint,
    lint_paragraphs,
    opening_prompt,
    paragraphs_for_chars,
)

# --- duration ---------------------------------------------------------
# MEASURED, not estimated. See the module docstring.
CHARS_PER_SEC = 22.84
# The renderer slows the audio down (tempo 0.5) to make the delivery
# hypnotic rather than rushed, which halves the effective speaking rate.
# The budget has to be computed against the DELIVERED rate, not the
# natural one.
TEMPO = 0.5
EFFECTIVE_CHARS_PER_SEC = CHARS_PER_SEC * TEMPO

# --- the GBNF grammar -------------------------------------------------
# Passed to llama-server as the `grammar` field. It makes the model
# physically unable to emit a disallowed bracketed tag.
#
#     root    ::= text (tag text?)*\n    text    ::= [^\x5B]+\n    tag     ::= "[" tagname "]"\n    tagname ::= one of the nine allowed tags\n
#
# The body is deliberately permissive: the grammar constrains the TAG
# vocabulary, not the prose. A grammar that tried to constrain prose
# would fight the model and produce stilted text.
#
# \x5B is "[". It is written as a hex escape on purpose: a negated
# character class that contains a literal "[" has to be escaped, and
# that is exactly the kind of thing that gets "tidied" into a bug.
#
# The trailing `text?` is optional so the section may END with a tag
# ("... [laugh]"), which is what the model naturally does. The first
# `text` is NOT optional, because a grammar whose root accepts the
# empty string lets llama.cpp consider the generation finished before
# the model has written anything.
#
# VERIFIED against llama-server b12921: the grammar parses, and a
# generation under it came back with two blank-line-separated
# paragraphs and only [sigh] and [laugh].
GBNF_GRAMMAR = (
    'root    ::= text (tag text?)*\n'
    'text    ::= [^\\x5B]+\n'
    'tag     ::= "[" tagname "]"\n'
    'tagname ::= "laugh" | "chuckle" | "sigh" | "gasp" | "cough" | '
    '"clear throat" | "sniff" | "groan" | "shush"'
)


def note(message):
    print(f"[chain:g] {message}", flush=True)


@dataclass
class SectionRequest:
    """One section's brief."""

    index: int
    brief: str
    budget_chars: int
    query: str = ""          # what to pull out of memory for this section
    attempt: int = 0
    # The script's theme. Only the FIRST section's prompt uses it, but
    # it lives on the request because the request is what the pipeline
    # already has.
    theme: str = ""
    # The section's size in PARAGRAPHS. This is the unit the length
    # instruction is actually in, so it is carried explicitly rather
    # than re-derived from budget_chars -- re-deriving loses a
    # calibration nudge to rounding.
    budget_paras: int = 0


@dataclass
class SectionResult:
    """What came back, and what the gate thought of it."""

    index: int
    text: str
    accepted: bool
    problems: List[str] = field(default_factory=list)
    attempts: int = 1
    score: Optional[float] = None
    raw_logit: Optional[float] = None

    @property
    def chars(self) -> int:
        return len(self.text)


class GeneratorChain:
    """G, wrapped as a chain.

    `llm` is a `langchain_openai.ChatOpenAI` pointed at llama-server.
    `memory` is the `MemoryLayer` that carries the script's state between
    sections.
    """

    def __init__(self, llm, memory: Optional[MemoryLayer] = None,
                 temperature: float = 0.8, top_p: float = 0.9,
                 max_tokens: int = 1200, grammar: Optional[str] = None,
                 request_extra: Optional[Dict] = None):
        self.llm = llm
        self.memory = memory if memory is not None else MemoryLayer()
        self.temperature = temperature
        self.top_p = top_p
        self.max_tokens = max_tokens
        self.grammar = grammar if grammar is not None else GBNF_GRAMMAR
        # Extra fields merged into every request body. This is how
        # llama.cpp-specific options (grammar, samplers, cache settings)
        # reach the server through an OpenAI-shaped client.
        self.request_extra = dict(request_extra or {})

    # ------------------------------------------------------------ prompts
    def _messages(self, brief: str, memory_block: str,
                  prior_tail: str, theme: str = "",
                  index: int = 0,
                  recent_block: str = "") -> List[Dict[str, str]]:
        """Build the prompt for one section.

        The prompt has five parts, in this order:
          1. the system prompt  (the format contract)
          2. the memory block   (long-range consistency: compressed facts)
          3. the recent block   (mid continuity: relevant earlier sentences)
          4. the prior tail     (local continuity: the previous section)
          5. the brief          (what this section must do)

        The order matters: oldest context furthest from the generation
        point, the immediately previous section closest to it.

        THE USER TURN IS BUILT BY THE SHARED FUNCTIONS, not retyped:

            index 0 -> build_dataset.opening_prompt(theme)
            index n -> build_dataset.continuation_prompt(
                            prior_tail, recent=recent_block)

        Those are the same functions the dataset builder uses for its
        samples, so the chain's user turn is a strict EXTENSION of the
        training prompt (it adds the brief block after the shared
        instruction). A model trained on a stateless "continue" prompt
        and served a carried one sees a request shape it was never
        trained on, and the mismatch costs more than the memory gains.
        """
        system = SYSTEM_PROMPT
        if memory_block:
            system = f"{system}\n\n{memory_block}"

        # THE LENGTH INSTRUCTION IS IN PARAGRAPHS, NOT CHARACTERS.
        #
        # The old wording was "Keep it under N characters", and it was
        # the worst of the lot: measured against the base model it
        # produced 0.59-0.60 of the requested length, because a ceiling
        # is an invitation to stop early. See build_dataset.length_hint
        # for the full measurement.
        #
        # The unit is the CORPUS's unit (622 characters a paragraph,
        # measured), because that is what the model will be fine-tuned
        # on. An instruction in a different unit than the training data
        # teaches a mapping that does not hold at serve time.
        n_paras = getattr(self, "_budget_paras", 0) or paragraphs_for_chars(
            self._current_budget_hint())

        extra = (
            "Write the next section of the script.\n\n"
            f"Section brief:\n{brief.strip()}\n\n"
            + length_hint(n_paras)
        )

        if index == 0:
            user = opening_prompt(theme, extra=extra)
        else:
            user = continuation_prompt(prior_tail.strip(), extra=extra,
                                       recent=recent_block)

        return [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]

    def _current_budget_hint(self) -> int:
        return getattr(self, "_budget_hint", 1800)

    def _max_tokens_for_budget(self) -> int:
        """The token ceiling for the current section.

        The section's size is a HINT to the model ("write about N
        paragraphs"), and the token limit is the hard stop that makes
        the hint real -- a section that is cut off mid-sentence is a
        broken script, not a short one.

        So the ceiling has to be derived from the budget rather than
        fixed. Llama 3.2's tokenizer averages a little under four
        characters per token for English prose; 3.5 is the safe side,
        because an over-estimate costs a few tokens of generation time
        and an under-estimate truncates the section.
        """
        ceiling = self.max_tokens
        hint = self._current_budget_hint()
        if hint:
            needed = int(hint / 3.5) + 100
            ceiling = max(ceiling, needed)
        return ceiling

    # ------------------------------------------------------------ calling
    def invoke(self, messages: List[Dict[str, str]],
               grammar: Optional[str] = None) -> str:
        """Call G with an EXPLICIT grammar (or none).

        `grammar=None` means "use the chain's own grammar" -- the script
        format contract. Pass `grammar=""` for no grammar at all, or a
        grammar string to use a different one.

        The memory compressor uses this to attach MEMORY_GRAMMAR, which
        is a different format contract for a different job. Both are
        GBNF, so both are enforced by the same server.
        """
        return self._invoke(messages, grammar=grammar)

    def _invoke(self, messages: List[Dict[str, str]],
                grammar: Optional[str] = None) -> str:
        """Call G, with llama.cpp's grammar attached when we can.

        `ChatOpenAI.invoke` takes the messages as its FIRST argument and
        the per-call options as keyword arguments. `extra_body` is the
        one that matters here: the OpenAI client merges it into the
        request JSON, and llama-server reads `grammar` from the top
        level of the request, so this is how the format contract
        reaches it.
        """
        kwargs = {
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": self._max_tokens_for_budget(),
        }
        extra = dict(self.request_extra)
        g = self.grammar if grammar is None else grammar
        if g:
            # An explicit grammar beats request_extra's, because the
            # caller asked for a SPECIFIC contract for this call.
            extra["grammar"] = g
        if extra:
            kwargs["extra_body"] = extra

        result = self.llm.invoke(messages, **kwargs)
        content = result.content
        if isinstance(content, list):
            # Some OpenAI-compatible servers return content as a list of
            # parts. Flatten it rather than assume a string.
            content = "".join(
                part.get("text", "") if isinstance(part, dict) else str(part)
                for part in content)
        return (content or "").strip()

    # ----------------------------------------------------------- sections
    def generate_section(self, req: SectionRequest, prior_tail: str = "",
                         max_attempts: int = 1,
                         feedback: Optional[Dict] = None,
                         recent_block: str = "") -> SectionResult:
        """Generate one section, with the lint gate.

        The memory selection is done per attempt, because a revision is
        prompted differently and may need different facts.

        `feedback` carries a previous, rejected attempt:
            {"text": "<the rejected text>", "complaints": ["..."]}

        The rejected text is put back into the conversation as the
        assistant's own turn, with the specific complaints in the user
        turn after it. This is the only revision mechanism there is: the
        model is asked to fix ITS OWN output, not to regenerate from
        scratch, because a fresh generation drifts further from the
        intended content than a corrected one does.
        """
        self._budget_hint = req.budget_chars
        self._budget_paras = req.budget_paras or paragraphs_for_chars(
            req.budget_chars)

        selected = self.memory.read(req.query or req.brief, top_k=4)
        memory_block = selected.as_prompt()

        messages = self._messages(req.brief, memory_block, prior_tail,
                                  theme=req.theme, index=req.index,
                                  recent_block=recent_block)

        if feedback and feedback.get("text"):
            messages = messages + [
                {"role": "assistant", "content": feedback["text"]},
                {"role": "user", "content": self._revision_prompt(
                    feedback.get("complaints") or [])},
            ]

        text = ""
        problems: List[str] = []
        for attempt in range(1, max_attempts + 1):
            text = self._invoke(messages)
            problems = lint_paragraphs(text)
            # The linter reports everything, including soft signals. The
            # only soft one is "no sound tags at all" -- the linter itself
            # says tagless scripts are allowed when intentional. Every
            # other problem (illegal tags, emoji, long paragraphs, missing
            # space after a period) breaks the contract or the TTS format,
            # so it is blocking and triggers a revision.
            blocking = [p for p in problems
                        if not p.startswith("no sound tags")]
            if not blocking:
                return SectionResult(index=req.index, text=text,
                                     accepted=True, attempts=attempt)

            note(f"section {req.index} attempt {attempt}: "
                 f"{len(blocking)} format violation(s)")
            if attempt < max_attempts:
                # Revise: show the model what it did wrong and ask again.
                messages = messages + [
                    {"role": "assistant", "content": text},
                    {"role": "user", "content": self._revision_prompt(blocking)},
                ]

        return SectionResult(index=req.index, text=text, accepted=False,
                             problems=problems, attempts=max_attempts)

    @staticmethod
    def _revision_prompt(complaints: List[str]) -> str:
        """The message that asks G to fix its own output."""
        return (
            "That draft has problems:\n- "
            + "\n- ".join(complaints)
            + "\n\nRewrite the section. Keep the same content and meaning; "
              "change only what the problems above require."
        )

    # ------------------------------------------------------------ budgets
    @staticmethod
    def budget_for_minutes(minutes: float) -> int:
        """Characters for a script of `minutes` at the delivered rate."""
        seconds = float(minutes) * 60.0
        return int(seconds * EFFECTIVE_CHARS_PER_SEC)

    @staticmethod
    def minutes_for_chars(chars: int) -> float:
        """The inverse, for reporting."""
        return chars / (EFFECTIVE_CHARS_PER_SEC * 60.0)


def build_llm(base_url: str, model: str, api_key: str = "sk-local",
              temperature: float = 0.8, top_p: float = 0.9,
              max_tokens: int = 1200, timeout: float = 600.0):
    """Build the `ChatOpenAI` client pointed at llama-server.

    `api_key` is not checked by llama-server, but the OpenAI client
    refuses to send a request without one, so a placeholder is used.
    """
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=model,
        base_url=base_url,
        api_key=api_key,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        timeout=timeout,
        # llama.cpp does not care about retries the way a hosted API does;
        # one retry is plenty and keeps a failed section from hanging the
        # whole run.
        max_retries=1,
    )


def serve_command(gguf_path, port: int = 8080, ctx_size: int = 8192,
                  n_gpu_layers: int = 99, extra: Optional[List[str]] = None):
    """The `llama-server` command line for a G checkpoint.

    `--jinja` is required: it makes the server apply the model's own chat
    template. `--pooling rank --reranking` is NOT here -- that is D's
    server, not G's.
    """
    cmd = [
        "llama-server.exe",
        "--model", str(gguf_path),
        "--host", "127.0.0.1",
        "--port", str(port),
        "--ctx-size", str(ctx_size),
        "--n-gpu-layers", str(n_gpu_layers),
        "--jinja",
    ]
    if extra:
        cmd += list(extra)
    return cmd
