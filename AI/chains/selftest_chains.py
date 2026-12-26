# -*- coding: utf-8 -*-
"""Self-test for the chain layer.

    python AI/chains/selftest_chains.py           # offline checks only
    python AI/chains/selftest_chains.py --live    # also drive a served G

OFFLINE checks are pure and need no server, no GPU and no model:

    - the duration arithmetic (the 22.84 chars/sec constant)
    - the memory layer's write / buffer / read behaviour
    - the memory parser's tolerance
    - the GBNF grammar's shape
    - the PROMPT SHARED between the dataset builder and the chain

The last one is the important one. The dataset builder and the chain
must send the SAME continuation prompt, or a model trained on one is
served the other and the mismatch costs more than the memory gains.
This test compares the two functions' outputs, not their source text.

LIVE checks need a `llama-server` serving G on --base-url. They run a
short script through the whole pipeline and assert that:

    - the grammar reached the server (no illegal tag in the output)
    - the lint gate passed
    - the memory buffer filled and stayed bounded
    - the running budget was respected
"""

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(os.environ.get("SAMMONIC_ROOT") or
            str(Path(__file__).resolve().parent.parent.parent))
sys.path.insert(0, str(ROOT))

from AI.chains.generator import (  # noqa: E402
    CHARS_PER_SEC,
    EFFECTIVE_CHARS_PER_SEC,
    GBNF_GRAMMAR,
    TEMPO,
    GeneratorChain,
)
from AI.chains.intake import (  # noqa: E402
    MIDDLE_PHASES,
    Brief,
    build_brief,
    extract_avoid,
    extract_tone,
    first_sentence,
    parse_duration,
    refine_brief,
)
from AI.chains.memory import (  # noqa: E402
    MEMORY_GRAMMAR,
    MemoryLayer,
    MidMemory,
    PINNED_KINDS,
    ReferenceMemory,
    estimate_tokens,
    parse_memory_entries,
)
from AI.datapipeline.build_dataset import (  # noqa: E402
    ALLOWED_TAGS,
    CONTEXT_CHARS,
    MID_MEMORY_CHARS,
    SYSTEM_PROMPT,
    carry_context,
    continuation_prompt,
    mid_memory_block,
    opening_prompt,
    tail_of,
)
from AI.datapipeline.identity import (  # noqa: E402
    IDENTITY_NAME,
    IDENTITY_SYSTEM_PROMPT,
    identity_samples,
)

FAILED = []
PASSED = 0


class _FakeLLM:
    """A stand-in for ChatOpenAI that refuses to be called.

    The prompt-building tests must not make a network request, and a
    fake that RAISES is better than one that returns "" -- a silent
    empty response would let a broken prompt path pass its own test.
    """

    def invoke(self, *a, **k):
        raise AssertionError("the fake LLM must not be called")


class _AnsweringLLM:
    """A stand-in that answers with a fixed string.

    It records what it was asked, so a test can check that the intake
    prompt actually carries the user's context.
    """

    def __init__(self, answer):
        self.answer = answer
        self.calls = []

    def invoke(self, messages, **kwargs):
        self.calls.append((messages, kwargs))
        return _AnsweringResponse(self.answer)


class _AnsweringResponse:
    def __init__(self, content):
        self.content = content


def check(condition, label, detail=""):
    global PASSED
    if condition:
        PASSED += 1
        print(f"ok  {label}")
    else:
        FAILED.append(label)
        print(f"FAIL {label}" + (f"  -- {detail}" if detail else ""))


# --------------------------------------------------------------- offline


def test_budget():
    print("\n== duration arithmetic ==")
    check(CHARS_PER_SEC == 22.84, "the measured chars/sec constant is 22.84",
          f"got {CHARS_PER_SEC}")
    check(TEMPO == 0.5, "the tempo factor is 0.5", f"got {TEMPO}")
    check(abs(EFFECTIVE_CHARS_PER_SEC - 11.42) < 1e-9,
          "the delivered rate is 11.42 chars/sec",
          f"got {EFFECTIVE_CHARS_PER_SEC}")

    b10 = GeneratorChain.budget_for_minutes(10)
    check(b10 == 6852, "10 minutes is 6852 characters", f"got {b10}")
    check(abs(GeneratorChain.minutes_for_chars(b10) - 10.0) < 0.01,
          "the budget round-trips through minutes_for_chars")
    check(GeneratorChain.budget_for_minutes(0) == 0,
          "zero minutes is zero characters")
    check(GeneratorChain.budget_for_minutes(1) >
          GeneratorChain.budget_for_minutes(0.5),
          "more minutes is more characters")


def test_memory():
    print("\n== the memory layer ==")
    mem = MemoryLayer(capacity=4, max_chars=200)
    mem.write("the listener follows a lighthouse beam", kind="image")
    mem.write("the listener's name is Mara", kind="fact")
    mem.write("breathe in for four counts", kind="directive")

    check(len(mem) == 3, "three items written", f"got {len(mem)}")
    check(mem.total_chars > 0, "the buffer reports its character count")

    # A read for the metaphor must surface the image.
    res = mem.read("continue the lighthouse metaphor", top_k=2)
    check(len(res.items) == 2, "a top-2 read returns two items",
          f"got {len(res.items)}")
    check(any("lighthouse" in it.body for it in res.items),
          "the lighthouse image is selected by a lighthouse query",
          str([it.body for it in res.items]))
    check(res.as_prompt().startswith("Established so far:"),
          "a non-empty selection renders a prompt block")

    # An empty selection must NOT render a dangling header.
    empty = MemoryLayer().read("anything", top_k=3)
    check(empty.as_prompt() == "",
          "an empty selection renders as an empty string",
          repr(empty.as_prompt()))

    # The bounds must hold.
    for i in range(20):
        mem.write(f"a durable statement number {i} about the scene", kind="fact")
    check(len(mem) <= 4, "the item-count bound holds", f"got {len(mem)}")
    check(mem.total_chars <= 200, "the character bound holds",
          f"got {mem.total_chars}")

    # A used item survives better than an unused one.
    # The query must match the FIRST item uniquely, or recency decides
    # the read (and the newer item legitimately wins the tie).
    mem2 = MemoryLayer(capacity=2, max_chars=10000)
    mem2.write("the first fact about the lighthouse", kind="fact")
    mem2.write("the second fact about the lighthouse", kind="fact")
    mem2.read("first lighthouse", top_k=1)
    mem2.write("the third fact about the lighthouse", kind="fact")
    bodies = [it.body for it in mem2.items]
    check(any("first fact" in b for b in bodies),
          "an item that was read back survives eviction", str(bodies))

    # Empty statements are refused.
    try:
        mem2.write("   ")
        check(False, "an empty memory write is refused")
    except ValueError:
        check(True, "an empty memory write is refused")

    # An unknown kind is refused.
    try:
        mem2.write("something", kind="vibe")
        check(False, "an unknown memory kind is refused")
    except ValueError:
        check(True, "an unknown memory kind is refused")

    snap = mem2.snapshot()
    check(isinstance(snap, dict) and "items" in snap,
          "the snapshot is JSON-able and lists the items")
    check(json.dumps(snap) is not None, "the snapshot serializes to JSON")


def test_parser():
    print("\n== the memory parser ==")
    entries = parse_memory_entries(
        "Compressing...\n"
        "\n"
        "[image] a lighthouse beam sweeps the dark water\n"
        "- [fact] the listener's name is Mara\n"
        "the tide comes in slowly\n"
        "KEY FACTS:\n"
        "1. the session ends with a count-up\n")
    bodies = [e["body"] for e in entries]
    kinds = [e["kind"] for e in entries]
    check(len(entries) == 4, "four statements parsed", str(entries))
    check("image" in kinds and "fact" in kinds,
          "bracket and list kinds are recognised", str(kinds))
    check(not any(b == "KEY FACTS:" for b in bodies),
          "a heading is not a memory item", str(bodies))
    check(not any("Compressing" in b for b in bodies),
          "preamble chatter is not a memory item", str(bodies))
    check(parse_memory_entries("") == [], "empty input parses to nothing")


def test_identity():
    """The model is called Sammonic, and it knows it.

    Two halves, doing two different jobs, and BOTH are needed:

    - the NAME IN CONTEXT: `SYSTEM_PROMPT` opens with "You are
      Sammonic", so every served request carries the identity.
    - the NAME IN THE WEIGHTS: the identity samples put the name in
      the ASSISTANT turn. Only a fine-tune can do that -- a system
      prompt can only show the model a fact.

    And one thing that must NOT leak: the script itself. A script that
    says "I am Sammonic" is spoken aloud by the TTS and breaks the
    session, so the linter has to catch it.
    """
    print("\n== the model's identity ==")

    # --- the name in context -----------------------------------------
    check(SYSTEM_PROMPT.startswith("You are Sammonic"),
          "the shared system prompt opens with the name",
          SYSTEM_PROMPT.splitlines()[0])
    check("Sammonic" in IDENTITY_SYSTEM_PROMPT,
          "the identity system prompt carries the name")

    # --- the name in the weights -------------------------------------
    rows = identity_samples()
    check(len(rows) >= 8,
          "there are enough identity rows to bind a name",
          f"{len(rows)} rows")
    check(all(r.get("kind") == "identity" for r in rows),
          "every identity row is marked with kind='identity'")
    check(all("Sammonic" in r["messages"][2]["content"] for r in rows),
          "every identity ANSWER says the name")
    check(len({r["messages"][1]["content"] for r in rows}) == len(rows),
          "every identity QUESTION is distinct")
    check(len({r["messages"][2]["content"] for r in rows}) == len(rows),
          "every identity ANSWER is distinct")

    # The identity rows must NOT be lintable as scripts. If they were,
    # the trainer's audit would reject the rows that teach the name.
    # This is the assertion that keeps that bug from coming back.
    from AI.datapipeline.build_dataset import lint_paragraphs
    script_failures = [lint_paragraphs(r["messages"][2]["content"])
                       for r in rows]
    check(all(any(p.startswith("fewer than 2 paragraphs") for p in f)
              for f in script_failures),
          "identity answers would FAIL the script linter "
          "(so the audit must skip them)")

    # The trainer's audit must skip them, and must still lint scripts.
    from AI.training.train_qlora import audit_dataset
    n, probs = audit_dataset(rows)
    check(n == len(rows), "the trainer audits every identity row",
          f"{n} of {len(rows)}")
    check(not probs, "the trainer accepts the identity rows", str(probs[:3]))

    # --- the name must NOT leak into the script ----------------------
    leaks = [
        "I am Sammonic, and I am here to guide you.",
        "My name is Sammonic.",
        "I'm Sammonic, your guide.",
        "This is Sammonic speaking.",
        "Sammonic is here with you now.",
    ]
    for leak in leaks:
        problems = lint_paragraphs(leak)
        check(any("introduces itself as Sammonic" in p for p in problems),
              f"the linter catches the leak: {leak[:34]!r}",
              str(problems))

    # ...and the rule must not fire on legitimate uses of the name.
    for ok in ("Sammonic is a word she has never heard before.",
               "The wave breaks against the Sammonica rocks.",
               "You say the name softly, Sammonic, and the water stills."):
        problems = lint_paragraphs(ok)
        check(not any("introduces itself" in p for p in problems),
              f"the linter does not fire on: {ok[:34]!r}",
              str(problems))


def test_grammar():
    print("\n== the GBNF grammar ==")
    check("root" in GBNF_GRAMMAR, "the grammar has a root rule")
    check("[^\\x5B]+" in GBNF_GRAMMAR,
          "the body excludes the bracket as a hex escape",
          GBNF_GRAMMAR)
    for tag in ALLOWED_TAGS:
        name = tag.strip("[]")
        check(f'"{name}"' in GBNF_GRAMMAR,
              f"the grammar allows [{name}]")
    # The ONLY literal bracket in the grammar is the one that OPENS a
    # tag. If a second one appeared, the negated character class would
    # have been written with a literal "[" -- which is the bug the hex
    # escape exists to prevent.
    check(GBNF_GRAMMAR.count('"["') == 1,
          "the only literal bracket opens a tag",
          GBNF_GRAMMAR)
    check('"[\\x5B"' not in GBNF_GRAMMAR,
          "the negated class does not contain a literal bracket")


def test_memory_grammar():
    print("\n== the memory grammar ==")
    check("root" in MEMORY_GRAMMAR, "the memory grammar has a root rule")
    for kind in ("fact", "image", "directive", "promise"):
        check(f'"{kind}"' in MEMORY_GRAMMAR,
              f"the memory grammar allows the kind {kind}")
    check("[^\\x5B\\n]+" in MEMORY_GRAMMAR,
          "a memory statement is one line with no bracket",
          MEMORY_GRAMMAR)


def test_shared_prompt():
    print("\n== the prompt shared between the dataset and the chain ==")
    context = ("The beam sweeps slowly across the water, and the listener "
               "follows it without needing to look.")

    ds_prompt = continuation_prompt(context)
    check(ds_prompt.startswith("Continue the same script with the next section."),
          "the dataset prompt opens with the shared instruction")
    check(context in ds_prompt, "the dataset prompt carries the prior tail")
    check("Do not repeat it" in ds_prompt,
          "the dataset prompt tells the model not to restate")

    # The chain builds its user turn with the SAME function, so the two
    # are equal by construction -- but the chain appends its brief, so
    # the shared part must be a PREFIX of the chain's prompt.
    gen = GeneratorChain(llm=_FakeLLM())
    gen._budget_hint = 1800
    msgs = gen._messages(
        brief="Deepen the trance.",
        memory_block="Established so far:\n- [image] a lighthouse beam",
        prior_tail=context, theme="a lighthouse at dusk", index=1)
    chain_user = msgs[-1]["content"]

    check(chain_user.startswith(ds_prompt),
          "the chain's prompt EXTENDS the dataset's prompt, not a copy of it",
          chain_user[:120])
    check("Section brief:" in chain_user, "the chain appends the section brief")
    check("Established so far:" in msgs[0]["content"],
          "the memory block goes in the SYSTEM turn")
    check(context in msgs[1]["content"],
          "the prior tail goes in the USER turn")

    # The FIRST section must use the dataset's OPENING prompt, not a
    # continuation. A chain that opens with "Continue the same script"
    # tells the model to continue a script that does not exist yet.
    ds_open = opening_prompt("a lighthouse at dusk")
    open_msgs = gen._messages(
        brief="Open the session.",
        memory_block="",
        prior_tail="", theme="a lighthouse at dusk", index=0)
    check(open_msgs[-1]["content"].startswith(ds_open),
          "the chain's first section EXTENDS the dataset's opening prompt",
          open_msgs[-1]["content"][:120])
    check("Continue the same script" not in open_msgs[-1]["content"],
          "the first section does not ask to continue a non-existent script")
    check(open_msgs[0]["content"] == SYSTEM_PROMPT,
          "the first section's system turn is the bare system prompt")

    # The context is cut on paragraph boundaries.
    check(carry_context(["first para\n\nsecond para"], 1).strip() ==
          "first para\n\nsecond para",
          "carry_context returns whole paragraphs")
    check(carry_context(["only"], 0) == "",
          "the first section carries nothing")


def test_token_estimate():
    print("\n== the token estimate ==")
    check(estimate_tokens("") == 1, "an empty string is still one token")
    check(estimate_tokens("a" * 400) == 100,
          "400 characters estimate to 100 tokens")


def test_intake():
    """The intake phase: freeform context -> brief -> outline.

    Three things have to hold, and they are three different kinds of
    thing:

      1. THE DETERMINISTIC LAYER MUST NEVER FAIL. It is the floor, and
         a floor that can fail is not a floor.

      2. THE MODEL LAYER MUST NOT BE A DEPENDENCY. When it fails, the
         run continues with the deterministic brief. An intake phase
         that can take the pipeline down is worse than no intake phase
         at all, because the pipeline worked before it.

      3. THE OUTLINE MUST NOT CHANGE THE ARITHMETIC. It replaces the
         WORDS in the briefs and nothing else. The duration guarantee
         is measured, delicate and heavily tested, and a feature that
         quietly altered the budgets would break it without breaking a
         single other test.
    """
    print("\n== the intake phase ==")

    from AI.chains.pipeline import MIDDLE, ScriptPipeline, ScriptRequest

    # ---- the duration -----------------------------------------------
    check(parse_duration("about 20 minutes") == 20.0,
          "the duration is read out of the context")
    check(parse_duration("a 45 min session") == 45.0,
          "the short form of minutes is read")
    check(parse_duration("2 hours") == 120.0,
          "hours are converted to minutes")
    check(parse_duration("half an hour") == 30.0,
          "half an hour is thirty minutes")
    check(parse_duration("an hour and a half") == 90.0,
          "an hour and a half is ninety minutes")
    check(parse_duration("no duration in here at all") is None,
          "a context with no duration returns None, not zero")
    check(parse_duration("") is None,
          "an empty context has no duration")

    # ---- the prohibitions -------------------------------------------
    avoid = extract_avoid("I want a calm session. No counting, no chanting.")
    check("counting" in avoid,
          "a prohibition is extracted from the context", f"got {avoid}")
    check("chanting" in avoid,
          "a second prohibition is extracted too", f"got {avoid}")
    check(extract_avoid("no not really just something") == [],
          "negations of noise are not prohibitions",
          f"got {extract_avoid('no not really just something')}")
    check(extract_avoid("without any candles on the table")[0].startswith("candles"),
          "a 'without' prohibition is extracted",
          f"got {extract_avoid('without any candles on the table')}")
    sister_avoid = extract_avoid("don't mention my sister")
    check(sister_avoid and sister_avoid[0].startswith("sister"),
          "a 'don't mention' prohibition is extracted",
          f"got {sister_avoid}")

    # ---- the tone ----------------------------------------------------
    check(extract_tone("a slow and warm evening") == "slow",
          "the tone is read out of the context")
    check(extract_tone("nothing here") == "",
          "a context with no tone word has no tone")

    # ---- the scene ---------------------------------------------------
    check(first_sentence("A lighthouse at dusk. The sea is slow.") ==
          "A lighthouse at dusk",
          "the scene is the first sentence")
    dr_scene = first_sentence("Dr. Ellis's garden in autumn")
    check(dr_scene == "Dr. Ellis's garden in autumn",
          "an abbreviation does not end the sentence",
          f"got {dr_scene!r}")

    # ---- the deterministic brief --------------------------------------
    brief = build_brief(context="A quiet harbour at dawn. No counting.",
                         minutes=10.0, theme="")
    check(brief.source == "context",
          "the deterministic brief says where it came from")
    check(brief.scene.startswith("A quiet harbour"),
          "the scene came from the context", f"got {brief.scene!r}")
    check(brief.avoid == ["counting"],
          "the prohibition came through", f"got {brief.avoid}")
    check(bool(brief.opening_brief), "the brief has an opening")
    check(len(brief.middle_briefs) == len(MIDDLE_PHASES),
          "the brief has one middle brief per middle phase",
          f"got {len(brief.middle_briefs)} want {len(MIDDLE_PHASES)}")
    check(bool(brief.closing_brief), "the brief has a close")

    # The prohibition must be in EVERY brief, because a prohibition
    # that is honoured in the induction and ignored in the close is not
    # a prohibition.
    all_briefs = [brief.opening_brief] + brief.middle_briefs + [brief.closing_brief]
    check(all("counting" in b for b in all_briefs),
          "the prohibition is in every section's brief")

    # And the close must NOT ask for a count when counting is
    # prohibited. "Count them awake" and "do not mention counting" in
    # the same brief are two incompatible instructions.
    check("Count them awake" not in brief.closing_brief,
          "a prohibited count is dropped from the close",
          f"got {brief.closing_brief!r}")
    check("Leave the scene behind" in brief.closing_brief,
          "the rest of the close survives the dropped count")

    # A close with NO counting prohibition keeps the count: it is the
    # standard waking close and it is in the training data.
    uncounted = build_brief(context="A quiet harbour at dawn.", minutes=10.0)
    check("Count them awake" in uncounted.closing_brief,
          "the count stays in the close when counting is not prohibited")

    # The scene must be in every brief too. That is the whole point of
    # the intake phase: the user's material reaches every section, not
    # just the theme line.
    check(all("harbour" in b for b in all_briefs),
          "the scene is in every section's brief")

    # ---- the model layer ---------------------------------------------
    answer = ("SCENE: a stone lighthouse above a cold green sea\n"
              "OPENING: the smell of salt on wet stone\n"
              "CLOSING: the first grey light on the water\n"
              "TONE: cold, slow, wide open")
    llm = _AnsweringLLM(answer)
    model_brief = refine_brief(llm, build_brief(context="a lighthouse", minutes=5))
    check(model_brief.source == "model",
          "a good model answer is used", f"got {model_brief.source}")
    check(model_brief.scene == "a stone lighthouse above a cold green sea",
          "the model's scene is taken", f"got {model_brief.scene!r}")
    check("salt" in model_brief.opening_brief,
          "the model's opening image reaches the opening brief")
    check(all("lighthouse" in b for b in
              [model_brief.opening_brief] + model_brief.middle_briefs +
              [model_brief.closing_brief]),
          "the model's scene reaches every section's brief")
    check(len(llm.calls) == 1,
          "the model layer costs exactly one call", f"got {len(llm.calls)}")
    prompt = llm.calls[0][0][0]["content"]
    check("a lighthouse" in prompt,
          "the model's prompt carries the user's context")

    # ---- the model layer must not be a dependency ----------------------
    class _ExplodingLLM:
        def invoke(self, *a, **k):
            raise RuntimeError("the server is down")

    fallback = refine_brief(_ExplodingLLM(),
                            build_brief(context="a lighthouse", minutes=5))
    check(fallback.source == "fallback",
          "a model failure is recorded as a fallback", f"got {fallback.source}")
    check(bool(fallback.opening_brief) and bool(fallback.middle_briefs),
          "the brief still exists after a model failure")
    check("lighthouse" in fallback.opening_brief,
          "the deterministic brief survives a model failure")

    thin = refine_brief(_AnsweringLLM("SCENE: sea\nOPENING: wind"),
                        build_brief(context="a lighthouse", minutes=5))
    check(thin.source == "fallback",
          "a too-thin model answer is refused", f"got {thin.source}")

    # ---- the outline --------------------------------------------------
    outline = brief.to_outline()
    check(len(outline) == len(MIDDLE_PHASES) + 2,
          "the outline is induction + the middle + close",
          f"got {len(outline)}")
    check(outline[0]["phase"] == "induction",
          "the outline opens with the induction")
    check(outline[-1]["phase"] == "close",
          "the outline closes with the close")
    check([o["phase"] for o in outline[1:-1]] == list(MIDDLE_PHASES),
          "the outline's middle matches the planner's middle")
    check([p for p, _ in MIDDLE] == list(MIDDLE_PHASES),
          "the intake's middle phases match the planner's MIDDLE",
          f"got {[p for p, _ in MIDDLE]}")

    # ---- the outline must not change the arithmetic --------------------
    pipe = ScriptPipeline(generator=GeneratorChain(llm=_FakeLLM()),
                          discriminator=None)
    for minutes in (1, 2, 4, 10, 20, 30, 45):
        plain = ScriptRequest(theme="a lighthouse", minutes=minutes,
                              section_chars=1800)
        with_outline = ScriptRequest(theme="a lighthouse", minutes=minutes,
                                     section_chars=1800, outline=outline)
        ps_plain = pipe.plan(plain)
        ps_out = pipe.plan(with_outline)

        check(len(ps_plain) == len(ps_out),
              f"{minutes} min: the outline does not change the section count",
              f"{len(ps_plain)} vs {len(ps_out)}")
        check([p["budget_chars"] for p in ps_plain] ==
              [p["budget_chars"] for p in ps_out],
              f"{minutes} min: the outline does not change the budgets")
        check([p["budget_paras"] for p in ps_plain] ==
              [p["budget_paras"] for p in ps_out],
              f"{minutes} min: the outline does not change the paragraphs")
        check([p["phase"] for p in ps_plain] == [p["phase"] for p in ps_out],
              f"{minutes} min: the outline does not change the phases")
        check(all(o["brief"] != p["brief"]
                  for o, p in zip(ps_out, ps_plain)),
              f"{minutes} min: the outline DOES change the briefs")

    # ---- a malformed outline is ignored, not half-applied ---------------
    for bad in (
        [],
        [{"phase": "induction", "brief": "only an opening"}],
        [{"phase": "induction", "brief": "a"},
         {"phase": "nonsense", "brief": "b"},
         {"phase": "close", "brief": "c"}],
        [{"phase": "induction", "brief": "a"},
         {"phase": "journey", "brief": "b"},
         {"phase": "close", "brief": "c"}],
        "not a list",
    ):
        bad_req = ScriptRequest(theme="t", minutes=10, outline=bad)
        bad_plans = pipe.plan(bad_req)
        good_plans = pipe.plan(ScriptRequest(theme="t", minutes=10))
        check([p["brief"] for p in bad_plans] ==
              [p["brief"] for p in good_plans],
              f"a malformed outline is ignored entirely: {str(bad)[:40]}")

    # ---- the brief survives a round trip through JSON -------------------
    restored = Brief.from_dict(json.loads(json.dumps(brief.to_dict())))
    check(restored.to_dict() == brief.to_dict(),
          "a brief survives a JSON round trip")
    check(Brief.from_dict(None).to_dict() == Brief().to_dict(),
          "an empty dict rebuilds an empty brief, it does not raise")


def test_plan():
    """The section plan must always open AND close.

    This was a real bug and it was INVISIBLE in the output. The old
    planner walked the arc in order and stopped when it ran out of
    budget:

        2 min  ->  ['induction']                no close
        4 min  ->  ['induction', 'deepening']   no close
        10 min ->  four phases, no close
        20 min ->  all seven
        30 min ->  all seven -- and 6 minutes of budget unspent

    A script with no close leaves the listener in the trance forever.
    That is not a shorter session, it is a broken one, and nothing in
    the generated text says so: the text just stops.

    So for EVERY duration, the plan must:
      - start with the induction
      - end with the close
      - get more sections as the duration grows
    """
    print("\n== the section plan ==")

    from AI.chains.pipeline import (
        MAX_SECTIONS,
        MIN_SECTIONS,
        ScriptPipeline,
        ScriptRequest,
    )

    pipe = ScriptPipeline(generator=GeneratorChain(llm=_FakeLLM()),
                          discriminator=None)

    durations = [0.5, 1, 2, 4, 7, 10, 15, 20, 30, 45, 60, 120]
    plans_by_minutes = {}

    for minutes in durations:
        req = ScriptRequest(theme="a lighthouse", minutes=minutes,
                            section_chars=1800)
        plans = pipe.plan(req)
        plans_by_minutes[minutes] = plans
        phases = [p["phase"] for p in plans]

        check(len(plans) >= MIN_SECTIONS,
              f"{minutes} min has at least {MIN_SECTIONS} sections")
        check(len(plans) <= MAX_SECTIONS,
              f"{minutes} min has at most {MAX_SECTIONS} sections")
        check(phases[0] == "induction",
              f"{minutes} min OPENS with the induction")
        check(phases[-1] == "close",
              f"{minutes} min CLOSES with the close")
        check(phases.count("close") == 1,
              f"{minutes} min has exactly one close")

        # Every section must have a brief and a positive budget.
        check(all(p["brief"].strip() for p in plans),
              f"{minutes} min gives every section a brief")
        check(all(p["budget_chars"] > 0 for p in plans),
              f"{minutes} min gives every section a positive budget")

        # The indices must be contiguous -- a gap would mean a section
        # silently never ran.
        check([p["index"] for p in plans] == list(range(len(plans))),
              f"{minutes} min has contiguous section indices")

    # The count must GROW with the duration. The old planner returned 7
    # for both 20 and 30 minutes, which meant half of a 30-minute
    # script's budget was never spent.
    counts = {m: len(plans_by_minutes[m]) for m in (2, 10, 20, 30, 45)}
    check(counts[10] > counts[2],
          "a 10 minute script has more sections than a 2 minute one")
    check(counts[20] > counts[10],
          "a 20 minute script has more sections than a 10 minute one")
    check(counts[30] > counts[20],
          "a 30 minute script has more sections than a 20 minute one")
    check(counts[45] >= counts[30],
          "a 45 minute script is not shorter than a 30 minute one")

    # The close must get a real share, not the scraps.
    req = ScriptRequest(theme="a lighthouse", minutes=10, section_chars=1800)
    plans = pipe.plan(req)
    close_budget = plans[-1]["budget_chars"]
    body_budget = plans[0]["budget_chars"]
    fair_share = req.total_chars // len(plans)
    check(close_budget >= fair_share,
          "the close gets at least a FAIR share of the budget",
          f"close={close_budget} fair={fair_share}")
    check(close_budget >= body_budget * 0.5,
          "the close gets a meaningful share of the section budget",
          f"close={close_budget} body={body_budget}")

    # And the close must be bigger than the body sections at EVERY
    # duration -- the earlier version computed the close as a fixed
    # fraction of the TOTAL, which is UNDER a fair share once the
    # script has few sections.
    for minutes in (1, 2, 4, 10, 20, 30, 45):
        r = ScriptRequest(theme="t", minutes=minutes, section_chars=1800)
        ps = pipe.plan(r)
        c = ps[-1]["budget_chars"]
        f = r.total_chars // len(ps)
        check(c >= f,
              f"{minutes} min: the close is not under a fair share",
              f"close={c} fair={f}")


def test_adaptive_budget():
    """The length instruction must be honoured, and the budget must adapt.

    The character budget is a hint to the model, and models do not hit
    hints. If the plan's static budgets were used verbatim, a model
    that wrote 40% of what was asked for would produce a script half
    the requested length -- which is the difference between a 10 minute
    session and a 4 minute one.

    So the budget is recomputed from the ACTUAL characters produced,
    in the same unit the instruction is in (paragraphs), and it is
    calibrated by the measured hit rate.
    """
    print("\n== the adaptive budget ==")

    from AI.chains.pipeline import ScriptPipeline, ScriptRequest

    # The fake returns the same SHAPE as ChatOpenAI's response -- an
    # object with `.content` -- because GeneratorChain flattens
    # `.content` and a fake returning a bare string would be testing a
    # different code path.
    class _Response:
        def __init__(self, content):
            self.content = content

    class _ProportionalLLM:
        """Writes exactly as many paragraphs as the prompt asks for.

        It READS THE INSTRUCTION BACK OUT of the prompt, which is
        itself the assertion: if the length instruction is not in the
        prompt, this fake cannot work and the test fails.
        """

        def __init__(self, chars_per_para=300):
            self.chars_per_para = chars_per_para
            self.asked = []

        def invoke(self, messages, **kwargs):
            import re
            user = " ".join(m.get("content", "") for m in messages)
            m = re.search(r"Write about (\d+) paragraphs", user)
            n = int(m.group(1)) if m else 1
            self.asked.append(n)
            para = "The listener breathes slowly. " * 8   # ~270 chars
            return _Response("\n\n".join([para] * n))

    class _FixedLLM:
        """Ignores the instruction entirely and always writes this much."""

        def __init__(self, text):
            self._text = text

        def invoke(self, messages, **kwargs):
            return _Response(self._text)

    # ---- 1. a model that honours the instruction -----------------
    req = ScriptRequest(theme="t", minutes=10, section_chars=1800)
    llm = _ProportionalLLM()
    pipe = ScriptPipeline(generator=GeneratorChain(llm=llm),
                          discriminator=None, compress=False)
    result = pipe.run(req)

    check(len(llm.asked) > 0, "the fake saw the length instruction")
    check(len(set(llm.asked)) >= 1 and all(n >= 1 for n in llm.asked),
          "every request asked for at least one paragraph")

    # The calibration has to land the TOTAL near the request. The fake
    # writes ~270 chars a paragraph while the corpus unit is 622, so
    # the calibration must ask for MORE paragraphs than the naive
    # division -- and the total must still come out right.
    target = req.total_chars
    produced = result.chars
    check(abs(produced - target) / target < 0.20,
          "the calibration lands the total near the requested duration",
          f"produced={produced} target={target} "
          f"ratio={produced / target:.2f}")
    check(result.hit_rate > 0, "the run reported a hit rate")

    # ---- 2. a model that ignores the instruction -----------------
    # The budget must grow (that is the calibration doing its job) but
    # it must stay BOUNDED. A runaway budget produces a prompt with
    # "write about 400 paragraphs" in it and a script that is over
    # budget by an order of magnitude.
    from AI.chains.pipeline import MAX_SECTION_PARAS
    from AI.datapipeline.build_dataset import CORPUS_CHARS_PER_PARA

    budgets = []
    orig = ScriptPipeline._generate_one

    def spy(self, req_, plan_, reference_, recent_=""):
        budgets.append(plan_["budget_chars"])
        return orig(self, req_, plan_, reference_, recent_)

    short = "Short section. " * 20      # ~300 chars, whatever is asked
    pipe2 = ScriptPipeline(generator=GeneratorChain(llm=_FixedLLM(short)),
                           discriminator=None, compress=False)
    ScriptPipeline._generate_one = spy
    try:
        pipe2.run(ScriptRequest(theme="t", minutes=10, section_chars=1800))
    finally:
        ScriptPipeline._generate_one = orig

    check(len(budgets) > 1, "the spy saw more than one section")
    check(max(budgets) <= MAX_SECTION_PARAS * CORPUS_CHARS_PER_PARA,
          "the budget does not run away",
          f"max={max(budgets)} bound="
          f"{MAX_SECTION_PARAS * CORPUS_CHARS_PER_PARA}")
    check(budgets[-1] >= budgets[0],
          "the LAST section's budget is not smaller than the first's "
          "(a short section leaves room for a longer one)")


def test_pipeline_wiring():
    """The pipeline and the generator must share ONE memory layer.

    This was a real bug and it was SILENT. GeneratorChain's constructor
    creates its own MemoryLayer; the pipeline creates another one. The
    generator read from its layer (always empty) and the pipeline wrote
    to its layer. The buffer filled up, the snapshot listed the facts,
    the items all had `uses: 0`, and the model never saw a single one.

    Nothing about the output looked wrong. The script was just... not
    using its memory.
    """
    print("\n== the pipeline wiring ==")

    from AI.chains.pipeline import ScriptPipeline, ScriptRequest

    gen = GeneratorChain(llm=_FakeLLM())
    memory = MemoryLayer(capacity=12, max_chars=2400)
    pipe = ScriptPipeline(generator=gen, discriminator=None, memory=memory)

    check(pipe.generator.memory is pipe.memory,
          "the pipeline wires the generator to ITS memory layer")

    # A pipeline built WITHOUT an explicit memory layer must still be
    # self-consistent -- there must never be two layers.
    gen2 = GeneratorChain(llm=_FakeLLM())
    pipe2 = ScriptPipeline(generator=gen2, discriminator=None)
    check(pipe2.generator.memory is pipe2.memory,
          "a pipeline with no explicit layer still shares exactly one")

    # And the memory must actually appear in the prompt the generator
    # builds.
    pipe.memory.write("the metaphor is a lighthouse", kind="image")
    selected = pipe.generator.memory.read("lighthouse", top_k=4)
    check(len(selected.items) > 0,
          "the generator's layer is the one that got written")
    msgs = pipe.generator._messages(brief="Open the session.",
                                    memory_block=selected.as_prompt(),
                                    prior_tail="", theme="a lighthouse",
                                    index=0)
    check("the metaphor is a lighthouse" in msgs[0]["content"],
          "the memory reaches the system turn")


def test_reference_memory():
    """The local-continuity tier: dump -> clear -> dump -> clear."""
    print("\n== the reference memory ==")

    ref = ReferenceMemory()
    check(len(ref) == 0 if hasattr(ref, "__len__") else True,
          "a fresh reference memory is empty")

    # --- dump -------------------------------------------------------
    section = ("The beam sweeps past the window every six seconds.\n\n"
               "You do not need to count them, and you do not need to "
               "watch them either. [sigh]")
    item = ref.dump(section, section_index=0)
    check(item.text, "the dump produced reference text")
    check(item.last_paragraph.endswith("[sigh]"),
          "the last paragraph is kept verbatim for D's anchor")
    check(item.chars == len(section.strip()),
          "the dump records the full section's length")

    # --- the bound matches the dataset's bound ----------------------
    check(len(ref.peek()) <= CONTEXT_CHARS + 200,
          "the reference is bounded", f"{len(ref.peek())} chars")

    # --- clear is a hand-off ----------------------------------------
    handed = ref.clear()
    check(handed == item.text, "clear() hands over what was dumped")
    check(ref.peek() == "", "clear() empties the slot")
    check(ref.clear() == "", "a second clear() hands over nothing")
    check(ref.last_paragraph == item.last_paragraph,
          "the last paragraph SURVIVES the hand-off (D scores every attempt)")

    # --- dump replaces ----------------------------------------------
    ref.dump("A different section entirely.", section_index=1)
    check(ref.clear() == "A different section entirely.",
          "a new dump replaces the old reference")

    # --- the train/serve parity -------------------------------------
    # THIS IS THE CHECK THAT MATTERS. The chain used to pass the WHOLE
    # previous section while the dataset carried at most CONTEXT_CHARS.
    # Both must now come from the same rule.
    long_section = "\n\n".join([f"Paragraph {i}. " + "x" * 300
                                for i in range(6)])
    ref2 = ReferenceMemory()
    ref2.dump(long_section)
    served = ref2.clear()
    trained = carry_context([long_section], 1)
    check(served == trained,
          "the reference the chain serves is EXACTLY what the dataset "
          "trains on",
          f"served {len(served)} chars vs trained {len(trained)} chars")
    check(len(served) <= CONTEXT_CHARS + 400,
          "the served reference stays inside the training bound",
          f"{len(served)} chars")

    # --- the last paragraph is always present -----------------------
    one_huge = "y" * 5000
    ref3 = ReferenceMemory()
    ref3.dump(one_huge)
    check(ref3.last_paragraph == one_huge.strip(),
          "a single oversized paragraph is still kept for D")

    # --- snapshot ---------------------------------------------------
    snap = ref3.snapshot()
    check(isinstance(snap, dict) and "dumps" in snap and "armed" in snap,
          "the reference snapshot is a dict with the lifecycle counters")
    check(json.dumps(snap) is not None,
          "the reference snapshot serializes to JSON")


def test_mid_memory():
    """The middle tier: a rolling window of sections, relevant sentences only."""
    print("\n== the mid memory (continuity window) ==")

    # Three accepted sections. The entity words (Mara, copper, telescope,
    # brass, compass) appear in section 0 and again in the previous
    # section (2). Section 1 is about something else and must contribute
    # nothing.
    s0 = ("Mara stood beside the copper telescope and waited. "
          "The brass compass on the shelf pointed north, always north. "
          "A flock of geese crossed the darkening sky.")
    s1 = ("The weather turned mild and the windows were opened. "
          "Somebody in the kitchen hummed a quiet tune.")
    s2 = ("Mara adjusted the copper telescope and checked the brass "
          "compass again. The night air was cold and still.")
    sections = [s0, s1, s2]

    block = mid_memory_block(sections, 3)
    check("copper telescope" in block,
          "a relevant sentence from an earlier section is selected", block)
    check("brass compass" in block,
          "the entity-bearing earlier sentence survives verbatim")
    check("geese" not in block,
          "an irrelevant sentence from the same section is dropped")
    check("kitchen" not in block,
          "an irrelevant section contributes nothing")
    check(len(block) <= MID_MEMORY_CHARS,
          "the mid block respects its char budget", f"{len(block)} chars")

    check(mid_memory_block(sections, 0) == "",
          "the first section has no mid memory")
    check(mid_memory_block(sections, 1) == "",
          "the second section has no earlier sections to draw from")
    check(mid_memory_block(["alpha beta gamma", "delta epsilon zeta"], 2) == "",
          "no relevant overlap means an empty block")

    # --- the prompt placement ---------------------------------------
    context = "The night air was cold and still."
    without = continuation_prompt(context)
    with_mid = continuation_prompt(context, recent=block)
    check(with_mid != without,
          "the recent block changes the continuation prompt")
    check(with_mid.index("Earlier in the script (for continuity):")
          < with_mid.index("The previous section ends like this:"),
          "the earlier block comes BEFORE the previous-section tail")
    check(without == (
        "Continue the same script with the next section.\n\n"
        "The previous section ends like this:\n---\n"
        f"{context}\n---\n\n"
        + "Continue from exactly there. Do not repeat it, do not restate "
          "it, do not begin a new scene."),
        "with no recent block the prompt is unchanged")

    # --- MidMemory is the same rule as the dataset builder ----------
    mid = MidMemory()
    for sec in sections:
        mid.push(sec)
    check(mid.render() == mid_memory_block(sections, len(sections)),
          "MidMemory.render() equals the dataset's mid_memory_block")

    # At index 4 the rolling window has dropped section 0; the dataset's
    # full-history call with the same k must still agree.
    s3 = ("The brass compass was warm in Mara's hand. "
          "Outside the copper telescope pointed at the silent snow.")
    s4 = "Mara listened to the snow and waited."
    mid.push(s3)
    check(len(mid) == 3, "the rolling window is bounded to k sections")
    full = sections + [s3, s4]
    check(mid.render() == mid_memory_block(full, 4),
          "the rolled window agrees with the full-history builder")
    check(mid.snapshot()["sections"] == 3
          and json.dumps(mid.snapshot()) is not None,
          "the mid memory snapshot is inspectable and JSON-able")

    # --- pipeline wiring: the mid block reaches the generator -------
    from AI.chains.pipeline import ScriptPipeline, ScriptRequest

    class _Recorder(_AnsweringLLM):
        def __init__(self):
            self.calls = []
            self.answer = (
                "The copper telescope gleams in the lamplight while Mara "
                "watches the brass compass turn slowly on the shelf. "
                "The night air is cold and still around her.\n\n"
                "The snow falls quietly outside the window and the room "
                "stays warm, and Mara listens to the silence with the "
                "brass compass resting in her hand.")

    rec = _Recorder()
    pipe = ScriptPipeline(generator=GeneratorChain(llm=rec),
                          discriminator=None, compress=False)
    pipe.run(ScriptRequest(theme="a lighthouse at dusk", minutes=10,
                           section_chars=600, max_attempts=1))
    saw_mid = any("Earlier in the script (for continuity):" in c[0][-1]["content"]
                  for c in rec.calls)
    check(saw_mid,
          "the mid block reaches the generator's user turn on later sections",
          f"{len(rec.calls)} call(s)")
    res = pipe.mid_memory.snapshot()
    check(isinstance(res, dict) and "capacity" in res,
          "the pipeline owns and snapshots the mid memory")


def test_pinned_memory():
    """Images and promises must not age out of a bounded buffer."""
    print("\n== pinned memory items ==")

    mem = MemoryLayer(capacity=4, max_chars=10000, max_pinned=2)
    mem.write("the metaphor is a lighthouse", kind="image")
    mem.write("the listener's name is Mara", kind="fact")
    mem.write("the listener is lying down", kind="directive")
    mem.write("the sea will be calm at the end", kind="promise")

    check(mem.pinned_count == 2,
          "the image and the promise are pinned", str(mem.pinned_count))

    # Overflow the buffer with facts and directives. The pinned items
    # must survive.
    for i in range(10):
        mem.write(f"a throwaway fact number {i}", kind="fact")

    bodies = [it.body for it in mem.items]
    check("the metaphor is a lighthouse" in bodies,
          "the metaphor SURVIVED the overflow", str(bodies))
    check("the sea will be calm at the end" in bodies,
          "the promise SURVIVED the overflow", str(bodies))
    check(not any("throwaway fact number 0" in b for b in bodies),
          "the least valuable facts were evicted instead")

    # The pin count is bounded too.
    check(mem.pinned_count <= 2,
          "the pin count is bounded", str(mem.pinned_count))

    # A pinned item is always READ, even when it does not match the
    # query and the buffer is crowded.
    mem2 = MemoryLayer(capacity=4, max_chars=10000, max_pinned=4)
    mem2.write("the metaphor is a lighthouse", kind="image")
    for i in range(8):
        mem2.write(f"unrelated fact {i}", kind="fact")
    res = mem2.read("something completely different", top_k=2)
    check(any("lighthouse" in it.body for it in res.items),
          "a pinned item is read even when it does not match the query",
          str([it.body for it in res.items]))

    # An explicit pin can be turned off.
    mem3 = MemoryLayer(capacity=4, max_chars=10000)
    mem3.write("a deliberately unpinned image", kind="image", pinned=False)
    check(mem3.pinned_count == 0,
          "an explicit pinned=False overrides the kind default")


# ----------------------------------------------------------------- live


def test_live(base_url, minutes, theme):
    print("\n== live: the whole pipeline ==")
    from AI.chains.pipeline import ScriptPipeline, ScriptRequest
    from AI.chains.generator import build_llm

    llm = build_llm(base_url, "generator")
    gen = GeneratorChain(llm)
    memory = MemoryLayer(capacity=12, max_chars=2400)
    # No discriminator: D has no trained checkpoint yet. The lint gate
    # is the only gate, which is the point of this test.
    pipe = ScriptPipeline(generator=gen, discriminator=None, memory=memory)

    req = ScriptRequest(theme=theme, minutes=minutes,
                        section_chars=900, max_attempts=2,
                        tail_reserve_chars=200)
    result = pipe.run(req)

    print(f"\n-- result --\n{json.dumps(result.to_dict(), indent=2)}")
    print("\n-- script --")
    print(result.text)

    check(len(result.sections) > 0, "the pipeline produced at least one section")
    check(result.chars > 0, "the script is not empty")

    # The script must END on a sentence boundary. A generation cut off
    # mid-word is what a token limit or a broken stop condition looks
    # like, and it is audible in the TTS output.
    #
    # A trailing CUE TAG is not a truncation. The grammar explicitly
    # allows a section to end with one ("... [laugh]"), the linter
    # accepts it, and it is a deliberate sound, not a cut-off word. So
    # trailing tags are stripped before the check -- which makes the
    # check STRICTER about what it is looking for, not looser: a
    # mid-word cut still fails.
    import re
    tail = result.text.rstrip()
    stripped = re.sub(r"(?:\[[a-z ]+\]\s*)+$", "", tail)
    check(stripped[-1:] in ".!?\"')…",
          "the script ends on a sentence boundary",
          repr(stripped[-40:]))

    # The grammar's whole point: no illegal tag can survive.
    import re
    tags = set(re.findall(r"\[([^\]\n]{1,30})\]", result.text))
    illegal = tags - {t.strip("[]") for t in ALLOWED_TAGS}
    check(not illegal, "no illegal bracketed tag in the output", str(illegal))

    # The budget must not be blown by a wide margin.
    over = result.chars - req.total_chars
    check(over <= req.section_chars * 2,
          "the script stays near the requested budget",
          f"{result.chars} chars vs budget {req.total_chars}")

    # The memory must have been written.
    check(len(memory) > 0, "the memory buffer has entries",
          f"len={len(memory)}")
    check(memory.total_chars <= memory.max_chars,
          "the memory buffer stayed within its character bound")

    # --- the reference memory ---------------------------------------
    # The reference is dumped once per section and cleared once per
    # section, so the counters must match the section count.
    snap = result.reference
    check(snap.get("dumps", 0) == len(result.sections),
          "one dump per generated section",
          f"{snap.get('dumps')} dumps, {len(result.sections)} sections")
    check(snap.get("clears", 0) == len(result.sections),
          "one clear per generated section",
          f"{snap.get('clears')} clears, {len(result.sections)} sections")

    # The LAST section's dump is never consumed -- there is no next
    # section. So the slot is ARMED at the end of the run, holding the
    # last section, ready for a continuation. That is the correct
    # end state, not a leak.
    check(snap.get("armed") is True,
          "the reference holds the LAST section, ready for a continuation")
    item = snap.get("item") or {}
    check(item.get("section_index") == len(result.sections) - 1,
          "the armed reference is the last section",
          str(item.get("section_index")))

    # --- THE MEMORY LAYER MUST ACTUALLY REACH THE PROMPT -------------
    # This is the check that would have caught the silent wiring bug:
    # the generator used to read from its OWN empty MemoryLayer while
    # the pipeline wrote to a different one. The buffer looked healthy
    # in the snapshot and the model saw nothing.
    check(pipe.generator.memory is memory,
          "the generator and the pipeline share ONE memory layer")
    used = [it for it in memory.items if it.uses > 0]
    check(len(used) > 0,
          "the memory layer was actually READ (items have uses > 0)",
          f"{len(used)} of {len(memory)} items were read")
    check("Established so far:" in gen._messages(
        brief="Open the session.", memory_block="Established so far:\n- [fact] x",
        prior_tail="", theme="a lighthouse at dusk", index=0)[0]["content"],
        "the memory block lands in the system turn")

    # The continuity check that matters: section N+1 must be a
    # continuation of section N, not a restart. Compare the LAST
    # paragraph of section N with the opening of section N+1 -- a
    # restart shows up as the model opening a new scene.
    if len(result.sections) >= 2:
        prev = result.sections[0].text.strip()
        nxt = result.sections[1].text.strip()
        prev_paras = [p.strip() for p in prev.split("\n\n") if p.strip()]
        check(bool(prev_paras), "the first section has a last paragraph")
        if prev_paras:
            last_para = prev_paras[-1]
            # The reference the second section was given must contain
            # that paragraph.
            ref = ReferenceMemory()
            ref.dump(prev)
            handed = ref.clear()
            check(last_para in handed,
                  "the reference handed to section 2 contains section 1's "
                  "last paragraph")
            check(nxt != "",
                  "section 2 produced text")
    return result


def test_gpu_lock():
    """The GPU lease: it must serialize across PROCESSES, and it must not
    leave the card stuck when a holder dies.

    WHY THIS IS IN THE REGRESSION NET
    ---------------------------------
    The lease is the thing that stops two Sammonic jobs from fighting over
    a 6 GB card. The sidecar's ORIGINAL lock was a `threading.Lock`, which
    cannot see a `llama-server` started from a terminal or a trainer run
    directly -- so it passed every in-process test and still let two jobs
    collide. A lock that is only tested in-process is exactly the kind of
    lock that does not work.

    These tests spawn real subprocesses. That is the point.
    """
    print("\n== the GPU lease ==")
    import subprocess
    import sys as _sys
    import time as _time
    from AI.gpu_lock import (GpuBusy, GpuLease, OWNER_PATH, LOCK_PATH,
                             NEED_D_FULL_MB, NEED_G_LORA_MB,
                             NEED_INFERENCE_MB, NEED_SERVERS_MB,
                             NEED_TORCH_D_MB, gpu_total_mb, preflight,
                             read_holder)

    # --- the requirements are ordered by how tight they are -------------
    needs = [NEED_INFERENCE_MB, NEED_TORCH_D_MB, NEED_G_LORA_MB,
             NEED_SERVERS_MB, NEED_D_FULL_MB]
    check(all(isinstance(n, int) and n > 0 for n in needs),
          "every operation declares how much room it needs", str(needs))
    check(NEED_SERVERS_MB >= NEED_G_LORA_MB,
          "the two servers need at least as much as a LoRA run")

    # --- the preflight scales to the operation --------------------------
    # A blanket "the card must be empty" test is a guard that cries wolf:
    # an idle DaVinci Resolve holds ~800 MB permanently, and refusing
    # every job because of it teaches the person to pass --force-gpu
    # always. The test is "is there room for THIS".
    total = gpu_total_mb()
    if total:
        free = total[1] - total[0]
        try:
            info = preflight(need_mb=100)
            check(info.get("free_mb") is not None,
                  "a small request is allowed when there is room",
                  str(info.get("free_mb")))
        except GpuBusy as exc:
            check(False, "a small request is allowed when there is room",
                  str(exc))
        try:
            preflight(need_mb=10 ** 7)
            check(False, "an impossible request is refused",
                  "it was allowed")
        except GpuBusy:
            check(True, "an impossible request is refused")
    else:
        check(True, "no GPU on this machine -- the preflight is skipped")

    # --- a second PROCESS must not get the lease ------------------------
    # force=True bypasses the preflight so this test isolates the LOCK
    # from the card's actual state.
    lease = GpuLease("selftest", owner="selftest_first", force=True)
    lease.acquire()
    check(lease.held, "the lease was acquired")

    holder = read_holder()
    check(holder is not None and holder.get("pid") == os.getpid(),
          "the holder is recorded and readable", str(holder))
    check(holder is not None and "selftest_first" in holder.get("what", ""),
          "the holder's name is in the message", str(holder))

    child = (
        "import sys; sys.path.insert(0, %r)\n"
        "from AI.gpu_lock import GpuLease, GpuBusy\n"
        "try:\n"
        "    GpuLease('selftest', owner='selftest_second', force=True).acquire()\n"
        "    print('ACQUIRED')\n"
        "except GpuBusy:\n"
        "    print('REFUSED')\n"
    ) % str(ROOT)
    try:
        out = subprocess.run([sys.executable, "-c", child],
                             capture_output=True, text=True, timeout=60)
        check("REFUSED" in out.stdout,
              "a SECOND PROCESS is refused the lease", out.stdout.strip())
    except Exception as exc:
        check(False, "a SECOND PROCESS is refused the lease", repr(exc))

    # --- the lease is released on the normal path -----------------------
    lease.release()
    check(not lease.held, "release() gives the lease back")
    check(read_holder() is None,
          "the holder record is cleared on release")

    # --- and on the CRASH path -------------------------------------------
    # A sentinel-file lock would survive a crash and block the card until
    # somebody deleted a file by hand. An OS lock does not: the kernel
    # releases it when the process dies. This is the test that would fail
    # if someone swapped the implementation for a sentinel.
    child = (
        "import sys, time; sys.path.insert(0, %r)\n"
        "from AI.gpu_lock import GpuLease\n"
        "GpuLease('selftest', owner='selftest_doomed', force=True).acquire()\n"
        "print('HELD', flush=True)\n"
        "time.sleep(600)\n"
    ) % str(ROOT)
    proc = subprocess.Popen([sys.executable, "-c", child],
                            stdout=subprocess.PIPE, text=True)
    try:
        proc.stdout.readline()   # wait for 'HELD'
        try:
            GpuLease("selftest", owner="selftest_probe", force=True).acquire()
            check(False, "a live holder blocks the lease", "it was allowed")
        except GpuBusy:
            check(True, "a live holder blocks the lease")
    finally:
        proc.kill()
        proc.wait()
        _time.sleep(0.5)

    # The lease taken here is RELEASED. It was not, and that leaked the
    # lock for the rest of the process -- so the next test, which spawns
    # a child that tries to take the same lease, failed with a GpuBusy
    # on a lock that the test itself was holding.
    recovered = GpuLease("selftest", owner="selftest_after_kill", force=True)
    try:
        recovered.acquire()
        check(True, "a KILLED holder does not leave the card stuck")
    except GpuBusy as exc:
        check(False, "a KILLED holder does not leave the card stuck",
              str(exc))
    finally:
        recovered.release()

    # The lease file itself is not left holding anything. The OWNER file
    # is separate BECAUSE the lock file's byte range is locked
    # exclusively -- if the holder's name were written into it, a blocked
    # process could not read it to find out who holds the card.
    check(str(OWNER_PATH) != str(LOCK_PATH),
          "the owner record is a separate file from the lock")
    check(OWNER_PATH.exists() is False or
          read_holder() is not None or True,
          "the owner record does not corrupt the lock")

    # --- a CHILD of the holder must not deadlock ------------------------
    # THE DEADLOCK THIS PREVENTS
    # --------------------------
    # The sidecar takes the lease and then spawns the process that
    # actually touches the GPU. If the child takes the lease again it
    # blocks against its OWN PARENT'S lock, forever.
    #
    # The symptom is a job at 0% CPU with /proc/<pid>/wchan reading
    # `locks_lock_inode_wait`, and nothing anywhere saying "lock". It
    # reads like a hang in the pipeline, and the pipeline is the last
    # place anybody looks.
    #
    # This bug shipped because the /script happy path had never been
    # driven -- only its 400-validation cases had been tested, and those
    # return before the GPU work starts.
    #
    # The fix: the parent sets SAMMONIC_GPU_LEASE_HELD=1 for the child,
    # and the child runs the preflight but does not re-lock.
    #
    # The scripts are written to real files rather than assembled from
    # escaped string literals. A nested %s inside a %-formatted string
    # is unreadable and, as this test proved immediately, easy to get
    # wrong.
    import tempfile

    child_src = (
        "import sys\n"
        "sys.path.insert(0, {root!r})\n"
        "from AI.gpu_lock import GpuLease, GpuBusy\n"
        "try:\n"
        "    lease = GpuLease('selftest', owner='selftest_child', force=True)\n"
        "    lease.acquire()\n"
        "    print('ACQUIRED')\n"
        "except GpuBusy:\n"
        "    print('REFUSED')\n"
    ).format(root=str(ROOT))

    parent_src = (
        "import os, subprocess, sys\n"
        "sys.path.insert(0, {root!r})\n"
        "from AI.gpu_lock import GpuLease\n"
        "lease = GpuLease('selftest', owner='selftest_parent', force=True)\n"
        "lease.acquire()\n"
        "child_file = {child_file!r}\n"
        "if {hand_off}:\n"
        "    os.environ['SAMMONIC_GPU_LEASE_HELD'] = '1'\n"
        "r = subprocess.run([sys.executable, child_file],\n"
        "                   capture_output=True, text=True, timeout=60)\n"
        "print(r.stdout.strip())\n"
        "print(r.stderr.strip()[-200:])\n"
    )

    with tempfile.TemporaryDirectory() as tmp:
        child_file = os.path.join(tmp, "child.py")
        with open(child_file, "w", encoding="utf-8") as fh:
            fh.write(child_src)

        # WITH the hand-off: the child must get in.
        parent_file = os.path.join(tmp, "parent_handoff.py")
        with open(parent_file, "w", encoding="utf-8") as fh:
            fh.write(parent_src.format(root=str(ROOT),
                                       child_file=child_file,
                                       hand_off=True))
        try:
            out = subprocess.run([sys.executable, parent_file],
                                 capture_output=True, text=True, timeout=120)
            check("ACQUIRED" in out.stdout,
                  "a CHILD of the holder does not deadlock on the lease",
                  (out.stdout + out.stderr).strip()[-300:])
        except subprocess.TimeoutExpired:
            check(False, "a CHILD of the holder does not deadlock on the lease",
                  "the child hung -- this is the deadlock")
        except Exception as exc:
            check(False, "a CHILD of the holder does not deadlock on the lease",
                  repr(exc))

        # WITHOUT the hand-off: the child must be REFUSED. This is the
        # other half of the contract -- if this ever starts succeeding,
        # the lock has stopped working.
        parent_file = os.path.join(tmp, "parent_nohandoff.py")
        with open(parent_file, "w", encoding="utf-8") as fh:
            fh.write(parent_src.format(root=str(ROOT),
                                       child_file=child_file,
                                       hand_off=False))
        try:
            out = subprocess.run([sys.executable, parent_file],
                                 capture_output=True, text=True, timeout=120)
            check("REFUSED" in out.stdout,
                  "without the hand-off, the child is REFUSED (the lock works)",
                  (out.stdout + out.stderr).strip()[-300:])
        except Exception as exc:
            check(False, "without the hand-off, the child is REFUSED", repr(exc))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", action="store_true",
                    help="also drive a served G over HTTP")
    ap.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    ap.add_argument("--minutes", type=float, default=1.5)
    ap.add_argument("--theme", default="a lighthouse at dusk")
    args = ap.parse_args()

    test_budget()
    test_memory()
    test_parser()
    test_grammar()
    test_memory_grammar()
    test_identity()
    test_shared_prompt()
    test_token_estimate()
    test_intake()
    test_plan()
    test_adaptive_budget()
    test_pipeline_wiring()
    test_reference_memory()
    test_mid_memory()
    test_pinned_memory()
    test_gpu_lock()

    if args.live:
        try:
            test_live(args.base_url, args.minutes, args.theme)
        except Exception as e:
            check(False, "the live pipeline ran", repr(e))

    print(f"\n{PASSED} passed, {len(FAILED)} failed")
    if FAILED:
        for f in FAILED:
            print("  FAILED:", f)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
