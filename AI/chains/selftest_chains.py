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
from AI.chains.memory import (  # noqa: E402
    MEMORY_GRAMMAR,
    MemoryLayer,
    estimate_tokens,
    parse_memory_entries,
)
from AI.datapipeline.build_dataset import (  # noqa: E402
    ALLOWED_TAGS,
    SYSTEM_PROMPT,
    carry_context,
    continuation_prompt,
    opening_prompt,
)

FAILED = []
PASSED = 0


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
    class _FakeLLM:
        def invoke(self, *a, **k):
            raise AssertionError("the fake LLM must not be called")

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
    tail = result.text.rstrip()
    check(tail[-1:] in ".!?\"')…",
          "the script ends on a sentence boundary",
          repr(tail[-40:]))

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
    return result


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
    test_shared_prompt()
    test_token_estimate()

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
