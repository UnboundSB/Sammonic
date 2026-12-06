# -*- coding: utf-8 -*-
"""
Measure how G responds to DIFFERENT length instructions.

    python AI/chains/probe_length.py --budget 1200
    python AI/chains/probe_length.py --budget 1200 --live

WHY THIS FILE EXISTS
--------------------
A live run asked for 3,426 characters and got 2,253 -- a hit rate of
0.59. The pipeline then scaled the request by 1/hit_rate, and the
model still undershot, because a language model cannot count to
2,000. It does not know what "2000 characters" means in terms of what
it is about to write.

The candidate instructions are all plausible and they are NOT
interchangeable, so the only way to choose between them is to measure:

    ceiling   "Keep it under N characters."        (what the chain says now)
    bare      "Write N characters."
    paras     "Write about P paragraphs."
    paras_ch  "Write about P paragraphs of about C characters each."
    exact     "Write exactly N characters."

The winner becomes the shared `length_hint()` in
AI/datapipeline/build_dataset.py, used by BOTH the chain and the
dataset builder so the training samples and the served prompts carry
the same instruction.

This is a measurement tool, not part of the pipeline.
"""

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(os.environ.get("SAMMONIC_ROOT") or
            str(Path(__file__).resolve().parent.parent.parent))
sys.path.insert(0, str(ROOT))

from AI.chains.generator import build_llm  # noqa: E402
from AI.chains.serve import (  # noqa: E402
    DEFAULT_G_GGUF,
    LlamaServers,
    find_llama_server,
)

# The corpus's real average paragraph length. The seed script is 32,375
# chars over 52 paragraphs = 622 chars a paragraph, which is what the
# system prompt's "200 to 500 characters" does NOT say.
CORPUS_CHARS_PER_PARA = 622


def variants(budget: int):
    """The candidate instructions, all asking for the same budget."""
    paras_corpus = max(1, round(budget / CORPUS_CHARS_PER_PARA))
    paras_short = max(1, round(budget / 300))
    return [
        ("ceiling", f"Keep it under {budget} characters."),
        ("bare", f"Write {budget} characters."),
        ("paras_corpus", f"Write about {paras_corpus} paragraphs."),
        ("paras_short", f"Write about {paras_short} paragraphs."),
        ("paras_ch",
         f"Write about {paras_short} paragraphs of about 300 characters "
         f"each (roughly {budget} characters total)."),
        ("exact", f"Write exactly {budget} characters."),
    ]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=int, default=1200)
    ap.add_argument("--theme", default="a lighthouse at dusk")
    ap.add_argument("--brief", default="Carry the listener through the scene. "
                                       "Keep the imagery concrete and sensory.")
    ap.add_argument("--out", default=str(ROOT / "AI" / "logs" / "probe_length.json"))
    ap.add_argument("--g-gguf", default=str(DEFAULT_G_GGUF))
    ap.add_argument("--port", type=int, default=8080)
    args = ap.parse_args(argv)

    exe = find_llama_server()
    if not exe:
        print("ERROR: llama-server.exe not found", file=sys.stderr)
        return 1

    from AI.datapipeline.build_dataset import SYSTEM_PROMPT

    results = []
    servers = LlamaServers(generator_gguf=Path(args.g_gguf),
                           generator_port=args.port,
                           generator_ctx=4096, exe=exe)
    try:
        servers.start()
        llm = build_llm(servers.generator_url, "generator")

        for name, instruction in variants(args.budget):
            user = (
                f"Write a full hypnosis script with {args.theme}.\n\n"
                "Write the next section of the script.\n\n"
                f"Section brief:\n{args.brief}\n\n"
                f"{instruction}"
            )
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user},
            ]
            from AI.chains.generator import GeneratorChain
            chain = GeneratorChain(llm)
            text = chain.invoke(messages)
            produced = len(text)
            ratio = produced / max(1, args.budget)
            results.append({
                "variant": name,
                "instruction": instruction,
                "chars": produced,
                "ratio": round(ratio, 3),
                "paragraphs": len([p for p in text.split("\n\n") if p.strip()]),
                "head": text[:180],
            })
            print(f"{name:<14} {produced:>6} chars  "
                  f"ratio={ratio:.2f}  paras={results[-1]['paragraphs']}")
    finally:
        servers.stop()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"budget": args.budget, "results": results},
                              ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nwrote {out}")

    best = max(results, key=lambda r: r["ratio"])
    print(f"closest to the budget: {best['variant']} "
          f"(ratio {best['ratio']:.2f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
