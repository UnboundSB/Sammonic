# -*- coding: utf-8 -*-
"""
Produce a script, end to end, from a theme and a duration.

    python AI/chains/run_script.py --theme "a lighthouse at dusk" --minutes 10
    python AI/chains/run_script.py --theme "..." --minutes 10 --render
    python AI/chains/run_script.py --theme "..." --minutes 10 --dry-run

THIS IS THE ENTRY POINT THAT WAS MISSING
-----------------------------------------
The chain pipeline (G + D + memory) existed and worked. Nothing ran
it: the sidecar's `/generate` route only renders TTS from a script file
that already exists, the GUI never called the chain, and the
self-test had to be driven by hand against a server somebody started
by hand.

So the pipeline existed but the product did not.

WHAT IT DOES
------------
    1. start llama-server for G (and for D, if a trained checkpoint exists)
    2. run the chain: plan -> memory read -> generate -> lint -> score
       -> revise -> memory write, section by section
    3. write the script to a file
    4. optionally render it to audio, then mix the FX bed under it
    5. stop the servers

The servers are started and stopped BY THIS SCRIPT, so it is the only
thing that owns the card. If a server is already serving on the port
it is ADOPTED rather than duplicated, and left running afterwards.

THE ORDER OF OPERATIONS, AND WHY
--------------------------------
The FX layer runs AFTER the TTS render, and the TTS render runs AFTER
the script is written. Each stage frees what it does not need:

    script  ->  G and D are holding the card
    audio   ->  the script is on disk, so G and D can be STOPPED and
                the card handed to Chatterbox
    fx      ->  pure CPU/numpy, after the tempo pass

Chatterbox and G cannot both be resident on a 6 GB card. The script
is the durable artefact: it is written, checked and editable long
before any audio exists.

HEARTBEATS
----------
The sidecar parses `@@PROGRESS {...}` and `@@RESULT {...}` lines out
of this process's log, exactly as it does for `generate.py`. So this
script can be spawned as a sidecar job and the UI gets live progress
without knowing anything about the chain.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

ROOT = Path(os.environ.get("SAMMONIC_ROOT") or
            str(Path(__file__).resolve().parent.parent.parent))
sys.path.insert(0, str(ROOT))

from AI.chains.discriminator import DiscriminatorChain  # noqa: E402
from AI.chains.generator import GeneratorChain, build_llm  # noqa: E402
from AI.chains.intake import build_brief, parse_duration, refine_brief  # noqa: E402
from AI.chains.memory import MemoryLayer, ReferenceMemory  # noqa: E402
from AI.chains.pipeline import ScriptPipeline, ScriptRequest  # noqa: E402
from AI.chains.serve import (  # noqa: E402
    DEFAULT_G_GGUF,
    LlamaServers,
    default_d_gguf,
    find_llama_server,
)

# The renderer and the FX layer live at the repo root / AI/.
RENDER_SCRIPT = ROOT / "generate.py"
FX_SCRIPT = ROOT / "AI" / "fx.py"

# The tempo the renderer applies. 0.5 is the hypnotic pace (~130 wpm)
# and it is what the duration budget is computed against.
TEMPO = 0.5


def note(message):
    print(f"[run] {message}", flush=True)


def emit_progress(payload):
    print("@@PROGRESS " + json.dumps(payload), flush=True)


def emit_result(payload):
    print("@@RESULT " + json.dumps(payload), flush=True)


# ------------------------------------------------------------------ the run
def generate_script(theme: str, minutes: Optional[float] = None,
                    context: str = "",
                    intake_model: bool = True,
                    section_chars: int = 1800,
                    max_attempts: int = 3,
                    accept_threshold: float = 0.5,
                    generator_url: str = "http://127.0.0.1:8080/v1",
                    discriminator_url=None,
                    generator_model: str = "generator",
                    discriminator_model: str = "discriminator",
                    memory_capacity: int = 12,
                    memory_max_chars: int = 2400,
                    out_path=None,
                    compress: bool = True,
                    progress=None) -> dict:
    """Run the chain and return the result.

    `context` is the user's FREEFORM description of what they want. It
    goes through the intake phase (AI/chains/intake.py), which turns it
    into a brief and an outline, and the outline's briefs replace the
    static ARC briefs in the plan. The SHAPE of the script -- the number
    of sections, the budgets, the paragraph counts -- is still decided
    by the duration alone.

    `minutes` may be None, in which case the duration is read out of the
    context ("about twenty minutes"). An explicit duration always wins
    over one found in the context.

    `progress` is an optional callable: it is called with
    (section_index, total_sections, section_result) after each section,
    so the caller can emit heartbeats without this function knowing
    about the sidecar.
    """
    llm = build_llm(generator_url, generator_model)
    generator = GeneratorChain(llm)

    # ---- the intake phase ---------------------------------------------
    # The brief is built FIRST, before the pipeline exists, because the
    # brief is what the pipeline is planned around.
    #
    # The deterministic layer always runs. The model layer is one extra
    # call to G and it can fail without failing the run -- the whole
    # point of the floor.
    brief = build_brief(context=context, minutes=minutes, theme=theme)
    minutes = brief.minutes
    theme = brief.theme or theme
    outline = brief.to_outline()

    if brief.context.strip():
        if intake_model:
            brief = refine_brief(llm, brief)
            outline = brief.to_outline()
        note(f"intake ({brief.source}): scene = {brief.scene[:120]!r}")
        for n in brief.notes:
            note(f"  intake: {n}")
        if progress:
            progress(-1, 0, None)
    else:
        note("no context was given: the static ARC briefs are in use")

    memory = MemoryLayer(capacity=memory_capacity, max_chars=memory_max_chars)
    reference = ReferenceMemory()

    discriminator = None
    if discriminator_url:
        discriminator = DiscriminatorChain(endpoint=discriminator_url,
                                          model=discriminator_model)
        note(f"D is wired: {discriminator_url} "
             f"(accept threshold {accept_threshold:.2f})")
    else:
        note("NO D: the lint gate is the only gate. "
             "A trained D checkpoint in AI/discriminator/gguf/ turns it on.")

    pipe = ScriptPipeline(generator=generator, discriminator=discriminator,
                          memory=memory, reference=reference,
                          compress=compress)

    req = ScriptRequest(theme=theme, minutes=minutes,
                        section_chars=section_chars,
                        max_attempts=max_attempts,
                        accept_threshold=accept_threshold,
                        outline=outline if brief.context.strip() else None)

    # The pipeline calls this after each section is DONE. That is the
    # honest granularity: a section is the unit of work, and a section
    # that took three attempts is three attempts' worth of time.
    def on_section(index, total, section):
        if progress:
            progress(index, total, section)

    result = pipe.run(req, on_section=on_section)

    if out_path:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(result.text, encoding="utf-8")
        note(f"wrote {out_path} ({result.chars} chars, "
             f"{result.minutes_produced:.2f} min of speech)")

    summary = result.to_dict()
    summary["script_path"] = str(out_path) if out_path else None
    summary["brief"] = brief.to_dict()
    summary["outline"] = outline
    return summary


# ------------------------------------------------------------------ audio
def render_audio(script_path, reference_audio, out_wav, out_mp3,
                 tempo: float = TEMPO, quiet: bool = True) -> dict:
    """Render the script to audio with Chatterbox.

    This is a SUBPROCESS, not an import: Chatterbox loads torch and
    takes the card, and it must not share a process with the chain.

    `out_mp3` is the mp3 of the VOICE MASTER -- no ambience. The final
    mp3 is written by the FX pass, because the deliverable has to be
    the mixed audio. If the render wrote the deliverable, the FX layer
    would be a file nobody listens to.
    """
    argv = [
        sys.executable, str(RENDER_SCRIPT),
        "--script", str(script_path),
        "--reference", str(reference_audio),
        "--out-wav", str(out_wav),
        "--out-mp3", str(out_mp3),
        "--tempo", str(tempo),
    ]
    if quiet:
        argv.append("--quiet")

    note(f"rendering audio (tempo {tempo}) -- this takes minutes per "
         "10 minutes of script")
    proc = subprocess.run(argv, cwd=str(ROOT))
    if proc.returncode != 0:
        raise RuntimeError(f"the renderer failed with code {proc.returncode}")
    return {"wav": str(out_wav), "voice_mp3": str(out_mp3), "tempo": tempo}


def apply_fx(voice_path, out_path, bed: str = "sea",
             level_db: float = -20.0, mp3_path=None) -> dict:
    """Mix the ambience under the voice.

    Runs AFTER the tempo pass -- see AI/fx.py's header for why the
    order is not a preference.
    """
    if bed == "none":
        return {"bed": "none", "out": str(out_path)}

    argv = [
        sys.executable, str(FX_SCRIPT),
        "--voice", str(voice_path),
        "--out", str(out_path),
        "--bed", bed,
        "--level", str(level_db),
    ]
    if mp3_path:
        argv += ["--mp3", str(mp3_path)]
    proc = subprocess.run(argv, cwd=str(ROOT))
    if proc.returncode != 0:
        raise RuntimeError(f"the FX layer failed with code {proc.returncode}")
    result = {"bed": bed, "level_db": level_db, "out": str(out_path)}
    if mp3_path:
        result["mp3"] = str(mp3_path)
    return result


# ------------------------------------------------------------------ cli
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--theme", default="a lighthouse at dusk, with a slow sea")
    ap.add_argument("--minutes", type=float, default=None,
                    help="the length in minutes; if omitted, it is read out "
                         "of --context, and defaults to 5")
    ap.add_argument("--context", default="",
                    help="the user's own words about what they want; this "
                         "goes through the intake phase and becomes the "
                         "outline the sections are written from")
    ap.add_argument("--context-file", default=None,
                    help="read the context from a file instead of the "
                         "command line (the sidecar uses this, so a long "
                         "context cannot run into the argv limit)")
    ap.add_argument("--no-intake-model", action="store_true",
                    help="skip the model layer of the intake phase and use "
                         "only the deterministic one")
    ap.add_argument("--out", default=str(ROOT / "script.txt"))
    ap.add_argument("--section-chars", type=int, default=1800)
    ap.add_argument("--max-attempts", type=int, default=3)
    ap.add_argument("--accept-threshold", type=float, default=0.5)
    ap.add_argument("--g-gguf", default=str(DEFAULT_G_GGUF))
    ap.add_argument("--d-gguf", default=None,
                    help="D's GGUF; default is the newest in "
                         "AI/discriminator/gguf/")
    ap.add_argument("--g-port", type=int, default=8080)
    ap.add_argument("--d-port", type=int, default=8081)
    ap.add_argument("--g-ctx", type=int, default=4096)
    ap.add_argument("--d-ctx", type=int, default=2048)
    ap.add_argument("--d-on-cpu", action="store_true",
                    help="run D on the CPU so G owns the whole card")
    ap.add_argument("--render", action="store_true",
                    help="also render the script to audio")
    ap.add_argument("--reference", default=str(ROOT / "reference_audio.wav"))
    ap.add_argument("--out-wav", default=str(ROOT / "output.wav"))
    ap.add_argument("--out-mp3", default=str(ROOT / "output.mp3"))
    ap.add_argument("--bed", default="sea", choices=["sea", "rain", "drone", "none"])
    ap.add_argument("--fx-level", type=float, default=-20.0)
    ap.add_argument("--tempo", type=float, default=TEMPO)
    ap.add_argument("--no-compress", action="store_true",
                    help="skip the memory compression pass")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force-gpu", action="store_true",
                    help="take the card even if something else is using it "
                         "(the lease still serializes Sammonic jobs)")
    ap.add_argument("--lock-timeout", type=float, default=0.0,
                    help="seconds to wait for the GPU lease (0 = fail now)")
    args = ap.parse_args(argv)

    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = ROOT / out_path

    # A context file is the sidecar's route, because a long context does
    # not belong on a command line -- the argv limit is 32 KB on Windows
    # and the context is free text from a textarea.
    context = args.context
    if args.context_file:
        context_path = Path(args.context_file)
        if not context_path.is_absolute():
            context_path = ROOT / context_path
        try:
            context = context_path.read_text(encoding="utf-8")
        except OSError as exc:
            print(f"ERROR: could not read the context file "
                  f"{context_path}: {exc}", file=sys.stderr)
            return 1
        # The context file is scratch: it exists so a long textarea does
        # not have to fit in an argv, and it is deleted as soon as it has
        # been read. Leaving it behind would accumulate one file per job.
        try:
            context_path.unlink()
        except OSError:
            pass

    # The duration: the command line wins, then the context, then the
    # historical default. The order matters -- a caller that asked for
    # ten minutes must get ten minutes even if the context rambles about
    # "a twenty minute session".
    minutes = args.minutes
    if minutes is None:
        minutes = parse_duration(context) or 5.0

    d_gguf = Path(args.d_gguf) if args.d_gguf else default_d_gguf()
    exe = find_llama_server()

    if args.dry_run:
        print("== DRY RUN ==")
        print(f"theme          : {args.theme}")
        print(f"minutes        : {minutes}")
        print(f"context        : {context[:200] or '(none)'}")
        print(f"intake model   : {'no' if args.no_intake_model else 'yes'}")
        print(f"budget         : {int(minutes * 60 * 11.42)} chars "
              f"(at 22.84 chars/sec x tempo {TEMPO})")
        print(f"script out     : {out_path}")
        print(f"llama-server   : {exe or 'NOT FOUND'}")
        print(f"G gguf         : {args.g_gguf}")
        print(f"D gguf         : {d_gguf or 'none (no trained D yet)'}")
        print(f"render audio   : {args.render}")
        if args.render:
            print(f"  voice        : {args.out_wav}")
            print(f"  mp3          : {args.out_mp3}")
            print(f"  fx bed       : {args.bed} at {args.fx_level} dB")
        print("\nnothing was run and nothing was written.")
        return 0

    if not exe:
        print("ERROR: llama-server.exe not found. Set SAMMONIC_LLAMA_SERVER "
              "or SAMMONIC_LLAMACPP.", file=sys.stderr)
        return 1

    started = time.time()
    servers = LlamaServers(
        generator_gguf=Path(args.g_gguf),
        discriminator_gguf=d_gguf,
        generator_port=args.g_port,
        discriminator_port=args.d_port,
        generator_ctx=args.g_ctx,
        discriminator_ctx=args.d_ctx,
        d_gpu_layers=0 if args.d_on_cpu else 99,
        exe=exe,
        force_gpu=args.force_gpu,
        lock_timeout=args.lock_timeout,
    )

    try:
        servers.start()
        note("servers up")

        def on_section(i, total, section):
            if section is None:
                # The intake heartbeat. There is no section yet, so the
                # counters are absent and the UI shows "reading the
                # brief" instead of a fraction.
                emit_progress({"stage": "intake"})
                return
            emit_progress({
                "stage": "script",
                "i": i, "total": total,
                "chars": section.chars,
                "attempts": section.attempts,
                "accepted": section.accepted,
                "score": section.score,
            })

        summary = generate_script(
            theme=args.theme,
            minutes=minutes,
            context=context,
            intake_model=not args.no_intake_model,
            section_chars=args.section_chars,
            max_attempts=args.max_attempts,
            accept_threshold=args.accept_threshold,
            generator_url=servers.generator_url,
            discriminator_url=servers.discriminator_url,
            out_path=out_path,
            compress=not args.no_compress,
            progress=on_section,
        )
    finally:
        # The servers go down BEFORE the TTS render: Chatterbox needs
        # the card, and G is holding 3+ GB of it.
        servers.stop()
        note("servers down")

    result = {
        "script": str(out_path),
        "chars": summary["chars"],
        "minutes": summary["minutes_produced"],
        "sections": summary["sections"],
        "memory": summary["memory"],
        "reference": summary["reference"],
        "elapsed_s": round(time.time() - started, 1),
        # The brief and the outline come back with the result so the UI
        # can show what the intake decided. A script whose outline is
        # invisible is a script whose failures are undebuggable.
        "brief": summary.get("brief"),
        "outline": summary.get("outline"),
    }

    if args.render:
        try:
            # The renderer writes the VOICE master's mp3 to a side
            # path. The deliverable mp3 is written by the FX pass, from
            # the MIXED audio -- otherwise the final deliverable is the
            # one without the ambience and the FX layer is a file
            # nobody listens to.
            voice_mp3 = str(Path(args.out_mp3).with_name(
                Path(args.out_mp3).stem + "_voice.mp3"))
            result["audio"] = render_audio(
                out_path, args.reference, args.out_wav, voice_mp3,
                tempo=args.tempo)

            fx_out = str(Path(args.out_wav).with_name(
                Path(args.out_wav).stem + "_fx.wav"))
            result["fx"] = apply_fx(args.out_wav, fx_out,
                                    bed=args.bed, level_db=args.fx_level,
                                    mp3_path=args.out_mp3)
        except Exception as e:
            result["audio_error"] = str(e)
            note(f"the audio stage failed: {e}")

    emit_result(result)
    return 0


if __name__ == "__main__":
    sys.exit(main())
