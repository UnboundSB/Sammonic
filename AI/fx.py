# -*- coding: utf-8 -*-
"""
The audio FX layer: an ambient bed under the voice.

    python AI/fx.py --voice output.wav --out output_fx.wav --bed sea
    python AI/fx.py --voice output.wav --out output_fx.wav --bed rain --level -20
    python AI/fx.py --dry-run

WHY IT IS A SEPARATE PASS, AND WHY IT RUNS AFTER THE TEMPO
-----------------------------------------------------------
`generate.py` renders the voice, then applies ffmpeg's `atempo` to slow
it to a hypnotic pace. The FX layer is a SEPARATE pass that runs AFTER
that, on the finished master.

The order matters and it is not a preference:

  - Tempo changes the VOICE's length. The ambience must be as long as
    the FINAL audio, or the bed ends early and the last minute of a
    30-minute session plays in silence.
  - Tempo is applied to the voice only. If the FX were mixed in first,
    `atempo` would slow the ambience too, and a slowed sea sounds like
    a slowed recording, not like a sea.
  - So: render -> trim -> normalize -> stitch -> TEMPO -> THEN mix the
    bed to the final duration.

WHAT "BED" MEANS
----------------
Three procedural beds, generated rather than sampled. A sampled bed
needs an audio asset, and an asset needs a licence, and a licence is
one more thing that can be wrong. Procedural beds are also
infinite -- they are generated to exactly the length needed, so there
is no loop seam and no "the ambience repeats every 30 seconds".

    sea    brown noise through a slow lowpass, with a slow swell.
           The sound of water on sand.
    rain   white noise with a gentle highpass, plus sparse droplets.
    drone  a low sine bed with slowly detuned partials. No texture --
           for a session that wants the voice alone.

All of them are numpy-only. scipy is available but not required, and
the filter here is a one-pole IIR, which is four lines of numpy and
does not need scipy.signal.

MIXING
------
The voice is the signal. The bed is a floor UNDER it:

    out = voice + bed * 10 ** (level_db / 20)

`level_db` is negative by default (-20), which is about 10% of the
voice's amplitude -- audible, clearly there, and never competing with
the words. The default is deliberately conservative: a bed that is too
loud makes the listener strain, and the whole point of the session is
that they do not have to.

The result is peak-guarded, so the mix cannot clip.
"""

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

ROOT = Path(os.environ.get("SAMMONIC_ROOT") or
            str(Path(__file__).resolve().parent.parent.parent))

DEFAULT_LEVEL_DB = -20.0
DEFAULT_SR = 24000          # Chatterbox Turbo's sample rate
BEDS = ("sea", "rain", "drone", "none")


def note(message):
    print(f"[fx] {message}", flush=True)


# ------------------------------------------------------------------ io
def read_wav(path) -> tuple:
    """Read a WAV into (samples float32 in [-1,1], sample_rate).

    Uses the stdlib `wave` module rather than torchaudio so the FX
    layer does not need the GPU stack. torchaudio is not going to be
    imported in a process that might be sharing a card with G.
    """
    import wave

    with wave.open(str(path), "rb") as w:
        n_channels = w.getnchannels()
        width = w.getsampwidth()
        rate = w.getframerate()
        frames = w.readframes(w.getnframes())

    if width == 2:
        data = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
    elif width == 4:
        data = np.frombuffer(frames, dtype="<i4").astype(np.float32) / 2147483648.0
    elif width == 1:
        data = (np.frombuffer(frames, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        raise ValueError(f"unsupported WAV sample width: {width} bytes")

    if n_channels > 1:
        data = data.reshape(-1, n_channels).mean(axis=1)
    return data, rate


def write_wav(path, samples, sr: int):
    """Write float samples to a 16-bit WAV."""
    import wave

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(samples, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(int(sr))
        w.writeframes(pcm.tobytes())


def probe_duration(path) -> Optional[float]:
    """Duration in seconds, via ffprobe, or None."""
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
            capture_output=True, text=True, timeout=30)
        return float(out.stdout.strip())
    except Exception:
        return None


# --------------------------------------------------------------- beds
def _spectral_noise(n: int, sr: int, alpha: float, seed: int,
                    lowpass: float = 0.0, highpass: float = 0.0) -> np.ndarray:
    """Noise with a 1/f^alpha power spectrum, made in the frequency domain.

    WHY NOT A ONE-POLE FILTER
    -------------------------
    A one-pole IIR is a sample-by-sample recursion, so in numpy it is
    a python loop over every sample. A 30-minute bed at 24 kHz is
    43,000,000 samples -- minutes of CPU for something that should
    take milliseconds.

    Making the noise in the FREQUENCY domain is exact, O(n log n), and
    numpy-only:

        amplitude(f) = 1 / f^alpha

    alpha = 0   white noise
    alpha = 1   pink noise (equal energy per octave)
    alpha = 2   brown noise (-3 dB/octave)

    The cutoffs are gentle rolloffs applied to the spectrum:
        lowpass   a 4th-order lowpass knee  (remove the top)
        highpass  a 2nd-order highpass knee (remove the bottom)
    """
    rng = np.random.default_rng(seed)
    freqs = np.fft.rfftfreq(n, 1.0 / sr)

    amp = np.zeros_like(freqs)
    nonzero = freqs > 0
    amp[nonzero] = 1.0 / (freqs[nonzero] ** alpha)

    if lowpass > 0:
        amp *= 1.0 / (1.0 + (freqs / lowpass) ** 4)
    if highpass > 0:
        amp *= (freqs / highpass) ** 2 / (1.0 + (freqs / highpass) ** 2)

    amp[0] = 0.0                       # no DC -- a DC offset is a click
    phase = rng.uniform(0.0, 2.0 * math.pi, size=freqs.shape)
    spec = amp * np.exp(1j * phase)

    x = np.fft.irfft(spec, n=n).astype(np.float32)
    return x / (float(np.max(np.abs(x))) or 1.0)


def make_sea(duration: float, sr: int, seed: int = 7) -> np.ndarray:
    """Brown-ish noise with a slow swell.

    The spectrum of water is concentrated at the low end, so alpha sits
    between pink and brown (1.7), with a lowpass knee at 1.2 kHz to
    take the hiss off. The swell is ~0.07 Hz -- one full breath every
    fourteen seconds -- which is what makes it read as surf rather than
    as static.
    """
    n = max(1, int(duration * sr))
    body = _spectral_noise(n, sr, alpha=1.7, seed=seed, lowpass=1200.0)

    t = np.arange(n, dtype=np.float32) / sr
    swell = 0.55 + 0.45 * (0.5 + 0.5 * np.sin(2.0 * math.pi * 0.07 * t))
    return (body * swell).astype(np.float32)


def make_rain(duration: float, sr: int, seed: int = 11) -> np.ndarray:
    """Bright noise with sparse droplets.

    Rain is close to white but has no low end -- hence a highpass
    knee at 900 Hz. The top end is rolled off at 6 kHz: rain is
    bright, but a full-spectrum hiss has a 5.7 kHz spectral centroid
    and sounds like a bad equalizer rather than like weather.

    The droplets are short decaying sines at random intervals, which
    is what stops it sounding like a hiss generator.
    """
    rng = np.random.default_rng(seed)
    n = max(1, int(duration * sr))
    hiss = _spectral_noise(n, sr, alpha=0.5, seed=seed,
                            lowpass=6000.0, highpass=900.0)

    drops = np.zeros_like(hiss)
    t0 = 0.0
    while t0 < duration:
        t0 += float(rng.uniform(0.08, 0.45))
        start = int(t0 * sr)
        length = int(0.012 * sr)
        if start + length >= n:
            break
        freq = float(rng.uniform(1400.0, 4200.0))
        env = np.exp(-np.linspace(0.0, 5.0, length)).astype(np.float32)
        wave = np.sin(2.0 * math.pi * freq * np.arange(length) / sr)
        drops[start:start + length] += (wave * env * 0.25).astype(np.float32)

    bed = hiss * 0.55 + drops
    return (bed / (float(np.max(np.abs(bed))) or 1.0)).astype(np.float32)


def make_drone(duration: float, sr: int, seed: int = 13) -> np.ndarray:
    """A low sine bed with slowly detuned partials.

    No texture at all. For a session that wants the voice alone and
    only a floor of tone underneath it.
    """
    n = max(1, int(duration * sr))
    t = np.arange(n, dtype=np.float32) / sr
    rng = np.random.default_rng(seed)

    out = np.zeros(n, dtype=np.float32)
    for freq, amp in ((55.0, 0.55), (82.5, 0.30), (110.0, 0.18),
                      (164.8, 0.08)):
        # A slow detune per partial: the beat between the two halves
        # is what stops a drone sounding like a test tone.
        drift = float(rng.uniform(0.02, 0.08))
        out += (amp * np.sin(2.0 * math.pi * freq * t
                             + 0.15 * np.sin(2.0 * math.pi * drift * t))
                ).astype(np.float32)

    # Fade in and out so the bed does not click on and off.
    fade = min(n // 2, int(3.0 * sr))
    if fade > 0:
        ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
        out[:fade] *= ramp
        out[-fade:] *= ramp[::-1]

    return (out / (float(np.max(np.abs(out))) or 1.0)).astype(np.float32)


BED_BUILDERS = {
    "sea": make_sea,
    "rain": make_rain,
    "drone": make_drone,
}


def make_bed(name: str, duration: float, sr: int, seed: int = 7) -> np.ndarray:
    if name == "none":
        return np.zeros(0, dtype=np.float32)
    builder = BED_BUILDERS.get(name)
    if builder is None:
        raise ValueError(f"unknown bed {name!r}; expected one of {BEDS}")
    return builder(duration, sr, seed)


# --------------------------------------------------------------- mixing
def mix(voice: np.ndarray, bed: np.ndarray, level_db: float) -> np.ndarray:
    """Mix the bed under the voice.

    The bed is generated to the voice's exact length, so there is
    nothing to pad or truncate. If a caller supplies a shorter bed it
    is looped -- an ambience that stops halfway is worse than no
    ambience.
    """
    if bed.size == 0:
        return voice

    if len(bed) < len(voice):
        reps = int(math.ceil(len(voice) / len(bed)))
        bed = np.tile(bed, reps)
    bed = bed[:len(voice)]

    gain = 10.0 ** (level_db / 20.0)
    out = voice.astype(np.float32) + (bed * gain).astype(np.float32)

    peak = float(np.max(np.abs(out))) if out.size else 0.0
    if peak > 0.99:
        out = out * (0.99 / peak)
    return out


def encode_mp3(wav_path, mp3_path, qscale: int = 2):
    """Encode a WAV to MP3 with ffmpeg.

    The FX layer owns the FINAL mp3, because the final mp3 has to be
    the MIXED audio. `generate.py` also writes an mp3, but that one is
    the voice master with no ambience in it -- if the FX pass did not
    re-encode, the deliverable would be the one without the bed, and
    the whole FX layer would be a file nobody listens to.
    """
    subprocess.run([
        "ffmpeg", "-y", "-i", str(wav_path),
        "-codec:a", "libmp3lame", "-qscale:a", str(qscale),
        str(mp3_path),
    ], check=True, capture_output=True)
    return str(mp3_path)


def apply_fx(voice_path, out_path, bed: str = "sea",
             level_db: float = DEFAULT_LEVEL_DB,
             seed: int = 7, report: bool = True,
             mp3_path=None) -> Dict:
    """Mix `bed` under the voice file, writing `out_path`.

    `mp3_path` optionally writes the FINAL mp3 from the mixed audio.

    Returns a dict describing what happened, for the caller to log.
    """
    voice, sr = read_wav(voice_path)
    duration = len(voice) / sr if sr else 0.0

    if bed == "none":
        if report:
            note(f"bed is 'none' -- copying the voice unchanged")
        write_wav(out_path, voice, sr)
        result = {"bed": "none", "duration_s": round(duration, 2),
                  "level_db": level_db, "out": str(out_path)}
        if mp3_path:
            encode_mp3(out_path, mp3_path)
            result["mp3"] = str(mp3_path)
        return result

    ambience = make_bed(bed, duration, sr, seed)
    mixed = mix(voice, ambience, level_db)

    write_wav(out_path, mixed, sr)
    if report:
        note(f"bed '{bed}' at {level_db:.1f} dB over {duration:.1f}s of voice")
        note(f"wrote {out_path}")

    result = {
        "bed": bed,
        "level_db": level_db,
        "duration_s": round(duration, 2),
        "sample_rate": sr,
        "out": str(out_path),
        "voice_peak": round(float(np.max(np.abs(voice))), 4) if voice.size else 0.0,
        "out_peak": round(float(np.max(np.abs(mixed))), 4) if mixed.size else 0.0,
    }
    if mp3_path:
        encode_mp3(out_path, mp3_path)
        result["mp3"] = str(mp3_path)
        if report:
            note(f"wrote {mp3_path}")
    return result


# ------------------------------------------------------------------ cli
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--voice", default=str(ROOT / "output.wav"),
                    help="the rendered voice master")
    ap.add_argument("--out", default=None,
                    help="the mixed output (default: <voice stem>_fx.wav)")
    ap.add_argument("--mp3", default=None,
                    help="also encode the MIXED audio to this mp3. The "
                         "final deliverable has to be the mixed audio, "
                         "not the bare voice.")
    ap.add_argument("--bed", default="sea", choices=list(BEDS))
    ap.add_argument("--level", type=float, default=DEFAULT_LEVEL_DB,
                    help="the bed's level under the voice, in dB")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    voice = Path(args.voice)
    out = Path(args.out) if args.out else voice.with_name(
        voice.stem + "_fx.wav")

    if args.dry_run:
        print("== FX DRY RUN ==")
        print(f"voice : {voice}  ({'exists' if voice.exists() else 'MISSING'})")
        print(f"out   : {out}")
        print(f"bed   : {args.bed}")
        print(f"level : {args.level:.1f} dB")
        dur = probe_duration(voice) if voice.exists() else None
        if dur:
            print(f"length: {dur:.1f}s")
            print("note  : the bed is generated to EXACTLY this length, so "
                  "there is no loop seam")
        print("\nnothing was written.")
        return 0

    if not voice.exists():
        print(f"ERROR: voice file not found: {voice}", file=sys.stderr)
        return 1

    result = apply_fx(voice, out, bed=args.bed, level_db=args.level,
                      seed=args.seed, mp3_path=args.mp3)
    print("@@RESULT " + json.dumps(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
