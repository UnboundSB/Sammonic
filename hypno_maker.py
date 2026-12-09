# -*- coding: utf-8 -*-
"""
Hypno Maker - Chatterbox TTS session builder
Single-file app: reference management, script editor, linter, generation, MP3 export.
Requires: chatterbox-tts, torch, torchaudio, pyloudnorm, ffmpeg on PATH.

IT ALSO WRITES SCRIPTS NOW
--------------------------
The GUI used to edit a script that already existed. It could not MAKE one,
which meant the whole chain -- G, the lint gate, D, the memory -- was
unreachable from the app that was supposed to use it.

So there is a second path here: the "WRITE SCRIPT" button asks the
Sammonic sidecar to run the pipeline, and the sidecar owns the GPU lease,
the llama-server and the child process. This GUI only asks and watches; it
never loads a model for the script job.

THE GPU IS EXCLUSIVE
--------------------
The script job (llama-server, ~3 GB) and the TTS render (Chatterbox, ~2.5
GB) cannot both be resident on a 6 GB card. The two buttons are therefore
mutually exclusive while one of them is running. That is not politeness --
it is the difference between a render and an out-of-memory crash.
"""

import json
import os
import re
import queue
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, scrolledtext

APP_DIR = os.path.dirname(os.path.abspath(__file__))
SCRIPT_FILE = os.path.join(APP_DIR, "script.txt")
REF_FILE = os.path.join(APP_DIR, "reference_audio.wav")
OUT_WAV = os.path.join(APP_DIR, "output.wav")
OUT_MP3 = os.path.join(APP_DIR, "output.mp3")
SIDECAR_LOG = os.path.join(APP_DIR, "sidecar.log")

# The sidecar's origin. Loopback only: the sidecar has no auth and owns
# the GPU lease, so it must not be reachable from the network.
API_ORIGIN = os.environ.get("SAMMONIC_API", "http://127.0.0.1:8765")

SILENCE_BETWEEN_PARAS = 0.35
TARGET_LUFS = -23.0

# Measured speech rate for Chatterbox Turbo at tempo 1.0.
#   script.txt 32,375 chars, 52 paragraphs -> 1,417.29 s rendered (23.62 min)
#   => 22.84 chars/sec
# architecture.md:346 says ~27 s per 600-char chunk => 22.2 chars/sec.
# Two independent sources agree. The old 11.9 constant was 1.92x off.
# generate.py applies ffmpeg `atempo` after rendering, so the effective rate
# is CHARS_PER_SEC * tempo.
CHARS_PER_SEC = 22.84

ALLOWED_TAGS = {"[laugh]", "[chuckle]", "[sigh]", "[gasp]", "[cough]",
                "[clear throat]", "[sniff]", "[groan]", "[shush]"}
EMOJI_RE = re.compile(
    "[\U0001F000-\U0001FAFF\U00002600-\U000027BF\U0001F1E6-\U0001F1FF"
    "\U00002B00-\U00002BFF\U0001F900-\U0001F9FF\U0000FE00-\U0000FE0F\U0000200D]+"
)


# ---------------------------------------------------------------- utilities
def probe_duration(path):
    """Duration in seconds via ffprobe, or None."""
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1", path],
            capture_output=True, text=True, timeout=30)
        m = re.search(r"([0-9.]+)", out.stdout)
        return float(m.group(1)) if m else None
    except Exception:
        return None


def lint_script(text):
    """Return (errors, warnings, info) for the Chatterbox Turbo format."""
    errors, warnings, info = [], [], []
    paras = [p.strip() for p in text.split("\n\n") if p.strip()]

    for i, p in enumerate(paras, 1):
        if len(p) > 1000:
            errors.append(f"Chunk {i}: {len(p)} chars - over the 1000 hard limit, split it")
        elif len(p) > 500:
            warnings.append(f"Chunk {i}: {len(p)} chars - works, but 200-500 is the sweet spot")
        elif len(p) < 200:
            warnings.append(f"Chunk {i}: only {len(p)} chars - thin, consider extending")

    tags = re.findall(r"\[[a-z ]+\]", text)
    illegal = sorted(set(tags) - ALLOWED_TAGS)
    if illegal:
        errors.append("Illegal bracketed tags (Chatterbox reads them aloud): " + ", ".join(illegal))
    else:
        info.append(f"Tags OK: {len(tags)} used, all legal")

    if EMOJI_RE.search(text):
        errors.append("Emoji/symbol characters found - strip them")

    if "<" in text and ">" in text:
        errors.append("SSML-style angle brackets found - not supported")

    if re.search(r"\((\*|whisper|sigh|pause)", text, re.I):
        errors.append("Stage directions in parentheses found - not readable")

    info.append(f"Chunks: {len(paras)} | Total: {len(text)} chars")
    if paras:
        info.append(f"Chunk range: {len(min(paras, key=len))}-{len(max(paras, key=len))} chars")
    # MEASURED rate, not estimated. The old constant here was 11.9 chars/sec,
    # which is 1.92x too slow and predicted 45 min for a script that renders
    # in 23.6. Ground truth from the actual render:
    #     script.txt 32,375 chars, 52 paragraphs -> 1,417.29 s  (23.62 min)
    #     => 22.84 chars/sec at tempo 1.0
    # architecture.md independently says "~27 s of audio per 600-char chunk"
    # => 22.2 chars/sec. Two sources agree; 11.9 was the outlier.
    # generate.py applies ffmpeg `atempo` after rendering, so the effective
    # rate is 22.84 * tempo. TEMPO is the user's pacing choice.
    TEMPO = 0.5                       # ~130 wpm, hypnotic
    est = len(text) / (CHARS_PER_SEC * TEMPO)
    info.append(f"Estimated audio: ~{est/60:.1f} min")
    return errors, warnings, info


# ------------------------------------------------------------- generation
def run_generation(msg_queue, script_text, ref_path):
    """Worker-thread pipeline. Sends messages: ('log', s) / ('prog', done, total)."""
    try:
        import torch
        import torchaudio as ta
        import pyloudnorm as pyln
        from chatterbox.tts_turbo import ChatterboxTurboTTS

        msg_queue.put(("log", f"Reading script: {len(script_text)} chars"))
        chunks = [c.strip() for c in script_text.split("\n\n") if c.strip()]
        if not chunks:
            msg_queue.put(("log", "ERROR: script is empty"))
            return
        msg_queue.put(("log", f"{len(chunks)} chunks to generate"))

        msg_queue.put(("log", "Loading Chatterbox Turbo model..."))
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = ChatterboxTurboTTS.from_pretrained(device=device)
        sr = model.sr
        msg_queue.put(("log", f"Model ready on {device} (sr={sr})"))

        silence = torch.zeros(int(sr * SILENCE_BETWEEN_PARAS))

        def trim(wav):
            thr = wav.abs().max() * (10 ** (-40 / 20))
            idx = (wav.abs() > thr).nonzero(as_tuple=True)[0]
            return wav[idx[0]: idx[-1] + 1] if len(idx) else wav

        def norm(wav):
            meter = pyln.Meter(sr)
            ln = meter.integrated_loudness(wav.numpy())
            if ln == float("-inf"):
                return wav
            import pyloudnorm as p2
            return torch.from_numpy(p2.normalize.loudness(wav.numpy(), ln, TARGET_LUFS)).float()

        pieces = []
        for i, chunk in enumerate(chunks, 1):
            msg_queue.put(("log", f"[{i}/{len(chunks)}] {chunk[:45]}..."))
            wav = model.generate(chunk, audio_prompt_path=ref_path)
            if wav.dim() == 2:
                wav = wav.squeeze(0)
            wav = norm(trim(wav.cpu().float()))
            pieces.append(wav)
            if i < len(chunks):
                pieces.append(silence.clone())
            msg_queue.put(("prog", i, len(chunks)))

        full = torch.cat(pieces)
        peak = full.abs().max()
        if peak > 0.95:
            full = full * (0.95 / peak)
        ta.save(OUT_WAV, full.unsqueeze(0), sr)
        msg_queue.put(("log", f"Saved output.wav ({full.shape[0]/sr:.1f}s)"))

        msg_queue.put(("log", "Converting to MP3..."))
        subprocess.run(["ffmpeg", "-y", "-i", OUT_WAV,
                        "-codec:a", "libmp3lame", "-qscale:a", "2", OUT_MP3],
                       check=True, capture_output=True)
        msg_queue.put(("log", "DONE: output.mp3"))
    except Exception as e:
        msg_queue.put(("log", f"ERROR: {e}"))


# ------------------------------------------------------- the sidecar client
def api_call(path, payload=None, timeout=30.0):
    """Call the sidecar. Returns (status, body).

    A ConnectionError is raised when the sidecar cannot be reached at
    all, because "the sidecar is not running" and "the sidecar refused
    the job" are different problems and the user needs to be told which
    one it is.
    """
    url = API_ORIGIN + path
    data = None
    headers = {"Accept": "application/json"}
    method = "GET"
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
        method = "POST"

    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", "replace")
            return resp.status, _json_or(raw, {})
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", "replace")
        return exc.code, _json_or(raw, {"error": raw.strip() or str(exc.reason)})
    except urllib.error.URLError as exc:
        raise ConnectionError(
            f"cannot reach the Sammonic sidecar at {API_ORIGIN} "
            f"({exc.reason}) -- start it with: python AI/sidecar_server.py"
        ) from exc
    except OSError as exc:
        raise ConnectionError(
            f"cannot reach the Sammonic sidecar at {API_ORIGIN} ({exc})"
        ) from exc


def _json_or(raw, fallback):
    try:
        parsed = json.loads(raw)
    except (ValueError, TypeError):
        return fallback
    return parsed if isinstance(parsed, type(fallback)) else fallback


def sidecar_alive(timeout=2.0):
    """True when the sidecar answers /health."""
    try:
        status, _ = api_call("/health", timeout=timeout)
        return status == 200
    except ConnectionError:
        return False


def start_sidecar():
    """Start the sidecar as a detached child. Returns True if it came up.

    The sidecar is a long-lived service that owns the GPU lease, so it is
    NOT killed when this GUI closes: a render in progress must survive a
    window being closed.
    """
    script = os.path.join(APP_DIR, "AI", "sidecar_server.py")
    if not os.path.exists(script):
        raise FileNotFoundError(f"sidecar not found: {script}")

    log = open(SIDECAR_LOG, "ab")
    try:
        subprocess.Popen(
            [sys.executable, script],
            cwd=APP_DIR,
            stdout=log,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0),
        )
    finally:
        log.close()

    for _ in range(40):
        if sidecar_alive():
            return True
        time.sleep(0.5)
    return False


# ------------------------------------------------------ the script job
def run_script_job(msg_queue, theme, minutes, context, poll=1.5):
    """Ask the sidecar to write a script and follow it to the end.

    The sidecar owns the GPU lease, the llama-server and the child process.
    This thread only asks and watches; it never loads a model.

    Messages sent on the queue:
        ("log", text)             a line of the job's log
        ("script_prog", i, total) a section was finished
        ("script_stage", text)    a stage change (e.g. reading the brief)
        ("script_done", path, chars, minutes)
        ("script_error", text)
    """
    try:
        status, body = api_call("/script", {
            "theme": theme,
            "minutes": minutes,
            "context": context,
            "out": os.path.basename(SCRIPT_FILE),
        })
    except ConnectionError as exc:
        msg_queue.put(("log", f"ERROR: {exc}"))
        msg_queue.put(("script_error", str(exc)))
        return

    if status != 202:
        message = body.get("error") or f"the sidecar answered HTTP {status}"
        msg_queue.put(("log", f"ERROR: {message}"))
        msg_queue.put(("script_error", str(message)))
        return

    job_id = body.get("job", "?")
    msg_queue.put(("log", f"Script job {job_id} started ({minutes:g} min)"))

    last_line = None
    while True:
        time.sleep(poll)
        try:
            status, snap = api_call(f"/status/{job_id}")
        except ConnectionError as exc:
            msg_queue.put(("log", f"ERROR: {exc}"))
            msg_queue.put(("script_error", str(exc)))
            return

        if status != 200:
            message = snap.get("error") or f"the sidecar answered HTTP {status}"
            msg_queue.put(("log", f"ERROR: {message}"))
            msg_queue.put(("script_error", str(message)))
            return

        # The log tail is a bounded deque, so it scrolls. Printing the
        # lines after the last one we saw is how the tail is followed
        # without printing the same line twice.
        tail = snap.get("log_tail") or []
        if last_line is not None and last_line in tail:
            index = len(tail) - 1 - tail[::-1].index(last_line)
            fresh = tail[index + 1:]
        elif last_line is None:
            fresh = list(tail)
        else:
            fresh = list(tail)
        for line in fresh:
            msg_queue.put(("log", line))
        if tail:
            last_line = tail[-1]

        progress = snap.get("progress") or {}
        if progress.get("stage") == "intake":
            msg_queue.put(("script_stage", "reading the brief..."))
        i, total = progress.get("i"), progress.get("total")
        if isinstance(i, int) and isinstance(total, int) and total:
            msg_queue.put(("script_prog", i, total))

        state = snap.get("state")
        if state in ("done", "error", "cancelled"):
            break

    if state != "done":
        message = snap.get("error") or f"the job {state}"
        msg_queue.put(("log", f"ERROR: {message}"))
        msg_queue.put(("script_error", str(message)))
        return

    result = snap.get("result") or {}
    path = result.get("script") or SCRIPT_FILE
    chars = result.get("chars") or 0
    minutes_out = result.get("minutes") or 0.0
    msg_queue.put(("log", f"Script written: {path} ({chars} chars, "
                          f"{minutes_out:.2f} min of speech)"))
    msg_queue.put(("script_done", path, chars, minutes_out))


# ------------------------------------------------------------------- GUI
class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Hypno Maker - Chatterbox TTS Session Builder")
        self.geometry("860x980")
        self.minsize(700, 760)
        self.msg_queue = queue.Queue()
        self.worker = None
        # The script job runs on the GPU too, so it is tracked separately
        # from the render -- but the two are mutually exclusive.
        self.script_worker = None
        self._build_ui()
        self.after(100, self._poll_queue)

    # ---- UI ----
    def _build_ui(self):
        pad = {"padx": 10, "pady": 4}

        # Reference row
        ref_frame = ttk.LabelFrame(self, text="Reference Audio (voice clone, 10s+ WAV)")
        ref_frame.pack(fill="x", **pad)
        ttk.Button(ref_frame, text="Browse...", command=self._browse_ref).pack(side="left", padx=6, pady=6)
        self.ref_label = ttk.Label(ref_frame, text="reference_audio.wav (default)")
        self.ref_label.pack(side="left", padx=6)
        self.ref_dur = ttk.Label(ref_frame, text="duration: -")
        self.ref_dur.pack(side="right", padx=6)

        # Write-the-script row: the intake phase and the pipeline.
        self.write_frame = ttk.LabelFrame(
            self, text="Write a script (your words -> brief -> outline -> script)")
        self.write_frame.pack(fill="x", **pad)

        self.context_text = scrolledtext.ScrolledText(
            self.write_frame, height=4, wrap="word", font=("Consolas", 10))
        self.context_text.pack(fill="x", padx=6, pady=(6, 2))
        self.context_text.insert(
            "1.0",
            "A quiet harbour at dawn. The smell of salt on wet stone, the "
            "creak of rope on a mooring post. No counting. Slow and warm.")

        write_row = ttk.Frame(self.write_frame)
        write_row.pack(fill="x", padx=6, pady=(4, 2))

        ttk.Label(write_row, text="theme").pack(side="left")
        self.theme_var = tk.StringVar(value="a lighthouse at dusk, with a slow sea")
        ttk.Entry(write_row, textvariable=self.theme_var, width=34).pack(
            side="left", padx=4)

        ttk.Label(write_row, text="minutes").pack(side="left", padx=(8, 0))
        self.minutes_var = tk.StringVar(value="10")
        ttk.Entry(write_row, textvariable=self.minutes_var, width=5).pack(
            side="left", padx=4)

        self.write_btn = ttk.Button(write_row, text="WRITE SCRIPT",
                                    command=self._write_script)
        self.write_btn.pack(side="left", padx=8)

        self.sidecar_btn = ttk.Button(write_row, text="Start sidecar",
                                      command=self._start_sidecar)
        self.sidecar_btn.pack(side="left")

        self.write_status = ttk.Label(self.write_frame, text="idle")
        self.write_status.pack(side="left", padx=6, pady=(0, 6))

        self.write_progress = ttk.Progressbar(self.write_frame, mode="determinate",
                                               maximum=100)
        self.write_progress.pack(fill="x", padx=6, pady=(0, 6))

        # Script editor
        script_frame = ttk.LabelFrame(self, text="Script (blank line = pause/new chunk)")
        script_frame.pack(fill="both", expand=True, **pad)
        self.text = scrolledtext.ScrolledText(script_frame, wrap="word", font=("Consolas", 10))
        self.text.pack(fill="both", expand=True, padx=6, pady=6)
        btn_row = ttk.Frame(script_frame)
        btn_row.pack(fill="x", padx=6, pady=(0, 6))
        ttk.Button(btn_row, text="Load script.txt", command=self._load_script).pack(side="left")
        ttk.Button(btn_row, text="Save", command=self._save_script).pack(side="left", padx=6)
        ttk.Button(btn_row, text="Lint", command=self._lint).pack(side="left", padx=6)

        # Lint report
        lint_frame = ttk.LabelFrame(self, text="Lint Report")
        lint_frame.pack(fill="x", **pad)
        self.lint_box = tk.Text(lint_frame, height=6, wrap="word", font=("Consolas", 9),
                                bg="#1e1e1e", fg="#d4d4d4", state="disabled")
        self.lint_box.pack(fill="x", padx=6, pady=6)

        # Generate row
        gen_frame = ttk.Frame(self)
        gen_frame.pack(fill="x", **pad)
        self.gen_btn = ttk.Button(gen_frame, text="GENERATE", command=self._generate)
        self.gen_btn.pack(side="left")
        self.progress = ttk.Progressbar(gen_frame, mode="determinate", maximum=100)
        self.progress.pack(side="left", fill="x", expand=True, padx=10)
        self.eta_label = ttk.Label(gen_frame, text="idle")
        self.eta_label.pack(side="right")

        # Log
        log_frame = ttk.LabelFrame(self, text="Log")
        log_frame.pack(fill="both", expand=True, **pad)
        self.log_box = scrolledtext.ScrolledText(log_frame, height=10, wrap="word",
                                                 font=("Consolas", 9), bg="#1e1e1e", fg="#d4d4d4")
        self.log_box.pack(fill="both", expand=True, padx=6, pady=6)
        self.log_box.tag_config("err", foreground="#f44747")

        self._load_script()
        self._refresh_ref()

    # ---- actions ----
    def _browse_ref(self):
        path = filedialog.askopenfilename(
            initialdir=APP_DIR, title="Select reference WAV",
            filetypes=[("WAV files", "*.wav"), ("All files", "*.*")])
        if path:
            self.ref_path = path
            self._refresh_ref()

    def _refresh_ref(self):
        path = getattr(self, "ref_path", REF_FILE)
        dur = probe_duration(path) if os.path.exists(path) else None
        self.ref_label.config(text=os.path.basename(path) + ("" if os.path.exists(path) else "  (MISSING)"))
        if dur is None:
            self.ref_dur.config(text="duration: -")
        else:
            flag = "OK" if dur >= 10 else "TOO SHORT (need 10s+)"
            self.ref_dur.config(text=f"duration: {dur:.1f}s  {flag}")

    def _load_script(self, path=SCRIPT_FILE):
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                self.text.delete("1.0", "end")
                self.text.insert("1.0", f.read())
            self._log(f"Loaded {path}")

    def _save_script(self):
        with open(SCRIPT_FILE, "w", encoding="utf-8") as f:
            f.write(self.text.get("1.0", "end-1c"))
        self._log("Saved script.txt")

    def _lint(self):
        errors, warnings, info = lint_script(self.text.get("1.0", "end-1c"))
        self.lint_box.config(state="normal")
        self.lint_box.delete("1.0", "end")
        for e in errors:
            self.lint_box.insert("end", "ERROR: " + e + "\n", "err")
        for w in warnings:
            self.lint_box.insert("end", "warn:  " + w + "\n")
        for i in info:
            self.lint_box.insert("end", "info:  " + i + "\n")
        if not errors and not warnings:
            self.lint_box.insert("end", "All checks passed.\n")
        self.lint_box.config(state="disabled")

    def _generate(self):
        if self.worker and self.worker.is_alive():
            messagebox.showwarning("Busy", "Generation already running.")
            return
        # The TTS render and the script job both want the card. Chatterbox
        # and llama-server together are ~5.5 GB of weights, and the card
        # has 6. One of them has to wait.
        if self.script_worker and self.script_worker.is_alive():
            messagebox.showwarning(
                "GPU busy",
                "A script job is running and it owns the GPU.\n"
                "Wait for it to finish before rendering audio.")
            return
        self._save_script()
        ref = getattr(self, "ref_path", REF_FILE)
        if not os.path.exists(ref):
            messagebox.showerror("Missing reference", "Select a reference WAV first.")
            return
        text = self.text.get("1.0", "end-1c")
        self.gen_btn.config(state="disabled")
        self.eta_label.config(text="starting...")
        self.worker = threading.Thread(
            target=run_generation, args=(self.msg_queue, text, ref), daemon=True)
        self.worker.start()

    # ---- the script job ----
    def _start_sidecar(self):
        """Start the sidecar, then report whether it came up."""
        self.sidecar_btn.config(state="disabled")
        self.write_status.config(text="starting the sidecar...")
        self.update_idletasks()

        def worker():
            try:
                ok = start_sidecar()
                msg = (f"the sidecar is up at {API_ORIGIN}" if ok else
                       f"the sidecar did not come up -- see {SIDECAR_LOG}")
            except Exception as exc:
                msg = f"could not start the sidecar: {exc}"
            self.msg_queue.put(("sidecar", msg))

        threading.Thread(target=worker, daemon=True).start()

    def _write_script(self):
        if self.script_worker and self.script_worker.is_alive():
            messagebox.showwarning("Busy", "A script job is already running.")
            return
        # Same rule as _generate, from the other side: the render owns
        # the card too.
        if self.worker and self.worker.is_alive():
            messagebox.showwarning(
                "GPU busy",
                "An audio render is running and it owns the GPU.\n"
                "Wait for it to finish before writing a script.")
            return

        try:
            minutes = float(self.minutes_var.get())
        except ValueError:
            messagebox.showerror("Bad duration", "'minutes' must be a number.")
            return
        if minutes <= 0 or minutes > 240:
            messagebox.showerror("Bad duration",
                                 "'minutes' must be between 1 and 240.")
            return

        context = self.context_text.get("1.0", "end-1c").strip()
        theme = self.theme_var.get().strip()

        self.write_btn.config(state="disabled")
        self.write_progress["value"] = 0
        self.write_status.config(text="starting...")
        self.script_worker = threading.Thread(
            target=run_script_job,
            args=(self.msg_queue, theme, minutes, context),
            daemon=True)
        self.script_worker.start()

    # ---- queue ----
    def _poll_queue(self):
        try:
            while True:
                kind, *rest = self.msg_queue.get_nowait()
                if kind == "log":
                    self._log(rest[0])
                elif kind == "prog":
                    done, total = rest
                    self.progress["value"] = done / total * 100
                    self.eta_label.config(text=f"{done}/{total} chunks")
                    if done == total:
                        self.gen_btn.config(state="normal")
                        self.eta_label.config(text="complete")
                        self._refresh_output()
                elif kind == "script_prog":
                    done, total = rest
                    self.write_progress["value"] = done / total * 100
                    self.write_status.config(text=f"section {done}/{total}")
                elif kind == "script_stage":
                    self.write_status.config(text=rest[0])
                elif kind == "script_done":
                    path, chars, minutes = rest
                    self.write_progress["value"] = 100
                    self.write_status.config(
                        text=f"done — {chars} chars, {minutes:.1f} min")
                    self.write_btn.config(state="normal")
                    self._load_script(path)
                elif kind == "script_error":
                    self.write_status.config(text="failed")
                    self.write_btn.config(state="normal")
                    messagebox.showerror("Script job", rest[0])
                elif kind == "sidecar":
                    self.sidecar_btn.config(state="normal")
                    self.write_status.config(text=rest[0])
                    self._log(rest[0])
        except queue.Empty:
            pass
        self.after(100, self._poll_queue)

    def _refresh_output(self):
        dur = probe_duration(OUT_MP3)
        if dur:
            self._log(f"output.mp3: {dur:.1f}s ({dur/60:.1f} min)")

    def _log(self, msg):
        self.log_box.insert("end", msg + "\n")
        self.log_box.see("end")


if __name__ == "__main__":
    App().mainloop()