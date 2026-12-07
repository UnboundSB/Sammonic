# -*- coding: utf-8 -*-
"""
A CROSS-PROCESS lease on the GPU, and a preflight that says no when the card
is already busy.

WHY THIS FILE EXISTS
--------------------
The card is 6 GB. Everything Sammonic does on it is a large fraction of it:

    G (Llama-3.2-3B, Q4_K_M)   2.77 GB weights + ~0.47 GB KV at ctx 4096
    D (ModernBERT, bf16)        0.80 GB weights
    G training (QLoRA)          2.78 GB
    D training (bf16)           4.04 GB at seq 2048

Two of those at once does not fit. Not "is slow" -- does not fit. The card
has ~5.9 GB usable and the pairs above add to 6.8 GB, 7.3 GB and 8.8 GB.

The sidecar already had a lock for this, and it was the WRONG KIND. It was a
`threading.Lock`, which serializes jobs inside ONE sidecar process. It cannot
see:

    - a `llama-server` started from a terminal
    - `AI/training/train_qlora.py` run directly
    - `AI/chains/run_script.py` run directly
    - a second copy of the sidecar

Every one of those can be running while the sidecar believes it owns the card,
and the result is an OOM in the middle of somebody's work. This module is a
lease that works ACROSS processes, using an OS file lock -- which the kernel
releases automatically when the holder dies, so a crashed run cannot leave a
lock behind.

THE PREFLIGHT IS THE PART THAT MATTERS MOST
-------------------------------------------
A lock only stops two Sammonic jobs from colliding. It does NOT stop Sammonic
from taking a card the USER is using -- a game, a video editor, another
application. That is the more common complaint, and it is the reason this
module checks the card BEFORE taking the lease:

    preflight()  ->  if the card is in use by something that is not ours,
                     raise GpuBusy and say what is using it.

The threshold is deliberately low. The card has 6 GB; leaving 512 MB for
everything else is not a plan. If anything at all is resident, Sammonic says
so and asks for `--force-gpu` rather than quietly taking the memory.

HOW TO USE IT
-------------
    from AI.gpu_lock import GpuLease, GpuBusy, preflight

    lease = GpuLease("train", owner="train_qlora")
    try:
        lease.acquire()            # raises GpuBusy if the card is taken
        ...                        # do the GPU work
    finally:
        lease.release()

    # Or as a context manager:
    with GpuLease("generate", owner="run_script"):
        ...

CHECKING WITHOUT TAKING
-----------------------
    python AI/gpu_lock.py           # who holds it, what is on the card
    python AI/gpu_lock.py --wait    # block until it is free
"""

import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(os.environ.get("SAMMONIC_ROOT") or
            Path(__file__).resolve().parent.parent)

# The lease file. It lives in TEMP, not in the repo: it is runtime state, it
# must be visible to every process that might want the card (including ones
# run from a different working directory), and it must not be a thing that
# can be committed.
LOCK_PATH = Path(os.environ.get("SAMMONIC_GPU_LOCK") or
                 (Path(os.environ.get("TEMP") or
                       os.environ.get("TMP") or "/tmp") /
                  "sammonic-gpu.lock"))

# The metadata lives in a SEPARATE file from the lock.
#
# This is not tidiness. On Windows, `msvcrt.locking` takes an EXCLUSIVE
# byte-range lock, and an exclusive range lock blocks READS of that range
# from other processes. So if the holder's name were written into the same
# file it holds locked, then `read_holder()` -- the function whose entire
# job is to tell a blocked process WHO is holding the card -- would get a
# PermissionError and the blocked process would learn nothing.
#
# The lock file holds one byte and nothing else. The owner file holds the
# JSON and is never locked. A reader may catch it mid-write, so the parse
# is tolerant: a partial record beats an exception.
OWNER_PATH = Path(str(LOCK_PATH) + ".owner")

# How much of the card may already be in use before we refuse to start.
#
# 512 MB is LOW on purpose. The card has 6 GB and Sammonic's own jobs need
# 2.8-8.8 GB depending on which one. If something is already resident, the
# honest thing is to say so. The override is `--force-gpu`, which is a
# deliberate act by a person who knows the card is theirs to use.
MAX_FOREIGN_MB = 512

# ---------------------------------------------------------------- requirements
# What each operation actually needs on the card. These are MEASURED on the
# RTX 3050 Laptop (6 GB), not guessed, and they include the CUDA context
# (~0.5 GB) that every process pays.
#
# The point of per-operation numbers is that the check is "is there room for
# THIS", not "is the card empty". A 900 MB DaVinci Resolve context does not
# block a 1.5 GB inference job, and refusing it would be noise.
NEED_SERVERS_MB = 4500      # G (2.77) + KV at ctx 4096 (0.47) + D (0.80) + ctx
NEED_G_LORA_MB = 3000       # G QLoRA train: 2.78 GB measured
NEED_D_FULL_MB = 4400       # D bf16 full fine-tune: 4.04 GB measured at 2048
NEED_TORCH_D_MB = 1100      # D in-process scorer: 0.80 GB weights + overhead
NEED_INFERENCE_MB = 1600    # G bf16 with device_map=auto (mostly offloaded)

DEFAULT_NEED_MB = NEED_SERVERS_MB

# How long to wait for the lease before giving up. Zero by default: a second
# GPU request should fail immediately and say who holds the card, not hang.
DEFAULT_TIMEOUT = 0.0

# "THE LEASE IS ALREADY HELD BY MY PARENT."
# ==========================================
# A coordinator process (the sidecar) takes the lease and then spawns the
# worker that actually touches the GPU. The worker must NOT take the lease
# again: an OS file lock is held per open-file-description, so the child's
# attempt blocks against the parent's own lock, forever.
#
# The symptom is a job at 0% CPU with /proc/<pid>/wchan reading
# `locks_lock_inode_wait`, and nothing anywhere saying "lock".
#
# The coordinator sets SAMMONIC_GPU_LEASE_HELD=1 in the child's
# environment. The child then runs the preflight (so it still checks that
# there is room on the card) but does not take the file lock, does not
# write the owner metadata, and does not release anything on the way out.
#
# It is an environment variable rather than an inherited file descriptor
# because msvcrt's byte-range locks are PER-PROCESS on Windows: a child
# does not inherit them, so descriptor inheritance would work on Linux
# and deadlock on Windows.
INHERITED_LEASE = os.environ.get("SAMMONIC_GPU_LEASE_HELD") == "1"


class GpuBusy(RuntimeError):
    """Raised when the card is taken, or is in use by something else.

    The message is the important part. "GpuBusy" tells the caller nothing;
    "the GPU is held by train_qlora (pid 1234, since 14:02:11)" tells the
    person standing in front of the machine exactly what to do.
    """

    def __init__(self, message, holder=None, foreign=None):
        super().__init__(message)
        self.holder = holder
        self.foreign = foreign or []


# --------------------------------------------------------------------- nvidia
def _nvidia_smi(args):
    """Run nvidia-smi and return stdout, or None if it is not available."""
    import subprocess
    try:
        out = subprocess.run(
            ["nvidia-smi"] + list(args),
            capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return None
    return out.stdout


def gpu_total_mb():
    """(used, total) VRAM in MB, or None if nvidia-smi cannot say."""
    out = _nvidia_smi(["--query-gpu=memory.used,memory.total",
                       "--format=csv,noheader,nounits"])
    if not out:
        return None
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 2:
            try:
                return int(float(parts[0])), int(float(parts[1]))
            except ValueError:
                return None
    return None


def gpu_processes():
    """The processes resident on the card.

    Each entry is a dict: pid, name, mb. `mb` is None when the driver will
    not say -- which is the NORMAL case on Windows under WDDM, where per
    process VRAM accounting is not exposed. A None `mb` is not "zero"; it
    means "unknown, and possibly the whole card", so callers must not treat
    it as negligible.

    The list is best-effort by design. On WDDM it is usually EMPTY even
    when the card is clearly in use (a game shows up in the graphics
    processes, not the compute processes), which is exactly why
    `preflight()` also looks at the TOTAL.
    """
    out = _nvidia_smi(["--query-compute-apps=pid,process_name,used_memory",
                       "--format=csv,noheader,nounits"])
    procs = []
    if not out:
        return procs
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 2:
            continue
        pid, name = parts[0], parts[1]
        mb = None
        if len(parts) > 2:
            try:
                mb = int(float(parts[2]))
            except ValueError:
                mb = None
        try:
            pid = int(pid)
        except ValueError:
            pass
        procs.append({"pid": pid, "name": name, "mb": mb})
    return procs


def _own_pids():
    """The current process and its ancestors.

    A process Sammonic started (llama-server, a Trainer) shows up in
    nvidia-smi as a compute app. When checking whether the card is foreign
    to us, those are ours and must not count against us.
    """
    pids = set()
    try:
        import psutil
        me = psutil.Process()
        pids.add(me.pid)
        for parent in me.parents():
            pids.add(parent.pid)
        for child in me.children(recursive=True):
            pids.add(child.pid)
    except Exception:
        pids.add(os.getpid())
    return pids


def preflight(need_mb=DEFAULT_NEED_MB, force=False, note=None):
    """Check that there is ROOM on the card before taking the lease.

    Raises GpuBusy if there is not.

    THE TEST IS FREE MEMORY, NOT "HOW MUCH IS SOMEONE ELSE USING"
    --------------------------------------------------------------
    The obvious test -- "is another process using more than X MB?" -- is
    wrong, and it is wrong in both directions.

    It is wrong in the permissive direction because on Windows under WDDM
    the driver reports per-process VRAM as "N/A". A game holding 3 GB
    shows up as a process with an unknown usage, so a sum of known figures
    is 0, and "0 > threshold" is false, and the check passes right before
    the OOM.

    It is wrong in the annoying direction because an IDLE application can
    hold a large context permanently. DaVinci Resolve sitting open with
    nothing rendering holds ~800 MB, and refusing to work because of it
    teaches the person that the guard is noise, and they start passing
    --force-gpu every time. A guard that cries wolf is worse than none.

    `memory.used` from nvidia-smi is the AUTHORITATIVE number and it does
    not care about attribution: it is simply how much of the card is
    spoken for. So the question is not "who has it" but "is there enough
    left for what I am about to do".

        free = total - used
        if free < need_mb: refuse

    The process list is still collected, but only to make the ERROR
    MESSAGE good -- to name what the person has to close.

    `force` skips the check. It is the `--force-gpu` escape hatch, and it
    exists so that the person at the keyboard can say "yes, I know, use it".
    """
    if force:
        return {"forced": True, "used_mb": None, "free_mb": None,
                "need_mb": need_mb, "foreign": []}

    used_total = gpu_total_mb()
    procs = gpu_processes()
    own = _own_pids()

    foreign = [p for p in procs
               if isinstance(p.get("pid"), int) and p["pid"] not in own]

    if not used_total:
        # No nvidia-smi, or no card. Nothing to check, and nothing to
        # claim either -- the caller will fall back to CPU.
        return {"forced": False, "used_mb": None, "free_mb": None,
                "need_mb": need_mb, "foreign": foreign}

    resident, total = used_total
    free = max(0, total - resident)

    if free < need_mb:
        who = ", ".join(
            f"{p['name']} (pid {p['pid']}"
            + (f", {p['mb']} MB" if p.get("mb") is not None else ", usage unknown")
            + ")"
            for p in foreign) or "a process this driver will not name"
        pct = (f" ({100.0 * resident / total:.0f}% of {total} MB)"
               if total else "")
        raise GpuBusy(
            f"not enough room on the GPU: {free} MB free of {total} MB, "
            f"and this needs about {need_mb} MB.\n"
            f"{resident} MB is resident{pct}, held by {who}.\n"
            "Close it and try again, or re-run with --force-gpu if you know "
            "the card is yours to use.",
            holder=None, foreign=foreign)

    return {"forced": False, "used_mb": resident, "free_mb": free,
            "total_mb": total, "need_mb": need_mb, "foreign": foreign,
            "warning": foreign}


# ---------------------------------------------------------------------- lease
def _lock_handle(fd, exclusive=True):
    """Take an OS-level lock on the raw file descriptor.

    An OS lock is used rather than an atomic-create sentinel because the
    kernel releases it when the process dies. A sentinel file survives a
    crash and then blocks the GPU until someone deletes it by hand, which
    is the worst possible failure mode for a lock on a 6 GB card.

    *** THIS TAKES A RAW FD, NOT A PYTHON FILE OBJECT. ***
    ---------------------------------------------------
    That is not a style preference. It is the whole bug this function
    exists to prevent.

    `msvcrt.locking` locks a byte range starting at the CURRENT OS FILE
    POSITION -- the raw one on the descriptor, not the one Python's
    buffered IO layer tracks. And those two positions are DIFFERENT.

    Measured, on this machine:

        fh = open(path, 'a+b')
        fh.seek(0)          # python pos = 0
        fh.read(1)          # python pos = 1
        fh.seek(0)          # python pos = 0
        os.lseek(fh.fileno(), 0, SEEK_CUR)   # RAW OS pos = 10  <-- !

    The buffered layer had read the whole file into its buffer, so the
    raw pointer was left at EOF. `fh.seek(0)` moved the PYTHON position
    back to 0 and left the raw one at 10. The lock was therefore taken at
    byte 10.

    And because the lock file was opened in append mode and grew on every
    write, every process locked a DIFFERENT byte. The lock "worked" for
    the two-process test that ran first (both saw the same file size) and
    then silently stopped working once the file grew -- which is exactly
    what happened: a second process was ALLOWED to take the lease while
    the first held it.

    With a raw fd, `os.lseek(fd, 0, SEEK_SET)` moves the position that
    `msvcrt.locking` actually uses, so every process locks byte 0.
    """
    if os.name == "nt":
        import msvcrt
        # The file must have at least one byte for a byte-range lock.
        #
        # It is TRUNCATED to one byte first. An older version of this
        # file locked at the raw EOF offset, which meant the lock file
        # grew every time it was used and each process locked a
        # DIFFERENT byte -- so the lock quietly stopped working. See
        # the docstring. A one-byte file makes byte 0 the only
        # possible range, which removes the ambiguity entirely.
        if os.fstat(fd).st_size != 1:
            os.ftruncate(fd, 1)
            os.lseek(fd, 0, os.SEEK_SET)
            os.write(fd, b" ")
        # Move the RAW position to 0 -- this is the offset msvcrt uses.
        os.lseek(fd, 0, os.SEEK_SET)
        mode = msvcrt.LK_NBLCK if exclusive else msvcrt.LK_NBRLCK
        msvcrt.locking(fd, mode, 1)
    else:
        import fcntl
        fcntl.flock(fd, fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)


def _unlock_handle(fd):
    if os.name == "nt":
        import msvcrt
        # Unlock the SAME byte range the lock was taken on.
        os.lseek(fd, 0, os.SEEK_SET)
        try:
            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        except OSError:
            pass
    else:
        import fcntl
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        except OSError:
            pass


def read_holder():
    """Who holds the lease, if anyone. Never raises.

    Returns None, or a dict with kind, owner, pid, since, and a readable
    "what" string. The metadata is written by the holder and read here
    without taking the lock -- it may be mid-write, so a parse failure
    returns a partial record rather than an exception.
    """
    try:
        raw = OWNER_PATH.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    if not raw:
        return None
    try:
        data = json.loads(raw)
    except (ValueError, TypeError):
        return {"kind": "unknown", "owner": "unknown",
                "pid": None, "since": None,
                "what": "another Sammonic process (owner file unreadable)"}
    if not isinstance(data, dict):
        return None
    data.setdefault("kind", "lease")
    data.setdefault("owner", "unknown")
    data.setdefault("pid", None)
    data.setdefault("since", None)
    data["what"] = (f"{data.get('owner')} (pid {data.get('pid')}"
                    + (f", since {data.get('since')}" if data.get("since") else "")
                    + ")")
    return data


class GpuLease:
    """A cross-process lease on the GPU.

    Use it as a context manager:

        with GpuLease("train", owner="train_qlora"):
            ...  # GPU work

    or manually with try/finally. `release()` is idempotent.

    The lease is separate from the preflight on purpose. The preflight asks
    "is the card free?" and the lease asks "has anybody else taken it?".
    Doing both means the answer to "why did my run fail?" is always either
    a clear "someone else has the card" or a clear "the card was in use",
    and never a silent OOM twenty minutes into a training run.
    """

    def __init__(self, kind, owner=None, path=None, timeout=DEFAULT_TIMEOUT,
                 force=False, need_mb=DEFAULT_NEED_MB, poll=0.5):
        self.kind = kind
        self.owner = owner or kind
        self.path = Path(path) if path else LOCK_PATH
        self.timeout = timeout
        self.force = force
        # How much room this operation needs. See NEED_* above.
        self.need_mb = need_mb
        self.poll = poll
        self._fd = None
        self._held = False
        self._started = None
        # True when this lease was inherited from a parent that already
        # holds the lock. See INHERITED_LEASE.
        self._inherited = False

    # -- state ---------------------------------------------------------
    @property
    def held(self):
        return self._held

    def status(self):
        return {
            "held": self._held,
            "kind": self.kind,
            "owner": self.owner,
            "pid": os.getpid() if self._held else None,
            "since": self._started,
            "holder": read_holder(),
        }

    # -- acquire -------------------------------------------------------
    def acquire(self, timeout=None):
        """Take the lease. Raises GpuBusy if it cannot."""
        if self._held:
            return self

        timeout = self.timeout if timeout is None else timeout
        deadline = time.time() + timeout

        # Preflight FIRST. It is better to fail immediately on "there is no
        # room" than to take the lease and then find out the hard way.
        preflight(need_mb=self.need_mb, force=self.force)

        # THE PARENT ALREADY HOLDS THE LOCK
        # ----------------------------------
        # A coordinator (the sidecar) takes the lease and then spawns the
        # process that actually touches the GPU. If the child took the
        # lease again it would block FOREVER, because an OS file lock is
        # held per open-file-description and the parent's description is
        # a different one from the child's.
        #
        # The symptom is a job that sits at 0% CPU forever, with
        # /proc/<pid>/wchan reading `locks_lock_inode_wait`. It looks
        # exactly like a hang, and nothing in the logs says "lock".
        #
        # So the parent tells the child, through the environment, that
        # the lease is already held. The child then:
        #
        #   - still runs the preflight (so it still checks that there is
        #     room on the card)
        #   - does NOT take the file lock (the parent has it)
        #   - does NOT write the owner metadata (the parent owns it)
        #   - does NOT release anything on the way out
        #
        # The child is a WORKER, not a second coordinator. It is the
        # parent's job to serialize.
        if INHERITED_LEASE:
            self._held = True
            self._inherited = True
            self._started = time.strftime("%Y-%m-%d %H:%M:%S")
            return self

        self.path.parent.mkdir(parents=True, exist_ok=True)
        # A RAW file descriptor, opened O_RDWR|O_CREAT. Not a Python file
        # object -- see _lock_handle for why that distinction is the whole
        # ballgame on Windows.
        fd = os.open(str(self.path), os.O_RDWR | os.O_CREAT, 0o644)
        try:
            while True:
                try:
                    _lock_handle(fd, exclusive=True)
                    break
                except OSError:
                    if time.time() >= deadline:
                        holder = read_holder()
                        who = holder["what"] if holder else "another process"
                        raise GpuBusy(
                            f"the GPU lease is held by {who}.\n"
                            "Wait for it to finish, or raise the timeout if "
                            "you expected it to be short.",
                            holder=holder)
                    time.sleep(self.poll)
        except Exception:
            os.close(fd)
            raise

        self._fd = fd
        self._held = True
        self._started = time.strftime("%Y-%m-%d %H:%M:%S")
        self._write_metadata()
        return self

    def _write_metadata(self):
        payload = {
            "kind": self.kind,
            "owner": self.owner,
            "pid": os.getpid(),
            "since": self._started,
            "started_unix": time.time(),
        }
        try:
            # The OWNER file, not the lock file. The lock file's byte range
            # is locked exclusively and cannot be read by anyone else, so
            # a blocked process would not be able to learn who holds it.
            tmp = OWNER_PATH.with_suffix(OWNER_PATH.suffix + ".tmp")
            tmp.write_text(json.dumps(payload, ensure_ascii=False),
                           encoding="utf-8")
            # Replace atomically so a reader never sees a half-written file.
            os.replace(str(tmp), str(OWNER_PATH))
        except OSError:
            # The lease is still held -- only the human-readable part failed.
            pass

    # -- release -------------------------------------------------------
    def release(self):
        if not self._held:
            return
        # An inherited lease has no file descriptor and does not own the
        # metadata. Releasing it would be a lie: the PARENT still holds
        # the lock, and the parent releases it when the job ends.
        if self._inherited:
            self._held = False
            return
        try:
            # Clear the owner file so a reader does not see a stale owner
            # after the lock has gone.
            try:
                OWNER_PATH.unlink()
            except OSError:
                pass
            _unlock_handle(self._fd)
        finally:
            try:
                os.close(self._fd)
            except OSError:
                pass
            self._fd = None
            self._held = False
            self._started = None

    # -- context manager -----------------------------------------------
    def __enter__(self):
        return self.acquire()

    def __exit__(self, *exc):
        self.release()
        return False


# ----------------------------------------------------------------------- cli
def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    wait = "--wait" in argv
    force = "--force-gpu" in argv
    timeout = 300.0 if wait else 0.0

    total = gpu_total_mb()
    procs = gpu_processes()
    holder = read_holder()

    print("== GPU ==")
    if total:
        used, cap = total
        print(f"card          : {used} / {cap} MB used "
              f"({100.0 * used / cap:.0f}%), {cap - used} MB free")
    else:
        print("card          : nvidia-smi did not report (no GPU?)")
    if procs:
        print("resident      :")
        for p in procs:
            mb = f"{p['mb']} MB" if p.get("mb") is not None else "usage unknown"
            print(f"  pid {p['pid']:<8} {p['name']:<28} {mb}")
    else:
        print("resident      : none attributable "
              "(normal on Windows -- the driver will not name graphics apps)")
    print()
    print("== lease ==")
    print(f"holder        : {holder['what'] if holder else 'free'}")
    print(f"lease file    : {LOCK_PATH}")

    if wait:
        print()
        print("waiting for the lease...")
        try:
            with GpuLease("wait", owner="cli", timeout=timeout,
                          force=force):
                print("acquired.")
            return 0
        except GpuBusy as exc:
            print(f"not acquired: {exc}")
            return 1

    # A dry check: would the preflight let us start right now?
    # The requirement shown is the largest one (the two servers), because
    # that is the tightest fit.
    try:
        info = preflight(force=force)
        if info.get("forced"):
            print("preflight     : SKIPPED (--force-gpu)")
        else:
            free = info.get("free_mb")
            need = info.get("need_mb")
            print(f"preflight     : OK ({free} MB free, "
                  f"the servers need about {need} MB)")
            foreign = info.get("warning") or []
            if foreign:
                print(f"                note: {len(foreign)} other process(es) "
                      "are on the card -- see above")
        return 0
    except GpuBusy as exc:
        print()
        print(f"preflight     : BUSY -- {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
