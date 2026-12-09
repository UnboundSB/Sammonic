# -*- coding: utf-8 -*-
"""Self-test for the sidecar. Run while the server is up:

    python AI/sidecar_server.py &          # in one shell
    python AI/selftest_sidecar.py          # in another

Exercises every route, including the failure paths that matter: bad JSON,
unknown job, GPU contention, and a job that must not start.
Not a unit-test substitute: it checks the wiring end to end over real HTTP.

THE /script HAPPY PATH
======================
The live /script run is OPT-IN, because it needs the models and it takes
minutes on a CPU:

    SAMMONIC_TEST_SCRIPT=1 python AI/selftest_sidecar.py

It is opt-in rather than skipped because of a specific bug this suite
missed. The /script route used to be tested ONLY on its error path -- the
400 for a negative duration. The happy path had never been driven. And
the happy path DEADLOCKED: the sidecar took the GPU lease and then
spawned the worker, and the worker took the lease AGAIN, blocking forever
against its own parent's lock.

The symptom was a job that sat at 0% CPU with /proc/<pid>/wchan reading
`locks_lock_inode_wait`, and nothing anywhere saying "lock". It reads
like a hang in the pipeline, and the pipeline is the last place anybody
looks.

A route that has only ever been tested on its error path is not tested.
"""

import json
import os
import sys
import urllib.error
import urllib.request

BASE = f"http://{os.environ.get('SAMMONIC_HOST','127.0.0.1')}:" \
       f"{os.environ.get('SAMMONIC_PORT','8765')}"

# The live /script run. Off by default: it needs the models, and it takes
# minutes on a CPU.
LIVE_SCRIPT = os.environ.get("SAMMONIC_TEST_SCRIPT") == "1"
SCRIPT_MINUTES = float(os.environ.get("SAMMONIC_TEST_SCRIPT_MINUTES", "1"))
# How long to wait for the job to reach a terminal state.
#
# The deadline is not arbitrary: the deadlock produced a job that NEVER
# reached a terminal state, so a generous deadline still catches it (it
# just catches it later). The assertion is that the job TERMINATES -- an
# error is a failure, and so is still running when the deadline passes.
SCRIPT_DEADLINE_S = float(os.environ.get("SAMMONIC_TEST_SCRIPT_TIMEOUT", "900"))

GOOD = ("This is the first paragraph of a completely ordinary script, written "
        "long enough to satisfy the linter and to describe a calm induction. "
        "[sigh] Let the words settle.\n\n"
        "Here is the second paragraph, also long enough to pass, carrying the "
        "same feeling of slow deliberate descent into a comfortable focus that "
        "deepens with every measured breath. [chuckle] And a little more text.")

failed = []


def call(method, path, body=None, expect=200):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(BASE + path, data=data, method=method,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            status, payload = r.status, json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        status = e.code
        payload = json.loads(e.read().decode() or b"{}")
    ok = status == expect
    print(f"{'ok ' if ok else 'FAIL'} {method} {path} -> {status}"
          + ("" if ok else f" (want {expect})"))
    if not ok:
        failed.append(f"{method} {path} returned {status}, want {expect}")
    return status, payload


def check(label, cond, detail=None):
    """Check a condition. `detail` is printed when it FAILS, because a
    bare "FAIL the script job reached a terminal state" tells you
    nothing about WHY -- and the whole point of these checks is that
    they are read by a person deciding what to fix."""
    ok = bool(cond)
    line = f"{'ok ' if ok else 'FAIL'} {label}"
    if not ok and detail:
        line += f"  [{detail}]"
    print(line)
    if not ok:
        failed.append(label)


print(f"== sidecar self-test against {BASE} ==\n")

st, body = call("GET", "/health")
check("health reports status ok", body.get("status") == "ok")

st, body = call("GET", "/jobs")
check("jobs returns a list", isinstance(body.get("jobs"), list))

# --- lint: accept, warn, and reject ---------------------------------
st, body = call("POST", "/lint", {"text": GOOD})
check("clean script lints ok", body["ok"] is True)
check("clean script has stats", any(i.startswith("paragraphs:") for i in body["info"]))

st, body = call("POST", "/lint", {"text": "too short. [bogus tag] <xml> emoji \U0001F600"})
check("broken script fails lint", body["ok"] is False)
check("broken script lists illegal tag", any("illegal tags" in e for e in body["errors"]))
check("broken script lists emoji", any("emoji" in e for e in body["errors"]))

call("POST", "/lint", {"text": 42}, expect=400)
call("POST", "/lint", expect=400)

# --- transport-level failures ---------------------------------------
req = urllib.request.Request(BASE + "/lint", data=b"{not json",
                             method="POST", headers={"Content-Type": "application/json"})
try:
    urllib.request.urlopen(req, timeout=10)
    check("malformed JSON rejected", False)
except urllib.error.HTTPError as e:
    check("malformed JSON rejected", e.code == 400)

call("GET", "/status/does_not_exist", expect=404)
call("POST", "/no_such_route", {}, expect=404)
call("PUT", "/lint", {}, expect=405)

# --- dataset build (CPU job, safe to actually run) ------------------
# 202 Accepted: the job starts in the background, that is the contract.
st, body = call("POST", "/dataset/build", {}, expect=202)
job_id = body.get("job")
check("dataset build returned a job id", bool(job_id))

st, body = call("GET", f"/status/{job_id}")
check("job state present", body["state"] in ("queued", "running", "done", "error"))

import time                                  # noqa: E402
deadline = time.time() + 60
while time.time() < deadline:
    with urllib.request.urlopen(BASE + f"/status/{job_id}", timeout=15) as r:
        body = json.loads(r.read().decode())
    if body["state"] in ("done", "error", "cancelled"):
        break
    time.sleep(1.0)

if body["state"] == "done":
    check("dataset build produced a result payload", bool(body.get("result")))
    check("dataset build produced a progress payload", bool(body.get("progress")))
    print("    result:", json.dumps(body.get("result")))
elif body["state"] == "error":
    # The script currently lints clean on the single seed script; an error
    # here would be a real problem worth reporting verbatim.
    print("    job error:", body.get("error"))
    print("    log tail:\n", "\n".join(body.get("log_tail", [])[-12:]))
    check("dataset build succeeded", False)
else:
    check("dataset build completed", False)

# --- unknown job -----------------------------------------------------
call("POST", "/job/nope/cancel", {}, expect=404)
st, body = call("GET", "/jobs")
check("jobs lists the finished job", any(j["id"] == job_id for j in body["jobs"]))

# --- generate without the script must fail fast, not start a job ----
call("POST", "/generate", {"script": "definitely_not_here.txt"}, expect=400)
call("POST", "/generate", {"script": "script.txt", "reference": "definitely_not_here.wav"}, expect=400)

# --- /script: the validation path is ALWAYS checked --------------------
# A negative duration must be refused BEFORE any GPU work starts, so
# this is safe to run anywhere -- no models, no lease, no minutes.
call("POST", "/script", {"theme": "a lighthouse", "minutes": -5}, expect=400)
call("POST", "/script", {"theme": "a lighthouse", "minutes": "not a number"}, expect=400)
call("POST", "/script", {"theme": "a lighthouse", "minutes": 9999}, expect=400)
call("POST", "/script", {"theme": "a lighthouse", "context": 12345}, expect=400)
call("POST", "/script", {"theme": "a lighthouse", "context": "x" * 30000}, expect=400)

# --- /script/read: the editor's way in ---------------------------------
# The editor's document lives in the sidecar's piece table, so "open this
# script" has to come through here. The path is confined to the project
# root -- this route must not be a general file browser.
st, body = call("POST", "/script/read", {"path": "script.txt"})
check("script/read reads a script", st == 200 and isinstance(body.get("text"), str),
      f"status={st}")
check("script/read reports the byte length",
      isinstance(body.get("bytes"), int) and body.get("bytes") == len(body.get("text", "").encode("utf-8")))
call("POST", "/script/read", {"path": "definitely_not_here.txt"}, expect=400)
call("POST", "/script/read", {"path": "../../etc/hosts"}, expect=400)

# --- /script: the HAPPY path, opt-in ----------------------------------
# This is the test that would have caught the GPU-lease deadlock. It is
# opt-in because it needs the models and takes minutes on a CPU, but it
# is HERE, and it is a real test rather than a TODO: the job must reach
# a TERMINAL state.
if LIVE_SCRIPT:
    print(f"\n-- live /script ({SCRIPT_MINUTES} minute(s)) --")
    st, body = call("POST", "/script",
                    {"theme": "a lighthouse at dusk, with a slow sea",
                     "minutes": SCRIPT_MINUTES,
                     # The intake phase's input. It goes through the brief
                     # and comes back as an outline.
                     "context": "A stone lighthouse above a cold green sea. "
                                "The smell of salt on wet stone. No counting. "
                                "Slow and wide open."},
                    expect=202)
    script_job = body.get("job")
    check("script returned a job id", bool(script_job))

    if script_job:
        sbody = {}
        deadline = time.time() + SCRIPT_DEADLINE_S
        while time.time() < deadline:
            with urllib.request.urlopen(BASE + f"/status/{script_job}",
                                        timeout=15) as r:
                sbody = json.loads(r.read().decode())
            if sbody["state"] in ("done", "error", "cancelled"):
                break
            time.sleep(2.0)

        # THE ASSERTION THAT MATTERS
        # --------------------------
        # The job must TERMINATE. The deadlock produced a job that stayed
        # "running" forever at 0% CPU, so "still running at the deadline"
        # is the signature of the bug coming back.
        check("the script job reached a terminal state (no deadlock)",
              sbody.get("state") in ("done", "error", "cancelled"),
              f"state={sbody.get('state')} elapsed={sbody.get('elapsed_s')}")

        if sbody.get("state") == "done":
            check("script job produced a result payload", bool(sbody.get("result")))
            result = sbody.get("result") or {}
            brief = result.get("brief") or {}
            outline = result.get("outline") or []
            check("the result carries the brief", bool(brief))
            check("the brief carries the prohibition",
                  "counting" in (brief.get("avoid") or []),
                  f"got {brief.get('avoid')}")
            check("the result carries the outline", len(outline) >= 3,
                  f"got {len(outline)} entries")
            check("every outline entry has a brief",
                  all(o.get("brief") for o in outline))
            print("    result:", json.dumps(sbody.get("result"))[:300])
        else:
            print("    script job error:", sbody.get("error"))
            print("    log tail:\n", "\n".join(sbody.get("log_tail", [])[-15:]))
            check("script job succeeded", False)

        # And the lease must be free afterwards, or every later job is
        # answered 409 forever.
        st, jb = call("GET", "/jobs")
        check("GPU released after the script job", not jb.get("gpu_busy_with"))
else:
    print("skip  the live /script run "
          "(set SAMMONIC_TEST_SCRIPT=1 to include it)")

# --- train: job lifecycle, including a job that must refuse -------------
# The trainer exists now, so /train returns 202 and the child runs until it
# hits something real (missing peft, or the dataset gate) and exits non-zero.
# Verifying that path end to end matters more than expecting a 500: a trainer
# that fails loudly must produce a failed *job*, never a crashed server.
st, body = call("POST", "/train", {"config": "AI/training/config.yaml"}, expect=202)
train_job = body.get("job")
check("train returned a job id", bool(train_job))

tbody = {}
if train_job:
    deadline = time.time() + 120
    while time.time() < deadline:
        with urllib.request.urlopen(BASE + f"/status/{train_job}", timeout=15) as r:
            tbody = json.loads(r.read().decode())
        if tbody["state"] in ("done", "error", "cancelled"):
            break
        time.sleep(1.0)

    if tbody["state"] == "error":
        check("failed train job reports a non-zero return code",
              tbody.get("returncode") not in (0, None))
        refusal = next((l for l in tbody.get("log_tail", [])
                        if "TRAINING REFUSED" in l), None)
        check("failed train job explains itself on stderr",
              refusal is not None or "missing training dependency" in
              "\n".join(tbody.get("log_tail", [])))
        print("    train job ended rc=%s | %s" % (tbody.get("returncode"),
                                                  (refusal or "(no refusal line)")[:120]))
    elif tbody["state"] == "done":
        check("train job completed (deps installed, gate cleared)", True)
        print("    train job completed with result:", tbody.get("result"))
    else:
        check("train job reached a terminal state", False)

    # The GPU lock must be released when a job dies, or every later job is
    # answered 409 forever.
    st, jb = call("GET", "/jobs")
    check("GPU released after the job ended", not jb.get("gpu_busy_with"))

# --- editing core (ctypes -> piece table) ---------------------------
st, body = call("POST", "/edit/open", {"text": "hello world"})
check("edit session opened", bool(body.get("session")))
check("session reports byte length", body.get("length") == 11)
sid = body.get("session")

st, body = call("POST", "/edit/insert", {"session": sid, "pos": 5, "text": " THERE"})
check("insert returns new length", body.get("length") == 17)
check("insert keeps the invariant", body.get("consistent") is True)

st, body = call("POST", "/edit/text", {"session": sid})
check("text reflects the insert", body.get("text") == "hello THERE world")

st, body = call("POST", "/edit/undo", {"session": sid})
check("undo reports undone", body.get("undone") is True)
check("undo restores the text", body.get("text") == "hello world")

st, body = call("POST", "/edit/redo", {"session": sid})
check("redo reports redone", body.get("redone") is True)
check("redo reapplies the edit", body.get("text") == "hello THERE world")

call("POST", "/edit/erase", {"session": sid, "start": 5, "end": 5}, expect=400)
call("POST", "/edit/insert", {"session": sid, "pos": 0, "text": ""}, expect=400)
call("POST", "/edit/insert", {"session": "ed_does_not_exist", "pos": 0, "text": "x"}, expect=404)
call("POST", "/edit/text", {"session": sid}, expect=200)

st, body = call("POST", "/edit/open", {"text": "caf\u00e9 \u20ac \u00e9\u00e8\u00ea"})
check("utf-8 session opens", bool(body.get("session")))
u = body["session"]
st, body = call("POST", "/edit/text", {"session": u})
check("utf-8 round trips losslessly", body.get("text") == "caf\u00e9 \u20ac \u00e9\u00e8\u00ea")

print("\n== summary ==")
if failed:
    print(f"{len(failed)} FAILURE(S):")
    for f in failed:
        print("  -", f)
    sys.exit(1)
print("all checks passed")