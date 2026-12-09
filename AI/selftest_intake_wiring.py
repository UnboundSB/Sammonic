"""Light integration test for the intake phase's sidecar wiring.

Starts the sidecar as a child, exercises the new routes, and stops it.
Deliberately does NOT start llama-server: this machine has ~3 GB of free
RAM and a CPU inference run would be a half-gigabyte model plus a long
wait for no new information.
"""

import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ORIGIN = "http://127.0.0.1:8766"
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


def call(path, payload=None, timeout=10.0, origin=ORIGIN):
    url = origin + path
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
            return resp.status, (json.loads(raw) if raw.strip() else {})
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", "replace")
        try:
            return exc.code, json.loads(raw)
        except ValueError:
            return exc.code, {"error": raw.strip()}


def main():
    env = dict(os.environ)
    env["SAMMONIC_PORT"] = "8766"
    env["SAMMONIC_HOST"] = "127.0.0.1"

    proc = subprocess.Popen(
        [sys.executable, os.path.join(ROOT, "AI", "sidecar_server.py")],
        cwd=ROOT, env=env,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    try:
        up = False
        for _ in range(40):
            try:
                status, _ = call("/health", timeout=2.0)
                if status == 200:
                    up = True
                    break
            except Exception:
                pass
            time.sleep(0.5)
        check(up, "the sidecar came up")
        if not up:
            print(proc.stdout.read() if proc.stdout else "")
            return 1

        # ---- /script/read -------------------------------------------
        status, body = call("/script/read", {"path": "script.txt"})
        check(status == 200, "/script/read reads a script", f"HTTP {status}")
        check(isinstance(body.get("text"), str),
              "/script/read returns the text")
        check(body.get("bytes") == len(body.get("text", "").encode("utf-8")),
              "/script/read reports the byte length")

        status, body = call("/script/read", {"path": "nope-does-not-exist.txt"})
        check(status == 400, "/script/read rejects a missing file", f"HTTP {status}")

        status, body = call("/script/read", {"path": "../../etc/hosts"})
        check(status == 400,
              "/script/read refuses to escape the project root", f"HTTP {status}")

        # ---- /script validation -------------------------------------
        status, body = call("/script", {"minutes": "banana"})
        check(status == 400, "/script rejects a non-numeric duration", f"HTTP {status}")

        status, body = call("/script", {"minutes": 0})
        check(status == 400, "/script rejects a zero duration", f"HTTP {status}")

        status, body = call("/script", {"minutes": 9999})
        check(status == 400, "/script rejects an absurd duration", f"HTTP {status}")

        status, body = call("/script", {"context": 12345})
        check(status == 400, "/script rejects a non-string context", f"HTTP {status}")

        status, body = call("/script", {"context": "x" * 30000})
        check(status == 400, "/script rejects an over-long context", f"HTTP {status}")

        # ---- the route's own logic -----------------------------------
        # The route is exercised without spawning the model by calling it
        # directly and catching the spawn, which proves the argv and the
        # context file are built correctly.
        sys.path.insert(0, ROOT)
        os.environ["SAMMONIC_PORT"] = "8766"
        import importlib
        sidecar = importlib.import_module("AI.sidecar_server")

        built = {}
        original = sidecar._start_job

        class _FakeJob:
            id = "script_test"

        def fake_start_job(kind, argv, cwd, meta, needs_gpu):
            built.update(kind=kind, argv=argv, meta=meta, needs_gpu=needs_gpu)
            return _FakeJob()

        sidecar._start_job = fake_start_job
        try:
            sidecar.route_script({
                "theme": "a harbour",
                "minutes": 7,
                "context": "A quiet harbour at dawn. No counting.",
            })
        finally:
            sidecar._start_job = original

        check(built.get("kind") == "script", "the job kind is 'script'")
        check(built.get("needs_gpu") is True,
              "the script job takes the GPU lease")
        argv = built.get("argv", [])
        check("--context-file" in argv,
              "the context goes into a file, not onto the command line")
        if "--context-file" in argv:
            path = argv[argv.index("--context-file") + 1]
            with open(path, encoding="utf-8") as f:
                written = f.read()
            check(written == "A quiet harbour at dawn. No counting.",
                  "the context file holds exactly the context",
                  repr(written))
            # The child deletes it once it has read it; make sure it is
            # not left in the working tree.
            check(os.path.dirname(path).endswith(os.path.join("AI", "logs")),
                  "the context file lives in the git-ignored log directory",
                  path)
            os.remove(path)
        check("--minutes" in argv and argv[argv.index("--minutes") + 1] == "7.0",
              "the duration is passed through")

        # ---- the intake itself, offline ------------------------------
        from AI.chains.intake import build_brief
        brief = build_brief(context="A quiet harbour at dawn. No counting.",
                            minutes=7.0, theme="")
        check(brief.avoid == ["counting"],
              "the prohibition was read", f"got {brief.avoid}")
        outline = brief.to_outline()
        check(len(outline) == 7, "the outline has seven entries",
              f"got {len(outline)}")
        check(all(o["brief"] for o in outline),
              "every outline entry has a brief")

    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()

    print(f"\n{PASSED} passed, {len(FAILED)} failed")
    for f in FAILED:
        print("  FAILED:", f)
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
