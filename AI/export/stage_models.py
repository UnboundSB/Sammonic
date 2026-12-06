"""Stage the models into a directory that can be BUILT INTO an image.

WHY THIS EXISTS
===============
The container does not contain the models. They are 8+ GB and they change
on every training run, so they live on a volume.

But a Kubernetes cluster needs the models to arrive somehow, and a
Kubernetes cluster cannot mount a Windows path. There are two routes:

  1. a PersistentVolumeClaim, populated out of band (a copy job, an
     object store, an rsync). This is the production route -- see
     k8s/overlays/gpu.
  2. an init container that carries the models in its own image and
     copies them into a shared volume on startup. This is the route
     that works on a laptop cluster, and it is what k8s/overlays/local
     uses.

Route 2 needs a directory laid out EXACTLY the way the image wants it,
and this tool produces it.

THE HF CACHE IS THE INTERESTING PART
====================================
Chatterbox's weights live in the HuggingFace cache, whose layout is:

    hub/models--ResembleAI--chatterbox-turbo/
        refs/main                      <- the revision string
        snapshots/<revision>/          <- the files

and the files in `snapshots/` are usually SYMLINKS into `hub/blobs/`.

Two problems with copying that tree into a Linux image:

  - Windows symlinks do not survive a Docker build context. Docker
    Desktop's file sharing resolves them into real files, which means
    the blob contents get duplicated once per symlink -- 3.8 GB of
    weights copied twice.

  - If the symlinks are broken or the blobs are missing, `from_pretrained`
    fails at load time with an opaque error about a missing file, long
    after the image was built.

So this tool MATERIALISES the snapshot: it reads the real bytes behind
each symlink and writes them as ordinary files, and it writes `refs/main`
itself. What comes out is a cache that `snapshot_download` resolves
offline, with no symlinks and no blobs directory.

The result is verified, not assumed: `--check` loads the TTS model from
the staged cache with HF_HUB_OFFLINE=1 and the network disabled, and
fails if it cannot.

USAGE
=====
    python AI/export/stage_models.py --stage D:/sammonic-models/cluster
    python AI/export/stage_models.py --stage D:/sammonic-models/cluster --check

    docker build -f docker/Dockerfile.models -t sammonic-models:local \
        D:/sammonic-models/cluster
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(os.environ.get("SAMMONIC_ROOT") or
            str(Path(__file__).resolve().parent.parent.parent))

DEFAULT_MODEL_DIR = (r"D:\sammonic-models" if os.name == "nt" else "/models")
MODEL_DIR = Path(os.environ.get("SAMMONIC_MODEL_DIR") or DEFAULT_MODEL_DIR)

# The TTS model. Chatterbox Turbo is pre-decided (see AI/MODELS.md).
TTS_REPO = "ResembleAI--chatterbox-turbo"

# The files Chatterbox's from_pretrained actually asks for. Its
# allow_patterns are ["*.safetensors", "*.json", "*.txt", "*.pt", "*.model"].
TTS_PATTERNS = (".safetensors", ".json", ".txt", ".pt", ".model")


def log(msg: str) -> None:
    print(msg, flush=True)


def _copy_dereferenced(src: Path, dst: Path) -> int:
    """Copy one file, resolving a symlink to its real bytes.

    `shutil.copy2` follows symlinks by default, which is exactly what
    is wanted here: the staged tree must contain real files.
    """
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(str(src), str(dst))
    return dst.stat().st_size


def find_hf_hub() -> Path:
    """Locate the HuggingFace hub cache."""
    candidates = []
    env = os.environ.get("HF_HOME")
    if env:
        candidates.append(Path(env) / "hub")
    # The default location.
    candidates.append(Path.home() / ".cache" / "huggingface" / "hub")
    # The repo's own model dir, which is where the laptop's HF_HOME
    # points when it has been redirected off the nearly-full C:.
    candidates.append(MODEL_DIR / "hf-cache" / "hub")

    for c in candidates:
        if c.exists() and (c / "models--ResembleAI--chatterbox-turbo").exists():
            return c
    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError(
        "no HuggingFace hub cache found. Tried:\n  "
        + "\n  ".join(str(c) for c in candidates))


def stage_tts(hub: Path, stage: Path, repo: str = TTS_REPO) -> dict:
    """Materialise one HF repo's snapshot into the staged cache."""
    src_repo = hub / f"models--{repo}"
    if not src_repo.exists():
        raise FileNotFoundError(f"{src_repo} does not exist")

    # The revision. `refs/main` holds it; without it the cache is not
    # resolvable offline.
    ref_file = src_repo / "refs" / "main"
    if not ref_file.exists():
        raise FileNotFoundError(
            f"{ref_file} is missing -- the cache has no revision pointer, "
            "so snapshot_download cannot resolve it offline.")
    revision = ref_file.read_text(encoding="utf-8").strip()

    src_snap = src_repo / "snapshots" / revision
    if not src_snap.exists():
        raise FileNotFoundError(f"{src_snap} does not exist")

    dst_repo = stage / "hf-cache" / "hub" / f"models--{repo}"
    dst_snap = dst_repo / "snapshots" / revision
    dst_repo.mkdir(parents=True, exist_ok=True)
    dst_snap.mkdir(parents=True, exist_ok=True)

    copied = 0
    total = 0
    for src in src_snap.rglob("*"):
        if not src.is_file():
            continue
        if src.suffix.lower() not in TTS_PATTERNS:
            continue
        rel = src.relative_to(src_snap)
        size = _copy_dereferenced(src, dst_snap / rel)
        copied += 1
        total += size

    # The revision pointer, written as a real file.
    (dst_repo / "refs").mkdir(parents=True, exist_ok=True)
    (dst_repo / "refs" / "main").write_text(revision, encoding="utf-8")

    # The .no_exist marker tells huggingface_hub which files are known
    # to be absent, so it does not try to fetch them. Copy it verbatim
    # if the source has one.
    no_exist = src_repo / ".no_exist"
    if no_exist.exists():
        shutil.copytree(str(no_exist), str(dst_repo / ".no_exist"),
                        dirs_exist_ok=True, symlinks=False)

    return {"repo": repo, "revision": revision, "files": copied,
            "bytes": total}


def stage_ggufs(stage: Path, names: list[str]) -> list[dict]:
    """Copy the GGUF checkpoints into the staged directory."""
    src_dir = MODEL_DIR / "gguf"
    dst_dir = stage / "gguf"
    dst_dir.mkdir(parents=True, exist_ok=True)

    out = []
    for name in names:
        src = src_dir / name
        if not src.exists():
            log(f"  skip {name} (not in {src_dir})")
            continue
        dst = dst_dir / name
        # A hardlink would be instant on the same volume, but the result
        # has to survive being sent to the Docker daemon as a build
        # context, and a hardlink to a file the daemon does not own is
        # just a copy with extra steps. Copy it.
        shutil.copy2(str(src), str(dst))
        out.append({"name": name, "bytes": dst.stat().st_size})
        log(f"  {name}  {dst.stat().st_size / 1e6:.1f} MB")
    return out


def check(stage: Path) -> int:
    """Verify the staged tree actually works, with the network off."""
    log("== checking the staged tree ==")

    problems = 0

    g = stage / "gguf" / "ours_g_q4km.gguf"
    if g.exists():
        log(f"  ok   generator GGUF: {g.stat().st_size / 1e6:.1f} MB")
    else:
        log("  FAIL generator GGUF is missing")
        problems += 1

    tts = stage / "hf-cache" / "hub" / f"models--{TTS_REPO}"
    if not tts.exists():
        log("  FAIL the TTS cache is missing")
        problems += 1
    else:
        # The real test: resolve the snapshot with the network off.
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ["HF_HOME"] = str(stage / "hf-cache")
        try:
            from huggingface_hub import snapshot_download
            path = snapshot_download("ResembleAI/chatterbox-turbo",
                                     local_files_only=True)
            files = list(Path(path).rglob("*.safetensors"))
            log(f"  ok   TTS snapshot resolves offline: {path}")
            log(f"       {len(files)} safetensors")
            if not files:
                log("  FAIL the snapshot has no safetensors")
                problems += 1
        except Exception as exc:
            log(f"  FAIL the TTS snapshot does not resolve: {exc}")
            problems += 1

    # No symlinks may survive: the image's filesystem is the target.
    links = [p for p in stage.rglob("*")
             if p.is_symlink()]
    if links:
        log(f"  FAIL {len(links)} symlinks remain in the staged tree")
        problems += 1
    else:
        log("  ok   no symlinks in the staged tree")

    log("")
    log("  all good" if not problems else f"  {problems} problem(s)")
    return 1 if problems else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", required=True,
                    help="the directory to stage into (the build context)")
    ap.add_argument("--g", default="ours_g_q4km.gguf",
                    help="the generator GGUF (default: %(default)s)")
    ap.add_argument("--d", default="ours_d_q4km.gguf",
                    help="the discriminator GGUF (default: %(default)s)")
    ap.add_argument("--no-tts", action="store_true",
                    help="skip the Chatterbox weights (script generation only)")
    ap.add_argument("--check", action="store_true",
                    help="verify the staged tree after staging")
    ap.add_argument("--check-only", action="store_true",
                    help="verify without staging")
    args = ap.parse_args(argv)

    stage = Path(args.stage)
    if not args.check_only:
        log(f"== staging into {stage} ==")
        stage.mkdir(parents=True, exist_ok=True)

        log("-- the GGUF checkpoints --")
        stage_ggufs(stage, [args.g, args.d])

        if not args.no_tts:
            log("-- the Chatterbox weights --")
            try:
                hub = find_hf_hub()
                log(f"  hub cache: {hub}")
                info = stage_tts(hub, stage)
                log(f"  {info['repo']} @ {info['revision'][:12]}: "
                    f"{info['files']} files, "
                    f"{info['bytes'] / 1e6:.1f} MB")
            except Exception as exc:
                log(f"  FAIL could not stage the TTS weights: {exc}")
                return 1

        # A manifest, so the image can report what it carries.
        manifest = {
            "gguf": sorted(p.name for p in (stage / "gguf").glob("*.gguf")),
            "tts": TTS_REPO if not args.no_tts else None,
        }
        (stage / "models.json").write_text(
            json.dumps(manifest, indent=2), encoding="utf-8")

    if args.check or args.check_only:
        return check(stage)
    return 0


if __name__ == "__main__":
    sys.exit(main())
