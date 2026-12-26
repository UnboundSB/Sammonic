# -*- coding: utf-8 -*-
"""Import external hypnosis scripts (jtatman/hypnosis_dataset) into the corpus.

    python AI/datapipeline/import_hf.py prepare     # download, clean, filter, preview
    python AI/datapipeline/import_hf.py screen --apply   # rubric judge + copy to dataset/raw

WHY A FILTER IS NEEDED
----------------------
The Hugging Face dataset `jtatman/hypnosis_dataset` (Apache-2.0) has 1,346
rows but only 885 unique contents. It is a mixed dump: human/web-collected
scripts (`freehypnosis`), LLM outputs (mistral, anima-phi, cohere, palm),
and a lot of instructional prose ("Here are the steps to hypnotize a
client", markdown outlines, bullet lists, analysis of scripts). Feeding
that raw into dataset/raw would teach G headings, markdown, stage
directions and meta-commentary -- the opposite of the SYSTEM_PROMPT
contract (speakable second-person script, 200-500 char paragraphs, no
markdown, no bracketed cues except sound tags).

So every row goes through:
  1. dedupe (whitespace-normalised content),
  2. text repair (mojibake, smart quotes, paragraph breaks),
  3. strip metadata lines / speaker labels / markdown / stage directions /
     non-sound bracketed cues / copyright tails,
  4. remove meta sentences ("this script will guide you...", "Introduction:"),
  5. keep only second-person spoken scripts with a waking close,
  6. reflow sentences into 200-500 char paragraphs (our format contract),
  7. lint_paragraphs() hard checks (only "no sound tags" is advisory).

Nothing is added to dataset/raw until the rubric judge accepts it
(`screen --apply`), the same gate the bootstrap corpus went through.

PROVENANCE
----------
The card declares Apache-2.0, but many `freehypnosis` rows are collected
web scripts with their own copyright notices (the cleaner cuts those
tails). They are usable for LOCAL training; do not redistribute the
imported raw scripts as a public pack, and treat any released weights as
trained on web-collected text. `dataset/external/` is gitignored.
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(os.environ.get("SAMMONIC_ROOT") or
            str(Path(__file__).resolve().parent.parent.parent))
sys.path.insert(0, str(ROOT))

from AI.datapipeline.build_dataset import ALLOWED_TAGS, lint_paragraphs  # noqa: E402

DATASET_URL = ("https://huggingface.co/datasets/jtatman/hypnosis_dataset/"
               "resolve/main/data/train-00000-of-00001-7fb5c6b5a3340cfc.parquet")
EXTERNAL_DIR = ROOT / "dataset" / "external"
DEFAULT_PARQUET = EXTERNAL_DIR / "hypnosis_dataset.parquet"
DEFAULT_AURA = EXTERNAL_DIR / "aura-hypnosis-ds.jsonl"
DEFAULT_ALBERTO = EXTERNAL_DIR / "guided_meditations.json"
CLEANED_DIR = EXTERNAL_DIR / "cleaned"
MANIFEST = CLEANED_DIR / "manifest.json"
REPORT = ROOT / "AI" / "logs" / "hf_import_report.json"
RAW_DIR = ROOT / "dataset" / "raw"

AURA_URL = ("https://huggingface.co/datasets/0xjesus/aura-hypnosis-ds/"
            "resolve/main/hipnosis_dataset.jsonl")
ALBERTO_URL = ("https://huggingface.co/datasets/AlbertoB12/GuidedMeditations1/"
               "resolve/main/Meditation1.json")


# ------------------------------------------------------------------ repair
_MOJI = {
    "\u00e2\u0080\u0099": "'", "\u00e2\u0080\u0098": "'",
    "\u00e2\u0080\u009c": '"', "\u00e2\u0080\u009d": '"',
    "\u00e2\u0080\u0094": " - ", "\u00e2\u0080\u0093": " - ",
    "\u00e2\u0080\u00a6": "...", "\u00e2\u0084\u00a2": "'",
}


def fix_text(text):
    t = (text or "").replace("\r\n", "\n").replace("\r", "\n")
    t = t.replace("\u2028", "\n").replace("\u2029", "\n")
    for a, b in _MOJI.items():
        t = t.replace(a, b)
    # cp1252 escapes: \x91 \x92 \x93 \x94 \x96 \x97 -> quotes / dashes
    trans = {"\x91": "'", "\x92": "'", "\x93": '"', "\x94": '"',
             "\x96": " - ", "\x97": " - ", "\x85": "...", "\xa0": " ",
             "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
             "\u2013": " - ", "\u2014": " - ", "\u2026": "..."}
    for a, b in trans.items():
        t = t.replace(a, b)
    # UTF-8 read as cp1252 ("donÃ¢â‚¬â„¢t" style leftovers)
    if re.search(r"[\u00c2-\u00f4][\u0080-\u00bf]", t):
        try:
            t = t.encode("cp1252", errors="ignore").decode("utf-8", errors="ignore")
        except Exception:
            pass
    t = t.replace("\ufffd", "'")
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r" *\n *", "\n", t)
    return t


# ------------------------------------------------------------- cleaning
_TAIL_CUT = re.compile(
    r"\n?\s*(script from\s|message from\s|for sale without|"
    r"you (do not|don't) have permission|all rights reserved|copyright\s|"
    r"\u00a9|disclaimer\s*:|this script (may|must) not|"
    r"reproduction without|no part of this|printed from\b|source:\s*http)", re.I)

_META_LINE = re.compile(
    r"(?i)^\s*(title|subtitle|background music|music|note|version|author|"
    r"date|disclaimer|copyright)\b\s*[:\-]")

_PREFIX_LINE = re.compile(
    r"(?i)^\s*(introduction|opening statements?|opening|closing statements?|"
    r"closing|induction|deepening|reinforcement|conclusion|pre-talk|"
    r"pretalk|ending|transcript|script)\s*:\s*")

_SPEAKER = re.compile(r"(?i)(^|\n)\s*(narrator|hypnotist|therapist|speaker|guide|practitioner)\s*:\s*")
_META_INLINE = re.compile(
    r"(?i)\b(introduction|opening statement|closing statement|deepening|"
    r"reinforcement|transitional (suggestion|distraction)|indirect suggestion|"
    r"direct suggestion|ego strengthener|ego reinforcement|"
    r"manifestation of phenomena|manifestation|reduction|reorientation|"
    r"post[- ]hypnotic suggestion|closing|opening|conclusion|induction)\s*:\s*")

_META_SENT = re.compile(
    r"(?i)(\bthis (hypnosis )?(script|session|exercise|technique|progression)\b|"
    r"\bthe following (script|hypnosis|steps|recommendations)\b|"
    r"\bsure,?\s+i can\b|\bhere is (one|a|the|an)\b|\bbelow is\b|"
    r"\bas an ai\b|\bfor educational purposes only\b|"
    r"\bin this hypnosis script\b|\bnote:\s*this\b|"
    r"\b(use|adapt|modify|practice) this (script|progression)\b|"
    r"\bhow to (hypnotize|write|use|do)\b|"
    r"\bend of (the )?(script|session)\b|"
    r"\b(adjust|tailor|personalize) (the |this )?script\b|"
    r"\bremember to (adjust|tailor|adapt|personalize)\b|"
    r"\bfollow the steps\b|\bstep \d+\s*[:\-]|"
    r"\bit is (important|essential) to (adapt|adjust|tailor|remember)\b|"
    r"\bhypnosis (script|progression)\b)")

_SUBJ = re.compile(r"(?i)\b(the subject|the client|your client|your subject)\b")
_YOU = re.compile(r"(?i)\byou(?:r|rs|rself)?\b|\byour\b")
_WAKE = re.compile(
    r"(?i)(open your eyes|eyes open|wide awake|fully awake|come back|"
    r"return(ing)? to (the|your)|emerg(e|ing)|wake up|waking (state|up)|"
    r"re-?awaken|refresh(ed|ing)|alert(ness)?|"
    r"back to (the|your) (room|present|now|day)|"
    r"bring your (awareness|attention) back|aware of (the|your) (room|surroundings|space)|"
    r"back into (the|your) (room|body|present|day)|"
    r"reorient|count(ing)? (from )?(one|1|five|5|ten|10)|\bawake\b)")
_BULLET = re.compile(r"(^|\n)\s*(?:[-*]\u2022]\s|\*\*|\d+[.)]\s)")
_NUMBERED = re.compile(r"(?:(?<=^)|(?<=\s))\d{1,2}[.)]\s+(?=[A-Z])")
_HEADING_LINE = re.compile(
    r"(?i)^\s*(induction|deepening|reinforcement|transitional[^.:\n]*|"
    r"indirect suggestions?|direct suggestions?|ego[^.:\n]*|"
    r"manifestation[^.:\n]*|reduction|reorientation|post[- ]hypnotic[^.:\n]*|"
    r"closing|opening|ending|conclusion)\s*$")


def clean_script(text):
    """Best-effort cleanup of ONE row; returns plain speakable prose or ""."""
    t = fix_text(text)
    if not t or len(t) < 400:
        return ""

    # 1. cut copyright / URL boilerplate tails (only if late in the text)
    m = _TAIL_CUT.search(t, int(len(t) * 0.45))
    if m:
        t = t[:m.start()].strip()

    # 2. start at the spoken content if the row has a staged preamble
    m = re.search(r"(?i)(spoken to the subject|spoken to subject|"
                  r"say to the (subject|client)|then say\s*:)", t)
    if m and 0 < m.start() < len(t) * 0.45:
        t = t[m.end():].lstrip(" :\n-")

    # 3. line-level cleanup
    lines = []
    for ln in t.split("\n"):
        if _META_LINE.match(ln):
            continue
        raw_ln = ln.strip()
        was_bold = raw_ln.startswith("**") and raw_ln.endswith("**")
        plain = re.sub(r"[*_`#]", "", raw_ln).strip().strip('"').strip()
        if was_bold and plain and len(plain) <= 110 and not plain.endswith((".", "?", "!")):
            continue
        if (re.match(r"(?i)^(opening|welcome|settling|induction|deepening|"
                     r"closing|final|conclusion|ending|introduction|reorientation|"
                     r"post[- ]hypnotic|suggestions?|ego|transition|reduction)\b", plain)
                and len(plain) <= 90 and not plain.endswith((".", "?", "!"))):
            continue
        ln = _PREFIX_LINE.sub("", ln)
        ln = _SPEAKER.sub(r"\1", ln)
        ln = re.sub(r"\*\*([^*]+)\*\*", r"\1", ln)
        ln = re.sub(r"^\s*#+\s*", "", ln)
        ln = re.sub(r"^\s*[*\-\u2022]\s+", "", ln)
        if _HEADING_LINE.match(ln):
            continue
        if (ln.strip() and len(ln.strip()) <= 60
                and ln.strip().upper() == ln.strip()
                and sum(c.isalpha() for c in ln) >= 3):
            continue
        lines.append(ln)
    t = "\n".join(lines)

    # 4. bracketed cues: keep sound tags, turn pause/duration cues into ellipses
    def _br(m):
        inner = m.group(1).strip().lower()
        if f"[{inner}]" in ALLOWED_TAGS:
            return f"[{inner}]"
        if re.fullmatch(r"\d{1,3}(?:\s*(?:s|sec|secs|seconds?))?", inner):
            return "..."
        if any(w in inner for w in ("pause", "silence", "breath")):
            return "..."
        return ""
    t = re.sub(r"\[([^\[\]]{1,80})\]", _br, t)
    t = re.sub(r"\[/?inst\]", "", t, flags=re.I)

    # 5. strip ALL stage-direction parentheticals (not part of our format)
    def _par(m):
        if re.search(r"(?i)\b(pause|silence)\b", m.group(1)):
            return "..."
        return ""
    for _ in range(3):
        new = re.sub(r"\(([^()]{1,300})\)", _par, t)
        if new == t:
            break
        t = new

    # 6. flatten whitespace: one block of prose, then sentence-level work
    t = re.sub(r"\s+", " ", t).strip()
    t = re.sub(r"(?i)^\s*(introduction|opening|beginning)\s*[:\-]\s*", "", t)
    t = re.sub(r"(?i)^\s*(self[- ])?hypnosis\s+script\b[^.!?]{0,90}?[:\-]\s*", "", t)
    t = _META_INLINE.sub("", t)
    t = _NUMBERED.sub("", t)
    t = re.sub(r"[*`#<>]", "", t).replace("(", " ").replace(")", " ")
    t = t.replace('"', "").replace("\u201c", "").replace("\u201d", "")

    # 7. sentence split, meta-sentence removal
    sents = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'])", t)
    keep = []
    for s in sents:
        s = s.strip()
        if not s:
            continue
        if _META_SENT.search(s):
            continue
        if re.match(r"(?i)^(note|remember|end of|the end|spoken to|say to)\b", s):
            continue
        if re.search(r"(?i)\b(step \d+|first,|second,|third,|next,)\b.{0,50}"
                     r"\b(your client|the client|the subject)\b", s):
            continue
        if re.search(r"(?i)^\s*(indent|title|subtitle)\b", s):
            continue
        keep.append(s)
    t = " ".join(keep).strip()
    t = re.sub(r"\s+([.,;:!?])", r"\1", t)
    t = re.sub(r"(?:\.\s*){4,}", "...", t)
    t = re.sub(r"(?i)\s*\bthe end\s*[.!?]?\s*$", "", t).strip()
    return t


def split_sentences(t):
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'])", t)
    out = []
    for p in parts:
        p = p.strip()
        if not p:
            continue
        if len(p) > 900:
            chunks = re.split(r"(?<=[;,])\s+", p)
            buf = ""
            for c in chunks:
                if buf and len(buf) + len(c) + 1 > 700:
                    out.append(buf)
                    buf = c
                else:
                    buf = (buf + " " + c).strip()
            if buf:
                out.append(buf)
        else:
            out.append(p)
    return out


def reflow(t, target=420):
    """Pack sentences into paragraphs of ~200-500 chars (<= MAX_CHUNK)."""
    sents = split_sentences(t)
    paras, cur = [], ""
    for s in sents:
        if not cur:
            cur = s
        elif len(cur) + 1 + len(s) <= target + 160:
            cur = cur + " " + s
        else:
            paras.append(cur.strip())
            cur = s
    if cur.strip():
        paras.append(cur.strip())
    merged = []
    for p in paras:
        if (merged and (len(p) < 150 or len(merged[-1]) < 150)
                and len(merged[-1]) + 1 + len(p) <= 1000):
            merged[-1] = merged[-1] + " " + p
        else:
            merged.append(p)
    return "\n\n".join(p for p in merged if p.strip())


def quality_ok(body, min_chars=1500):
    """Final gates on the cleaned, reflowed script."""
    you = len(_YOU.findall(body))
    if len(body) < min_chars or you < 12:
        return False, "short/you"
    if len(_SUBJ.findall(body)) > 2:
        return False, "subject/client prose"
    if not _WAKE.search(body[-max(2000, len(body) // 3):]):
        return False, "no waking close"
    if any(ch in body for ch in "[]()*#<>") or "http" in body.lower() or "www." in body.lower():
        return False, "residual markup"
    if re.search(r"(?m)^\s*\d+[.)]\s", body) or re.search(r"(?i)\b(sure,?\s+i can|as an ai)\b", body):
        return False, "outline/meta"
    probs = lint_paragraphs(body)
    hard = [p for p in probs if not p.startswith("no sound tags")]
    if hard:
        return False, "lint: " + hard[0]
    return True, ""


# --------------------------------------------------------------- prepare
def ensure_download(url, path, min_bytes=100_000):
    path = Path(path)
    if path.exists() and path.stat().st_size > min_bytes:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[import] downloading {url} -> {path}", flush=True)
    urllib.request.urlretrieve(url, path)
    return path


def ensure_parquet(path):
    return ensure_download(DATASET_URL, path, min_bytes=50_000)


def _iter_jtatman(path):
    import pandas as pd
    df = pd.read_parquet(path)
    df["content"] = df["content"].astype(str).str.replace("\r\n", "\n").str.strip()
    df["key"] = df["content"].map(lambda s: re.sub(r"\s+", " ", s).strip().lower())
    before = len(df)
    df = df.drop_duplicates("key").reset_index(drop=True)
    print(f"[import] jtatman rows {before} -> {len(df)} unique")
    for _, row in df.iterrows():
        yield {"source": "jtatman", "source_model": str(row["model"]),
               "topic": "", "text": row["content"]}


def _iter_aura(path):
    n = 0
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                o = json.loads(line)
            except Exception:
                continue
            msgs = o.get("messages") or []
            asst = [m.get("content", "") for m in msgs if m.get("role") == "assistant"]
            if not asst:
                continue
            user = [m.get("content", "") for m in msgs if m.get("role") == "user"]
            topic = ""
            if user:
                m = re.search(r"(?i)for:\s*([^\n]+)", user[0])
                if m:
                    topic = m.group(1).strip()[:90]
            n += 1
            yield {"source": "aura", "source_model": "aura-hypnosis-ds",
                   "topic": topic, "text": asst[-1]}
    print(f"[import] aura rows {n}")


def _iter_alberto(path):
    arr = json.load(open(path, encoding="utf-8", errors="replace"))
    for r in arr:
        inp = r.get("input") if isinstance(r.get("input"), dict) else {}
        yield {"source": "alberto", "source_model": "GuidedMeditations1",
               "topic": str(inp.get("user_prompt", ""))[:90],
               "text": str(r.get("output", ""))}


_ID_PREFIX = {"jtatman": "jt", "aura": "aura", "alberto": "med"}


def prepare(args):
    sources = [s.strip() for s in args.sources.split(",") if s.strip()]
    paths = {
        "jtatman": ensure_parquet(args.parquet),
        "aura": ensure_download(AURA_URL, args.aura),
        "alberto": ensure_download(ALBERTO_URL, args.alberto),
    }
    iterators = {"jtatman": _iter_jtatman, "aura": _iter_aura,
                 "alberto": _iter_alberto}

    if args.cleaned.exists() and args.clean:
        shutil.rmtree(args.cleaned)
    args.cleaned.mkdir(parents=True, exist_ok=True)

    reasons = {s: {} for s in sources}
    seen_hash, seen_prefix = set(), set()
    manifest = []
    counters = {s: 0 for s in sources}

    def _bump(src, key):
        reasons[src][key] = reasons[src].get(key, 0) + 1

    for src in sources:
        for row in iterators[src](paths[src]):
            t = clean_script(row["text"])
            if not t:
                _bump(src, "empty/short")
                continue
            body = reflow(t)
            ok, why = quality_ok(body, min_chars=args.min_chars)
            if not ok:
                _bump(src, why.split(":")[0])
                continue
            h = hashlib.sha1(body.encode("utf-8")).hexdigest()
            pref = re.sub(r"\W+", "", body[:120].lower())
            if h in seen_hash or pref in seen_prefix:
                _bump(src, "duplicate")
                continue
            seen_hash.add(h)
            seen_prefix.add(pref)
            counters[src] += 1
            manifest.append({
                "id": f"{_ID_PREFIX[src]}_{counters[src]:03d}",
                "source": src,
                "source_model": row["source_model"],
                "topic": row.get("topic", ""),
                "chars": len(body),
                "paragraphs": body.count("\n\n") + 1,
                "sha1": h,
                "text": body,
            })

    for item in manifest:
        (args.cleaned / f"{item['id']}.txt").write_text(item["text"], encoding="utf-8")
    meta = [{k: v for k, v in m.items() if k != "text"} for m in manifest]
    args.cleaned.joinpath("manifest.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    from collections import Counter
    print(f"[import] cleaned candidates: {len(manifest)}")
    print(f"[import] by source: {dict(Counter(m['source'] for m in manifest))}")
    for s in sources:
        print(f"[import]   {s}: rejects {reasons[s]}")
    if manifest:
        lens = sorted(m["chars"] for m in manifest)
        print(f"[import] chars: min={lens[0]} median={lens[len(lens)//2]} max={lens[-1]}")
        print(f"[import] wrote {args.cleaned}")
    return 0


# ---------------------------------------------------------------- install
def install(args):
    """Copy every cleaned external candidate into dataset/raw (no judge)."""
    manifest = json.loads(args.cleaned.joinpath("manifest.json").read_text(encoding="utf-8"))
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    seen_hash, seen_prefix = set(), set()
    for p in RAW_DIR.glob("*.txt"):
        t = re.sub(r"\s+", " ", p.read_text(encoding="utf-8")).strip().lower()
        seen_hash.add(hashlib.sha1(t.encode("utf-8")).hexdigest())
        seen_prefix.add(re.sub(r"\W+", "", t[:120]))
    copied = skipped = 0
    for item in manifest:
        text = args.cleaned.joinpath(item["id"] + ".txt").read_text(encoding="utf-8")
        h = hashlib.sha1(text.encode("utf-8")).hexdigest()
        pref = re.sub(r"\W+", "", text[:120].lower())
        if h in seen_hash or pref in seen_prefix:
            skipped += 1
            continue
        dst = RAW_DIR / f"{item['id']}.txt"
        if not dst.exists():
            dst.write_text(text, encoding="utf-8")
        seen_hash.add(h)
        seen_prefix.add(pref)
        copied += 1
    print(f"[import] installed {copied} into dataset/raw "
          f"(skipped {skipped} duplicates; raw now has {len(list(RAW_DIR.glob('*.txt')))} scripts)")
    return 0


# ---------------------------------------------------------------- screen
def screen(args):
    from AI.chains.serve import LlamaServers
    from AI.model.judge import ServedRubricJudge, verdict_to_score

    manifest = json.loads(args.cleaned.joinpath("manifest.json").read_text(encoding="utf-8"))
    if not manifest:
        print("[import] nothing to screen -- run prepare first")
        return 1
    accept_set = {v.strip().upper() for v in args.accept.split(",") if v.strip()}
    report = []
    accepted = 0

    if args.base_url:
        judge = ServedRubricJudge(args.base_url, model="generator")
        for item in manifest:
            text = args.cleaned.joinpath(item["id"] + ".txt").read_text(encoding="utf-8")
            _judge_one(item, text, judge, accept_set, args, report, args.apply)
        accepted = sum(1 for r in report if r["accepted"])
        _save(report, accepted)
        return 0

    with LlamaServers() as servers:
        judge = ServedRubricJudge(servers.generator_url, model="generator")
        for n, item in enumerate(manifest, 1):
            text = args.cleaned.joinpath(item["id"] + ".txt").read_text(encoding="utf-8")
            row = _judge_one(item, text, judge, accept_set, args, report, args.apply)
            print(f"[import] {n:2d}/{len(manifest)} {item['id']} "
                  f"{row['verdict']} score={row['score']:.2f} "
                  f"({item['source_model'][:18]}) -> "
                  f"{'ACCEPT' if row['accepted'] else 'skip'}", flush=True)
            _save(report, sum(1 for r in report if r["accepted"]))
    accepted = sum(1 for r in report if r["accepted"])
    _save(report, accepted)
    print(f"[import] accepted {accepted}/{len(manifest)}; "
          f"raw now has {len(list(RAW_DIR.glob('*.txt')))} scripts")
    return 0


def _judge_one(item, text, judge, accept_set, args, report, apply):
    t0 = time.time()
    try:
        verdict = judge.score(text)
    except Exception as exc:
        verdict = {"verdict": None, "malformed": [f"judge error: {exc}"], "raw": ""}
    score = verdict_to_score(verdict)
    v = (verdict.get("verdict") or "NONE").upper()
    ok = (v in accept_set) and score >= args.min_score
    row = {
        "id": item["id"], "source": item.get("source", ""),
        "source_model": item["source_model"], "topic": item.get("topic", ""),
        "chars": item["chars"], "paragraphs": item["paragraphs"],
        "verdict": v, "score": round(score, 3),
        "repeats": verdict.get("repeats"),
        "specific": verdict.get("specific"),
        "shape": verdict.get("shape"),
        "accepted": ok, "judge_seconds": round(time.time() - t0, 1),
        "judge_raw": (verdict.get("raw") or "")[:500],
    }
    report.append(row)
    if ok and apply:
        dst = RAW_DIR / f"{item['id']}.txt"
        if not dst.exists():
            RAW_DIR.mkdir(parents=True, exist_ok=True)
            dst.write_text(text, encoding="utf-8")
    return row


def _save(report, accepted):
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps({"accepted": accepted, "rows": report},
                                 indent=2), encoding="utf-8")


# ------------------------------------------------------------------ entry
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("prepare", help="download, clean, filter, preview")
    p.add_argument("--sources", default="jtatman,aura,alberto",
                   help="comma-separated: jtatman,aura,alberto")
    p.add_argument("--parquet", default=str(DEFAULT_PARQUET))
    p.add_argument("--aura", default=str(DEFAULT_AURA))
    p.add_argument("--alberto", default=str(DEFAULT_ALBERTO))
    p.add_argument("--cleaned", default=str(CLEANED_DIR))
    p.add_argument("--min-chars", type=int, default=1500)
    p.add_argument("--clean", action="store_true", default=True)
    p.set_defaults(func=prepare)

    c = sub.add_parser("install", help="copy all cleaned candidates into dataset/raw")
    c.add_argument("--cleaned", default=str(CLEANED_DIR))
    c.set_defaults(func=install)

    s = sub.add_parser("screen", help="rubric-judge cleaned candidates")
    s.add_argument("--cleaned", default=str(CLEANED_DIR))
    s.add_argument("--accept", default="GOOD")
    s.add_argument("--min-score", type=float, default=0.70)
    s.add_argument("--apply", action="store_true",
                   help="copy accepted scripts into dataset/raw")
    s.add_argument("--base-url", default=os.environ.get("SAMMONIC_JUDGE_URL"))
    s.set_defaults(func=screen)

    args = ap.parse_args(argv)
    for attr in ("parquet", "aura", "alberto", "cleaned"):
        if hasattr(args, attr):
            setattr(args, attr, Path(getattr(args, attr)))
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
