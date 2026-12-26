# -*- coding: utf-8 -*-
"""
Train the discriminator (D).

    python AI/discriminator/train.py build --stage 1        # rubric distillation
    python AI/discriminator/train.py build --stage 2        # real vs fake
    python AI/discriminator/train.py train                   # fine-tune
    python AI/discriminator/train.py train --dry-run         # check everything, touch no GPU

WHAT D IS
---------
D reads ONE pair -- (prior paragraph, candidate section) -- and emits ONE
number. It is a `ModernBertForSequenceClassification` with `num_labels=1`.

The pair is encoded the way llama.cpp's reranking endpoint encodes it:

    [CLS] prior [SEP] candidate [SEP]

which is exactly `tokenizer(prior, candidate)`. VERIFIED against the
tokenizer: the pair form and the llama.cpp shape are token-for-token
identical, while the single-string form `prior + "\n\n" + candidate`
is NOT (it produces `[CLS] prior <0x0A><0x0A> candidate [SEP]`).
The trainer therefore uses PAIR encoding, so the PyTorch model and the
served GGUF see the same tokens. A discriminator trained on one
tokenization and served on another scores differently, and the
difference is silent.

THE LOSS IS BCEWithLogits, AND THAT MUST BE ASKED FOR EXPLICITLY
-----------------------------------------------------------------
`ModernBertForSequenceClassification.forward` chooses its loss from
`config.problem_type`:

    problem_type unset + num_labels == 1  ->  "regression"  ->  MSELoss
    problem_type == "multi_label_classification"  ->  BCEWithLogitsLoss

transformers 5.2.0's Trainer takes the loss from the model's own
forward, so an unset `problem_type` means a squared error against a
probability. That trains, converges, and produces a model whose output
is a number between 0 and 1 -- which is not what we want, because the
whole pipeline assumes the output is a LOGIT that gets a sigmoid
applied once, at the decision point.

This file does not rely on that default. `ScalarScorerTrainer` computes
the loss itself, explicitly, from the logits. The config is ALSO set
to `multi_label_classification`, so a saved checkpoint carries the right
setting and any other trainer gets the right loss too.

TRAINING MODES
--------------
full  395M trainable params. 4.04 GB at seq 2048 with bf16.
lora  7.2M trainable params (r=16). 4.58 GB at seq 2048 -- LoRA is
      NOT cheaper in VRAM here, because the base weights are still
      resident; it is only cheaper in optimizer state.

LoRA target names for ModernBERT are `Wqkv`, `Wo`, `Wi`. NOT Qwen's
`q_proj` / `gate_proj` -- the wrong names raise NoMatchingPeftModuleError.

bfloat16, never float16: fp16 overflows to NaN at long context
(7,355 tokens measured), with no error and no warning.

THE THREE DATA STAGES
----------------------
stage 1  rubric distillation. The zero-shot judge (AI/model/judge.py,
         rubric AI/judge_rubric.txt) scores every section of every
         accepted script; its four-axis verdict becomes a SOFT label in
         [0, 1]. No human labeling, and the teacher is a local model.
stage 2  real vs fake. Real sections are positives; G's own sections
         are negatives; so are MISMATCHED pairs (a prior paragraph from
         one script with a section from another), which is the one
         negative that teaches continuity specifically.
stage 3  D's scalar becomes the reward for rejection sampling and DPO.
         That is a use of D, not a training stage, and it is wired in
         AI/chains/pipeline.py.

Progress is emitted as `@@PROGRESS {...}` / `@@RESULT {...}` lines, which
`AI/sidecar_server.py` parses.
"""

import argparse
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(os.environ.get("SAMMONIC_ROOT") or
            str(Path(__file__).resolve().parent.parent.parent))
sys.path.insert(0, str(ROOT))

from AI.datapipeline.build_dataset import split_sections  # noqa: E402

# The cross-process GPU lease. A bf16 ModernBERT-large fine-tune needs
# 4.04 GB of a 6 GB card and holds it for hours. Without a lease, two
# trainers -- or a trainer and a generator server -- collide silently.
# See AI/gpu_lock.py.
from AI.gpu_lock import GpuBusy, GpuLease, NEED_D_FULL_MB  # noqa: E402

DEFAULT_CONFIG = ROOT / "AI" / "discriminator" / "config.yaml"


# ------------------------------------------------------------------ output
def emit_progress(payload):
    print("@@PROGRESS " + json.dumps(payload), flush=True)


def emit_result(payload):
    print("@@RESULT " + json.dumps(payload), flush=True)


def note(message):
    print(f"[train:d] {message}", flush=True)


class TrainingError(RuntimeError):
    """A problem worth failing loudly over, with a message a human can act on."""


# ------------------------------------------------------------------ config
def load_config(path):
    path = Path(path)
    if not path.is_absolute():
        path = ROOT / path
    if not path.exists():
        raise TrainingError(f"config not found: {path}")
    with path.open(encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise TrainingError(f"config is not a mapping: {path}")
    for key in ("base_model", "max_seq_length", "num_labels",
                "dataset_dir", "train_file", "val_file"):
        if key not in cfg:
            raise TrainingError(f"config is missing required key: {key}")
    return cfg


def resolve(cfg, key, default=None):
    value = cfg.get(key, default)
    if value is None:
        raise TrainingError(f"config key {key!r} has no value")
    return value


def dataset_paths(cfg):
    ds = Path(resolve(cfg, "dataset_dir"))
    if not ds.is_absolute():
        ds = ROOT / ds
    return (ds / resolve(cfg, "train_file", "train.jsonl"),
            ds / resolve(cfg, "val_file", "val.jsonl"),
            ds)


def output_dir(cfg):
    out = Path(resolve(cfg, "output_dir", "AI/discriminator/adapters"))
    if not out.is_absolute():
        out = ROOT / out
    return out


def events_path(cfg):
    p = Path(resolve(cfg, "events_file", "AI/discriminator/events.jsonl"))
    if not p.is_absolute():
        p = ROOT / p
    return p


def read_jsonl(path):
    rows = []
    with Path(path).open(encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except ValueError as exc:
                raise TrainingError(f"{path}:{lineno} is not valid JSON: {exc}") from exc
    return rows


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def dataset_digest(paths):
    h = hashlib.sha256()
    for p in sorted(paths):
        if not Path(p).exists():
            continue
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                h.update(chunk)
    return h.hexdigest()[:16]


# ------------------------------------------------------------------ helpers
def last_paragraph(text):
    """The last paragraph of a block of text.

    This is D's local continuity anchor: the paragraph most recently
    generated before the current one.
    """
    paras = [p.strip() for p in (text or "").split("\n\n") if p.strip()]
    return paras[-1] if paras else ""


def real_scripts():
    """Every accepted script in dataset/raw, as (name, text)."""
    raw = ROOT / "dataset" / "raw"
    if not raw.is_dir():
        return []
    out = []
    for path in sorted(raw.glob("*.txt")):
        if path.is_file():
            text = path.read_text(encoding="utf-8").strip()
            if text:
                out.append((path.stem, text))
    return out


def generated_scripts():
    """G's own output, if any has been generated yet."""
    gen = ROOT / "dataset" / "generated"
    if not gen.is_dir():
        return []
    out = []
    for path in sorted(gen.glob("*.txt")):
        if path.is_file():
            text = path.read_text(encoding="utf-8").strip()
            if text:
                out.append((path.stem, text))
    return out


def split_train_val(rows, cfg, seed=42):
    """Script-grouped deterministic split.

    All rows belonging to the same SCRIPT stay on the same side of the
    split -- every section, its rubric distillation row, its real
    positive, its drift negative, and any generated fake from that script
    name. Two reasons:

      1. Ranking accuracy is measured by comparing the same candidate
         under its true prior (label 1) and a drifted prior (label 0). A
         per-row random split puts those rows in different sets and the
         metric is undefined (pairs_compared=0), which is exactly what
         happened on the first D run.
      2. Per-section splitting leaks the script between train and val: a
         model can score a section well because it has seen its sibling
         sections, not because it learned continuity.
    """
    rng = random.Random(seed)
    groups = {}
    order = []
    for i, row in enumerate(rows):
        meta = row.get("meta") or {}
        if "script" in meta:
            key = ("script", str(meta["script"]))
        else:
            key = ("__row__", i)
        if key not in groups:
            groups[key] = []
            order.append(key)
        groups[key].append(row)

    keys = sorted(order, key=lambda k: (str(k[0]), str(k[1])))
    rng.shuffle(keys)
    if len(keys) < 2:
        return list(rows), []
    n_val = max(1, int(round(len(keys) * 0.1)))
    n_val = min(n_val, len(keys) - 1)

    def counts(group_keys):
        pos = neg = 0
        for k in group_keys:
            for r in groups[k]:
                if float(r.get("label", 0.0)) > 0.5:
                    pos += 1
                else:
                    neg += 1
        return pos, neg

    val_keys = []
    mixed = [k for k in keys if counts([k])[0] > 0 and counts([k])[1] > 0]
    if mixed:
        val_keys.append(mixed[0])
    for k in keys:
        if len(val_keys) >= n_val:
            break
        if k not in val_keys:
            val_keys.append(k)

    # Degenerate-corpus fallback: make sure val has both sides so AUC and
    # ranking accuracy are defined.
    pos, neg = counts(val_keys)
    if pos == 0 or neg == 0:
        for k in keys:
            if k in val_keys:
                continue
            gp, gn = counts([k])
            if (pos == 0 and gp > 0) or (neg == 0 and gn > 0):
                val_keys.append(k)
                pos += gp
                neg += gn
            if pos > 0 and neg > 0:
                break

    vset = set(val_keys)
    val_rows = [r for k in keys if k in vset for r in groups[k]]
    train_rows = [r for k in keys if k not in vset for r in groups[k]]
    if not train_rows:
        return list(rows), []
    return train_rows, val_rows


# -------------------------------------------------------------- stage 1
def build_stage1(cfg, dry_run=False):
    """Distill the rubric judge's verdicts into soft labels.

    The judge is G itself with a rubric, run zero-shot. Its verdict is
    GOOD / FIX / BAD, plus three axes (repeats, specificity, shape).
    Those are collapsed into a soft target in [0, 1]:

        GOOD -> 1.0,  FIX -> 0.5,  BAD -> 0.0
        -0.05 per filler paragraph (capped at -0.30)
        -0.20 if the section has no concrete instruction (SPECIFIC: NO)
        -0.20 if the section has no distinct shape (SHAPE: NO)
        a malformed verdict counts as BAD

    Soft targets are why BCEWithLogits is the right loss here: a section
    that is "mostly fine" gets a target of 0.8, and the model learns the
    ordering rather than a cliff.
    """
    scripts = real_scripts()
    if not scripts:
        raise TrainingError(
            "no scripts in dataset/raw -- nothing to distil. Put at least "
            "one accepted script there first.")

    pairs = []
    for name, text in scripts:
        sections = split_sections(text)
        for i, section in enumerate(sections):
            prior = last_paragraph(sections[i - 1]) if i else ""
            pairs.append({"prior": prior, "section": section,
                          "script": name, "index": i})

    note(f"stage 1: {len(pairs)} section(s) from {len(scripts)} script(s)")
    if dry_run:
        return [], len(pairs)

    from AI.model.judge import RubricJudge, ServedRubricJudge, verdict_to_score

    # A served G (SAMMONIC_JUDGE_URL, e.g. http://127.0.0.1:8080/v1) is
    # much faster on a 6 GB card than loading the model in transformers:
    # same prompt, same parser, no extra VRAM. Falls back to the local
    # RubricJudge (behaviour unchanged) when no URL is given.
    served_url = os.environ.get("SAMMONIC_JUDGE_URL") or cfg.get("teacher_url")
    if served_url:
        note(f"judge: served at {served_url} (no local weights loaded)")
        judge = ServedRubricJudge(
            served_url,
            model=os.environ.get("SAMMONIC_JUDGE_MODEL", "generator"))
    else:
        judge = RubricJudge(model_id=cfg.get("teacher_model"))
    rows = []
    for n, pair in enumerate(pairs, 1):
        emit_progress({"stage": "judge", "done": n, "total": len(pairs),
                       "script": pair["script"], "index": pair["index"]})
        verdict = judge.score(pair["section"])
        label = verdict_to_score(verdict)
        rows.append({
            "text": pair["prior"],
            "text_pair": pair["section"],
            "label": round(label, 4),
            "source": "stage1:rubric",
            "meta": {
                "script": pair["script"],
                "index": pair["index"],
                "verdict": verdict.get("verdict"),
                "repeats": verdict.get("repeats"),
                "specific": verdict.get("specific"),
                "shape": verdict.get("shape"),
            },
        })
        note(f"  {pair['script']}#{pair['index']}: "
             f"{verdict.get('verdict')} -> {label:.2f}")
    return rows, len(rows)


# -------------------------------------------------------------- stage 2
def build_stage2(cfg, dry_run=False):
    """Real vs fake, plus the drift negatives.

    Three kinds of row:

      positive  (prior from script A, section from script A)  -> 1.0
      drift     (prior from script A, section from script B)  -> 0.0
      fake      (prior from a real script, section G wrote)   -> 0.0

    The drift negatives are the interesting ones. Without them D learns
    "is this human prose?" -- which is a much easier question than "does
    this section continue the one before it?". A script can be
    beautifully written human prose that picks up a scene from a
    different script entirely, and only the drift negatives say no.
    """
    scripts = real_scripts()
    generated = generated_scripts()

    positives = []
    for name, text in scripts:
        sections = split_sections(text)
        for i, section in enumerate(sections):
            prior = last_paragraph(sections[i - 1]) if i else ""
            positives.append({"text": prior, "text_pair": section,
                              "label": 1.0, "source": "stage2:real",
                              "meta": {"script": name, "index": i}})

    drift = []
    if len(scripts) >= 2:
        rng = random.Random(int(cfg.get("seed", 42)))
        for name, text in scripts:
            sections = split_sections(text)
            for i, section in enumerate(sections):
                if not i:
                    continue
                prior = last_paragraph(sections[i - 1])
                # A prior from a DIFFERENT script, deliberately.
                other_name, other_text = rng.choice(
                    [s for s in scripts if s[0] != name])
                other_prior = last_paragraph(other_text)
                if not other_prior:
                    continue
                drift.append({"text": other_prior, "text_pair": section,
                              "label": 0.0, "source": "stage2:drift",
                              "meta": {"script": name, "index": i,
                                       "prior_from": other_name}})

    fake = []
    if generated and scripts:
        rng = random.Random(int(cfg.get("seed", 42)) + 1)
        for name, text in generated:
            sections = split_sections(text)
            for i, section in enumerate(sections):
                prior = last_paragraph(sections[i - 1]) if i else ""
                if not prior:
                    _n, other = rng.choice(scripts)
                    prior = last_paragraph(other)
                fake.append({"text": prior, "text_pair": section,
                             "label": 0.0, "source": "stage2:fake",
                             "meta": {"script": name, "index": i}})

    rows = positives + drift + fake
    note(f"stage 2: {len(positives)} positive, {len(drift)} drift, "
         f"{len(fake)} fake")
    if not fake:
        note("  no generated scripts in dataset/generated -- stage 2 has no "
             "fake negatives yet. Generate with G first, then rebuild.")
    if dry_run:
        return [], len(rows)
    return rows, len(rows)


# ------------------------------------------------------------------ build
def cmd_build(args):
    cfg = load_config(args.config)
    train_path, val_path, ds_dir = dataset_paths(cfg)

    rows = []
    expected = 0
    if args.stage in ("1", "both"):
        got, n = build_stage1(cfg, dry_run=args.dry_run)
        rows += got
        expected += n
    if args.stage in ("2", "both"):
        got, n = build_stage2(cfg, dry_run=args.dry_run)
        rows += got
        expected += n

    if args.dry_run:
        print("== DRY RUN (no labels written) ==")
        print(f"rows that would be written: {expected}")
        if rows:
            from collections import Counter
            counts = Counter(r["source"] for r in rows)
            for src, n in sorted(counts.items()):
                print(f"  {src}: {n}")
            labels = [r["label"] for r in rows]
            print(f"  label range: {min(labels):.3f} .. {max(labels):.3f}, "
                  f"mean {sum(labels)/len(labels):.3f}")
        print(f"would write: {train_path}, {val_path}")
        gate = int(cfg.get("min_samples", 50))
        if expected < gate:
            print(f"  NOTE: {expected} row(s) is below the {gate}-sample "
                  "training gate -- the trainer will refuse to run.")
        return 0

    if not rows:
        raise TrainingError("nothing to write -- no rows produced")

    train_rows, val_rows = split_train_val(rows, cfg,
                                           seed=int(cfg.get("seed", 42)))
    write_jsonl(train_path, train_rows)
    write_jsonl(val_path, val_rows)
    note(f"wrote {len(train_rows)} train -> {train_path}")
    note(f"wrote {len(val_rows)} val -> {val_path}")

    emit_result({"train": len(train_rows), "val": len(val_rows),
                 "train_file": str(train_path), "val_file": str(val_path)})
    return 0


# ------------------------------------------------------------------ train
def _build_trainer_class():
    import torch
    from transformers import Trainer

    class _ScalarScorerTrainer(Trainer):
        """A Trainer whose loss is BCEWithLogits on the scalar score.

        transformers 5.x takes the loss from the model's own forward,
        and `ModernBertForSequenceClassification` picks the loss
        function from `config.problem_type`:

            unset + num_labels == 1  ->  "regression"  ->  MSELoss

        MSELoss against a probability target converges, reports a
        plausible loss curve, and produces a model that outputs a
        number in [0, 1] instead of a logit. Every consumer then applies
        a sigmoid to something that is already a probability, and the
        discriminator silently stops discriminating.

        So the loss is computed here, explicitly, from the logits.
        """

        def compute_loss(self, model, inputs, return_outputs=False,
                         num_items_in_batch=None):
            import torch.nn.functional as F

            inputs = dict(inputs)
            labels = inputs.pop("labels", None)
            if labels is None:
                raise TrainingError(
                    "no labels in the batch -- the collator must produce "
                    "a 'labels' column")

            outputs = model(**inputs)
            logits = outputs.logits.float().reshape(-1)
            target = labels.float().reshape(-1)
            loss = F.binary_cross_entropy_with_logits(logits, target)
            # transformers 5.x passes num_items_in_batch when the loss
            # accepts it. A custom loss that takes that kwarg is assumed to
            # return the SUM over the accumulation window divided by
            # num_items_in_batch, so the Trainer does NOT divide by
            # gradient_accumulation_steps. Our loss is a MEAN over this
            # micro-batch; scaling by n_here / num_items_in_batch sums to
            # the mean over the window. Without this the logged loss and the
            # gradients were 16x too large (9.59 instead of 0.60).
            if num_items_in_batch is not None:
                n_here = float(target.numel())
                try:
                    n_total = float(num_items_in_batch)
                except (TypeError, ValueError):
                    n_total = 0.0
                if n_total > 0:
                    loss = loss * (n_here / n_total)
            return (loss, outputs) if return_outputs else loss

    return _ScalarScorerTrainer


def _dataset_class():
    import torch

    class PairDataset(torch.utils.data.Dataset):
        """Pre-tokenized (prior, candidate) pairs with soft labels."""

        def __init__(self, rows):
            self.rows = rows

        def __len__(self):
            return len(self.rows)

        def __getitem__(self, i):
            row = self.rows[i]
            return {
                "input_ids": row["input_ids"],
                "attention_mask": row["attention_mask"],
                "labels": row["labels"],
            }

    return PairDataset


def _collator(tokenizer):
    """Pad a batch of pairs and build the label column.

    The label is a FLOAT, not a long. BCEWithLogits wants a float
    target in [0, 1]; a long target would be read as a class index and
    the loss would be wrong in a way that still produces a number.
    """
    import torch

    def collate(features):
        input_ids = [f["input_ids"] for f in features]
        attention = [f["attention_mask"] for f in features]
        labels = [f["labels"] for f in features]

        max_len = max(len(x) for x in input_ids)
        pad_id = tokenizer.pad_token_id
        if pad_id is None:
            pad_id = tokenizer.eos_token_id

        batch_ids, batch_mask, batch_labels = [], [], []
        for ids, mask, label in zip(input_ids, attention, labels):
            pad = max_len - len(ids)
            batch_ids.append(ids + [pad_id] * pad)
            batch_mask.append(mask + [0] * pad)
            batch_labels.append([float(label)])

        return {
            "input_ids": torch.tensor(batch_ids, dtype=torch.long),
            "attention_mask": torch.tensor(batch_mask, dtype=torch.long),
            "labels": torch.tensor(batch_labels, dtype=torch.float),
        }

    return collate


def train(args):
    cfg = load_config(args.config)
    train_path, val_path, ds_dir = dataset_paths(cfg)

    train_rows = read_jsonl(train_path) if train_path.exists() else []
    val_rows = read_jsonl(val_path) if val_path.exists() else []

    if not train_rows:
        raise TrainingError(
            f"no training data in {train_path}; run "
            "python AI/discriminator/train.py build --stage both first")

    gate = int(resolve(cfg, "min_samples", 50))
    total = len(train_rows) + len(val_rows)
    if total < gate:
        raise TrainingError(
            f"{total} sample(s) in train+val, gate requires {gate}. "
            "A discriminator trained on a handful of pairs learns to "
            "memorize them, not to score.")

    # ---- CLAIM THE CARD ----------------------------------------------
    # A bf16 ModernBERT-large fine-tune needs 4.04 GB of a 6 GB card at
    # seq 2048 and holds it for the whole run. Two of those do not fit,
    # and neither does one plus a generator server.
    #
    # The lease is taken BEFORE the weights load, so the answer arrives in
    # a second rather than after a multi-minute model load that then OOMs.
    lease = GpuLease("train", owner="discriminator_train",
                     force=bool(getattr(args, "force_gpu", False)),
                     timeout=float(getattr(args, "lock_timeout", 0.0)),
                     need_mb=NEED_D_FULL_MB)
    try:
        lease.acquire()
    except GpuBusy as exc:
        raise TrainingError(f"cannot start training: {exc}") from exc
    note(f"GPU lease acquired ({lease.owner})")
    try:
        return _train_impl(args, cfg, train_path, val_path, ds_dir,
                           train_rows, val_rows)
    finally:
        # Every exit path -- success, failure, Ctrl-C -- gives the card
        # back. A lease that leaks on the error path blocks every later
        # run until somebody notices and deletes a file.
        lease.release()
        note("GPU lease released")


def _train_impl(args, cfg, train_path, val_path, ds_dir,
                train_rows, val_rows):
    """The part that needs the GPU. Called with the card already claimed."""
    try:
        import torch
        from transformers import (AutoModelForSequenceClassification,
                                   AutoTokenizer, Trainer, TrainingArguments)
    except ImportError as exc:
        raise TrainingError(
            f"missing training dependency: {exc}. Install transformers, "
            "accelerate and torch, then re-run.") from exc

    model_id = cfg.get("base_model")
    num_labels = int(resolve(cfg, "num_labels", 1))
    max_len = int(resolve(cfg, "max_seq_length", 2048))
    dtype = getattr(torch, str(cfg.get("dtype", "bfloat16")))

    note(f"base model : {model_id}")
    note(f"dtype      : {cfg.get('dtype', 'bfloat16')}")
    note(f"labels     : {num_labels} scalar, "
         f"problem_type={cfg.get('problem_type', 'multi_label_classification')}")

    tokenizer = AutoTokenizer.from_pretrained(model_id)

    model = AutoModelForSequenceClassification.from_pretrained(
        model_id,
        num_labels=num_labels,
        # The head is new (the base is a MaskedLM) or has the wrong
        # shape (the fallback is a 2-class classifier). Either way the
        # sizes do not line up, and without this flag the load fails
        # with a shape error that reads like a corrupt checkpoint.
        ignore_mismatched_sizes=True,
        dtype=dtype,
    )

    # --- the three settings that decide whether this model works ------
    #
    # 1. problem_type. THIS IS THE ONE THAT BITES. Unset + num_labels==1
    #    silently means MSELoss.
    model.config.problem_type = "multi_label_classification"
    # 2. id2label. llama.cpp DROPS the classifier head when the labels
    #    look like AutoConfig's dummy placeholders:
    #        if len(cls_out_labels) == 2 and cls_out_labels[0] == "LABEL_0":
    #            cls_out_labels = None
    #    A headless discriminator scores nothing at all. One real label
    #    is enough to keep it.
    model.config.id2label = {"0": "score"}
    model.config.label2id = {"score": 0}
    # 3. classifier_pooling. "mean" matches llama.cpp's default for
    #    modern-bert, and it is written explicitly so the two cannot
    #    drift apart.
    model.config.classifier_pooling = cfg.get("classifier_pooling", "mean")

    model.to("cuda" if torch.cuda.is_available() else "cpu")
    model.config.use_cache = False

    train_mode = str(cfg.get("train_mode", "full")).lower()
    if train_mode == "lora":
        try:
            from peft import LoraConfig, get_peft_model
        except ImportError as exc:
            raise TrainingError(
                f"train_mode is 'lora' but peft is not installed: {exc}") from exc
        lora = LoraConfig(
            r=int(cfg.get("lora_r", 16)),
            lora_alpha=int(cfg.get("lora_alpha", 32)),
            lora_dropout=float(cfg.get("lora_dropout", 0.05)),
            bias="none",
            task_type="SEQ_CLS",
            # ModernBERT's leaf names. NOT q_proj / gate_proj.
            target_modules=list(resolve(cfg, "lora_target_modules",
                                        ["Wqkv", "Wo", "Wi"])),
            modules_to_save=list(cfg.get("modules_to_save", ["classifier"])),
        )
        model = get_peft_model(model, lora)
        model.print_trainable_parameters()
    elif train_mode != "full":
        raise TrainingError(f"unknown train_mode: {train_mode!r}")

    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()

    # --- tokenize -----------------------------------------------------
    def tokenize_rows(rows, label_name):
        out = []
        for n, row in enumerate(rows, 1):
            if "text" not in row or "text_pair" not in row:
                raise TrainingError(
                    f"{label_name} row {n} has no 'text'/'text_pair' pair")
            enc = tokenizer(row["text"], row["text_pair"],
                            truncation=True, max_length=max_len)
            out.append({
                "input_ids": enc["input_ids"],
                "attention_mask": enc["attention_mask"],
                "labels": float(row.get("label", 0.0)),
            })
            if n % 50 == 0:
                emit_progress({"stage": "tokenize", "done": n,
                               "total": len(rows)})
        return out

    note(f"tokenizing {len(train_rows)} train + {len(val_rows)} val "
         "(pair encoding: [CLS] prior [SEP] candidate [SEP])")
    train_data = tokenize_rows(train_rows, "train")
    val_data = tokenize_rows(val_rows, "val") if val_rows else []

    PairDataset = _dataset_class()
    collator = _collator(tokenizer)

    bs = int(resolve(cfg, "per_device_train_batch_size", 1))
    acc = int(resolve(cfg, "gradient_accumulation_steps", 16))
    epochs = int(resolve(cfg, "num_train_epochs", 3))

    run_name = cfg.get("run_name") or f"run_{time.strftime('%Y%m%d_%H%M%S')}"
    out_dir = output_dir(cfg)
    run_dir = out_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    targs = dict(
        output_dir=str(run_dir),
        num_train_epochs=epochs,
        per_device_train_batch_size=bs,
        gradient_accumulation_steps=acc,
        learning_rate=float(resolve(cfg, "learning_rate", 1.0e-5)),
        lr_scheduler_type=cfg.get("lr_scheduler_type", "cosine"),
        warmup_ratio=float(cfg.get("warmup_ratio", 0.03)),
        weight_decay=float(cfg.get("weight_decay", 0.01)),
        max_grad_norm=float(cfg.get("max_grad_norm", 1.0)),
        gradient_checkpointing=bool(cfg.get("gradient_checkpointing", True)),
        bf16=(str(cfg.get("dtype", "bfloat16")) == "bfloat16"),
        logging_steps=int(cfg.get("logging_steps", 5)),
        save_strategy=cfg.get("save_strategy", "epoch"),
        report_to="none",
        run_name=run_name,
        eval_strategy="epoch" if val_data else "no",
        remove_unused_columns=False,
    )
    # paged_adamw_8bit keeps the optimizer states in CPU memory when the
    # card is full. It does NOT use the 4-bit Linear path that is broken
    # for ModernBERT in this environment, so it is safe here.
    optim = cfg.get("optim", "paged_adamw_8bit")
    try:
        args_obj = TrainingArguments(**targs, optim=optim)
    except Exception:
        # bitsandbytes's paged optimizers are unavailable in some builds.
        note(f"optim={optim} unavailable; falling back to adamw_torch")
        args_obj = TrainingArguments(**targs, optim="adamw_torch")

    TrainerClass = _build_trainer_class()
    trainer = TrainerClass(
        model=model,
        args=args_obj,
        train_dataset=PairDataset(train_data),
        eval_dataset=PairDataset(val_data) if val_data else None,
        data_collator=collator,
    )

    note("training -- this is the part that needs the GPU")
    result = trainer.train(resume_from_checkpoint=args.resume)
    trainer.save_model(str(run_dir))
    tokenizer.save_pretrained(str(run_dir))

    # --- make the saved config export-safe ----------------------------
    # save_model writes model.config, so the three settings are already
    # in there. They are rewritten anyway, because the difference between
    # a discriminator that works and one that scores nothing is exactly
    # this file, and a silent regression here is invisible until the
    # GGUF comes back with no head.
    cfg_path = run_dir / "config.json"
    saved = json.loads(cfg_path.read_text(encoding="utf-8"))
    saved["problem_type"] = "multi_label_classification"
    saved["id2label"] = {"0": "score"}
    saved["label2id"] = {"score": 0}
    saved["classifier_pooling"] = cfg.get("classifier_pooling", "mean")
    cfg_path.write_text(json.dumps(saved, indent=2), encoding="utf-8")
    note(f"config written: problem_type={saved['problem_type']}, "
         f"id2label={saved['id2label']}, "
         f"classifier_pooling={saved['classifier_pooling']}")

    # --- the metric that actually matters ------------------------------
    # Loss is not the question. The pipeline uses D to RANK a candidate
    # against a drifted alternative, so measure that directly, on the
    # held-out split, with the trained weights.
    ranking = None
    if val_rows:
        note("evaluating ranking on the validation split "
             "(the metric D is actually used for)")
        try:
            ranking = evaluate_ranking(model, tokenizer, val_rows,
                                       model.device)
        except Exception as exc:
            note(f"ranking evaluation failed: {exc}")

    if ranking:
        rank_acc = ranking.get("ranking_accuracy")
        auc = ranking.get("auc")
        note(f"  ranking accuracy : "
             f"{rank_acc:.4f}" if rank_acc is not None else
             "  ranking accuracy : n/a")
        note(f"  AUC              : "
             f"{auc:.4f}" if auc is not None else "  AUC              : n/a")
        note(f"  positives/negatives: {ranking.get('positives')}/"
             f"{ranking.get('negatives')}")
        if ranking.get("note"):
            note(f"  note: {ranking['note']}")
        if auc is not None:
            if auc >= 0.95:
                note("  the discriminator separates real continuations from "
                     "drifted ones")
            elif auc >= 0.80:
                note("  usable, but not sharp -- more data or a bigger "
                     "head would help")
            else:
                note("  NOT USABLE AS A GATE YET: D cannot tell a true "
                     "continuation from a drifted one. Do not wire it into "
                     "the pipeline until this improves.")

    meta = {
        "run_name": run_name,
        "base_model": model_id,
        "train_mode": train_mode,
        "config": str(args.config),
        "samples": len(train_data),
        "val_samples": len(val_data),
        "dataset_sha": dataset_digest([train_path, val_path]),
        "hyperparameters": {
            "learning_rate": float(resolve(cfg, "learning_rate", 1.0e-5)),
            "epochs": epochs, "batch": bs, "accum": acc,
            "max_seq_length": max_len,
            "dtype": str(cfg.get("dtype", "bfloat16")),
            "problem_type": "multi_label_classification",
            "tokenization": "pair: [CLS] prior [SEP] candidate [SEP]",
        },
        "final_loss": result.training_loss,
        "ranking": ranking,
        "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (run_dir / "run_meta.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8")
    ep = events_path(cfg)
    ep.parent.mkdir(parents=True, exist_ok=True)
    with ep.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"event": "complete", **meta}) + "\n")

    emit_result({"adapter": str(run_dir),
                 "final_loss": result.training_loss,
                 "samples": len(train_data),
                 "base_model": model_id,
                 "ranking": ranking})
    note(f"adapter written to {run_dir}")
    note("next: python AI/export/export_gguf.py export --model "
         f"{run_dir}")
    return 0


# ------------------------------------------------------- ranking evaluation
def evaluate_ranking(model, tokenizer, rows, device, batch_size=8,
                     max_length=2048):
    """Score the validation rows and measure what D is actually FOR.

    Loss is the wrong metric for a discriminator used as a gate. The
    pipeline asks D one question: "is this candidate section a plausible
    continuation of THIS prior paragraph?" A model can have a beautiful
    loss curve and still be useless at that, if what it learned was "how
    much does this text look like my corpus" rather than "does this
    section continue the one before it".

    So the metric that matters is RANKING:

      ranking accuracy  for every candidate section that appears with
                        both its true prior and a drifted prior, is the
                        true pair scored HIGHER?
      AUC               over every positive against every negative.

    A drifted pair is the same section with a prior from a DIFFERENT
    script. It is the hardest negative there is, and it is the one that
    tests whether D read the prior at all.

    Returns a dict. Returns None if the rows carry no usable negatives,
    which is a real possibility when there is only one script and no
    drift pairs can be built.
    """
    import torch

    if not rows:
        return None

    model.eval()

    scored = []
    with torch.no_grad():
        for i in range(0, len(rows), batch_size):
            chunk = rows[i:i + batch_size]
            enc = tokenizer([r["text"] for r in chunk],
                            [r["text_pair"] for r in chunk],
                            truncation=True, max_length=max_length,
                            padding=True, return_tensors="pt")
            enc = {k: v.to(device) for k, v in enc.items()}
            out = model(**enc)
            logits = out.logits
            if logits.dim() > 1:
                logits = logits[:, 0]
            for r, lg in zip(chunk, logits.tolist()):
                scored.append((float(r.get("label", 0.0)), float(lg), r))

    pos = [s for s in scored if s[0] > 0.5]
    neg = [s for s in scored if s[0] <= 0.5]
    if not pos or not neg:
        return {"ranking_accuracy": None, "auc": None,
                "positives": len(pos), "negatives": len(neg),
                "note": "no positives or no negatives; ranking is undefined"}

    # --- AUC: P(score(pos) > score(neg)), ties count as half ---------
    wins = 0.0
    for _, lp, _ in pos:
        for _, ln, _ in neg:
            wins += 1.0 if lp > ln else (0.5 if lp == ln else 0.0)
    auc = wins / (len(pos) * len(neg))

    # --- pairwise ranking accuracy on the drifted pairs ---------------
    # Group by the CANDIDATE (the section), because that is what is held
    # constant between a true pair and a drifted one.
    by_candidate = {}
    for label, logit, row in scored:
        key = row.get("meta", {}).get("cand_key")
        if key is None:
            key = hash(row.get("text_pair", ""))
        by_candidate.setdefault(key, []).append((label, logit, row))

    correct = 0
    total = 0
    for _key, group in by_candidate.items():
        gpos = [g for g in group if g[0] > 0.5]
        gneg = [g for g in group if g[0] <= 0.5]
        if not gpos or not gneg:
            continue
        for _pl, lp, _pr in gpos:
            for _nl, ln, _nr in gneg:
                total += 1
                if lp > ln:
                    correct += 1
                elif lp == ln:
                    correct += 0.5

    acc = (correct / total) if total else None
    return {
        "ranking_accuracy": acc,
        "auc": auc,
        "pairs_compared": total,
        "positives": len(pos),
        "negatives": len(neg),
        "mean_positive_logit": sum(p[1] for p in pos) / len(pos),
        "mean_negative_logit": sum(n[1] for n in neg) / len(neg),
    }


# ---------------------------------------------------------------- dry run
def dry_run(args):
    print("== DRY RUN (no GPU, no weights loaded) ==")
    problems = []
    cfg = load_config(args.config)
    print(f"config        : {args.config}")
    print(f"base_model    : {cfg.get('base_model')}")
    print(f"train_mode    : {cfg.get('train_mode', 'full')}")
    print(f"dtype         : {cfg.get('dtype', 'bfloat16')}")
    print(f"num_labels    : {cfg.get('num_labels', 1)}")

    problem_type = cfg.get("problem_type", "multi_label_classification")
    if problem_type != "multi_label_classification":
        problems.append(
            f"problem_type is {problem_type!r}; with num_labels=1 the loss "
            "must be multi_label_classification (BCEWithLogits), anything "
            "else is MSELoss on a probability")
    print(f"problem_type  : {problem_type} (BCEWithLogits)")

    id2label = cfg.get("id2label")
    if not isinstance(id2label, dict) or len(id2label) != 1:
        problems.append(
            f"id2label is {id2label!r}; llama.cpp drops the classifier head "
            "when it is the two-label dummy pair, so it must be a single "
            "real label, e.g. {'0': 'score'}")
    print(f"id2label      : {id2label}")

    pooling = cfg.get("classifier_pooling")
    if pooling not in ("mean", "cls"):
        problems.append(f"classifier_pooling must be 'mean' or 'cls', "
                        f"got {pooling!r}")
    print(f"pooling       : {pooling}")

    if str(cfg.get("dtype", "")).lower() == "float16":
        problems.append("dtype float16 overflows to NaN in ModernBERT at "
                        "long context; use bfloat16")
    if cfg.get("load_in_4bit"):
        problems.append("4-bit does not work for ModernBERT in this "
                        "environment (bitsandbytes cannot initialize the "
                        "fused Wqkv/Wi layers)")

    train_path, val_path, ds_dir = dataset_paths(cfg)
    total = 0
    for label, path in (("train", train_path), ("val", val_path)):
        if path.exists():
            rows = read_jsonl(path)
            total += len(rows)
            print(f"{label + ' file':14s}: {path.relative_to(ROOT) if path.is_relative_to(ROOT) else path} "
                  f"-- {len(rows)} rows")
            for n, row in enumerate(rows[:5], 1):
                if "text" not in row or "text_pair" not in row:
                    problems.append(f"{label} row {n}: missing 'text'/'text_pair'")
                    break
                if not 0.0 <= float(row.get("label", -1)) <= 1.0:
                    problems.append(f"{label} row {n}: label "
                                    f"{row.get('label')} is outside [0, 1]")
                    break
        else:
            print(f"{label + ' file':14s}: MISSING ({path})")
            problems.append(f"{label} file not found: {path} "
                            "(run: python AI/discriminator/train.py build "
                            "--stage both)")

    gate = int(cfg.get("min_samples", 50))
    if total < gate:
        problems.append(f"{total} sample(s), gate requires {gate}")

    out = output_dir(cfg)
    try:
        out.mkdir(parents=True, exist_ok=True)
        probe = out / ".write_test"
        probe.write_text("x", encoding="utf-8")
        probe.unlink()
        print(f"output dir    : {out} (writable)")
    except OSError as exc:
        problems.append(f"output dir not writable: {exc}")

    libs = []
    for mod, why in (("torch", "model loading and the training loop"),
                     ("transformers", "model and tokenizer"),
                     ("accelerate", "the Trainer"),
                     ("peft", "LoRA mode only")):
        try:
            __import__(mod)
        except ImportError:
            libs.append(f"{mod} -- {why}")
    if libs:
        print("\nmissing libraries:")
        for entry in libs:
            print(f"  - {entry}")
    else:
        print("\nall training libraries import cleanly")

    if problems:
        print("\n== DRY RUN: NOT READY ==")
        for p in problems:
            print(f"  - {p}")
        return 1
    print("\n== DRY RUN: READY ==")
    return 0


# ------------------------------------------------------------------ entry
def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Train the Sammonic discriminator (ModernBERT scalar scorer).")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("build", help="build the training pairs")
    p.add_argument("--stage", choices=["1", "2", "both"], default="both")
    p.add_argument("--config", default=str(DEFAULT_CONFIG))
    p.add_argument("--dry-run", action="store_true")

    p = sub.add_parser("train", help="fine-tune the discriminator")
    p.add_argument("--config", default=str(DEFAULT_CONFIG))
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--resume", default=None)
    p.add_argument("--force-gpu", action="store_true",
                   help="take the card even if something else is using it "
                        "(the lease still serializes Sammonic jobs)")
    p.add_argument("--lock-timeout", type=float, default=0.0,
                   help="seconds to wait for the GPU lease (0 = fail now)")

    args = ap.parse_args(argv)
    try:
        if args.cmd == "build":
            return cmd_build(args)
        if args.dry_run:
            note(f"root: {ROOT}")
            return dry_run(args)
        return train(args)
    except TrainingError as exc:
        print(f"\nTRAINING REFUSED: {exc}", file=sys.stderr, flush=True)
        return 2
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr, flush=True)
        return 130


if __name__ == "__main__":
    sys.exit(main())
