# -*- coding: utf-8 -*-
"""
4-bit QLoRA fine-tuning for the Sammonic script-writer.

    python AI/training/train_qlora.py --config AI/training/config.yaml
    python AI/training/train_qlora.py --dry-run

Two properties this file exists to guarantee:

1. **`--dry-run` is real.** The heavy imports (torch, transformers, peft,
   bitsandbytes, trl) happen inside functions, so on a machine where they are
   missing the dry run still verifies the config, the dataset shape, every
   assistant turn against the linter, the dataset gate, and the output paths,
   and reports exactly which libraries a real run would need. A training
   script you cannot check before spending an hour of GPU is a trap.
2. **The dataset gate is enforced here, before the GPU is touched.** Below
   `min_scripts`, the run refuses. The point is not tokens; it is that a
   handful of scripts gets memorized instead of generalized.

Progress is emitted as `@@PROGRESS {...}` / `@@RESULT {...}` lines, which
`AI/sidecar_server.py` parses. Human-readable output stays in the plain
print() lines.
"""

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import yaml

# This file is three levels below the project root (AI/training/train_qlora.py),
# so the root is three parents up -- one more than the sidecar or the ctypes
# bridge, which sit directly under AI/.
ROOT = Path(os.environ.get("SAMMONIC_ROOT") or
            str(Path(__file__).resolve().parent.parent.parent))
sys.path.insert(0, str(ROOT))

# The linter is imported eagerly but is pure stdlib, so it is safe here and
# the dry run can use it to audit the dataset before any heavy import.
from AI.datapipeline.build_dataset import (  # noqa: E402
    SYSTEM_PROMPT, lint_paragraphs, extract_section, validate_memory_block,
)

# The cross-process GPU lease. A training run holds 2.78 GB of a 6 GB card
# for hours; without a lease, two runs (or a run and a server) collide and
# the loser OOMs with no explanation. See AI/gpu_lock.py.
from AI.gpu_lock import GpuBusy, GpuLease, NEED_G_LORA_MB  # noqa: E402

DEFAULT_CONFIG = ROOT / "AI" / "training" / "config.yaml"


# ------------------------------------------------------------------ output
def emit_progress(payload):
    print("@@PROGRESS " + json.dumps(payload), flush=True)


def emit_result(payload):
    print("@@RESULT " + json.dumps(payload), flush=True)


def note(message):
    print(f"[train] {message}", flush=True)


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
    required = ("base_model", "dataset_dir", "min_scripts",
               "max_seq_length", "lora_r", "lora_alpha",
               "per_device_train_batch_size", "gradient_accumulation_steps")
    missing = [k for k in required if k not in cfg]
    if missing:
        raise TrainingError(f"config is missing required keys: {', '.join(missing)}")
    # The resolved path travels with the config so that the run metadata can
    # name the config that produced it, even after the caller has moved on.
    cfg["_config_path"] = str(path)
    return cfg


def resolve(cfg, key, default=None):
    value = cfg.get(key, default)
    if value is None:
        raise TrainingError(f"config key '{key}' has no value")
    return value


def dataset_paths(cfg):
    ds = Path(resolve(cfg, "dataset_dir"))
    if not ds.is_absolute():
        ds = ROOT / ds
    return ds / resolve(cfg, "train_file", "train.jsonl"), \
           ds / resolve(cfg, "val_file", "val.jsonl"), ds


# ------------------------------------------------------------------ dataset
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


def dataset_digest(paths):
    """Stable hash of the training data, recorded in run_meta.json so two runs
    on different data are distinguishable after the fact."""
    h = hashlib.sha256()
    for p in sorted(paths):
        if not p.exists():
            continue
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                h.update(chunk)
    return h.hexdigest()[:16]


def audit_dataset(rows):
    """Shape and content audit, independent of the training stack.

    Returns (samples, problems). Problems are things that must stop a real
    run: an assistant turn that the linter rejects, or a turn that is
    obviously truncated, means the dataset builder and this script disagree
    and training on it would teach the model to violate its own contract.

    IDENTITY ROWS ARE NOT LINTED AS SCRIPTS
    ----------------------------------------
    A sample whose `kind` is "identity" is a question-and-answer exchange
    ("Who are you?" -> "I am Sammonic, ..."), not a script section. An
    identity answer is ONE short paragraph, so it fails every script rule:
    "fewer than 2 paragraphs", "para 1 under 150 chars", "no sound tags".

    Linting it anyway would reject the very rows that teach the model its
    name. So identity rows are audited for SHAPE only -- a system turn, a
    user turn, a non-empty assistant turn -- and the script linter is
    applied to everything else.

    The `kind` field defaults to "script" when it is absent, because a
    dataset built before this field existed is all script rows and must
    still audit as such. An UNKNOWN kind is a problem, not a silent
    pass: a typo in the builder should not quietly skip the linter.
    """
    samples, problems = 0, []
    for i, row in enumerate(rows):
        msgs = row.get("messages") if isinstance(row, dict) else None
        if not isinstance(msgs, list) or not msgs:
            problems.append(f"sample {i}: no messages array")
            continue
        roles = [m.get("role") for m in msgs if isinstance(m, dict)]
        if "assistant" not in roles:
            problems.append(f"sample {i}: no assistant turn")
            continue
        if "system" not in roles:
            problems.append(f"sample {i}: no system turn (format contract missing)")
        if "user" not in roles:
            problems.append(f"sample {i}: no user turn")
        text = next(m["content"] for m in msgs
                    if isinstance(m, dict) and m.get("role") == "assistant")
        if not isinstance(text, str) or not text.strip():
            problems.append(f"sample {i}: empty assistant content")
            continue

        kind = row.get("kind", "script") if isinstance(row, dict) else "script"
        if kind == "identity":
            # Shape only. See the docstring.
            samples += 1
            continue
        if kind == "memory_script":
            samples += 1
            mem_problems = validate_memory_block(text)
            section = extract_section(text)
            if section is None:
                problems.append(f"sample {i}: memory_script assistant turn has no <section> block")
                continue
            problems.extend(f"sample {i}: {p}" for p in mem_problems)
            lint = lint_paragraphs(section)
            hard = [p for p in lint if not p.startswith(("para ", "no sound tags"))]
            if hard:
                problems.append(f"sample {i}: section fails the linter: {hard[:3]}")
            continue
        if kind != "script":
            problems.append(f"sample {i}: unknown kind {kind!r} "
                            "(expected 'script', 'memory_script' or 'identity')")
            continue

        samples += 1
        lint = lint_paragraphs(text)
        hard = [p for p in lint if not p.startswith(("para ", "no sound tags"))]
        if hard:
            problems.append(f"sample {i}: assistant turn fails the linter: {hard[:3]}")
    return samples, problems


def count_source_scripts(ds_dir):
    raw = ds_dir / "raw"
    if not raw.is_dir():
        return 0
    return len([p for p in raw.glob("*.txt") if p.is_file()])


def check_gate(cfg, samples, source_scripts):
    gate_scripts = int(resolve(cfg, "min_scripts", 30))
    gate_samples = int(resolve(cfg, "min_samples", 0))
    reasons = []
    if source_scripts < gate_scripts:
        reasons.append(
            f"only {source_scripts} script(s) in dataset/raw, gate requires {gate_scripts}; "
            f"add {gate_scripts - source_scripts} more before training or the model "
            f"memorizes this handful instead of learning the format")
    if samples < gate_samples:
        reasons.append(f"{samples} sample(s) in train+val, gate requires {gate_samples}")
    return reasons


# ------------------------------------------------------------------ dry run
def missing_libraries():
    wanted = {
        "torch": "model loading and training loop",
        "transformers": "model and tokenizer",
        "peft": "LoRA adapters",
        "bitsandbytes": "4-bit quantization and paged optimizers",
        "datasets": "dataset streaming (only if train_file is not local JSONL)",
    }
    missing = []
    for mod, why in wanted.items():
        try:
            __import__(mod)
        except ImportError:
            missing.append(f"{mod} -- {why}")
    return missing


def dry_run(config_path):
    print("== DRY RUN (no GPU, no weights loaded) ==")
    problems = []
    cfg = load_config(config_path)
    print(f"config        : {config_path}")
    model = cfg.get("base_model", "")
    print(f"base_model    : {model}")

    if not model or "/" not in model:
        problems.append(f"base_model looks malformed: {model!r}")
    else:
        owner, name = model.split("/", 1)
        if not name.strip():
            problems.append("base_model has an empty model name after '/'")

    train_path, val_path, ds_dir = dataset_paths(cfg)
    total_samples, scripts = 0, 0
    for label, path in (("train", train_path), ("val", val_path)):
        if path.exists():
            rows = read_jsonl(path)
            n, probs = audit_dataset(rows)
            total_samples += n
            print(f"{label + ' file':14s}: {path.relative_to(ROOT)} -- {n} samples")
            problems.extend(f"{label}: {p}" for p in probs)
        else:
            print(f"{label + ' file':14s}: MISSING ({path})")
            problems.append(f"{label} file not found: {path}")

    scripts = count_source_scripts(ds_dir)
    print(f"raw scripts   : {scripts} (gate {cfg.get('min_scripts', 30)})")
    problems.extend(check_gate(cfg, total_samples, scripts))

    # Output paths must be writable or the run dies after hours of work.
    out = Path(resolve(cfg, "output_dir", "AI/model/adapters"))
    if not out.is_absolute():
        out = ROOT / out
    try:
        out.mkdir(parents=True, exist_ok=True)
        probe = out / ".write_test"
        probe.write_text("x", encoding="utf-8")
        probe.unlink()
        print(f"adapter out   : {out} (writable)")
    except OSError as exc:
        problems.append(f"output dir not writable: {exc}")

    events = Path(resolve(cfg, "events_file", "AI/training/events.jsonl"))
    if not events.is_absolute():
        events = ROOT / events
    try:
        events.parent.mkdir(parents=True, exist_ok=True)
        print(f"events file   : {events}")
    except OSError as exc:
        problems.append(f"events dir not writable: {exc}")

    seq = int(resolve(cfg, "max_seq_length", 2048))
    bs = int(resolve(cfg, "per_device_train_batch_size", 1))
    acc = int(resolve(cfg, "gradient_accumulation_steps", 16))
    epochs = int(resolve(cfg, "num_train_epochs", 2))
    steps = max(1, total_samples) * epochs // max(1, bs * acc)
    print(f"plan          : {total_samples} samples x {epochs} epochs, "
          f"batch {bs}x{acc}, seq {seq} -> ~{steps} optimizer steps")

    libs = missing_libraries()
    if libs:
        print("\nmissing libraries (install before a real run):")
        for entry in libs:
            print("  -", entry)
    else:
        print("\nall training libraries import cleanly")

    if problems:
        print("\n== DRY RUN: NOT READY ==")
        for p in problems:
            print("  -", p)
        return 1

    if libs:
        print("\n== DRY RUN: READY (config + data OK; install libraries to train) ==")
    else:
        print("\n== DRY RUN: READY (config, data, and libraries all OK) ==")
    return 0


# ------------------------------------------------------------------ training
def train(config_path, resume=None, force_gpu=False, lock_timeout=0.0):
    """The real run: validate, claim the card, train, release the card.

    The card is claimed in THIS function and released in a `finally`, so
    every path out -- success, failure, Ctrl-C -- gives the card back. A
    lease that leaks on the error path is worse than no lease at all: it
    blocks every later run until somebody notices and deletes a file.
    """
    cfg = load_config(config_path)
    train_path, val_path, ds_dir = dataset_paths(cfg)

    note(f"base model: {cfg.get('base_model')}")

    train_rows = read_jsonl(train_path) if train_path.exists() else []
    val_rows = read_jsonl(val_path) if val_path.exists() else []
    if not train_rows:
        raise TrainingError(f"no training data in {train_path}; run "
                            f"python AI/datapipeline/build_dataset.py first")

    samples, problems = audit_dataset(train_rows + val_rows)
    problems.extend(check_gate(cfg, samples, count_source_scripts(ds_dir)))
    if problems:
        raise TrainingError("dataset rejected:\n  " + "\n  ".join(problems))
    note(f"dataset accepted: {len(train_rows)} train, {len(val_rows)} val, "
         f"{count_source_scripts(ds_dir)} source scripts")

    # ---- CLAIM THE CARD ----------------------------------------------
    # A QLoRA run takes 2.78 GB of a 6 GB card and holds it for the whole
    # run -- hours. If something else is using the card, the failure does
    # not come cleanly: it is an OOM partway through, or a run so slow that
    # it looks hung.
    #
    # The lease is taken BEFORE the weights are loaded, so the check is
    # cheap and the answer arrives in a second rather than after a
    # three-minute model load. See AI/gpu_lock.py.
    lease = GpuLease("train", owner="train_qlora",
                     force=force_gpu, timeout=lock_timeout,
                     need_mb=NEED_G_LORA_MB)
    try:
        lease.acquire()
    except GpuBusy as exc:
        raise TrainingError(f"cannot start training: {exc}") from exc
    note(f"GPU lease acquired ({lease.owner})")
    try:
        return _train_impl(cfg, train_path, val_path, ds_dir, resume)
    finally:
        # Every exit path releases the card. See the docstring.
        lease.release()
        note("GPU lease released")


def tokenize_with_mask(tokenizer, row, max_len):
    """Tokenize one chat row with completion-only labels.

    Returns input_ids/labels capped at `max_len`, plus `full_length` (the
    untruncated length). The caller filters on `full_length`: truncating an
    overlong row would silently chop the end of the assistant turn -- the
    part that is actually supervised -- which is why overlong rows are
    dropped instead of truncated.
    """
    msgs = [m for m in row["messages"] if isinstance(m, dict)]
    full = tokenizer.apply_chat_template(msgs, tokenize=False,
                                         add_generation_prompt=False)
    ids = tokenizer(full, add_special_tokens=False)["input_ids"]

    assistant_text = next((m.get("content", "") for m in msgs
                           if m.get("role") == "assistant"), None)
    labels = [-100] * len(ids)
    if assistant_text:
        a_ids = tokenizer(assistant_text, add_special_tokens=False)["input_ids"]
        span = len(a_ids)
        n, m = len(ids), len(a_ids)
        # Locate the assistant tokens as a contiguous run inside the full
        # rendering; the chat template wraps them, so it is a substring, not
        # necessarily at the end.
        for start in range(n - m + 1):
            if ids[start:start + m] == a_ids:
                labels[start:start + m] = a_ids
                break
        else:
            # Fallback: mask the last `m` tokens, which is where an assistant
            # turn lands in every chat template in this family.
            if m <= n:
                labels[n - m:n] = a_ids
    return {"input_ids": ids[:max_len], "labels": labels[:max_len],
            "full_length": len(ids)}


def _train_impl(cfg, train_path, val_path, ds_dir, resume):
    """The part that needs the GPU. Called with the card already claimed."""
    config_path = resolve(cfg, "_config_path", DEFAULT_CONFIG)
    model_id = cfg.get("base_model")

    # ---- imports the dry run does not need ---------------------------
    try:
        import torch
        from datasets import Dataset
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        from transformers import (AutoModelForCausalLM, AutoTokenizer,
                                   BitsAndBytesConfig, DataCollatorForSeq2Seq,
                                   Trainer, TrainingArguments)
    except ImportError as exc:
        raise TrainingError(
            f"missing training dependency: {exc}. Install peft, bitsandbytes, "
            f"accelerate, and datasets, then re-run.") from exc

    model_id = cfg.get("base_model")
    attn_impl = "sdpa" if torch.cuda.is_available() else "eager"
    config_path = cfg.get("_config_path", DEFAULT_CONFIG)

    # bf16 on Ampere+; fp16 on Turing (Colab's free T4 does not support bf16).
    # If bf16 is requested on a card that cannot do it, fall back to fp16 so
    # mixed precision matches the 4-bit compute dtype instead of silently
    # running an fp16 dequant against fp32 LoRA weights.
    use_bf16 = bool(cfg.get("bf16", True))
    use_fp16 = bool(cfg.get("fp16", False))
    if use_bf16 and torch.cuda.is_available() and not torch.cuda.is_bf16_supported():
        note("bf16 requested but this GPU does not support it; using fp16")
        use_bf16, use_fp16 = False, True
    if use_bf16 and use_fp16:
        use_fp16 = False
    if not use_bf16 and not use_fp16 and torch.cuda.is_available():
        note("neither bf16 nor fp16 enabled; defaulting to fp16 mixed precision")
        use_fp16 = True
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16

    note(f"loading {model_id} (4-bit NF4, attn={attn_impl}, dtype={compute_dtype})")
    bnb = BitsAndBytesConfig(
        load_in_4bit=bool(cfg.get("load_in_4bit", True)),
        bnb_4bit_quant_type=cfg.get("bnb_4bit_quant_type", "nf4"),
        bnb_4bit_use_double_quant=bool(cfg.get("bnb_4bit_use_double_quant", True)),
        bnb_4bit_compute_dtype=compute_dtype,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    if tokenizer.pad_token is None:
        # Without a pad token the batched collator cannot distinguish padding
        # from content, and the loss would be computed over padding positions.
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_id, quantization_config=bnb,
        torch_dtype=compute_dtype,
        attn_implementation=attn_impl,
        local_files_only=True,
        use_kernels=False,
    )
    # No device_map="auto". On a single GPU it makes accelerate plan a device
    # map that does not exist, which reports the impossible "12.24 GiB allocated
    # on a 6 GiB card" and OOMs models that plainly fit. Load, then move.
    model = model.to("cuda" if torch.cuda.is_available() else "cpu")
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    # Gradient checkpointing only saves memory with the KV cache disabled.
    # Left at its default True, transformers warns and keeps every intermediate
    # anyway, so checkpointing silently does nothing -- and a run that looks
    # correctly configured OOMs for a reason nothing in the log points at.
    model.config.use_cache = False
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()

    lora = LoraConfig(
        r=int(resolve(cfg, "lora_r", 32)),
        lora_alpha=int(resolve(cfg, "lora_alpha", 64)),
        lora_dropout=float(cfg.get("lora_dropout", 0.05)),
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=list(resolve(cfg, "lora_target_modules",
                                    ["q_proj", "k_proj", "v_proj", "o_proj",
                                     "gate_proj", "up_proj", "down_proj"])),
    )
    model = get_peft_model(model, lora)
    # The trainable-parameter report is the cheapest way to see that the LoRA
    # adapters are actually attached. Without it a mis-typed target_modules
    # silently trains nothing, or trains the entire frozen base.
    model.print_trainable_parameters()

    # ---- data ---------------------------------------------------------
    train_rows = read_jsonl(train_path) if train_path.exists() else []
    val_rows = read_jsonl(val_path) if val_path.exists() else []
    if not train_rows:
        raise TrainingError(f"no training data in {train_path}")
    ds = Dataset.from_list(train_rows).train_test_split(
        test_size=0.1, seed=int(cfg.get("seed", 42))) if not val_rows else None
    if val_rows:
        train_ds = Dataset.from_list(train_rows)
        val_ds = Dataset.from_list(val_rows)
    else:
        train_ds, val_ds = ds["train"], ds["test"]

    run_name = cfg.get("run_name") or f"run_{time.strftime('%Y%m%d_%H%M%S')}"
    out_dir = Path(resolve(cfg, "output_dir", "AI/model/adapters"))
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    run_dir = out_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    events_path = Path(resolve(cfg, "events_file", "AI/training/events.jsonl"))
    if not events_path.is_absolute():
        events_path = ROOT / events_path
    events_path.parent.mkdir(parents=True, exist_ok=True)

    bs = int(resolve(cfg, "per_device_train_batch_size", 1))
    acc = int(resolve(cfg, "gradient_accumulation_steps", 16))
    epochs = int(resolve(cfg, "num_train_epochs", 2))
    eff = bs * acc
    total_steps = max(1, len(train_ds) * epochs // max(1, eff))

    args = TrainingArguments(
        output_dir=str(run_dir),
        num_train_epochs=epochs,
        per_device_train_batch_size=bs,
        gradient_accumulation_steps=acc,
        learning_rate=float(resolve(cfg, "learning_rate", 1.0e-4)),
        lr_scheduler_type=cfg.get("lr_scheduler_type", "cosine"),
        weight_decay=float(cfg.get("weight_decay", 0.01)),
        max_grad_norm=float(cfg.get("max_grad_norm", 1.0)),
        optim=cfg.get("optim", "paged_adamw_8bit"),
        gradient_checkpointing=bool(cfg.get("gradient_checkpointing", True)),
        bf16=use_bf16,
        fp16=use_fp16,
        logging_steps=int(cfg.get("logging_steps", 5)),
        save_strategy=cfg.get("save_strategy", "epoch"),
        report_to="none",
        run_name=run_name,
        eval_strategy="no",
        remove_unused_columns=False,
    )

    # Completion-only loss. Rather than trust a collator whose masking
    # conventions differ across library versions, render the conversation
    # with the model's own chat template, tokenize it once, then mask every
    # token outside the assistant span. Training on the instruction as well
    # teaches the model to re-emit instructions it is never asked for at
    # inference time, so this masking is a correctness requirement, not a
    # refinement.
    #
    # tokenize_with_mask returns the UNTRUNCATED length as `full_length`;
    # the filter below uses that, because filtering on the already-truncated
    # input_ids would never drop anything and overlong rows would silently
    # lose the end of the assistant turn (or all of it).
    max_len = int(resolve(cfg, "max_seq_length", 2048))
    note(f"tokenizing {len(train_ds)} samples (completion-only loss, max_len={max_len})")
    train_ds = train_ds.map(lambda row: tokenize_with_mask(tokenizer, row, max_len))
    if val_rows:
        val_ds = val_ds.map(lambda row: tokenize_with_mask(tokenizer, row, max_len))

    # Drop overlong rows instead of truncating them. Truncating the assistant
    # turn corrupts the supervision; dropping overlong rows is cheaper than
    # training them wrong.
    before_train = len(train_ds)
    train_ds = train_ds.filter(lambda row: row["full_length"] <= max_len)
    dropped_train = before_train - len(train_ds)
    note(f"train rows kept: {len(train_ds)}/{before_train} "
         f"(dropped {dropped_train} over {max_len} tokens)")
    if not len(train_ds):
        raise TrainingError(
            f"no training rows fit max_seq_length={max_len} "
            f"(all {before_train} were overlong); raise max_seq_length")

    eval_ds = None
    if val_rows:
        before_val = len(val_ds)
        val_ds = val_ds.filter(lambda row: row["full_length"] <= max_len)
        dropped_val = before_val - len(val_ds)
        note(f"val rows kept: {len(val_ds)}/{before_val} "
             f"(dropped {dropped_val} over {max_len} tokens)")
        if len(val_ds):
            eval_ds = val_ds

    # Keep ONLY the columns the model consumes. Provenance columns are
    # strings/ints (e.g. "kind", "recent_chars"); with remove_unused_columns
    # False a leftover column reaches the collator and then the model as an
    # unexpected keyword argument.
    keep_cols = ("input_ids", "labels")
    drop_train = [c for c in train_ds.column_names if c not in keep_cols]
    if drop_train:
        train_ds = train_ds.remove_columns(drop_train)
    if eval_ds is not None:
        drop_val = [c for c in eval_ds.column_names if c not in keep_cols]
        if drop_val:
            eval_ds = eval_ds.remove_columns(drop_val)
    note(f"training columns: {train_ds.column_names}")

    collator = DataCollatorForSeq2Seq(
        tokenizer, padding=True, pad_to_multiple_of=8,
        label_pad_token_id=-100, return_tensors="pt")

    args.eval_strategy = "epoch" if eval_ds is not None else "no"
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=collator,
    )

    note("training -- this is the part that needs the GPU")
    result = trainer.train(resume_from_checkpoint=resume)
    trainer.save_model(str(run_dir))
    tokenizer.save_pretrained(str(run_dir))

    meta = {
        "run_name": run_name,
        "base_model": model_id,
        "config": str(config_path),
        "samples": len(train_ds),
        "val_samples": len(eval_ds) if eval_ds is not None else 0,
        "source_scripts": count_source_scripts(ds_dir),
        "dataset_sha": dataset_digest([train_path, val_path]) if train_path.exists() else "",
        "hyperparameters": {
            "lora_r": int(resolve(cfg, "lora_r", 32)),
            "lora_alpha": int(resolve(cfg, "lora_alpha", 64)),
            "learning_rate": float(resolve(cfg, "learning_rate", 1.0e-4)),
            "epochs": epochs, "batch": bs, "accum": acc,
            "max_seq_length": int(resolve(cfg, "max_seq_length", 2048)),
        },
        "final_loss": result.training_loss,
        "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with (run_dir / "run_meta.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    with events_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"event": "complete", **meta}) + "\n")

    emit_result({
        "adapter": str(run_dir),
        "final_loss": result.training_loss,
        "samples": len(train_ds),
        "config": str(config_path),
        "base_model": model_id,
    })
    note(f"adapter written to {run_dir}")
    return 0


# ------------------------------------------------------------------ entry
def main(argv=None):
    ap = argparse.ArgumentParser(
        description="4-bit QLoRA fine-tuning for the Sammonic script-writer.")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG),
                    help="path to config.yaml (default: AI/training/config.yaml)")
    ap.add_argument("--dry-run", action="store_true",
                    help="verify config, dataset, gate, paths, and libraries "
                         "without loading weights or touching the GPU")
    ap.add_argument("--resume", default=None,
                    help="adapter directory (or checkpoint) to resume from")
    ap.add_argument("--force-gpu", action="store_true",
                    help="take the card even if something else is using it "
                         "(the lease still serializes Sammonic jobs)")
    ap.add_argument("--lock-timeout", type=float, default=0.0,
                    help="seconds to wait for the GPU lease (0 = fail now)")
    args = ap.parse_args(argv)

    try:
        if args.dry_run:
            note(f"root: {ROOT}")
            return dry_run(args.config)
        return train(args.config, args.resume,
                     force_gpu=args.force_gpu,
                     lock_timeout=args.lock_timeout)
    except TrainingError as exc:
        print(f"\nTRAINING REFUSED: {exc}", file=sys.stderr, flush=True)
        return 2
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr, flush=True)
        return 130


if __name__ == "__main__":
    sys.exit(main())