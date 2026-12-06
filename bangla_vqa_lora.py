# %% [markdown]
# # Bangla VQA (A–E) — Qwen3.5 VLM + LoRA fine-tune + option-rotation TTA
#
# Pipeline
# 1. Load an open-weight VLM (default `Qwen/Qwen3.5-4B`, swap via `MODEL_ID`).
# 2. Score each question by the logits of the next token over the letters A–E (no generation).
# 3. LoRA fine-tune on train.jsonl with a 5-way cross-entropy over those letter logits.
#    Options are randomly shuffled every time an example is seen, so the model learns content, not position.
# 4. Test-time augmentation: ask each question 5 times with the options cyclically rotated
#    (every option appears once in every slot), map scores back to the original options, average.
#    This cancels the model's letter/position bias.
# 5. Write submission.csv plus probs_<RUN_TAG>.csv (per-option probabilities) so several runs/models
#    can be ensembled later (last cell).
#
# Everything runs locally in the notebook. Attach the model as a Kaggle Model/Dataset and set
# LOCAL_MODEL_DIR to run with internet off.

# %%
MODEL_ID = "Qwen/Qwen3.5-9B"      # 0.8B / 2B / 4B / 9B all work; bigger = better but slower
MODEL_REVISION = None             # pin a commit hash for reproducibility
LOCAL_MODEL_DIR = None            # e.g. "/kaggle/input/qwen3.5-4b/transformers/default/1" (offline)
WHEELS_DIR = None                 # dir with transformers/peft wheels for offline pip install

DO_TRAIN = True                   # False = zero-shot only
TRAIN_ON_FULL = False             # False: hold out VAL_FRACTION to measure accuracy; True: train on all
VAL_FRACTION = 0.12
SPLIT = "eval300"                 # "eval300": hold out the pipeline's 300 eval questions (V1's 100 + 200 fresh,
                                  #   same as test2h_cascade_qwen / gemma31b_dora_train) | "random": VAL_FRACTION
EVAL_ZERO_SHOT = True             # score the holdout before training to see the gain
LOAD_ADAPTER_DIR = None           # path to a saved LoRA adapter -> skips training

EPOCHS = 2
LR = 1e-4
WARMUP_RATIO = 0.05
TRAIN_BATCH = 2
GRAD_ACCUM = 4                    # effective batch = TRAIN_BATCH * GRAD_ACCUM
LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05

MAX_IMAGE_SIDE = 640              # higher helps Bangla OCR questions, costs memory/time
INFER_BATCH = 4
TTA_SHIFTS = 1                    # 1..5 cyclic option rotations; keep equal to QWEN_SHIFTS in test2h so its weight applies
SEED = 42
RUN_TAG = "qwen35_4b_lora"
ENSEMBLE_PROBS = True             # also average with any probs_*.csv found under /kaggle/input

# %%
import csv
import json
import math
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

LETTERS = "ABCDE"
INPUT = Path("/kaggle/input")
OUTPUT = Path("/kaggle/working")
OUTPUT.mkdir(parents=True, exist_ok=True)
random.seed(SEED)
np.random.seed(SEED)


def load_jsonl(path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


roots = [
    p.parent for p in INPUT.rglob("sample_submission.csv")
    if (p.parent / "train.jsonl").is_file() and (p.parent / "test.jsonl").is_file()
]
if len(roots) != 1:
    raise RuntimeError("Attach one copy of the competition data under Add Input.")
data = roots[0]
train_rows = load_jsonl(data / "train.jsonl")
test_rows = load_jsonl(data / "test.jsonl")
with (data / "sample_submission.csv").open(newline="", encoding="utf-8-sig") as handle:
    submission_ids = [row["id"] for row in csv.DictReader(handle)]
test_by_id = {row["id"]: row for row in test_rows}
assert set(submission_ids) == test_by_id.keys() and len(submission_ids) == len(test_rows)
assert all(len(r["options_bn"]) == 5 for r in train_rows + test_rows)
print(f"Loaded {len(train_rows):,} train and {len(test_rows):,} test questions from {data}")


def load_image(row):
    with Image.open(data / row["image"]) as file:
        file.seek(0)  # first frame for gif/webp animations
        image = ImageOps.exif_transpose(file).convert("RGB")
    image.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE), Image.Resampling.LANCZOS)
    if min(image.size) < 32:  # vision patching needs a minimum size
        image = image.resize((max(32, image.width), max(32, image.height)))
    return image


# %% Install & load model
pip = [sys.executable, "-m", "pip", "install", "-q"]
if WHEELS_DIR:
    pip += ["--no-index", "--find-links", WHEELS_DIR]
subprocess.run(pip + ["transformers==5.13.0", "peft==0.22.0"], check=True)

import torch
import torch.nn.functional as F
from transformers import AutoModelForImageTextToText, AutoProcessor, get_cosine_schedule_with_warmup

if not torch.cuda.is_available():
    raise RuntimeError("Enable a GPU accelerator.")
torch.manual_seed(SEED)

model_src = LOCAL_MODEL_DIR or MODEL_ID
rev = None if LOCAL_MODEL_DIR else MODEL_REVISION
processor = AutoProcessor.from_pretrained(model_src, revision=rev)
processor.tokenizer.padding_side = "left"
DTYPE = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
n_gpu = torch.cuda.device_count()
model = AutoModelForImageTextToText.from_pretrained(
    model_src, revision=rev, dtype=DTYPE, attn_implementation="sdpa",
    device_map="balanced" if n_gpu > 1 else {"": 0},
)
model.config.use_cache = False
FIRST_DEVICE = model.get_input_embeddings().weight.device
print(f"Model {model_src} on {n_gpu} GPU(s), dtype {DTYPE}")

letter_tokens = [processor.tokenizer.encode(c, add_special_tokens=False) for c in LETTERS]
assert all(len(t) == 1 for t in letter_tokens) and len({t[0] for t in letter_tokens}) == 5
LETTER_IDS = torch.tensor([t[0] for t in letter_tokens], device=FIRST_DEVICE)

INSTRUCTION = ("ছবি দেখে প্রশ্নটির সঠিক উত্তর বেছে নিন। "
               "শুধু উত্তরটির ইংরেজি অক্ষর (A, B, C, D বা E) লিখুন।")


def prompt_for(row, perm):
    """perm[j] = index of the original option shown in slot j."""
    options = "\n".join(f"{LETTERS[j]}. {row['options_bn'][i]}" for j, i in enumerate(perm))
    text = f"{INSTRUCTION}\n{row['question_bn']}\n{options}"
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text}]}]
    return processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )


def letter_logits(rows, perms):
    """Logits over the 5 slot letters, shape (batch, 5), float32."""
    inputs = processor(
        text=[prompt_for(r, p) for r, p in zip(rows, perms)],
        images=[load_image(r) for r in rows], padding=True, return_tensors="pt",
    ).to(FIRST_DEVICE)
    if "pixel_values" in inputs:
        inputs["pixel_values"] = inputs["pixel_values"].to(DTYPE)
    out = model(**inputs, logits_to_keep=1, use_cache=False)
    return out.logits[:, -1, :].float().index_select(1, LETTER_IDS.to(out.logits.device))


def cyclic_perms(n_shifts):
    return [[(k + j) % 5 for j in range(5)] for k in range(n_shifts)]


@torch.inference_mode()
def option_logprobs(rows, n_shifts=TTA_SHIFTS, batch_size=INFER_BATCH, log_every=500):
    """Average log-probs per ORIGINAL option over cyclic option rotations. Returns (n, 5)."""
    model.eval()
    jobs = [(i, p) for i in range(len(rows)) for p in cyclic_perms(n_shifts)]
    acc = np.zeros((len(rows), 5), dtype=np.float64)
    started = time.monotonic()
    for s in range(0, len(jobs), batch_size):
        chunk = jobs[s:s + batch_size]
        logp = torch.log_softmax(letter_logits([rows[i] for i, _ in chunk], [p for _, p in chunk]), -1)
        if not torch.isfinite(logp).all():
            raise RuntimeError("Non-finite scores (fp16 overflow?).")
        for (i, perm), lp in zip(chunk, logp.cpu().numpy()):
            acc[i, perm] += lp  # slot j holds original option perm[j]
        done = s + len(chunk)
        if done == len(jobs) or (done // batch_size) % max(1, log_every // batch_size) == 0:
            print(f"  scored {done:,}/{len(jobs):,} prompts ({time.monotonic() - started:.0f}s)", flush=True)
    return acc / n_shifts


def accuracy(rows, logprobs):
    gold = np.array([LETTERS.index(r["answer"]) for r in rows])
    return float((logprobs.argmax(1) == gold).mean())


# %% Train / validation split
rng = random.Random(SEED)
shuffled = train_rows[:]
rng.shuffle(shuffled)
if TRAIN_ON_FULL:
    fit_rows, val_rows = shuffled, []
elif SPLIT == "eval300":
    _r = np.random.default_rng(42)
    v100 = [train_rows[i]["id"] for i in _r.choice([i for i in range(len(train_rows)) if i != 0],
                                                   size=min(100, len(train_rows) - 1), replace=False)]
    rest = sorted(set(r["id"] for r in train_rows) - set(v100))
    fresh = [str(x) for x in np.random.default_rng(2027).choice(rest, size=min(200, len(rest)), replace=False)]
    held = v100 + fresh
    by_id = {r["id"]: r for r in train_rows}
    val_rows = [by_id[i] for i in held]
    fit_rows = [r for r in shuffled if r["id"] not in set(held)]
else:
    n_val = int(len(shuffled) * VAL_FRACTION)
    val_rows, fit_rows = shuffled[:n_val], shuffled[n_val:]
print(f"fit {len(fit_rows)}, val {len(val_rows)}")

if val_rows and EVAL_ZERO_SHOT:
    print("Zero-shot val acc (1 view):", accuracy(val_rows, option_logprobs(val_rows, n_shifts=1)))

# %% LoRA fine-tuning
from peft import LoraConfig, PeftModel, get_peft_model

LORA_TARGETS = (r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj"
                r"|in_proj_qkv|in_proj_z|out_proj)$")

if LOAD_ADAPTER_DIR:
    model = PeftModel.from_pretrained(model, LOAD_ADAPTER_DIR)
    print("Loaded adapter from", LOAD_ADAPTER_DIR)
elif DO_TRAIN:
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model = get_peft_model(model, LoraConfig(
        r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT,
        target_modules=LORA_TARGETS, bias="none",
    ))
    model.print_trainable_parameters()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
    steps_per_epoch = math.ceil(len(fit_rows) / (TRAIN_BATCH * GRAD_ACCUM))
    total_steps = steps_per_epoch * EPOCHS
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(WARMUP_RATIO * total_steps), total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=DTYPE == torch.float16)

    step, skipped = 0, 0
    started = time.monotonic()
    for epoch in range(EPOCHS):
        model.train()
        order = fit_rows[:]
        rng.shuffle(order)
        running, seen = 0.0, 0
        optimizer.zero_grad(set_to_none=True)
        batches = [order[i:i + TRAIN_BATCH] for i in range(0, len(order), TRAIN_BATCH)]
        for b, rows in enumerate(batches):
            perms = [rng.sample(range(5), 5) for _ in rows]
            # gold slot = position where the original answer was placed
            target = torch.tensor([p.index(LETTERS.index(r["answer"])) for r, p in zip(rows, perms)])
            logits = letter_logits(rows, perms)
            loss = F.cross_entropy(logits, target.to(logits.device))
            if not torch.isfinite(loss):
                skipped += 1
                continue
            scaler.scale(loss / GRAD_ACCUM).backward()
            running += loss.item() * len(rows)
            seen += len(rows)
            if (b + 1) % GRAD_ACCUM == 0 or b + 1 == len(batches):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                if step % 25 == 0:
                    print(f"epoch {epoch + 1} step {step}/{total_steps} loss {running / max(seen, 1):.4f} "
                          f"lr {scheduler.get_last_lr()[0]:.2e} ({time.monotonic() - started:.0f}s)", flush=True)
                    running, seen = 0.0, 0
        if val_rows:
            print(f"epoch {epoch + 1} val acc (1 view):",
                  accuracy(val_rows, option_logprobs(val_rows, n_shifts=1)))
    print(f"Training done in {time.monotonic() - started:.0f}s, skipped {skipped} non-finite batches")
    model.save_pretrained(OUTPUT / f"adapter_{RUN_TAG}")

if val_rows:
    val_lp = option_logprobs(val_rows)
    print(f"Final val acc with {TTA_SHIFTS}-view TTA:", accuracy(val_rows, val_lp))
    # same format as test2h_cascade_qwen's eval_scores.jsonl: attach this output there to reuse these scores
    vtag = "qwen_ft" if (DO_TRAIN or LOAD_ADAPTER_DIR) else "qwen"
    with (OUTPUT / "eval_scores_qwen.jsonl").open("w", encoding="utf-8") as handle:
        for r, lp in zip(val_rows, val_lp):
            handle.write(json.dumps({"id": r["id"], "tag": vtag, "L": [round(float(x), 4) for x in lp]}) + "\n")


# %% Predict test
def save_probs(path, ids, logprobs):
    probs = np.exp(logprobs - logprobs.max(1, keepdims=True))
    probs /= probs.sum(1, keepdims=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", *LETTERS])
        writer.writerows([i, *(f"{x:.6f}" for x in p)] for i, p in zip(ids, probs))


def write_submission(ids, logprobs, path=OUTPUT / "submission.csv"):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", "answer"])
        writer.writerows((i, LETTERS[k]) for i, k in zip(ids, logprobs.argmax(1)))
    print(f"Saved {len(ids):,} predictions to {path}")


ordered = [test_by_id[i] for i in submission_ids]
test_lp = option_logprobs(ordered)
save_probs(OUTPUT / f"probs_{RUN_TAG}.csv", submission_ids, test_lp)
write_submission(submission_ids, test_lp)
print("Predicted letter distribution:",
      {c: int((test_lp.argmax(1) == k).sum()) for k, c in enumerate(LETTERS)})

# %% Optional ensemble with probs_*.csv from earlier runs (attach their output as an input dataset)
if ENSEMBLE_PROBS:
    files = sorted(p for p in INPUT.rglob("probs_*.csv") if p.name != f"probs_{RUN_TAG}.csv")
    if files:
        total, count = test_lp.copy(), 1
        for f in files:
            with f.open(encoding="utf-8") as handle:
                table = {r["id"]: [float(r[c]) for c in LETTERS] for r in csv.DictReader(handle)}
            if set(table) != set(submission_ids):
                print("skip (ids mismatch):", f)
                continue
            total += np.log(np.clip(np.array([table[i] for i in submission_ids]), 1e-9, 1))
            count += 1
            print("ensembling", f)
        if count > 1:
            write_submission(submission_ids, total / count)
