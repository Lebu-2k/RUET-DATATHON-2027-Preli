# %% [markdown]
# # Fine-tune Gemma 4 31B on the training set: QDoRA (default) or QLoRA, on 2×T4
#
# **What this does.** The 31B is frozen in 4-bit; small trainable adapters are added to its language layers and
# trained on the training questions **minus the team's 596 held-out questions** (fold 0, the same split as the Qwen
# fine-tunes, the stacker and the routing simulation), plus extra questions from an attached, leak-checked set
# (`EXTRA_JSONL`, `EXTRA_PER_EPOCH` per epoch). The loss is the same thing we score at test time: cross-entropy over the five
# letter logits A–E at the answer position. Options are shuffled every time a question is seen, so the adapter learns
# content, not "the answer is usually A".
#
# **DoRA vs LoRA.** LoRA adds a low-rank update to each weight. DoRA (weight-decomposed LoRA) splits each weight
# into a *length* (magnitude) and a *direction*, trains the length directly and the direction with LoRA. Published
# results show it matching or beating LoRA at the same rank. On a 4-bit model it is slower, because every step
# un-compresses each adapted weight to compute its length. `ADAPTER = "lora"` switches to plain QLoRA.
#
# **Why fine-tune at all.** The 31B's remaining mistakes (after zoom tiles) are Bangladesh-specific recognition:
# fishing-net types, traditional games, buildings, singers' genres, which ministry runs a parade. Those entities recur
# in the 2,976 training questions, which is what an adapter can learn. Retrieval did not help (see the README).
#
# **Time.** Training stops automatically so that evaluation and saving fit in `TIME_BUDGET_H`. The first steps are
# timed and the notebook prints how much of an epoch fits. The adapter is saved every `SAVE_EVERY_MIN` minutes;
# attach this notebook's output to a new session to continue where it stopped.
#
# **Output.** `adapter/` (load it with `ADAPTER_DIR` in the submission notebook or `GEMMA_ADAPTER_DIR` in the
# 2-hour test), `train_log.csv`, `eval_scores.jsonl`, `finetune_report.json`.

# %% Settings
MODEL_SOURCE = "hf"             # "hf": download (Internet ON) | "kaggle": attached model (Internet OFF)
HF_MODEL_ID = "unsloth/gemma-4-31B-it-unsloth-bnb-4bit"
HF_CACHE_DIR = "/tmp/hf"
MODEL_DIR = None
ADAPTER = "lora"                # "lora" (faster) | "dora" (weight-decomposed LoRA; slower on a 4-bit model)
TARGETS = "attn"                # "attn": q,k,v,o projections | "all": + MLP (≈3× more trainable weights, slower)
LORA_R, LORA_ALPHA, LORA_DROPOUT = 16, 32, 0.05
LR = 1e-4
WARMUP_STEPS = 10
GRAD_ACCUM = 8                  # questions per optimizer step (one question per forward pass)
EPOCHS = 1
TRAIN_SOFT = 280                # image tokens while training (faster); inference later uses 560 / tiles
TIME_BUDGET_H = 11.5            # whole notebook (Kaggle limit 12 h)
TRAIN_MAX_H = None              # optional extra cap on training hours
EVAL_SPLIT = "fold0"            # "fold0": the team's 596 held-out questions (StratifiedKFold(5, shuffle, 42), fold 0)
                                # "v300": the older 300-question split (V1's 100 + 200 fresh)
EVAL_EXTRA = 200                # only for "v300"
EVAL_TAGS = ["full560"]         # adapter evaluated on the held-out questions; add "tiles280" if time allows
EVAL_BASE = False               # also score the base model (≈45 min for 596). The base first look is already in
                                # ckpt_31b_heldout.npz, so compare offline instead (see the end of the notebook)
# Extra training questions (e.g. the teammate's curated set AFTER our leak check). The first file name found under
# /kaggle/input is used; None = competition questions only. Rows: question_bn, options_bn (5), answer (letter),
# image_file (or image). Images are looked up under EXTRA_IMAGE_DIR, or found automatically.
EXTRA_JSONL = ["curated_external_vqa.jsonl", "extra_clean.jsonl", "clean_external_vqa.jsonl"]
EXTRA_IMAGE_DIR = None
EXTRA_PER_EPOCH = 2400          # extra questions mixed into each epoch (a fresh random sample every epoch)
SAVE_EVERY_MIN = 30
SEED = 42
MAX_MEMORY = {0: "12.5GiB", 1: "13.5GiB"}
CPU_OFFLOAD_GIB = 24
LIMIT_TRAIN = None              # e.g. 40 for a dry run
# Test-set answers for the stacker. Attach an earlier run's output (adapter/ + train_state.json + eval_scores.jsonl):
SCORE_ONLY = False              # True: no training, just load the attached adapter and score
SCORE_TEST = False              # True: also score the test questions (full image, 560 tokens, ≈ 5.4 h for 3,947).
                                # Writes gemma4-31b-ft-full560__test__bnsys__id__s0of1.npz + test_probs_gemma31b_ft.csv.
                                # Resumable: if the time runs out, attach this output and run again.
LIMIT_TEST = None               # e.g. 20 for a dry run

# %% Environment
import gc
import importlib.util
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path

RUN_START = time.time()
DEADLINE = RUN_START + TIME_BUDGET_H * 3600
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
if MODEL_SOURCE == "hf":
    os.environ["HF_HOME"] = HF_CACHE_DIR
    for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
        os.environ.pop(k, None)
    subprocess.run([sys.executable, "-m", "pip", "install", "-qU", "transformers>=5.17.0", "accelerate",
                    "bitsandbytes", "peft>=0.17", "hf_transfer"], check=False)
    if importlib.util.find_spec("hf_transfer"):
        os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
else:
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1")

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from PIL import Image, ImageOps
from tqdm.auto import tqdm
from transformers import AutoModelForImageTextToText, AutoProcessor

INPUT = Path(os.environ.get("KAGGLE_INPUT_DIR", "/kaggle/input"))
OUTPUT = Path(os.environ.get("KAGGLE_OUTPUT_DIR", "/kaggle/working"))
OUTPUT.mkdir(parents=True, exist_ok=True)
HAS_CUDA = torch.cuda.is_available()
N_GPU = torch.cuda.device_count() if HAS_CUDA else 0
DTYPE = torch.float16 if HAS_CUDA else torch.float32
if HAS_CUDA:
    torch.backends.cuda.enable_flash_sdp(False)
torch.manual_seed(SEED)
LETTERS = ["A", "B", "C", "D", "E"]
hours = lambda: (time.time() - RUN_START) / 3600
print(f"GPUs: {N_GPU} | adapter {ADAPTER} on {TARGETS} | budget {TIME_BUDGET_H} h")


def free_gpu():
    gc.collect()
    if HAS_CUDA:
        torch.cuda.empty_cache()


# %% Data and the held-out split (identical in every notebook of this pipeline)
def load_jsonl(path):
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


roots = [p.parent for p in INPUT.rglob("sample_submission.csv")
         if (p.parent / "train.jsonl").is_file() and (p.parent / "test.jsonl").is_file()]
if len(roots) != 1:
    raise RuntimeError(f"Expected one competition data folder under {INPUT}, found {roots}")
DATA = roots[0]
train_data = load_jsonl(DATA / "train.jsonl")
ROW = {r["id"]: r for r in train_data}
test_data = load_jsonl(DATA / "test.jsonl")[:LIMIT_TEST]


def fold0_split(train_data):
    """The team's held-out split: StratifiedKFold(5, shuffle=True, random_state=42) on the answer letter, file order,
    fold 0 (596 questions) — identical to qwen9b_dora_3080.py, the stacker and the routing simulation."""
    from sklearn.model_selection import StratifiedKFold
    y = np.array([LETTERS.index(r["answer"]) for r in train_data])
    _, va = next(iter(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(len(y)), y)))
    return [train_data[i]["id"] for i in sorted(va)]


def eval_split(train_data, n_extra):
    """V1's 100 validation ids (seed 42, row 0 excluded) + n_extra FRESH ids (seed 2027) from the rest."""
    rng = np.random.default_rng(42)
    v100 = [train_data[i]["id"] for i in rng.choice([i for i in range(len(train_data)) if i != 0],
                                                    size=min(100, len(train_data) - 1), replace=False)]
    rest = sorted(set(r["id"] for r in train_data) - set(v100))
    fresh = [str(x) for x in np.random.default_rng(2027).choice(rest, size=min(n_extra, len(rest)), replace=False)]
    return v100, fresh


if EVAL_SPLIT == "fold0":
    V100, FRESH = [], fold0_split(train_data)
else:
    V100, FRESH = eval_split(train_data, EVAL_EXTRA)
EVAL = V100 + FRESH
FIT = [r for r in train_data if r["id"] not in set(EVAL)][:LIMIT_TRAIN]
GOLD = {i: LETTERS.index(ROW[i]["answer"]) for i in EVAL}
print(f"train on {len(FIT)} competition questions, hold out {len(EVAL)} ({EVAL_SPLIT})")

# ---- extra questions
EXTRA = []
_extra_files = [p for name in (EXTRA_JSONL or []) for p in sorted(INPUT.rglob(name))]
if _extra_files:
    xf = _extra_files[0]
    if xf.name == "clean_external_vqa.jsonl":
        print("WARNING: using the extra set WITHOUT our leak check. Run image_lookalike_jepa.py --steps leak on it "
              "and attach the extra_clean.jsonl it writes instead.")
    raw = load_jsonl(xf)
    img_dir = Path(EXTRA_IMAGE_DIR) if EXTRA_IMAGE_DIR else None
    first = next((r.get("image_file") or r.get("image") for r in raw if (r.get("image_file") or r.get("image"))), None)
    if img_dir is None and first:
        hits = [h for h in INPUT.rglob(Path(str(first)).name)]
        img_dir = hits[0].parent if hits else None
        if hits and Path(str(first)).parent != Path("."):
            img_dir = hits[0].parents[len(Path(str(first)).parts) - 1]
    if img_dir is None:
        raise RuntimeError(f"Images for {xf.name} not found under {INPUT}: attach them or set EXTRA_IMAGE_DIR")
    for n, r in enumerate(raw):
        opts, ans = r.get("options_bn") or r.get("options"), str(r.get("answer", "")).strip().upper()
        img = r.get("image_file") or r.get("image")
        if not img or not isinstance(opts, list) or len(opts) != 5 or ans not in LETTERS:
            continue
        if not (img_dir / img).is_file():
            continue
        EXTRA.append({"id": f"ext_{n}", "image": str(img_dir / img), "question_bn": r.get("question_bn") or
                      r.get("question", ""), "options_bn": opts, "answer": ans})
    print(f"extra questions: {len(EXTRA)} usable from {xf} (images in {img_dir}); {EXTRA_PER_EPOCH} per epoch")
else:
    print("no extra questions attached: training on competition questions only")

LETTER_PREFIX = re.compile(r"^[A-Ea-e][\)\.\:\-]\s*")
clean_options = lambda row: [LETTER_PREFIX.sub("", str(o).strip()) for o in row["options_bn"]]


def load_image(row, max_side=2048):
    with Image.open(DATA / row["image"]) as im:
        im.seek(0)
        im = ImageOps.exif_transpose(im)
        if im.mode in ("P", "LA", "RGBA", "PA"):
            rgba = im.convert("RGBA")
            out = Image.new("RGB", rgba.size, (255, 255, 255))
            out.paste(rgba, mask=rgba.split()[3])
        else:
            out = im.convert("RGB")
    if max(out.size) > max_side:
        out.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    return out


# %% Model + V1's T4 fixes
def find_model():
    if MODEL_SOURCE == "hf":
        from huggingface_hub import snapshot_download
        token = None
        try:
            from kaggle_secrets import UserSecretsClient
            token = UserSecretsClient().get_secret("HF_TOKEN")
        except Exception:
            pass
        return Path(snapshot_download(HF_MODEL_ID, token=token, cache_dir=str(Path(HF_CACHE_DIR) / "hub"),
                                      allow_patterns=["*.json", "*.safetensors", "*.jinja", "*.model", "*.txt"]))
    if MODEL_DIR:
        return Path(MODEL_DIR)
    cands = sorted(c.parent for c in INPUT.rglob("config.json")
                   if '"gemma4"' in c.read_text(errors="ignore").replace(" ", ""))
    if not cands:
        raise RuntimeError("No Gemma 4 model attached; set MODEL_SOURCE='hf' or attach it.")
    cands.sort(key=lambda p: "31b" not in str(p).lower())
    return cands[0]


def fix_for_t4(model):
    """V1's repairs: wrongly-wrapped Linear4bit → nn.Linear, fp16 compute, bf16 → fp16 via CPU staging."""
    if not HAS_CUDA:
        return
    try:
        import bitsandbytes as bnb
        from accelerate.hooks import add_hook_to_module
    except ImportError:
        return
    for name, mod in list(model.named_modules()):
        if not isinstance(mod, bnb.nn.Linear4bit):
            continue
        if getattr(mod.weight, "quant_state", None) is not None:
            mod.compute_dtype = torch.float16
            mod.weight.quant_state.dtype = torch.float16
        elif mod.weight.ndim == 2 and mod.weight.is_floating_point():
            lin = torch.nn.Linear(mod.weight.shape[1], mod.weight.shape[0], bias=mod.bias is not None,
                                  device=mod.weight.device, dtype=torch.float16)
            with torch.no_grad():
                lin.weight.copy_(mod.weight.data.to(torch.float16))
                if mod.bias is not None:
                    lin.bias.copy_(mod.bias.data.to(torch.float16))
            if hasattr(mod, "_hf_hook"):
                add_hook_to_module(lin, mod._hf_hook)
            parent, child = name.rsplit(".", 1) if "." in name else ("", name)
            setattr(model.get_submodule(parent) if parent else model, child, lin)
    with torch.no_grad():
        for _, p in model.named_parameters():
            if p.dtype == torch.bfloat16:
                dev = p.device
                if p.numel() > 20_000_000:
                    tmp = p.data.to("cpu", dtype=torch.float16)
                    p.data = torch.empty(0, device=dev, dtype=torch.float16)
                    free_gpu()
                    p.data = tmp.to(dev)
                else:
                    p.data = p.data.to(torch.float16)
        for mod in model.modules():
            for k, buf in list(mod._buffers.items()):
                if buf is not None and buf.dtype == torch.bfloat16:
                    mod._buffers[k] = buf.to(torch.float16)
    free_gpu()


MODEL_PATH = find_model()
processor = AutoProcessor.from_pretrained(MODEL_PATH, local_files_only=True)
processor.tokenizer.padding_side = "left"
tok = processor.tokenizer
kw = dict(dtype=DTYPE, attn_implementation="sdpa", local_files_only=True)
if HAS_CUDA:
    kw.update(device_map="auto", max_memory={**{k: v for k, v in MAX_MEMORY.items() if k < N_GPU},
                                             "cpu": f"{CPU_OFFLOAD_GIB}GiB"})
model = AutoModelForImageTextToText.from_pretrained(MODEL_PATH, **kw)
fix_for_t4(model)
if HAS_CUDA and any(str(d) in ("cpu", "disk") for d in getattr(model, "hf_device_map", {}).values()):
    print("WARNING: part of the model is on the CPU — training will be very slow. Check that 2×T4 is selected.")
DEVICE = model.get_input_embeddings().weight.device
LETTER_IDS = [tok.encode(c, add_special_tokens=False) for c in LETTERS]
assert all(len(t) == 1 for t in LETTER_IDS) and len({t[0] for t in LETTER_IDS}) == 5, LETTER_IDS
LETTER_IDS = [t[0] for t in LETTER_IDS]
print(f"Model ready at {hours():.2f} h")

# %% Prompt: V1's, with the options in any order
SYSTEM = ("আপনি বাংলাদেশের সংস্কৃতি, সংবাদচিত্র, দৈনন্দিন জীবন, ইতিহাস এবং ছবি বিশ্লেষণে দক্ষ একজন সহায়ক। "
          "ছবিটি মনোযোগ দিয়ে দেখুন, ছবিতে কোনো বাংলা বা ইংরেজি লেখা বা সাইনবোর্ড থাকলে তা পড়ুন এবং "
          "পাঁচটি বিকল্পের (A, B, C, D, E) মধ্য থেকে শুধুমাত্র সঠিক উত্তরটির ইংরেজি অক্ষরটি (A, B, C, D বা E) নির্বাচন করুন।")
TILE_LABELS = ["পূর্ণ ছবি:", "উপরের বাঁ অংশ:", "উপরের ডান অংশ:", "নিচের বাঁ অংশ:", "নিচের ডান অংশ:"]
TILE_BOXES = [(0, 0, .55, .55), (.45, 0, 1, .55), (0, .45, .55, 1), (.45, .45, 1, 1)]
IDENTITY = (0, 1, 2, 3, 4)


def user_text(row, perm=IDENTITY):
    opts = clean_options(row)
    block = "\n".join(f"{l}) {opts[i]}" for l, i in zip(LETTERS, perm))
    return (f"প্রশ্ন: {row['question_bn'].strip()}\n\nবিকল্পসমূহ:\n{block}\n\n"
            "শুধুমাত্র সঠিক বিকল্পের ইংরেজি অক্ষরটি (A, B, C, D, বা E) লিখুন:")


def build(row, view, perm=IDENTITY):
    img = load_image(row)
    if view == "full":
        images, labels = [img], None
    else:
        w, h = img.size
        images = [img] + [img.crop((int(a * w), int(b * h), int(c * w), int(d * h))) for a, b, c, d in TILE_BOXES]
        labels = TILE_LABELS
    content = []
    for k in range(len(images)):
        if labels:
            content.append({"type": "text", "text": labels[k]})
        content.append({"type": "image"})
    content.append({"type": "text", "text": user_text(row, perm)})
    msgs = [{"role": "system", "content": [{"type": "text", "text": SYSTEM}]}, {"role": "user", "content": content}]
    prompt = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    if prompt.endswith("<|turn>model\n"):
        prompt += "<|channel>thought\n<channel|>"
    elif prompt.endswith("<|channel>thought\n"):
        prompt += "<channel|>"
    return prompt, images


def letter_logits(rows, view, soft, perms=None):
    perms = perms or [IDENTITY] * len(rows)
    built = [build(r, view, p) for r, p in zip(rows, perms)]
    enc = processor(text=[b[0] for b in built], images=[b[1] for b in built], padding=True, return_tensors="pt",
                    images_kwargs={"max_soft_tokens": soft})
    enc = {k: (v.to(DEVICE).to(DTYPE) if k.startswith("pixel_values") else v.to(DEVICE)) if torch.is_tensor(v) else v
           for k, v in enc.items()}
    out = model(**enc, logits_to_keep=1, use_cache=False).logits[:, -1].float()
    return out[:, LETTER_IDS]


# %% Score store (same format as test2h_cascade_qwen: the two notebooks can share results)
STORE = {}
STORE_FILE = OUTPUT / "eval_scores.jsonl"
for f in sorted(set(INPUT.rglob("eval_scores*.jsonl")) | ({STORE_FILE} if STORE_FILE.exists() else set())):
    for line in open(f, encoding="utf-8"):
        try:
            r = json.loads(line)
            STORE[(r["id"], r["tag"])] = np.array(r["L"], dtype=float)
        except (ValueError, KeyError):
            pass
_out = open(STORE_FILE, "a", encoding="utf-8")


def put(rid, tag, L):
    STORE[(rid, tag)] = np.asarray(L, dtype=float)
    _out.write(json.dumps({"id": rid, "tag": tag, "L": [round(float(x), 4) for x in L]}) + "\n")
    _out.flush()


EVAL_SEC = {"full560": 4.3 * 1.15, "tiles280": 8.9 * 1.15}   # scout speeds (+15% for the adapter)
need_base = EVAL_BASE and not all((i, "full560") in STORE for i in EVAL)
eval_reserve = sum(len(EVAL) * EVAL_SEC.get(t, 6) for t in EVAL_TAGS) + (len(EVAL) * 4.3 if need_base else 0)
if SCORE_TEST:
    eval_reserve += sum((r["id"], "test_ft_full560") not in STORE for r in test_data) * EVAL_SEC["full560"]
TRAIN_END = DEADLINE - eval_reserve - 15 * 60
if TRAIN_MAX_H:
    TRAIN_END = min(TRAIN_END, time.time() + TRAIN_MAX_H * 3600)
print(f"Evaluation reserve {eval_reserve / 3600:.1f} h → training may run until {(TRAIN_END - RUN_START) / 3600:.1f} h")
if TRAIN_END < time.time() + 1800:
    print("WARNING: less than 30 min left for training — raise TIME_BUDGET_H or shorten EVAL_TAGS / EVAL_BASE")

# %% Adapter (new, or continued from an attached earlier run)
TARGET_RE = (r".*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)"
             + (r"|mlp\.(gate_proj|up_proj|down_proj)" if TARGETS == "all" else "") + ")")
STATE = {"seen": 0, "opt_steps": 0, "skipped": 0}
resume = sorted(INPUT.rglob("train_state.json"))
model.config.use_cache = False
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
if SCORE_ONLY and not (resume and (resume[-1].parent / "adapter" / "adapter_config.json").is_file()):
    raise RuntimeError("SCORE_ONLY needs an earlier run's output attached (adapter/ next to train_state.json)")
if resume and (resume[-1].parent / "adapter" / "adapter_config.json").is_file():
    STATE.update(json.load(open(resume[-1])))
    model = PeftModel.from_pretrained(model, resume[-1].parent / "adapter", is_trainable=True)
    print(f"Continuing from {resume[-1].parent}: {STATE['seen']} questions already seen")
else:
    model = get_peft_model(model, LoraConfig(r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT,
                                             target_modules=TARGET_RE, use_dora=ADAPTER == "dora", bias="none"))
model.print_trainable_parameters()
params = [p for p in model.parameters() if p.requires_grad]
assert params, "no trainable parameters — target names did not match"
optimizer = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
POOL = FIT + EXTRA  # items index into this list


def epoch_items(e):
    """Every competition question once + a fresh sample of extra questions, shuffled (reproducible on resume)."""
    rng = np.random.default_rng(SEED + e)
    idx = list(range(len(FIT)))
    if EXTRA:
        idx += (len(FIT) + rng.choice(len(EXTRA), size=min(EXTRA_PER_EPOCH, len(EXTRA)), replace=False)).tolist()
    return [(e, int(i)) for i in rng.permutation(idx)]


items = [it for e in range(EPOCHS) for it in epoch_items(e)]
PLAN = {"steps": max(1, math.ceil(len(items) / GRAD_ACCUM))}


def lr_factor(step):  # warm-up, then cosine down to 10% over the steps that fit in the time budget
    if step < WARMUP_STEPS:
        return (step + 1) / WARMUP_STEPS
    t = min(1.0, (step - WARMUP_STEPS) / max(1, PLAN["steps"] - WARMUP_STEPS))
    return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * t))


STEP0 = STATE["opt_steps"]  # optimizer steps done in earlier sessions
scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: lr_factor(s + STEP0))
scaler = torch.amp.GradScaler("cuda", enabled=HAS_CUDA)


def save(final=False):
    model.save_pretrained(OUTPUT / "adapter")
    json.dump({**STATE, "adapter": ADAPTER, "targets": TARGETS, "r": LORA_R, "train_soft": TRAIN_SOFT,
               "held_out": EVAL_SPLIT, "extra": len(EXTRA), "extra_per_epoch": EXTRA_PER_EPOCH, "final": final},
              open(OUTPUT / "train_state.json", "w"), indent=1)


# %% Training (time-budgeted)
LOG, run_loss, run_hit, run_n = [], 0.0, 0, 0
t_start, last_save, n_timed = time.time(), time.time(), 0
model.train()
optimizer.zero_grad(set_to_none=True)
bar = tqdm(total=len(items), initial=STATE["seen"], desc=f"training ({ADAPTER})")
for k in range(STATE["seen"], STATE["seen"] if SCORE_ONLY else len(items)):
    if time.time() > TRAIN_END:
        print(f"\nTime budget for training reached at {hours():.2f} h")
        break
    epoch, idx = items[k]
    row = POOL[idx]
    perm = tuple(np.random.default_rng(SEED * 100_003 + k).permutation(5).tolist())  # reproducible on resume
    target = perm.index(LETTERS.index(row["answer"]))                                  # slot holding the answer
    logits = letter_logits([row], "full", TRAIN_SOFT, [perm])
    loss = F.cross_entropy(logits, torch.tensor([target], device=logits.device))
    if torch.isfinite(loss):
        scaler.scale(loss / GRAD_ACCUM).backward()
        run_loss += loss.item()
        run_hit += int(logits.argmax(-1).item() == target)
        run_n += 1
    else:
        STATE["skipped"] += 1
    STATE["seen"] = k + 1
    bar.update(1)
    if (k + 1) % GRAD_ACCUM == 0 or k + 1 == len(items):
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        STATE["opt_steps"] += 1
        n_timed += GRAD_ACCUM
        if STATE["opt_steps"] == 2 or (STATE["opt_steps"] % 10 == 0):
            sec = (time.time() - t_start) / max(n_timed, 1)
            fit_n = int((TRAIN_END - time.time()) / sec) + STATE["seen"]
            PLAN["steps"] = max(STATE["opt_steps"] + 1, min(math.ceil(len(items) / GRAD_ACCUM),
                                                            fit_n // GRAD_ACCUM))
            if STATE["opt_steps"] == 2:
                print(f"\n{sec:.1f} s per training question → about {min(fit_n, len(items))} of {len(items)} "
                      f"planned questions fit in this session. Whole plan ≈ {len(items) * sec / 3600:.1f} h of "
                      f"training (+ ~1 h per session for loading and evaluation)")
        if STATE["opt_steps"] % 10 == 0:
            LOG.append(dict(step=STATE["opt_steps"], seen=STATE["seen"], hours=round(hours(), 3),
                            loss=run_loss / max(run_n, 1), train_acc=run_hit / max(run_n, 1),
                            lr=scheduler.get_last_lr()[0], skipped=STATE["skipped"]))
            print(f"  step {LOG[-1]['step']}: loss {LOG[-1]['loss']:.3f}, accuracy on these questions "
                  f"{LOG[-1]['train_acc']:.2f}, lr {LOG[-1]['lr']:.1e}")
            pd.DataFrame(LOG).to_csv(OUTPUT / "train_log.csv", index=False)
            run_loss, run_hit, run_n = 0.0, 0, 0
        if time.time() - last_save > SAVE_EVERY_MIN * 60:
            save()
            last_save = time.time()
bar.close()
save(final=STATE["seen"] >= len(items))
if STATE["skipped"] > 0.05 * max(STATE["seen"], 1):
    print(f"WARNING: {STATE['skipped']} questions gave non-finite loss (fp16 overflow) — results may be unreliable")
print(f"Training stopped at {hours():.2f} h: {STATE['seen']} questions seen "
      f"({STATE['seen'] / len(items) * EPOCHS:.2f} of {EPOCHS} planned epoch(s)), {STATE['opt_steps']} optimizer steps")
model.eval()
free_gpu()


# %% Evaluation on the 300 held-out questions: fine-tuned vs base
@torch.inference_mode()
def score_eval(tag, use_adapter=True):
    m = re.fullmatch(r"(full|tiles)(\d+)", tag)
    view, soft, bs = m.group(1), int(m.group(2)), 2 if m.group(1) == "full" else 1
    stag = ("ft_" if use_adapter else "") + tag
    todo = [ROW[i] for i in EVAL if (i, stag) not in STORE]
    t0 = time.time()
    for k in tqdm(range(0, len(todo), bs), desc=stag):
        if time.time() > DEADLINE - 5 * 60:
            print(f"  {stag}: stopped for time")
            break
        rows = todo[k:k + bs]
        if use_adapter:
            L = letter_logits(rows, view, soft)
        else:
            with model.disable_adapter():
                L = letter_logits(rows, view, soft)
        for r, l in zip(rows, L.cpu().numpy()):
            put(r["id"], stag, l)
    return stag, (time.time() - t0) / max(len(todo), 1)


SEC = {}
for tag in EVAL_TAGS:
    st, SEC[st] = score_eval(tag)
if need_base:
    st, SEC[st] = score_eval("full560", use_adapter=False)


@torch.inference_mode()
def score_test():
    """Fine-tuned 31B on the test questions: the same view, prompt and batch size as the held-out score above."""
    todo = [r for r in test_data if (r["id"], "test_ft_full560") not in STORE]
    print(f"test: {len(test_data) - len(todo)} already scored, {len(todo)} to go (≈ {len(todo) * 4.6 / 3600:.1f} h)")
    t0 = time.time()
    for k in tqdm(range(0, len(todo), 2), desc="test_ft_full560"):
        if time.time() > DEADLINE - 10 * 60:
            print("  test: stopped for time. Attach this output and run again to finish.")
            break
        rows = todo[k:k + 2]
        for r, l in zip(rows, letter_logits(rows, "full", 560).cpu().numpy()):
            put(r["id"], "test_ft_full560", l)
    SEC["test_ft_full560"] = (time.time() - t0) / max(len(todo), 1)
    done = [r["id"] for r in test_data if (r["id"], "test_ft_full560") in STORE]
    if len(done) < len(test_data):
        print(f"test: {len(done)}/{len(test_data)} scored — not complete, no test files written yet")
        return
    L = np.stack([STORE[(i, "test_ft_full560")] for i in done])
    bad = ~np.isfinite(L).all(1)
    L[bad] = 0.0  # a failed question becomes "no opinion" (uniform)
    P = np.exp(L - L.max(1, keepdims=True))
    P /= P.sum(1, keepdims=True)
    np.savez(OUTPUT / "gemma4-31b-ft-full560__test__bnsys__id__s0of1.npz", ids=np.array(done),
             probs=P[:, None].astype(np.float32), mass=np.full((len(done), 1), np.nan),
             ntok=np.zeros(len(done), np.int32), secs=np.full(len(done), SEC["test_ft_full560"], np.float32),
             nan=bad[:, None], meta=np.array(json.dumps({"key": "gemma4-31b-ft-full560", "split": "test"})))
    d = pd.DataFrame(P, columns=LETTERS)
    d.insert(0, "id", done)
    d.to_csv(OUTPUT / "test_probs_gemma31b_ft.csv", index=False)
    print(f"test: all {len(done)} scored ({int(bad.sum())} failed → uniform) → "
          "gemma4-31b-ft-full560__test__bnsys__id__s0of1.npz, test_probs_gemma31b_ft.csv | letter share "
          f"{pd.Series(P.argmax(1)).map(dict(enumerate(LETTERS))).value_counts(normalize=True).round(3).to_dict()}")


if SCORE_TEST:
    score_test()
_out.close()


def mcnemar_p(a, b):
    n01, n10 = int((~a & b).sum()), int((a & ~b).sum())
    n = n01 + n10
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(n01, n10) + 1)) / 2 ** n)


rows_out = []
base = {i: np.argmax(STORE[(i, "full560")]) == GOLD[i] for i in EVAL if (i, "full560") in STORE}
for tag in ["full560", "tiles280"] + [f"ft_{t}" for t in EVAL_TAGS]:
    ids = [i for i in EVAL if (i, tag) in STORE and i in base]
    if not ids:
        continue
    c = np.array([np.argmax(STORE[(i, tag)]) == GOLD[i] for i in ids])
    b = np.array([base[i] for i in ids])
    v = np.array([i in set(V100) for i in ids])
    rows_out.append(dict(variant=("fine-tuned " if tag.startswith("ft_") else "base ") + tag.replace("ft_", ""),
                         n=len(ids), acc=round(c.mean(), 3), acc_V100=round(c[v].mean(), 3) if v.any() else None,
                         acc_FRESH=round(c[~v].mean(), 3) if (~v).any() else None, wins_vs_base560=int((c & ~b).sum()),
                         losses=int((~c & b).sum()), p=round(mcnemar_p(b, c), 3)))
# held-out run in the team's .npz format (for the stacker / routing simulation)
for tag in EVAL_TAGS:
    ids = [i for i in EVAL if (i, "ft_" + tag) in STORE]
    if ids:
        L = np.stack([STORE[(i, "ft_" + tag)] for i in ids])
        P = np.exp(L - L.max(1, keepdims=True))
        P /= P.sum(1, keepdims=True)
        out = OUTPUT / f"gemma4-31b-ft-{tag}__train__bnsys__id__s0of1.npz"
        np.savez(out, ids=np.array(ids), probs=P[:, None].astype(np.float32), mass=np.full((len(ids), 1), np.nan),
                 ntok=np.zeros(len(ids), np.int32), secs=np.full(len(ids), SEC.get("ft_" + tag, 0.0), np.float32),
                 nan=np.zeros((len(ids), 1), bool), meta=np.array(json.dumps({"key": f"gemma4-31b-ft-{tag}",
                                                                              "split": "train", "held_out": EVAL_SPLIT})))
        acc = np.mean([np.argmax(STORE[(i, "ft_" + tag)]) == GOLD[i] for i in ids])
        print(f"fine-tuned {tag}: {acc:.4f} on {len(ids)} held-out questions → {out.name}")
table = pd.DataFrame(rows_out)
print(table.to_string(index=False))
json.dump(dict(hours=round(hours(), 2), state=STATE, adapter=ADAPTER, targets=TARGETS, r=LORA_R, lr=LR,
               train_soft=TRAIN_SOFT, eval_seconds_per_question=SEC, table=rows_out, log_tail=LOG[-5:]),
          open(OUTPUT / "finetune_report.json", "w"), indent=1, default=str)
print("\nCompare with the base 31B first look on the same questions (offline, seconds): rag_rerank_check-style "
      "stack or stage2_routing_sim.py with this run's .npz. Keep the adapter only if it fixes clearly more held-out "
      "questions than it breaks. Inference speed with the adapter:", {k: round(v, 2) for k, v in SEC.items()})
