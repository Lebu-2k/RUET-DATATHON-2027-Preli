# %% [markdown]
# # Bangla VQA — experimental validation notebook (Gemma 4 31B, 4-bit, 2×T4)
#
# Goal: find a **measured, reproducible** combination of techniques that raises validation accuracy over the V1
# baseline (Gemma 4 31B, zero-shot, 560 soft tokens, original option order, next-token letter scoring) and that
# can run on all 3,947 test questions inside Kaggle's limits.
#
# **How it is organised**
# * A single **scoring engine** with a persistent cache. Every model call (row × prompt × option order × image
#   resolution × image view × demonstrations × prefill × image on/off × thinking) is stored once in
#   `/kaggle/working/exp_cache/*.jsonl`. Re-running a cell never repeats inference, and attaching this notebook's
#   output to a later session resumes from where it stopped.
# * Experiments that need the 31B model (prompts, few-shot, option permutations, resolution, crops, scoring
#   modes, thinking, OCR) only *produce* cached logits. Everything else — aggregation, temperature, bias
#   correction, Optuna, monotonic meta-models, ensembles — runs on CPU from the cache in seconds.
# * Expensive screens run on the historical 100-row split (`V100`) first; only the best variants are promoted to
#   the larger tuning split. The chosen configuration is finally confirmed on a **holdout split that no tuning
#   step has seen**.
#
# **Splits** (all fixed; every configuration is evaluated on exactly the same rows)
# * `V100`: V1's split, reproduced exactly (`np.random.default_rng(42)`, index 0 excluded, `rng.choice(pool, 100)`).
# * `V300` = V100 + V1's own `EXTRA_VAL = 200` draw (same rng stream) → the default tuning split ("medium").
# * `V600` = V300 + 300 more draws ("large").
# * `HOLDOUT`: the next 300 draws, never used for any choice — only for the final confirmation.
# * `SUPPORT`: every other train row; the only source of few-shot demonstrations, priors and text baselines.
#
# **Session plan** (Kaggle 12 h limit; the cache makes multi-session runs seamless)
# 1. Session 1 (defaults): baseline, prompt screen, scoring modes, option-permutation TTA, no-image prior,
#    resolution, all CPU analyses. Then *Save Version* so `/kaggle/working` is kept.
# 2. Session 2: attach Session 1's output (Add Input → Your Work → this notebook), switch on `RUN_FEWSHOT`,
#    `RUN_IMAGE_TTA`, `RUN_OPTION_TEXT`, optionally `RUN_THINKING` / `RUN_OCR`; cached rows are skipped.
# 3. Final session: `RUN_HOLDOUT_CONFIRM = True` — writes `final_config.json` for the test-inference notebook.
#
# Results in this notebook are **only** what the cells compute; nothing is pre-filled.

# %% [markdown]
# ## Section 1 — What V1 does, and what is wrong with it
# | # | Issue in V1 | Effect | What this notebook does |
# |---|---|---|---|
# | 1 | Cell 0 `pip install -qU transformers ...` and `from_pretrained("unsloth/...")` download from the internet | Breaks the offline rule; a submission run with Internet OFF fails | Offline env vars, `local_files_only=True`, model found under `/kaggle/input`, optional `WHEELS_DIR` for attached wheels |
# | 2 | `one_shot_idx = 0` is only used to *exclude* row 0; no demonstration is ever put in the prompt | The "one-shot" in the config is not real | Real in-context demos (Section 5b), chosen only from a support pool, with leakage checks |
# | 3 | `tta_shifts = 1` → `shifts = [0]` | No option-order TTA at all; position bias uncorrected | 1/2/3/5 cyclic orders (+ random), six aggregators, prefix-KV reuse so extra orders are cheap |
# | 4 | 100 validation rows | 95% CI ≈ ±7 points: 0.86 vs 0.83 (31B vs 26B) is not a significant difference | 300/600-row tuning splits, bootstrap CIs, paired McNemar tests, an untouched holdout |
# | 5 | `LETTER_IDS = [tok.encode(ch)[-1] ...]` | Silently takes the last piece if a letter were multi-token | Asserts each of A–E is exactly one distinct token; also scores `" A"` tokens |
# | 6 | Cell 3 OOMs; casting is done by a second ad-hoc cell | Fragile restarts | One `fix_for_t4()` with CPU staging for large tensors |
# | 7 | `load_image` = `convert("RGB")` only | Phone photos with EXIF rotation are shown sideways; transparent PNGs get black backgrounds | Kept for exact reproduction (`img="v1"`); EXIF/alpha-correct loading tested as a variant |
# | 8 | Batch size 1, full forward per option order | 4.5 s/img; 5 orders would be ~22 s/img (≈25 h for the test set) | Left-padded batches (verified equal to batch 1) and shared-prefix KV cache |
# | 9 | Accuracy reported next to macro-F1 as if both mattered | The leaderboard metric is accuracy | Accuracy is the objective everywhere; F1 is a diagnostic |
# | 10 | No calibration, no bias handling, no prior, no error analysis | Unknown where the 14% errors come from | Per-letter / per-question-type / confidence diagnostics, calibration, Optuna, meta-models |
# | 11 | `max_memory={0:"12.5GiB",1:"13.5GiB"}` but GPU0 ends at 10.95 GiB, GPU1 at 6.82 GiB | Unbalanced; little headroom on GPU0 for activations | Same caps by default (for reproducibility); OOM fallback to batch 1, then skip-and-log |
#
# V1's own mapping back from shifted options (`np.roll(p, s)`) is **correct**; the self-test cell checks that this
# notebook's general permutation mapping reproduces it exactly.

# %%
# ============================ PRESET ============================
# "scout3h": a broad first look in ~3 GPU hours. Every experiment runs on V1's 100 validation questions; a GPU
#            experiment is skipped if starting it would exceed SCOUT_BUDGET_H (estimated from the measured speed).
#            Use it to find what is worth confirming; it cannot prove gains smaller than ~3–4 points.
# "full":    the 300-row tuning split + holdout design below (multi-session).
PRESET = "scout3h"
SCOUT_BUDGET_H = 3.0

# ============================ EXPERIMENT SWITCHES (used as-is by "full") ============================
RUN_DATA_ANALYSIS = True        # CPU: distributions, question types, duplicates
RUN_TEXT_BASELINES = True       # CPU: random / majority / longest-option / text-only classifier
RUN_BASELINE = True             # V1 exact reproduction on V100 + baseline on the tuning split
RUN_TOKEN_CHECKS = True         # letter tokens, prompt tail, logits vs constrained generation
RUN_PROMPT_ABLATIONS = True     # 11 prompt variants: screen on V100, promote the best to the tuning split
RUN_SCORING_MODES = True        # bare letter vs " A" vs "উত্তর:" prefill vs their combination
RUN_OPTION_TTA = True           # 5 cyclic option orders (+ optional random permutations), aggregation, bias
RUN_NOIMAGE_PRIOR = True        # text-only pass: language-prior subtraction (contrastive / PMI scoring)
RUN_RESOLUTION = True           # max_soft_tokens 280 / 1120 vs 560, and EXIF-corrected image loading vs V1
RUN_FEWSHOT = False             # in-context demonstrations (1–3 shots × 6 selection strategies) — costly
RUN_IMAGE_TTA = False           # centre crop, full + 2×2 tiles — costly
RUN_OPTION_TEXT = False         # teacher-forced likelihood of each option's text — costly (5 continuations)
RUN_THINKING = False            # Gemma thinking mode on a small subset — very costly, diagnostic
RUN_OCR = False                 # local OCR (tesseract 'ben' if installed) or Gemma self-transcription
RUN_CALIBRATION = True          # CPU: temperature, isotonic, ECE
RUN_OPTUNA = True               # CPU: nested-CV Optuna over post-processing parameters
RUN_OPTUNA_EXPENSIVE = False    # GPU: TPE over prompt × resolution × perms × shots (uses the cache)
RUN_META_LEARNING = True        # CPU: LR / LightGBM (± monotonic) / XGBoost meta-models, nested CV
RUN_ENSEMBLE = True             # CPU: with cached val probs of other models (26B A4B, Qwen3.8-27B) if attached
RUN_COMBINED = True             # build + evaluate the best combined configuration on the tuning split
RUN_HOLDOUT_CONFIRM = False     # final confirmation on the untouched holdout (baseline vs combined)

VALIDATION_MODE = "medium"      # "quick" (V100) | "medium" (V300) | "large" (V600) — the tuning split
SCREEN_MODE = "quick"           # where expensive screens run before promotion
PROMOTE_TOP_K = 2               # variants promoted from the screen to the tuning split
PROMOTE_MIN_GAIN = 0.005        # adopt a change only if it beats the current best on the tuning split by this much
RANDOM_SEED = 42
SPLIT_SIZES = {"quick": 100, "medium": 300, "large": 600}
HOLDOUT_SIZE = 300
N_FOLDS = 5                     # nested CV for every fitted post-processing / meta-model step

# ============================ MODEL / RUNTIME ============================
MODEL_SOURCE = "hf"             # "hf": download from Hugging Face at start-up (needs Internet ON in Kaggle settings)
                                # "kaggle": use a model attached under /kaggle/input (works with Internet OFF)
HF_MODEL_ID = "unsloth/gemma-4-31B-it-unsloth-bnb-4bit"   # same weights as V1
HF_CACHE_DIR = "/tmp/hf"        # NOT /kaggle/working: ~20 GB would fill the output folder and be saved with it
MODEL_DIR = None                # "kaggle" source: None = search /kaggle/input for a gemma4 config.json
MODEL_HINT = "31b"              # prefer a directory whose path contains this (if several gemma4 models)
WHEELS_DIR = None               # dir of .whl files (transformers, accelerate, bitsandbytes, optuna...) — offline
MAX_MEMORY = {0: "12.5GiB", 1: "13.5GiB"}   # V1's values; per-GPU cap for weights
CPU_OFFLOAD_GIB = 24
BATCH_SIZE = 2                  # batched full forwards (left padding verified identical to batch 1)
PREFIX_CACHE = "auto"           # reuse the image+question KV cache across option orders ("auto" = verify first)
TEST_ROWS = 3947
TEST_TIME_BUDGET_H = 10.5       # configurations slower than this on the test set are not recommended
LOG_EVERY = 25

# ============================ EXPERIMENT GRIDS ============================
BASE_CONFIG = dict(prompt="v1_original", soft=560, view="full", mode="letter", shots=0, strategy="none",
                   demo_fmt="letter", n_perms=1, noimg=False, think=0, ocr="none", img="v1")
PROMPT_VARIANTS = None          # None = all; or a list of names from PROMPTS
SOFT_GRID = [280, 1120]         # supported by Gemma4ImageProcessor: 70, 140, 280, 560, 1120
RANDOM_PERMS = 0                # extra random permutations on top of the 5 cyclic shifts
FEWSHOT_GRID = [(1, "fixed"), (1, "random"), (1, "balanced"), (1, "qsim"), (1, "isim"), (1, "combo"), (2, "qsim"), (3, "qsim")]
FEWSHOT_DEMO_FORMATS = ["letter", "letter_text"]
VIEW_GRID = ["center", "tiles"]
TILE_SOFT = 280
THINK_ROWS = 30
THINK_BUDGET = 256
OCR_ROWS = 60
OPTION_TEXT_ROWS = 100
CHEAP_OPTUNA_TRIALS = 150
META_OPTUNA_TRIALS = 25
EXPENSIVE_OPTUNA_TRIALS = 12
EXPENSIVE_OPTUNA_TIME_H = 3.0
EXTERNAL_VAL_PROBS = None       # None = auto-find *val_probs*.npy (V100/V300 order) from other models

if PRESET == "scout3h":
    # Planned order and estimated GPU minutes at V1's 4.5 s/question (100 questions per experiment):
    #   load + checks ~10 | baseline 8 | 5 prompt wordings 38 | prefill 8 | 5 option orders ~12 | no-image 2 |
    #   resolution 280 + 1120 ~17 | EXIF (only if any image needs it) 0–8 | full+tiles ~15 | 1-shot retrieval ~15 |
    #   option-text (50 q) ~6 | combined best ~0–15 | CPU: calibration, Optuna, meta-models ~5   → ≈ 2.5–2.9 h
    VALIDATION_MODE = SCREEN_MODE = "quick"
    PROMOTE_TOP_K = 1
    PROMOTE_MIN_GAIN = 0.02     # ≥ 2 questions out of 100 before a change is carried forward
    PROMPT_VARIANTS = ["detailed_bn", "bilingual", "english", "ocr_focus", "elimination"]
    SOFT_GRID = [280, 1120]
    VIEW_GRID = ["tiles"]
    FEWSHOT_GRID = [(1, "qsim")]
    FEWSHOT_DEMO_FORMATS = ["letter"]
    OPTION_TEXT_ROWS = 50
    CHEAP_OPTUNA_TRIALS = 60
    META_OPTUNA_TRIALS = 8
    RUN_FEWSHOT = RUN_IMAGE_TTA = RUN_OPTION_TEXT = True
    RUN_THINKING = RUN_OCR = RUN_OPTUNA_EXPENSIVE = RUN_HOLDOUT_CONFIRM = False

# %% Environment: offline mode, dependencies, GPUs
import gc
import glob
import hashlib
import importlib
import importlib.util
import json
import math
import os
import random
import re
import subprocess
import sys
import time
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path

if MODEL_SOURCE == "hf":
    # Online mode, for experiments only: the competition submission must still run with Internet OFF.
    os.environ["HF_HOME"] = HF_CACHE_DIR
    for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
        os.environ.pop(k, None)
    # same packages V1 installed; must happen before transformers is imported in this kernel
    subprocess.run([sys.executable, "-m", "pip", "install", "-qU", "transformers>=5.17.0", "accelerate",
                    "bitsandbytes", "hf_transfer", "optuna"], check=False)
    if importlib.util.find_spec("hf_transfer"):  # faster parallel download, only if it really installed
        os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
else:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ["TOKENIZERS_PARALLELISM"] = "false"

RUN_START = time.time()
INPUT = Path(os.environ.get("KAGGLE_INPUT_DIR", "/kaggle/input"))
OUTPUT = Path(os.environ.get("KAGGLE_OUTPUT_DIR", "/kaggle/working"))
CACHE_DIR = OUTPUT / "exp_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

if WHEELS_DIR:  # offline install from an attached wheel dataset (never from the internet)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--find-links", WHEELS_DIR,
                    "transformers", "accelerate", "bitsandbytes", "optuna"], check=False)

REQUIRED = {"transformers": "5.17", "accelerate": None, "torch": None, "numpy": None, "pandas": None,
            "sklearn": None, "PIL": None}
OPTIONAL = ["bitsandbytes", "optuna", "lightgbm", "xgboost", "catboost", "scipy", "pytesseract"]
AVAILABLE = {}
for name in list(REQUIRED) + OPTIONAL:
    try:
        mod = importlib.import_module(name)
        AVAILABLE[name] = getattr(mod, "__version__", "?")
    except Exception:
        AVAILABLE[name] = None
print("Packages:", {k: v for k, v in AVAILABLE.items()})
for name, minimum in REQUIRED.items():
    if AVAILABLE[name] is None:
        raise ImportError(f"{name} is not installed; attach a wheel dataset and set WHEELS_DIR.")
tv = tuple(int(x) for x in AVAILABLE["transformers"].split(".")[:2])
if tv < (5, 17):
    print("WARNING: transformers", AVAILABLE["transformers"], "may be too old for Gemma 4 (V1 used >=5.17).")

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from tqdm.auto import tqdm

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)
HAS_CUDA = torch.cuda.is_available()
N_GPU = torch.cuda.device_count() if HAS_CUDA else 0
for g in range(N_GPU):
    prop = torch.cuda.get_device_properties(g)
    print(f"GPU{g}: {prop.name}, {prop.total_memory / 2**30:.1f} GiB, sm_{prop.major}{prop.minor}")
if not HAS_CUDA:
    print("WARNING: no GPU — only usable for a smoke test with a tiny model.")
DTYPE = torch.float16 if HAS_CUDA else torch.float32
if HAS_CUDA:  # T4 (sm_75): no flash-attention; memory-efficient SDPA as in V1
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(True)
    torch.backends.cuda.enable_math_sdp(True)
LETTERS = ["A", "B", "C", "D", "E"]

# %% Data loading and integrity checks
def load_jsonl(path):
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


roots = [p.parent for p in INPUT.rglob("sample_submission.csv")
         if (p.parent / "train.jsonl").is_file() and (p.parent / "test.jsonl").is_file()]
if len(roots) != 1:
    raise RuntimeError(f"Expected one competition data folder under {INPUT}, found {roots}")
DATA = roots[0]
train_data = load_jsonl(DATA / "train.jsonl")      # same order as V1 (its split indexes into this list)
test_data = load_jsonl(DATA / "test.jsonl")
sub_tmpl = pd.read_csv(DATA / "sample_submission.csv")
ROW = {r["id"]: r for r in train_data + test_data}

problems = []
if len({r["id"] for r in train_data}) != len(train_data):
    problems.append("duplicate train ids")
if {r["id"] for r in train_data} & {r["id"] for r in test_data}:
    problems.append("train/test id overlap")
if set(sub_tmpl.iloc[:, 0]) != {r["id"] for r in test_data}:
    problems.append("sample_submission ids != test ids")
for r in train_data + test_data:
    if not isinstance(r.get("options_bn"), list) or len(r["options_bn"]) != 5:
        problems.append(f"{r['id']}: options not a list of 5")
    elif len({o.strip() for o in r["options_bn"]}) < 5:
        problems.append(f"{r['id']}: duplicate option texts")
    if not (DATA / r["image"]).is_file():
        problems.append(f"{r['id']}: missing image {r['image']}")
for r in train_data:
    if r.get("answer") not in LETTERS:
        problems.append(f"{r['id']}: bad answer {r.get('answer')}")
print(f"{len(train_data)} train / {len(test_data)} test rows from {DATA}")
print(f"Integrity problems: {len(problems)}", problems[:10])

LETTER_PREFIX = re.compile(r"^[A-Ea-e][\)\.\:\-]\s*")


def clean_options(row):
    """V1's parse_options: strip an 'A) ' style prefix if the option text carries one."""
    return [LETTER_PREFIX.sub("", str(o).strip()) for o in row["options_bn"]]


def gold(row):
    return LETTERS.index(row["answer"].strip().upper())


_IMG_CACHE = {}


def load_image(row, mode="exif", max_side=2048):
    """mode="v1": exactly V1 (Image.open(...).convert("RGB")).
    mode="exif": EXIF orientation applied, transparency composited on white, huge photos pre-shrunk."""
    key = (row["id"], mode)
    if key not in _IMG_CACHE:
        with Image.open(DATA / row["image"]) as im:
            if mode == "v1":
                im = im.convert("RGB")
            else:
                im.seek(0)
                im = ImageOps.exif_transpose(im)
                if im.mode in ("P", "LA", "RGBA", "PA"):
                    rgba = im.convert("RGBA")
                    bg = Image.new("RGB", rgba.size, (255, 255, 255))
                    bg.paste(rgba, mask=rgba.split()[3])
                    im = bg
                else:
                    im = im.convert("RGB")
                if max(im.size) > max_side:
                    im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        if len(_IMG_CACHE) > 64:
            _IMG_CACHE.clear()
        _IMG_CACHE[key] = im
    return _IMG_CACHE[key]


# %% Question types, image statistics, near-duplicate images (CPU)
QTYPES = [  # (name, regex) — first match is the primary type; all matches are kept as flags
    ("ocr", r"লেখা|লিখা|শিরোনাম|ব্যানার|সাইনবোর্ড|প্ল্যাকার্ড|পোস্টার|অক্ষর|বর্ণ|স্লোগান|সনটি|তারিখ"),
    ("counting", r"কতজন|কয়জন|কয়টি|কতটি|কতগুলো|কয়টা|কতটা|সংখ্যা"),
    ("color", r"রং|রঙ"),
    ("spatial", r"বাঁ|ডান|পেছনে|সামনে|উপরে|নিচে|পাশে|মাঝে|মধ্যে কোনটি"),
    ("identity", r"প্রজাতি|জাতের|কী পাখি|কোন পাখি|কোন ফুল|কোন মাছ|কোন ফল|কোন প্রাণী|কী ফল|কী ফুল|কোন গাছ"),
    ("location", r"কোথায়|কোন জেলা|কোন স্থান|কোন শহর|কোন দেশ|অবস্থিত|এলাকা|কোন নদী"),
    ("event", r"উৎসব|দিবস|আন্দোলন|অনুষ্ঠান|পূজা|ঈদ|মেলা|উপলক্ষ"),
    ("knowledge", r"স্থপতি|প্রতিষ্ঠা|রচিত|রচনা|সালে|ইতিহাস|জাতীয়|বিখ্যাত|পরিচিত"),
    ("person", r"\bকে\b|কার |কাকে|ব্যক্তি|লোকটি|নারীটি|শিশুটি|মহিলা|পুরুষ"),
    ("action", r"কী করছে|কি করছে|করছেন|করছে|করতে দেখা"),
]


def qtype(row):
    q = row["question_bn"]
    for name, pat in QTYPES:
        if re.search(pat, q):
            return name
    return "other"


def dhash(row, size=8):
    with Image.open(DATA / row["image"]) as im:
        im = ImageOps.exif_transpose(im).convert("L").resize((size + 1, size), Image.Resampling.BILINEAR)
    a = np.asarray(im, dtype=np.int16)
    return np.packbits((a[:, 1:] > a[:, :-1]).flatten())


hash_file = OUTPUT / "dhash.npz"
if hash_file.is_file():
    _h = np.load(hash_file, allow_pickle=True)
    DHASH = dict(zip(_h["ids"], _h["h"]))
else:
    DHASH = {r["id"]: dhash(r) for r in tqdm(train_data, desc="dHash (train)")}
    np.savez(hash_file, ids=np.array(list(DHASH)), h=np.stack(list(DHASH.values())))


def hamming(a, b):
    return int(np.unpackbits(np.bitwise_xor(a, b)).sum())


TRAIN_IDS = [r["id"] for r in train_data]
_H = np.stack([DHASH[i] for i in TRAIN_IDS])
_bits = np.unpackbits(_H, axis=1).astype(np.int8)
# near-duplicate groups (hamming ≤ 4) via union-find → used as CV groups and to block demo leakage
parent = list(range(len(TRAIN_IDS)))


def _find(i):
    while parent[i] != i:
        parent[i] = parent[parent[i]]
        i = parent[i]
    return i


for i in range(len(TRAIN_IDS)):
    d = (_bits[i + 1:] != _bits[i]).sum(1)
    for j in np.nonzero(d <= 4)[0]:
        parent[_find(i)] = _find(i + 1 + j)
GROUP = {TRAIN_IDS[i]: _find(i) for i in range(len(TRAIN_IDS))}

if RUN_DATA_ANALYSIS:
    tr = pd.DataFrame({
        "id": TRAIN_IDS,
        "answer": [r["answer"] for r in train_data],
        "qtype": [qtype(r) for r in train_data],
        "q_len": [len(r["question_bn"]) for r in train_data],
        "opt_len_mean": [np.mean([len(o) for o in r["options_bn"]]) for r in train_data],
        "gold_is_longest": [int(np.argmax([len(o) for o in r["options_bn"]]) == gold(r)) for r in train_data],
    })
    print("Gold letter distribution:", tr["answer"].value_counts().sort_index().to_dict())
    print("Question types:", tr["qtype"].value_counts().to_dict())
    print("Accuracy of 'pick the longest option':", round(tr["gold_is_longest"].mean(), 4))
    print("Question length (chars):", tr["q_len"].describe()[["mean", "50%", "max"]].round(1).to_dict())
    dup_q = Counter(r["question_bn"] for r in train_data)
    print("Repeated question texts:", sum(1 for c in dup_q.values() if c > 1),
          "| most common:", dup_q.most_common(3))
    groups = Counter(GROUP.values())
    print("Near-duplicate image groups (size>1):", sum(1 for c in groups.values() if c > 1),
          "covering", sum(c for c in groups.values() if c > 1), "train rows")
    test_q = {r["question_bn"] for r in test_data}
    print("Test questions whose exact text appears in train:", sum(q in dup_q for q in test_q))
    sizes = []
    for r in random.Random(0).sample(train_data, min(300, len(train_data))):
        with Image.open(DATA / r["image"]) as im:
            sizes.append(im.size)
    sizes = np.array(sizes)
    print("Image size (sampled): median", np.median(sizes, 0), "min", sizes.min(0), "max", sizes.max(0),
          "| aspect ratio median", round(float(np.median(sizes[:, 0] / sizes[:, 1])), 2))
    tr.to_csv(OUTPUT / "train_analysis.csv", index=False)

# %% Validation splits (V1 reproduction + nested larger splits + untouched holdout + support pool)
ONE_SHOT_IDX = 0  # V1 excluded train index 0 from validation (it never actually used it as a demo)
rng = np.random.default_rng(RANDOM_SEED)
pool = [i for i in range(len(train_data)) if i != ONE_SHOT_IDX]
v100 = rng.choice(pool, size=min(SPLIT_SIZES["quick"], len(pool)), replace=False)
rem = [i for i in pool if i not in set(v100.tolist())]
extra200 = rng.choice(rem, size=min(SPLIT_SIZES["medium"] - len(v100), len(rem)), replace=False)  # V1 EXTRA_VAL
rem = [i for i in rem if i not in set(extra200.tolist())]
extra300 = rng.choice(rem, size=min(SPLIT_SIZES["large"] - SPLIT_SIZES["medium"], len(rem)), replace=False)
rem = [i for i in rem if i not in set(extra300.tolist())]
holdout_idx = rng.choice(rem, size=min(HOLDOUT_SIZE, len(rem)), replace=False)

SPLITS = {
    "quick": [train_data[i]["id"] for i in v100],
    "medium": [train_data[i]["id"] for i in np.concatenate([v100, extra200])],
    "large": [train_data[i]["id"] for i in np.concatenate([v100, extra200, extra300])],
    "holdout": [train_data[i]["id"] for i in holdout_idx],
}
EVAL_ALL = set(SPLITS["large"]) | set(SPLITS["holdout"])
SUPPORT = [r["id"] for r in train_data if r["id"] not in EVAL_ALL]   # demos / priors / text baselines only
TUNE = SPLITS[VALIDATION_MODE]
SCREEN = SPLITS[SCREEN_MODE]
assert not set(SUPPORT) & EVAL_ALL and not set(SPLITS["holdout"]) & set(SPLITS["large"])
print({k: len(v) for k, v in SPLITS.items()}, "| support:", len(SUPPORT), "| tuning split:", VALIDATION_MODE)
print("V100 first ids (must match V1's order):", SPLITS["quick"][:5])
json.dump(SPLITS | {"support": SUPPORT}, open(OUTPUT / "splits.json", "w"))
SUPPORT_PRIOR = np.array([sum(ROW[i]["answer"] == c for i in SUPPORT) for c in LETTERS], float) + 1
SUPPORT_PRIOR /= SUPPORT_PRIOR.sum()
print("Gold letter prior from the support pool:", dict(zip(LETTERS, SUPPORT_PRIOR.round(3))))

# %% Statistics, metrics and the experiment registry (CPU)
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support

RESULTS = {}            # exp_id -> dict(ids, scores (n,5) log-scores in ORIGINAL option order, meta)
BASELINE_ID = "E00_baseline"


def boot_ci(correct, n_boot=2000, seed=0):
    r = np.random.default_rng(seed)
    c = np.asarray(correct, float)
    if len(c) == 0:
        return (float("nan"),) * 2
    b = r.integers(0, len(c), (n_boot, len(c)))
    return tuple(np.percentile(c[b].mean(1), [2.5, 97.5]))


def paired_test(a, b, n_boot=2000, seed=0):
    """a, b: 0/1 correctness on the same rows. Returns delta, 95% bootstrap CI, exact McNemar p."""
    a, b = np.asarray(a, int), np.asarray(b, int)
    d = b - a
    r = np.random.default_rng(seed)
    idx = r.integers(0, len(d), (n_boot, len(d)))
    ci = tuple(np.percentile(d[idx].mean(1), [2.5, 97.5]))
    n01, n10 = int(((a == 1) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())
    if n01 + n10 == 0:
        p = 1.0
    else:
        from scipy.stats import binomtest
        p = binomtest(n10, n01 + n10, 0.5).pvalue
    return float(d.mean()), ci, p, n10, n01


def log_softmax_np(x, axis=-1):
    x = x - x.max(axis, keepdims=True)
    return x - np.log(np.exp(x).sum(axis, keepdims=True))


def register(exp_id, ids, scores, desc, sec_per_row=None, prompts_per_row=None, config=None, group="",
             fitted=False):
    scores = np.asarray(scores, float)
    y = np.array([gold(ROW[i]) for i in ids])
    pred = scores.argmax(1)
    RESULTS[exp_id] = dict(ids=list(ids), scores=scores, y=y, pred=pred, correct=(pred == y).astype(int),
                           desc=desc, sec_per_row=sec_per_row, prompts_per_row=prompts_per_row,
                           config=config, group=group, fitted=fitted,
                           max_mem_gib=max((torch.cuda.max_memory_allocated(g) for g in range(N_GPU)),
                                           default=0) / 2**30)
    pd.to_pickle({k: {kk: vv for kk, vv in v.items()} for k, v in RESULTS.items()}, OUTPUT / "results.pkl")
    return summary_row(exp_id)


def summary_row(exp_id, ref=BASELINE_ID):
    R = RESULTS[exp_id]
    acc = R["correct"].mean()
    lo, hi = boot_ci(R["correct"])
    row = dict(exp=exp_id, desc=R["desc"], n=len(R["ids"]), acc=acc, ci95=f"[{lo:.3f}, {hi:.3f}]",
               gpu_min=round(GPU_MIN.get(exp_id, 0.0), 1) if "GPU_MIN" in globals() else None,
               macro_f1=f1_score(R["y"], R["pred"], labels=range(5), average="macro", zero_division=0))
    if ref in RESULTS and ref != exp_id:
        common = [i for i in R["ids"] if i in set(RESULTS[ref]["ids"])]
        if common:
            pa = dict(zip(RESULTS[ref]["ids"], RESULTS[ref]["correct"]))
            pb = dict(zip(R["ids"], R["correct"]))
            d, ci, p, win, loss = paired_test([pa[i] for i in common], [pb[i] for i in common])
            row.update(delta=d, delta_ci=f"[{ci[0]:+.3f}, {ci[1]:+.3f}]", mcnemar_p=p, wins=win, losses=loss,
                       n_paired=len(common))
    if R["sec_per_row"] is not None:
        row.update(sec_per_img=R["sec_per_row"], test_hours=R["sec_per_row"] * TEST_ROWS / 3600)
    return row


def detail(exp_id):
    """Secondary diagnostics for one experiment."""
    R = RESULTS[exp_id]
    y, pred, s = R["y"], R["pred"], R["scores"]
    p, r_, f, sup = precision_recall_fscore_support(y, pred, labels=range(5), zero_division=0)
    print(f"--- {exp_id}: {R['desc']}  (n={len(y)}, acc={R['correct'].mean():.4f})")
    print(pd.DataFrame({"precision": p, "recall": r_, "f1": f, "gold_n": sup,
                        "pred_n": np.bincount(pred, minlength=5),
                        "acc_when_gold_here": [R["correct"][y == k].mean() if (y == k).any() else np.nan
                                               for k in range(5)]}, index=LETTERS).round(3))
    print("Confusion (rows=gold, cols=pred):\n", pd.DataFrame(confusion_matrix(y, pred, labels=range(5)),
                                                               index=LETTERS, columns=LETTERS))
    prob = np.exp(log_softmax_np(s))
    conf = prob.max(1)
    bins = [0, .5, .7, .9, .99, 1.01]
    cut = pd.cut(conf, bins)
    print("Accuracy by confidence:", pd.Series(R["correct"]).groupby(cut, observed=True).agg(["mean", "size"])
          .round(3).to_dict("index"))
    qt = pd.Series([qtype(ROW[i]) for i in R["ids"]])
    print("Accuracy by question type:", pd.Series(R["correct"]).groupby(qt).agg(["mean", "size"]).round(3)
          .to_dict("index"))


def results_table(exp_ids=None, ref=BASELINE_ID):
    rows = [summary_row(e, ref) for e in (exp_ids or RESULTS)]
    df = pd.DataFrame(rows)
    cols = [c for c in ["exp", "desc", "n", "acc", "ci95", "macro_f1", "delta", "delta_ci", "mcnemar_p", "wins",
                        "losses", "gpu_min", "sec_per_img", "test_hours"] if c in df]
    return df[cols].round(4)


# %% Text-only and trivial baselines on the support pool (how much signal is NOT in the image?)
if RUN_TEXT_BASELINES:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold

    sup_rows = [ROW[i] for i in SUPPORT]
    ys = np.array([gold(r) for r in sup_rows])
    print("Random baseline: 0.200 | majority letter:", round(np.bincount(ys, minlength=5).max() / len(ys), 4))

    def option_frame(rows):
        recs = []
        for r in rows:
            opts = clean_options(r)
            lens = np.array([len(o) for o in opts], float)
            for j, o in enumerate(opts):
                recs.append(dict(rid=r["id"], j=j, text=r["question_bn"] + " || " + o, opt=o,
                                 len_rel=lens[j] / max(lens.mean(), 1), is_longest=int(lens[j] == lens.max()),
                                 overlap=len(set(o.split()) & set(r["question_bn"].split())) / max(len(o.split()), 1),
                                 y=int(j == gold(r)) if "answer" in r else -1))
        return pd.DataFrame(recs)

    of = option_frame(sup_rows)
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=2, max_features=50000)
    from scipy.sparse import hstack, csr_matrix
    X = hstack([vec.fit_transform(of["text"]), vec.transform(of["opt"]),
                csr_matrix(of[["len_rel", "is_longest", "overlap"]].values),
                csr_matrix(np.eye(5)[of["j"].values])]).tocsr()
    oof = np.zeros(len(of))
    for trn, val in GroupKFold(5).split(X, of["y"], of["rid"]):
        clf = LogisticRegression(C=2.0, max_iter=2000).fit(X[trn], of["y"].values[trn])
        oof[val] = clf.decision_function(X[val])
    text_acc = (oof.reshape(-1, 5).argmax(1) == ys).mean()
    print(f"Text-only classifier (question+options, no image), 5-fold CV on support: {text_acc:.4f}")
    print("→ anything far above 0.20 means answers are partly guessable from text alone.")

# %% Load the model (local files only) + V1's T4 fixes
from transformers import AutoModelForImageTextToText, AutoProcessor


def download_model():
    """Download the 4-bit model from Hugging Face once per session into HF_CACHE_DIR; returns the local folder."""
    import shutil
    from huggingface_hub import snapshot_download
    Path(HF_CACHE_DIR).mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(HF_CACHE_DIR).free / 2**30
    print(f"Free disk at {HF_CACHE_DIR}: {free:.0f} GiB (the model needs about 18 GiB)")
    already = any(Path(HF_CACHE_DIR).rglob("model-00004-of-00004.safetensors"))
    if free < 19 and not already:
        raise RuntimeError(f"Only {free:.0f} GiB free at {HF_CACHE_DIR}; set HF_CACHE_DIR to a larger disk.")
    token = None
    try:  # optional Kaggle secret, only needed if the repository is gated for your account
        from kaggle_secrets import UserSecretsClient
        token = UserSecretsClient().get_secret("HF_TOKEN")
    except Exception:
        pass
    t0 = time.time()
    try:
        path = snapshot_download(HF_MODEL_ID, token=token, cache_dir=str(Path(HF_CACHE_DIR) / "hub"),
                                 allow_patterns=["*.json", "*.safetensors", "*.jinja", "*.model", "*.txt"])
    except Exception as e:
        raise RuntimeError(
            f"Could not download {HF_MODEL_ID}: {e}\nCheck: Kaggle notebook Settings → Internet ON (needs a "
            "phone-verified account); if the repo is gated, accept its licence on huggingface.co and add your token "
            "as a Kaggle secret named HF_TOKEN (Add-ons → Secrets).") from e
    print(f"Downloaded/verified in {time.time() - t0:.0f}s → {path}")
    return Path(path)


def find_model():
    if MODEL_SOURCE == "hf":
        return download_model()
    if MODEL_DIR:
        return Path(MODEL_DIR)
    cands = []
    for cfg in INPUT.rglob("config.json"):
        try:
            c = json.loads(cfg.read_text())
        except (OSError, ValueError):
            continue
        if c.get("model_type") == "gemma4":
            cands.append(cfg.parent)
    if not cands:
        raise RuntimeError("No Gemma 4 model attached. Add it as a Kaggle Model and/or set MODEL_DIR.")
    cands.sort(key=lambda p: (MODEL_HINT.lower() not in str(p).lower(), str(p)))
    print("Gemma 4 candidates:", cands)
    return cands[0]


MODEL_PATH = find_model()
print("Model:", MODEL_PATH)
processor = AutoProcessor.from_pretrained(MODEL_PATH, local_files_only=True)
processor.tokenizer.padding_side = "left"
tok = processor.tokenizer
load_kwargs = dict(dtype=DTYPE, attn_implementation="sdpa", local_files_only=True)
if HAS_CUDA:
    load_kwargs.update(device_map="auto", max_memory={**{k: v for k, v in MAX_MEMORY.items() if k < N_GPU},
                                                      "cpu": f"{CPU_OFFLOAD_GIB}GiB"})
t0 = time.time()
model = AutoModelForImageTextToText.from_pretrained(MODEL_PATH, **load_kwargs).eval()
print(f"Loaded in {time.time() - t0:.0f}s")


def fix_for_t4(model):
    """V1 cells 2+4, consolidated: (a) unquantized weights wrongly wrapped as Linear4bit → nn.Linear,
    (b) fp16 compute for real 4-bit layers, (c) bf16 params → fp16, staging big tensors through CPU (V1's cell 3
    OOM'd doing this in place)."""
    if not HAS_CUDA:
        return
    try:
        import bitsandbytes as bnb
        from accelerate.hooks import add_hook_to_module
    except ImportError:
        return
    fixed, compute = [], 0
    for name, mod in list(model.named_modules()):
        if not isinstance(mod, bnb.nn.Linear4bit):
            continue
        if getattr(mod.weight, "quant_state", None) is not None:
            mod.compute_dtype = torch.float16
            mod.weight.quant_state.dtype = torch.float16
            compute += 1
        elif mod.weight.ndim == 2 and mod.weight.is_floating_point():
            lin = torch.nn.Linear(mod.weight.shape[1], mod.weight.shape[0], bias=mod.bias is not None,
                                  device=mod.weight.device, dtype=torch.float16)
            with torch.no_grad():
                lin.weight.copy_(mod.weight.data.to(torch.float16))
                if mod.bias is not None:
                    lin.bias.copy_(mod.bias.data.to(torch.float16))
            if hasattr(mod, "_hf_hook"):
                add_hook_to_module(lin, mod._hf_hook)
            parent_name, child = name.rsplit(".", 1) if "." in name else ("", name)
            setattr(model.get_submodule(parent_name) if parent_name else model, child, lin)
            fixed.append(name)
    cast = 0
    with torch.no_grad():
        for _, p in model.named_parameters():
            if p.dtype == torch.bfloat16:
                dev = p.device
                if p.numel() > 20_000_000:
                    tmp = p.data.to("cpu", dtype=torch.float16)
                    p.data = torch.empty(0, device=dev, dtype=torch.float16)
                    gc.collect()
                    torch.cuda.empty_cache()
                    p.data = tmp.to(dev)
                    del tmp
                else:
                    p.data = p.data.to(torch.float16)
                cast += 1
        for mod in model.modules():
            for k, buf in list(mod._buffers.items()):
                if buf is not None and buf.dtype == torch.bfloat16:
                    mod._buffers[k] = buf.to(torch.float16)
    gc.collect()
    torch.cuda.empty_cache()
    print(f"T4 fixes: {len(fixed)} layers → nn.Linear, fp16 compute on {compute} 4-bit layers, {cast} params cast")


fix_for_t4(model)
DEVICE = model.get_input_embeddings().weight.device
for g in range(N_GPU):
    print(f"GPU{g}: {torch.cuda.memory_allocated(g) / 2**30:.2f} GiB allocated")


def single_token_ids(strings):
    ids = []
    for s in strings:
        t = tok.encode(s, add_special_tokens=False)
        if len(t) != 1:
            return None  # never silently take the last piece of a multi-token encoding (V1 used [-1])
        ids.append(t[0])
    return ids if len(set(ids)) == len(ids) else None


LETTER_IDS = single_token_ids(LETTERS)
SPACE_IDS = single_token_ids([" " + c for c in LETTERS])
assert LETTER_IDS is not None, "A–E are not single distinct tokens — letter scoring would be invalid."
print("Letter token ids:", dict(zip(LETTERS, LETTER_IDS)), "| ' A'..' E':", SPACE_IDS)

# %% Prompts (11 variants) and prompt construction
V1_SYSTEM = ("আপনি বাংলাদেশের সংস্কৃতি, সংবাদচিত্র, দৈনন্দিন জীবন, ইতিহাস এবং ছবি বিশ্লেষণে দক্ষ একজন সহায়ক। "
             "ছবিটি মনোযোগ দিয়ে দেখুন, ছবিতে কোনো বাংলা বা ইংরেজি লেখা বা সাইনবোর্ড থাকলে তা পড়ুন এবং "
             "পাঁচটি বিকল্পের (A, B, C, D, E) মধ্য থেকে শুধুমাত্র সঠিক উত্তরটির ইংরেজি অক্ষরটি (A, B, C, D বা E) নির্বাচন করুন।")
ANSWER_LINE = "শুধুমাত্র সঠিক বিকল্পের ইংরেজি অক্ষরটি (A, B, C, D, বা E) লিখুন:"


def v1_user(q, opts):
    block = "\n".join(f"{l}) {o}" for l, o in zip(LETTERS, opts))
    return f"প্রশ্ন: {q.strip()}\n\nবিকল্পসমূহ:\n{block}\n\n{ANSWER_LINE}"


def short_user(q, opts):
    return q.strip() + "\n" + "\n".join(f"{l}) {o}" for l, o in zip(LETTERS, opts)) + "\nউত্তর (A–E):"


def structured_user(q, opts):
    block = "\n".join(f"{l}) {o}" for l, o in zip(LETTERS, opts))
    return f"[প্রশ্ন]\n{q.strip()}\n\n[বিকল্প]\n{block}\n\n[নির্দেশ]\n{ANSWER_LINE}\n\n[উত্তর]"


PROMPTS = {
    "v1_original": dict(system=V1_SYSTEM, user=v1_user),
    "short_bn": dict(system=None, user=short_user),
    "detailed_bn": dict(system=(
        "আপনি বাংলাদেশের সংবাদচিত্র, সংস্কৃতি, ইতিহাস, ভূগোল, উৎসব, খাবার, প্রকৃতি ও দৈনন্দিন জীবন সম্পর্কে দক্ষ একজন "
        "বিশ্লেষক। প্রথমে ছবির মূল বিষয়, মানুষ, বস্তু, স্থান ও কাজ লক্ষ করুন; ছবিতে কোনো লেখা থাকলে তা পড়ুন; তারপর "
        "প্রশ্নটি বুঝে পাঁচটি বিকল্পের সাথে মিলিয়ে দেখুন। সবচেয়ে সঠিক একটি বিকল্প বেছে নিয়ে শুধু তার ইংরেজি অক্ষর "
        "(A, B, C, D বা E) লিখুন।"), user=v1_user),
    "bilingual": dict(system=(
        "You are an expert on Bangladesh — its news photography, culture, history, geography and daily life. "
        "Look at the image carefully, read any Bangla or English text in it, and answer the Bangla multiple-choice "
        "question with a single letter (A, B, C, D or E).\n" + V1_SYSTEM), user=v1_user),
    "english": dict(system=(
        "You are an expert visual question answering assistant for Bangladeshi news photos. The question and "
        "options are in Bangla. Examine the image, read any text in it, and reply with only the letter (A–E) of "
        "the correct option."), user=lambda q, o: v1_user(q, o).replace(ANSWER_LINE, "Answer with one letter (A–E):")),
    "visual_evidence": dict(system=V1_SYSTEM + " উত্তরটি অবশ্যই ছবিতে দেখা যায় এমন প্রমাণের ওপর ভিত্তি করে দিন; "
                                               "অনুমানের চেয়ে ছবির দৃশ্যমান তথ্যকে অগ্রাধিকার দিন।", user=v1_user),
    "ocr_focus": dict(system=V1_SYSTEM + " ছবিতে থাকা যেকোনো লেখা — শিরোনাম, ব্যানার, সাইনবোর্ড, প্ল্যাকার্ড, পোস্টার, "
                                         "পণ্যের গায়ের লেখা — অক্ষরে অক্ষরে পড়ুন এবং বিকল্পের শব্দের সাথে হুবহু মিলিয়ে দেখুন।",
                      user=v1_user),
    "scene_focus": dict(system=V1_SYSTEM + " প্রয়োজনে বস্তু বা মানুষ গুনে দেখুন, কে কোথায় আছে (বাঁ/ডান/সামনে/পেছনে) "
                                           "তা খেয়াল করুন এবং দৃশ্যটি কোন ঘটনা বা কাজের তা বুঝুন।", user=v1_user),
    "elimination": dict(system=V1_SYSTEM + " প্রতিটি বিকল্প ছবির সাথে মিলিয়ে ভুল বিকল্পগুলো বাদ দিন, তারপর "
                                           "অবশিষ্ট সঠিক বিকল্পটির অক্ষর লিখুন।", user=v1_user),
    "no_guess": dict(system=V1_SYSTEM + " আন্দাজে উত্তর দেবেন না: যে বিকল্পটি ছবির দৃশ্যমান প্রমাণ ও প্রসঙ্গের সাথে "
                                        "সবচেয়ে বেশি সামঞ্জস্যপূর্ণ, কেবল সেটিই বেছে নিন।", user=v1_user),
    "structured": dict(system=V1_SYSTEM, user=structured_user),
}
OTEXT_LINE = "সঠিক বিকল্পটির লেখা হুবহু লিখুন:"
PREFILL = "উত্তর:"


def apply_template(messages, think=False):
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                         enable_thinking=bool(think))
    if not think:  # V1's guard: make sure the empty thought block is closed so the next token is the answer
        if text.endswith("<|turn>model\n"):
            text += "<|channel>thought\n<channel|>"
        elif text.endswith("<|channel>thought\n"):
            text += "<channel|>"
    return text


def view_images(row, view, img_mode="v1"):
    img = load_image(row, img_mode)
    if view == "full":
        return [img], None
    w, h = img.size
    if view == "center":
        return [img.crop((int(w * .15), int(h * .15), int(w * .85), int(h * .85)))], None
    if view == "tiles":  # full image + 2×2 overlapping tiles (labelled), all in one prompt
        tiles = [img.crop((int(x0 * w), int(y0 * h), int(x1 * w), int(y1 * h)))
                 for (x0, y0, x1, y1) in [(0, 0, .55, .55), (.45, 0, 1, .55), (0, .45, .55, 1), (.45, .45, 1, 1)]]
        labels = ["পূর্ণ ছবি:", "উপরের বাঁ অংশ:", "উপরের ডান অংশ:", "নিচের বাঁ অংশ:", "নিচের ডান অংশ:"]
        return [img] + tiles, labels
    raise ValueError(view)


def user_content(images, labels, text, noimg=False):
    content = []
    if not noimg:
        for k, _ in enumerate(images):
            if labels:
                content.append({"type": "text", "text": labels[k]})
            content.append({"type": "image"})
    content.append({"type": "text", "text": text})
    return content


def build_prompt(row, perm, cfg, demos=(), ocr_text=None, otext=False):
    """Returns (prompt_text, images). perm[j] = original option index shown in slot j."""
    P = PROMPTS[cfg["prompt"]]
    opts = clean_options(row)
    msgs = [{"role": "system", "content": [{"type": "text", "text": P["system"]}]}] if P["system"] else []
    images = []
    for d in demos:  # demonstrations: full image, original option order, gold answer as the model turn
        drow = ROW[d]
        dopts = clean_options(drow)
        images.append(load_image(drow, cfg.get("img", "v1")))
        ans = LETTERS[gold(drow)]
        if cfg.get("demo_fmt") == "letter_text":
            ans = f"{ans}) {dopts[gold(drow)]}"
        msgs.append({"role": "user", "content": user_content([None], None, P["user"](drow["question_bn"], dopts),
                                                             cfg.get("noimg"))})
        msgs.append({"role": "assistant", "content": [{"type": "text", "text": ans}]})
        if cfg.get("noimg"):
            images.pop()
    q_imgs, labels = view_images(row, cfg["view"], cfg.get("img", "v1"))
    text = P["user"](row["question_bn"], [opts[i] for i in perm])
    if ocr_text:
        text = f"ছবির লেখা (OCR): {ocr_text}\n\n" + text
    if otext:
        text = text.replace(ANSWER_LINE, OTEXT_LINE)
    msgs.append({"role": "user", "content": user_content(q_imgs, labels, text, cfg.get("noimg"))})
    if not cfg.get("noimg"):
        images += q_imgs
    prompt = apply_template(msgs, think=cfg.get("think", 0))
    if cfg.get("mode") == "prefill" and not cfg.get("think"):
        prompt += PREFILL
    return prompt, images


# %% Scoring engine with persistent cache (+ verified prefix-KV reuse across option orders)
CACHE = {}
CACHE_FILE = CACHE_DIR / f"scores_{int(time.time())}.jsonl"
for f in sorted(set(INPUT.rglob("exp_cache/*.jsonl")) | set(CACHE_DIR.glob("*.jsonl"))):
    with open(f, encoding="utf-8") as handle:
        for line in handle:
            try:
                rec = json.loads(line)
                CACHE[rec["key"]] = rec
            except ValueError:
                pass
print(f"Score cache: {len(CACHE):,} records loaded")
_cache_out = open(CACHE_FILE, "a", encoding="utf-8")

KEY_FIELDS = ["prompt", "soft", "view", "mode", "demo_fmt", "noimg", "think", "ocr", "img"]


def req_key(rid, cfg, perm, demos, kind="letter"):
    spec = {k: cfg.get(k) for k in KEY_FIELDS}
    spec.update(perm=list(perm), demos=list(demos), kind=kind)
    if cfg.get("mode") != "prefill":
        spec["mode"] = "letter"
    return rid + "|" + hashlib.md5(json.dumps(spec, sort_keys=True).encode()).hexdigest()


def save_rec(rec):
    global _cache_out
    CACHE[rec["key"]] = rec
    if _cache_out.closed:  # e.g. a cell re-run after the final cell closed the file
        _cache_out = open(CACHE_FILE, "a", encoding="utf-8")
    _cache_out.write(json.dumps(rec, ensure_ascii=False) + "\n")
    _cache_out.flush()


def to_device(enc):
    out = {}
    for k, v in enc.items():
        if torch.is_tensor(v):
            v = v.to(DEVICE)
            if k.startswith("pixel_values"):
                v = v.to(DTYPE)
        out[k] = v
    return out


def encode(texts, images_list, soft):
    imgs = images_list if any(len(x) for x in images_list) else None
    return processor(text=texts, images=imgs, padding=True, return_tensors="pt",
                     images_kwargs={"max_soft_tokens": soft})


def last_features(logits_row):
    lg = logits_row.float()
    return dict(L=lg[LETTER_IDS].tolist(), S=lg[SPACE_IDS].tolist() if SPACE_IDS else None,
                lse=float(torch.logsumexp(lg, 0)))


def model_call(**kw):
    """Forward with OOM diagnostics: retry once after clearing the cache, then re-raise with memory info."""
    try:
        return model(**kw)
    except torch.cuda.OutOfMemoryError:
        gc.collect()
        torch.cuda.empty_cache()
        try:
            return model(**kw)
        except torch.cuda.OutOfMemoryError:
            mem = {g: f"{torch.cuda.memory_allocated(g) / 2**30:.1f}/{torch.cuda.get_device_properties(g).total_memory / 2**30:.1f} GiB"
                   for g in range(N_GPU)}
            print("CUDA OOM at sequence length", kw.get("input_ids").shape, "memory:", mem,
                  "→ lower BATCH_SIZE / soft tokens / shots, or raise GPU headroom in MAX_MEMORY")
            raise


@torch.inference_mode()
def run_full(batch):
    """batch: list of (key, rid, prompt, images, soft). One padded forward; returns records."""
    t0 = time.time()
    enc = encode([b[2] for b in batch], [b[3] for b in batch], batch[0][4])
    out = model_call(**to_device(enc), logits_to_keep=1, use_cache=False)
    dt = (time.time() - t0) / len(batch)
    return [dict(key=b[0], id=b[1], sec=dt, ntok=int(enc["attention_mask"][k].sum()), **last_features(out.logits[k, -1]))
            for k, b in enumerate(batch)]


@torch.inference_mode()
def run_prefix_group(group, span=False, max_cut=None):
    """group: list of (key, rid, prompt, images, soft) sharing images and a long common prefix (same row, different
    option order). Runs the shared prefix once, then each suffix on a copy of the KV cache."""
    t0 = time.time()
    encs = [encode([g[2]], [g[3]], g[4]) for g in group]
    ids = [e["input_ids"][0] for e in encs]
    lcp = 0
    m = min(len(x) for x in ids)
    while lcp < m and all(int(x[lcp]) == int(ids[0][lcp]) for x in ids):
        lcp += 1
    cut = min(lcp, m - 1) - (1 if span else 0)
    if max_cut is not None:  # e.g. options sharing their first word must not move the cut past the answer start
        cut = min(cut, max_cut)
    e0 = encs[0]
    pre = {k: (v[:, :cut] if k in ("input_ids", "attention_mask", "mm_token_type_ids") else v) for k, v in e0.items()}
    out = model_call(**to_device(pre), use_cache=True, logits_to_keep=1)
    cache = out.past_key_values
    recs = []
    for g, x in zip(group, ids):
        suf = x[cut:].unsqueeze(0).to(DEVICE)
        o = model_call(input_ids=suf, attention_mask=torch.ones(1, len(x), dtype=torch.long, device=DEVICE),
                       cache=deepcopy(cache), use_cache=True, logits_to_keep=0 if span else 1)
        if span:
            recs.append((g, x, cut, o.logits[0].float()))
        else:
            recs.append(dict(key=g[0], id=g[1], ntok=len(x), **last_features(o.logits[0, -1])))
        del o
    del cache, out
    if span:
        return recs, time.time() - t0
    dt = (time.time() - t0) / len(group)
    for r in recs:
        r["sec"] = dt
    return recs


def verify_prefix_cache():
    """Run one real row both ways; enable prefix reuse only if logits agree (fp16 tolerance)."""
    r = ROW[TUNE[0]]
    items = []
    for perm in [(0, 1, 2, 3, 4), (1, 2, 3, 4, 0)]:
        p, im = build_prompt(r, perm, BASE_CONFIG)
        items.append(("verify", r["id"], p, im, BASE_CONFIG["soft"]))
    full = [run_full([it])[0] for it in items]
    pref = run_prefix_group(items)
    diff = max(np.abs(np.array(a["L"]) - np.array(b["L"])).max() for a, b in zip(full, pref))
    ok = diff < (0.15 if HAS_CUDA else 1e-3) and all(np.argmax(a["L"]) == np.argmax(b["L"]) for a, b in zip(full, pref))
    print(f"Prefix-cache check: max |Δ letter logit| = {diff:.4f} → {'ENABLED' if ok else 'disabled'}; "
          f"full {np.mean([f['sec'] for f in full]):.2f}s/prompt vs prefix {np.mean([f['sec'] for f in pref]):.2f}s/prompt")
    return ok


USE_PREFIX = verify_prefix_cache() if PREFIX_CACHE == "auto" else bool(PREFIX_CACHE)

# ---- demonstration selection (support pool only; near-duplicate images of the query are blocked) ----
from sklearn.feature_extraction.text import TfidfVectorizer as _Tfidf

_qtext = lambda r: r["question_bn"] + " " + " ".join(clean_options(r))
_tfidf = _Tfidf(analyzer="char_wb", ngram_range=(2, 4), min_df=1, sublinear_tf=True)
_tfidf.fit([_qtext(ROW[i]) for i in SUPPORT + list(EVAL_ALL)])  # unsupervised (no labels)
SUP_Q = _tfidf.transform([_qtext(ROW[i]) for i in SUPPORT])
SUP_GOLD = np.array([gold(ROW[i]) for i in SUPPORT])
IMG_EMB = {}


@torch.inference_mode()
def image_embeddings(ids, soft=70):
    """Mean-pooled Gemma vision-tower features (no extra model download). Cached to disk."""
    f = OUTPUT / "img_emb.npz"
    if not IMG_EMB:
        for g_ in [f, *INPUT.rglob("img_emb.npz")]:
            if Path(g_).is_file():
                z = np.load(g_, allow_pickle=True)
                IMG_EMB.update(dict(zip(z["ids"], z["e"])))
    todo = [i for i in ids if i not in IMG_EMB]
    for i in tqdm(todo, desc="image embeddings"):
        enc = processor.image_processor([load_image(ROW[i], "exif")], return_tensors="pt", max_soft_tokens=soft)
        feats = model.model.get_image_features(pixel_values=enc["pixel_values"].to(DEVICE, DTYPE),
                                               image_position_ids=enc["image_position_ids"].to(DEVICE))
        v = feats.last_hidden_state.float().mean(0).cpu().numpy()
        IMG_EMB[i] = v / (np.linalg.norm(v) + 1e-8)
    if todo:
        np.savez(f, ids=np.array(list(IMG_EMB)), e=np.stack(list(IMG_EMB.values())))
    return np.stack([IMG_EMB[i] for i in ids])


def select_demos(rid, k, strategy):
    if k == 0:
        return []
    allowed = np.array([hamming(DHASH[s], DHASH[rid]) > 6 and ROW[s]["image"] != ROW[rid]["image"]
                        for s in SUPPORT])
    r_ = random.Random(f"{RANDOM_SEED}-{rid}-{strategy}")
    cand = np.nonzero(allowed)[0]
    if strategy == "fixed":
        order = random.Random(RANDOM_SEED).sample(range(len(SUPPORT)), min(50, len(SUPPORT)))
        pick = [j for j in order if allowed[j]][:k]
    elif strategy == "random":
        pick = r_.sample(list(cand), k)
    elif strategy == "balanced":  # distinct gold letters
        pick, seen = [], set()
        for j in r_.sample(list(cand), len(cand)):
            if SUP_GOLD[j] not in seen:
                pick.append(j)
                seen.add(SUP_GOLD[j])
            if len(pick) == k:
                break
    else:
        qs = (SUP_Q @ _tfidf.transform([_qtext(ROW[rid])]).T).toarray().ravel()
        if strategy == "qsim":
            sim = qs
        else:
            E = image_embeddings(SUPPORT)
            iv = image_embeddings([rid])[0]
            isim = E @ iv
            sim = isim if strategy == "isim" else 0.5 * (qs - qs.mean()) / (qs.std() + 1e-8) + \
                0.5 * (isim - isim.mean()) / (isim.std() + 1e-8)
        sim = np.where(allowed, sim, -np.inf)
        pick = list(np.argsort(-sim)[:k])[::-1]  # most similar demo placed last (closest to the query)
    return [SUPPORT[j] for j in pick]


def expand(cfg, ids, perms=None):
    perms = perms or cyclic_perms(cfg.get("n_perms", 1))
    reqs = []
    for rid in ids:
        demos = select_demos(rid, cfg.get("shots", 0), cfg.get("strategy", "none"))
        for perm in perms:
            reqs.append((req_key(rid, cfg, perm, demos), rid, perm, demos))
    return reqs


def cyclic_perms(n):
    return [tuple((k + j) % 5 for j in range(5)) for k in range(n)]


OCR_TEXT = {}
FAILED = []


def safe_full(batch):
    """Batched forward; on OOM retry one prompt at a time; a prompt that still OOMs is logged and skipped."""
    try:
        for rec in run_full(batch):
            save_rec(rec)
        return
    except torch.cuda.OutOfMemoryError:
        gc.collect()
        torch.cuda.empty_cache()
    for item in batch:
        try:
            save_rec(run_full([item])[0])
        except torch.cuda.OutOfMemoryError:
            FAILED.append(item[0])
            print(f"  skipped {item[1]} (OOM even at batch 1)")
            gc.collect()
            torch.cuda.empty_cache()


def run_requests(cfg, reqs, desc=""):
    """Compute every uncached request. Groups same-row requests to reuse the prefix cache."""
    todo = [r for r in reqs if r[0] not in CACHE]
    if not todo:
        return
    by_row = defaultdict(list)
    for r in todo:
        by_row[r[1]].append(r)
    soft = cfg["soft"] if cfg["view"] != "tiles" else TILE_SOFT
    t_start, n_done = time.time(), 0
    singles = []
    bar = tqdm(total=len(todo), desc=desc or "scoring", leave=False)
    for rid, items in by_row.items():
        row = ROW[rid]
        built = []
        for key, _, perm, demos in items:
            prompt, imgs = build_prompt(row, perm, cfg, demos, ocr_text=OCR_TEXT.get(rid) if cfg.get("ocr") != "none" else None)
            built.append((key, rid, prompt, imgs, soft))
        if cfg.get("think"):
            for b in built:
                save_rec(run_thinking(b, cfg))
                bar.update(1)
            continue
        if USE_PREFIX and len(built) > 1:
            try:
                for rec in run_prefix_group(built):
                    save_rec(rec)
                bar.update(len(built))
            except torch.cuda.OutOfMemoryError:
                print(f"  OOM in prefix group for {rid} → falling back to one prompt at a time")
                gc.collect()
                torch.cuda.empty_cache()
                singles += built
        else:
            singles += built
        bs = 1 if cfg.get("shots") or cfg["view"] == "tiles" else BATCH_SIZE
        while len(singles) >= bs:
            safe_full(singles[:bs])
            bar.update(bs)
            singles = singles[bs:]
        n_done += 1
        if n_done % 50 == 0:
            gc.collect()
            if HAS_CUDA:
                torch.cuda.empty_cache()
    for k in range(0, len(singles), BATCH_SIZE):
        safe_full(singles[k:k + BATCH_SIZE])
        bar.update(len(singles[k:k + BATCH_SIZE]))
    bar.close()
    print(f"  {desc}: {len(todo)} prompts in {time.time() - t_start:.0f}s")


@torch.inference_mode()
def run_thinking(item, cfg):
    """Thinking mode: generate a bounded thought, close it, then read the answer-letter distribution.
    UNVERIFIED on the real 31B model (thought delimiters are taken from the Gemma 4 chat template)."""
    key, rid, prompt, imgs, soft = item
    t0 = time.time()
    enc = encode([prompt], [imgs], soft)
    gen = model.generate(**to_device(enc), max_new_tokens=cfg["think"], do_sample=False)
    new = tok.decode(gen[0, enc["input_ids"].shape[1]:], skip_special_tokens=False)
    end = new.find("<channel|>")
    thought = new[:end + len("<channel|>")] if end >= 0 else new + "<channel|>"
    if not thought.startswith("<|channel>"):
        thought = "<|channel>thought\n" + thought
    rec = run_full([(key, rid, prompt + thought, imgs, soft)])[0]
    rec.update(sec=time.time() - t0, think_len=len(new), closed=end >= 0)
    return rec


# ---- assembling cached records into per-row, per-view arrays and aggregating them ----
def collect(cfg, ids, perms=None):
    """Returns dict with V (n, n_views, 5) slot-order logits, P (n_views perms), sec per row, letter mass."""
    perms = perms or cyclic_perms(cfg.get("n_perms", 1))
    kind = "S" if cfg.get("mode") == "prefill" else "L"
    V, sec, mass, ok = [], [], [], []
    for rid in ids:
        demos = select_demos(rid, cfg.get("shots", 0), cfg.get("strategy", "none"))
        recs = [CACHE.get(req_key(rid, cfg, p, demos)) for p in perms]
        if any(r is None for r in recs):
            ok.append(False)
            continue
        ok.append(True)
        v = np.array([r[kind] for r in recs])
        V.append(v)
        sec.append(sum(r["sec"] for r in recs))
        mass.append(np.mean([np.exp(np.logaddexp.reduce(np.array(r[kind])) - r["lse"]) for r in recs]))
    ids_ok = [i for i, o in zip(ids, ok) if o]
    return dict(ids=ids_ok, V=np.array(V), perms=perms, sec=float(np.mean(sec)) if sec else None,
                mass=np.array(mass))


def to_original(V, perms, T=1.0, slot_bias=None):
    """Per view: logits/T − slot bias → log-softmax over slots → map slot j back to original option perm[j].
    Returns (n, n_views, 5) log-probs in ORIGINAL option order."""
    Z = V / T
    if slot_bias is not None:
        Z = Z - np.asarray(slot_bias)[None, None, :]
    LP = log_softmax_np(Z)
    out = np.empty_like(LP)
    for v, perm in enumerate(perms):
        out[:, v, list(perm)] = LP[:, v, :]
    return out


def aggregate(LPo, method="mean_logprob"):
    """LPo: (n, n_views, 5) log-probs in original order → (n, 5) scores."""
    if method == "mean_logprob":
        return LPo.mean(1)
    if method == "mean_prob":
        return np.log(np.exp(LPo).mean(1) + 1e-12)
    if method == "mean_logit":  # log-probs are logits up to a per-view constant
        return log_softmax_np(LPo.mean(1))
    if method == "borda":
        ranks = LPo.argsort(-1).argsort(-1)  # 0 = worst
        return ranks.mean(1) + 1e-3 * LPo.mean(1)
    if method == "vote":
        votes = np.zeros(LPo.shape[::2])
        for v in range(LPo.shape[1]):
            votes[np.arange(len(LPo)), LPo[:, v].argmax(1)] += 1
        return votes + 1e-3 * LPo.mean(1)
    if method == "conf_weighted":
        w = np.exp(LPo).max(2, keepdims=True)
        return (LPo * w).sum(1) / w.sum(1)
    raise ValueError(method)


def evaluate(exp_id, cfg, ids, desc, perms=None, agg="mean_logprob", group=""):
    """Run (missing) inference for cfg on ids, aggregate, register. Returns the summary row."""
    reqs = expand(cfg, ids, perms)
    t0 = time.time()
    run_requests(cfg, reqs, desc=exp_id)
    GPU_MIN[exp_id] = (time.time() - t0) / 60
    C = collect(cfg, ids, perms)
    if len(C["ids"]) < len(ids):
        print(f"  {exp_id}: {len(ids) - len(C['ids'])} rows missing (failed requests) — scored on the rest")
    scores = aggregate(to_original(C["V"], C["perms"]), agg)
    return register(exp_id, C["ids"], scores, desc, sec_per_row=C["sec"],
                    prompts_per_row=len(C["perms"]), config=dict(cfg, n_perms=len(C["perms"])), group=group)


GPU_MIN = {}   # wall-clock minutes of NEW inference per experiment (0 when everything came from the cache)
NOIMG = {}


def budget_ok(name, prompts, factor=1.0):
    """Scout preset: skip a GPU experiment if its estimated time would exceed the remaining budget."""
    if PRESET != "scout3h":
        return True
    sec = RESULTS[BASELINE_ID]["sec_per_row"] if BASELINE_ID in RESULTS and RESULTS[BASELINE_ID]["sec_per_row"] else 4.5
    est = prompts * sec * factor / 60
    left = (SCOUT_BUDGET_H * 3600 - (time.time() - RUN_START)) / 60
    ok = est <= left
    print(f"[budget] {name}: ~{est:.0f} min estimated, {left:.0f} min left → {'RUN' if ok else 'SKIP'}")
    return ok


def cfg_with(**kw):
    c = dict(BASE_CONFIG)
    c.update(kw)
    return c


# %% Self-tests (run before any experiment; cheap): mapping, aggregation, keys, splits, demo leakage, prompts
def _selftests():
    r_ = np.random.default_rng(0)
    # (1) slot → original mapping, checked element-wise for random permutations
    V = r_.normal(size=(7, 4, 5))
    perms = [tuple(r_.permutation(5)) for _ in range(4)]
    out = to_original(V, perms)
    LP = log_softmax_np(V)
    for v, perm in enumerate(perms):
        for j in range(5):
            assert np.allclose(out[:, v, perm[j]], LP[:, v, j])
    # (2) cyclic perms == V1's predict_tta (options[s:]+options[:s], then np.roll(p, s))
    for k, perm in enumerate(cyclic_perms(5)):
        opts = list(range(5))
        assert list(perm) == opts[k:] + opts[:k]
        p = np.exp(LP[0, 0])
        assert np.allclose(np.exp(to_original(V[:1, :1], [perm])[0, 0]), np.roll(p, k))
    # (3) a model that always prefers one option (whatever its slot) is recovered by every aggregator
    Vt = np.zeros((3, 5, 5))
    for v, perm in enumerate(cyclic_perms(5)):
        Vt[:, v, list(perm).index(2)] = 3.0     # option 2 sits in slot perm.index(2)
    for m in ["mean_logprob", "mean_prob", "mean_logit", "borda", "vote", "conf_weighted"]:
        assert (aggregate(to_original(Vt, cyclic_perms(5)), m).argmax(1) == 2).all(), m
    # (4) cache keys separate everything that changes the prompt
    k0 = req_key("x", BASE_CONFIG, (0, 1, 2, 3, 4), [])
    assert k0 == req_key("x", dict(BASE_CONFIG, n_perms=5, strategy="qsim"), (0, 1, 2, 3, 4), [])
    for changed in [dict(BASE_CONFIG, prompt="short_bn"), dict(BASE_CONFIG, soft=280), dict(BASE_CONFIG, img="exif"),
                    dict(BASE_CONFIG, mode="prefill"), dict(BASE_CONFIG, noimg=True)]:
        assert req_key("x", changed, (0, 1, 2, 3, 4), []) != k0
    assert req_key("x", BASE_CONFIG, (1, 2, 3, 4, 0), []) != k0 and req_key("x", BASE_CONFIG, (0, 1, 2, 3, 4), ["d"]) != k0
    # (5) splits are deterministic and disjoint; V100 is a prefix of every larger split
    rng2 = np.random.default_rng(RANDOM_SEED)
    assert [train_data[i]["id"] for i in rng2.choice(pool, size=len(SPLITS["quick"]), replace=False)] == SPLITS["quick"]
    assert SPLITS["medium"][:len(SPLITS["quick"])] == SPLITS["quick"] == SPLITS["large"][:len(SPLITS["quick"])]
    # (6) demos: support pool only, never the query's (near-)duplicate image, actually present in the prompt
    for rid in SPLITS["quick"][:10]:
        for strat in ["fixed", "random", "balanced", "qsim"]:
            for d in select_demos(rid, 2, strat):
                assert d in set(SUPPORT) and d not in EVAL_ALL and hamming(DHASH[d], DHASH[rid]) > 6
    rid = SPLITS["quick"][0]
    demos = select_demos(rid, 2, "qsim")
    p2, im2 = build_prompt(ROW[rid], (0, 1, 2, 3, 4), dict(BASE_CONFIG, shots=2), demos)
    p0, im0 = build_prompt(ROW[rid], (0, 1, 2, 3, 4), BASE_CONFIG)
    assert len(im2) == 3 and len(im0) == 1
    assert all(ROW[d]["question_bn"].strip() in p2 for d in demos) and ROW[rid]["question_bn"].strip() in p2
    assert p2.count("<|turn>model") == 3, "demo answers must be model turns"
    gold_letters = [LETTERS[gold(ROW[d])] for d in demos]
    assert all(f"<|turn>model\n{g}" in p2 or f"<|turn>model\n<|channel>thought\n<channel|>{g}" in p2
               for g in gold_letters), "demo gold answers missing from the prompt"
    assert gold(ROW[rid]) is not None and f"<|turn>model\n{LETTERS[gold(ROW[rid])]}<turn|>" not in p2[-200:]
    pn, imn = build_prompt(ROW[rid], (0, 1, 2, 3, 4), dict(BASE_CONFIG, noimg=True))
    assert len(imn) == 0 and "<|image|>" not in pn and "<image_soft_token>" not in pn
    print("Self-tests passed: permutation mapping (= V1 np.roll), aggregators, cache keys, splits, demo leakage, "
          "demo presence, no-image prompt.")
    print("2-shot prompt (truncated, images shown as placeholders):\n", p2[:250].replace("\n", " | "), "...",
          p2[-160:].replace("\n", " | "))


_selftests()


# %% Section 3 — baseline reproduction (V1 exact on V100, then the tuning split)
if RUN_BASELINE:
    print(evaluate("E00_v1_repro_V100", BASE_CONFIG, SPLITS["quick"], "V1 exact reproduction (historical 0.86)"))
    print(evaluate(BASELINE_ID, BASE_CONFIG, TUNE, f"V1 baseline on tuning split ({VALIDATION_MODE})"))
    detail(BASELINE_ID)

# %% Token / scoring sanity checks (letter tokens, prompt tail, logits vs constrained generation)
if RUN_TOKEN_CHECKS:
    r = ROW[SCREEN[0]]
    p, im = build_prompt(r, (0, 1, 2, 3, 4), BASE_CONFIG)
    print("Prompt tail:", repr(p[-80:]))
    enc = encode([p], [im], BASE_CONFIG["soft"])
    print("Last 6 input tokens:", [tok.decode([int(t)]) for t in enc["input_ids"][0, -6:]],
          "| image tokens:", int((enc["input_ids"] == getattr(processor, "image_token_id", -1)).sum()))
    agree, mass = 0, []
    n_chk = min(10 if PRESET == "scout3h" else 20, len(SCREEN))
    with torch.inference_mode():
        for rid in SCREEN[:n_chk]:
            p, im = build_prompt(ROW[rid], (0, 1, 2, 3, 4), BASE_CONFIG)
            enc = to_device(encode([p], [im], BASE_CONFIG["soft"]))
            lg = model(**enc, logits_to_keep=1, use_cache=False).logits[0, -1].float()
            top = torch.topk(torch.softmax(lg, -1), 3)
            mass.append(float(torch.softmax(lg, -1)[LETTER_IDS].sum()))
            gen = model.generate(**enc, max_new_tokens=3, do_sample=False)
            text = tok.decode(gen[0, enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            agree += int(text[:1] == LETTERS[int(lg[LETTER_IDS].argmax())])
    print(f"Greedy generation starts with the argmax letter in {agree}/{n_chk} rows; "
          f"mean probability mass on A–E = {np.mean(mass):.4f} (min {np.min(mass):.4f})")

# %% Section 5a — prompt ablations: screen on V100, promote the best to the tuning split
BEST = dict(BASE_CONFIG)  # running best settings, filled by the experiments below


def promote(prefix, variants, key_name):
    """variants: {name: cfg}. Screen on SCREEN rows, promote top-K (+baseline) to TUNE, return the best cfg."""
    screen = {}
    for name, cfg in variants.items():
        row = evaluate(f"{prefix}_screen_{name}", cfg, SCREEN, f"{key_name}={name} (screen)", group=prefix)
        screen[name] = row["acc"]
    ranked = sorted(screen, key=lambda n: -screen[n])
    print(f"{prefix} screen ranking:", {n: round(screen[n], 3) for n in ranked})
    keep = ranked[:PROMOTE_TOP_K]
    tune = {}
    for name in keep:
        row = evaluate(f"{prefix}_{name}", variants[name], TUNE, f"{key_name}={name}", group=prefix)
        tune[name] = row["acc"]
    # compare with the CURRENT best settings (not V1), on the same rows
    ref = evaluate(f"{prefix}_ref_current_best", dict(BEST), TUNE, f"current best before {key_name} change",
                   group=prefix)
    base_acc = ref["acc"]
    best = max(tune, key=lambda n: tune[n])
    gain = tune[best] - base_acc
    keep_it = gain >= PROMOTE_MIN_GAIN
    print(f"{prefix}: best on tuning split = {best} ({tune[best]:.4f}) vs current best {base_acc:.4f} "
          f"(Δ {gain:+.4f}) → {'ADOPT' if keep_it else 'keep current'}")
    return best, keep_it


RUN_PROMPT_ABLATIONS = RUN_PROMPT_ABLATIONS and budget_ok("prompt wordings", len(PROMPT_VARIANTS or PROMPTS) * len(SCREEN))
if RUN_PROMPT_ABLATIONS:
    names = PROMPT_VARIANTS or [n for n in PROMPTS if n != "v1_original"]
    best_prompt, better = promote("A_prompt", {n: cfg_with(prompt=n) for n in names}, "prompt")
    if better:
        BEST["prompt"] = best_prompt

# %% Section 6a — answer-scoring modes (bare letter / " A" / "উত্তর:" prefill / combined)
RUN_SCORING_MODES = RUN_SCORING_MODES and budget_ok("scoring modes (prefill)", len(TUNE))
if RUN_SCORING_MODES:
    C = collect(BEST, TUNE)
    if len(C["ids"]) == len(TUNE):
        base_lp = to_original(C["V"], C["perms"]).mean(1)
        register("C_letter", C["ids"], base_lp, "score bare letter tokens", C["sec"], 1, BEST, "C")
        if SPACE_IDS:
            Ss, Ls = [], []
            for rid in C["ids"]:
                rec = CACHE[req_key(rid, BEST, (0, 1, 2, 3, 4),
                                    select_demos(rid, BEST.get("shots", 0), BEST.get("strategy", "none")))]
                Ss.append(rec["S"])
                Ls.append(rec["L"])
            Ss, Ls = np.array(Ss), np.array(Ls)
            register("C_space_letter", C["ids"], log_softmax_np(Ss), "score ' A'..' E' tokens (same forward)",
                     C["sec"], 1, BEST, "C")
            register("C_letter_or_space", C["ids"], log_softmax_np(np.logaddexp(Ls, Ss)),
                     "logsumexp(letter, ' letter')", C["sec"], 1, BEST, "C")
        print("Letter-token probability mass (should be ~1):", np.round(np.percentile(C["mass"], [1, 10, 50]), 4))
    print(evaluate("C_prefill", dict(BEST, mode="prefill"), TUNE, "assistant prefill 'উত্তর:' then ' A'..' E'",
                   group="C"))

# %% Section 6b — option-order TTA, aggregation methods, position bias
RUN_OPTION_TTA = RUN_OPTION_TTA and budget_ok("5 option orders", len(TUNE), 1.8 if USE_PREFIX else 4)
if RUN_OPTION_TTA:
    cfg5 = dict(BEST, n_perms=5)
    perms = cyclic_perms(5)
    if RANDOM_PERMS:
        rp = random.Random(RANDOM_SEED)
        extra = set()
        while len(extra) < RANDOM_PERMS:
            p_ = tuple(rp.sample(range(5), 5))
            if p_ not in perms:
                extra.add(p_)
        perms = perms + sorted(extra)
    run_requests(cfg5, expand(cfg5, TUNE, perms), desc="option permutations")
    C = collect(cfg5, TUNE, perms)
    LPo = to_original(C["V"], C["perms"])
    per_view = C["sec"] / len(perms)
    for k in [1, 2, 3, 5] + ([len(perms)] if len(perms) > 5 else []):
        sel = list(range(k)) if k <= 5 else list(range(len(perms)))
        if k == 2:
            sel = [0, 2]  # two well-separated cyclic shifts
        for method in ["mean_logprob", "mean_prob", "mean_logit", "borda", "vote", "conf_weighted"]:
            if k == 1 and method != "mean_logprob":
                continue
            register(f"B_perm{k}_{method}", C["ids"], aggregate(LPo[:, sel], method),
                     f"{k} option orders, {method}", per_view * k if not USE_PREFIX else None, k,
                     dict(cfg5, n_perms=k), "B")
            if USE_PREFIX:  # prefix reuse makes extra orders cheap: estimate from the measured mixture
                RESULTS[f"B_perm{k}_{method}"]["sec_per_row"] = C["sec"] * k / len(perms) if k > 1 else \
                    RESULTS[BASELINE_ID]["sec_per_row"] if BASELINE_ID in RESULTS else None
    # position preference (slot) vs letter frequency (data) — separated by the permutations
    slot_pref = log_softmax_np(C["V"]).mean((0, 1))
    slot_pref -= slot_pref.mean()
    hit = np.zeros(5)
    for v, perm in enumerate(C["perms"][:5]):
        pv = C["V"][:, v].argmax(1)
        hit += np.bincount(pv, minlength=5)
    print("Model slot preference (mean log-prob per displayed slot, centred):", dict(zip(LETTERS, slot_pref.round(3))))
    print("Predicted slot frequency across 5 cyclic orders:", dict(zip(LETTERS, (hit / hit.sum()).round(3))))
    print("Gold letter frequency in support pool:", dict(zip(LETTERS, SUPPORT_PRIOR.round(3))))
    flips = (LPo[:, :5].argmax(2) != LPo[:, :1].argmax(2)).any(1).mean()
    print(f"Rows whose prediction changes with option order: {flips:.3f}")
    # mapping self-test: identity of the inverse permutation
    for perm in C["perms"]:
        z = np.arange(5.0)[None, None, :]
        back = to_original(np.log(np.exp(z) + 0), [perm])[0, 0]
        assert np.allclose(back[list(perm)], log_softmax_np(z)[0, 0]), "permutation mapping bug"

# %% Section 6c — language-prior subtraction (no-image pass; contrastive / PMI-style scoring)
RUN_NOIMAGE_PRIOR = RUN_NOIMAGE_PRIOR and budget_ok("no-image pass", len(TUNE), 0.3)
if RUN_NOIMAGE_PRIOR:
    print(evaluate("G_text_only_model", dict(BEST, noimg=True), TUNE, "same prompt WITHOUT the image", group="G"))
    Ci, Cn = collect(BEST, TUNE), collect(dict(BEST, noimg=True), TUNE)
    common = [i for i in Ci["ids"] if i in set(Cn["ids"])]
    ii = [Ci["ids"].index(i) for i in common]
    nn_ = [Cn["ids"].index(i) for i in common]
    LPi = to_original(Ci["V"], Ci["perms"]).mean(1)[ii]
    LPn = to_original(Cn["V"], Cn["perms"]).mean(1)[nn_]
    NOIMG = dict(zip(common, LPn))
    for lam in [0.1, 0.2, 0.3, 0.5]:
        register(f"G_pmi_{lam}", common, LPi - lam * LPn, f"log p(img) − {lam}·log p(no img)  (λ fixed, not tuned)",
                 None, 2, BEST, "G")

# %% Section 7a — image resolution (max_soft_tokens)
RUN_RESOLUTION = RUN_RESOLUTION and budget_ok("image resolution", len(SCREEN), sum({70: .2, 140: .3, 280: .55, 560: 1, 1120: 2.3}[x] for x in SOFT_GRID) + 1)
if RUN_RESOLUTION:
    best_soft, better = promote("D_soft", {str(s): dict(BEST, soft=s) for s in SOFT_GRID if s != BEST["soft"]},
                                "max_soft_tokens")
    if better:
        BEST["soft"] = int(best_soft)
    def _differs(rid):
        with Image.open(DATA / ROW[rid]["image"]) as im:
            return (im.getexif().get(274, 1) != 1 or im.mode in ("P", "LA", "RGBA", "PA") or max(im.size) > 2048)
    n_diff = sum(_differs(i) for i in TUNE)
    print(f"Images whose EXIF-corrected loading differs from V1's: {n_diff}/{len(TUNE)}")
    if n_diff:
        best_img, better = promote("D_img", {"exif": dict(BEST, img="exif")}, "image loading")
        if better:
            BEST["img"] = "exif"
    else:
        print("  → identical inputs for every question; EXIF experiment skipped (no effect possible).")

# %% Section 7b — image views / visual TTA (centre crop, full + 2×2 tiles) and view ensembling
RUN_IMAGE_TTA = RUN_IMAGE_TTA and budget_ok("image views", len(SCREEN), sum({"center": 1, "tiles": 2.2}[v] for v in VIEW_GRID))
if RUN_IMAGE_TTA:
    best_view, better = promote("D_view", {v: dict(BEST, view=v) for v in VIEW_GRID}, "view")
    Cf = collect(BEST, TUNE)
    for v in VIEW_GRID:
        Cv = collect(dict(BEST, view=v), TUNE)
        common = [i for i in Cf["ids"] if i in set(Cv["ids"])]
        if len(common) < len(TUNE) * 0.9:
            continue
        a = to_original(Cf["V"], Cf["perms"]).mean(1)[[Cf["ids"].index(i) for i in common]]
        b = to_original(Cv["V"], Cv["perms"]).mean(1)[[Cv["ids"].index(i) for i in common]]
        register(f"D_viewens_full+{v}", common, (a + b) / 2, f"average of full view and {v}",
                 (Cf["sec"] or 0) + (Cv["sec"] or 0), 2, BEST, "D")
    if better:
        BEST["view"] = best_view

# %% Section 5b — in-context learning (real one/few-shot; demos only from the support pool)
RUN_FEWSHOT = RUN_FEWSHOT and budget_ok("few-shot", len(SCREEN), sum(k + 1 for k, _ in FEWSHOT_GRID) * 1.1)
if RUN_FEWSHOT:
    variants = {f"{k}shot_{s}": dict(BEST, shots=k, strategy=s) for k, s in FEWSHOT_GRID}
    best_fs, better = promote("E_fewshot", variants, "shots/strategy")
    if len(FEWSHOT_DEMO_FORMATS) > 1:
        fcfg = dict(variants[best_fs], demo_fmt="letter_text")
        print(evaluate(f"E_fewshot_{best_fs}_letter_text", fcfg, TUNE, f"{best_fs} with 'D) option text' answers",
                       group="E_fewshot"))
    # leakage audit: no demo may be an evaluation row or a near-duplicate image of the query
    bad = 0
    for rid in SCREEN[:50]:
        for d in select_demos(rid, 3, "qsim"):
            bad += int(d in EVAL_ALL or hamming(DHASH[d], DHASH[rid]) <= 6)
    print("Leakage audit (demos that are eval rows or near-duplicate images):", bad)
    if better:
        BEST.update(shots=variants[best_fs]["shots"], strategy=variants[best_fs]["strategy"])

# %% Section 6d — option-text likelihood (teacher-forced) and combination with letter scores
@torch.inference_mode()
def option_text_scores(rid, cfg):
    key = req_key(rid, cfg, (0, 1, 2, 3, 4), [], kind="otext")
    if key in CACHE:
        return CACHE[key]
    row = ROW[rid]
    prompt, imgs = build_prompt(row, (0, 1, 2, 3, 4), dict(cfg, mode="letter"), otext=True)
    opts = clean_options(row)
    items = [(key, rid, prompt + o + "<turn|>", imgs, cfg["soft"]) for o in opts]
    t0 = time.time()
    if USE_PREFIX:
        base_len = len(encode([prompt], [imgs], cfg["soft"])["input_ids"][0])
        recs, _ = run_prefix_group(items, span=True, max_cut=base_len - 1)
        sums, means = [], []
        for (_, x, cut, lg) in recs:
            tgt = x[base_len:]                       # option tokens (+ end-of-turn)
            pos = torch.arange(base_len - cut - 1, len(x) - cut - 1)
            lp = torch.log_softmax(lg[pos], -1)[torch.arange(len(tgt)), tgt.to(lg.device)]
            sums.append(float(lp.sum()))
            means.append(float(lp.mean()))
    else:
        sums, means = [], []
        base_len = len(encode([prompt], [imgs], cfg["soft"])["input_ids"][0])
        for it in items:
            enc = encode([it[2]], [imgs], cfg["soft"])
            x = enc["input_ids"][0]
            n = len(x) - base_len
            lg = model_call(**to_device(enc), logits_to_keep=n + 1, use_cache=False).logits[0, :-1].float()
            lp = torch.log_softmax(lg, -1)[torch.arange(n), x[base_len:].to(lg.device)]
            sums.append(float(lp.sum()))
            means.append(float(lp.mean()))
    rec = dict(key=key, id=rid, sum=sums, mean=means, sec=time.time() - t0)
    save_rec(rec)
    return rec


RUN_OPTION_TEXT = RUN_OPTION_TEXT and budget_ok("option-text likelihood", OPTION_TEXT_ROWS, 1.6)
if RUN_OPTION_TEXT:
    ids = SCREEN[:OPTION_TEXT_ROWS]
    recs = [option_text_scores(i, BEST) for i in tqdm(ids, desc="option-text likelihood")]
    sec = float(np.mean([r["sec"] for r in recs]))
    register("F_otext_sum", ids, np.array([r["sum"] for r in recs]), "option-text log-likelihood (sum)", sec, 5,
             BEST, "F")
    register("F_otext_mean", ids, np.array([r["mean"] for r in recs]), "option-text log-likelihood (per token)",
             sec, 5, BEST, "F")
    Cl = collect(BEST, ids)
    if len(Cl["ids"]) == len(ids):
        L = to_original(Cl["V"], Cl["perms"]).mean(1)
        M = log_softmax_np(np.array([r["mean"] for r in recs]) * 5)
        register("F_letter+otext", ids, 0.5 * L + 0.5 * M, "0.5·letter log-prob + 0.5·option-text (untuned)",
                 sec + (Cl["sec"] or 0), 6, BEST, "F")

# %% Section 7c — OCR (local only): tesseract 'ben' if installed, else Gemma self-transcription (diagnostic)
RUN_OCR = RUN_OCR and budget_ok("OCR", OCR_ROWS, 6)
if RUN_OCR:
    ocr_ids = [i for i in SCREEN if qtype(ROW[i]) == "ocr"][:OCR_ROWS] or SCREEN[:OCR_ROWS]
    engine = None
    try:
        import pytesseract
        if "ben" in pytesseract.get_languages(config=""):
            engine = "tesseract"
    except Exception:
        pass
    print("OCR engine:", engine or "gemma-self (generate a transcription first)")
    for rid in tqdm(ocr_ids, desc="OCR"):
        if rid in OCR_TEXT:
            continue
        if engine == "tesseract":
            OCR_TEXT[rid] = " ".join(pytesseract.image_to_string(load_image(ROW[rid]), lang="ben+eng").split())[:600]
        else:
            msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text":
                     "ছবিতে যত লেখা আছে (বাংলা বা ইংরেজি) হুবহু লিখুন। কোনো লেখা না থাকলে 'নেই' লিখুন।"}]}]
            p = apply_template(msgs)
            enc = to_device(encode([p], [[load_image(ROW[rid])]], BEST["soft"]))
            with torch.inference_mode():
                g = model.generate(**enc, max_new_tokens=96, do_sample=False)
            OCR_TEXT[rid] = " ".join(tok.decode(g[0, enc["input_ids"].shape[1]:], skip_special_tokens=True).split())
    json.dump(OCR_TEXT, open(OUTPUT / "ocr_text.json", "w"), ensure_ascii=False)
    ocr_cfg = dict(BEST, ocr=engine or "gemma")
    print(evaluate("H_ocr_off", BEST, ocr_ids, "OCR subset, no OCR text", group="H"))
    print(evaluate("H_ocr_on", ocr_cfg, ocr_ids, f"OCR subset + {engine or 'gemma'} transcription in prompt",
                   group="H"))

# %% Section 5c — thinking mode (diagnostic, small subset; next-token scoring after a closed thought)
RUN_THINKING = RUN_THINKING and budget_ok("thinking", THINK_ROWS, 15)
if RUN_THINKING:
    ids = SCREEN[:THINK_ROWS]
    print(evaluate("I_nothink_subset", BEST, ids, "thinking off (same subset)", group="I"))
    print(evaluate(f"I_think_{THINK_BUDGET}", dict(BEST, think=THINK_BUDGET), ids,
                   f"thinking on, ≤{THINK_BUDGET} thought tokens (UNVERIFIED delimiters)", group="I"))

# %% Section 8a — calibration diagnostics (temperature / isotonic); why they cannot change the argmax alone
def nested_cv_splits(ids, n=N_FOLDS, seed=RANDOM_SEED):
    from sklearn.model_selection import StratifiedGroupKFold
    y = np.array([gold(ROW[i]) for i in ids])
    g = np.array([GROUP[i] for i in ids])
    return list(StratifiedGroupKFold(n, shuffle=True, random_state=seed).split(np.zeros(len(ids)), y, g))


def ece(prob, y, bins=10):
    conf, pred = prob.max(1), prob.argmax(1)
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return e


if RUN_CALIBRATION:
    from scipy.optimize import minimize_scalar
    from sklearn.isotonic import IsotonicRegression

    Cb = collect(BEST, TUNE)
    LP = to_original(Cb["V"], Cb["perms"])[:, 0]
    y = np.array([gold(ROW[i]) for i in Cb["ids"]])
    oof_T, oof_iso, Ts = np.zeros_like(LP), np.zeros(len(y)), []
    for trn, val in nested_cv_splits(Cb["ids"]):
        nll = lambda t: -log_softmax_np(LP[trn] / t)[np.arange(len(trn)), y[trn]].mean()
        T = minimize_scalar(nll, bounds=(0.05, 20), method="bounded").x
        Ts.append(T)
        oof_T[val] = log_softmax_np(LP[val] / T)
        p_trn = np.exp(log_softmax_np(LP[trn] / T))
        iso = IsotonicRegression(out_of_bounds="clip").fit(p_trn.max(1), (p_trn.argmax(1) == y[trn]).astype(float))
        oof_iso[val] = iso.predict(np.exp(oof_T[val]).max(1))
    raw = np.exp(LP)
    print(f"Temperature per fold: {np.round(Ts, 2)}  (T>1 = the model is over-confident)")
    print(f"ECE raw {ece(raw, y):.4f} → temperature {ece(np.exp(oof_T), y):.4f}; "
          f"isotonic(top-1) Brier {np.mean((oof_iso - (oof_T.argmax(1) == y)) ** 2):.4f}")
    print("Accuracy is unchanged by any calibration shared by all options (argmax preserved):",
          (LP.argmax(1) == y).mean(), (oof_T.argmax(1) == y).mean())
    conf = np.exp(oof_T).max(1)
    for q in [0.5, 0.7, 0.9]:
        m = conf >= q
        acc_q = (oof_T.argmax(1)[m] == y[m]).mean() if m.any() else float("nan")
        print(f"  confidence ≥ {q}: {m.mean():.2f} of rows, accuracy {acc_q:.3f}")

# %% Section 8b — Optuna on post-processing parameters (nested CV, cached logits only)
def postproc_scores(C, params, prior=None, noimg=None, ids=None):
    sb = np.array([0.0] + [params.get(f"slot_{k}", 0.0) for k in range(1, 5)])
    LPo = to_original(C["V"], C["perms"], T=params.get("T", 1.0), slot_bias=sb)
    s = aggregate(LPo, params.get("agg", "mean_logprob"))
    s = log_softmax_np(s) if params.get("agg") in ("mean_logprob", "mean_prob", "mean_logit", "conf_weighted") else s
    if prior is not None:
        s = s + params.get("beta", 0.0) * np.log(prior)[None]
    if noimg is not None:
        s = s - params.get("lam", 0.0) * noimg
    return s


def suggest_pp(trial, n_views, has_noimg):
    p = {"T": trial.suggest_float("T", 0.25, 4.0, log=True)}
    if n_views > 1:
        p["agg"] = trial.suggest_categorical("agg", ["mean_logprob", "mean_prob", "mean_logit", "conf_weighted",
                                                     "borda", "vote"])
    for k in range(1, 5):
        p[f"slot_{k}"] = trial.suggest_float(f"slot_{k}", -1.5, 1.5)
    p["beta"] = trial.suggest_float("beta", 0.0, 1.0)
    if has_noimg:
        p["lam"] = trial.suggest_float("lam", 0.0, 0.8)
    return p


def optuna_postproc(C, y, idx, n_trials, has_noimg, noimg):
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    sub = dict(C, V=C["V"][idx])
    ni = noimg[idx] if noimg is not None else None

    def objective(trial):
        p = suggest_pp(trial, C["V"].shape[1], has_noimg)
        acc = (postproc_scores(sub, p, SUPPORT_PRIOR, ni).argmax(1) == y[idx]).mean()
        reg = 1e-3 * sum(abs(p.get(f"slot_{k}", 0)) for k in range(1, 5)) + 1e-3 * abs(np.log(p["T"]))
        return acc - reg  # tiny L1 pull towards "no change" breaks ties against over-fitting
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=RANDOM_SEED))
    study.enqueue_trial({"T": 1.0, **({"agg": "mean_logprob"} if C["V"].shape[1] > 1 else {}),
                         **{f"slot_{k}": 0.0 for k in range(1, 5)}, "beta": 0.0, **({"lam": 0.0} if has_noimg else {})})
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    best = dict(study.best_params)
    return best, study


PP_PARAMS = None
if RUN_OPTUNA:
    cfg_pp = dict(BEST, n_perms=5) if RUN_OPTION_TTA else BEST
    Cpp = collect(cfg_pp, TUNE)
    if len(Cpp["ids"]) < len(TUNE) * 0.9:
        cfg_pp, Cpp = BEST, collect(BEST, TUNE)
    y = np.array([gold(ROW[i]) for i in Cpp["ids"]])
    noimg = np.array([NOIMG[i] for i in Cpp["ids"]]) if RUN_NOIMAGE_PRIOR and all(i in NOIMG for i in Cpp["ids"]) else None
    oof = np.zeros((len(y), 5))
    for trn, val in nested_cv_splits(Cpp["ids"]):
        p, _ = optuna_postproc(Cpp, y, trn, CHEAP_OPTUNA_TRIALS, noimg is not None, noimg)
        oof[val] = postproc_scores(dict(Cpp, V=Cpp["V"][val]), p, SUPPORT_PRIOR,
                                   noimg[val] if noimg is not None else None)
    raw = aggregate(to_original(Cpp["V"], Cpp["perms"]))
    register("J_pp_raw", Cpp["ids"], raw, f"no post-processing ({Cpp['V'].shape[1]} views)", Cpp["sec"],
             Cpp["V"].shape[1], cfg_pp, "J")
    register("J_pp_optuna_nested", Cpp["ids"], oof, "Optuna post-processing, nested 5-fold (honest estimate)",
             Cpp["sec"], Cpp["V"].shape[1], cfg_pp, "J", fitted=True)
    PP_PARAMS, study = optuna_postproc(Cpp, y, np.arange(len(y)), CHEAP_OPTUNA_TRIALS, noimg is not None, noimg)
    print("Post-processing params fitted on the whole tuning split (for holdout/test):", PP_PARAMS)
    pd.DataFrame([dict(t.params, value=t.value) for t in study.trials]).to_csv(OUTPUT / "optuna_postproc_trials.csv",
                                                                               index=False)

# %% Section 9a — meta-models over per-option features, with and without monotonic constraints
def option_features(C, ids, noimg=None):
    """One row per (question, option) in ORIGINAL order. Score features are monotone (+1) by construction:
    higher model evidence for this option must never lower its predicted probability."""
    LPo = to_original(C["V"], C["perms"])
    mean, mn = LPo.mean(1), LPo.min(1)
    votes = np.stack([(LPo[:, v].argmax(1)[:, None] == np.arange(5)) for v in range(LPo.shape[1])], 1).mean(1)
    rows = []
    for n, rid in enumerate(ids):
        r = ROW[rid]
        opts = clean_options(r)
        lens = np.array([len(o) for o in opts], float)
        best_other = np.array([np.max(np.delete(mean[n], j)) for j in range(5)])
        ent = -(np.exp(mean[n]) * mean[n]).sum()
        for j in range(5):
            rows.append(dict(
                rid=rid, j=j, y=int(gold(r) == j),
                lp_mean=mean[n, j], lp_min=mn[n, j], vote=votes[n, j], margin=mean[n, j] - best_other[j],
                pmi=(mean[n, j] - (noimg[n, j] if noimg is not None else 0.0)),
                rank=int((mean[n] > mean[n, j]).sum()),
                entropy=ent, len_rel=lens[j] / max(lens.mean(), 1), is_longest=int(lens[j] == lens.max()),
                letter=j, prior=np.log(SUPPORT_PRIOR[j]), qtype=[t for t, _ in QTYPES].index(qtype(r))
                if qtype(r) != "other" else len(QTYPES)))
    return pd.DataFrame(rows)


FEATS = ["lp_mean", "lp_min", "vote", "margin", "pmi", "rank", "entropy", "len_rel", "is_longest", "letter",
         "prior", "qtype"]
MONO = {"lp_mean": 1, "lp_min": 1, "vote": 1, "margin": 1, "pmi": 1, "rank": -1}


def fit_predict(kind, Xtr, ytr, Xte, params=None):
    params = params or {}
    if kind == "logreg":
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        cols = ["lp_mean", "margin", "vote", "pmi", "len_rel", "prior"]
        sc = StandardScaler().fit(Xtr[cols])
        m = LogisticRegression(C=params.get("C", 1.0), max_iter=2000).fit(sc.transform(Xtr[cols]), ytr)
        return m.decision_function(sc.transform(Xte[cols]))
    if kind.startswith("lgbm"):
        import lightgbm as lgb
        mono = [MONO.get(f, 0) for f in FEATS] if kind == "lgbm_mono" else [0] * len(FEATS)
        m = lgb.LGBMClassifier(n_estimators=params.get("n", 200), learning_rate=params.get("lr", 0.03),
                               num_leaves=params.get("leaves", 7), min_child_samples=params.get("mcs", 20),
                               reg_lambda=params.get("l2", 1.0), subsample=0.8, subsample_freq=1,
                               colsample_bytree=0.8, monotone_constraints=mono,
                               monotone_constraints_method="advanced", verbose=-1, random_state=RANDOM_SEED)
        m.fit(Xtr[FEATS], ytr)
        return m.predict_proba(Xte[FEATS])[:, 1]
    if kind == "xgb_mono":
        import xgboost as xgb
        m = xgb.XGBClassifier(n_estimators=params.get("n", 200), learning_rate=params.get("lr", 0.03),
                              max_depth=params.get("depth", 3), min_child_weight=params.get("mcw", 5),
                              reg_lambda=params.get("l2", 1.0), subsample=0.8, colsample_bytree=0.8,
                              monotone_constraints="(" + ",".join(str(MONO.get(f, 0)) for f in FEATS) + ")",
                              random_state=RANDOM_SEED, verbosity=0)
        m.fit(Xtr[FEATS], ytr)
        return m.predict_proba(Xte[FEATS])[:, 1]
    raise ValueError(kind)


def group_acc(df, score):
    s = np.asarray(score).reshape(-1, 5)
    return (s.argmax(1) == df["y"].values.reshape(-1, 5).argmax(1)).mean()


def tune_meta(kind, df, n_trials):
    """Inner Optuna over regularisation, by 3-fold CV on the given (training) rows."""
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    rids = df["rid"].values.reshape(-1, 5)[:, 0]
    inner = nested_cv_splits(list(rids), n=3)

    def objective(trial):
        if kind == "logreg":
            p = {"C": trial.suggest_float("C", 1e-3, 10, log=True)}
        else:
            p = {"n": trial.suggest_int("n", 50, 400, step=50), "lr": trial.suggest_float("lr", 0.01, 0.2, log=True),
                 "leaves": trial.suggest_int("leaves", 3, 15), "mcs": trial.suggest_int("mcs", 10, 80),
                 "depth": trial.suggest_int("depth", 2, 4), "mcw": trial.suggest_int("mcw", 1, 20),
                 "l2": trial.suggest_float("l2", 1e-2, 30, log=True)}
        accs = []
        for trn, val in inner:
            tr_m = np.isin(df["rid"].values, rids[trn])
            va_m = np.isin(df["rid"].values, rids[val])
            accs.append(group_acc(df[va_m], fit_predict(kind, df[tr_m], df["y"][tr_m], df[va_m], p)))
        return float(np.mean(accs))
    st = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=RANDOM_SEED),
                             pruner=optuna.pruners.MedianPruner())
    st.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    return st.best_params


META = {}
if RUN_META_LEARNING:
    cfg_m = dict(BEST, n_perms=5) if RUN_OPTION_TTA else BEST
    Cm = collect(cfg_m, TUNE)
    if len(Cm["ids"]) < len(TUNE) * 0.9:
        cfg_m, Cm = BEST, collect(BEST, TUNE)
    noimg = np.array([NOIMG[i] for i in Cm["ids"]]) if RUN_NOIMAGE_PRIOR and all(i in NOIMG for i in Cm["ids"]) else None
    df = option_features(Cm, Cm["ids"], noimg)
    kinds = ["logreg", "lgbm", "lgbm_mono"] + (["xgb_mono"] if AVAILABLE.get("xgboost") else [])
    kinds = [k for k in kinds if not k.startswith("lgbm") or AVAILABLE.get("lightgbm")]
    rids = np.array(Cm["ids"])
    for kind in kinds:
        oof = np.zeros(len(df))
        for trn, val in nested_cv_splits(Cm["ids"]):
            tr_m, va_m = np.isin(df["rid"], rids[trn]), np.isin(df["rid"], rids[val])
            p = tune_meta(kind, df[tr_m], META_OPTUNA_TRIALS) if RUN_OPTUNA else None
            oof[va_m] = fit_predict(kind, df[tr_m], df["y"][tr_m], df[va_m], p)
        register(f"K_meta_{kind}", Cm["ids"], np.log(np.clip(oof.reshape(-1, 5), 1e-9, None))
                 if kind != "logreg" else oof.reshape(-1, 5), f"meta-model {kind} (nested CV, OOF)",
                 Cm["sec"], Cm["V"].shape[1], cfg_m, "K", fitted=True)
        META[kind] = RESULTS[f"K_meta_{kind}"]["correct"].mean()
    print("Meta-model OOF accuracy:", {k: round(v, 4) for k, v in META.items()},
          "| plain argmax:", round(group_acc(df, df["lp_mean"]), 4))

# %% Section 9b — ensembles with other models' cached validation probabilities (no inference, no download)
if RUN_ENSEMBLE:
    files = EXTERNAL_VAL_PROBS or [str(p) for p in INPUT.rglob("*val_probs*.npy")]
    ext = {}
    for f in files:
        P = np.load(f)
        name = Path(f).stem
        if "31b" in name.lower():
            continue  # this model itself
        for split in ("quick", "medium", "large"):
            if P.ndim == 2 and P.shape == (len(SPLITS[split]), 5):
                ext[name] = (SPLITS[split], np.log(np.clip(P, 1e-9, 1)))
        if name not in ext:
            print("skip (shape does not match a split):", f, P.shape)
    for name, (ids, lp) in ext.items():
        register(f"L_ext_{name}", ids, lp, f"external model {name} (cached probs)", None, None, None, "L")
    own = collect(BEST, SPLITS["quick"])
    if ext and len(own["ids"]) == len(SPLITS["quick"]):
        own_lp = to_original(own["V"], own["perms"]).mean(1)
        y = np.array([gold(ROW[i]) for i in own["ids"]])
        mats = {"gemma31b": own_lp} | {k: v[1][:len(y)] for k, v in ext.items()}
        names = list(mats)
        preds = {k: v.argmax(1) for k, v in mats.items()}
        for a in names:
            for b in names:
                if a < b:
                    ea, eb = preds[a] != y, preds[b] != y
                    print(f"{a} vs {b}: agree {np.mean(preds[a] == preds[b]):.2f}, both wrong {np.mean(ea & eb):.2f}, "
                          f"oracle {np.mean(~ea | ~eb):.2f}, error corr {np.corrcoef(ea, eb)[0, 1]:.2f}")
        register("L_ens_mean_logprob", own["ids"], sum(log_softmax_np(m) for m in mats.values()) / len(mats),
                 "equal-weight log-prob average of all models (V100)", None, None, None, "L")
        register("L_ens_vote", own["ids"], sum(np.eye(5)[p] for p in preds.values()) + 1e-3 * own_lp,
                 "majority vote (ties → 31B)", None, None, None, "L")
        # nested-CV weights
        oof = np.zeros((len(y), 5))
        for trn, val in nested_cv_splits(own["ids"]):
            best_w, best_a = None, -1
            for w in np.linspace(0, 1, 11):
                others = [m for k, m in mats.items() if k != "gemma31b"]
                s = w * mats["gemma31b"][trn] + (1 - w) * np.mean([log_softmax_np(o[trn]) for o in others], 0)
                a = (s.argmax(1) == y[trn]).mean()
                if a > best_a:
                    best_w, best_a = w, a
            others = [m for k, m in mats.items() if k != "gemma31b"]
            oof[val] = best_w * mats["gemma31b"][val] + (1 - best_w) * np.mean([log_softmax_np(o[val]) for o in others], 0)
        register("L_ens_weighted_nested", own["ids"], oof, "31B weight tuned by nested CV (V100)", None, None, None,
                 "L", fitted=True)
    elif not ext:
        print("No external validation probabilities attached (e.g. gemma4_26b_a4b_val_probs.npy) — skipped.")

# %% Section 8c — Optuna over EXPENSIVE inference settings (TPE + pruning; cached rows are free)
if RUN_OPTUNA_EXPENSIVE:
    import optuna
    optuna.logging.set_verbosity(optuna.logging.INFO)
    prompt_choices = sorted({BEST["prompt"], "v1_original"} | {RESULTS[e]["config"]["prompt"] for e in RESULTS
                                                               if e.startswith("A_prompt_") and "_screen_" not in e})
    deadline = time.time() + EXPENSIVE_OPTUNA_TIME_H * 3600
    chunks = [SCREEN[i:i + LOG_EVERY] for i in range(0, len(SCREEN), LOG_EVERY)]

    def objective(trial):
        cfg = dict(BEST, prompt=trial.suggest_categorical("prompt", prompt_choices),
                   soft=trial.suggest_categorical("soft", [280, 560, 1120]),
                   n_perms=trial.suggest_categorical("n_perms", [1, 2, 3, 5]),
                   shots=trial.suggest_categorical("shots", [0, 1, 2]))
        cfg["strategy"] = trial.suggest_categorical("strategy", ["qsim", "combo"]) if cfg["shots"] else "none"
        done = []
        for step, chunk in enumerate(chunks):
            run_requests(cfg, expand(cfg, chunk), desc=f"trial {trial.number} chunk {step}")
            C = collect(cfg, [i for c in chunks[:step + 1] for i in c])
            acc = (aggregate(to_original(C["V"], C["perms"])).argmax(1) ==
                   np.array([gold(ROW[i]) for i in C["ids"]])).mean()
            trial.report(acc, step)
            if trial.should_prune():
                raise optuna.TrialPruned()
        hours = (C["sec"] or 0) * TEST_ROWS / 3600
        trial.set_user_attr("test_hours", hours)
        return acc - 0.01 * max(0.0, hours - TEST_TIME_BUDGET_H)  # soft penalty beyond the runtime budget

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=RANDOM_SEED),
                                pruner=optuna.pruners.MedianPruner(n_startup_trials=3, n_warmup_steps=1),
                                study_name="expensive", storage=f"sqlite:///{OUTPUT / 'optuna_expensive.db'}",
                                load_if_exists=True)
    study.optimize(objective, n_trials=EXPENSIVE_OPTUNA_TRIALS,
                   timeout=max(60, deadline - time.time()), gc_after_trial=True)
    print("Best expensive trial:", study.best_trial.params, round(study.best_value, 4),
          study.best_trial.user_attrs)
    study.trials_dataframe().to_csv(OUTPUT / "optuna_expensive_trials.csv", index=False)
    print("NOTE: chosen on the screen split — confirm on the tuning split / holdout before trusting it.")

# %% Section 10 — best combined configuration on the tuning split
COMBINED = None
RUN_COMBINED = RUN_COMBINED and budget_ok("combined configuration", len(TUNE), 2)
if RUN_COMBINED:
    n_perm = 1
    if RUN_OPTION_TTA:
        cand = {k: RESULTS[f"B_perm{k}_mean_logprob"]["correct"].mean() for k in [1, 2, 3, 5]
                if f"B_perm{k}_mean_logprob" in RESULTS}
        hours = {k: (RESULTS[f"B_perm{k}_mean_logprob"]["sec_per_row"] or 0) * TEST_ROWS / 3600 for k in cand}
        ok = [k for k in cand if hours[k] <= TEST_TIME_BUDGET_H]
        n_perm = max(ok, key=lambda k: (round(cand[k], 4), -k)) if ok else 1
    COMBINED = dict(BEST, n_perms=n_perm)
    print("Combined inference config:", COMBINED)
    print(evaluate("Z_combined_raw", COMBINED, TUNE, "best combined inference settings (no post-processing)",
                   group="Z"))
    if PP_PARAMS is not None:
        Cz = collect(COMBINED, TUNE)
        y = np.array([gold(ROW[i]) for i in Cz["ids"]])
        noimg = np.array([NOIMG[i] for i in Cz["ids"]]) if "lam" in PP_PARAMS else None
        oof = np.zeros((len(y), 5))
        for trn, val in nested_cv_splits(Cz["ids"]):
            p, _ = optuna_postproc(Cz, y, trn, CHEAP_OPTUNA_TRIALS, noimg is not None, noimg)
            oof[val] = postproc_scores(dict(Cz, V=Cz["V"][val]), p, SUPPORT_PRIOR,
                                       noimg[val] if noimg is not None else None)
        register("Z_combined_pp_nested", Cz["ids"], oof, "combined + Optuna post-processing (nested CV)",
                 Cz["sec"], Cz["V"].shape[1], COMBINED, "Z", fitted=True)
        PP_COMBINED, _ = optuna_postproc(Cz, y, np.arange(len(y)), CHEAP_OPTUNA_TRIALS, noimg is not None, noimg)

# %% Scout summary — one line per technique: worth pursuing or not?
def scout_summary():
    tab = results_table()
    if "delta" not in tab:
        return tab
    tab = tab[(tab["n"] == len(SPLITS["quick"])) & ~tab["exp"].str.contains("_screen_|_ref_current_best|E00_")]
    # keep one row per idea: drop duplicates of the current best and minor aggregator variants
    tab = tab[~tab["exp"].str.match(r"^(B_perm1_|B_perm[23]_(?!mean_logprob)|C_letter$|J_pp_raw$)")]
    base_sec = RESULTS[BASELINE_ID]["sec_per_row"] if BASELINE_ID in RESULTS else None
    if base_sec and "sec_per_img" in tab:
        tab = tab.assign(cost_x=(tab["sec_per_img"] / base_sec).round(1))
    screen_name = lambda e: re.sub(r"^(A_prompt|D_soft|D_img|D_view|E_fewshot)_", r"\1_screen_", e)
    tab = tab.assign(gpu_min=[round(GPU_MIN.get(e, 0) + GPU_MIN.get(screen_name(e), 0), 1) for e in tab["exp"]])

    def verdict(r):
        if pd.isna(r.get("delta")):
            return ""
        if r["delta"] >= 0.03 and r["wins"] >= 2 * max(r["losses"], 1) and r["wins"] - r["losses"] >= 3:
            return "PROMISING -> confirm on 300"
        if r["delta"] >= 0.01:
            return "maybe (small)"
        if r["delta"] <= -0.02:
            return "WORSE -> drop"
        return "no clear effect"
    tab = tab.assign(verdict=tab.apply(verdict, axis=1)).sort_values("delta", ascending=False)
    cols = [c for c in ["exp", "desc", "acc", "delta", "wins", "losses", "mcnemar_p", "cost_x", "gpu_min",
                        "verdict"] if c in tab]
    return tab[cols]


if PRESET == "scout3h" and RESULTS:
    st = scout_summary()
    if BASELINE_ID in RESULTS:
        print(f"Scout run: {(time.time() - RUN_START) / 3600:.2f} h so far ({sum(GPU_MIN.values()):.0f} min of new "
              f"inference). V1 baseline on these questions: {RESULTS[BASELINE_ID]['correct'].mean():.3f}")
    print("cost_x = seconds per question relative to the V1 baseline (what it would cost on the test set); "
          "gpu_min = minutes this run spent on it.")
    print(st.to_string(index=False))
    st.to_csv(OUTPUT / "scout_summary.csv", index=False)
    print("How to read: 100 questions -> a change must win clearly more questions than it loses. 'PROMISING' "
          "items are the ones to re-test with PRESET='full' (300 questions + holdout).")

# %% Section 10b — consolidated results table
table = results_table() if RESULTS else pd.DataFrame()
pd.set_option("display.width", 250, "display.max_colwidth", 60, "display.max_rows", 200)
print(table.to_string(index=False))
table.to_csv(OUTPUT / "results_table.csv", index=False)
for e in ["E00_v1_repro_V100", BASELINE_ID, "Z_combined_raw", "Z_combined_pp_nested"]:
    if e in RESULTS:
        detail(e)


# %% [markdown]
# ## Section 15 — Further techniques (not all implemented): feasibility on 2×T4, offline, 3,947 test rows
# | Technique | Expected effect | Cost | Status / verdict |
# |---|---|---|---|
# | Prefix-KV reuse for option permutations | Same logits, 2–4× cheaper extra orders | none | **Implemented, verified** on the tiny model (exact) and self-checked on the real model at start-up |
# | Contrastive / PMI scoring (subtract no-image log-prob) | Fixes "plausible-sounding" text-prior answers | +~10% (text-only pass is short) | Implemented (Section 6c); λ tuned only inside nested CV |
# | Option-text likelihood (teacher forcing) | Helps when the letter head is biased; good meta-feature | 5 continuations, prefix-shared | Implemented (6d), on 100 rows by default |
# | Retrieval few-shot (TF-IDF question / Gemma image embedding) | Often +1–3 pts on in-domain MCQ | 2–3× tokens per shot | Implemented (5b); image-embedding timing on 31B **unverified** |
# | Thinking mode then letter scoring | Can help counting/reasoning; risk of drift | 10–50× slower | Implemented as a small diagnostic; delimiters **unverified** on the real 31B |
# | High-res tiles (full + 2×2 crops) | OCR/small-object questions | ~3× tokens | Implemented (7b) |
# | Local OCR (tesseract `ben`) | OCR questions | CPU, fast | Used only if `pytesseract` + `ben` traineddata are attached; otherwise Gemma self-transcription |
# | LoRA fine-tuning of the 31B on train | Largest potential gain, but 4-bit 31B QLoRA on 2×T4 needs ~3–5 h per epoch and risks overfitting 2,976 rows | high | Not implemented here; worth a separate notebook only if the cheaper ideas plateau |
# | Self-consistency (sampled reasoning, vote) | Small gains for reasoning questions | ×N generations | Not implemented: too slow for 3,947 rows at 31B |
# | Second model ensemble (26B-A4B / Qwen) | Usually +1–2 pts when errors are decorrelated | another full test pass | Analysis-only here (you asked not to ensemble with the 26B) |
# | Speculative decoding / vLLM | Speed only | install wheels offline | Not needed: scoring uses one forward per prompt, no decoding |
# | Monotone shared calibration (isotonic/temperature) | **Cannot change the argmax** when applied to every option | — | Used only for confidence diagnostics; monotone constraints matter only inside multi-feature meta-models |
#
# ## How to read the results
# * With n = 300, one row = 0.33 pts and the 95% CI of a single accuracy is about ±4 pts. Use the **paired**
#   columns (`delta`, `delta_ci`, `wins`/`losses`, `mcnemar_p`): a change that wins 12 and loses 3 rows is real
#   (p≈0.035); +1 pt with 8 wins / 5 losses is noise.
# * Rows marked `fitted` (Optuna post-processing, meta-models) are nested out-of-fold estimates; their
#   whole-split refits are only judged on the holdout.
# * The screen split (V100) is used for *ranking* variants; never quote a screen number as the expected score.
# * Final decision: the holdout comparison (Section 11). If the combined configuration is not ahead there, submit
#   the simplest configuration that was.

# %% Section 11 — holdout confirmation (untouched rows) and final recommendation
if RUN_HOLDOUT_CONFIRM and COMBINED is not None:
    H = SPLITS["holdout"]
    print(evaluate("HO_baseline", BASE_CONFIG, H, "HOLDOUT: V1 baseline", group="HO"))
    print(evaluate("HO_combined_raw", COMBINED, H, "HOLDOUT: combined settings", group="HO"))
    if PP_PARAMS is not None and "PP_COMBINED" in globals():
        Ch = collect(COMBINED, H)
        noimg_h = None
        if "lam" in PP_COMBINED:
            run_requests(dict(COMBINED, noimg=True, n_perms=1), expand(dict(COMBINED, noimg=True, n_perms=1), H))
            Cn = collect(dict(COMBINED, noimg=True, n_perms=1), H)
            noimg_h = to_original(Cn["V"], Cn["perms"]).mean(1)
        register("HO_combined_pp", Ch["ids"], postproc_scores(Ch, PP_COMBINED, SUPPORT_PRIOR, noimg_h),
                 "HOLDOUT: combined + post-processing fitted on the tuning split", Ch["sec"], None, COMBINED, "HO")
    print(results_table([e for e in RESULTS if e.startswith("HO_")], ref="HO_baseline").to_string(index=False))

if RESULTS:
    tab = results_table()
    single = tab[~tab["exp"].str.contains("screen") & tab["n"].eq(len(TUNE))]
    rec = {}
    if len(single):
        rec["highest_accuracy"] = single.sort_values("acc", ascending=False).iloc[0][["exp", "acc"]].to_dict()
        if "test_hours" in single:
            fast = single[single["test_hours"].fillna(99) <= TEST_TIME_BUDGET_H]
            if len(fast):
                rec["best_within_budget"] = fast.sort_values("acc", ascending=False).iloc[0][
                    ["exp", "acc", "test_hours"]].to_dict()
        if "delta" in single:
            rec["discard (worse than baseline)"] = single[single["delta"] < 0]["exp"].tolist()
            rec["significant_gains (McNemar p<0.05)"] = single[(single["delta"] > 0) &
                                                               (single["mcnemar_p"] < 0.05)]["exp"].tolist()
    FINAL_CONFIG = dict(inference=COMBINED or BEST, postprocessing=globals().get("PP_COMBINED") or PP_PARAMS,
                        support_prior=SUPPORT_PRIOR.tolist(), prefix_cache=USE_PREFIX, model_path=str(MODEL_PATH),
                        validation=dict(mode=VALIDATION_MODE, n=len(TUNE)), recommendation=rec)
    json.dump(FINAL_CONFIG, open(OUTPUT / "final_config.json", "w"), indent=1, default=str, ensure_ascii=False)
    print(json.dumps(FINAL_CONFIG, indent=1, default=str, ensure_ascii=False))
_cache_out.close()
