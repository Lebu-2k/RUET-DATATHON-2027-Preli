# %% [markdown]
# # Gemma 4 31B, fine-tune v3 (`ft5`): 5 epochs, all layers, shuffled options, zoom views, model soup
#
# The successor of run #1 (`gemma31b_dora_train`, 1 epoch, attention only, held-out 0.8372) and the teammate's run #2
# (`31b_ft2_patu`, + curated extra questions, 0.8423). Same frozen 4-bit 31B, same prompt, same letter-logit loss,
# same 596 held-out questions (fold 0), so every number is comparable. What is new, and why:
#
# | Change | Why it should help |
# |---|---|
# | **5 epochs** (resumable over several 12 h sessions and accounts) | 2,380 questions are too few to absorb in one pass |
# | **LoRA on every linear layer** (attention + MLP), rank 32 | facts are stored mostly in the MLP layers, which runs #1/#2 did not train |
# | **Answer position rotated each epoch** (Latin square) | across 5 epochs a question's answer sits once under each of A–E (the other 4 options in random order), so the model cannot memorise "this one is C" and the letters stay balanced in every epoch |
# | **Zoom views as extra examples**: 12% *full + one random close-up*, 8% *full + 4 corner zooms* (the exact tiled prompt the inference pipeline uses) | teaches reading small text and details; the tiled pass at inference becomes a view the model was trained on |
# | **Hard-question replay**: questions answered wrong in an epoch come back once more next epoch (≤ 300, different order and view) | more practice where it is needed, capped so noisy questions cannot dominate |
# | **The whole curated set, efficiently** (run #2: +0.5 points with 2,000 random ones) | ranked by similarity to the competition questions and split into one part per epoch, so the 5 epochs see every one of the ~13,500 exactly once; an extra question the model already answers with ≥ 90% gets no backward pass (≈ ⅓ of the cost), so the time goes to the ones it still gets wrong |
# | **Model soup of the last 3 epochs, exact** | the three adapters are joined side by side (rank 3 × 32), which is *exactly* the average of their weight changes (averaging the two LoRA matrices separately is not); usually steadier than any one epoch, and costs no inference time |
# | **fp32 AdamW on the CPU, label smoothing 0.05** | the optimiser state for 4× more adapter weights takes no GPU memory and no bitsandbytes kernels (the paged 8-bit one gave NaN weights); slightly softer probabilities stack better |
# | **Optional teacher** (`TEACHER = True`): our ensemble's answers on the test questions as soft targets | see "Continuing after epoch 5" below |
#
# ## Sessions
# Kaggle stops a session at 12 h; the notebook saves everything every 45 min and at the end of every epoch. **To
# continue:** start a new version (any team member's account) with this notebook's last output attached (*Add input →
# Notebook output*), or list it in `CKPT_NOTEBOOKS` (downloaded with kagglehub). It continues exactly where it
# stopped: same question order, optimiser state and learning-rate schedule. The step-2 printout gives the measured
# speed and the number of sessions the whole run needs (expect ≈ 5 sessions; decide after the first 20 minutes
# whether to set `EXTRA_PER_EPOCH` to a number (e.g. 1500: the most relevant 1,500 of each epoch's part) or lower `EPOCHS`, and do not change the settings after that).
#
# **GPU memory.** Gradient checkpointing is the *reentrant* kind: the other kind never freed the activations of a
# forward pass that got no backward pass (each easy extra question, ≈ 0.5–1 GB), which ran the GPUs out of memory
# within minutes. A 10-second check before training stops the run if any memory is left behind, and the log shows
# memory in use every 25 steps (the run stops if it grows by more than 1 GB).
#
# **fp16 safety.** The T4 computes in fp16 (max 65,504; measured peak 408, so off by default). An *fp16 guard* clamps every projection, norm and layer
# of the language model to ±60,000 (no effect on normal values), so an overflow cannot become NaN. If a loss is
# still non-finite, a one-time diagnosis prints the first module that went non-finite (with and without the adapter);
# 16 in a row roll the adapter back to its last good weights with half the learning rate (at most 3 times).
# ft31_tiled_pipeline applies the same guard at inference.
#
# **It stops itself instead of wasting GPU hours** if training stays broken: > 25% non-finite
# or training accuracy < 0.35 over 25 steps, or inf/NaN gradients in > 20% of the steps. Periodic saves happen only
# right after a passed check, a NaN adapter is never saved, and an earlier broken output is ignored when continuing.
#
# ## Continuing after epoch 5 (and testing the ensemble as a teacher)
# Yes: a finished run can be continued from any saved epoch. Set `INIT_FROM = "ft5:e5"`, a new `RUN_NAME`, and
# `EPOCHS = 1`, and a small learning rate (`LR = 2e-5`, `WARMUP_STEPS = 10`: the 5-epoch run ended at 1e-5). Training
# starts from the epoch-5 adapter with a fresh optimiser; epochs are numbered 6, 7, …, the answer rotation and the
# hard-question replay continue, and the soup then averages epochs 4, 5 and 6. **The fair teacher test** is two such runs from the same epoch 5, run side
# by side on two accounts:
# * `RUN_NAME = "ft5-e6-plain"`, `TEACHER = False`
# * `RUN_NAME = "ft5-e6-teach"`, `TEACHER = True`
#
# Same seed, same questions, same compute; the only difference is the teacher. Then attach both outputs to either one
# (or to the teacher run's next version): the end of the notebook prints both held-out scores and the McNemar test.
#
# **Why the teacher is used on the TEST questions:** our models were trained on folds 1–4, so their answers on those
# questions are memorised, not knowledge. Their answers on the 3,947 test questions are honest: 85% correct on held-out,
# and a new source of images and facts. Each test question becomes a soft-labelled example ("70% B, 20% D, …").
# The teacher is checked on the held-out questions before it is used: every member's temperature is fitted there, and the notebook prints
# the teacher's held-out accuracy. Use members trained WITHOUT fold 0 (all the team's held-out runs), otherwise the
# held-out comparison is optimistic. Check the final-round rules on using the unlabelled test questions before
# submitting a model trained this way.
#
# **Run:** GPU T4 ×2, Internet ON, secret `HF_TOKEN` optional. Nothing needs attaching (data downloaded with kagglehub
# like run #2); attach the previous session's output to continue.
#
# **Output:** `adapter/` (the soup; the tiled inference notebook `ft31_tiled_pipeline` picks it up as it is),
# `epochs/e1…e5/` (each epoch's adapter, fp16), `latest/` (for continuing), `train_log.csv`, `eval_scores.jsonl`,
# held-out files `gemma4-31b-<run>-<soup|last>-full560__train__bnsys__id__s0of1.npz` (team format), `finetune_report.json`.

# %% Settings
RUN_NAME = "ft5"                # identity of this run: only an earlier session with the same name is continued
MODE = "holdout"                # "holdout": train on folds 1–4, score the 596 held-out questions (fold 0)
                                # "full": train on all 2,976 (the final model; no held-out score)
EPOCHS = 5                      # epochs trained by THIS run
INIT_FROM = None                # continue a finished run: "ft5:e5" (that run's epoch 5) or "ft5" (its last epoch)
LORA_R, LORA_ALPHA, LORA_DROPOUT = 32, 64, 0.05
TARGETS = "all"                 # "all": attention + MLP | "attn": attention only (runs #1/#2)
LR = 1e-4                       # peak; cosine down to MIN_LR_FRAC × LR over the whole run (all sessions)
MIN_LR_FRAC = 0.1
WARMUP_STEPS = 30
GRAD_ACCUM = 8                  # questions per optimiser step (one question per forward pass)
LABEL_SMOOTH = 0.05
TRAIN_SOFT = 280                # image tokens per image while training (inference uses 560 / tiles 280)
VIEW_MIX = {"full": 0.80, "crop": 0.12, "tiles": 0.08}
CROP_AREA = (0.12, 0.45)        # a close-up covers 12–45% of the image
TILE_OVERLAP = 0.10             # as in ft31_tiled_pipeline
HARD_REPLAY_MAX = 300           # questions wrong in an epoch, repeated once in the next one (0 = off)
EXTRA_JSONL = ["curated_external_vqa.jsonl", "extra_clean.jsonl"]   # leak-checked curated set (run #2)
EXTRA_PER_EPOCH = "all"         # "all": the whole pool, split into one part per epoch (no repeats: 5 epochs = every
                                # extra question once). A number N: the N most relevant of each epoch's part. 0 = none
EXTRA_RANK = True               # most relevant first (character n-gram similarity to the competition questions)
EXTRA_EASY_SKIP = 0.90          # an extra question already answered with ≥ 90% probability gets no backward pass
                                # (≈ ⅓ of the cost: the run can afford the whole pool). None = always train on it
SOUP_LAST = 3                   # average the last N epochs (1 = no soup)
EPOCH_EVAL_N = 200              # quick held-out check after every epoch (fixed 200 of the 596, 280 tokens, ~8 min)
FINAL_EVAL = ["last", "soup"]   # scored on all 596 held-out questions at FINAL_SOFT once training is finished
FINAL_SOFT = 560
# ---- teacher: our ensemble's soft answers on the test questions (pseudo-labels)
TEACHER = False
TEACHER_MEMBERS = {             # name: (held-out file, test file); searched anywhere in the inputs; missing ones skipped
    "31b_ft_tiled":     ("gemma4-31b-ft-tiled__train__*.npz", "gemma4-31b-ft-tiled__test__*.npz"),
    "31b_ft":           ("gemma4-31b-ft-full560__train__*.npz", "gemma4-31b-ft-full560__test__*.npz"),
    "31b_ft2":          ("gemma4-31b-ft2-full560__train__*.npz", "gemma4-31b-ft2-full560__test__*.npz"),
    "qwen_ft_e3_rot5":  ("qwen3.5-9b-ft-e3-rot5__train__*.npz", "qwen3.5-9b-ft-e3-rot5__test__*.npz"),
    "qwen_ftx_e3_rot5": ("qwen3.5-9b-ftx-e3-rot5__train__*.npz", "qwen3.5-9b-ftx-e3-rot5__test__*.npz"),
    "qwen_dora_rot5":   ("qwen9b-dora-e3-rot5__train__*.npz", "qwen9b-dora-e3-rot5__test__*.npz"),
}
TEACHER_CSV = "teacher_test_probs*.csv"   # alternative: a CSV with id,A,B,C,D,E (e.g. the stacker's probabilities)
PSEUDO_PER_EPOCH = 1500         # test questions per epoch with the teacher's soft answer as target
PSEUDO_MIN_CONF = 0.50          # only questions where the teacher's top answer has at least this probability
PSEUDO_WEIGHT = 1.0
# ---- where things come from (run #2's approach: works from any team member's account)
COMP_DATASET = "siumghumayase/ruet-cse-fest-2k27-datathon"
EXTRA_DATASET = "lami2k/onneshon-curated-extra"
CKPT_NOTEBOOKS = []             # e.g. ["lami2k/gemma31b-ft5-train"]: earlier sessions' outputs, downloaded
MODEL_SOURCE = "hf"             # "hf" (Internet on) | "kaggle" (attached model) | "local" (MODEL_DIR)
HF_MODEL_ID = "unsloth/gemma-4-31B-it-unsloth-bnb-4bit"
HF_CACHE_DIR = "/tmp/hf"
MODEL_DIR = None
TIME_BUDGET_H = 11.6            # the whole session (Kaggle stops at 12 h)
SESSION_MAX_QUESTIONS = None    # optional: stop this session after N training questions (e.g. to leave quota)
SAVE_EVERY_MIN = 45
SEED = 42
MAX_MEMORY = {0: "9.5GiB", 1: "14GiB"}    # model weights per GPU. GPU 0 also holds the 2.8 GB embedding table and the
                                          # vision tower, and peaked at 12.9 of 14.6 GB with 10.5 (out of memory)
CPU_OFFLOAD_GIB = 24
LIMIT_TRAIN = None              # e.g. 40 for a dry run
FINISH_AFTER_EPOCH = None       # deadline: end a running run after this epoch (e.g. 2) instead of its planned last one.
                                # The learning rate then decays to its minimum over the rest of that epoch
FP16_GUARD = False              # (not needed: measured peak 408 vs the fp16 limit 65,504) clamp activations of the language model to the fp16 range (±60,000): an overflow
                                # becomes a large finite number instead of inf → NaN (as T5 does in fp16)
HEALTH_MIN_ACC = 0.35           # stop the session if training accuracy over 25 steps falls below this (broken run;
                                # the model starts at ≈ 0.8, guessing is 0.2). None = no check

import json as _json, os as _os  # noqa: E401  (tests override settings with FT5_SETTINGS='{"EPOCHS": 2, ...}')
globals().update(_json.loads(_os.environ.get("FT5_SETTINGS", "{}")))

# %% Environment
import gc
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

_CHECK = ("import transformers, peft, accelerate, bitsandbytes, kagglehub, huggingface_hub.file_download; "
          "from transformers import AutoModelForImageTextToText; "
          "v = tuple(int(x) for x in transformers.__version__.split('.')[:2]); assert v >= (5, 17), v")


def ensure_packages():
    """Install only what is missing (no blanket upgrade: `pip -U` once left huggingface_hub half-upgraded, with files
    from two versions). Every check runs in a fresh Python, so nothing half-imported is cached here."""
    ok = lambda: subprocess.run([sys.executable, "-c", _CHECK], capture_output=True).returncode == 0
    pip = lambda *a: subprocess.run([sys.executable, "-m", "pip", "install", "-q", *a], check=False)
    pip("-U", "bitsandbytes")   # as runs #1/#2 did (it does not touch huggingface_hub)
    if ok():
        return
    pip("transformers>=5.17.0", "accelerate", "bitsandbytes", "peft>=0.17", "kagglehub")
    if not ok():   # repair a mixed huggingface_hub install: reinstall its own files, same version, no dependencies
        from importlib.metadata import version
        pip("--force-reinstall", "--no-deps", f"huggingface_hub=={version('huggingface_hub')}")
    if not ok():
        pip("--force-reinstall", "transformers>=5.17.0", "huggingface_hub", "peft>=0.17")
    r = subprocess.run([sys.executable, "-c", _CHECK], capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError("packages still broken after repair: " + r.stderr[-1500:])
    print("packages ready")


def print_versions():
    from importlib.metadata import PackageNotFoundError, version

    def v(p):
        try:
            return version(p)
        except PackageNotFoundError:
            return "-"
    print("versions:", {p: v(p) for p in ("torch", "transformers", "bitsandbytes", "peft", "accelerate", "huggingface_hub")})


RUN_START = time.time()
DEADLINE = RUN_START + TIME_BUDGET_H * 3600
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
if MODEL_SOURCE == "hf":
    os.environ["HF_HOME"] = HF_CACHE_DIR
    for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
        os.environ.pop(k, None)
    ensure_packages()
elif MODEL_SOURCE == "kaggle":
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


def free_gpu():
    gc.collect()
    if HAS_CUDA:
        torch.cuda.empty_cache()


def _kagglehub(kind, handle, marker=None):
    """Attached copy if `marker` is already under the input folder, else download with kagglehub (None on failure)."""
    if not handle or (marker and next(INPUT.rglob(marker), None) is not None):
        return None
    try:
        import kagglehub
        print(f"downloading {kind} {handle} ...", flush=True)
        fn = kagglehub.dataset_download if kind == "dataset" else kagglehub.notebook_output_download
        return Path(fn(handle))
    except Exception as e:  # noqa: BLE001
        print(f"  could not download {handle}: {type(e).__name__}: {e}")
        return None


ROOTS = [INPUT] + [p for p in [_kagglehub("dataset", COMP_DATASET, "train.jsonl"),
                               _kagglehub("dataset", EXTRA_DATASET, EXTRA_JSONL[0]) if EXTRA_PER_EPOCH else None]
                   + [_kagglehub("notebook", h) for h in CKPT_NOTEBOOKS] if p]
rg = lambda pattern: sorted({p for r in ROOTS if r.exists() for p in r.rglob(pattern) if ".ipynb_checkpoints" not in str(p)})
print_versions()
print(f"GPUs: {N_GPU} | run {RUN_NAME} | {MODE} | LoRA r{LORA_R} on {TARGETS} | budget {TIME_BUDGET_H} h")

# %% Data and the held-out split (identical in every notebook of this pipeline)
def load_jsonl(path):
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


roots = sorted({p.parent for p in rg("train.jsonl") if (p.parent / "test.jsonl").is_file()
                and "question_bn" in open(p, encoding="utf-8").readline()})
if not roots:
    raise RuntimeError("competition data not found: attach it or set COMP_DATASET")
DATA = roots[0]
train_data = load_jsonl(DATA / "train.jsonl")
test_data = load_jsonl(DATA / "test.jsonl")
ROW = {r["id"]: r for r in train_data + test_data}


def fold0_split(rows):
    """StratifiedKFold(5, shuffle=True, random_state=42) on the answer letter, file order, fold 0 (596 questions)."""
    from sklearn.model_selection import StratifiedKFold
    y = np.array([LETTERS.index(r["answer"]) for r in rows])
    _, va = next(iter(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(len(y)), y)))
    return [rows[i]["id"] for i in sorted(va)]


EVAL = fold0_split(train_data) if MODE == "holdout" else []
FIT = [r for r in train_data if r["id"] not in set(EVAL)][:LIMIT_TRAIN]
GOLD = {r["id"]: LETTERS.index(r["answer"]) for r in train_data}
EVAL_QUICK = [EVAL[i] for i in sorted(np.random.default_rng(0).choice(len(EVAL), min(EPOCH_EVAL_N, len(EVAL)),
                                                                     replace=False))] if EVAL else []
print(f"train on {len(FIT)} competition questions, held out {len(EVAL)}")

EXTRA = []
_xf = [p for name in (EXTRA_JSONL or []) for p in rg(name)] if EXTRA_PER_EPOCH else []
if _xf:
    xf = _xf[0]
    raw = load_jsonl(xf)
    first = next((r.get("image_file") or r.get("image") for r in raw if (r.get("image_file") or r.get("image"))), "")
    img_dir = xf.parent if (xf.parent / first).is_file() else (xf.parent / "images" if (xf.parent / "images" / Path(first).name).is_file() else None)
    if img_dir is None:
        hits = rg(Path(first).name)
        img_dir = hits[0].parents[len(Path(first).parts) - 1] if hits else None
    for n, r in enumerate(raw):
        opts, ans, img = r.get("options_bn") or r.get("options"), str(r.get("answer", "")).strip().upper(), \
            r.get("image_file") or r.get("image")
        if img_dir is None or not img or not isinstance(opts, list) or len(opts) != 5 or ans not in LETTERS:
            continue
        if (img_dir / img).is_file():
            EXTRA.append({"id": f"ext_{n}", "image": str(img_dir / img), "question_bn": r.get("question_bn") or
                          r.get("question", ""), "options_bn": opts, "answer": ans})
    print(f"extra questions: {len(EXTRA)} usable from {xf}; per epoch: {EXTRA_PER_EPOCH}")
else:
    print("no extra questions")



def extra_order():
    """Extra questions, most relevant first: mean of the 5 highest character n-gram (TF-IDF) similarities to the
    competition's training questions (folds 1–4 only, never the held-out ones) and test questions (text only)."""
    order = np.random.default_rng(SEED + 7).permutation(len(EXTRA))
    if not (EXTRA_RANK and EXTRA):
        return order
    from sklearn.feature_extraction.text import TfidfVectorizer
    txt = lambda r: str(r["question_bn"]) + " " + " ".join(map(str, r["options_bn"]))
    comp = [txt(r) for r in FIT + test_data]
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=2, max_features=300_000, sublinear_tf=True)
    X = vec.fit_transform(comp + [txt(EXTRA[i]) for i in order])
    C, E = X[:len(comp)], X[len(comp):]
    sim = np.zeros(E.shape[0])
    for a in range(0, E.shape[0], 2000):
        S = (E[a:a + 2000] @ C.T).toarray()
        sim[a:a + 2000] = np.sort(S, 1)[:, -5:].mean(1)
    print(f"extra questions ranked by similarity to the competition questions: top {sim.max():.2f}, "
          f"median {np.median(sim):.2f}, bottom {sim.min():.2f}")
    return order[np.argsort(-sim, kind="stable")]


EXTRA_ORDER = [int(i) for i in extra_order()]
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


# %% Teacher (only with TEACHER = True): our members' test answers, each calibrated on the held-out questions
def _probs(path):
    if str(path).endswith(".csv"):
        d = pd.read_csv(path)
        P = d[LETTERS].to_numpy(float)
        return list(map(str, d["id"])), P / P.sum(1, keepdims=True)
    z = np.load(path, allow_pickle=False)
    P = z["probs"].astype(np.float64)
    P = P.mean(1) if P.ndim == 3 else P          # (N, views, 5) → mean over option orders
    return list(map(str, z["ids"])), P / P.sum(1, keepdims=True)


def _fit_T(P, y):
    grid = np.exp(np.linspace(np.log(0.3), np.log(5), 50))
    nll = lambda T: -np.log((lambda Q: Q / Q.sum(1, keepdims=True))((P + 1e-12) ** (1 / T))[np.arange(len(y)), y]).mean()
    return float(min(grid, key=nll))


TEACH = {}
if TEACHER:
    held_lp, test_lp = [], []
    for name, (ph, pt) in TEACHER_MEMBERS.items():
        ft = [p for pat in pt.split("|") for p in rg(pat)]
        if not ft:
            continue
        tid, tP = _probs(ft[0])
        fh = [p for pat in ph.split("|") for p in rg(pat)]
        T, hrow = 1.0, None
        if fh:
            hid, hP = _probs(fh[0])
            keep = [k for k, i in enumerate(hid) if i in GOLD]
            if keep:
                T = _fit_T(hP[keep], np.array([GOLD[hid[k]] for k in keep]))
                hrow = dict(zip([hid[k] for k in keep], np.log(hP[keep] + 1e-12) / T))
                acc = np.mean([hP[k].argmax() == GOLD[hid[k]] for k in keep])
                print(f"[teacher] {name}: held-out {acc:.4f} on {len(keep)}, temperature {T:.2f} | test {ft[0].name}")
        else:
            print(f"[teacher] {name}: no held-out file → temperature 1, not checked | test {ft[0].name}")
        test_lp.append(dict(zip(tid, np.log(tP + 1e-12) / T)))
        held_lp.append(hrow)
    for f in rg(TEACHER_CSV):
        tid, tP = _probs(f)
        test_lp.append(dict(zip(tid, np.log(tP + 1e-12))))
        held_lp.append(None)
        print(f"[teacher] {f.name}: {len(tid)} test questions (as given)")

    def _combine(dicts, ids):
        out = {}
        for i in ids:
            v = [d[i] for d in dicts if d is not None and i in d]
            if v:
                s = np.mean(v, 0)
                out[i] = np.exp(s - s.max()) / np.exp(s - s.max()).sum()
        return out
    hk = [d for d in held_lp if d]
    if hk:
        H = _combine(hk, EVAL or list(GOLD))
        print(f"[teacher] ensemble of {len(hk)} calibrated members: held-out {np.mean([H[i].argmax() == GOLD[i] for i in H]):.4f} "
              f"on {len(H)} (what the soft targets are worth)")
    TEACH = _combine(test_lp, [r["id"] for r in test_data])
    if not TEACH:
        raise RuntimeError("TEACHER = True but no member test files found: attach them or set TEACHER_CSV")
PSEUDO = [ROW[i] for i, p in TEACH.items() if p.max() >= PSEUDO_MIN_CONF]
if TEACHER:
    print(f"[teacher] {len(TEACH)} test questions with a teacher answer, {len(PSEUDO)} with top probability ≥ "
          f"{PSEUDO_MIN_CONF}; {min(PSEUDO_PER_EPOCH, len(PSEUDO))} used per epoch")

# %% Model (+ run #1's T4 fixes)
def find_model():
    if MODEL_SOURCE == "local" or (MODEL_DIR and MODEL_SOURCE != "hf"):
        return Path(MODEL_DIR)
    if MODEL_SOURCE == "hf":
        from huggingface_hub import snapshot_download
        token = os.environ.get("HF_TOKEN")
        try:
            from kaggle_secrets import UserSecretsClient
            token = UserSecretsClient().get_secret("HF_TOKEN")
        except Exception:  # noqa: BLE001
            pass
        return Path(snapshot_download(HF_MODEL_ID, token=token, cache_dir=str(Path(HF_CACHE_DIR) / "hub"),
                                      allow_patterns=["*.json", "*.safetensors", "*.jinja", "*.model", "*.txt"]))
    cands = sorted(c.parent for c in INPUT.rglob("config.json") if '"gemma4"' in c.read_text(errors="ignore").replace(" ", ""))
    if not cands:
        raise RuntimeError("No Gemma 4 model attached; set MODEL_SOURCE='hf' or attach it.")
    cands.sort(key=lambda p: "31b" not in str(p).lower())
    return cands[0]


def _checkpoint_reader(model_path):
    """name → tensor straight from the model's safetensors files (to rebuild layers the loader got wrong)."""
    from safetensors import safe_open
    idx = Path(model_path) / "model.safetensors.index.json"
    wmap = json.load(open(idx))["weight_map"] if idx.is_file() else \
        {k: "model.safetensors" for k in safe_open(Path(model_path) / "model.safetensors", "pt").keys()}

    def read(key):
        if key not in wmap:
            return None
        with safe_open(Path(model_path) / wmap[key], "pt") as f:
            return f.get_tensor(key)
    return read


def fix_for_t4(model, model_path=None):
    """Run #1's repairs: wrongly-wrapped Linear4bit → nn.Linear, fp16 compute, bf16 → fp16 via CPU staging."""
    if not HAS_CUDA:
        return
    try:
        import bitsandbytes as bnb
        from accelerate.hooks import add_hook_to_module
    except ImportError:
        return
    n_q, fixed, bad, reloaded, read = 0, [], [], 0, None
    for name, mod in list(model.named_modules()):
        if not isinstance(mod, bnb.nn.Linear4bit):
            continue
        w = mod.weight
        packed = w.dtype == torch.uint8 or (w.ndim == 2 and w.shape[1] == 1)   # really 4-bit: packed bytes
        if packed and getattr(w, "quant_state", None) is not None:
            mod.compute_dtype = torch.float16
            w.quant_state.dtype = torch.float16
            n_q += 1
        elif w.ndim == 2 and w.shape[1] != 1 and getattr(w, "quant_state", None) is None:
            # a layer the checkpoint keeps in full precision (vision tower: llm_int8_skip_modules) but the loader
            # wrapped as 4-bit. Float weight: use it. uint8 weight: the values were cast to bytes (destroyed), so
            # read the original from the checkpoint file.
            if w.is_floating_point():
                W, B = w.data, (mod.bias.data if mod.bias is not None else None)
            else:
                read = read or (_checkpoint_reader(model_path) if model_path else None)
                W = read(name + ".weight") if read else None
                B = read(name + ".bias") if (read and mod.bias is not None) else None
                if W is None or tuple(W.shape) != tuple(w.shape):
                    bad.append(f"{name} {tuple(w.shape)} {w.dtype}")
                    continue
                reloaded += 1
            lin = torch.nn.Linear(w.shape[1], w.shape[0], bias=mod.bias is not None, device=w.device,
                                  dtype=torch.float16)
            with torch.no_grad():
                lin.weight.copy_(W.to(lin.weight.device, torch.float16))
                if mod.bias is not None:
                    lin.bias.copy_((B if B is not None else mod.bias.data).to(lin.weight.device, torch.float16))
            if hasattr(mod, "_hf_hook"):
                add_hook_to_module(lin, mod._hf_hook)
            parent, child = name.rsplit(".", 1) if "." in name else ("", name)
            setattr(model.get_submodule(parent) if parent else model, child, lin)
            fixed.append(name)
        else:
            bad.append(f"{name} {tuple(w.shape)} {w.dtype}")
    print(f"[T4 fix] {n_q} 4-bit layers ok, {len(fixed)} full-precision layers unwrapped "
          f"({reloaded} re-read from the checkpoint) "
          f"{fixed[:3]}{' …' if len(fixed) > 3 else ''}")
    if bad:
        raise RuntimeError(f"4-bit layers without their quantisation data: {bad[:5]}")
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
fix_for_t4(model, MODEL_PATH)
if HAS_CUDA and any(str(d) in ("cpu", "disk") for d in getattr(model, "hf_device_map", {}).values()):
    print("WARNING: part of the model is on the CPU — training will be very slow. Check that 2×T4 is selected.")
DEVICE = model.get_input_embeddings().weight.device
LETTER_IDS = [tok.encode(c, add_special_tokens=False) for c in LETTERS]
assert all(len(t) == 1 for t in LETTER_IDS) and len({t[0] for t in LETTER_IDS}) == 5, LETTER_IDS
LETTER_IDS = [t[0] for t in LETTER_IDS]
print(f"Model ready at {hours():.2f} h")

# %% Prompts: the inference pipeline's own (first look and tiled pass), plus the close-up view
SYSTEM = ("আপনি বাংলাদেশের সংস্কৃতি, সংবাদচিত্র, দৈনন্দিন জীবন, ইতিহাস এবং ছবি বিশ্লেষণে দক্ষ একজন সহায়ক। "
          "ছবিটি মনোযোগ দিয়ে দেখুন, ছবিতে কোনো বাংলা বা ইংরেজি লেখা বা সাইনবোর্ড থাকলে তা পড়ুন এবং "
          "পাঁচটি বিকল্পের (A, B, C, D, E) মধ্য থেকে শুধুমাত্র সঠিক উত্তরটির ইংরেজি অক্ষরটি (A, B, C, D বা E) নির্বাচন করুন।")
TAIL = "\n\nশুধুমাত্র সঠিক বিকল্পের ইংরেজি অক্ষরটি (A, B, C, D, বা E) লিখুন:"
TILES_INTRO = ("প্রথম ছবিটি সম্পূর্ণ দৃশ্য এবং পরের ৪টি ছবি হলো চার কোণের জুম করা অংশ (উপরে-বামে, উপরে-ডানে, "
               "নিচে-বামে, নিচে-ডানে)। সবগুলো ছবি মিলিয়ে সূক্ষ্ম লেখা ও বিবরণ দেখে উত্তর দিন।\n\n")
CROP_INTRO = ("প্রথম ছবিটি সম্পূর্ণ দৃশ্য এবং দ্বিতীয় ছবিটি তার একটি অংশ বড় করে দেখানো। "
              "দুটি ছবি মিলিয়ে সূক্ষ্ম লেখা ও বিবরণ দেখে উত্তর দিন।\n\n")
IDENTITY = (0, 1, 2, 3, 4)


def close_thought_tail(p):
    if p.endswith("<|turn>model\n"):
        return p + "<|channel>thought\n<channel|>"
    if p.endswith("<|channel>thought\n"):
        return p + "<channel|>"
    return p


def tiles_of(img, overlap=TILE_OVERLAP):
    w, h = img.size
    cw, ch = max(1, round(w * (0.5 + overlap / 2))), max(1, round(h * (0.5 + overlap / 2)))
    return [img, img.crop((0, 0, cw, ch)), img.crop((w - cw, 0, w, ch)), img.crop((0, h - ch, cw, h)),
            img.crop((w - cw, h - ch, w, h))]


def random_crop(img, rng):
    w, h = img.size
    area = rng.uniform(*CROP_AREA) * w * h
    ar = math.exp(rng.uniform(math.log(0.6), math.log(1.6)))
    cw, ch = int(min(w, max(16, math.sqrt(area * ar)))), int(min(h, max(16, math.sqrt(area / ar))))
    x, y = int(rng.integers(0, w - cw + 1)), int(rng.integers(0, h - ch + 1))
    return img.crop((x, y, x + cw, y + ch))


def build(row, view, perm=IDENTITY, rng=None):
    img = load_image(row)
    opts = clean_options(row)
    block = "\n".join(f"{l}) {opts[i]}" for l, i in zip(LETTERS, perm))
    q = f"প্রশ্ন: {row['question_bn'].strip()}\n\nবিকল্পসমূহ:\n{block}{TAIL}"
    if view == "tiles":
        images, text = tiles_of(img), TILES_INTRO + q
    elif view == "crop":
        images, text = [img, random_crop(img, rng or np.random.default_rng(0))], CROP_INTRO + q
    else:
        images, text = [img], q
    msgs = [{"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
            {"role": "user", "content": [{"type": "image"} for _ in images] + [{"type": "text", "text": text}]}]
    return close_thought_tail(processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                                            enable_thinking=False)), images


def letter_logits(rows, view, soft, perms=None, rng=None):
    perms = perms or [IDENTITY] * len(rows)
    built = [build(r, view, p, rng) for r, p in zip(rows, perms)]
    enc = processor(text=[b[0] for b in built], images=[b[1] for b in built], padding=True, return_tensors="pt",
                    images_kwargs={"max_soft_tokens": soft})
    enc = {k: (v.to(DEVICE).to(DTYPE) if k.startswith("pixel_values") else v.to(DEVICE)) if torch.is_tensor(v) else v
           for k, v in enc.items()}
    return model(**enc, logits_to_keep=1, use_cache=False).logits[:, -1].float()[:, LETTER_IDS]


# %% Checkpoints: continue this run, start from another run's epoch, or start fresh
def _adapter_finite(d):
    f = Path(d) / "adapter_model.safetensors"
    if not f.is_file():
        return True
    from safetensors.torch import load_file
    return all(bool(torch.isfinite(t.float()).all()) for t in load_file(f).values())


def states(run):
    out = []
    for p in rg("train_state.json") + ([OUTPUT / "train_state.json"] if (OUTPUT / "train_state.json").is_file() else []):
        try:
            s = json.load(open(p))
        except ValueError:
            continue
        if s.get("run_name") == run:
            if not _adapter_finite(p.parent / "latest"):
                print(f"WARNING: {p.parent} skipped: its latest/ adapter contains NaN/inf (a broken earlier session)")
                continue
            out.append((s.get("seen", 0), s.get("epoch", 0), p.parent, s))
    return sorted(out, key=lambda t: (t[1], t[0]))


def copy_forward(src):
    """Bring an earlier session's epoch adapters, scores and log into this output, so the chain carries everything."""
    if src.resolve() == OUTPUT.resolve():
        return
    for d in sorted((src / "epochs").glob("e*")):
        if not (OUTPUT / "epochs" / d.name).exists():
            shutil.copytree(d, OUTPUT / "epochs" / d.name)
    for name in ("train_log.csv",):
        if (src / name).is_file() and not (OUTPUT / name).is_file():
            shutil.copy(src / name, OUTPUT / name)


STORE, STORE_FILE = {}, OUTPUT / "eval_scores.jsonl"


def load_scores(path):
    if path.is_file():
        for line in open(path, encoding="utf-8"):
            try:
                r = json.loads(line)
                STORE[(r["id"], r["tag"])] = np.array(r["L"], dtype=float)
            except (ValueError, KeyError):
                pass


TARGET_RE = (r".*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)"
             + (r"|mlp\.(gate_proj|up_proj|down_proj)" if TARGETS == "all" else "") + ")")
model.config.use_cache = False
# reentrant checkpointing: the non-reentrant kind keeps a reference cycle through the C++ autograd graph whenever a
# forward pass gets no backward pass (an easy extra question, or an out-of-memory error part-way): its saved
# activations (≈ 0.5–1 GB each) were never freed, and the run ran out of GPU memory after a few dozen questions.
# Same gradients (checked); needs the input embeddings to require grad.
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
model.enable_input_require_grads()
mine = states(RUN_NAME)
RESUME_DIR = mine[-1][2] if mine and (mine[-1][2] / "latest" / "adapter_config.json").is_file() else None
if RESUME_DIR:
    STATE = dict(mine[-1][3])
    for k, v in dict(EPOCHS=STATE["epochs"], MODE=STATE["mode"], INIT_FROM=STATE.get("init_from"),
                     TEACHER=STATE.get("teacher", False), SEED=STATE["seed"]).items():
        if globals()[k] != v:
            print(f"NOTE: continuing run {RUN_NAME} with its original {k}={v!r} (settings say {globals()[k]!r})")
            globals()[k] = v
    if STATE.get("extra_n", len(EXTRA)) != len(EXTRA):
        print(f"WARNING: the extra-question file changed ({STATE['extra_n']} → {len(EXTRA)} questions). The current "
              "epoch's plan refers to the old file: attach the same file as before")
    copy_forward(RESUME_DIR)
    load_scores(RESUME_DIR / "eval_scores.jsonl")
    model = PeftModel.from_pretrained(model, RESUME_DIR / "latest", is_trainable=True)
    print(f"Continuing run {RUN_NAME} from {RESUME_DIR}: epoch {STATE['epoch']}, {STATE['pos']} questions into it, "
          f"{STATE['opt_steps']} optimiser steps done")
    if FINISH_AFTER_EPOCH and STATE["start_epoch"] + STATE["epochs"] != FINISH_AFTER_EPOCH:
        if STATE["epoch"] > FINISH_AFTER_EPOCH or (STATE["epoch"] == FINISH_AFTER_EPOCH and not STATE.get("plan")):
            raise RuntimeError(f"FINISH_AFTER_EPOCH={FINISH_AFTER_EPOCH}: the run is already at epoch {STATE['epoch']}")
        STATE.setdefault("extra_parts", STATE["epochs"])   # later epochs keep their share of the extra questions
        STATE["epochs"] = EPOCHS = FINISH_AFTER_EPOCH - STATE["start_epoch"]
        left = (len(STATE["plan"]) - STATE["pos"]) if STATE.get("plan") else 0
        k = STATE["extra_parts"]
        for e_ in range(STATE["epoch"] + (1 if STATE.get("plan") else 0), FINISH_AFTER_EPOCH + 1):
            n_x = len(EXTRA_ORDER[(e_ - STATE["start_epoch"] - 1) % k::k]) if EXTRA and EXTRA_PER_EPOCH else 0
            n_x = n_x if EXTRA_PER_EPOCH == "all" else min(n_x, int(EXTRA_PER_EPOCH or 0))
            left += len(FIT) + n_x + (HARD_REPLAY_MAX and min(HARD_REPLAY_MAX, int(0.15 * len(FIT)))) \
                + (min(PSEUDO_PER_EPOCH, len(PSEUDO)) if STATE["teacher"] else 0)
        STATE["total_steps"] = STATE["opt_steps"] + math.ceil(left / GRAD_ACCUM)
        print(f"FINISH_AFTER_EPOCH: the run now ends after epoch {FINISH_AFTER_EPOCH}; ≈ {left} questions left, "
              f"learning rate decays to {MIN_LR_FRAC * LR:.0e} by step ≈ {STATE['total_steps']}")
else:
    STATE = dict(run_name=RUN_NAME, mode=MODE, epochs=EPOCHS, seed=SEED, teacher=TEACHER, init_from=INIT_FROM,
                 start_epoch=0, epoch=1, extra_n=len(EXTRA), pos=0, plan=None, seen=0, opt_steps=0, skipped=0, oom=0, wrong={},
                 wrong_cur=[], epochs_done=[], epoch_eval={}, total_steps=None,
                 settings=dict(r=LORA_R, alpha=LORA_ALPHA, targets=TARGETS, lr=LR, train_soft=TRAIN_SOFT,
                               view_mix=VIEW_MIX, extra_per_epoch=EXTRA_PER_EPOCH, hard_replay=HARD_REPLAY_MAX,
                               label_smooth=LABEL_SMOOTH, pseudo_per_epoch=PSEUDO_PER_EPOCH if TEACHER else 0))
    if INIT_FROM:
        run, _, ep = str(INIT_FROM).partition(":")
        src = states(run)
        if not src:
            raise RuntimeError(f"INIT_FROM={INIT_FROM!r}: no output of run {run!r} attached")
        src_dir, src_state = src[-1][2], src[-1][3]
        eps = sorted(int(d.name[1:]) for d in (src_dir / "epochs").glob("e*") if (d / "adapter_config.json").is_file())
        e0 = int(ep[1:]) if ep else (eps[-1] if eps else 0)
        if e0 not in eps:
            raise RuntimeError(f"INIT_FROM={INIT_FROM!r}: epoch {e0} not in {src_dir}/epochs (have {eps})")
        copy_forward(src_dir)
        for d in (OUTPUT / "epochs").glob("e*"):       # epochs after the starting one do not belong to this branch
            if int(d.name[1:]) > e0:
                shutil.rmtree(d)
        STATE.update(start_epoch=e0, epoch=e0 + 1, init_mode=src_state.get("mode"),
                     wrong={k: v for k, v in src_state.get("wrong", {}).items() if int(k) <= e0})  # hard replay carries on
        if src_state.get("mode") != MODE:
            print(f"WARNING: {run} was trained in mode {src_state.get('mode')!r}, this run is {MODE!r}")
        model = PeftModel.from_pretrained(model, src_dir / "epochs" / f"e{e0}", is_trainable=True)
        print(f"Starting from run {run}, epoch {e0} ({src_dir}); this run trains epochs {e0 + 1}–{e0 + EPOCHS}")
    else:
        model = get_peft_model(model, LoraConfig(r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT,
                                                 target_modules=TARGET_RE, bias="none"))
load_scores(STORE_FILE)
with open(STORE_FILE, "w", encoding="utf-8") as fh:   # one merged file that the next session can read
    for (i, t), L in STORE.items():
        fh.write(json.dumps({"id": i, "tag": t, "L": [round(float(x), 4) for x in L]}) + "\n")
_out = open(STORE_FILE, "a", encoding="utf-8")


def put(rid, tag, L):
    STORE[(rid, tag)] = np.asarray(L, dtype=float)
    _out.write(json.dumps({"id": rid, "tag": tag, "L": [round(float(x), 4) for x in L]}) + "\n")
    _out.flush()


model.print_trainable_parameters()
_kinds = {}
for n, _ in model.named_modules():
    m = re.search(r"\.(\w+_proj)\.lora_A$", n) or re.search(r"\.(\w+_proj)\.lora_A\.default$", n)
    if m:
        _kinds[m.group(1)] = _kinds.get(m.group(1), 0) + 1
print("adapted layers:", _kinds)
assert _kinds, "no trainable parameters — target names did not match"
if TARGETS == "all" and not INIT_FROM and not RESUME_DIR:
    assert {"gate_proj", "up_proj", "down_proj"} <= set(_kinds), "MLP layers not adapted: check TARGET_RE"
params = [p for p in model.parameters() if p.requires_grad]
# The optimiser runs on the CPU in fp32: plain torch AdamW (the maths runs #1/#2 trained with), on a CPU master copy of
# the adapter. Its state takes no GPU memory, and bitsandbytes' 8-bit optimisers (the paged one turned the weights
# into NaN with the model split over 2 GPUs) are not used. Costs ≈ 1–2 s per optimiser step (≈ 2% of a step).
_pin = HAS_CUDA
MASTER = [p.detach().to("cpu", torch.float32, copy=True) for p in params]
for m in MASTER:
    if _pin:
        m.data = m.data.pin_memory()
    m.grad = torch.zeros_like(m, pin_memory=_pin) if _pin else torch.zeros_like(m)
optimizer = torch.optim.AdamW(MASTER, lr=LR, weight_decay=0.0, foreach=True)
OPT_NAME = "AdamW fp32 on CPU"
STATE.setdefault("loss_scale", 4096.0)     # dynamic fp16 loss scale (as GradScaler, but on the CPU copy)
STATE.setdefault("scale_good", 0)
if RESUME_DIR and (RESUME_DIR / "latest" / "optim.pt").is_file():
    try:
        ck = torch.load(RESUME_DIR / "latest" / "optim.pt", map_location="cpu", weights_only=False)
        optimizer.load_state_dict(ck["cpu_adamw"])
        print("optimiser state restored")
    except Exception as e:  # noqa: BLE001
        print(f"WARNING: optimiser state not restored ({type(e).__name__}: {e}); continuing with fresh moments")
print(f"optimiser {OPT_NAME}: {sum(m.numel() for m in MASTER) / 1e6:.0f} M trainable values")

# %% fp16 guard and diagnosis
# Gemma's activations are very large in places; the T4 computes in fp16 (max 65,504). An activation that crosses it
# becomes inf, then NaN in the next normalisation, and the question's loss is lost. The guard clamps the inputs and
# outputs of every projection, every norm and every layer of the language model to ±60,000 (a no-op for normal
# values) and counts how often it had to act. The diagnosis (run once, on the first question that still fails) finds
# the first module whose output is not finite and checks the same question with the adapter switched off.
F16_MAX = 6.0e4
GUARD = {"on": bool(FP16_GUARD and (DTYPE == torch.float16 or os.environ.get("FT5_TEST_GUARD"))), "n": {}}


class _Clamp(torch.autograd.Function):
    """clamp forward, gradient passed through unchanged: saves no tensor (no extra memory under checkpointing)"""
    @staticmethod
    def forward(ctx, x):
        return x.clamp(-F16_MAX, F16_MAX)

    @staticmethod
    def backward(ctx, g):
        return g


def _clamp(t):
    if torch.is_tensor(t) and t.dtype in (torch.float16, DTYPE) and GUARD["on"]:
        c = _Clamp.apply(t)
        k = c.device
        GUARD["n"][k] = GUARD["n"].get(k, 0) + (c.abs() >= F16_MAX).sum()   # stays on the GPU (no sync)
        return c
    return t


def _out_hook(mod, inp, out):
    if isinstance(out, tuple):
        return (_clamp(out[0]),) + tuple(out[1:])
    return _clamp(out)


def _in_hook(mod, args):
    if args and torch.is_tensor(args[0]):
        return (_clamp(args[0]),) + tuple(args[1:])
    return None


_LAYER = re.compile(r".*language_model\.layers\.\d+")
_PROJ = re.compile(r".*language_model\.layers\.\d+\.(self_attn|mlp)\.\w+_proj")
_n_hooks = 0
for _n, _m in model.named_modules():
    if _LAYER.fullmatch(_n):
        _m.register_forward_hook(_out_hook)
        _n_hooks += 1
    elif _PROJ.fullmatch(_n) or (".language_model.layers." in _n and "norm" in type(_m).__name__.lower()):
        _m.register_forward_pre_hook(_in_hook)
        _m.register_forward_hook(_out_hook)
        _n_hooks += 1
print(f"fp16 guard: {'on' if GUARD['on'] else 'off'} ({_n_hooks} modules)")


def guard_count():
    n = sum(int(v) for v in GUARD["n"].values())
    GUARD["n"] = {}
    return n


@torch.no_grad()
def diagnose(row, view, perm, rng_seed):
    """Where does the forward pass stop being finite? Printed once; costs a few seconds."""
    was_on = GUARD["on"]
    GUARD["on"] = False             # raw values; same mode as training (dropout included)
    first, peak, hooks = [], {}, []

    def watch(name):
        def h(mod, inp, out):
            t = out[0] if isinstance(out, tuple) else out
            if not (torch.is_tensor(t) and t.is_floating_point()):
                return
            if _LAYER.fullmatch(name):
                peak[name] = float(t.float().abs().nan_to_num(posinf=1e30).max())
            if not first and not bool(torch.isfinite(t).all()):
                x = inp[0] if inp and torch.is_tensor(inp[0]) and inp[0].is_floating_point() else None
                first.append(f"{name} ({type(mod).__name__}, max |input| "
                             + (f"{float(x.float().abs().nan_to_num(posinf=1e30).max()):.3g})" if x is not None else "?)"))
        return h
    for n, m in model.named_modules():
        if n and not any(x in n for x in (".lora_", ".base_layer", "lora_dropout")):
            hooks.append(m.register_forward_hook(watch(n)))
    lines = []
    try:
        for label, off in (("with the adapter", False), ("adapter OFF", True)):
            first.clear()
            peak.clear()
            try:
                if off:
                    with model.disable_adapter():
                        L = letter_logits([row], view, TRAIN_SOFT, [perm], np.random.default_rng(rng_seed))
                else:
                    L = letter_logits([row], view, TRAIN_SOFT, [perm], np.random.default_rng(rng_seed))
                top = sorted(peak.items(), key=lambda kv: -kv[1])[:3]
                lines.append(f"  {label}: logits {'finite' if bool(torch.isfinite(L).all()) else 'NOT finite'}; "
                             f"first non-finite output: {first[0] if first else 'none'}; largest layer outputs: "
                             + ", ".join(f"layer {k.split('.')[-1]}: {v:.3g}" for k, v in top))
            except torch.cuda.OutOfMemoryError:
                free_gpu()
                lines.append(f"  {label}: out of memory during the check")
    finally:
        for h in hooks:
            h.remove()
        GUARD["on"] = was_on
    a = max(float(m.abs().max()) for m in MASTER)
    lines.append(f"  largest adapter weight {a:.3g}; optimiser steps {STATE['opt_steps']}; "
                 f"lr now {lr_at(STATE['opt_steps']):.2e}; loss scale {STATE['loss_scale']:g}")
    if HAS_CUDA:
        lines.append("  GPU memory: " + ", ".join(f"GPU{d} {torch.cuda.memory_allocated(d) / 2**30:.1f} GB in use, "
                                                 f"{torch.cuda.memory_reserved(d) / 2**30:.1f} reserved"
                                                 for d in range(N_GPU)))
    return "\n".join(lines)


# %% The plan: which questions, in which epoch, with which answer position and view
POOLS = {"comp": FIT, "hard": FIT, "extra": EXTRA, "pseudo": PSEUDO}
FIRST_EPOCH, LAST_EPOCH = STATE["start_epoch"] + 1, STATE["start_epoch"] + STATE["epochs"]


def extra_part(e):
    """Epoch e's share of the ranked pool: rank k goes to part k mod EPOCHS, so every epoch gets a similar mix and
    no question repeats within a run; with a number, the most relevant N of that part."""
    k = STATE.get("extra_parts", STATE["epochs"])
    part = EXTRA_ORDER[(e - STATE["start_epoch"] - 1) % k::k]
    return part if EXTRA_PER_EPOCH == "all" else part[:int(EXTRA_PER_EPOCH)]


def make_plan(e):
    rng = np.random.default_rng([STATE["seed"], 1000 + e])
    plan = [["comp", i] for i in range(len(FIT))]
    if EXTRA and EXTRA_PER_EPOCH:
        plan += [["extra", i] for i in extra_part(e)]
    if STATE["teacher"] and PSEUDO and PSEUDO_PER_EPOCH:
        plan += [["pseudo", int(i)] for i in rng.choice(len(PSEUDO), min(PSEUDO_PER_EPOCH, len(PSEUDO)), replace=False)]
    hard = STATE["wrong"].get(str(e - 1), [])
    if HARD_REPLAY_MAX and hard:
        plan += [["hard", int(i)] for i in rng.choice(hard, min(len(hard), HARD_REPLAY_MAX), replace=False)]
    return [plan[i] for i in rng.permutation(len(plan))]


def example(e, j, kind, idx):
    """(row, view, perm, target) for the j-th question of epoch e: reproducible, so a resumed session repeats it."""
    rng = np.random.default_rng([STATE["seed"], e, j])
    row = POOLS[kind][idx]
    view = str(rng.choice(list(VIEW_MIX), p=np.array(list(VIEW_MIX.values())) / sum(VIEW_MIX.values())))
    if kind == "pseudo":
        perm = tuple(int(x) for x in rng.permutation(5))
        return row, view, perm, ("soft", TEACH[row["id"]][list(perm)]), rng
    gold = LETTERS.index(row["answer"])
    if kind == "comp":
        slot = (idx + e) % 5                       # Latin square: 5 consecutive epochs → every letter once
    elif kind == "hard":
        slot = (idx + e + 1 + int(rng.integers(4))) % 5   # a different letter from this epoch's first showing
    else:
        slot = int(rng.integers(5))
    rest = [int(x) for x in rng.permutation([o for o in range(5) if o != gold])]
    perm = tuple(rest[:slot] + [gold] + rest[slot:])
    return row, view, perm, ("hard", slot), rng


if STATE["total_steps"] is None:
    per_epoch = len(FIT) + (len(extra_part(FIRST_EPOCH)) if EXTRA and EXTRA_PER_EPOCH else 0) + (min(PSEUDO_PER_EPOCH, len(PSEUDO)) if STATE["teacher"] else 0)
    est = STATE["epochs"] * per_epoch + (STATE["epochs"] - (0 if STATE["wrong"] else 1)) * min(HARD_REPLAY_MAX, 0.15 * len(FIT))
    STATE["total_steps"] = max(2, math.ceil(est / GRAD_ACCUM))
TOTAL_STEPS = STATE["total_steps"]


def lr_at(step):   # linear warm-up, then cosine to MIN_LR_FRAC over the whole run (all sessions)
    lr = LR * STATE.get("lr_mult", 1.0)     # halved by each roll-back
    if step < WARMUP_STEPS:
        return lr * (step + 1) / WARMUP_STEPS
    t = min(1.0, (step - WARMUP_STEPS) / max(1, TOTAL_STEPS - WARMUP_STEPS))
    return lr * (MIN_LR_FRAC + (1 - MIN_LR_FRAC) * 0.5 * (1 + math.cos(math.pi * t)))


def save_state():
    json.dump(STATE, open(OUTPUT / "train_state.json", "w"), indent=0)


def save_latest():
    if not all_finite(MASTER):
        raise RuntimeError("refusing to save: the adapter has NaN/inf values")
    model.save_pretrained(OUTPUT / "latest", selected_adapters=["default"])
    if (OUTPUT / "latest" / "default").is_dir():     # older peft nests non-default names; keep a flat folder
        for f in (OUTPUT / "latest" / "default").iterdir():
            shutil.move(str(f), OUTPUT / "latest" / f.name)
    torch.save({"cpu_adamw": optimizer.state_dict()}, OUTPUT / "latest" / "optim.pt")
    save_state()


def save_epoch(e):
    """This epoch's adapter in fp16 (half the size; the soup and later runs start from these)."""
    from safetensors.torch import load_file, save_file
    d = OUTPUT / "epochs" / f"e{e}"
    model.save_pretrained(d, selected_adapters=["default"])
    f = d / "adapter_model.safetensors"
    save_file({k: v.to(torch.float16).contiguous() for k, v in load_file(f).items()}, f)


# %% Quick held-out check (used after every epoch) and the final scorer
@torch.inference_mode()
def score(ids, tag, soft, bs=2, stop_at=None):
    todo = [i for i in ids if (i, tag) not in STORE]
    guard_count()
    t0 = time.time()
    for k in tqdm(range(0, len(todo), bs), desc=tag, leave=False):
        if stop_at and time.time() > stop_at:
            print(f"  {tag}: stopped for time ({k}/{len(todo)} scored); the next session finishes it")
            return False
        rows = [ROW[i] for i in todo[k:k + bs]]
        try:
            L = letter_logits(rows, "full", soft).cpu().numpy()
        except torch.cuda.OutOfMemoryError:
            free_gpu()
            L = np.stack([letter_logits([r], "full", soft).cpu().numpy()[0] for r in rows])
        for r, l in zip(rows, L):
            put(r["id"], tag, l)
    if todo:
        nc = guard_count()
        print(f"  {tag}: {len(todo)} questions in {(time.time() - t0) / 60:.1f} min"
              + (f" (fp16 guard clamped {nc} values: use the same guard at inference)" if nc else ""))
    return True


acc_of = lambda tag, ids: float(np.mean([np.argmax(STORE[(i, tag)]) == GOLD[i] for i in ids if (i, tag) in STORE]))

# %% Training
SNAP = [m.detach().clone() for m in MASTER]   # last weights known to give finite losses (CPU)
GROUP_OK = [True]


def roll_back():
    with torch.no_grad():
        for s_, m, p in zip(SNAP, MASTER, params):
            m.copy_(s_)
            p.copy_(s_)
            p.grad = None
    optimizer.state.clear()
    STATE["lr_mult"] = STATE.get("lr_mult", 1.0) * 0.5
    STATE["rollbacks"] = STATE.get("rollbacks", 0) + 1


def all_finite(ts):
    return all(bool(torch.isfinite(t).all()) for t in ts)


def opt_step():
    """One optimiser step on the CPU copy: unscale the gradients, skip the step if any is inf/NaN (fp16 overflow:
    the loss scale halves, as GradScaler does), clip, AdamW, copy the new weights to the GPUs. A step can never put
    NaN/inf into the adapter."""
    STATE["opt_steps"] += 1
    if not any(p.grad is not None for p in params):
        # every question of this group was an easy extra (no backward pass): nothing to apply; the schedule advances
        STATE["empty_steps"] = STATE.get("empty_steps", 0) + 1
        return
    inv = 1.0 / STATE["loss_scale"]
    for p, m in zip(params, MASTER):
        if p.grad is None:
            m.grad.zero_()
        else:
            m.grad.copy_(p.grad, non_blocking=_pin)
    if _pin:
        for d in range(N_GPU):              # every GPU: the copies run on each parameter's own device
            torch.cuda.synchronize(d)
    for p in params:
        p.grad = None
    torch._foreach_mul_([m.grad for m in MASTER], inv)
    if not all_finite(m.grad for m in MASTER):
        STATE["loss_scale"] = max(1.0, STATE["loss_scale"] / 2)
        STATE["scale_good"] = 0
        STATE["overflow_steps"] = STATE.get("overflow_steps", 0) + 1
        return
    STATE["scale_good"] += 1
    if STATE["scale_good"] % 500 == 0:
        STATE["loss_scale"] = min(2.0 ** 16, STATE["loss_scale"] * 2)
    if GROUP_OK[0]:      # these weights just gave finite losses: the point to roll back to if the next ones do not
        for s_, m in zip(SNAP, MASTER):
            s_.copy_(m)
        GROUP_OK[0] = False
    for g in optimizer.param_groups:
        g["lr"] = lr_at(STATE["opt_steps"] - 1)
    torch.nn.utils.clip_grad_norm_(MASTER, 1.0)
    optimizer.step()
    with torch.no_grad():
        for p, m in zip(params, MASTER):
            p.copy_(m, non_blocking=_pin)
    if _pin:
        for d in range(N_GPU):              # every GPU: the copies run on each parameter's own device
            torch.cuda.synchronize(d)


mem = lambda: ", ".join(f"GPU{d} {torch.cuda.max_memory_allocated(d) / 2**30:.1f} GB" for d in range(N_GPU))
LOG = pd.read_csv(OUTPUT / "train_log.csv").to_dict("records") if (OUTPUT / "train_log.csv").is_file() else []
STOP_AT = DEADLINE - 20 * 60
QUICK_SEC = 3.0 * len(EVAL_QUICK)
run_loss = run_hit = run_n = 0.0
t_start, last_save, n_timed, sec = time.time(), time.time(), 0, None
model.train()
for _p in params:
    _p.grad = None
stopped = False
SEEN0 = STATE["seen"]
bad_streak = oom_streak = 0
DIAG_DONE = False
win_seen0, win_skip0 = STATE["seen"], STATE["skipped"]
assert all(bool(torch.isfinite(p).all()) for p in params), "the adapter loaded with non-finite weights"
mem_now = lambda: sum(torch.cuda.memory_allocated(d) for d in range(N_GPU)) / 2**30 if HAS_CUDA else 0.0
if HAS_CUDA:   # pre-flight (≈ 10 s): a forward pass without backward must not leave GPU memory behind
    free_gpu()
    m0 = mem_now()
    for _ in range(2):
        _r = (FIT + EXTRA)[0]
        float(letter_logits([_r], "full", TRAIN_SOFT)[0, 0].detach())
    free_gpu()
    _leak = mem_now() - m0
    print(f"memory check: {m0:.2f} GB in use at rest, {_leak * 1024:+.0f} MB after 2 forward passes without backward")
    if _leak > 0.1:
        raise RuntimeError(f"GPU memory leak: {_leak:.2f} GB left behind by 2 forward passes; stopping before training")
MEM_REST = mem_now()
while STATE["epoch"] <= LAST_EPOCH and not stopped:
    e = STATE["epoch"]
    if STATE["plan"] is None:
        STATE.update(plan=make_plan(e), pos=0, wrong_cur=[])
        counts = pd.Series([k for k, _ in STATE["plan"]]).value_counts().to_dict()
        print(f"\nEpoch {e} ({e - STATE['start_epoch']} of {STATE['epochs']} in this run): {len(STATE['plan'])} "
              f"questions {counts}")
    plan = STATE["plan"]
    bar = tqdm(total=len(plan), initial=STATE["pos"], desc=f"epoch {e}")
    while STATE["pos"] < len(plan):
        if STATE["seen"] % GRAD_ACCUM == 0 and (time.time() > STOP_AT or (SESSION_MAX_QUESTIONS and
                                                                     STATE["seen"] - SEEN0 >= SESSION_MAX_QUESTIONS)):
            print(f"\nSession time used up at {hours():.2f} h: saving; attach this output to continue")
            stopped = True
            break
        j = STATE["pos"]
        kind, idx = plan[j]
        row, view, perm, (ttype, target), rng = example(e, j, kind, idx)
        loss = lg = logp = None
        for v in ([view, "full"] if view != "full" else ["full"]):
            try:
                lg = letter_logits([row], v, TRAIN_SOFT, [perm], rng)
                logp = F.log_softmax(lg[0], -1)
                if ttype == "hard":
                    loss = -((1 - LABEL_SMOOTH) * logp[target] + LABEL_SMOOTH * logp.mean())
                    hit = int(lg[0].argmax().item() == target)
                else:
                    q = torch.tensor(target, dtype=logp.dtype, device=logp.device)
                    loss = -(q * logp).sum() * PSEUDO_WEIGHT
                    hit = int(lg[0].argmax().item() == int(np.argmax(target)))
                easy = (kind == "extra" and EXTRA_EASY_SKIP and ttype == "hard"
                        and float(logp[target].detach().exp()) >= EXTRA_EASY_SKIP)
                if easy:
                    STATE["easy_skipped"] = STATE.get("easy_skipped", 0) + 1   # no backward pass: ≈ ⅓ of the cost
                elif torch.isfinite(loss):
                    (loss * (STATE["loss_scale"] / GRAD_ACCUM)).backward()
                break
            except torch.cuda.OutOfMemoryError:
                loss = lg = logp = None
                STATE["oom"] += 1
                free_gpu()
        loss = None if loss is None else float(loss.detach())   # drops the graph (an easy question has no backward)
        lg = logp = None
        if loss is not None and math.isfinite(loss):
            run_loss += loss
            run_hit += hit
            run_n += 1
            if kind == "comp" and not hit:
                STATE["wrong_cur"].append(idx)
            GROUP_OK[0] = True
            bad_streak = oom_streak = 0
        elif loss is None:      # out of memory on every view
            STATE["skipped"] += 1
            oom_streak += 1
            if oom_streak >= 3 * GRAD_ACCUM:
                raise RuntimeError(f"{oom_streak} questions in a row ran out of GPU memory.\n"
                                   + diagnose(row, "full", perm, [STATE['seed'], e, j]))
        else:                   # non-finite loss
            STATE["skipped"] += 1
            STATE["nonfinite"] = STATE.get("nonfinite", 0) + 1
            bad_streak += 1
            if not DIAG_DONE:
                DIAG_DONE = True
                print(f"\nNon-finite loss at epoch {e}, question {j} ({kind}, {view} view). Diagnosis:\n"
                      + diagnose(row, view, perm, [STATE['seed'], e, j]), flush=True)
            if bad_streak >= 2 * GRAD_ACCUM:
                if STATE.get("rollbacks", 0) >= 3:
                    raise RuntimeError(f"{bad_streak} non-finite losses in a row even after 3 roll-backs: the cause "
                                       "is not the adapter's last steps. Diagnosis:\n"
                                       + diagnose(row, view, perm, [STATE['seed'], e, j]))
                roll_back()
                bad_streak = 0
                print(f"\nWARNING: {2 * GRAD_ACCUM} non-finite losses in a row: adapter rolled back to its last good "
                      f"weights, optimiser moments reset, learning rate halved (×{STATE['lr_mult']:g}); "
                      f"roll-back {STATE['rollbacks']} of at most 3", flush=True)
        STATE["pos"] = j + 1
        STATE["seen"] += 1
        bar.update(1)
        if STATE["seen"] % GRAD_ACCUM == 0:
            opt_step()
            n_timed += GRAD_ACCUM
            if n_timed == 2 * GRAD_ACCUM or STATE["opt_steps"] % 25 == 0:
                sec = (time.time() - t_start) / n_timed
                left_q = (len(plan) - STATE["pos"]) + (LAST_EPOCH - e) * TOTAL_STEPS * GRAD_ACCUM / STATE["epochs"]
                if n_timed == 2 * GRAD_ACCUM:
                    per_sess = (TIME_BUDGET_H - 0.6) * 3600 / sec
                    print(f"\n{sec:.1f} s per training question → the rest of the run ≈ {left_q * sec / 3600:.1f} h "
                          f"of training ≈ {math.ceil(left_q / per_sess)} session(s) of {TIME_BUDGET_H} h "
                          f"(≈ {per_sess:.0f} questions per session). Memory: "
                          + mem())
            if STATE["opt_steps"] % 25 == 0:
                win_q = STATE["seen"] - win_seen0
                win_skip = STATE["skipped"] - win_skip0
                LOG.append(dict(epoch=e, step=STATE["opt_steps"], seen=STATE["seen"], hours=round(hours(), 3),
                                loss=run_loss / max(run_n, 1), train_acc=run_hit / max(run_n, 1),
                                lr=lr_at(STATE["opt_steps"]), skipped=STATE["skipped"], oom=STATE["oom"],
                                overflow_steps=STATE.get("overflow_steps", 0), loss_scale=STATE["loss_scale"],
                                clamped=guard_count()))
                print(f"  epoch {e} step {LOG[-1]['step']}/{TOTAL_STEPS}: loss {LOG[-1]['loss']:.3f}, "
                      f"train accuracy {LOG[-1]['train_acc']:.2f} on {int(run_n)}, lr {LOG[-1]['lr']:.1e}"
                      + (f", {win_skip} non-finite" if win_skip else "")
                      + f", overflow-skipped steps {STATE.get('overflow_steps', 0)}"
                      + (f", fp16 guard clamped {LOG[-1]['clamped']} values" if LOG[-1]['clamped'] else "")
                      + (f", {STATE['oom']} out-of-memory so far" if STATE["oom"] else "")
                      + (f" | memory in use {mem_now():.1f} GB (at start {MEM_REST:.1f})" if HAS_CUDA else "")
                      + (f" | peak memory {mem()}" if STATE["opt_steps"] % 100 == 0 else ""))
                pd.DataFrame(LOG).to_csv(OUTPUT / "train_log.csv", index=False)
                # health check: stop at once (instead of burning GPU hours) if training has visibly broken. The model
                # starts at ≈ 0.8 training accuracy; 0.2 is guessing. The last save (≤ SAVE_EVERY_MIN old) is kept.
                broken = None
                if win_q >= 10 * GRAD_ACCUM and win_skip > 0.25 * win_q:
                    broken = f"{win_skip} of the last {win_q} questions gave a non-finite loss"
                elif HEALTH_MIN_ACC and run_n >= 10 * GRAD_ACCUM and STATE["opt_steps"] > WARMUP_STEPS and run_hit / run_n < HEALTH_MIN_ACC:
                    broken = f"training accuracy fell to {run_hit / run_n:.2f} (loss {run_loss / run_n:.2f})"
                elif STATE.get("overflow_steps", 0) > 50 and STATE.get("overflow_steps", 0) > 0.2 * STATE["opt_steps"]:
                    broken = f"{STATE['overflow_steps']} of {STATE['opt_steps']} steps had inf/NaN gradients"
                if HAS_CUDA and not broken and mem_now() > MEM_REST + 1.0:
                    free_gpu()
                    if mem_now() > MEM_REST + 1.0:
                        broken = (f"GPU memory in use grew from {MEM_REST:.1f} to {mem_now():.1f} GB between steps "
                                  "(a leak: it would end in out-of-memory errors)")
                if broken:
                    raise RuntimeError(f"training is broken: {broken}. Stopped to save GPU time; the last saved "
                                       "state (latest/) passed this check. Lower LR before continuing.")
                run_loss = run_hit = run_n = 0.0
                win_seen0, win_skip0 = STATE["seen"], STATE["skipped"]
                if time.time() - last_save > SAVE_EVERY_MIN * 60:   # only right after a passed health check
                    save_latest()
                    last_save = time.time()
    bar.close()
    if stopped:
        break
    # ---- end of epoch e
    if STATE["seen"] % GRAD_ACCUM:          # flush a partial accumulation at the very end
        opt_step()
        STATE["seen"] += GRAD_ACCUM - STATE["seen"] % GRAD_ACCUM
    save_epoch(e)
    STATE["wrong"][str(e)] = sorted(set(STATE["wrong_cur"]))
    STATE["epochs_done"].append(e)
    msg = f"Epoch {e} done at {hours():.2f} h; {len(STATE['wrong'][str(e)])} competition questions answered wrong in training"
    if EVAL_QUICK and time.time() + QUICK_SEC < STOP_AT:
        model.eval()
        tag = f"{RUN_NAME}-e{e}-q{TRAIN_SOFT}"
        if score(EVAL_QUICK, tag, TRAIN_SOFT, stop_at=STOP_AT):
            STATE["epoch_eval"][str(e)] = acc_of(tag, EVAL_QUICK)
            msg += f" | held-out check ({len(EVAL_QUICK)} questions, {TRAIN_SOFT} tokens): {STATE['epoch_eval'][str(e)]:.4f}"
        model.train()
    print(msg)
    STATE.update(epoch=e + 1, plan=None, pos=0, wrong_cur=[])
    save_latest()
    last_save = time.time()
save_latest()   # also (above all) when the session stopped for time
finished = STATE["epoch"] > LAST_EPOCH
model.eval()
free_gpu()
print(f"\nTraining {'finished' if finished else 'paused'} at {hours():.2f} h: epochs done {STATE['epochs_done']}, "
      f"{STATE['opt_steps']}/{TOTAL_STEPS} optimiser steps, {STATE['skipped']} skipped, {STATE['oom']} out-of-memory retries, "
      f"{STATE.get('easy_skipped', 0)} easy extra questions without a backward pass "
      f"({STATE.get('empty_steps', 0)} optimiser steps had nothing to apply)")
if STATE["epoch_eval"]:
    print("held-out check after each epoch:", {f"e{k}": round(v, 4) for k, v in STATE["epoch_eval"].items()})

# %% Model soup: exact average of the last N epochs' weight changes
def make_soup(dirs, out):
    """LoRA i changes a weight by s_i·B_i·A_i. Stacking the A's and the scaled B's side by side gives one LoRA of rank
    Σr_i whose change is Σ s_i·B_i·A_i / N: exactly the average. (Averaging A's and B's separately is not.)"""
    from safetensors.torch import load_file, save_file
    cfgs = [json.load(open(d / "adapter_config.json")) for d in dirs]
    sds = [load_file(d / "adapter_model.safetensors") for d in dirs]
    n, new = len(dirs), {}
    for key in sds[0]:
        if ".lora_A." in key:
            new[key] = torch.cat([sd[key].float() for sd in sds], 0)
        elif ".lora_B." in key:
            parts = []
            for sd, c in zip(sds, cfgs):
                r = sd[key].shape[1]
                s = c["lora_alpha"] / (math.sqrt(r) if c.get("use_rslora") else r)
                parts.append(sd[key].float() * s / n)
            new[key] = torch.cat(parts, 1)
        else:
            new[key] = torch.stack([sd[key].float() for sd in sds]).mean(0)
    r_new = sum(c["r"] for c in cfgs)
    cfg = dict(cfgs[0], r=r_new, lora_alpha=r_new, use_rslora=False, rank_pattern={}, alpha_pattern={})
    out.mkdir(parents=True, exist_ok=True)
    json.dump(cfg, open(out / "adapter_config.json", "w"), indent=1)
    save_file({k: v.to(torch.float16).contiguous() for k, v in new.items()}, out / "adapter_model.safetensors")
    return r_new


EP_DIRS = sorted((d for d in (OUTPUT / "epochs").glob("e*") if (d / "adapter_config.json").is_file()),
                 key=lambda d: int(d.name[1:]))
SOUP = None
if finished and EP_DIRS:
    pick = EP_DIRS[-max(1, SOUP_LAST):]
    if not (OUTPUT / "adapter" / "adapter_config.json").is_file():
        r_new = make_soup(pick, OUTPUT / "adapter")
        json.dump({"epochs": [d.name for d in pick], "rank": r_new}, open(OUTPUT / "adapter" / "soup.json", "w"))
        print(f"soup of {[d.name for d in pick]} → adapter/ (rank {r_new}); the tiled inference notebook loads it as is")
    SOUP = OUTPUT / "adapter"

# %% Final held-out scores (holdout mode), team-format files, comparison with earlier runs
SEC = {}


def write_npz(tag, key):
    ids = [i for i in EVAL if (i, tag) in STORE]
    L = np.stack([STORE[(i, tag)] for i in ids])
    P = np.exp(L - L.max(1, keepdims=True))
    P /= P.sum(1, keepdims=True)
    out = OUTPUT / f"{key}__train__bnsys__id__s0of1.npz"
    np.savez(out, ids=np.array(ids), probs=P[:, None].astype(np.float32), mass=np.full((len(ids), 1), np.nan),
             ntok=np.zeros(len(ids), np.int32), secs=np.zeros(len(ids), np.float32), nan=np.zeros((len(ids), 1), bool),
             meta=np.array(json.dumps({"key": key, "split": "train", "held_out": "fold0", "run": RUN_NAME})))
    return out


FINAL = {}
if finished and EVAL:
    free_gpu()
    for which in sorted(FINAL_EVAL, key=lambda w: w != "last"):   # "last" first: its adapter is replaced by the soup
        tag = f"{RUN_NAME}-{which}-full{FINAL_SOFT}"
        if which == "soup":
            if SOUP is None:
                continue
            if "soup" not in model.peft_config:
                try:
                    model.load_adapter(SOUP, adapter_name="soup", autocast_adapter_dtype=False)
                except TypeError:
                    model.load_adapter(SOUP, adapter_name="soup")
            model.set_adapter("soup")
            if "default" in model.peft_config:
                model.delete_adapter("default")
        elif "default" not in model.peft_config:
            continue
        free_gpu()
        if score(EVAL, tag, FINAL_SOFT, stop_at=DEADLINE - 10 * 60):
            key = f"gemma4-31b-{RUN_NAME}-{which}-full{FINAL_SOFT}"
            FINAL[which] = acc_of(tag, EVAL)
            print(f"{which}: {FINAL[which]:.4f} on {len(EVAL)} held-out questions → {write_npz(tag, key).name}")
        else:
            break
_out.close()


def mcnemar_p(a, b):
    n01, n10 = int((~a & b).sum()), int((a & ~b).sum())
    n = n01 + n10
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(n01, n10) + 1)) / 2 ** n)


table = []
if FINAL:
    best = max(FINAL, key=FINAL.get)
    mine_c = np.array([np.argmax(STORE[(i, f"{RUN_NAME}-{best}-full{FINAL_SOFT}")]) == GOLD[i] for i in EVAL])
    others = {}
    for f in rg("gemma4-31b-*__train__*.npz"):
        if re.fullmatch(rf"gemma4-31b-{re.escape(RUN_NAME)}-(last|soup)-full\d+", f.name.split("__")[0]):
            continue
        ids, P = _probs(f)
        d = dict(zip(ids, P))
        if all(i in d for i in EVAL):
            others[f.name.split("__")[0]] = np.array([d[i].argmax() == GOLD[i] for i in EVAL])
    for name, c in others.items():
        table.append(dict(run=name, acc=round(c.mean(), 4), this_run=round(mine_c.mean(), 4),
                          this_fixes=int((mine_c & ~c).sum()), this_breaks=int((~mine_c & c).sum()),
                          p=round(mcnemar_p(c, mine_c), 3)))
    if table:
        print(f"\nThis run ({RUN_NAME}, {best}) against the other held-out files found:")
        print(pd.DataFrame(table).to_string(index=False))
        print("this_fixes / this_breaks: held-out questions this run gets right and the other wrong, and the reverse. "
              "p < 0.05: the difference is unlikely to be luck.")
json.dump(dict(run=RUN_NAME, hours=round(hours(), 2), finished=finished, final=FINAL, epoch_check=STATE["epoch_eval"],
               steps=f"{STATE['opt_steps']}/{TOTAL_STEPS}", settings=STATE["settings"], init_from=STATE.get("init_from"),
               teacher=STATE["teacher"], optimiser=OPT_NAME, sec_per_question=sec, compare=table, log_tail=LOG[-5:]),
          open(OUTPUT / "finetune_report.json", "w"), indent=1, default=str)
print("\nNext:", "attach this output to a new session (same RUN_NAME) to continue training" if not finished else
      ("finish the held-out scoring: run again with this output attached" if EVAL and len(FINAL) < len(FINAL_EVAL) else
       "run ft31_tiled_pipeline with this output attached (it loads adapter/, the soup) for the test answers"))
