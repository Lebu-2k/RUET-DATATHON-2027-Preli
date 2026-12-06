# %% [markdown]
# # 2-hour test: Gemma 4 31B cascade + Qwen3.5-9B ensemble + image retrieval (RAG from train)
#
# **Question this notebook answers:** before spending 11 hours on a submission run, which combination is worth its
# time? Everything is measured on **held-out training questions with known answers** (no test labels are used):
#
# * `V100` – V1's 100 validation questions (the scout run tuned choices on these, so they are slightly optimistic);
# * `FRESH` – 200 more training questions nobody has tuned on: **the honest check**.
#
# | Step | What runs | Time (2×T4, measured or estimated) |
# |---|---|---|
# | 1 | image retrieval: SigLIP2 embeddings of every training image, nearest training images for each eval question | ~5 min |
# | 2 | Qwen3.5-9B, zero-shot letter scores (the Gemma download continues in the background) | ~15–25 min |
# | 3 | Gemma 4 31B at 560 image tokens on all 300 questions | ~25 min + load |
# | 4 | Gemma 4 31B full image + 4 tiles, least-confident questions first, until the time is used | rest |
# | 5 | Gemma at 280 tokens (Stage 2 setting), if time is left | ~12 min |
# | 6 | Report: accuracy per variant, cascade curve, ensemble weights chosen by 5-fold cross-validation, runtime plan for Stage 1 / Stage 2 | seconds |
#
# Output: `eval_scores.jsonl` (raw scores, reusable), `eval_report.json`, `eval_table.csv`.
# Attach this notebook's output to a later run to skip work already done.
# Internet must be ON (models are downloaded from Hugging Face) unless all three models are attached.

# %% Settings
TIME_BUDGET_H = 2.0             # wall clock for the whole notebook, from the first code cell
SAFETY_MIN = 6                  # minutes kept free at the end for the report
EVAL_EXTRA = 200                # FRESH held-out questions on top of V1's 100
MODEL_SOURCE = "hf"             # "hf": download (Internet ON) | "kaggle": models attached under /kaggle/input
HF_CACHE_DIR = "/tmp/hf"
GEMMA_ID, GEMMA_DIR = "unsloth/gemma-4-31B-it-unsloth-bnb-4bit", None
GEMMA_ADAPTER_DIR = None        # LoRA from gemma31b_qlora_train → scores the fine-tuned 31B instead
RUN_QWEN = True
QWEN_ID, QWEN_DIR = "Qwen/Qwen3.5-9B", None
QWEN_ADAPTER_DIR = None         # only an adapter trained WITHOUT the eval questions (bangla_vqa_lora SPLIT="eval300")
QWEN_SHIFTS = 1                 # option rotations for Qwen (each one costs a full pass)
QWEN_IMAGE_SIDE = 640           # same as bangla_vqa_lora, so the weights found here transfer
QWEN_BATCH = 4
QWEN_MAX_MIN = 30               # stop Qwen after this many minutes of scoring
RUN_RETRIEVAL = True
RETRIEVAL_ID, RETRIEVAL_DIR = "google/siglip2-base-patch16-224", None
RETRIEVAL_K = 5                 # nearest training images per question
TILE_SOFT = 280
BATCH_SIZE = 2
RUN_280 = True                  # Stage-2 setting (280 image tokens), scored last if time is left
MAX_MEMORY = {0: "12.5GiB", 1: "13.5GiB"}
CPU_OFFLOAD_GIB = 24

# %% Environment
import gc
import importlib.util
import json
import math
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

RUN_START = time.time()
DEADLINE = RUN_START + TIME_BUDGET_H * 3600
STOP_AT = DEADLINE - SAFETY_MIN * 60
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
if MODEL_SOURCE == "hf":
    os.environ["HF_HOME"] = HF_CACHE_DIR
    for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
        os.environ.pop(k, None)
    subprocess.run([sys.executable, "-m", "pip", "install", "-qU", "transformers>=5.17.0", "accelerate",
                    "bitsandbytes", "peft", "hf_transfer"], check=False)
    if importlib.util.find_spec("hf_transfer"):
        os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
else:
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1")

import numpy as np
import pandas as pd
import torch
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
LETTERS = ["A", "B", "C", "D", "E"]
minutes = lambda: (time.time() - RUN_START) / 60
left_min = lambda: (STOP_AT - time.time()) / 60
print(f"GPUs: {N_GPU} | budget {TIME_BUDGET_H} h")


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


def eval_split(train_data, n_extra):
    """V1's 100 validation ids (seed 42, row 0 excluded) + n_extra FRESH ids (seed 2027) from the rest."""
    rng = np.random.default_rng(42)
    v100 = [train_data[i]["id"] for i in rng.choice([i for i in range(len(train_data)) if i != 0],
                                                    size=min(100, len(train_data) - 1), replace=False)]
    rest = sorted(set(r["id"] for r in train_data) - set(v100))
    fresh = [str(x) for x in np.random.default_rng(2027).choice(rest, size=min(n_extra, len(rest)), replace=False)]
    return v100, fresh


V100, FRESH = eval_split(train_data, EVAL_EXTRA)
EVAL = V100 + FRESH
MEMORY = [r for r in train_data if r["id"] not in set(EVAL)]   # retrieval may only look at these
GOLD = {i: LETTERS.index(ROW[i]["answer"]) for i in EVAL}
print(f"{len(train_data)} train questions → eval {len(EVAL)} ({len(V100)} V100 + {len(FRESH)} fresh), "
      f"retrieval memory {len(MEMORY)}")

LETTER_PREFIX = re.compile(r"^[A-Ea-e][\)\.\:\-]\s*")
clean_options = lambda row: [LETTER_PREFIX.sub("", str(o).strip()) for o in row["options_bn"]]
norm_text = lambda s: re.sub(r"[\s‌‍।?,.!'\"‘’“”:;()\-]+", " ", str(s)).strip().lower()


def load_image(row, max_side=2048):
    """RGB with EXIF rotation applied; transparent/palette images composited on white."""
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
    if min(out.size) < 32:
        out = out.resize((max(32, out.width), max(32, out.height)))
    return out


# ---- score store (resumable: attach an earlier run's output) ----
STORE, SEC, LOAD_SEC = {}, {}, {}
STORE_FILE = OUTPUT / "eval_scores.jsonl"
for f in sorted(set(INPUT.rglob("eval_scores*.jsonl")) | ({STORE_FILE} if STORE_FILE.exists() else set())):
    for line in open(f, encoding="utf-8"):
        try:
            r = json.loads(line)
            STORE[(r["id"], r["tag"])] = np.array(r["L"], dtype=float)
        except (ValueError, KeyError):
            pass
for f in INPUT.rglob("eval_report.json"):  # speeds measured by an earlier run (used for the runtime plan)
    try:
        rep = json.load(open(f))
        SEC.update({k: v for k, v in rep["seconds_per_question"].items() if v})
        LOAD_SEC.update(rep.get("load_seconds", {}))
    except (ValueError, KeyError):
        pass
print(f"Resumed {len(STORE)} stored scores")
_out = open(STORE_FILE, "a", encoding="utf-8")


def put(rid, tag, L):
    STORE[(rid, tag)] = np.asarray(L, dtype=float)
    _out.write(json.dumps({"id": rid, "tag": tag, "L": [round(float(x), 4) for x in L]}) + "\n")
    _out.flush()


# %% Model files: downloads run in a background thread so they overlap with scoring
HF_TOKEN = None
try:
    from kaggle_secrets import UserSecretsClient
    HF_TOKEN = UserSecretsClient().get_secret("HF_TOKEN")
except Exception:
    pass
PATHS, READY, QWEN_FREED = {}, {}, threading.Event()


def hf_fetch(repo):
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(repo, token=HF_TOKEN, cache_dir=str(Path(HF_CACHE_DIR) / "hub"),
                                  allow_patterns=["*.json", "*.safetensors", "*.jinja", "*.model", "*.txt"]))


def find_local(marker):
    for c in sorted(INPUT.rglob("config.json")):
        if marker in c.read_text(errors="ignore").replace(" ", ""):
            return c.parent
    raise RuntimeError(f"No attached model with {marker} in its config.json")


JOBS = [("retrieval", RETRIEVAL_ID, RETRIEVAL_DIR, '"siglip')] if RUN_RETRIEVAL else []
JOBS += [("qwen", QWEN_ID, QWEN_DIR, '"qwen3_5"')] if RUN_QWEN else []
JOBS += [("gemma", GEMMA_ID, GEMMA_DIR, '"gemma4"')]
Path(HF_CACHE_DIR).mkdir(parents=True, exist_ok=True)
FREE_GIB = shutil.disk_usage(HF_CACHE_DIR).free / 2**30
SEQUENTIAL = MODEL_SOURCE == "hf" and RUN_QWEN and not QWEN_DIR and FREE_GIB < 45
print(f"Free disk {FREE_GIB:.0f} GiB → " + ("Gemma downloads after Qwen is deleted (low disk)" if SEQUENTIAL
                                            else "all downloads start now"))


def _downloader():
    for key, repo, local, marker in JOBS:
        try:
            if key == "gemma" and SEQUENTIAL:
                QWEN_FREED.wait()
            t0 = time.time()
            PATHS[key] = Path(local) if local else hf_fetch(repo) if MODEL_SOURCE == "hf" else find_local(marker)
            print(f"  [download] {key} ready after {time.time() - t0:.0f}s ({minutes():.1f} min into the run)")
        except Exception as e:  # reported when the model is needed
            PATHS[key] = e
        finally:
            READY[key].set()


for key, *_ in JOBS:
    READY[key] = threading.Event()
threading.Thread(target=_downloader, daemon=True).start()


def model_path(key):
    READY[key].wait()
    if isinstance(PATHS[key], Exception):
        raise PATHS[key]
    return PATHS[key]


# %% Step 1 — image retrieval (RAG from the training set): which training images look most like this one?
# For every eval question we take its RETRIEVAL_K most similar training images (cosine similarity of SigLIP2
# embeddings). If a neighbour's *correct answer text* is one of this question's options, that option gets the
# neighbour's similarity as a vote. A CPU check on the real data already showed that matching by *question text*
# does not work (same-question neighbours share the answer only 49% of the time: the questions are generic, the
# images differ), so this tests the image-based version.
if RUN_RETRIEVAL and not all((i, "retrieval") in STORE for i in EVAL):
    try:
        t0 = time.time()
        from transformers import AutoImageProcessor, AutoModel
        rpath = model_path("retrieval")
        rproc = AutoImageProcessor.from_pretrained(rpath)
        rmodel = AutoModel.from_pretrained(rpath, dtype=DTYPE).to("cuda:0" if HAS_CUDA else "cpu").eval()
        rdev = next(rmodel.parameters()).device

        @torch.inference_mode()
        def embed(rows, bs=32):
            out = []
            with ThreadPoolExecutor(8) as pool:
                for k in tqdm(range(0, len(rows), bs), desc="embedding", leave=False):
                    ims = list(pool.map(lambda r: load_image(r, 512), rows[k:k + bs]))
                    px = rproc(images=ims, return_tensors="pt")["pixel_values"].to(rdev, DTYPE)
                    f = rmodel.get_image_features(pixel_values=px)
                    f = f if torch.is_tensor(f) else f.pooler_output
                    out.append(torch.nn.functional.normalize(f.float(), dim=-1).cpu())
            return torch.cat(out).numpy()

        E_mem = embed(MEMORY)
        E_eval = embed([ROW[i] for i in EVAL])
        sims = E_eval @ E_mem.T
        for n, rid in enumerate(EVAL):
            opts = [norm_text(o) for o in clean_options(ROW[rid])]
            votes = np.zeros(5)
            for j in np.argsort(-sims[n])[:RETRIEVAL_K]:
                nb = MEMORY[j]
                ans = norm_text(clean_options(nb)[LETTERS.index(nb["answer"])])
                if ans in opts:
                    votes[opts.index(ans)] += sims[n, j]
            put(rid, "retrieval", votes)
        SEC["retrieval"] = (time.time() - t0) / (len(MEMORY) + len(EVAL))
        del rmodel
        free_gpu()
        print(f"Retrieval done in {time.time() - t0:.0f}s")
    except Exception as e:
        print(f"Retrieval skipped: {type(e).__name__}: {e}")

# %% Step 2 — Qwen3.5-9B zero-shot (same prompt as bangla_vqa_lora, so its test probabilities can be combined later)
QWEN_INSTRUCTION = ("ছবি দেখে প্রশ্নটির সঠিক উত্তর বেছে নিন। "
                    "শুধু উত্তরটির ইংরেজি অক্ষর (A, B, C, D বা E) লিখুন।")
QTAG = "qwen_ft" if QWEN_ADAPTER_DIR else "qwen"


def load_qwen(path, four_bit):
    kw = dict(attn_implementation="sdpa")
    if four_bit:
        from transformers import BitsAndBytesConfig
        kw.update(dtype=torch.float32, quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float32))
    else:
        kw.update(dtype=DTYPE)
    if HAS_CUDA:
        kw["device_map"] = "balanced" if N_GPU > 1 else {"": 0}
    m = AutoModelForImageTextToText.from_pretrained(path, **kw).eval()
    if QWEN_ADAPTER_DIR:
        from peft import PeftModel
        m = PeftModel.from_pretrained(m, QWEN_ADAPTER_DIR).eval()
    return m


if RUN_QWEN and not all((i, QTAG) in STORE for i in EVAL):
    try:
        t0 = time.time()
        qpath = model_path("qwen")
        qproc = AutoProcessor.from_pretrained(qpath)
        qproc.tokenizer.padding_side = "left"
        qids = [qproc.tokenizer.encode(c, add_special_tokens=False) for c in LETTERS]
        assert all(len(t) == 1 for t in qids), qids
        qids = [t[0] for t in qids]
        qmodel = load_qwen(qpath, four_bit=False)
        q_dtype = DTYPE
        LOAD_SEC["qwen"] = time.time() - t0
        print(f"Qwen loaded in {LOAD_SEC['qwen']:.0f}s")

        def qwen_prompt(row, perm):
            opts = clean_options(row)
            text = f"{QWEN_INSTRUCTION}\n{row['question_bn']}\n" + "\n".join(
                f"{LETTERS[j]}. {opts[i]}" for j, i in enumerate(perm))
            msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text}]}]
            return qproc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)

        @torch.inference_mode()
        def qwen_letters(rows, perm):
            enc = qproc(text=[qwen_prompt(r, perm) for r in rows],
                        images=[load_image(r, QWEN_IMAGE_SIDE) for r in rows], padding=True, return_tensors="pt")
            dev = qmodel.get_input_embeddings().weight.device
            enc = {k: (v.to(dev).to(q_dtype) if k.startswith("pixel_values") else v.to(dev)) if torch.is_tensor(v)
                   else v for k, v in enc.items()}
            lg = qmodel(**enc, logits_to_keep=1, use_cache=False).logits[:, -1].float()
            return torch.log_softmax(lg[:, qids], -1).cpu().numpy()

        todo = [ROW[i] for i in EVAL if (i, QTAG) not in STORE]
        perms = [[(k + j) % 5 for j in range(5)] for k in range(QWEN_SHIFTS)]
        probe = qwen_letters(todo[:1], perms[0])
        if not np.isfinite(probe).all():  # fp16 overflow → reload in 4-bit with fp32 compute
            print("Qwen fp16 gave non-finite scores → reloading 4-bit with fp32 compute")
            del qmodel
            free_gpu()
            qmodel, q_dtype = load_qwen(qpath, four_bit=True), torch.float32
        q_stop = min(STOP_AT - 40 * 60, time.time() + QWEN_MAX_MIN * 60)  # keep ≥40 min for the 31B
        secs = []
        for k in tqdm(range(0, len(todo), QWEN_BATCH), desc="Qwen"):
            if time.time() > q_stop:
                print(f"  Qwen time cap reached after {k} questions")
                break
            rows = todo[k:k + QWEN_BATCH]
            t1 = time.time()
            acc = np.zeros((len(rows), 5))
            for perm in perms:
                acc[:, perm] += qwen_letters(rows, perm)   # slot j shows original option perm[j]
            for r, lp in zip(rows, acc / len(perms)):
                put(r["id"], QTAG, lp)
            if k:  # first batch includes warm-up
                secs.append((time.time() - t1) / len(rows))
        SEC[QTAG] = float(np.mean(secs)) if secs else None
        print(f"Qwen: {SEC[QTAG] and round(SEC[QTAG], 2)} s/question ({QWEN_SHIFTS} view(s)), "
              f"accuracy {np.mean([np.argmax(STORE[(i, QTAG)]) == GOLD[i] for i in EVAL if (i, QTAG) in STORE]):.3f}")
        del qmodel
    except Exception as e:
        print(f"Qwen skipped: {type(e).__name__}: {e}")
    free_gpu()
QWEN_FREED.set()
if SEQUENTIAL and "qwen" in PATHS and isinstance(PATHS["qwen"], Path) and not QWEN_DIR:
    shutil.rmtree(Path(HF_CACHE_DIR) / "hub" / f"models--{QWEN_ID.replace('/', '--')}", ignore_errors=True)


# %% Step 3 — Gemma 4 31B (4-bit) + V1's T4 fixes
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


t0 = time.time()
gpath = model_path("gemma")
print(f"Gemma files ready at {minutes():.1f} min")
t0 = time.time()
processor = AutoProcessor.from_pretrained(gpath, local_files_only=True)
processor.tokenizer.padding_side = "left"
tok = processor.tokenizer
kw = dict(dtype=DTYPE, attn_implementation="sdpa", local_files_only=True)
if HAS_CUDA:
    kw.update(device_map="auto", max_memory={**{k: v for k, v in MAX_MEMORY.items() if k < N_GPU},
                                             "cpu": f"{CPU_OFFLOAD_GIB}GiB"})
model = AutoModelForImageTextToText.from_pretrained(gpath, **kw).eval()
fix_for_t4(model)
if GEMMA_ADAPTER_DIR:
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, GEMMA_ADAPTER_DIR).eval()
    print("Fine-tuned adapter loaded from", GEMMA_ADAPTER_DIR)
DEVICE = model.get_input_embeddings().weight.device
LETTER_IDS = [tok.encode(c, add_special_tokens=False) for c in LETTERS]
assert all(len(t) == 1 for t in LETTER_IDS) and len({t[0] for t in LETTER_IDS}) == 5, LETTER_IDS
LETTER_IDS = [t[0] for t in LETTER_IDS]
LOAD_SEC["gemma"] = time.time() - t0
print(f"Gemma loaded in {LOAD_SEC['gemma']:.0f}s ({minutes():.1f} min into the run)")

SYSTEM = ("আপনি বাংলাদেশের সংস্কৃতি, সংবাদচিত্র, দৈনন্দিন জীবন, ইতিহাস এবং ছবি বিশ্লেষণে দক্ষ একজন সহায়ক। "
          "ছবিটি মনোযোগ দিয়ে দেখুন, ছবিতে কোনো বাংলা বা ইংরেজি লেখা বা সাইনবোর্ড থাকলে তা পড়ুন এবং "
          "পাঁচটি বিকল্পের (A, B, C, D, E) মধ্য থেকে শুধুমাত্র সঠিক উত্তরটির ইংরেজি অক্ষরটি (A, B, C, D বা E) নির্বাচন করুন।")
TILE_LABELS = ["পূর্ণ ছবি:", "উপরের বাঁ অংশ:", "উপরের ডান অংশ:", "নিচের বাঁ অংশ:", "নিচের ডান অংশ:"]
TILE_BOXES = [(0, 0, .55, .55), (.45, 0, 1, .55), (0, .45, .55, 1), (.45, .45, 1, 1)]
GP = "ft_" if GEMMA_ADAPTER_DIR else ""   # tag prefix: fine-tuned scores never mix with base scores
T560, TTILE, T280 = f"{GP}full560", f"{GP}tiles{TILE_SOFT}", f"{GP}full280"


def user_text(row):
    block = "\n".join(f"{l}) {o}" for l, o in zip(LETTERS, clean_options(row)))
    return (f"প্রশ্ন: {row['question_bn'].strip()}\n\nবিকল্পসমূহ:\n{block}\n\n"
            "শুধুমাত্র সঠিক বিকল্পের ইংরেজি অক্ষরটি (A, B, C, D, বা E) লিখুন:")


def build(row, view):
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
    content.append({"type": "text", "text": user_text(row)})
    msgs = [{"role": "system", "content": [{"type": "text", "text": SYSTEM}]}, {"role": "user", "content": content}]
    prompt = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    if prompt.endswith("<|turn>model\n"):
        prompt += "<|channel>thought\n<channel|>"
    elif prompt.endswith("<|channel>thought\n"):
        prompt += "<channel|>"
    return prompt, images


@torch.inference_mode()
def forward(rows, tag):
    m = re.fullmatch(r"(?:ft_)?(full|tiles)(\d+)", tag)
    view, soft = m.group(1), int(m.group(2))
    built = [build(r, view) for r in rows]
    enc = processor(text=[b[0] for b in built], images=[b[1] for b in built], padding=True, return_tensors="pt",
                    images_kwargs={"max_soft_tokens": soft})
    enc = {k: (v.to(DEVICE).to(DTYPE) if k.startswith("pixel_values") else v.to(DEVICE)) if torch.is_tensor(v) else v
           for k, v in enc.items()}
    logits = model(**enc, logits_to_keep=1, use_cache=False).logits[:, -1].float()
    return logits[:, LETTER_IDS].cpu().numpy()


def lsm(x):
    x = np.asarray(x, float)
    x = x - x.max(-1, keepdims=True)
    return x - np.log(np.exp(x).sum(-1, keepdims=True))


def margin(L):
    s = np.sort(lsm(L))
    return s[-1] - s[-2]


def run_pass(ids, tag, bs, reserve_min=0.0):
    """Scores ids in order until the time (minus reserve) runs out; records seconds/question (warm-up excluded)."""
    todo = [ROW[i] for i in ids if (i, tag) not in STORE]
    secs, first = [], True
    for k in tqdm(range(0, len(todo), bs), desc=tag):
        if left_min() < reserve_min + (np.mean(secs) * bs * 1.5 / 60 if secs else 0.5):
            print(f"  {tag}: stopped for time after {k} of {len(todo)}")
            break
        rows = todo[k:k + bs]
        t1 = time.time()
        try:
            out = forward(rows, tag)
        except torch.cuda.OutOfMemoryError:
            free_gpu()
            out = []
            for r in rows:
                try:
                    out.append(forward([r], tag)[0])
                except torch.cuda.OutOfMemoryError:
                    print(f"  OOM on {r['id']} ({tag}): skipped")
                    free_gpu()
                    out.append(None)
        for r, L in zip(rows, out):
            if L is not None:
                put(r["id"], tag, L)
        if not first:
            secs.append((time.time() - t1) / len(rows))
        first = False
    if secs:
        SEC[tag] = float(np.mean(secs))
    done = [i for i in ids if (i, tag) in STORE]
    if done:
        print(f"{tag}: {len(done)} scored, {SEC.get(tag, float('nan')):.2f} s/question, accuracy "
              f"{np.mean([np.argmax(STORE[(i, tag)]) == GOLD[i] for i in done]):.3f}")


# %% Step 3–5 — 560 on everything, then tiles (least confident first), then 280 if time is left
run_pass(EVAL, T560, BATCH_SIZE)
order = sorted([i for i in EVAL if (i, T560) in STORE], key=lambda i: margin(STORE[(i, T560)]))
run_pass(order, TTILE, 1, reserve_min=(len(EVAL) * 2.6 / 60 + 2) if RUN_280 else 0)
if RUN_280:
    run_pass(EVAL, T280, BATCH_SIZE)
_out.close()
print(f"Scoring finished at {minutes():.1f} min")

# %% Step 6 — report
ids = [i for i in EVAL if (i, T560) in STORE]
y = np.array([GOLD[i] for i in ids])
is_v100 = np.array([i in set(V100) for i in ids])
N = len(ids)
get = lambda tag: np.array([lsm(STORE[(i, tag)]) if (i, tag) in STORE else np.full(5, np.nan) for i in ids])
G560, GT, G280 = get(T560), get(TTILE), get(T280)
Q = get(QTAG) if RUN_QWEN else np.full((N, 5), np.nan)
R = np.array([STORE.get((i, "retrieval"), np.full(5, np.nan)) for i in ids])
has = lambda M: ~np.isnan(M).any(1)


def cascade(base, frac):
    """base answers, but the `frac` least-confident (by base margin) use tiles; None if tiles are missing."""
    if not has(base).all():
        return None
    n = int(round(frac * N))
    up = np.argsort([margin(b) for b in base])[:n]
    if n and not has(GT[up]).all():
        return None
    out = base.copy()
    out[up] = GT[up]
    return out


def cv_add(base, extra, grid=np.round(np.arange(0, 2.01, 0.1), 2), folds=5):
    """base + w·extra with w picked on 4/5 of the rows and judged on the other 1/5 (honest estimate)."""
    ok = has(base) & has(extra)
    if ok.sum() < 30:
        return None, None, None
    b, e, t = base[ok], np.nan_to_num(extra[ok]), y[ok]
    acc_w = lambda w, m: ((b[m] + w * e[m]).argmax(1) == t[m]).mean()
    fold = np.random.default_rng(0).permutation(ok.sum()) % folds
    pred = np.zeros(ok.sum(), bool)
    chosen = []
    for f in range(folds):
        tr, te = fold != f, fold == f
        w = max(grid, key=lambda w: (acc_w(w, tr), -w))
        chosen.append(float(w))
        pred[te] = (b[te] + w * e[te]).argmax(1) == t[te]
    w_all = max(grid, key=lambda w: (acc_w(w, np.ones(ok.sum(), bool)), -w))
    return float(pred.mean()), float(w_all), chosen


def mcnemar_p(a, b):
    """Exact two-sided McNemar test on paired correctness vectors."""
    n01, n10 = int((~a & b).sum()), int((a & ~b).sum())
    n = n01 + n10
    if n == 0:
        return 1.0
    k = min(n01, n10)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def boot_ci(c, reps=2000):
    rng = np.random.default_rng(1)
    s = [c[rng.integers(0, len(c), len(c))].mean() for _ in range(reps)]
    return np.percentile(s, [2.5, 97.5])


base_c = G560.argmax(1) == y
rows_out = []


def report(name, lp, note=""):
    if lp is None:
        return
    ok = has(lp)
    c = lp[ok].argmax(1) == y[ok]
    if len(c) == 0:
        return
    lo, hi = boot_ci(c)
    bc = base_c[ok]
    rows_out.append(dict(variant=name, n=int(ok.sum()), acc=round(c.mean(), 3), ci95=f"{lo:.2f}–{hi:.2f}",
                         acc_V100=round(c[is_v100[ok]].mean(), 3) if is_v100[ok].any() else None,
                         acc_FRESH=round(c[~is_v100[ok]].mean(), 3) if (~is_v100[ok]).any() else None,
                         wins=int((c & ~bc).sum()), losses=int((~c & bc).sum()),
                         p_vs_560=round(mcnemar_p(bc, c), 3), note=note))


report("Gemma 560 (baseline)", G560)
report("Gemma tiles (rows scored)", GT, "only the rows that got tiles")
report("Gemma 280", G280)
report("Qwen3.5-9B alone", Q)
for f in (0.1, 0.2, 0.3, 0.5, 1.0):
    report(f"cascade 560 → tiles on {f:.0%}", cascade(G560, f))
for f in (0.1, 0.2):
    report(f"cascade 280 → tiles on {f:.0%} (Stage 2)", cascade(G280, f))

ENS = {}
cands = [("560", G560)] + [(f"cascade{int(f * 100)}", cascade(G560, f)) for f in (0.3, 0.5, 1.0)] + \
        [("280", G280), ("280→tiles20", cascade(G280, 0.2))]
for bname, base in cands:
    if base is None:
        continue
    for ename, extra in (("Qwen", Q), ("retrieval", R)):
        acc, w, ws = cv_add(base, extra)
        if acc is not None:
            ENS[(bname, ename)] = dict(cv_acc=round(acc, 3), weight=w, fold_weights=ws)
            if w == 0:
                continue  # cross-validation found no useful weight: nothing to add
            lp = base + w * np.nan_to_num(extra)
            lp[~has(extra)] = base[~has(extra)]
            report(f"{bname} + {w}×{ename}", lp, f"5-fold CV accuracy {acc:.3f} (weight chosen on other folds)")
    if has(Q).any() and has(R).any():
        _, wq, _ = cv_add(base, Q)
        acc, wr, _ = cv_add(base + wq * np.nan_to_num(Q), R)
        if acc is not None and wq > 0 and wr > 0:
            report(f"{bname} + {wq}×Qwen + {wr}×retrieval", base + wq * np.nan_to_num(Q) + wr * np.nan_to_num(R),
                   f"CV accuracy {acc:.3f}")

table = pd.DataFrame(rows_out)
table.to_csv(OUTPUT / "eval_table.csv", index=False)
pd.set_option("display.width", 220, "display.max_colwidth", 60)
print(table.to_string(index=False))

print("\nEnsemble weights chosen by cross-validation (weight 0 = the extra model does not help):")
for (a, b), v in ENS.items():
    print(f"  {a:12s} + {b:9s} weight {v['weight']:.1f} | CV accuracy {v['cv_acc']:.3f} | per-fold weights {v['fold_weights']}")
hit = R.sum(1) > 0 if has(R).any() else np.zeros(N, bool)
if hit.any():
    print(f"\nRetrieval: a neighbour's answer appears among the options for {hit.mean():.0%} of questions; "
          f"on those, the retrieval vote alone is right {(R[hit].argmax(1) == y[hit]).mean():.0%} of the time "
          f"(Gemma 560 on the same rows: {base_c[hit].mean():.0%}).")

# ---- errors by question type ----
QTYPES = [("ocr", r"লেখা|লিখা|শিরোনাম|ব্যানার|সাইনবোর্ড|প্ল্যাকার্ড|পোস্টার|অক্ষর|বর্ণ|স্লোগান|সনটি|তারিখ"),
          ("counting", r"কতজন|কয়জন|কয়টি|কতটি|কতগুলো|কয়টা|কতটা|সংখ্যা"), ("color", r"রং|রঙ"),
          ("spatial", r"বাঁ|ডান|পেছনে|সামনে|উপরে|নিচে|পাশে|মাঝে|মধ্যে কোনটি"),
          ("identity", r"প্রজাতি|জাতের|কী পাখি|কোন পাখি|কোন ফুল|কোন মাছ|কোন ফল|কোন প্রাণী|কী ফল|কী ফুল|কোন গাছ"),
          ("location", r"কোথায়|কোন জেলা|কোন স্থান|কোন শহর|কোন দেশ|অবস্থিত|এলাকা|কোন নদী"),
          ("event", r"উৎসব|দিবস|আন্দোলন|অনুষ্ঠান|পূজা|ঈদ|মেলা|উপলক্ষ"),
          ("knowledge", r"স্থপতি|প্রতিষ্ঠা|রচিত|রচনা|সালে|ইতিহাস|জাতীয়|বিখ্যাত|পরিচিত"),
          ("person", r"\bকে\b|কার |কাকে|ব্যক্তি|লোকটি|নারীটি|শিশুটি|মহিলা|পুরুষ"),
          ("action", r"কী করছে|কি করছে|করছেন|করছে|করতে দেখা")]
qtype = lambda q: next((n for n, p in QTYPES if re.search(p, q)), "other")
best = cascade(G560, 1.0) if cascade(G560, 1.0) is not None else G560
E = pd.DataFrame({"qtype": [qtype(ROW[i]["question_bn"]) for i in ids], "wrong_560": ~base_c,
                  "wrong_best": best.argmax(1) != y})
print("\nErrors by question type:\n", E.groupby("qtype").agg(n=("wrong_560", "size"), wrong_560=("wrong_560", "sum"),
                                                              wrong_tiles=("wrong_best", "sum")).to_string())

# ---- runtime plan: what fits in Stage 1 and Stage 2, and the accuracy it reached here ----
s560 = SEC.get(T560, 4.3)
s280 = SEC.get(T280, s560 * 0.58)
stile = SEC.get(TTILE, 8.9)
sq = SEC.get(QTAG) or 0.0
load_h = (LOAD_SEC.get("gemma", 600) + 300) / 3600


def plan(n, budget_h, with_qwen):
    avail = (budget_h - load_h - 0.25) * 3600 - (n * sq + LOAD_SEC.get("qwen", 180) if with_qwen else 0)
    base_name, sb = ("560", s560) if n * s560 <= 0.7 * avail else ("280", s280)
    frac = float(np.clip((avail - n * sb) / (n * stile), 0, 1)) if avail > n * sb else 0.0
    base = G560 if base_name == "560" else G280
    f_eval = math.floor(frac * 10) / 10
    lp = cascade(base, f_eval)
    acc = None
    if lp is not None:
        acc = (lp.argmax(1) == y).mean()
        if with_qwen and has(Q).all():
            acc, _, _ = cv_add(lp, Q)
    hours = load_h + 0.25 + (n * sq / 3600 if with_qwen else 0) + n * sb / 3600 + frac * n * stile / 3600
    return dict(base=base_name, tiles_fraction=round(frac, 2), hours_needed=round(hours, 1),
                fits=bool(hours <= budget_h), eval_accuracy=None if acc is None else round(float(acc), 3))


PLANS = {f"{stage}{' + Qwen' if q else ''}": plan(n, h, q) for stage, n, h in
         (("Stage 1 (3,947 q, 11 h)", 3947, 11.0), ("Stage 2 (10,000 q, 11.5 h)", 10000, 11.5))
         for q in ((False, True) if sq else (False,))}
print("\nSeconds per question:", {k: round(v, 2) for k, v in SEC.items() if v})
print("Runtime plans (tiles fraction = share of questions that get the zoomed view):")
for k, v in PLANS.items():
    print(f"  {k:36s} {v}")
json.dump(dict(minutes=round(minutes(), 1), n_eval=N, seconds_per_question=SEC, load_seconds=LOAD_SEC,
               ensembles={f"{a}+{b}": v for (a, b), v in ENS.items()}, plans=PLANS, table=rows_out),
          open(OUTPUT / "eval_report.json", "w"), indent=1, default=str)
print(f"\nDone in {minutes():.1f} min. How to read this: trust the FRESH column and the CV accuracies most; a difference"
      " of 1–2 points on 300 questions (≈ 3–6 questions) is within noise unless p_vs_560 < 0.05.")
