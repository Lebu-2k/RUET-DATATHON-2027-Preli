# %% [markdown]
# # Gemma 4 31B — time-aware confidence cascade (submission notebook)
#
# **What the scout run measured** (V1's 100 validation questions, real 31B on 2×T4):
#
# | Variant | Acc | Wins / losses vs V1 | s / question |
# |---|---|---|---|
# | V1 baseline (560 image tokens) | 0.86 | — | 4.2 |
# | 1120 image tokens | 0.91 | 7 / 2 | 8.7 |
# | **full image + 4 zoomed tiles** | **0.92** | **7 / 1** | 8.8 |
# | 5 option orders (560) | 0.89 | 4 / 1 | 12.6 |
# | 280 image tokens | 0.82 | 3 / 7 | 2.4 |
# | prompts, prefill, no-image correction, letter debiasing, 1-shot | ≈ 0.86–0.91 | no gain over the above | — |
#
# The gain comes from **more image detail** (mostly text-in-image questions). Mistakes concentrate in
# low-confidence answers: re-running only the 30% least-confident questions with tiles matched full tiles
# (0.92) on those 100 questions.
#
# **How this notebook works**
# 1. *Speed probe* (~3 min): a few known validation questions at both settings → real seconds/question and a
#    sanity check of accuracy.
# 2. *Base pass*: every test question at the largest image budget (560 → 280 → 140) whose projected time fits in
#    `BASE_SHARE` of the budget. The pace is re-checked every 50 questions and lowered if needed, so every question
#    always gets an answer.
# 3. *Upgrade pass*: questions sorted by confidence margin (lowest first) are re-scored with full image + tiles until
#    the time budget is nearly used; then it stops.
# 4. `submission.csv` is rewritten every few hundred questions, so a valid file exists even if the session dies.
#    Scores are saved in `test_scores.jsonl`; attaching this notebook's output to a new session resumes the run.
#
# Expected (estimates from measured speeds): Stage 1, 3,947 questions in 11 h → base 560 (~4.7 h) + tiles on about
# 60–65% of questions. Stage 2, 10,000 questions → base 280 (~6.8 h) + tiles on about 13% (lowest confidence).

# %% Settings
MODEL_SOURCE = "hf"             # "hf": download at start (Internet ON) | "kaggle": attached model (Internet OFF)
HF_MODEL_ID = "unsloth/gemma-4-31B-it-unsloth-bnb-4bit"
HF_CACHE_DIR = "/tmp/hf"
MODEL_DIR = None                # "kaggle": None = search /kaggle/input for a gemma4 config.json
ADAPTER_DIR = None              # fine-tuned adapter folder (gemma31b_dora_train → adapter/); use it only if it beat
                                #   the base model on the held-out questions
ENSEMBLE = {}                   # e.g. {"probs_qwen35_4b_lora.csv": 0.4}: file name (searched under /kaggle/input) →
                                #   weight from test2h_cascade_qwen's report; final = Gemma log-prob + w·log(prob)
TIME_BUDGET_H = 11.0            # wall clock for the whole notebook, from the first code cell (Kaggle limit: 12 h)
SAFETY_MIN = 15                 # stop upgrading this many minutes before the budget ends
BASE_SHARE = 0.70               # the base pass may plan to use at most this share of the remaining time
BASE_TIERS = [560, 280, 140]    # image tokens for the base pass, best first (140 never measured: last resort)
REL_SPEED = {560: 1.0, 280: 0.58, 140: 0.45}   # seconds relative to 560 (280 measured: 2.44 vs 4.20 s)
UPGRADE = "tiles"               # "tiles" (full + 4 crops at TILE_SOFT) | "full1120" | "none"
TILE_SOFT = 280
COMBINE = "replace"             # upgraded questions: "replace" base answer | "average" log-probs
BATCH_SIZE = 2                  # base pass batch size (measured setting); tiles always run one at a time
PROBE_ROWS = 10                 # validation questions for the speed/sanity probe (0 = skip)
WRITE_EVERY = 200
LIMIT_TEST = None               # e.g. 40 for a dry run
MAX_MEMORY = {0: "12.5GiB", 1: "13.5GiB"}
CPU_OFFLOAD_GIB = 24

# %% Environment
import gc
import importlib
import importlib.util
import json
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
elapsed = lambda: (time.time() - RUN_START) / 3600
print(f"GPUs: {N_GPU} | budget {TIME_BUDGET_H} h")

# %% Data
def load_jsonl(path):
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


roots = [p.parent for p in INPUT.rglob("sample_submission.csv")
         if (p.parent / "train.jsonl").is_file() and (p.parent / "test.jsonl").is_file()]
if len(roots) != 1:
    raise RuntimeError(f"Expected one competition data folder under {INPUT}, found {roots}")
DATA = roots[0]
train_data = load_jsonl(DATA / "train.jsonl")
test_data = load_jsonl(DATA / "test.jsonl")
sub_tmpl = pd.read_csv(DATA / "sample_submission.csv")
ID_COL, ANS_COL = sub_tmpl.columns[0], sub_tmpl.columns[1]
assert set(sub_tmpl[ID_COL]) == {r["id"] for r in test_data}
TEST = test_data[:LIMIT_TEST] if LIMIT_TEST else test_data
ROW = {r["id"]: r for r in train_data + test_data}
print(f"{len(train_data)} train / {len(test_data)} test questions (scoring {len(TEST)})")

LETTER_PREFIX = re.compile(r"^[A-Ea-e][\)\.\:\-]\s*")
clean_options = lambda row: [LETTER_PREFIX.sub("", str(o).strip()) for o in row["options_bn"]]


def load_image(row, max_side=2048):
    """RGB with EXIF rotation applied; transparent/palette images composited on white (not black)."""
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


# V1's validation split (seed 42, row 0 excluded): the probe uses its first rows, whose V1 results are known
_rng = np.random.default_rng(42)
V100 = [train_data[i]["id"] for i in _rng.choice([i for i in range(len(train_data)) if i != 0],
                                                  size=min(100, len(train_data) - 1), replace=False)]

# %% Model (Hugging Face download or attached Kaggle model) + V1's T4 fixes
def find_model():
    if MODEL_SOURCE == "hf":
        import shutil
        from huggingface_hub import snapshot_download
        Path(HF_CACHE_DIR).mkdir(parents=True, exist_ok=True)
        print(f"Free disk at {HF_CACHE_DIR}: {shutil.disk_usage(HF_CACHE_DIR).free / 2**30:.0f} GiB (needs ~18)")
        token = None
        try:
            from kaggle_secrets import UserSecretsClient
            token = UserSecretsClient().get_secret("HF_TOKEN")
        except Exception:
            pass
        t0 = time.time()
        path = snapshot_download(HF_MODEL_ID, token=token, cache_dir=str(Path(HF_CACHE_DIR) / "hub"),
                                 allow_patterns=["*.json", "*.safetensors", "*.jinja", "*.model", "*.txt"])
        print(f"Model files ready in {time.time() - t0:.0f}s")
        return Path(path)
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
    fixed = 0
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
            fixed += 1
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
                else:
                    p.data = p.data.to(torch.float16)
        for mod in model.modules():
            for k, buf in list(mod._buffers.items()):
                if buf is not None and buf.dtype == torch.bfloat16:
                    mod._buffers[k] = buf.to(torch.float16)
    gc.collect()
    torch.cuda.empty_cache()
    print(f"T4 fixes applied ({fixed} layers converted)")


MODEL_PATH = find_model()
processor = AutoProcessor.from_pretrained(MODEL_PATH, local_files_only=True)
processor.tokenizer.padding_side = "left"
tok = processor.tokenizer
kw = dict(dtype=DTYPE, attn_implementation="sdpa", local_files_only=True)
if HAS_CUDA:
    kw.update(device_map="auto", max_memory={**{k: v for k, v in MAX_MEMORY.items() if k < N_GPU},
                                             "cpu": f"{CPU_OFFLOAD_GIB}GiB"})
model = AutoModelForImageTextToText.from_pretrained(MODEL_PATH, **kw).eval()
fix_for_t4(model)
if ADAPTER_DIR:
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, ADAPTER_DIR).eval()
    print(f"Fine-tuned adapter loaded from {ADAPTER_DIR}")
DEVICE = model.get_input_embeddings().weight.device
LETTER_IDS = [tok.encode(c, add_special_tokens=False) for c in LETTERS]
assert all(len(t) == 1 for t in LETTER_IDS) and len({t[0] for t in LETTER_IDS}) == 5, LETTER_IDS
LETTER_IDS = [t[0] for t in LETTER_IDS]
print(f"Model ready at {elapsed():.2f} h")

# %% Prompt (V1's, unchanged: no prompt variant beat it) and scoring
SYSTEM = ("আপনি বাংলাদেশের সংস্কৃতি, সংবাদচিত্র, দৈনন্দিন জীবন, ইতিহাস এবং ছবি বিশ্লেষণে দক্ষ একজন সহায়ক। "
          "ছবিটি মনোযোগ দিয়ে দেখুন, ছবিতে কোনো বাংলা বা ইংরেজি লেখা বা সাইনবোর্ড থাকলে তা পড়ুন এবং "
          "পাঁচটি বিকল্পের (A, B, C, D, E) মধ্য থেকে শুধুমাত্র সঠিক উত্তরটির ইংরেজি অক্ষরটি (A, B, C, D বা E) নির্বাচন করুন।")
TILE_LABELS = ["পূর্ণ ছবি:", "উপরের বাঁ অংশ:", "উপরের ডান অংশ:", "নিচের বাঁ অংশ:", "নিচের ডান অংশ:"]
TILE_BOXES = [(0, 0, .55, .55), (.45, 0, 1, .55), (0, .45, .55, 1), (.45, .45, 1, 1)]


def user_text(row):
    block = "\n".join(f"{l}) {o}" for l, o in zip(LETTERS, clean_options(row)))
    return (f"প্রশ্ন: {row['question_bn'].strip()}\n\nবিকল্পসমূহ:\n{block}\n\n"
            "শুধুমাত্র সঠিক বিকল্পের ইংরেজি অক্ষরটি (A, B, C, D, বা E) লিখুন:")


def parse_tag(tag):  # "full560" / "full280" / "full1120" / "tiles280"
    m = re.fullmatch(r"(full|tiles)(\d+)", tag)
    return m.group(1), int(m.group(2))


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
    if prompt.endswith("<|turn>model\n"):          # V1's guard: closed empty thought → next token is the letter
        prompt += "<|channel>thought\n<channel|>"
    elif prompt.endswith("<|channel>thought\n"):
        prompt += "<channel|>"
    return prompt, images


@torch.inference_mode()
def forward(rows, tag):
    view, soft = parse_tag(tag)
    built = [build(r, view) for r in rows]
    enc = processor(text=[b[0] for b in built], images=[b[1] for b in built], padding=True, return_tensors="pt",
                    images_kwargs={"max_soft_tokens": soft})
    enc = {k: (v.to(DEVICE).to(DTYPE) if k.startswith("pixel_values") else v.to(DEVICE)) if torch.is_tensor(v) else v
           for k, v in enc.items()}
    logits = model(**enc, logits_to_keep=1, use_cache=False).logits[:, -1].float()
    return logits[:, LETTER_IDS].cpu().numpy()


# ---- persistent score store (resumable across sessions) ----
STORE = {}
STORE_FILE = OUTPUT / "test_scores.jsonl"
for f in sorted(set(INPUT.rglob("test_scores*.jsonl")) | ({STORE_FILE} if STORE_FILE.exists() else set())):
    for line in open(f, encoding="utf-8"):
        try:
            r = json.loads(line)
            if bool(r.get("ft", False)) != bool(ADAPTER_DIR):  # never mix base and fine-tuned scores
                continue
            STORE[(r["id"], r["tag"])] = np.array(r["L"])
        except (ValueError, KeyError):
            pass
print(f"Resumed {len(STORE)} stored scores")
_out = open(STORE_FILE, "a", encoding="utf-8")


def score(rows, tag):
    """Scores rows (skipping stored ones); OOM → one at a time; a single OOM is reported and skipped."""
    rows = [r for r in rows if (r["id"], tag) not in STORE]
    if not rows:
        return 0.0
    t0 = time.time()
    try:
        results = list(zip(rows, forward(rows, tag)))
    except torch.cuda.OutOfMemoryError:
        gc.collect()
        torch.cuda.empty_cache()
        results = []
        for r in rows:
            try:
                results.append((r, forward([r], tag)[0]))
            except torch.cuda.OutOfMemoryError:
                print(f"  OOM on {r['id']} with {tag}: skipped")
                gc.collect()
                torch.cuda.empty_cache()
    for r, L in results:
        STORE[(r["id"], tag)] = L
        _out.write(json.dumps({"id": r["id"], "tag": tag, "ft": bool(ADAPTER_DIR),
                               "L": [round(float(x), 4) for x in L]}) + "\n")
    _out.flush()
    return (time.time() - t0) / max(len(rows), 1)


def log_softmax(x):
    x = np.asarray(x, float) - np.max(x)
    return x - np.log(np.exp(x).sum())


def margin(L):
    s = np.sort(log_softmax(L))
    return s[-1] - s[-2]


# %% Speed probe + sanity check on known validation questions (V1 split, first rows)
SEC = {}
up_tag = {"tiles": f"tiles{TILE_SOFT}", "full1120": "full1120", "none": None}[UPGRADE]
if PROBE_ROWS:
    probe = [ROW[i] for i in V100[:PROBE_ROWS]]
    gold = np.array([LETTERS.index(r["answer"]) for r in probe])
    for tag in ["full560"] + ([up_tag] if up_tag else []):
        bs = BATCH_SIZE if tag.startswith("full") else 1
        score(probe[:bs], tag)  # warm-up (not timed)
        t0 = time.time()
        for k in range(bs, len(probe), bs):
            score(probe[k:k + bs], tag)
        timed = max(len(probe) - bs, 1)
        SEC[tag] = (time.time() - t0) / timed
        acc = np.mean([np.argmax(STORE[(r["id"], tag)]) == g for r, g in zip(probe, gold)])
        print(f"probe {tag}: {SEC[tag]:.2f} s/question, accuracy {acc:.2f} on {len(probe)} known questions")
        if acc < 0.5:
            print("  WARNING: accuracy far below the scout run (0.86–0.92) — check the setup before trusting the run.")
SEC.setdefault("full560", 4.3)
if up_tag:
    SEC.setdefault(up_tag, 8.9)
for t in BASE_TIERS:
    SEC.setdefault(f"full{t}", SEC["full560"] * REL_SPEED[t])
print("Seconds per question used for planning:", {k: round(v, 2) for k, v in SEC.items()})

# %% Optional ensemble partners (per-option probabilities for every test question, e.g. Qwen3.5-9B)
EXTRA = []
for name, w in ENSEMBLE.items():
    hits = sorted(INPUT.rglob(name))
    if not hits:
        raise FileNotFoundError(f"ENSEMBLE file {name} not found under {INPUT}")
    t = pd.read_csv(hits[0]).set_index("id")
    assert set(t.index) >= {r["id"] for r in test_data}, f"{name} does not cover every test id"
    EXTRA.append((w, {i: np.log(np.clip(t.loc[i, LETTERS].to_numpy(float), 1e-9, 1)) for i in t.index}))
    print(f"Ensemble partner {hits[0]} with weight {w}")


# %% Base pass: every test question gets an answer, at the best image budget that fits
def base_tag_of(rid):
    for t in BASE_TIERS:
        if (rid, f"full{t}") in STORE:
            return f"full{t}"
    return None


def write_submission(final=False):
    preds, probs, src = [], [], []
    for r in test_data:
        rid = r["id"]
        bt = base_tag_of(rid)
        lp = log_softmax(STORE[(rid, bt)]) if bt else np.log(np.full(5, 0.2))
        s = bt or "none"
        if up_tag and (rid, up_tag) in STORE:
            u = log_softmax(STORE[(rid, up_tag)])
            lp = u if COMBINE == "replace" or bt is None else log_softmax((lp + u) / 2)
            s = up_tag if COMBINE == "replace" else f"{bt}+{up_tag}"
        for w, table in EXTRA:
            lp = log_softmax(lp + w * table[rid])
        preds.append(LETTERS[int(np.argmax(lp))])
        probs.append(np.exp(lp))
        src.append(s)
    sub = pd.DataFrame({ID_COL: [r["id"] for r in test_data], ANS_COL: preds})
    sub = sub_tmpl[[ID_COL]].merge(sub, on=ID_COL, how="left")
    sub.to_csv(OUTPUT / "submission.csv", index=False)
    if final:
        P = pd.DataFrame(np.array(probs), columns=LETTERS)
        P.insert(0, "id", [r["id"] for r in test_data])
        P["source"] = src
        P.to_csv(OUTPUT / "test_probs_gemma31b.csv", index=False)
        return pd.Series(src).value_counts().to_dict(), pd.Series(preds).value_counts().sort_index().to_dict()


todo = [r for r in TEST if base_tag_of(r["id"]) is None]
avail = DEADLINE - time.time() - SAFETY_MIN * 60
tier_idx = next((k for k, t in enumerate(BASE_TIERS) if len(todo) * SEC[f"full{t}"] <= BASE_SHARE * avail),
                len(BASE_TIERS) - 1)
print(f"Base pass: {len(todo)} questions to score; starting at {BASE_TIERS[tier_idx]} image tokens "
      f"(projected {len(todo) * SEC[f'full{BASE_TIERS[tier_idx]}'] / 3600:.1f} h of {avail / 3600:.1f} h left)")
recent, next_check = [], 10
bar = tqdm(total=len(todo), desc="base pass")
for k in range(0, len(todo), BATCH_SIZE):
    tag = f"full{BASE_TIERS[tier_idx]}"
    sec = score(todo[k:k + BATCH_SIZE], tag)
    recent = (recent + [sec])[-25:]
    bar.update(len(todo[k:k + BATCH_SIZE]))
    done = k + BATCH_SIZE
    if done >= next_check and tier_idx < len(BASE_TIERS) - 1:  # pace check after 10, then every 50 questions
        next_check += 50
        projected = time.time() + (len(todo) - done) * np.mean(recent)
        if projected > RUN_START + 0.85 * TIME_BUDGET_H * 3600:
            tier_idx += 1
            print(f"\n  pace check: projected base-pass end at {(projected - RUN_START) / 3600:.1f} h → lowering "
                  f"to {BASE_TIERS[tier_idx]} image tokens for the remaining {len(todo) - done} questions")
            recent = []
    if done % WRITE_EVERY < BATCH_SIZE:
        write_submission()
    if done % 100 < BATCH_SIZE:
        gc.collect()
        if HAS_CUDA:
            torch.cuda.empty_cache()
bar.close()
write_submission()
missing = [r["id"] for r in TEST if base_tag_of(r["id"]) is None]
print(f"Base pass done at {elapsed():.2f} h; questions without an answer: {len(missing)}")

# %% Upgrade pass: least-confident questions first, full image + tiles, until the budget is used
n_up, up_secs = 0, []
if up_tag:
    cands = sorted((r for r in TEST if base_tag_of(r["id"]) and (r["id"], up_tag) not in STORE),
                   key=lambda r: margin(STORE[(r["id"], base_tag_of(r["id"]))]))
    stop_at = DEADLINE - SAFETY_MIN * 60
    est = SEC[up_tag]
    print(f"Upgrade pass: {len(cands)} candidates; time for about "
          f"{max(0, int((stop_at - time.time()) / est))} of them at {est:.1f} s each")
    bar = tqdm(total=len(cands), desc=f"upgrade ({up_tag})")
    for r in cands:
        need = (np.mean(up_secs[-20:]) if up_secs else est) * 1.5
        if time.time() + need > stop_at:
            print(f"\n  time budget reached at {elapsed():.2f} h")
            break
        up_secs.append(score([r], up_tag))
        n_up += 1
        bar.update(1)
        if n_up % 100 == 0:
            write_submission()
            gc.collect()
            if HAS_CUDA:
                torch.cuda.empty_cache()
    bar.close()
    if n_up:
        last = cands[n_up - 1]["id"]
        print(f"Upgraded {n_up} / {len(TEST)} questions ({n_up / max(len(TEST), 1):.0%}); every question whose base "
              f"margin was below {margin(STORE[(last, base_tag_of(last))]):.2f} got the high-detail view")

# %% Final files
sources, letters = write_submission(final=True)
_out.close()
summary = dict(hours=round(elapsed(), 2), test_rows=len(test_data), scored_rows=len(TEST), upgraded=n_up,
               sources=sources, predicted_letters=letters, seconds_per_question=SEC,
               mean_upgrade_sec=float(np.mean(up_secs)) if up_secs else None, model=HF_MODEL_ID if MODEL_SOURCE == "hf"
               else str(MODEL_PATH), adapter=ADAPTER_DIR, ensemble=ENSEMBLE,
               settings=dict(BASE_TIERS=BASE_TIERS, UPGRADE=UPGRADE, TILE_SOFT=TILE_SOFT,
                                                   COMBINE=COMBINE, TIME_BUDGET_H=TIME_BUDGET_H))
json.dump(summary, open(OUTPUT / "run_summary.json", "w"), indent=1, default=str)
print(json.dumps(summary, indent=1, default=str))
sub = pd.read_csv(OUTPUT / "submission.csv")
assert len(sub) == len(sub_tmpl) and sub[ANS_COL].isin(LETTERS).all() if LIMIT_TEST is None else True
print(sub.head())
