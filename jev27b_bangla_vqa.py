# %% [markdown]
# # Bangla VQA (A–E) with JEV-27B-VL "System 1" + optional Bangla→English translation
#
# **Model**: AutoTrust-Labs/JEV-27B-VL (ModelScope, Apache-2.0) = Qwen3.8-27B vision-language weights (unchanged)
# + the JEV System 1 LoRA adapter and decision head. System 1 answers a multiple-choice question in ONE forward
# pass by reading the probabilities of the option letters after a fixed prompt:
#
#     [kind] choice
#     [state] Photo: <image>
#     [question] ...
#     [options]
#     A) ...
#     ...
#     [decision]:
#
# **Pipeline**
# 1. (optional) Translate questions/options Bangla→English with NLLB-200 (local, offline) and use a bilingual prompt.
#    Bangla is kept next to the English, because many questions ask what Bangla text in the photo says.
# 2. Load JEV-27B-VL in 4-bit (fits 2×T4) and attach the JEV adapter.
# 3. On a held-out slice of train.jsonl, pick the best prompt language (bn / bilingual / en) and whether to
#    remove the model's letter-position bias.
# 4. (optional) Train a small extra LoRA on train.jsonl on top of the frozen JEV adapter.
# 5. Score the test set with option rotation (TTA), write probs + submission. Can be split across sessions (shards).
#
# Attach: competition data, the JEV-27B-VL Kaggle Model (made with jev_prep_upload), and the NLLB model if translating.
# Runs fully offline once those are attached.

# %%
# ---- model ----
JEV_DIR = None                    # None = search /kaggle/input; or the model path shown under Input
USE_JEV_ADAPTER = True            # False = plain Qwen base weights with the same prompt
LOAD_IN_4BIT = True               # 27B bf16 is 52 GB; 4-bit ≈ 20 GB → fits 2×T4 (32 GB)
COMPUTE_DTYPE = "auto"            # "auto" (bf16 if supported else fp16) | "float32" if fp16 gives NaN/inf
GPU_HEADROOM_GIB = 1.5            # memory left free per GPU for activations
CPU_OFFLOAD_GIB = 24              # anything that does not fit on the GPUs goes to CPU RAM (slower, but loads)

# ---- translation ----
PROMPT_LANG = "auto"              # "bn" | "bilingual" | "en" | "auto" (choose on validation)
NLLB_DIR = None                   # None = auto-find an attached NLLB model; else a local path
NLLB_HF_ID = "facebook/nllb-200-distilled-1.3B"   # used only if nothing is attached and internet is on
TRANSLATION_CACHE = None          # None = auto-find translations_en.json from an earlier run
TRANSLATE_BATCH = 48

# ---- validation / calibration ----
VAL_LIMIT = 300                   # held-out train rows used to choose language and calibration
CALIBRATE = "auto"                # True | False | "auto": subtract the per-letter mean log-prob (position bias)

# ---- optional fine-tuning (extra LoRA on top of frozen JEV) ----
DO_TRAIN = False                  # 27B on T4 is slow (several s/example); see TRAIN_HOURS
TRAIN_HOURS = 4.0                 # stop training after this much time and save the adapter
FT_ADAPTER_DIR = None             # load an extra adapter trained in an earlier session (skips training)
FT_R = 16
LR = 5e-5
GRAD_ACCUM = 8

# ---- inference ----
MAX_IMAGE_SIDE = 448              # the JEV card suggests ≤448 px for speed; try 640 for small-text OCR
INFER_BATCH = 2
TTA_SHIFTS = 2                    # 1..5 cyclic option rotations; 5 fully cancels letter bias but costs 5×
NUM_SHARDS = 1                    # split the test set over several sessions if one is too slow
SHARD_INDEX = 0
RUN_TAG = "jev27b"
ENSEMBLE_WEIGHTS = "auto"         # "auto" (fit on shared validation rows) | "equal" | {"jev27b": 0.6, "gemma4": 0.4}
ENSEMBLE_CALIBRATE = "auto"       # "auto" | list of tags whose letter bias is removed at merge time, e.g. ["gemma4"]
SEED = 42

# %%
import csv
import gc
import json
import math
import os
import random
import re
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

LETTERS = "ABCDE"
INPUT = Path(os.environ.get("KAGGLE_INPUT_DIR", "/kaggle/input"))
OUTPUT = Path(os.environ.get("KAGGLE_OUTPUT_DIR", "/kaggle/working"))
OUTPUT.mkdir(parents=True, exist_ok=True)
random.seed(SEED)
np.random.seed(SEED)


def load_jsonl(path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


roots = [p.parent for p in INPUT.rglob("sample_submission.csv")
         if (p.parent / "train.jsonl").is_file() and (p.parent / "test.jsonl").is_file()]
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
        file.seek(0)
        image = ImageOps.exif_transpose(file).convert("RGB")
    image.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE), Image.Resampling.LANCZOS)
    if min(image.size) < 32:
        image = image.resize((max(32, image.width), max(32, image.height)))
    return image


# %% Install libraries
subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                "transformers==5.13.0", "peft==0.22.0", "bitsandbytes>=0.46", "sentencepiece"], check=True)

import torch
import torch.nn.functional as F

HAS_CUDA = torch.cuda.is_available()
if not HAS_CUDA:
    print("WARNING: no GPU. Only usable for a tiny smoke test.")
if COMPUTE_DTYPE == "float32" or not HAS_CUDA:
    DTYPE = torch.float32
else:
    DTYPE = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16


def free_gpu():
    gc.collect()
    if HAS_CUDA:
        torch.cuda.empty_cache()


# %% Bangla → English translation (NLLB-200), cached to translations_en.json
def find_nllb():
    for cfg in INPUT.rglob("config.json"):
        try:
            if json.loads(cfg.read_text()).get("model_type") == "m2m_100":
                return str(cfg.parent)
        except (OSError, ValueError):
            pass
    return None


def translate_all(texts):
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    src = NLLB_DIR or find_nllb() or NLLB_HF_ID
    print("Translating with", src)
    tok = AutoTokenizer.from_pretrained(src, src_lang="ben_Beng")
    mt = AutoModelForSeq2SeqLM.from_pretrained(
        src, dtype=torch.float16 if HAS_CUDA else torch.float32).to("cuda" if HAS_CUDA else "cpu").eval()
    eng = tok.convert_tokens_to_ids("eng_Latn")
    mt.generation_config.max_length = 256      # one length setting only (avoids the max_new_tokens warning)
    mt.generation_config.max_new_tokens = None
    out, order = {}, sorted(texts, key=len)
    started = time.monotonic()
    for s in range(0, len(order), TRANSLATE_BATCH):
        batch = order[s:s + TRANSLATE_BATCH]
        enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=256).to(mt.device)
        with torch.inference_mode():
            gen = mt.generate(**enc, forced_bos_token_id=eng, num_beams=3, max_length=256)
        out.update(zip(batch, tok.batch_decode(gen, skip_special_tokens=True)))
        if (s // TRANSLATE_BATCH) % 50 == 0:
            print(f"  {s + len(batch):,}/{len(order):,} ({time.monotonic() - started:.0f}s)", flush=True)
    del mt
    free_gpu()
    return out


TR = {}
if PROMPT_LANG != "bn":
    cache = Path(TRANSLATION_CACHE) if TRANSLATION_CACHE else next(INPUT.rglob("translations_en.json"), None)
    if cache and Path(cache).is_file():
        TR = json.loads(Path(cache).read_text(encoding="utf-8"))
        print(f"Loaded {len(TR):,} cached translations from {cache}")
    needed = {t for r in train_rows + test_rows for t in [r["question_bn"], *r["options_bn"]]} - TR.keys()
    if needed:
        TR.update(translate_all(sorted(needed)))
    (OUTPUT / "translations_en.json").write_text(json.dumps(TR, ensure_ascii=False), encoding="utf-8")
    for r in test_rows[:3]:
        print(r["question_bn"], "→", TR[r["question_bn"]], "|", [TR[o] for o in r["options_bn"]])

# %% Load JEV-27B-VL (4-bit) + JEV adapter
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

def find_jev():
    """Locate the weights dir (config.json + safetensors index) and the adapter dir (decision_head.json)."""
    root = Path(JEV_DIR) if JEV_DIR else INPUT
    heads = list(root.rglob("decision_head.json"))
    indexes = [c for c in root.rglob("config.json")  # the VL weights' config (not adapter/NLLB configs)
               if "ForConditionalGeneration" in str(json.loads(c.read_text()).get("architectures"))
               and json.loads(c.read_text()).get("model_type", "").startswith("qwen")]
    if not heads or not indexes:
        print("Could not find the JEV files. Attached under", INPUT, "(up to 4 levels):")
        for depth in ("*", "*/*", "*/*/*", "*/*/*/*"):
            for p in sorted(INPUT.glob(depth))[:40]:
                print("  ", p)
        raise RuntimeError("Attach your jev-27b-vl Kaggle Model (Add Input → Models → Your Work) "
                           f"or set JEV_DIR. decision_head.json found: {len(heads)}, "
                           f"model config.json found: {len(indexes)}")
    return indexes[0].parent, heads[0].parent


JEV_DIR, ADAPTER_DIR = find_jev()
CALIB_FILE = next(JEV_DIR.rglob("calibration.json"), None) or next(ADAPTER_DIR.parent.rglob("calibration.json"))
print("JEV weights:", JEV_DIR, "| adapter:", ADAPTER_DIR)

processor = AutoProcessor.from_pretrained(JEV_DIR)
processor.tokenizer.padding_side = "left"

load_kwargs = dict(dtype=DTYPE, attn_implementation="sdpa")
if HAS_CUDA:
    n_gpu = torch.cuda.device_count()
    load_kwargs["device_map"] = "auto"
    load_kwargs["max_memory"] = {
        i: f"{int(torch.cuda.get_device_properties(i).total_memory / 2**30 - GPU_HEADROOM_GIB)}GiB"
        for i in range(n_gpu)}
    load_kwargs["max_memory"]["cpu"] = f"{CPU_OFFLOAD_GIB}GiB"
    if LOAD_IN_4BIT:
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=DTYPE, llm_int8_skip_modules=["visual", "lm_head"],
            llm_int8_enable_fp32_cpu_offload=True)
print("Loading with", {k: v for k, v in load_kwargs.items() if k != "quantization_config"})
started = time.monotonic()
try:
    model = AutoModelForImageTextToText.from_pretrained(JEV_DIR, **load_kwargs)
except Exception as err:
    print("\n*** MODEL LOADING FAILED — send this error. ***")
    if HAS_CUDA:
        for i in range(torch.cuda.device_count()):
            print(f"  GPU{i}: {torch.cuda.memory_allocated(i) / 2**30:.1f} GiB allocated")
    raise
placement = defaultdict(int)
for name, dev in getattr(model, "hf_device_map", {}).items():
    placement[str(dev)] += 1
print("Module placement:", dict(placement))
if any(d in ("cpu", "disk") for d in placement):
    print("NOTE: some layers are on CPU (not enough GPU memory) — this works but is slower.")
model.config.use_cache = False
print(f"Loaded model in {time.monotonic() - started:.0f}s, dtype {DTYPE}")
if HAS_CUDA:
    for i in range(torch.cuda.device_count()):
        print(f"  GPU{i}: {torch.cuda.memory_allocated(i) / 2**30:.1f} GiB allocated")

from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
from safetensors.torch import load_file

LM_LINEARS = "q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj|in_proj_qkv|in_proj_z|out_proj"
ACTIVE_ADAPTERS = []


def remap_adapter_key(key):
    # JEV's adapter was saved for the text-only class (model.layers.*); the VL class nests it as
    # model.language_model.layers.*
    if ".language_model." not in key:
        key = key.replace("base_model.model.model.layers.", "base_model.model.model.language_model.layers.")
    return key


def load_adapter_weights(peft_model, file, name):
    state = {remap_adapter_key(k): v for k, v in load_file(str(file)).items() if "lora_" in k}
    expected = {k for k in peft_model.state_dict() if f".{name}." in k and "lora_" in k}
    result = set_peft_model_state_dict(peft_model, state, adapter_name=name)
    missing = [k for k in result.missing_keys if f".{name}." in k and "lora_" in k]
    if result.unexpected_keys or missing:
        raise RuntimeError(f"Adapter {name}: {len(result.unexpected_keys)} unexpected keys "
                           f"(e.g. {result.unexpected_keys[:2]}), {len(missing)} missing (e.g. {missing[:2]})")
    print(f"Loaded adapter '{name}': {len(expected)} LoRA tensors")


def activate(names):
    model.base_model.set_adapter(names)
    for n, p in model.named_parameters():  # set_adapter marks active adapters trainable: freeze all
        p.requires_grad = False


head = json.loads((ADAPTER_DIR / "decision_head.json").read_text())
temps = json.loads((CALIB_FILE).read_text())["per_kind"]
lo = head["slots"]["ranges"]["choice"][0]
assert head["slots"]["verbalizers"][lo:lo + 5] == list(LETTERS)
LETTER_IDS = head["verbalizer_ids"][lo:lo + 5]
assert LETTER_IDS == [processor.tokenizer.encode(c, add_special_tokens=False)[0] for c in LETTERS]
HEAD_BIAS = torch.tensor(head["bias"][lo:lo + 5])
HEAD_T = float(temps["choice"]) if USE_JEV_ADAPTER else 1.0
if not USE_JEV_ADAPTER:
    HEAD_BIAS.zero_()

if USE_JEV_ADAPTER:
    cfg = json.loads((ADAPTER_DIR / "adapter_config.json").read_text())
    model = get_peft_model(model, LoraConfig(
        r=cfg["r"], lora_alpha=cfg["lora_alpha"], lora_dropout=0.0, bias="none",
        target_modules=rf"(.*language_model.*\.({LM_LINEARS})|lm_head)"), adapter_name="jev")
    load_adapter_weights(model, ADAPTER_DIR / "adapter_model.safetensors", "jev")
    ACTIVE_ADAPTERS = ["jev"]
    activate(ACTIVE_ADAPTERS)
model.eval()
FIRST_DEVICE = model.get_input_embeddings().weight.device

# %% Prompting and scoring
if "model" not in globals():
    raise RuntimeError("The model was not loaded: scroll up to the 'Load JEV-27B-VL' cell and read its error.")
IMG = "<|vision_start|><|image_pad|><|vision_end|>"


def clean(text):
    return " ".join(str(text).split())


def q_text(row, lang):
    bn = clean(row["question_bn"])
    en = clean(TR.get(row["question_bn"], ""))
    if lang == "en" and en:
        return en
    if lang == "bilingual" and en:
        return f"{bn} (English: {en})"
    return bn


def opt_text(opt, lang):
    bn, en = clean(opt), clean(TR.get(opt, ""))
    if lang == "en" and en:
        return en
    if lang == "bilingual" and en and en.casefold() != bn.casefold():
        return f"{bn} ({en})"
    return bn


def build_prompt(row, perm, lang):
    """perm[j] = index of the original option placed in slot j (letter LETTERS[j])."""
    lines = "\n".join(f"{LETTERS[j]}) {opt_text(row['options_bn'][i], lang)}" for j, i in enumerate(perm))
    return (f"[kind] choice\n[state] Photo: {IMG}\n[question] {q_text(row, lang)}\n"
            f"[options]\n{lines}\n[decision]:")


def letter_logits(rows, perms, lang):
    inputs = processor(text=[build_prompt(r, p, lang) for r, p in zip(rows, perms)],
                       images=[load_image(r) for r in rows], padding=True, return_tensors="pt").to(FIRST_DEVICE)
    if "pixel_values" in inputs:
        inputs["pixel_values"] = inputs["pixel_values"].to(DTYPE)
    out = model(**inputs, logits_to_keep=1, use_cache=False)
    logits = out.logits[:, -1, :].float()
    return logits.index_select(1, torch.tensor(LETTER_IDS, device=logits.device))


def decision_logprobs(logits):
    """JEV decision head: renormalise over the letters, add bias, divide by the fitted temperature."""
    lp = torch.log_softmax(logits, -1)
    return torch.log_softmax((lp + HEAD_BIAS.to(lp.device)) / HEAD_T, -1)


def cyclic_perms(n):
    return [[(k + j) % 5 for j in range(5)] for k in range(n)]


@torch.inference_mode()
def score(rows, lang, n_views=1, batch_size=INFER_BATCH, label=""):
    """Slot-order log-probs, shape (n_rows, n_views, 5), plus the permutations used."""
    model.eval()
    perms = cyclic_perms(n_views)
    jobs = [(i, v) for i in range(len(rows)) for v in range(n_views)]
    slot = np.zeros((len(rows), n_views, 5))
    started = time.monotonic()
    for s in range(0, len(jobs), batch_size):
        chunk = jobs[s:s + batch_size]
        lp = decision_logprobs(letter_logits([rows[i] for i, _ in chunk], [perms[v] for _, v in chunk], lang))
        if not torch.isfinite(lp).all():
            raise RuntimeError("Non-finite scores: set COMPUTE_DTYPE = 'float32'.")
        for (i, v), x in zip(chunk, lp.cpu().numpy()):
            slot[i, v] = x
        done, nb = s + len(chunk), s // batch_size + 1
        if nb == 10 or nb % 100 == 0 or done == len(jobs):
            el = time.monotonic() - started
            print(f"  {label} {done:,}/{len(jobs):,} prompts, {el:.0f}s, ETA {el / done * (len(jobs) - done) / 60:.0f} min",
                  flush=True)
    return slot, perms


def aggregate(slot, perms, calibrate):
    """Map slot scores back to the original options and average over views → (n, 5) log-probs."""
    if calibrate:
        slot = slot - slot.mean(axis=(0, 1), keepdims=True)  # assumes gold letters roughly uniform
    out = np.zeros((slot.shape[0], 5))
    for v, perm in enumerate(perms):
        out[:, perm] += slot[:, v]
    out /= len(perms)
    return out - np.log(np.exp(out - out.max(1, keepdims=True)).sum(1, keepdims=True)) - out.max(1, keepdims=True)


def accuracy(rows, lp):
    return float((lp.argmax(1) == np.array([LETTERS.index(r["answer"]) for r in rows])).mean())


# %% Choose prompt language and calibration on held-out train rows
rng = random.Random(SEED)
shuffled = train_rows[:]
rng.shuffle(shuffled)
val_rows, fit_rows = shuffled[:VAL_LIMIT], shuffled[VAL_LIMIT:]

langs = ["bn", "bilingual", "en"] if PROMPT_LANG == "auto" else [PROMPT_LANG]
if not TR:
    langs = ["bn"]
calibs = [False, True] if CALIBRATE == "auto" else [bool(CALIBRATE)]
results, val_slots = {}, {}


def save_val_probs(lp):
    """Validation probabilities (+ gold) so other models/notebooks can be ensembled on the same rows."""
    with (OUTPUT / f"val_probs_{RUN_TAG}.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", *LETTERS, "answer"])
        writer.writerows([r["id"], *(f"{x:.6f}" for x in np.exp(p)), r["answer"]] for r, p in zip(val_rows, lp))


if val_rows:
    for lang in langs:
        slot, perms = score(val_rows, lang, 1, label=f"val[{lang}]")
        val_slots[lang] = (slot, perms)
        for c in calibs:
            results[(lang, c)] = accuracy(val_rows, aggregate(slot, perms, c))
            print(f"val acc  lang={lang:9s} calibrate={c!s:5s}  {results[(lang, c)]:.4f}")
    BEST_LANG, BEST_CALIB = max(results, key=lambda k: (results[k], -langs.index(k[0]), not k[1]))
    save_val_probs(aggregate(*val_slots[BEST_LANG], False))  # raw; the merge step decides on calibration
else:
    BEST_LANG, BEST_CALIB = langs[0], calibs[0]
print(f"Using prompt language '{BEST_LANG}', calibrate={BEST_CALIB}")

# %% Optional: extra LoRA trained on train.jsonl on top of the frozen JEV adapter
if not USE_JEV_ADAPTER and (DO_TRAIN or FT_ADAPTER_DIR):
    model = get_peft_model(model, LoraConfig(r=FT_R, lora_alpha=2 * FT_R, lora_dropout=0.05,
                                             target_modules=rf".*language_model.*\.({LM_LINEARS})"),
                           adapter_name="ft")
elif DO_TRAIN or FT_ADAPTER_DIR:
    model.add_adapter("ft", LoraConfig(r=FT_R, lora_alpha=2 * FT_R, lora_dropout=0.05,
                                       target_modules=rf".*language_model.*\.({LM_LINEARS})"))

if FT_ADAPTER_DIR:
    ft_file = next(Path(FT_ADAPTER_DIR).rglob("adapter_model.safetensors"))  # peft saves under ft/
    load_adapter_weights(model, ft_file, "ft")
    ACTIVE_ADAPTERS = ACTIVE_ADAPTERS + ["ft"]
    activate(ACTIVE_ADAPTERS)
elif DO_TRAIN:
    from transformers import get_cosine_schedule_with_warmup

    ACTIVE_ADAPTERS = ACTIVE_ADAPTERS + ["ft"]
    activate(ACTIVE_ADAPTERS)
    params = []
    for n, p in model.named_parameters():
        if ".ft." in n:
            p.requires_grad = True
            params.append(p)
    print(f"Trainable params: {sum(p.numel() for p in params) / 1e6:.1f}M")
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    optimizer = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
    total_steps = math.ceil(len(fit_rows) / GRAD_ACCUM)
    scheduler = get_cosine_schedule_with_warmup(optimizer, max(1, total_steps // 20), total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=DTYPE == torch.float16)
    model.train()
    started, step, running, seen = time.monotonic(), 0, 0.0, 0
    optimizer.zero_grad(set_to_none=True)
    for b, row in enumerate(fit_rows):
        if time.monotonic() - started > TRAIN_HOURS * 3600:
            print(f"Time budget reached after {b} examples")
            break
        perm = rng.sample(range(5), 5)
        target = torch.tensor([perm.index(LETTERS.index(row["answer"]))])
        logits = letter_logits([row], [perm], BEST_LANG)
        loss = F.cross_entropy(logits, target.to(logits.device))
        if not torch.isfinite(loss):
            continue
        scaler.scale(loss / GRAD_ACCUM).backward()
        running, seen = running + loss.item(), seen + 1
        if (b + 1) % GRAD_ACCUM == 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            if step % 10 == 0:
                print(f"step {step}/{total_steps} loss {running / seen:.4f} "
                      f"({(time.monotonic() - started) / 60:.0f} min)", flush=True)
                running, seen = 0.0, 0
    model.gradient_checkpointing_disable()
    model.eval()
    model.save_pretrained(OUTPUT / "adapter_ft", selected_adapters=["ft"])
    print("Saved extra adapter to", OUTPUT / "adapter_ft", "(attach it and set FT_ADAPTER_DIR to reuse)")
    activate(ACTIVE_ADAPTERS)

if (DO_TRAIN or FT_ADAPTER_DIR) and val_rows:
    slot, perms = score(val_rows, BEST_LANG, 1, label="val[ft]")
    print("val acc after fine-tuning:", accuracy(val_rows, aggregate(slot, perms, BEST_CALIB)))
    save_val_probs(aggregate(slot, perms, False))


# %% Predict the test set (this shard), save probabilities
def save_probs(path, ids, lp):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", *LETTERS])
        writer.writerows([i, *(f"{x:.6f}" for x in np.exp(p))] for i, p in zip(ids, lp))


ordered = [test_by_id[i] for i in submission_ids]
shard_ids = [list(a) for a in np.array_split(np.array(submission_ids), NUM_SHARDS)][SHARD_INDEX]
shard_rows = [test_by_id[i] for i in shard_ids]
print(f"Shard {SHARD_INDEX + 1}/{NUM_SHARDS}: {len(shard_rows):,} questions × {TTA_SHIFTS} views")
slot, perms = score(shard_rows, BEST_LANG, TTA_SHIFTS, label="test")
test_lp = aggregate(slot, perms, BEST_CALIB)
suffix = f"_shard{SHARD_INDEX}of{NUM_SHARDS}" if NUM_SHARDS > 1 else ""
save_probs(OUTPUT / f"probs_{RUN_TAG}{suffix}.csv", shard_ids, test_lp)
print("Predicted letters:", {c: int((test_lp.argmax(1) == k).sum()) for k, c in enumerate(LETTERS)})

# %% Merge shards / ensemble runs → submission.csv
# Every probs_<tag>[_shardXofN].csv (test) found here or under /kaggle/input is merged per tag; tags covering every
# test id are ensembled. If val_probs_<tag>.csv files (same validation rows, with gold answers) exist for those
# tags, per-tag calibration and ensemble weights are chosen on them; otherwise equal weights are used.
from itertools import product


def read_probs(pattern):
    groups, gold = defaultdict(dict), {}
    for f in sorted(set(INPUT.rglob(pattern)) | set(OUTPUT.glob(pattern))):
        tag = re.sub(r"_shard\d+of\d+$", "", f.stem.split("probs_", 1)[1])
        with f.open(encoding="utf-8") as handle:
            for r in csv.DictReader(handle):
                groups[tag][r["id"]] = np.log(np.clip([float(r[c]) for c in LETTERS], 1e-9, 1))
                if r.get("answer"):
                    gold[r["id"]] = LETTERS.index(r["answer"])
    return groups, gold


def debias(lp):
    """Remove each letter's average log-prob over the set (assumes gold letters roughly uniform)."""
    lp = lp - lp.mean(0, keepdims=True)
    return lp - np.log(np.exp(lp).sum(1, keepdims=True))


test_groups, _ = read_probs("probs_*.csv")
test_groups = {t: g for t, g in test_groups.items() if not t.startswith("val_")}
val_groups, val_gold = read_probs("val_probs_*.csv")
complete = {t: g for t, g in test_groups.items() if set(submission_ids) <= g.keys()}
for t, g in test_groups.items():
    print(f"{t}: {len(g):,}/{len(submission_ids):,} test ids" + ("" if t in complete else "  (incomplete, skipped)"))

if complete:
    tags = sorted(complete)
    T = {t: np.array([complete[t][i] for i in submission_ids]) for t in tags}
    shared = sorted(set(val_gold).intersection(*[val_groups.get(t, {}).keys() for t in tags]))
    have_val = len(shared) >= 100
    V = {t: np.array([val_groups[t][i] for i in shared]) for t in tags} if have_val else {}
    y = np.array([val_gold[i] for i in shared]) if have_val else None
    acc = lambda lp: float((lp.argmax(1) == y).mean())

    calib = set(ENSEMBLE_CALIBRATE) if isinstance(ENSEMBLE_CALIBRATE, (list, tuple, set)) else set()
    if ENSEMBLE_CALIBRATE == "auto" and have_val:
        calib = {t for t in tags if acc(debias(V[t])) > acc(V[t])}
    for t in tags:
        if t in calib:
            T[t] = debias(T[t])
            if have_val:
                V[t] = debias(V[t])
        if have_val:
            print(f"  val acc {t:12s} {acc(V[t]):.4f}  (calibrated: {t in calib})  on {len(shared)} shared rows")

    if isinstance(ENSEMBLE_WEIGHTS, dict):
        w = {t: float(ENSEMBLE_WEIGHTS.get(t, 0.0)) for t in tags}
    elif ENSEMBLE_WEIGHTS == "auto" and have_val and len(tags) > 1:
        grid = [c for c in product(range(11), repeat=len(tags)) if sum(c) == 10]
        score_of = lambda c: acc(sum(c[k] / 10 * V[t] for k, t in enumerate(tags)))
        best = max(grid, key=lambda c: (score_of(c), -max(c)))  # ties → the more even blend
        w = {t: best[k] / 10 for k, t in enumerate(tags)}
        print(f"  val acc ensemble {score_of(best):.4f} with weights {w} (coarse grid; noisy on few rows)")
    else:
        w = {t: 1 / len(tags) for t in tags}
    total = sum(w[t] * T[t] for t in tags)
    with (OUTPUT / "submission.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", "answer"])
        writer.writerows((i, LETTERS[k]) for i, k in zip(submission_ids, total.argmax(1)))
    print(f"Wrote submission.csv from {w}, calibrated {sorted(calib)}")
    print("Predicted letters:", {c: int((total.argmax(1) == k).sum()) for k, c in enumerate(LETTERS)})
else:
    print("No complete set of predictions yet: run the remaining shards and attach their outputs.")
