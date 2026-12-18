# %% [markdown]
# # Fine-tuned Gemma 4 31B with the teammate's full pipeline (first look → tiles × 5 option orders on the hardest 30%)
#
# Same steps as his `allah-malum` notebook (0.852 alone), with our fine-tuned adapter loaded on the 31B:
# 1. **First look** at every question: whole image, 560 image tokens (the prompt the adapter was trained and
#    checked with: held-out 0.8372).
# 2. The **30%** with the smallest first-look margin (top letter score − second) get his **tiled pass**: whole image +
#    4 overlapping corner zooms (280 tokens each), scored in **5 option orders** with his KV-cache trick (the images
#    are read once, each order costs only the short answer part). That answer replaces the first look.
#
# `SPLIT = "heldout"` (the 596 fold-0 questions, ~1 h): measures whether tiles help the fine-tuned 31B, and, if a Qwen
# held-out file is attached, prints the Stage-2 routing table (Qwen first, fine-tuned 31B on the unsure share).
# `SPLIT = "test"` (3,947 questions, ~9 h): the test answers for the submission notebook. If the time runs out,
# attach this notebook's output and run again: it continues where it stopped.
#
# **Attach:** competition data; the fine-tune run's output (`adapter/`, `eval_scores.jsonl`); optional for the held-out
# report: the teammate's `gemma4-31b-tiled__train__…npz` and a Qwen held-out file. GPU T4 ×2, Internet on.

# %% Settings
SPLIT = "auto"                  # "auto": held-out check (~1 h), then the test set (~8.5 h) in the same session
                                # "heldout" | "test": only that one
TILES_ON_TEST = "auto"          # "auto": tile the test set only if tiles fixed more held-out questions than they broke
FRACTION_TILED = 0.30           # his routing: the hardest 30% by first-look margin get the tiled pass
TTA_SHIFTS = (0, 2, 4, 1, 3)    # his 5 cyclic option orders
TILE_SOFT, TILE_OVERLAP = 280, 0.10
BASE_SOFT = 560
TIME_BUDGET_H = 11.5            # the notebook stops tiling ~10 min before this and still writes its files
MODEL_SOURCE = "hf"             # "hf" (Internet on) | "kaggle" (attached model)
HF_MODEL_ID = "unsloth/gemma-4-31B-it-unsloth-bnb-4bit"
HF_CACHE_DIR = "/tmp/hf"
MODEL_DIR = None
MAX_MEMORY = {0: "12.5GiB", 1: "13.5GiB"}
CPU_OFFLOAD_GIB = 24
QWEN_HELDOUT = ["qwen9b-dora-e3-rot5__train__bn__rev__*.npz", "qwen9b-dora-e3-noctx__train__bn__rev__*.npz",
                "qwen3.5-9b-ft-e3__train__*.npz"]   # first one found is used for the routing table
QWEN_ORDERS = 2                 # option orders Qwen would use in Stage 2 (its file must hold at least this many)
STAGE2 = dict(n=10_000, budget_h=12.0, overhead_h=0.75, qwen_secs=0.51)   # Qwen s/question per option order, 2×T4
LIMIT = None                    # e.g. 20 for a dry run
ADAPTER_PATH = None             # e.g. "eftiaralam/notebook661887c38b": which attached adapter to use when several are
                                # attached (part of its path). None: the only one attached (stops if there are several)
RESUME_ANY_CHECKPOINT = False   # True: resume from a checkpoint even if it cannot be shown to come from this adapter
FP16_GUARD = True               # clamp language-model activations to ±60,000 (as the ft5 fine-tune trains): a no-op
                                # unless an activation would overflow fp16 (inf → NaN); then it keeps the answer finite

# %% Environment
import copy
import gc
import glob
import importlib.util
import inspect
import json
import os
import subprocess
import sys
import time
from pathlib import Path

RUN_START = time.time()
DEADLINE = RUN_START + TIME_BUDGET_H * 3600
DRY = os.environ.get("FT31_DRY_RUN", "")      # "fake": test the notebook logic without a GPU or model
INPUT = Path(os.environ.get("KAGGLE_INPUT_DIR", "/kaggle/input"))
OUTPUT = Path(os.environ.get("KAGGLE_OUTPUT_DIR", "/kaggle/working"))
OUTPUT.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
if not DRY and MODEL_SOURCE == "hf":
    os.environ["HF_HOME"] = HF_CACHE_DIR
    subprocess.run([sys.executable, "-m", "pip", "install", "-qU", "transformers>=5.17.0", "accelerate",
                    "bitsandbytes", "peft>=0.17", "hf_transfer"], check=False)
    if importlib.util.find_spec("hf_transfer"):
        os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

LETTERS = ["A", "B", "C", "D", "E"]
hours = lambda: (time.time() - RUN_START) / 3600


def find(pattern):
    hits = sorted(h for h in glob.glob(str(INPUT / "**" / pattern), recursive=True) if ".ipynb_checkpoints" not in h)
    return Path(hits[0]) if hits else None


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


roots = [p.parent for p in INPUT.rglob("sample_submission.csv")
         if (p.parent / "train.jsonl").is_file() and (p.parent / "test.jsonl").is_file()]
assert len(roots) == 1, f"expected one competition data folder under {INPUT}, found {roots}"
DATA = roots[0]
train = load_jsonl(DATA / "train.jsonl")
ROW = {r["id"]: r for r in train}
from sklearn.model_selection import StratifiedKFold
y_all = np.array([LETTERS.index(r["answer"]) for r in train])
_, _va = next(iter(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(len(y_all)), y_all)))
HELD_ROWS = [train[i] for i in sorted(_va)][:LIMIT]
TEST_ROWS = load_jsonl(DATA / "test.jsonl")[:LIMIT]
SPLITS = ["heldout", "test"] if SPLIT == "auto" else [SPLIT]
print(f"data {DATA} | will run: {SPLITS} | held-out {len(HELD_ROWS)}, test {len(TEST_ROWS)}")

# %% Model + adapter (same loading and T4 fixes as the fine-tune notebook)
_ADS = sorted({p.parent for p in INPUT.rglob("adapter_config.json") if ".ipynb_checkpoints" not in str(p)})
if ADAPTER_PATH:
    _ADS = [a for a in _ADS if ADAPTER_PATH in str(a)]
if len(_ADS) > 1:
    raise RuntimeError("several adapters attached; set ADAPTER_PATH to one of: " + ", ".join(map(str, _ADS)))
ADAPTER_DIR = _ADS[0] if _ADS else None


def _adapter_fp(d):
    """identity of an adapter: size + md5 of the first 8 MB of its weights (checkpoints remember which adapter made them)"""
    import hashlib
    f = next((Path(d) / n for n in ("adapter_model.safetensors", "adapter_model.bin") if (Path(d) / n).is_file()), None)
    if f is None:
        return "none"
    with open(f, "rb") as fh:
        return f"{f.stat().st_size}-{hashlib.md5(fh.read(8 << 20)).hexdigest()[:16]}"


ADAPTER_FP = _adapter_fp(ADAPTER_DIR) if ADAPTER_DIR else "dry"
print(f"adapter: {ADAPTER_DIR} (fingerprint {ADAPTER_FP})")
assert ADAPTER_DIR or DRY, "attach the fine-tune run's output (the folder with adapter/adapter_config.json)"
if not DRY:
    import torch
    from peft import PeftModel
    from PIL import Image, ImageOps
    from transformers import AutoModelForImageTextToText, AutoProcessor

    HAS_CUDA = torch.cuda.is_available()
    N_GPU = torch.cuda.device_count() if HAS_CUDA else 0
    DTYPE = torch.float16 if HAS_CUDA else torch.float32
    if HAS_CUDA:
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(True)
        torch.backends.cuda.enable_math_sdp(True)

    def free_gpu():
        gc.collect()
        if HAS_CUDA:
            torch.cuda.empty_cache()

    def find_model():
        if MODEL_SOURCE == "hf":
            from huggingface_hub import snapshot_download
            return Path(snapshot_download(HF_MODEL_ID, cache_dir=str(Path(HF_CACHE_DIR) / "hub"),
                                          allow_patterns=["*.json", "*.safetensors", "*.jinja", "*.model", "*.txt"]))
        if MODEL_DIR:
            return Path(MODEL_DIR)
        cands = sorted(c.parent for c in INPUT.rglob("config.json")
                       if '"gemma4"' in c.read_text(errors="ignore").replace(" ", ""))
        assert cands, "no Gemma 4 model attached; set MODEL_SOURCE='hf'"
        return sorted(cands, key=lambda p: "31b" not in str(p).lower())[0]

    def fix_for_t4(model):
        """His three T4 patches: wrongly-wrapped Linear4bit → nn.Linear, fp16 compute, bf16 → fp16 via CPU."""
        import bitsandbytes as bnb
        from accelerate.hooks import add_hook_to_module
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
    base = AutoModelForImageTextToText.from_pretrained(MODEL_PATH, **kw)
    fix_for_t4(base)
    model = PeftModel.from_pretrained(base, ADAPTER_DIR).eval()
    if FP16_GUARD and DTYPE == torch.float16:
        import re as _re
        _cl = lambda t: t.clamp(-6.0e4, 6.0e4) if torch.is_tensor(t) and t.dtype == torch.float16 else t
        _oh = lambda m, i, o: (_cl(o[0]),) + tuple(o[1:]) if isinstance(o, tuple) else _cl(o)
        _ih = lambda m, a: ((_cl(a[0]),) + tuple(a[1:])) if a and torch.is_tensor(a[0]) else None
        _n_g = 0
        for _n, _m in model.named_modules():
            if _re.fullmatch(r".*language_model\.layers\.\d+", _n):
                _m.register_forward_hook(_oh)
                _n_g += 1
            elif (_re.fullmatch(r".*language_model\.layers\.\d+\.(self_attn|mlp)\.\w+_proj", _n)
                  or (".language_model.layers." in _n and "norm" in type(_m).__name__.lower())):
                _m.register_forward_pre_hook(_ih)
                _m.register_forward_hook(_oh)
                _n_g += 1
        print(f"fp16 guard on ({_n_g} modules)")
    DEVICE = base.get_input_embeddings().weight.device
    LETTER_IDS = [tok.encode(c, add_special_tokens=False) for c in LETTERS]
    assert all(len(t) == 1 for t in LETTER_IDS), LETTER_IDS
    LETTER_IDS = [t[0] for t in LETTER_IDS]
    FWD_PARAMS = set(inspect.signature(base.forward).parameters)
    CACHE_ARG = "cache" if "cache" in FWD_PARAMS else "past_key_values"
    print(f"model + adapter ({ADAPTER_DIR}) ready at {hours():.2f} h")

# %% Prompts and scorers: first look = the fine-tune's own scorer; tiles = his KV-cached 5-order scorer
if not DRY:
    SYSTEM = ("আপনি বাংলাদেশের সংস্কৃতি, সংবাদচিত্র, দৈনন্দিন জীবন, ইতিহাস এবং ছবি বিশ্লেষণে দক্ষ একজন সহায়ক। "
              "ছবিটি মনোযোগ দিয়ে দেখুন, ছবিতে কোনো বাংলা বা ইংরেজি লেখা বা সাইনবোর্ড থাকলে তা পড়ুন এবং "
              "পাঁচটি বিকল্পের (A, B, C, D, E) মধ্য থেকে শুধুমাত্র সঠিক উত্তরটির ইংরেজি অক্ষরটি (A, B, C, D বা E) নির্বাচন করুন।")
    import re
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

    def close_thought_tail(p):
        if p.endswith("<|turn>model\n"):
            return p + "<|channel>thought\n<channel|>"
        if p.endswith("<|channel>thought\n"):
            return p + "<channel|>"
        return p

    def first_look_prompt(row):
        opts = clean_options(row)
        block = "\n".join(f"{l}) {o}" for l, o in zip(LETTERS, opts))
        txt = (f"প্রশ্ন: {row['question_bn'].strip()}\n\nবিকল্পসমূহ:\n{block}\n\n"
               "শুধুমাত্র সঠিক বিকল্পের ইংরেজি অক্ষরটি (A, B, C, D, বা E) লিখুন:")
        msgs = [{"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
                {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": txt}]}]
        return close_thought_tail(processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                                                enable_thinking=False))

    CHECKED = []

    @torch.inference_mode()
    def _first_look(rows, soft):
        enc = processor(text=[first_look_prompt(r) for r in rows], images=[[load_image(r)] for r in rows],
                        padding=True, return_tensors="pt", images_kwargs={"max_soft_tokens": soft})
        enc = {k: (v.to(DEVICE).to(DTYPE) if k.startswith("pixel_values") else v.to(DEVICE)) if torch.is_tensor(v)
               else v for k, v in enc.items()}
        out = model(**enc, logits_to_keep=1, use_cache=False).logits[:, -1].float()
        if not torch.isfinite(out[:, LETTER_IDS]).all():
            raise ValueError("non-finite logits")
        if not CHECKED:   # his row-0 sanity gate: the model must answer with a letter
            mass = float(torch.softmax(out[0], -1)[LETTER_IDS].sum())
            print(f"  [first look check] probability on A-E: {mass:.3f}")
            assert mass > 0.5, "the model is not answering with a letter: prompt or adapter problem, stopping"
            CHECKED.append(1)
        return out[:, LETTER_IDS].cpu().numpy()

    def first_look(rows):
        """Batch of up to 2, exactly as the fine-tune notebook scored the held-out questions (0.8372). On an
        out-of-memory error: one at a time, then (his fallback) 280 image tokens; a question that still fails
        gets zeros (no opinion)."""
        try:
            return _first_look(rows, BASE_SOFT)
        except (torch.cuda.OutOfMemoryError, ValueError) as e:
            print(f"  [first look] {type(e).__name__}: retrying one at a time")
            free_gpu()
        out = []
        for r in rows:
            for soft in (BASE_SOFT, 280):
                try:
                    out.append(_first_look([r], soft)[0])
                    break
                except (torch.cuda.OutOfMemoryError, ValueError) as e:
                    print(f"  [first look] {r['id']}: {type(e).__name__} at {soft} tokens")
                    free_gpu()
            else:
                out.append(np.zeros(5))
        return np.stack(out)

    def tiles_of(img, overlap=TILE_OVERLAP):
        w, h = img.size
        cw, ch = max(1, round(w * (0.5 + overlap / 2))), max(1, round(h * (0.5 + overlap / 2)))
        return [img, img.crop((0, 0, cw, ch)), img.crop((w - cw, 0, w, ch)), img.crop((0, h - ch, cw, h)),
                img.crop((w - cw, h - ch, w, h))]

    def tiled_parts(q_bn, opts, shift=0):
        shifted = opts[shift:] + opts[:shift]
        block = "\n".join(f"{l}) {o}" for l, o in zip(LETTERS, shifted))
        prefix_user = ("প্রথম ছবিটি সম্পূর্ণ দৃশ্য এবং পরের ৪টি ছবি হলো চার কোণের জুম করা অংশ (উপরে-বামে, উপরে-ডানে, "
                       "নিচে-বামে, নিচে-ডানে)। সবগুলো ছবি মিলিয়ে সূক্ষ্ম লেখা ও বিবরণ দেখে উত্তর দিন।\n\n"
                       f"প্রশ্ন: {q_bn.strip()}\n\nবিকল্পসমূহ:\n")
        suffix = f"{block}\n\nশুধুমাত্র সঠিক বিকল্পের ইংরেজি অক্ষরটি (A, B, C, D, বা E) লিখুন:"
        msgs = [{"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
                {"role": "user", "content": [{"type": "image"} for _ in range(5)] + [{"type": "text", "text": prefix_user + suffix}]}]
        full = close_thought_tail(processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                                                enable_thinking=False))
        cut = full.index(suffix)
        return full, full[:cut], full[cut:]

    @torch.inference_mode()
    def tiled(row, check=False):
        """His score_tiled_kv_cached: prefill [system + 5 images + question] once, then each option order reuses the
        cached prefix. Returns the mean letter logits over the 5 orders (in the original option order), or None."""
        opts, imgs = clean_options(row), tiles_of(load_image(row))
        full0, prefix, suffix0 = tiled_parts(row["question_bn"], opts, 0)
        for soft in (TILE_SOFT, 140):
            processor.image_processor.max_soft_tokens = soft
            try:
                pin = processor(text=[prefix], images=imgs, return_tensors="pt")
                keys = set(pin.keys())
                if check:
                    full_ids = processor(text=[full0], images=imgs, return_tensors="pt")["input_ids"][0].tolist()
                    ok = pin["input_ids"][0].tolist() + tok.encode(suffix0, add_special_tokens=False) == full_ids
                    print(f"  [tiles check] prefix/suffix token boundary exact: {ok}")
                    assert ok, "prefix/suffix token boundary mismatch"
                pin = {k: (v.to(DEVICE, dtype=torch.float16) if v.is_floating_point() else v.to(DEVICE))
                       for k, v in pin.items()}
                plen = pin["input_ids"].shape[1]
                pout = model(**pin, use_cache=True, logits_to_keep=1)
                cache = getattr(pout, "past_key_values", None)
                cache = cache if cache is not None else getattr(pout, "cache", None)
                assert cache is not None, "the model returned no KV cache"
                del pin, pout
                got = {}
                for si, s in enumerate(TTA_SHIFTS):
                    _, _, suf = tiled_parts(row["question_bn"], opts, s)
                    ids = torch.tensor([tok.encode(suf, add_special_tokens=False)], device=DEVICE)
                    c = cache if si == len(TTA_SHIFTS) - 1 else copy.deepcopy(cache)
                    pos = torch.arange(plen, plen + ids.shape[1], device=DEVICE)
                    kw = {"input_ids": ids, "attention_mask": torch.ones((1, plen + ids.shape[1]), dtype=torch.long,
                                                                         device=DEVICE),
                          "position_ids": pos[None], "cache_position": pos, CACHE_ARG: c, "use_cache": True,
                          "logits_to_keep": 1}
                    for key in ("token_type_ids", "mm_token_type_ids"):
                        if key in keys and key in FWD_PARAMS:
                            kw[key] = torch.zeros_like(ids)
                    lg = model(**kw).logits[0, -1].float()
                    if not torch.isfinite(lg).all():
                        raise ValueError(f"non-finite logits (order {s})")
                    got[s] = np.roll(lg[LETTER_IDS].cpu().numpy(), s)   # back to the original option order
                    del c
                return np.mean([got[s] for s in TTA_SHIFTS], 0)
            except (torch.cuda.OutOfMemoryError, ValueError) as e:
                print(f"  [tiles] {type(e).__name__} at {soft} tokens ({e}); retrying smaller")
                free_gpu()
        return None
else:   # dry run: fake scorers with roughly the right accuracy
    _rng = np.random.default_rng(0)
    _gold = {r["id"]: LETTERS.index(r["answer"]) for r in train}

    def _fake(r, s):
        z = _rng.normal(0, 1, 5)
        if r["id"] in _gold and _rng.random() < 0.85:
            z[_gold[r["id"]]] += s
        return z

    def first_look(rows):
        return np.stack([_fake(r, 3.0) for r in rows])

    def tiled(row, check=False):
        return _fake(row, 4.0)

# %% Run: one function per split (checkpoint → first look → tiles → files → held-out report)
def run(SPLIT, do_tiles=True):
    ROWS = HELD_ROWS if SPLIT == "heldout" else TEST_ROWS
    IDS = [r["id"] for r in ROWS]
    N, N_ESC = len(ROWS), (int(round(len(ROWS) * FRACTION_TILED)) if do_tiles else 0)
    TAG = "train" if SPLIT == "heldout" else "test"
    TILES_FIXED, TILES_BROKEN = 0, 0
    print(f"\n===== {SPLIT}: {N} questions | tiled pass on the hardest {N_ESC} | {hours():.2f} h =====")
    CK_NAME = f"ckpt_ft31_{SPLIT}.npz"
    ck_in = [p for p in INPUT.rglob(CK_NAME)] + ([OUTPUT / CK_NAME] if (OUTPUT / CK_NAME).exists() else [])
    Lb, db = np.zeros((N, 5)), np.zeros(N, bool)
    Lt, dt_ = None, None
    for cand in reversed(ck_in):      # newest first; only a checkpoint made by THIS adapter is used
        z = np.load(cand, allow_pickle=False)
        if [str(i) for i in z["ids"]] != IDS:
            continue
        fp = str(z["adapter"]) if "adapter" in z.files else None
        if fp is not None and fp != ADAPTER_FP and not RESUME_ANY_CHECKPOINT:
            print(f"NOT resuming from {cand}: made by another adapter ({fp} ≠ {ADAPTER_FP})")
            continue
        if fp is None and not RESUME_ANY_CHECKPOINT and not DRY:
            # older checkpoint without the adapter's identity: re-score 2 of its first looks and compare
            done_k = [k for k in range(N) if z["db"][k]][:2]
            if done_k:
                again = first_look([ROWS[k] for k in done_k])
                diff = float(np.abs(np.asarray(again) - z["Lb"][done_k]).max())
                if diff > 0.3:
                    print(f"NOT resuming from {cand}: its first looks differ from this adapter's by {diff:.2f} "
                          "(another adapter?). Set RESUME_ANY_CHECKPOINT = True only if you are sure")
                    continue
                print(f"checkpoint {cand} has no adapter identity; 2 first looks re-scored, differ by {diff:.3f}: same adapter")
        Lb, db = z["Lb"], z["db"]
        if z["Lt"].size:
            Lt, dt_ = z["Lt"], z["dt"]
        print(f"resuming from {cand}: first look {int(db.sum())}/{N}, tiled {0 if dt_ is None else int(dt_.sum())}")
        break


    def save_ck():
        np.savez(OUTPUT / CK_NAME, ids=np.array(IDS), Lb=Lb, db=db, Lt=Lt if Lt is not None else np.zeros(0),
                 dt=dt_ if dt_ is not None else np.zeros(0, bool), adapter=np.array(ADAPTER_FP))


    # first looks already measured by the fine-tune notebook (eval_scores.jsonl, tag ft_full560 / test_ft_full560)
    store_tag = "ft_full560" if SPLIT == "heldout" else "test_ft_full560"
    pos = {i: k for k, i in enumerate(IDS)}
    for f in (ADAPTER_DIR.parent.rglob("eval_scores*.jsonl") if ADAPTER_DIR else []):   # this adapter's run only
        for line in open(f, encoding="utf-8"):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r.get("tag") == store_tag and r["id"] in pos and not db[pos[r["id"]]]:
                Lb[pos[r["id"]]], db[pos[r["id"]]] = r["L"], True
    print(f"first looks available before scoring: {int(db.sum())}/{N}")

    # --- 1) First look on every question
    todo = [k for k in range(N) if not db[k]]
    t0, last = time.time(), 0.0
    for j in range(0, len(todo), 2):
        if time.time() > DEADLINE - 15 * 60:
            print("stopped for time during the first look: attach this output and run again")
            break
        ks = todo[j:j + 2]
        Lb[ks], db[ks] = first_look([ROWS[k] for k in ks]), True
        if (j // 2) % 50 == 0:
            save_ck()
        if time.time() - last > 600 or j + 2 >= len(todo):
            print(f"[first look] {j + len(ks)}/{len(todo)} | {(time.time() - t0) / (j + len(ks)):.2f} s/question | "
                  f"{hours():.2f} h", flush=True)
            last = time.time()
    SEC_BASE = (time.time() - t0) / max(len(todo), 1) if todo else 4.57
    save_ck()

    # --- 2) Tiled pass × 5 option orders on the hardest 30% (smallest first-look margin)
    srt = np.sort(Lb, 1)
    margin = srt[:, -1] - srt[:, -2]
    esc = np.argsort(np.where(db, margin, np.inf))[:N_ESC]
    if Lt is not None and len(dt_) < N_ESC:
        # an earlier run tiled a smaller share (e.g. 30%): those questions are the first ones of this larger list
        # (same first looks → same order), so keep them and tile only the new ones
        old_esc = np.argsort(np.where(db, margin, np.inf))[:len(dt_)]
        assert np.array_equal(old_esc, esc[:len(dt_)]), "first looks changed since the earlier run: cannot extend"
        print(f"extending the earlier tiled pass: {int(dt_.sum())} of {len(dt_)} kept, {N_ESC - len(dt_)} more to tile")
        dt_ = np.r_[dt_, np.zeros(N_ESC - len(dt_), bool)]
    elif Lt is not None and len(dt_) > N_ESC:
        # an earlier run tiled a larger share: keep all of it (this run only tiles up to N_ESC, nothing is lost)
        esc = np.argsort(np.where(db, margin, np.inf))[:len(dt_)]
    elif Lt is None or len(dt_) != N_ESC:
        Lt, dt_ = Lb.copy(), np.zeros(N_ESC, bool)
    t1, last, fails, n_new = time.time(), 0.0, 0, 0
    for m, j in enumerate(esc[:N_ESC]):
        if dt_[m]:
            continue
        if time.time() > DEADLINE - 10 * 60:
            print(f"stopped for time during tiles at {int(dt_.sum())}/{N_ESC}: the rest keep their first look. "
                  "Attach this output and run again to finish.")
            break
        l5 = tiled(ROWS[j], check=(n_new == 0))
        if l5 is None:
            fails += 1
        else:
            Lt[j] = l5
        dt_[m], n_new = True, n_new + 1
        if n_new % 10 == 0:
            save_ck()
        if time.time() - last > 600 or m + 1 == N_ESC:
            print(f"[tiles] {int(dt_.sum())}/{N_ESC} | {(time.time() - t1) / n_new:.2f} s/question | fallbacks {fails} | "
                  f"{hours():.2f} h", flush=True)
            last = time.time()
    SEC_TILE = (time.time() - t1) / max(n_new, 1) if n_new else 9.8
    save_ck()


    # --- 3) Files for the submission notebook
    def softmax(L):
        z = np.exp(L - L.max(1, keepdims=True))
        return z / z.sum(1, keepdims=True)


    def save_run(key, L, secs):
        out = OUTPUT / f"{key}__{TAG}__bnsys__id__s0of1.npz"
        np.savez(out, ids=np.array(IDS), probs=softmax(L)[:, None].astype(np.float32), mass=np.full((N, 1), np.nan),
                 ntok=np.zeros(N, np.int32), secs=np.full(N, secs, np.float32), nan=np.zeros((N, 1), bool),
                 meta=np.array(json.dumps({"key": key, "split": TAG, "fraction_tiled": FRACTION_TILED})))
        return out.name


    complete = bool(db.all() and dt_.all())
    print(f"\nfirst look {SEC_BASE:.2f} s/question | tiled pass {SEC_TILE:.2f} s/question (extra) | "
          f"{'complete' if complete else 'NOT complete — attach this output and run again'}")
    if db.all():
        print("wrote", save_run("gemma4-31b-ft-full560", Lb, SEC_BASE), "and",
              save_run("gemma4-31b-ft-tiled", Lt, SEC_BASE + FRACTION_TILED * SEC_TILE))
    if SPLIT == "test" and db.all():
        np.save(OUTPUT / "gemma4_31b_ft_test_base_logits.npy", Lb.astype(np.float32))
        np.save(OUTPUT / "gemma4_31b_ft_test_tiled_tta5_logits.npy", Lt.astype(np.float32))
    print(f"teammate's base pipeline: 4.43 + 0.30 × 8.91 = {4.43 + 0.3 * 8.91:.2f} s/question | this run: "
          f"{SEC_BASE + FRACTION_TILED * SEC_TILE:.2f} s/question → {(SEC_BASE + FRACTION_TILED * SEC_TILE) * 3947 / 3600:.1f} h "
          f"for the 3,947 test questions (+ ~0.3 h loading)")

    # --- 4) Held-out report: do tiles help the fine-tuned 31B, and the Stage-2 routing table
    if SPLIT == "heldout":
        from math import comb
        from scipy.optimize import minimize, minimize_scalar

        y = np.array([LETTERS.index(ROW[i]["answer"]) for i in IDS])

        def lsm(L):
            L = L - L.max(1, keepdims=True)
            return L - np.log(np.exp(L).sum(1, keepdims=True))

        def mcn(a, b):
            f, br = int((~a & b).sum()), int((a & ~b).sum())
            n = f + br
            return f, br, (1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(f, br) + 1)) / 2 ** n))

        def fit_stack(Xs, yy):
            Ts = [minimize_scalar(lambda t, X=X: -lsm(X / t)[np.arange(len(yy)), yy].mean(), bounds=(.05, 50),
                                  method="bounded").x for X in Xs]
            C = [lsm(X / t) for X, t in zip(Xs, Ts)]
            k = len(C)
            f = lambda th: -lsm(sum(th[i] * C[i] for i in range(k)) + np.r_[0, th[k:]])[np.arange(len(yy)), yy].mean()
            th = minimize(f, np.r_[np.full(k, 1 / k), np.zeros(4)], method="L-BFGS-B",
                          bounds=[(0, None)] * k + [(None, None)] * 4).x
            return lambda Xn: lsm(sum(th[i] * lsm(X / t) for i, (X, t) in enumerate(zip(Xn, Ts))) + np.r_[0, th[k:]])

        def oof(Xs, seeds=10):
            out = np.zeros((N, 5))
            for s in range(seeds):
                for tr, te in StratifiedKFold(5, shuffle=True, random_state=s).split(np.zeros(N), y):
                    out[te] += fit_stack([X[tr] for X in Xs], y[tr])([X[te] for X in Xs])
            return out

        def read_run(path, views=None):
            z = np.load(path, allow_pickle=False)
            nm = {os.path.basename(n[:-4] if n.endswith(".npy") else n): n for n in z.files}
            p = {str(i): k for k, i in enumerate(z[nm["ids"]])}
            if any(i not in p for i in IDS):
                return None
            P = np.asarray(z[nm["probs"]], float)
            P = (P[:, None] if P.ndim == 2 else P)[[p[i] for i in IDS]][:, :views]
            return lsm(np.log(np.clip(P, 1e-9, 1)).mean(1))

        ok_b, ok_t = Lb.argmax(1) == y, Lt.argmax(1) == y
        e = np.zeros(N, bool)
        e[esc] = True
        f, b, p = mcn(ok_b, ok_t)
        TILES_FIXED, TILES_BROKEN = f, b
        print(f"\nfine-tuned 31B on {N} held-out questions: first look {ok_b.mean():.4f} → with tiles on the hardest "
              f"{N_ESC} {ok_t.mean():.4f} (fixed {f}, broken {b}, p={p:.2f})")
        print(f"   on those {N_ESC}: first look {ok_b[e].mean():.4f} → tiles {ok_t[e].mean():.4f}")
        fb = find("gemma4-31b-tiled__train__*.npz")
        if fb is not None and (Lbase := read_run(fb)) is not None:
            print(f"teammate's base 31B tiled (+text tie-break): {np.mean(Lbase.argmax(1) == y):.4f}")
            print(f"   stack base tiled + fine-tuned tiled: {np.mean(oof([Lbase, Lt]).argmax(1) == y):.4f} "
                  "(leaderboard only: Stage 2 cannot run both)")
        fq = next((f for pat in QWEN_HELDOUT if (f := find(pat)) is not None), None)
        Lq = read_run(fq, QWEN_ORDERS) if fq is not None else None
        if Lq is None:
            print("\nno Qwen held-out file attached: routing table skipped")
        else:
            print(f"\nStage-2 routing ({STAGE2['n']:,} questions, {STAGE2['budget_h']:g} h, Qwen {QWEN_ORDERS} option orders "
                  f"from {fq.name}: alone {np.mean(Lq.argmax(1) == y):.4f})")
            st_b, st_t = oof([Lb, Lq]), oof([Lt, Lq])
            qm = np.sort(Lq, 1)
            qmar = qm[:, -1] - qm[:, -2]
            ref = st_t.argmax(1) == y
            print(f"   reference — both models on ALL questions, tiles on the hardest 30%: {ref.mean():.4f} "
                  f"({(QWEN_ORDERS * STAGE2['qwen_secs'] + SEC_BASE + .3 * SEC_TILE) * STAGE2['n'] / 3600 + STAGE2['overhead_h']:.1f} h)")
            rows = []
            for share in (.3, .4, .5, .6, .7, .8, 1.0):
                routed = np.argsort(qmar)[:int(round(share * N))]
                for tile_share in (0, .1, .2, .3):
                    if tile_share > share:
                        continue
                    k = int(round(tile_share * N))
                    til = routed[np.argsort(margin[routed])[:k]]
                    til = til[e[til]]                       # tiles exist only for the measured hardest 30%
                    fin = Lq.argmax(1).copy()
                    fin[routed] = st_b[routed].argmax(1)
                    fin[til] = st_t[til].argmax(1)
                    h = (QWEN_ORDERS * STAGE2["qwen_secs"] + share * SEC_BASE + tile_share * SEC_TILE) * STAGE2["n"] / 3600 \
                        + STAGE2["overhead_h"]
                    f, b, p = mcn(ref, fin == y)
                    rows.append(dict(qwen_first="yes", fine_tuned_31b_sees=f"{share:.0%}", tiles=f"{tile_share:.0%}",
                                     held_out=round(np.mean(fin == y), 4), vs_all=f"+{f}/-{b}", hours=round(h, 1),
                                     fits=h <= STAGE2["budget_h"]))
            tab = pd.DataFrame(rows)
            tab.to_csv(OUTPUT / "stage2_routing_ft31.csv", index=False)
            print(tab[tab.fits].sort_values(["held_out", "hours"], ascending=[False, True]).head(12).to_string(index=False))
            print("   (vs_all: questions fixed/broken compared with the reference; a plan that fits and is within ~3 questions"
                  " of the reference is as good as running both models on everything)")
    print(f"\ndone at {hours():.2f} h")
    return dict(tiles_fixed=TILES_FIXED, tiles_broken=TILES_BROKEN)


# %% Go: held-out first (decides whether the test set gets tiles), then the test set
result = None
for split in SPLITS:
    tiles = True
    if split == "test" and TILES_ON_TEST == "auto" and result is not None:
        tiles = result["tiles_fixed"] > result["tiles_broken"]
        print(f"\ntiles on held-out: fixed {result['tiles_fixed']}, broken {result['tiles_broken']} → "
              f"{'tiling' if tiles else 'NOT tiling'} the test set")
    elif split == "test" and TILES_ON_TEST in (True, False):
        tiles = TILES_ON_TEST
    result = run(split, do_tiles=tiles)
print(f"\nall done at {hours():.2f} h")
