#!/usr/bin/env python3
"""Fine-tune Qwen3.5-9B with DoRA (4-bit base) on ONE RTX 3080 for Onneshon (Bangla cultural VQA, A-E).

Same task setup as the teammate's `vqa_finetune.py` (0.7315 on fold 0), so results compare directly:
  * same 5-fold split (StratifiedKFold(5, shuffle=True, random_state=42) on the answer letter, file order);
    fold 0 (596 questions) is held out;
  * same scoring: next-token log-probs of the letters right after the prompt ("A" and " A" merged);
  * same prompt ("bn", NFC-normalised text), options reshuffled every time a question is seen,
    optional distillation from the 26B's answers (same .npz format);
  * same output .npz format, so his vqa_analyze.py stacker reads these results unchanged.

What is different (the reasons it may beat him):
  * DoRA instead of LoRA (weight-decomposed: trains each weight's magnitude separately from its direction).
  * bf16 instead of fp16 (the 3080 is Ampere): no overflow, no loss scaling.
  * Label smoothing 0.05 (optional) and per-epoch held-out checks with 2 option orders (identity + reversed);
    the best epoch is reported, and every epoch's adapter is kept.
  * External training questions can be mixed in (--extra_jsonl), e.g. BanglaVerse converted to 5 options.
  * Memory savers for a 10 GB card: the 2 GB output layer is cut down to the letter rows (only those are ever
    read) and the 2 GB input embedding table is kept in CPU RAM. Both are checked against the untouched model
    on one question before training starts.
  * Mid-epoch checkpoints (every --ckpt_minutes): a crash or reboot loses at most that much work.

Usage (Linux or WSL2 recommended: the fast linear-attention kernels need Triton):
  pip install -U "transformers>=5.17" accelerate "bitsandbytes>=0.45" "peft>=0.17" scikit-learn pillow flash-linear-attention
  # 1) honest run: train on folds 1-4, score fold 0 after every epoch  (~compare with 0.7315)
  python qwen9b_dora_3080.py --mode holdout --data_dir /path/to/competition --epochs 3
  # 2) final run: train on all of train for the best epoch count, then score the test set
  python qwen9b_dora_3080.py --mode full --data_dir /path/to/competition --epochs 3
  # distillation, as the teammate did:  --teacher_npz preds/gemma4-26b-a4b__train__bnsys__id__s0of1.npz
  # quick code check on any machine: --limit_train 16 --limit_eval 8 --epochs 1
Outputs (in --out_dir): <key>__train__bn__id__s0of1.npz / ...__rev__... (held-out), <key>__test__... (test),
adapters in --work_dir (adapter_<mode>_e<k>/), history.json.
"""
import argparse
import json
import math
import os
import re
import sys
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor

import numpy as np

LETTERS = "ABCDE"
PROMPTS = {  # identical to the teammate's vqa_score.py
    "bn": dict(system=None, opt="{L}. {x}",
               user=("নিচের ছবিটি দেখে প্রশ্নের সঠিক উত্তর বেছে নিন।\n\n"
                     "প্রশ্ন: {q}\n\n{opts}\n\n"
                     "শুধু সঠিক বিকল্পের অক্ষরটি (A, B, C, D অথবা E) লিখুন।")),
    "bnsys": dict(opt="{L}) {x}",
                  system=("আপনি বাংলাদেশের সংস্কৃতি, সংবাদচিত্র, দৈনন্দিন জীবন, ইতিহাস এবং ছবি বিশ্লেষণে দক্ষ একজন সহায়ক। "
                          "ছবিটি মনোযোগ দিয়ে দেখুন, ছবিতে কোনো বাংলা বা ইংরেজি লেখা বা সাইনবোর্ড থাকলে তা পড়ুন এবং "
                          "পাঁচটি বিকল্পের (A, B, C, D, E) মধ্য থেকে শুধুমাত্র সঠিক উত্তরটির ইংরেজি অক্ষরটি (A, B, C, D বা E) নির্বাচন করুন।"),
                  user=("প্রশ্ন: {q}\n\nবিকল্পসমূহ:\n{opts}\n\n"
                        "শুধুমাত্র সঠিক বিকল্পের ইংরেজি অক্ষরটি (A, B, C, D, বা E) লিখুন:")),
}
IDENTITY, REVERSED = (0, 1, 2, 3, 4), (4, 3, 2, 1, 0)


# ------------------------------------------------------------------------------------------------ data
def norm(s):
    s = unicodedata.normalize("NFC", str(s)).replace("​", "").replace("\xa0", " ")
    return re.sub(r"\s+", " ", s).strip()


def _first(r, keys):
    for k in keys:
        if r.get(k) not in (None, "", []):
            return r[k]
    return None


def _answer_index(a, opts):
    """Answer given as a letter ("C"), a 0-based index (2) or the option text itself."""
    if a is None:
        return None
    if isinstance(a, (int, np.integer)) and not isinstance(a, bool):
        return int(a) if 0 <= a < len(opts) else None
    a = norm(a)
    if len(a) == 1 and a.upper() in LETTERS:
        return LETTERS.index(a.upper())
    if a.isdigit():
        return int(a) if int(a) < len(opts) else None
    return opts.index(a) if a in opts else None


def _find_image(img, image_root):
    """Use the path as given, else look for the same file name under image_root (fixes paths from another machine)."""
    if not img:
        return None
    img = str(img).replace("\\", "/")
    cands = [img] if os.path.isabs(img) else [os.path.join(image_root, img)]
    base = os.path.basename(img)
    cands += [os.path.join(image_root, base), os.path.join(image_root, "images", base)]
    for c in cands:
        if os.path.exists(c):
            return c
    return cands[0]


def load_rows(path, image_root, prefix=""):
    """Competition .jsonl; also accepts other field names (question/options/choices, answer as letter, index or text)."""
    rows = []
    with open(path, encoding="utf-8") as fh:
        for n, line in enumerate(fh):
            if not line.strip():
                continue
            r = json.loads(line)
            opts = _first(r, ["options_bn", "options", "choices", "options_list"])
            if isinstance(opts, str):
                opts = json.loads(opts) if opts.strip().startswith("[") else [o for o in opts.split("\n") if o.strip()]
            if isinstance(opts, dict):
                opts = [opts[k] for k in sorted(opts)]
            r["opts"] = [re.sub(r"^\(?[A-Ea-e][\).:]\s+", "", norm(x)) for x in (opts or [])]
            r["q"] = norm(_first(r, ["question_bn", "question", "q"]) or "")
            r["y"] = _answer_index(_first(r, ["answer", "answer_letter", "label", "answer_idx", "answer_index",
                                             "correct", "answer_bn", "answer_text"]), r["opts"])
            r["id"] = prefix + str(_first(r, ["id", "qid", "question_id"]) or f"row{n}")
            r["img_path"] = _find_image(_first(r, ["image", "image_path", "img", "image_file", "file_name"]), image_root)
            rows.append(r)
    return rows


def dhash(path, size=8):
    from PIL import Image
    with Image.open(path) as im:
        im.draft("L", (64, 64))  # fast JPEG decode at low resolution
        g = im.convert("L").resize((size + 1, size), Image.BILINEAR)
    a = np.asarray(g, dtype=np.int16)
    bits = (a[:, 1:] > a[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def drop_leaks(extra, comp_rows, max_bits=6):
    """Drop extra questions whose image looks like a competition image (dHash within max_bits) or whose question
    text equals a competition question: they would leak held-out/test content into training."""
    from concurrent.futures import ThreadPoolExecutor as TPE

    def safe(p):
        try:
            return dhash(p)
        except Exception:
            return None
    with TPE(8) as pool:
        ch = [h for h in pool.map(safe, [r["img_path"] for r in comp_rows]) if h is not None]
        eh = list(pool.map(safe, [r["img_path"] for r in extra]))
    C = np.array(ch, dtype=np.uint64)
    comp_q = {r["q"] for r in comp_rows}
    keep, n_img, n_q, n_missing = [], 0, 0, 0
    for r, h in zip(extra, eh):
        if h is None:
            n_missing += 1
            continue
        x = np.bitwise_xor(C, np.uint64(h))
        dist = np.unpackbits(x.view(np.uint8).reshape(-1, 8), axis=1).sum(1) if len(C) else np.array([99])
        if dist.min() <= max_bits:
            n_img += 1
        elif r["q"] in comp_q:
            n_q += 1
        else:
            keep.append(r)
    print(f"[extra] leak guard: dropped {n_img} with a near-identical competition image, {n_q} with an identical "
          f"competition question, {n_missing} with a missing/unreadable image; kept {len(keep)}", flush=True)
    return keep


def folds_for(rows, k=5, seed=42):
    """The teammate's split, exactly: fold 0 = the same 596 questions."""
    from sklearn.model_selection import StratifiedKFold
    y = np.array([r["y"] for r in rows])
    f = np.zeros(len(rows), int)
    for i, (_, va) in enumerate(StratifiedKFold(k, shuffle=True, random_state=seed).split(np.zeros(len(y)), y)):
        f[va] = i
    return f


def load_image(path, max_pixels):
    from PIL import Image, ImageOps
    with Image.open(path) as im0:
        im0.seek(0)
        im = ImageOps.exif_transpose(im0)
        if im.mode in ("RGBA", "LA", "PA") or (im.mode == "P" and "transparency" in im.info):
            im = im.convert("RGBA")
            bg = Image.new("RGB", im.size, (255, 255, 255))
            bg.paste(im, mask=im.split()[-1])
            im = bg
        else:
            im = im.convert("RGB")
    w, h = im.size
    if max_pixels and w * h > max_pixels:
        s = (max_pixels / (w * h)) ** 0.5
        im = im.resize((max(1, round(w * s)), max(1, round(h * s))), Image.LANCZOS)
    if min(im.size) < 32:
        im = im.resize((max(32, im.size[0]), max(32, im.size[1])))
    return im


def build_prompt(q, opts, perm, key):
    p = PROMPTS[key]
    block = "\n".join(p["opt"].format(L=L, x=opts[j]) for L, j in zip(LETTERS, perm))
    return p["system"], p["user"].format(q=q, opts=block)


def read_pred_file(path):
    """ids + probs from a run file: a plain .npz, or a download .zip that holds the .npz (or its .npy files)
    inside, possibly in a sub-folder."""
    import io
    import zipfile
    try:
        z = np.load(path, allow_pickle=False)
        if "probs" in z.files and "ids" in z.files:
            return {"ids": z["ids"], "probs": z["probs"]}
    except (ValueError, OSError):
        pass
    with zipfile.ZipFile(path) as zf:
        names = zf.namelist()
        inner = sorted(n for n in names if n.endswith(".npz"))
        if inner:
            parts = [np.load(io.BytesIO(zf.read(n)), allow_pickle=False) for n in inner]
            print(f"[teacher] {os.path.basename(path)}: reading {inner}", flush=True)
            return {"ids": np.concatenate([q["ids"] for q in parts]),
                    "probs": np.concatenate([q["probs"] for q in parts])}
        pr = [n for n in names if n.endswith("probs.npy")]
        if pr:
            pre = pr[0][:-len("probs.npy")]
            if pre + "ids.npy" in names:
                ids = np.load(io.BytesIO(zf.read(pre + "ids.npy")), allow_pickle=True)
                return {"ids": np.asarray(ids).astype(str),
                        "probs": np.load(io.BytesIO(zf.read(pr[0])), allow_pickle=False)}
    raise SystemExit(f"{path}: no ids/probs found. Contents: {names[:20]}")


def load_teacher(specs, default_T, labels):
    """specs: "file.npz" or "file.npz:T" or "file.npz:auto" (T fitted to the labels the file covers).
    Later files win where they overlap."""
    out = {}
    for spec in specs:
        path, _, t = spec.rpartition(":") if re.search(r":(auto|[0-9.]+)$", spec) else (spec, "", "")
        z = read_pred_file(path)
        P0 = z["probs"].mean(1).astype(np.float64) + 1e-12
        P0 /= P0.sum(1, keepdims=True)
        ids = list(map(str, z["ids"]))
        if t == "auto":
            have = [k for k, i in enumerate(ids) if labels.get(i) is not None]
            y = np.array([labels[ids[k]] for k in have])
            grid = np.exp(np.linspace(np.log(0.5), np.log(20), 60))

            def nll(T):
                Q = P0[have] ** (1 / T)
                Q /= Q.sum(1, keepdims=True)
                return -np.log(Q[np.arange(len(y)), y]).mean()
            T = float(min(grid, key=nll))
        else:
            T = float(t) if t else default_T
        P = P0 ** (1.0 / T)
        P /= P.sum(1, keepdims=True)
        print(f"[teacher] {os.path.basename(path)}: {len(ids)} questions, T={T:.2f}", flush=True)
        out.update(dict(zip(ids, P)))
    return out


def save_run(path, rec, meta):
    """Same .npz layout as the teammate's vqa_score.save()."""
    tmp = path + ".tmp.npz"
    np.savez(tmp, ids=np.array(rec["ids"]), probs=np.array(rec["probs"], dtype=np.float32),
             mass=np.array(rec["mass"], dtype=np.float32), ntok=np.array(rec["ntok"], dtype=np.int32),
             secs=np.array(rec["secs"], dtype=np.float32), nan=np.array(rec["nan"], dtype=bool),
             meta=np.array(json.dumps(meta, ensure_ascii=False)))
    os.replace(tmp, path)


# ------------------------------------------------------------------------------------------------ model
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["holdout", "full", "score"], required=True,
                    help="holdout: train folds 1-4, score fold 0 each epoch | full: train all, score test | "
                         "score: only score (--adapter) the held-out fold and/or test")
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--model_id", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--key", default="qwen3.5-9b-dora")
    ap.add_argument("--out_dir", default="preds")
    ap.add_argument("--work_dir", default="ft_work")
    ap.add_argument("--holdout_fold", type=int, default=0)
    ap.add_argument("--prompt", default="bn", choices=list(PROMPTS))
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--adapter_type", default="dora", choices=["dora", "lora"])
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--weight_decay", type=float, default=0.0)
    ap.add_argument("--label_smoothing", type=float, default=0.05)
    ap.add_argument("--max_pixels", type=int, default=401_408, help="teammate: 401408; try 655360 on a 12 GB card")
    ap.add_argument("--teacher_npz", default="", help="comma-separated teacher runs (.npz), each optionally :T or "
                    ":auto (fit T on its labelled questions); later files win where they overlap")
    ap.add_argument("--teacher_T", type=float, default=4.43)
    ap.add_argument("--kd_alpha", type=float, default=0.3)
    ap.add_argument("--extra_jsonl", default="", help="extra 5-option training questions (never evaluated on)")
    ap.add_argument("--extra_image_root", default="", help="folder that relative image paths in --extra_jsonl use")
    ap.add_argument("--leak_guard", type=int, default=1, help="drop extra questions that match competition images/questions")
    ap.add_argument("--extra_max", type=int, default=0, help="use at most this many extra questions (random subset)")
    ap.add_argument("--extra_per_epoch", type=int, default=0,
                    help="use this many extra questions per epoch, a different slice each epoch (0 = all, every epoch)")
    ap.add_argument("--adapter", default="", help="adapter folder to start from / to score (--mode score)")
    ap.add_argument("--score_splits", default="holdout,test", help="--mode score: which to score")
    ap.add_argument("--eval_rev", type=int, default=1, help="also score with reversed option order (2-view)")
    ap.add_argument("--eval_perms", default="", help="scoring option orders instead of identity+reversed: 'rot5' "
                    "(the 5 cyclic shifts) or a comma list like 01234,43210")
    ap.add_argument("--quant", default="nf4", choices=["nf4", "none"], help="none: only for tiny test models")
    ap.add_argument("--slim_lm_head", type=int, default=1, help="keep only the letter rows of the output layer")
    ap.add_argument("--embed_on_cpu", default="auto", choices=["auto", "1", "0"],
                    help="keep the input embedding table in CPU RAM (auto: if the GPU has < 14 GB)")
    ap.add_argument("--ckpt_minutes", type=float, default=30)
    ap.add_argument("--rollback_epoch", type=int, default=0,
                    help="resume from the adapter saved at the end of this epoch (restarts the next epoch from "
                         "question 0 with a fresh optimizer); use if the mid-epoch checkpoint is suspect")
    ap.add_argument("--linear_kernel", default="pip", choices=["pip", "hub", "torch"],
                    help="kernel for the linear-attention layers: pip (flash-linear-attention package, else PyTorch), "
                         "hub (download from the HF hub), torch (plain PyTorch; slowest, use if the others crash)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit_train", type=int, default=0)
    ap.add_argument("--limit_eval", type=int, default=0)
    ap.add_argument("--log_every", type=int, default=25)
    args = ap.parse_args()

    stop = {"req": False, "n": 0}  # clean-stop request (Ctrl+C / STOP file), see "clean stop" below
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    # Qwen3.5's linear-attention layers: "pip" = the installed flash-linear-attention package (hub download off),
    # "hub" = kernel downloaded from the Hugging Face hub, "torch" = plain PyTorch (slowest, always works)
    if args.linear_kernel != "hub":
        os.environ["USE_HUB_KERNELS"] = "0"
    if args.linear_kernel == "torch":
        sys.modules["fla"] = None  # makes `import fla` fail, so transformers uses its PyTorch version
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    import torch
    import torch.nn.functional as F
    import transformers
    from peft import LoraConfig, PeftModel, get_peft_model, set_peft_model_state_dict
    from peft.utils import get_peft_model_state_dict
    from transformers import AutoProcessor

    torch.manual_seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.work_dir, exist_ok=True)
    cuda = torch.cuda.is_available()
    dev = torch.device("cuda:0" if cuda else "cpu")
    DT = (torch.bfloat16 if cuda and torch.cuda.is_bf16_supported() else torch.float16) if cuda else torch.float32
    tag = args.mode + (f"_fold{args.holdout_fold}" if args.mode == "holdout" else "")
    if cuda:
        gpu_gb = torch.cuda.get_device_properties(0).total_memory / 2**30
        print(f"[gpu] {torch.cuda.get_device_name(0)} {gpu_gb:.1f} GB | compute dtype {DT}", flush=True)
    else:
        gpu_gb = 0.0
        print("[gpu] none: running on CPU (only sensible for tiny test models)", flush=True)

    # ---------------- data
    train_rows = load_rows(os.path.join(args.data_dir, "train.jsonl"), args.data_dir)
    test_rows = load_rows(os.path.join(args.data_dir, "test.jsonl"), args.data_dir)
    fold = folds_for(train_rows)
    hold_rows = [r for r, f in zip(train_rows, fold) if f == args.holdout_fold]
    fit_rows = [r for r, f in zip(train_rows, fold) if f != args.holdout_fold] if args.mode == "holdout" else train_rows
    extra = []
    if args.extra_jsonl:
        extra = load_rows(args.extra_jsonl, args.extra_image_root or os.path.dirname(os.path.abspath(args.extra_jsonl)),
                          prefix="ext_")
        bad_shape = sum(r["y"] is None or len(r["opts"]) != 5 for r in extra)
        extra = [r for r in extra if r["y"] is not None and len(r["opts"]) == 5]
        seen, uniq = set(), []
        for r in extra:  # same image + question + options (in any order) = duplicate
            k = (os.path.basename(str(r["img_path"])), r["q"], tuple(sorted(r["opts"])))
            if k not in seen:
                seen.add(k)
                uniq.append(r)
        if len(uniq) < len(extra):
            print(f"[extra] removed {len(extra) - len(uniq)} duplicate questions", flush=True)
        extra = uniq
        print(f"[extra] {len(extra)} usable questions in {args.extra_jsonl} ({bad_shape} skipped: not 5 options or no "
              f"recognisable answer)", flush=True)
        if extra:
            r0 = extra[0]
            print(f"[extra] first: {r0['q'][:80]} | options {r0['opts']} | answer {LETTERS[r0['y']]} | {r0['img_path']}",
                  flush=True)
        if args.leak_guard and extra:
            extra = drop_leaks(extra, train_rows + test_rows)
        if args.extra_max:
            extra = [extra[i] for i in np.random.default_rng(1).permutation(len(extra))[:args.extra_max]]
        extra = [extra[i] for i in np.random.default_rng(1).permutation(len(extra))]  # fixed shuffle
        per = min(args.extra_per_epoch, len(extra)) if args.extra_per_epoch else len(extra)
        print(f"[data] + {len(extra)} extra training questions, {per} of them per epoch"
              + (" (a different slice each epoch)" if per < len(extra) else ""), flush=True)
    elif args.limit_train:
        fit_rows = fit_rows[:args.limit_train]
    comp_fit = fit_rows[:args.limit_train or None]
    n_extra = (min(args.extra_per_epoch, len(extra)) if args.extra_per_epoch else len(extra)) if extra else 0

    def epoch_rows(epoch):
        """All competition training questions + this epoch's slice of the extra questions."""
        if not n_extra:
            return comp_fit
        start = (epoch * n_extra) % len(extra)
        return comp_fit + [extra[(start + k) % len(extra)] for k in range(n_extra)]
    fit_rows = epoch_rows(0)
    if args.limit_eval:
        hold_rows, test_rows = hold_rows[:args.limit_eval], test_rows[:args.limit_eval]
    labels = {r["id"]: r["y"] for r in train_rows}
    teacher = load_teacher([p for p in args.teacher_npz.split(",") if p], args.teacher_T, labels) if args.teacher_npz else {}
    kd_alpha = args.kd_alpha if teacher else 0.0
    if teacher:
        cover = np.mean([r["id"] in teacher for r in comp_fit])
        print(f"[teacher] soft targets cover {cover:.1%} of the competition training questions (extra questions have "
              f"no teacher and train on their answer key), weight {kd_alpha}", flush=True)
        if cover < 0.9:
            print("[teacher] WARNING: the teacher file(s) miss many of the competition questions being trained on. A teacher "
                  "needs predictions for the competition TRAINING questions (in holdout mode: folds other than the held-out one).",
                  flush=True)
    print(f"[data] mode={args.mode} | train {len(fit_rows)} | held-out fold {args.holdout_fold}: {len(hold_rows)} "
          f"| test {len(test_rows)} | epochs {args.epochs}", flush=True)

    # ---------------- model
    t_load = time.time()
    kw = dict(dtype=DT, attn_implementation="sdpa", low_cpu_mem_usage=True, device_map={"": 0} if cuda else None)
    if args.quant == "nf4":
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=DT,
            # keep the vision tower, projector and output layer unquantized. Newer transformers match these names
            # from the start of the module path ("model.visual..." does not match "visual"), hence the ".*" forms.
            llm_int8_skip_modules=["visual", "vision_tower", "vision_model", "multi_modal_projector", "lm_head",
                                   ".*visual", ".*vision_tower", ".*vision_model", ".*multi_modal_projector",
                                   ".*lm_head"])
    model = None
    for name in ("AutoModelForImageTextToText", "AutoModelForMultimodalLM"):
        cls = getattr(transformers, name, None)
        if cls is None:
            continue
        try:
            model = cls.from_pretrained(args.model_id, **kw)
            break
        except (ValueError, KeyError, TypeError) as e:
            err = e
    if model is None:
        raise RuntimeError(f"could not load {args.model_id}: {err}")
    proc = AutoProcessor.from_pretrained(args.model_id)
    tok = proc.tokenizer
    letter_ids = []
    for L in LETTERS:
        ids = {int(t[0]) for s in (L, " " + L) for t in [tok.encode(s, add_special_tokens=False)] if len(t) == 1}
        assert ids, f"letter {L} is not a single token"
        letter_ids.append(sorted(ids))
    model.config.use_cache = False
    q_vis = [n for n, m in model.named_modules() if "visual" in n and type(m).__name__.startswith("Linear4bit")]
    if q_vis:
        print(f"[warn] {len(q_vis)} vision layers were quantized to 4-bit (e.g. {q_vis[0]})", flush=True)
    print(f"[load] {args.model_id} in {time.time() - t_load:.0f}s | footprint "
          f"{model.get_memory_footprint() / 2**30:.2f} GB | letter ids {letter_ids}", flush=True)

    def prepare(row, perm):
        img = load_image(row["img_path"], args.max_pixels)
        system, text = build_prompt(row["q"], row["opts"], perm, args.prompt)
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text}]}]
        if system:
            msgs.insert(0, {"role": "system", "content": [{"type": "text", "text": system}]})
        s = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        return proc(text=[s], images=[img], return_tensors="pt")

    def to_dev(x):
        return {k: (v.to(dev).to(DT) if v.is_floating_point() else v.to(dev)) if hasattr(v, "to") else v
                for k, v in x.items()}

    LID = [list(ids) for ids in letter_ids]  # positions in the output layer (remapped if it is slimmed)

    def letter_logits(x):
        lg = model(**x, use_cache=False, logits_to_keep=1).logits[0, -1].float()
        return torch.stack([torch.logsumexp(lg[ids], 0) for ids in LID])

    # ---------------- memory savers (checked against the untouched model on one question)
    probe_x = to_dev(prepare(train_rows[0], IDENTITY))
    with torch.inference_mode():
        ref = letter_logits(probe_x).cpu()
    if args.slim_lm_head:
        head = model.get_output_embeddings()
        flat = sorted({i for ids in letter_ids for i in ids})
        small = torch.nn.Linear(head.weight.shape[1], len(flat), bias=False, device=head.weight.device,
                                dtype=head.weight.dtype)
        with torch.no_grad():
            small.weight.copy_(head.weight[flat])
        small.weight.requires_grad_(False)
        model.set_output_embeddings(small)
        LID = [[flat.index(i) for i in ids] for ids in letter_ids]
        del head
    use_cpu_embed = args.embed_on_cpu == "1" or (args.embed_on_cpu == "auto" and cuda and gpu_gb < 14)
    if use_cpu_embed:
        class CPUEmbedding(torch.nn.Module):
            """Embedding lookup in CPU RAM; only the few looked-up rows travel to the GPU."""
            def __init__(self, weight):
                super().__init__()
                self._w = weight.detach().to("cpu")
                self.num_embeddings, self.embedding_dim = self._w.shape
                self.padding_idx = None

            @property
            def weight(self):
                return self._w

            def forward(self, ids):
                return F.embedding(ids.to("cpu"), self._w).to(dev)

        emb = model.get_input_embeddings()
        model.set_input_embeddings(CPUEmbedding(emb.weight))
        del emb
    if cuda:
        torch.cuda.empty_cache()
    with torch.inference_mode():
        new = letter_logits(probe_x).cpu()
    gap = float((torch.log_softmax(new, 0) - torch.log_softmax(ref, 0)).abs().max())
    print(f"[slim] output layer {'cut to letter rows' if args.slim_lm_head else 'unchanged'} | embeddings "
          f"{'in CPU RAM' if use_cpu_embed else 'on GPU'} | check vs untouched model: max log-prob gap {gap:.4f}"
          + (f" | GPU now {torch.cuda.memory_allocated() / 2**30:.2f} GB" if cuda else ""), flush=True)
    assert gap < 0.05, "memory savers changed the model's answers; rerun with --slim_lm_head 0 --embed_on_cpu 0"
    del probe_x

    # ---------------- adapter
    def lora_targets():
        names = []
        for n, m in model.named_modules():
            cls = type(m).__name__
            if not (cls == "Linear" or cls.startswith("Linear4bit")):
                continue
            low = n.lower()
            if any(s in low for s in ("visual", "vision", "lm_head", "mtp", "merger", "multi_modal_projector")):
                continue
            names.append(n)
        if any("language_model" in n for n in names):
            names = [n for n in names if "language_model" in n]
        return names

    if args.mode != "score":
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if args.adapter:
        model = PeftModel.from_pretrained(model, args.adapter, is_trainable=args.mode != "score")
        lb = [p for n, p in model.named_parameters() if "lora_B" in n]
        live = sum(int(p.detach().abs().sum().item() > 0) for p in lb)
        print(f"[adapter] loaded {args.adapter}: {live} of {len(lb)} lora_B weights non-zero", flush=True)
        if args.mode == "score" and live == 0:
            raise SystemExit("[adapter] every lora_B weight is zero: the adapter's layer names did not match this "
                             "model, so it would score the BASE model. Stopping.")
    else:
        targets = lora_targets()
        print(f"[adapter] {args.adapter_type.upper()} r={args.rank} on {len(targets)} language-model layers "
              f"({sorted({t.rsplit('.', 1)[-1] for t in targets})})", flush=True)
        model = get_peft_model(model, LoraConfig(r=args.rank, lora_alpha=args.alpha, lora_dropout=args.dropout,
                                                 target_modules=targets, bias="none",
                                                 use_dora=args.adapter_type == "dora"))
    trainable = [p for p in model.parameters() if p.requires_grad]
    for p in trainable:
        p.data = p.data.float()
    print(f"[adapter] trainable {sum(p.numel() for p in trainable) / 1e6:.1f}M parameters", flush=True)

    # ---------------- scoring (identity [+ reversed] option order)
    def prefetch(jobs, depth=4):
        with ThreadPoolExecutor(max_workers=3) as pool:
            futs = {j: pool.submit(prepare, *jobs[j]) for j in range(min(depth, len(jobs)))}
            for j in range(len(jobs)):
                try:
                    x, err = futs.pop(j).result(), None
                except Exception as e:  # unreadable image etc.
                    x, err = None, e
                if j + depth < len(jobs):
                    futs[j + depth] = pool.submit(prepare, *jobs[j + depth])
                yield j, x, err

    def score(rows, label):
        if args.eval_perms == "rot5":
            perms = [tuple((i + k) % 5 for i in range(5)) for k in range(5)]
        elif args.eval_perms:
            perms = [tuple(int(c) for c in p) for p in args.eval_perms.split(",")]
        else:
            perms = [IDENTITY, REVERSED] if args.eval_rev else [IDENTITY]
        model.eval()
        P = np.full((len(rows), len(perms), 5), 0.2, np.float32)
        bad = np.zeros((len(rows), len(perms)), bool)
        secs = np.zeros(len(rows), np.float32)
        ntok = np.zeros(len(rows), np.int32)
        jobs = [(r, p) for r in rows for p in perms]
        t0 = time.time()
        for j, x, err in prefetch(jobs):
            i, k = divmod(j, len(perms))
            t1 = time.time()
            if err is None:
                try:
                    with torch.inference_mode():
                        p_slot = torch.softmax(letter_logits(to_dev(x)), 0).cpu().numpy()
                    if np.isfinite(p_slot).all():
                        P[i, k, list(perms[k])] = p_slot  # slot s shows original option perms[k][s]
                    else:
                        bad[i, k] = True
                    ntok[i] = int(x["input_ids"].shape[1])
                except RuntimeError as e:
                    bad[i, k] = True
                    print(f"[warn] scoring {rows[i]['id']}: {str(e).splitlines()[0][:120]}", flush=True)
                    if cuda:
                        torch.cuda.empty_cache()
            else:
                bad[i, k] = True
            secs[i] += time.time() - t1
            if stop["req"]:
                print(f"[stop] scoring ({label}) interrupted; it re-runs when you start the same command again",
                      flush=True)
                raise SystemExit(0)
            if (j + 1) % 400 == 0:
                print(f"[score {label}] {j + 1}/{len(jobs)} | {(time.time() - t0) / (j + 1):.2f} s per pass", flush=True)
        model.train()
        return dict(ids=[r["id"] for r in rows], P=P, bad=bad, secs=secs, ntok=ntok, perms=perms)

    def accuracy(P, rows):
        y = np.array([r["y"] for r in rows])
        return float((P.argmax(-1) == y).mean())

    def write_runs(rec, split, history):
        for name, ks in (("id", [0]), ("rev", list(range(len(rec["perms"]))))):
            if name == "rev" and len(ks) < 2:
                continue
            meta = dict(vars(args), key=args.key, split=split, prompt=args.prompt, perms=name, num_shards=1, shard=0,
                        procs_per_session=1, history=history, perm_list=[list(rec["perms"][k]) for k in ks],
                        median_secs_per_item=float(np.median(rec["secs"])) if len(rec["secs"]) else float("nan"),
                        wall_secs_per_item=float(np.mean(rec["secs"])) if len(rec["secs"]) else float("nan"))
            run = dict(ids=rec["ids"], probs=rec["P"][:, ks], mass=np.full((len(rec["ids"]), len(ks)), np.nan),
                       ntok=rec["ntok"], secs=rec["secs"], nan=rec["bad"][:, ks])
            path = os.path.join(args.out_dir, f"{args.key}__{split}__{args.prompt}__{name}__s0of1.npz")
            save_run(path, run, meta)
            print(f"[saved] {path}", flush=True)

    if args.mode == "score":
        for split in args.score_splits.split(","):
            rows = hold_rows if split == "holdout" else test_rows
            rec = score(rows, split)
            if split == "holdout":
                print(f"[held-out] identity {accuracy(rec['P'][:, 0], rows):.4f} | "
                      f"2-view {accuracy(np.log(rec['P'] + 1e-9).mean(1), rows):.4f}", flush=True)
            write_runs(rec, "train" if split == "holdout" else "test", [])
        return

    # ---------------- optimizer, schedule, resume
    steps_per_epoch = math.ceil(len(fit_rows) / args.accum)
    total_steps = steps_per_epoch * args.epochs
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay)

    rewarm = {"from": None}  # set after a resume with a lost optimizer state: ramp the LR back up over 10 steps

    def lr_lambda(s):
        if s < args.warmup:
            f = (s + 1) / args.warmup
        else:
            prog = (s - args.warmup) / max(1, total_steps - args.warmup)
            f = 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, prog)))
        if rewarm["from"] is not None and s >= rewarm["from"]:
            n = s - rewarm["from"]
            f *= 0.0 if n < 10 else min(1.0, (n - 9) / 40)  # 10 steps to rebuild Adam's statistics, then ramp
        return f

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    ckpt_dir = os.path.join(args.work_dir, f"ckpt_{tag}")
    state_file = os.path.join(ckpt_dir, "state.json")
    start_epoch, start_j, history, start_stats = 0, 0, [], {}

    def try_load(name):
        """Load a checkpoint file, falling back to the previous copy; None if both are missing or damaged."""
        for f in (name, name + ".prev"):
            path = os.path.join(ckpt_dir, f)
            if os.path.exists(path):
                try:
                    return torch.load(path, map_location="cpu")
                except Exception as e:
                    print(f"[resume] {f} is damaged ({str(e).splitlines()[0][:80]}); trying an older copy", flush=True)
        return None

    if os.path.exists(state_file):
        st = json.load(open(state_file))
        start_epoch, start_j, history = st["epoch"], st["j"], st["history"]
        start_stats = st.get("stats") or {}

        def finite(sd):
            return sd is not None and all(torch.isfinite(v).all() for v in sd.values() if v.is_floating_point())

        used_epoch_adapter = False
        ad = None if args.rollback_epoch else try_load("adapter.pt")
        if ad is not None and not finite(ad):
            print("[resume] the checkpoint's adapter contains NaN/inf values: not using it", flush=True)
            ad = None
        if args.rollback_epoch:
            start_epoch, history = args.rollback_epoch, [h for h in history if h["epoch"] <= args.rollback_epoch]
        if ad is None:  # fall back to the adapter saved at the end of the last finished epoch
            ep_dir = os.path.join(args.work_dir, f"adapter_{tag}_e{start_epoch}")
            if start_epoch == 0 or not os.path.isdir(ep_dir):
                raise SystemExit("no usable checkpoint: delete " + ckpt_dir + " to start again")
            from safetensors.torch import load_file
            ad = {k.replace(".default", ""): v for k, v in load_file(os.path.join(ep_dir, "adapter_model.safetensors")).items()}
            print(f"[resume] using the end-of-epoch adapter {ep_dir}; epoch {start_epoch + 1} restarts", flush=True)
            start_j, start_stats, used_epoch_adapter = 0, {}, True
        set_peft_model_state_dict(model, ad)
        k_steps = start_epoch * steps_per_epoch + math.ceil(start_j / args.accum)
        osd = None if used_epoch_adapter else try_load("optim.pt")  # optim.pt belongs to the mid-epoch weights
        if osd is not None and not all(torch.isfinite(t).all() for st_ in osd["state"].values()
                                       for t in st_.values() if torch.is_tensor(t) and t.is_floating_point()):
            print("[resume] optimizer state contains NaN/inf: not using it", flush=True)
            osd = None
        if osd is not None:
            opt.load_state_dict(osd)
        else:
            rewarm["from"] = k_steps
            print("[resume] fresh optimizer: 10 steps at LR 0 to rebuild its statistics, then the LR ramps back up "
                  "over 40 steps", flush=True)
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # "scheduler.step() before optimizer.step()": intended here
            sched.last_epoch = k_steps - 1
            sched.step()  # sets the learning rate for step k_steps
        print(f"[resume] epoch {start_epoch + 1}, from question {start_j} | lr {sched.get_last_lr()[0]:.2e}", flush=True)

    def atomic_save(obj, name):
        path = os.path.join(ckpt_dir, name)
        torch.save(obj, path + ".tmp")
        with open(path + ".tmp", "rb") as fh:
            os.fsync(fh.fileno())
        if os.path.exists(path):
            os.replace(path, path + ".prev")
        os.replace(path + ".tmp", path)

    def save_ckpt(epoch, j, stats=None):
        """Crash-safe: each file is written to .tmp first, the previous copy is kept as .prev."""
        if not all(torch.isfinite(p_).all() for p_ in trainable):
            clear_inflight()
            raise SystemExit("[error] the adapter weights contain NaN/inf: NOT saving. Restart the same command (it "
                             "resumes from the last good checkpoint), or add --rollback_epoch N.")
        os.makedirs(ckpt_dir, exist_ok=True)
        atomic_save(get_peft_model_state_dict(model), "adapter.pt")
        atomic_save(opt.state_dict(), "optim.pt")
        with open(state_file + ".tmp", "w") as fh:
            json.dump({"epoch": epoch, "j": j, "sched": sched.state_dict(), "history": history, "stats": stats or {}}, fh)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(state_file + ".tmp", state_file)

    # ---------------- clean stop: Ctrl+C (or closing the terminal, or a file named STOP in --work_dir)
    import signal
    stop_file = os.path.join(args.work_dir, "STOP")

    def on_signal(signum, frame):
        stop["n"] += 1
        if stop["n"] >= 2:
            clear_inflight()
            raise KeyboardInterrupt("second stop request: quitting without saving")
        stop["req"] = True
        print("\n[stop] request received: finishing the current step, then saving and exiting "
              "(press Ctrl+C again to quit at once WITHOUT saving)", flush=True)

    for sig in ("SIGINT", "SIGTERM", "SIGHUP"):
        if hasattr(signal, sig):
            signal.signal(getattr(signal, sig), on_signal)

    def stop_requested():
        if os.path.exists(stop_file):
            os.remove(stop_file)
            stop["req"] = True
            print("[stop] STOP file found", flush=True)
        return stop["req"]

    def exit_saved(where):
        clear_inflight()
        print(f"[stop] saved at {where}. Run the same command again to continue from here.", flush=True)
        raise SystemExit(0)

    # ---------------- crash guard: remember the question being trained on; if the process dies on it (GPU fault,
    # power loss), the next run skips that question instead of crashing on it again
    inflight_file = os.path.join(args.work_dir, f"inflight_{tag}.json")
    skip_file = os.path.join(args.work_dir, f"skip_ids_{tag}.txt")
    if os.path.exists(inflight_file):
        try:
            bad = json.load(open(inflight_file))
            with open(skip_file, "a", encoding="utf-8") as fh:
                fh.write(bad["id"] + "\n")
            print(f"[crash-guard] the previous run died while training on {bad['id']} (epoch {bad['epoch']}, question "
                  f"{bad['j'] + 1}, {bad['ntok']} tokens, image {bad['img']} {bad['size']}): it will be skipped",
                  flush=True)
        except Exception as e:
            print(f"[crash-guard] could not read {inflight_file}: {e}", flush=True)
        os.remove(inflight_file)
    skip_ids = set(open(skip_file, encoding="utf-8").read().split()) if os.path.exists(skip_file) else set()
    if skip_ids:
        print(f"[crash-guard] skipping {len(skip_ids)} question(s) listed in {skip_file}: {sorted(skip_ids)[:10]}",
              flush=True)
        if len(skip_ids) >= 3:
            print("[crash-guard] crashes keep happening on different questions, so it is probably not one bad "
                  "question: try --linear_kernel torch", flush=True)

    def mark_inflight(epoch, j, row, x):
        with open(inflight_file + ".tmp", "w", encoding="utf-8") as fh:
            json.dump({"id": row["id"], "epoch": epoch + 1, "j": j, "ntok": int(x["input_ids"].shape[1]),
                       "img": os.path.basename(str(row["img_path"])),
                       "size": list(x["image_grid_thw"][0].tolist()) if "image_grid_thw" in x else None}, fh)
        os.replace(inflight_file + ".tmp", inflight_file)

    def clear_inflight():
        if os.path.exists(inflight_file):
            os.remove(inflight_file)

    # ---------------- training
    model.train()
    eps = args.label_smoothing
    for epoch in range(start_epoch, args.epochs):
        rng = np.random.default_rng(args.seed * 1000 + epoch)  # same order/permutations on resume
        fit_rows = epoch_rows(epoch)
        order = rng.permutation(len(fit_rows))
        jobs = [(fit_rows[i], tuple(int(v) for v in rng.permutation(5))) for i in order]
        j0 = start_j if epoch == start_epoch else 0
        t0, last_ckpt = time.time(), time.time()
        ss = start_stats if epoch == start_epoch else {}
        run_loss, run_acc = ss.get("run_loss", 0.0), ss.get("run_acc", 0.0)
        n_seen, skipped, secs0 = ss.get("n_seen", 0), ss.get("skipped", 0), ss.get("secs", 0.0)

        bad_streak = n_nonfinite = 0

        def stats():
            return dict(run_loss=run_loss, run_acc=run_acc, n_seen=n_seen, skipped=skipped,
                        secs=secs0 + time.time() - t0)
        opt.zero_grad(set_to_none=True)
        for jj, x, err in prefetch(jobs[j0:]):
            j = j0 + jj
            row, perm = jobs[j]
            if err is not None:
                skipped += 1
                print(f"[warn] skip {row['id']}: {err}", flush=True)
                continue
            if row["id"] in skip_ids:
                skipped += 1
                print(f"[crash-guard] skipping {row['id']}", flush=True)
                continue
            mark_inflight(epoch, j, row, x)
            try:
                logp = torch.log_softmax(letter_logits(to_dev(x)), 0)
                target = perm.index(row["y"])  # slot that shows the correct option
                loss = -(1 - eps) * logp[target] - eps * logp.mean()
                if kd_alpha > 0 and row["id"] in teacher:
                    t = torch.tensor(teacher[row["id"]][list(perm)], dtype=torch.float32, device=logp.device)
                    loss = (1 - kd_alpha) * loss + kd_alpha * torch.sum(t * (torch.log(t) - logp))
                if not torch.isfinite(loss):
                    bad_streak += 1
                    n_nonfinite += 1
                    print(f"[warn] non-finite loss on {row['id']}: question skipped ({n_nonfinite} so far)", flush=True)
                    if bad_streak >= 20:
                        clear_inflight()
                        raise SystemExit("[error] 20 non-finite losses in a row: training became unstable. Restart "
                                         "the same command (last good checkpoint) or add --rollback_epoch N.")
                    continue
                bad_streak = 0
                (loss / args.accum).backward()
                run_loss += loss.item()
                run_acc += float(int(torch.argmax(logp.detach())) == target)
                n_seen += 1
            except torch.cuda.OutOfMemoryError:
                skipped += 1
                opt.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                print(f"[warn] out of memory on {row['id']} ({x['input_ids'].shape[1]} tokens): skipped. "
                      "If this repeats, lower --max_pixels.", flush=True)
                if skipped > 25:
                    clear_inflight()
                    raise SystemExit("more than 25 questions failed: stopping")
                continue
            last = j == len(jobs) - 1
            if (j + 1) % args.accum == 0 or last:
                gnorm = torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                if torch.isfinite(gnorm):
                    opt.step()
                else:
                    n_nonfinite += 1
                    print(f"[warn] non-finite gradient at question {j + 1}: update skipped", flush=True)
                opt.zero_grad(set_to_none=True)
                sched.step()
                if not last and stop_requested():
                    save_ckpt(epoch, j + 1, stats())
                    exit_saved(f"epoch {epoch + 1}, question {j + 1}/{len(jobs)}")
                if not last and time.time() - last_ckpt > args.ckpt_minutes * 60:
                    save_ckpt(epoch, j + 1, stats())
                    last_ckpt = time.time()
            if (jj + 1) % args.log_every == 0 or last or jj == 0:
                spe = (time.time() - t0) / (jj + 1)
                mem = f" | peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB" if cuda else ""
                print(f"[train {tag}] epoch {epoch + 1}/{args.epochs} {j + 1}/{len(jobs)} | loss "
                      f"{run_loss / max(1, n_seen):.3f} | train acc {run_acc / max(1, n_seen):.3f} | lr "
                      f"{sched.get_last_lr()[0]:.2e} | {spe:.2f} s/question | epoch ETA "
                      f"{(len(jobs) - j - 1) * spe / 60:.0f} min{mem}", flush=True)
        clear_inflight()  # training part of the epoch finished normally
        st_end = stats()
        entry = dict(epoch=epoch + 1, train_loss=round(run_loss / max(1, n_seen), 4),
                     train_acc=round(run_acc / max(1, n_seen), 4), skipped=skipped,
                     secs_per_question=round(st_end["secs"] / max(1, len(jobs)), 3))
        model.save_pretrained(os.path.join(args.work_dir, f"adapter_{tag}_e{epoch + 1}"))
        if j0 < len(jobs):
            save_ckpt(epoch, len(jobs), st_end)  # training part of this epoch done; a restart only re-scores
        if stop_requested():
            exit_saved(f"the end of epoch {epoch + 1} (its held-out check runs when you restart)")
        if args.mode == "holdout":
            rec = score(hold_rows, f"held-out e{epoch + 1}")
            entry["heldout_acc_id"] = round(accuracy(rec["P"][:, 0], hold_rows), 4)
            if args.eval_rev:
                entry["heldout_acc_2view"] = round(accuracy(np.log(rec["P"] + 1e-9).mean(1), hold_rows), 4)
            best_so_far = max([h.get("heldout_acc_2view", h["heldout_acc_id"]) for h in history] + [-1])
            if entry.get("heldout_acc_2view", entry["heldout_acc_id"]) > best_so_far:
                write_runs(rec, "train", history + [entry])  # held-out results of the best epoch so far
        history.append(entry)
        save_ckpt(epoch + 1, 0)
        json.dump(history, open(os.path.join(args.work_dir, f"history_{tag}.json"), "w"), indent=1)
        print(f"[epoch done] {entry}", flush=True)

    if args.mode == "holdout":
        key = "heldout_acc_2view" if args.eval_rev else "heldout_acc_id"
        best = max(history, key=lambda h: h[key])
        print(f"[done] best epoch {best['epoch']}: held-out {best['heldout_acc_id']:.4f} (identity order; teammate's "
              f"LoRA: 0.7315)" + (f", {best['heldout_acc_2view']:.4f} with 2 option orders" if args.eval_rev else "")
              + f". For the final run use: --mode full --epochs {best['epoch']}", flush=True)
    else:
        rec = score(test_rows, "test")
        write_runs(rec, "test", history)
        model.save_pretrained(os.path.join(args.work_dir, "adapter_full"))
        print(f"[done] test scored; adapter in {os.path.join(args.work_dir, 'adapter_full')}", flush=True)


if __name__ == "__main__":
    main()
