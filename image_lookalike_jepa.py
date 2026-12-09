# %% [markdown]
# # Onneshon: stricter leakage check, look-alike photo search, answer predictor (VL-JEPA idea)
#
# One script, three tools that share the same image and text embeddings:
#
# 1. **Leakage check** (`leak`): compares every external (extra) question with every competition question,
#    train *and* test, and drops the near-copies:
#    * image: SigLIP 2 cosine similarity (catches resizes, crops, recolours that dHash misses) and dHash;
#    * question: bge-m3 cosine similarity plus shared answer options (the same question item reworded);
#    * same scene + same question: a similar photo asking nearly the same thing.
#    It writes `extra_clean.jsonl` (use it for any new fine-tune), a CSV of what was dropped and why, an HTML
#    page to check the borderline pairs by eye, and how many dropped questions the current Qwen run trained on.
# 2. **Look-alike photo search** (`lookalike`): for each question, finds the most similar labelled photos
#    (competition train + clean extra) and (a) scores the 5 options by how well they match those photos'
#    answers (a small learned scorer), (b) writes the neighbours' question/answer as a ready-made Bangla hint
#    you can paste into any model's prompt.
# 3. **Answer predictor** (`predictor`, the VL-JEPA idea): frozen SigLIP 2 image features + bge-m3 question
#    embedding -> a small transformer predicts the bge-m3 embedding of the answer; the option closest to the
#    prediction wins. Trained with cross-entropy over the 5 options + in-batch InfoNCE (as in the paper).
#    Also: **SigLIP zero-shot option scoring** (`zeroshot`), which needs no training.
#
# Every scorer writes .npz runs in the team's format (`<key>__train__img__id__s0of1.npz` for the 596 held-out
# questions of fold 0, `<key>__test__img__id__s0of1.npz` for test), so the combination notebook reads them
# like any other model.
#
# Models (both open weights, run locally): google/siglip2-so400m-patch14-384 (Apache-2.0), BAAI/bge-m3 (MIT).
#
# Usage (3080 / WSL2):
#   python image_lookalike_jepa.py --data_dir "/mnt/j/.../ruet-cse-fest-2-k-27-datathon" \
#       --extra_jsonl "/mnt/j/.../onneshon_offline_bundle/external_vqa/external_vqa_5way_mcq.jsonl" \
#       --extra_image_root "/mnt/j/.../onneshon_offline_bundle/external_vqa"
#   (runs leak, lookalike, predictor, zeroshot; pick some with --steps leak  etc.)
# Embeddings are cached in --work_dir, so re-runs and the later steps take seconds to minutes.

# %% Settings (used only when this runs as a notebook: on the command line, pass the same flags instead)
NOTEBOOK_ARGS = [
    "--data_dir", "/kaggle/input/ruet-cse-fest-2-k-27-datathon",
    "--extra_jsonl", "/kaggle/input/onneshon-offline-bundle/external_vqa/external_vqa_5way_mcq.jsonl",
    "--extra_image_root", "/kaggle/input/onneshon-offline-bundle/external_vqa",
    # an attached dataset with the cached embeddings from the 3080 (img_work/): copied to --work_dir first
    "--cache_from", "/kaggle/input/onneshon-img-emb",
    # the leakage check needs the extra images and runs on the 3080; Kaggle reuses its extra_clean_ids.txt
    "--steps", "lookalike,predictor,zeroshot",
    "--work_dir", "/kaggle/working/img_work", "--out_dir", "/kaggle/working/preds",
    # attached model folders (offline): leave as hub ids when internet is on
    "--siglip_id", "google/siglip2-so400m-patch14-384",
    "--text_id", "BAAI/bge-m3",
]

# %% Imports and data helpers (copied from qwen9b_dora_3080.py: keep them in sync)
import argparse
import base64
import csv
import html
import io
import json
import math
import os
import re
import shutil
import sys
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor

import numpy as np

LETTERS = "ABCDE"


def norm(s):
    s = unicodedata.normalize("NFC", str(s)).replace("​", "").replace("\xa0", " ")
    return re.sub(r"\s+", " ", s).strip()


def _first(r, keys):
    for k in keys:
        if r.get(k) not in (None, "", []):
            return r[k]
    return None


def _answer_index(a, opts):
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
            r["_line"] = line.rstrip("\n")
            rows.append(r)
    return rows


def dhash(path, size=8):
    from PIL import Image
    with Image.open(path) as im:
        im.draft("L", (64, 64))
        g = im.convert("L").resize((size + 1, size), Image.BILINEAR)
    a = np.asarray(g, dtype=np.int16)
    bits = (a[:, 1:] > a[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def hamming(c, h):
    """bits that differ between the uint64 array c and the hash h"""
    x = np.bitwise_xor(c, np.uint64(h))
    return np.unpackbits(x.view(np.uint8).reshape(-1, 8), axis=1).sum(1)


def folds_for(rows, k=5, seed=42):
    """The team's split: fold 0 = the same 596 held-out questions."""
    from sklearn.model_selection import StratifiedKFold
    y = np.array([r["y"] for r in rows])
    f = np.zeros(len(rows), int)
    for i, (_, va) in enumerate(StratifiedKFold(k, shuffle=True, random_state=seed).split(np.zeros(len(y)), y)):
        f[va] = i
    return f


def open_rgb(path, side=768):
    """Image as RGB (transparent parts on white), decoded at about `side` px for speed; None if unreadable."""
    from PIL import Image, ImageOps
    try:
        with Image.open(path) as im0:
            im0.draft("RGB", (side, side))
            im = ImageOps.exif_transpose(im0)
            if im.mode in ("RGBA", "LA", "PA") or (im.mode == "P" and "transparency" in im.info):
                im = im.convert("RGBA")
                bg = Image.new("RGB", im.size, (255, 255, 255))
                bg.paste(im, mask=im.split()[-1])
                return bg
            return im.convert("RGB")
    except Exception:
        return None


# %% Embedding caches: SigLIP 2 image vectors (pooled + a 4x4 grid of region vectors), bge-m3 and SigLIP text vectors
class Cache:
    """key -> vectors, saved as one .npz in the work folder; only missing keys are ever computed."""

    def __init__(self, path):
        self.path, self.keys, self.arr, self.meta = path, [], {}, {}
        if os.path.exists(path):
            z = np.load(path, allow_pickle=False)
            self.keys = [str(k) for k in z["keys"]]
            self.arr = {k: z[k] for k in z.files if k not in ("keys", "meta")}
            if "meta" in z.files:
                self.meta = json.loads(str(z["meta"]))
        self.pos = {k: i for i, k in enumerate(self.keys)}

    def missing(self, keys):
        seen, out = set(), []
        for k in keys:
            if k not in self.pos and k not in seen:
                seen.add(k)
                out.append(k)
        return out

    def add(self, keys, arrays):
        for name, a in arrays.items():
            self.arr[name] = np.concatenate([self.arr[name], a]) if name in self.arr else a
        for k in keys:
            self.pos[k] = len(self.keys)
            self.keys.append(k)

    def idx(self, keys):
        return np.array([self.pos[k] for k in keys], dtype=np.int64)

    def save(self):
        tmp = self.path[:-4] + ".tmp.npz"
        np.savez(tmp, keys=np.array(self.keys), meta=np.array(json.dumps(self.meta)), **self.arr)
        os.replace(tmp, self.path)


def hf_load(cls, name, dtype, dev):
    try:
        m = cls.from_pretrained(name, dtype=dtype)
    except TypeError:
        m = cls.from_pretrained(name, torch_dtype=dtype)
    return m.to(dev).eval()


def batches(n, bs):
    return [range(i, min(n, i + bs)) for i in range(0, n, bs)]


def embed_images(cache, keys, paths, args, dev, dtype):
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel, AutoProcessor
    todo = cache.missing(keys)
    if not todo:
        return
    where = dict(zip(keys, paths))
    print(f"[embed] SigLIP image vectors for {len(todo)} images ({args.siglip_id})", flush=True)
    model = hf_load(AutoModel, args.siglip_id, dtype, dev)
    ip = AutoProcessor.from_pretrained(args.siglip_id).image_processor
    vm = model.vision_model
    t0, G = time.time(), args.grid
    with ThreadPoolExecutor(8) as pool:
        bl = batches(len(todo), args.img_batch)
        nxt = pool.map(open_rgb, [where[todo[i]] for i in bl[0]])
        for bi, b in enumerate(bl):
            ims = list(nxt)
            if bi + 1 < len(bl):
                nxt = pool.map(open_rgb, [where[todo[i]] for i in bl[bi + 1]])
            ok = np.array([im is not None for im in ims])
            from PIL import Image
            ims = [im if im is not None else Image.new("RGB", (64, 64), (128, 128, 128)) for im in ims]
            pv = ip(images=ims, return_tensors="pt")["pixel_values"].to(dev, dtype)
            with torch.no_grad():
                out = vm(pixel_values=pv)
                pooled = F.normalize(out.pooler_output.float(), dim=-1)
                tok = out.last_hidden_state.float()
                B, T, D = tok.shape
                s = int(round(T ** 0.5))
                if s * s == T:
                    grid = F.adaptive_avg_pool2d(tok.reshape(B, s, s, D).permute(0, 3, 1, 2), G)
                    grid = grid.flatten(2).transpose(1, 2)
                else:
                    grid = torch.stack([c.mean(1) for c in tok.tensor_split(G * G, dim=1)], 1)
            cache.add([todo[i] for i in b], {"pooled": pooled.cpu().numpy().astype(np.float16),
                                             "grid": grid.cpu().numpy().astype(np.float16), "ok": ok})
            if (bi + 1) % 50 == 0 or bi + 1 == len(bl):
                done = min(len(todo), (bi + 1) * args.img_batch)
                print(f"[embed] {done}/{len(todo)} images, {done / (time.time() - t0):.1f}/s", flush=True)
            if (bi + 1) % 100 == 0:
                cache.save()
    cache.save()
    bad = int((~cache.arr["ok"]).sum())
    if bad:
        print(f"[embed] WARNING: {bad} images could not be read (they get a grey placeholder vector)", flush=True)
    del model
    if dev.type == "cuda":
        torch.cuda.empty_cache()


def embed_texts_bge(cache, texts, args, dev, dtype):
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel, AutoTokenizer
    todo = cache.missing(texts)
    if not todo:
        return
    print(f"[embed] bge-m3 vectors for {len(todo)} texts ({args.text_id})", flush=True)
    tok = AutoTokenizer.from_pretrained(args.text_id)
    model = hf_load(AutoModel, args.text_id, dtype, dev)
    order = sorted(range(len(todo)), key=lambda i: len(todo[i]))
    vecs = np.zeros((len(todo), model.config.hidden_size), np.float16)
    t0 = time.time()
    for b in batches(len(order), args.text_batch):
        ii = [order[i] for i in b]
        enc = tok([todo[i] for i in ii], padding=True, truncation=True, max_length=256, return_tensors="pt").to(dev)
        with torch.no_grad():
            v = F.normalize(model(**enc).last_hidden_state[:, 0].float(), dim=-1)  # bge-m3 dense = CLS vector
        vecs[ii] = v.cpu().numpy().astype(np.float16)
    cache.add(todo, {"vec": vecs})
    cache.save()
    print(f"[embed] bge-m3 done in {time.time() - t0:.0f}s", flush=True)
    del model
    if dev.type == "cuda":
        torch.cuda.empty_cache()


def embed_texts_siglip(cache, texts, args, dev, dtype):
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel, AutoProcessor
    todo = cache.missing(texts)
    if not todo:
        return
    print(f"[embed] SigLIP text vectors for {len(todo)} options", flush=True)
    model = hf_load(AutoModel, args.siglip_id, dtype, dev)
    tok = AutoProcessor.from_pretrained(args.siglip_id).tokenizer
    vecs = None
    for b in batches(len(todo), args.text_batch):
        enc = tok([todo[i] for i in b], padding="max_length", max_length=64, truncation=True, return_tensors="pt")
        with torch.no_grad():  # SigLIP was trained on max-length padding without an attention mask
            v = F.normalize(model.text_model(input_ids=enc["input_ids"].to(dev)).pooler_output.float(), dim=-1)
        v = v.cpu().numpy().astype(np.float16)
        vecs = v if vecs is None else np.concatenate([vecs, v])
    cache.add(todo, {"vec": vecs})
    cache.meta = {"scale": float(model.logit_scale.detach().exp()),
                  "bias": float(getattr(model, "logit_bias", torch.zeros(1)).detach().reshape(-1)[0])}
    cache.save()
    del model
    if dev.type == "cuda":
        torch.cuda.empty_cache()


# %% Data: competition train/test, fold 0 held out, extra questions (5 options, de-duplicated)
def load_data(args):
    train = load_rows(os.path.join(args.data_dir, "train.jsonl"), args.data_dir)
    tp = args.test_jsonl or os.path.join(args.data_dir, "test.jsonl")
    troot = args.test_image_root or (os.path.dirname(os.path.abspath(args.test_jsonl)) if args.test_jsonl else args.data_dir)
    test = load_rows(tp, troot) if os.path.exists(tp) else []
    for r in test:
        r["_root"] = troot
    fold = folds_for(train)
    for r, f in zip(train, fold):
        r["split"], r["fold"] = "train", int(f)
    for r in test:
        r["split"], r["fold"] = "test", -1
    for r in train + test:  # file size in the key: a new test set that reuses file names cannot hit stale vectors
        rel = os.path.relpath(r["img_path"], r.get("_root", args.data_dir)).replace("\\", "/")
        r["ikey"] = f"comp/{rel}|{os.path.getsize(r['img_path']) if os.path.exists(r['img_path']) else -1}"
    extra = []
    if args.extra_jsonl:
        root = args.extra_image_root or os.path.dirname(os.path.abspath(args.extra_jsonl))
        extra = load_rows(args.extra_jsonl, root, prefix="ext_")
        extra = [r for r in extra if r["y"] is not None and len(r["opts"]) == 5]
        seen, uniq = set(), []
        for r in extra:  # same image + question + options in any order = duplicate (as in the Qwen script)
            k = (os.path.basename(str(r["img_path"])), r["q"], tuple(sorted(r["opts"])))
            if k not in seen:
                seen.add(k)
                uniq.append(r)
        extra = uniq
        for r in extra:
            r["split"], r["fold"] = "extra", -1
            r["ikey"] = "ext/" + os.path.relpath(r["img_path"], root).replace("\\", "/")
    n0 = sum(r["fold"] == 0 for r in train)
    print(f"[data] train {len(train)} (held-out fold 0: {n0}) | test {len(test)} | extra {len(extra)}", flush=True)
    return train, test, extra


class Emb:
    """All vectors the steps need, looked up by image key or text."""

    def __init__(self, args, rows, need_siglip_text, dev, dtype):
        os.makedirs(args.work_dir, exist_ok=True)
        gname = "emb_img_siglip.npz" if args.grid == 4 else f"emb_img_siglip_g{args.grid}.npz"  # grid size is baked in
        self.img = Cache(os.path.join(args.work_dir, gname))
        self.txt = Cache(os.path.join(args.work_dir, "emb_txt_bge.npz"))
        self.stx = Cache(os.path.join(args.work_dir, "emb_txt_siglip.npz"))
        ik = list(dict.fromkeys(r["ikey"] for r in rows))
        ip = {r["ikey"]: r["img_path"] for r in rows}
        miss = [k for k in self.img.missing(ik) if not os.path.exists(ip[k])]
        if miss:
            print(f"[embed] WARNING: {len(miss)} images are neither cached nor on disk (e.g. {ip[miss[0]]})", flush=True)
        embed_images(self.img, ik, [ip[k] for k in ik], args, dev, dtype)
        texts = list(dict.fromkeys([r["q"] for r in rows] + [o for r in rows for o in r["opts"]]))
        embed_texts_bge(self.txt, texts, args, dev, dtype)
        if need_siglip_text:
            comp_opts = list(dict.fromkeys(o for r in rows if r["split"] != "extra" for o in r["opts"]))
            embed_texts_siglip(self.stx, comp_opts, args, dev, dtype)
        self.pooled = self.img.arr["pooled"].astype(np.float32)
        self.T = self.txt.arr["vec"].astype(np.float32)

    def iv(self, rows):  # pooled image vectors
        return self.pooled[self.img.idx([r["ikey"] for r in rows])]

    def qv(self, rows):
        return self.T[self.txt.idx([r["q"] for r in rows])]

    def ov(self, rows):  # (N, 5, D) option vectors
        return self.T[self.txt.idx([o for r in rows for o in r["opts"]])].reshape(len(rows), 5, -1)


def write_run(args, key, split, rows, P, extra_meta):
    """Team .npz format: ids, probs (N, views, 5) in original option order, mass (NaN), ntok, secs, nan, meta."""
    os.makedirs(args.out_dir, exist_ok=True)
    P = np.asarray(P, np.float32)[:, None, :]
    meta = dict(key=key, split=split, prompt="img", perms="id", num_shards=1, shard=0, perm_list=[[0, 1, 2, 3, 4]],
                **extra_meta)
    path = os.path.join(args.out_dir, f"{key}__{split}__img__id__s0of1.npz")
    np.savez(path[:-4] + ".tmp.npz", ids=np.array([r["id"] for r in rows]), probs=P,
             mass=np.full(P.shape[:2], np.nan, np.float32), ntok=np.zeros(len(rows), np.int32),
             secs=np.zeros(len(rows), np.float32), nan=~np.isfinite(P).all(-1),
             meta=np.array(json.dumps(meta, ensure_ascii=False)))
    os.replace(path[:-4] + ".tmp.npz", path)
    print(f"[saved] {path}", flush=True)


def softmax(x, axis=-1):
    x = x - x.max(axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis, keepdims=True)


def acc(P, rows):
    return float((np.asarray(P).argmax(-1) == np.array([r["y"] for r in rows])).mean())


# %% 1) Leakage check
def dhash_map(paths):
    """dHash of each distinct path (None if unreadable)."""
    def safe(p):
        try:
            return dhash(p)
        except Exception:
            return None
    u = list(dict.fromkeys(paths))
    with ThreadPoolExecutor(8) as pool:
        return dict(zip(u, pool.map(safe, u)))


def run_selection_ids(extra, comp, dh, per_epoch, epochs):
    """The extra questions the current Qwen run trained on: same filters and order as qwen9b_dora_3080.py
    (dHash leak guard, identical-question rule, fixed shuffle with seed 1, a new slice of `per_epoch` each epoch)."""
    C = np.array([dh[r["img_path"]] for r in comp if dh[r["img_path"]] is not None], np.uint64)
    comp_q = {r["q"] for r in comp}
    kept = [r for r in extra if dh[r["img_path"]] is not None and hamming(C, dh[r["img_path"]]).min() > 6
            and r["q"] not in comp_q]
    kept = [kept[i] for i in np.random.default_rng(1).permutation(len(kept))]
    n = min(per_epoch, len(kept)) if per_epoch else len(kept)
    used = set()
    for e in range(epochs):
        s = (e * n) % len(kept)
        used.update(kept[(s + k) % len(kept)]["id"] for k in range(n))
    return used


def thumb(path, side=170):
    im = open_rgb(path, side * 2)
    if im is None:
        return ""
    im.thumbnail((side, side))
    b = io.BytesIO()
    im.save(b, "JPEG", quality=70)
    return "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()


def leak_check(args, E, train, test, extra):
    comp = train + test
    where = lambda r: "test" if r["split"] == "test" else ("held-out fold 0" if r["fold"] == 0 else "train folds 1-4")
    # ---- image level: every extra image against every competition image
    cimg = list(dict.fromkeys(r["ikey"] for r in comp))
    eimg = list(dict.fromkeys(r["ikey"] for r in extra))
    comp_by_img = {}
    for r in comp:
        comp_by_img.setdefault(r["ikey"], []).append(r)
    Pc = E.pooled[E.img.idx(cimg)]
    Pe = E.pooled[E.img.idx(eimg)]
    S = Pe @ Pc.T
    best_j, best_s = S.argmax(1), S.max(1)
    img_best = {k: (float(best_s[i]), cimg[best_j[i]]) for i, k in enumerate(eimg)}
    # similar competition images per extra image (for the same-scene rule)
    scene = {k: [cimg[j] for j in np.flatnonzero(S[i] >= args.scene_img)] for i, k in enumerate(eimg)}
    # ---- dHash on the same pairs (the old guard), and what the current run used
    print("[leak] dHash and the current run's training slice ...", flush=True)
    dh = dhash_map([r["img_path"] for r in comp + extra])
    used = run_selection_ids(extra, comp, dh, args.run_extra_per_epoch, args.run_epochs)
    ch = [dh[comp_by_img[k][0]["img_path"]] for k in cimg]
    eh = [dh[r["img_path"]] for r in extra]
    chv = np.array([h if h is not None else 0 for h in ch], np.uint64)
    chok = np.array([h is not None for h in ch])
    # ---- question level: bge-m3 similarity + shared options
    Qe, Qc = E.qv(extra), E.qv(comp)
    comp_opts = [set(r["opts"]) for r in comp]
    rows_out, drop = [], np.zeros(len(extra), bool)
    stats = {}
    comp_q = {r["q"]: r for r in comp}
    for b in batches(len(extra), 2048):
        sims = Qe[list(b)] @ Qc.T
        top = np.argsort(-sims, 1)[:, :10]
        for bi, i in enumerate(b):
            r = extra[i]
            rules, match = [], None
            s_img, k_img = img_best[r["ikey"]]
            best_c = comp_by_img[k_img][0]
            if s_img >= args.img_drop:
                rules.append("image_copy")
                match = comp_by_img[k_img][0]
            h = eh[i]
            dh = int(hamming(chv[chok], h).min()) if (h is not None and chok.any()) else -1
            if 0 <= dh <= 6:
                rules.append("dhash")
                if match is None:
                    j = np.flatnonzero(chok)[hamming(chv[chok], h).argmin()]
                    match = comp_by_img[cimg[j]][0]
            q_best, q_cos, ov = None, 0.0, 0
            for j in top[bi]:
                o = len(set(r["opts"]) & comp_opts[j])
                if sims[bi, j] >= args.q_drop and o >= args.opt_overlap:
                    q_best, q_cos, ov = comp[j], float(sims[bi, j]), o
                    break
            if q_best is not None:
                rules.append("same_question_item")
                match = match or q_best
            else:
                j = top[bi, 0]
                q_cos, ov = float(sims[bi, j]), len(set(r["opts"]) & comp_opts[j])
            if not rules:  # similar photo asking nearly the same thing
                for k in scene[r["ikey"]]:
                    for c in comp_by_img[k]:
                        qc = float(E.qv([c])[0] @ Qe[i])
                        if qc >= args.scene_q:
                            rules.append("same_scene_question")
                            match = c
                            break
                    if rules:
                        break
            if r["q"] in comp_q:
                rules.append("identical_question")
                match = match or comp_q[r["q"]]
            drop[i] = bool(rules)
            for x in rules:
                stats[x] = stats.get(x, 0) + 1
            if rules or s_img >= args.img_review:
                rows_out.append(dict(extra_id=r["id"], image=r["img_path"], dropped=int(bool(rules)), rules="|".join(rules),
                                     img_cos=round(s_img, 4), dhash_bits=dh, q_cos=round(q_cos, 4), opt_overlap=ov,
                                     comp_id=(match or best_c)["id"], comp_split=where(match or best_c),
                                     comp_image=(match or best_c)["img_path"],
                                     in_current_run=int(r["id"] in used), question=r["q"],
                                     comp_question=(match or best_c)["q"]))
    keep = [r for r, d in zip(extra, drop) if not d]
    # ---- outputs
    W = args.work_dir
    with open(os.path.join(W, "extra_clean.jsonl"), "w", encoding="utf-8") as fh:
        for r in keep:
            fh.write(r["_line"] + "\n")
    with open(os.path.join(W, "extra_clean_ids.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(r["id"] for r in keep))
    with open(os.path.join(W, "leak_report.csv"), "w", encoding="utf-8-sig", newline="") as fh:
        if rows_out:
            w = csv.DictWriter(fh, fieldnames=list(rows_out[0]))
            w.writeheader()
            w.writerows(sorted(rows_out, key=lambda d: -d["img_cos"]))
    dropped_rows = [d for d in rows_out if d["dropped"]]
    in_run = [d for d in dropped_rows if d["in_current_run"]]
    by_split = lambda ds: {s: sum(d["comp_split"] == s for d in ds) for s in ("test", "held-out fold 0", "train folds 1-4")}
    summary = dict(
        extra_questions=len(extra), extra_images=len(eimg), kept=len(keep), dropped=int(drop.sum()),
        dropped_images=len({d["image"] for d in dropped_rows}), by_rule=stats, dropped_by_matched_split=by_split(dropped_rows),
        thresholds=dict(img_drop=args.img_drop, dhash_bits=6, q_drop=args.q_drop, opt_overlap=args.opt_overlap,
                        scene_img=args.scene_img, scene_q=args.scene_q),
        current_run=dict(extra_questions_used=len(used), of_them_now_dropped=len(in_run), by_matched_split=by_split(in_run)),
        image_cos_histogram={f"{lo:.2f}-{lo + 0.05:.2f}": int(((best_s >= lo) & (best_s < lo + 0.05)).sum())
                             for lo in np.arange(0.5, 1.0, 0.05)})
    json.dump(summary, open(os.path.join(W, "leak_summary.json"), "w"), indent=1, ensure_ascii=False)
    # ---- HTML page to check the borderline pairs by eye
    pairs = sorted([d for d in rows_out if d["img_cos"] >= args.img_review], key=lambda d: -d["img_cos"])
    seen, page = set(), []
    for d in pairs:
        if d["image"] in seen or len(page) >= args.review_max:
            continue
        seen.add(d["image"])
        col = "#fdd" if d["dropped"] else "#dfd"
        page.append(f"<tr style='background:{col}'><td><img src='{thumb(d['image'])}'></td><td><img src='{thumb(d['comp_image'])}'></td>"
                    f"<td>image cos <b>{d['img_cos']:.3f}</b><br>dHash bits {d['dhash_bits']}<br>{html.escape(d['rules'] or 'kept')}"
                    f"<br>{html.escape(d['comp_split'])}<br>in current run: {d['in_current_run']}</td>"
                    f"<td>{html.escape(d['question'][:160])}<hr>{html.escape(d['comp_question'][:160])}</td></tr>")
    qrows = [d for d in rows_out if "same_question_item" in d["rules"] or "same_scene_question" in d["rules"]][:200]
    qpage = [f"<tr><td>{html.escape(d['rules'])}</td><td>{d['q_cos']:.3f} / {d['opt_overlap']}</td><td>{html.escape(d['question'])}</td>"
             f"<td>{html.escape(d['comp_question'])}</td><td>{html.escape(d['comp_split'])}</td></tr>" for d in qrows]
    with open(os.path.join(W, "leak_review.html"), "w", encoding="utf-8") as fh:
        fh.write("<html><meta charset='utf-8'><body style='font-family:sans-serif'>"
                 f"<h2>Extra image vs most similar competition image (cos &ge; {args.img_review}); red = dropped</h2>"
                 "<p>Scroll down to where the pairs stop being the same photo: set --img_drop just above that cosine "
                 "and re-run --steps leak (seconds).</p><table border=1 cellpadding=4>" + "".join(page) + "</table>"
                 "<h2>Question matches (rule, question cos / shared options, extra question, competition question)</h2>"
                 "<table border=1 cellpadding=4>" + "".join(qpage) + "</table></body></html>")
    print(f"[leak] kept {len(keep)} of {len(extra)} extra questions; dropped {int(drop.sum())} "
          f"({summary['dropped_images']} images) | by rule {stats}", flush=True)
    print(f"[leak] dropped, by what they matched: {summary['dropped_by_matched_split']}", flush=True)
    print(f"[leak] current Qwen run: trained on {len(used)} extra questions, {len(in_run)} of them are dropped now "
          f"{summary['current_run']['by_matched_split']}", flush=True)
    if summary["current_run"]["by_matched_split"]["test"]:
        print("[leak] -> the current run saw extra questions that resemble TEST questions. Check leak_review.html: if "
              "they are true copies, retrain with --extra_jsonl <work_dir>/extra_clean.jsonl (same --extra_image_root).",
              flush=True)
    print(f"[leak] wrote extra_clean.jsonl, leak_report.csv, leak_summary.json, leak_review.html in {W}", flush=True)
    return keep


# %% 2) Look-alike photo search: neighbours, a small learned option scorer, Bangla hints
def neighbours(args, E, queries, pool):
    """For each query: up to k_q labelled questions on the most similar photos (never the same or a near-identical
    photo: excluded both on held-out and on test, so the held-out score is honest)."""
    pimg = list(dict.fromkeys(r["ikey"] for r in pool))
    by_img = {}
    for r in pool:
        by_img.setdefault(r["ikey"], []).append(r)
    P = E.pooled[E.img.idx(pimg)]
    Qi, Qq = E.iv(queries), E.qv(queries)
    out = []
    for b in batches(len(queries), 1024):
        S = Qi[list(b)] @ P.T
        S[S >= args.dup_thr] = -2
        top = np.argsort(-S, 1)[:, :args.k_img]
        for bi, i in enumerate(b):
            cands = [(c, float(S[bi, j])) for j in top[bi] if S[bi, j] > -2 for c in by_img[pimg[j]][:20]]
            if not cands:
                out.append([])
                continue
            qs = E.qv([c for c, _ in cands]) @ Qq[i]
            sc = [(c, s, float(q), s + args.q_weight * float(q)) for (c, s), q in zip(cands, qs)]
            out.append(sorted(sc, key=lambda t: -t[3])[:args.k_q])
    return out


def knn_features(E, queries, nbrs):
    """Per question and option: how strongly the neighbours' answers agree with that option."""
    O = E.ov(queries)
    X = np.zeros((len(queries), 5, 8), np.float32)
    for i, nb in enumerate(nbrs):
        if not nb:
            continue
        A = E.T[E.txt.idx([c["opts"][c["y"]] for c, _, _, _ in nb])]
        im = np.array([s for _, s, _, _ in nb])
        cb = np.array([t for _, _, _, t in nb])
        C = O[i] @ A.T  # (5, M) option vs neighbour answer
        hit = (C >= 0.97).astype(np.float32)  # same answer (bge-m3 cos of identical text = 1)
        w1, w2 = softmax(im / 0.05), softmax(cb / 0.05)
        X[i, :, 0] = C @ w1
        X[i, :, 1] = C @ w2
        X[i, :, 2] = (C * im).max(1)
        X[i, :, 3] = (hit * im).max(1)
        X[i, :, 4] = (hit * cb).max(1)
        X[i, :, 5] = C[:, cb.argmax()]
        X[i, :, 6] = hit @ w2
        X[i, :, 7] = hit[:, :3].sum(1) / 3
    return X


def fit_clogit(X, y, l2=1e-3, steps=400):
    """Conditional logit: one weight per feature, shared by the 5 options, softmax over options."""
    import torch
    Xt, yt = torch.tensor(X), torch.tensor(y)
    mu, sd = Xt.reshape(-1, X.shape[-1]).mean(0), Xt.reshape(-1, X.shape[-1]).std(0) + 1e-6
    w = torch.zeros(X.shape[-1], requires_grad=True)
    opt = torch.optim.LBFGS([w], lr=0.5, max_iter=steps, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(((Xt - mu) / sd) @ w, yt) + l2 * (w ** 2).sum()
        loss.backward()
        return loss
    opt.step(closure)
    w = w.detach()
    return lambda Z: softmax(((torch.tensor(Z) - mu) / sd @ w).numpy())


def hint_text(nb, k, min_cos):
    nb = [t for t in nb if t[1] >= min_cos][:k]
    if not nb:
        return ""
    lines = [f"- প্রশ্ন: {c['q']}\n  উত্তর: {c['opts'][c['y']]} (ছবির মিল {s:.2f})" for c, s, _, _ in nb]
    return "এই ছবির মতো দেখতে কিছু ছবির প্রশ্ন ও উত্তর (সহায়ক হতে পারে, ভুলও হতে পারে):\n" + "\n".join(lines)


def lookalike(args, E, train, test, extra):
    for scope in args.scopes.split(","):
        if scope == "holdout":
            pool = [r for r in train if r["fold"] != 0] + extra
            fit_q = [r for r in train if r["fold"] != 0]
            queries, split = [r for r in train if r["fold"] == 0], "train"
        else:
            if not test:
                continue
            pool, fit_q, queries, split = train + extra, train, test, "test"
        t0 = time.time()
        nb_fit = neighbours(args, E, fit_q, pool)  # the scorer learns on training questions (own photo excluded)
        nb_q = neighbours(args, E, queries, pool)
        score = fit_clogit(knn_features(E, fit_q, nb_fit), np.array([r["y"] for r in fit_q]))
        P = score(knn_features(E, queries, nb_q))
        cover = np.mean([bool(nb) and nb[0][1] >= 0.8 for nb in nb_q])
        msg = f"[lookalike] {scope}: {len(queries)} questions, {cover:.0%} have a photo with cos >= 0.8 in the pool"
        if scope == "holdout":
            msg += f" | held-out accuracy {acc(P, queries):.4f}"
        print(msg + f" ({time.time() - t0:.0f}s)", flush=True)
        write_run(args, "siglip2-lookalike", split, queries, P, dict(scope=scope, k_img=args.k_img, k_q=args.k_q,
                                                                    dup_thr=args.dup_thr))
        # hints for prompts: the held-out file also covers train folds 1-4 (for training a model with hints)
        rows_h = (fit_q + queries) if scope == "holdout" else queries
        nb_h = (nb_fit + nb_q) if scope == "holdout" else nb_q
        path = os.path.join(args.out_dir, f"lookalike_hints_{scope}.jsonl")
        with open(path, "w", encoding="utf-8") as fh:
            for r, nb in zip(rows_h, nb_h):
                fh.write(json.dumps(dict(
                    id=r["id"], hint_bn=hint_text(nb, args.hint_k, args.hint_min),
                    neighbours=[dict(id=c["id"], img_cos=round(s, 4), q_cos=round(q, 4), question=c["q"],
                                     answer=c["opts"][c["y"]], image=os.path.basename(str(c["img_path"])))
                                for c, s, q, _ in nb[:args.hint_k]]), ensure_ascii=False) + "\n")
        print(f"[saved] {path}", flush=True)


# %% 3) Answer predictor (VL-JEPA idea) and SigLIP zero-shot option scoring
def make_predictor(dv, dt, n_vis, d, layers, heads, drop):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class AnswerPredictor(nn.Module):
        """X-encoder (frozen SigLIP 2 vectors) + query (frozen bge-m3 question vector) -> predictor -> predicted
        answer embedding. Y-encoder: frozen bge-m3 + a linear head that starts as the identity, so predictions stay
        in (about) bge-m3 space and can also search a bge-m3 text index."""

        def __init__(self):
            super().__init__()
            self.vis = nn.Sequential(nn.LayerNorm(dv), nn.Linear(dv, d))
            self.qry = nn.Sequential(nn.LayerNorm(dt), nn.Linear(dt, d))
            self.pred_tok = nn.Parameter(torch.randn(1, 1, d) * 0.02)
            self.pos = nn.Parameter(torch.zeros(1, 2 + n_vis, d))
            layer = nn.TransformerEncoderLayer(d, heads, 4 * d, drop, batch_first=True, norm_first=True,
                                               activation="gelu")
            self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)  # no causal mask
            self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, dt))
            self.yhead = nn.Linear(dt, dt)
            nn.init.eye_(self.yhead.weight)
            nn.init.zeros_(self.yhead.bias)
            self.logit_scale = nn.Parameter(torch.tensor(math.log(1 / 0.07)))

        def predict(self, vis, q):
            x = torch.cat([self.pred_tok.expand(len(q), -1, -1), self.qry(q)[:, None], self.vis(vis)], 1) + self.pos
            return F.normalize(self.head(self.enc(x)[:, 0]), dim=-1)

        def embed_y(self, y):
            return F.normalize(self.yhead(y), dim=-1)
    return AnswerPredictor()


def predictor(args, E, train, test, extra, dev):
    import torch
    import torch.nn.functional as F
    grid = torch.tensor(E.img.arr["grid"]).to(dev)  # fp16 (N_img, G*G, 1152)
    pooled = torch.tensor(E.pooled).to(dev)
    T = torch.tensor(E.T).to(dev)
    ans_ids = {}

    def tensors(rows):
        y = [r["y"] if r["y"] is not None else 0 for r in rows]
        a = [ans_ids.setdefault(r["opts"][r["y"]], len(ans_ids)) if r["y"] is not None else -1 for r in rows]
        return dict(img=torch.tensor(E.img.idx([r["ikey"] for r in rows]), device=dev),
                    q=torch.tensor(E.txt.idx([r["q"] for r in rows]), device=dev),
                    opt=torch.tensor(E.txt.idx([o for r in rows for o in r["opts"]]), device=dev).view(-1, 5),
                    y=torch.tensor(y, device=dev), a=torch.tensor(a, device=dev))

    def vis_of(img, train_mode):
        v = torch.cat([pooled[img][:, None], grid[img].float()], 1)
        if train_mode and args.token_drop > 0:  # randomly hide some region vectors (augmentation)
            v = v * (torch.rand(v.shape[:2], device=dev) >= args.token_drop).unsqueeze(-1)
        return v

    def logprobs(model, D):
        model.eval()
        out = []
        with torch.no_grad():
            for b in batches(len(D["y"]), 512):
                b = torch.tensor(list(b), device=dev)
                p = model.predict(vis_of(D["img"][b], False), T[D["q"][b]])
                Y = model.embed_y(T[D["opt"][b]])
                out.append(F.log_softmax(model.logit_scale.exp().clamp(max=100) * torch.einsum("bd,bkd->bk", p, Y), -1))
        model.train()
        return torch.cat(out).cpu().numpy()

    def train_one(rows, seed):
        torch.manual_seed(seed)
        D = tensors(rows)
        n, n_vis = len(rows), 1 + grid.shape[1]
        model = make_predictor(pooled.shape[1], T.shape[1], n_vis, args.pred_dim, args.pred_layers, args.pred_heads,
                               args.pred_dropout).to(dev)
        y_params = list(model.yhead.parameters())
        rest = [p for nme, p in model.named_parameters() if not nme.startswith("yhead")]
        opt = torch.optim.AdamW([{"params": rest}, {"params": y_params, "lr": args.pred_lr * args.y_lr_mult}],
                                lr=args.pred_lr, weight_decay=0.05)
        steps = args.pred_epochs * math.ceil(n / args.pred_bs)
        warm = max(1, steps // 20)
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: min(1, (s + 1) / warm) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(1, s / steps)))))
        if seed == 0:
            print(f"[predictor] {args.pred_size}: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M parameters, "
                  f"dim {args.pred_dim}, {args.pred_layers} layers, lr {args.pred_lr}", flush=True)
        g = torch.Generator(device="cpu").manual_seed(seed)
        for ep in range(args.pred_epochs):
            perm = torch.randperm(n, generator=g).to(dev)
            tot = 0.0
            for b in perm.split(args.pred_bs):
                p = model.predict(vis_of(D["img"][b], True), T[D["q"][b]])
                Y = model.embed_y(T[D["opt"][b]])
                scale = model.logit_scale.exp().clamp(max=100)
                loss = F.cross_entropy(scale * torch.einsum("bd,bkd->bk", p, Y), D["y"][b], label_smoothing=0.05)
                if args.infonce > 0 and len(b) > 1:  # in-batch InfoNCE both ways (other questions' answers)
                    yc = Y[torch.arange(len(b), device=dev), D["y"][b]]
                    L = scale * p @ yc.T
                    a = D["a"][b]
                    same = (a[:, None] == a[None, :]) & ~torch.eye(len(b), dtype=torch.bool, device=dev)
                    L = L.masked_fill(same, -1e4)  # same answer text is not a negative
                    tgt = torch.arange(len(b), device=dev)
                    loss = loss + args.infonce * 0.5 * (F.cross_entropy(L, tgt) + F.cross_entropy(L.T, tgt))
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                tot += float(loss.detach()) * len(b)
            if (ep + 1) % 10 == 0 or ep + 1 == args.pred_epochs:
                print(f"[predictor] seed {seed} epoch {ep + 1}/{args.pred_epochs} loss {tot / n:.4f}", flush=True)
        return model

    for scope in args.scopes.split(","):
        if scope == "holdout":
            comp_fit, queries, split = [r for r in train if r["fold"] != 0], [r for r in train if r["fold"] == 0], "train"
        else:
            if not test:
                continue
            comp_fit, queries, split = train, test, "test"
        rows = comp_fit * args.comp_weight + extra
        t0 = time.time()
        LP, Dq = [], tensors(queries)
        for s in range(args.pred_seeds):
            model = train_one(rows, s)
            LP.append(logprobs(model, Dq))
            if scope == "holdout":
                print(f"[predictor] seed {s}: held-out accuracy {acc(LP[-1], queries):.4f}", flush=True)
            else:
                torch.save(model.state_dict(), os.path.join(args.work_dir, f"{args.pred_key}_seed{s}.pt"))
        P = softmax(np.mean(LP, 0))
        msg = f"[predictor] {scope}: trained on {len(comp_fit)} competition (x{args.comp_weight}) + {len(extra)} extra"
        if scope == "holdout":
            msg += f" | held-out accuracy, {args.pred_seeds} seeds averaged: {acc(P, queries):.4f}"
        print(msg + f" ({time.time() - t0:.0f}s)", flush=True)
        write_run(args, args.pred_key, split, queries, P, dict(scope=scope, epochs=args.pred_epochs,
                                                               seeds=args.pred_seeds, n_extra=len(extra)))


def zeroshot(args, E, train, test):
    """SigLIP 2 zero-shot: which option text matches the photo best (no question, no training)."""
    sc = E.stx.meta.get("scale", 100.0)
    S = E.stx.arr["vec"].astype(np.float32)
    for scope, queries, split in (("holdout", [r for r in train if r["fold"] == 0], "train"), ("test", test, "test")):
        if scope not in args.scopes.split(",") or not queries:
            continue
        O = S[E.stx.idx([o for r in queries for o in r["opts"]])].reshape(len(queries), 5, -1)
        P = softmax(sc * np.einsum("nd,nkd->nk", E.iv(queries), O))
        if scope == "holdout":
            print(f"[zeroshot] held-out accuracy {acc(P, queries):.4f}", flush=True)
        write_run(args, "siglip2-zeroshot", split, queries, P, dict(scope=scope))


# %% Run
PRED_SIZES = {  # answer predictor presets
    "small": dict(dim=512, layers=3, heads=8, dropout=0.10, lr=3e-4),
    "base": dict(dim=768, layers=6, heads=12, dropout=0.10, lr=2e-4),
    "large": dict(dim=1024, layers=8, heads=16, dropout=0.15, lr=1.5e-4),
}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--test_jsonl", default="", help="score this test file instead of <data_dir>/test.jsonl (e.g. Stage 2)")
    ap.add_argument("--test_image_root", default="", help="folder its image paths are relative to (default: its folder)")
    ap.add_argument("--extra_jsonl", default="")
    ap.add_argument("--extra_image_root", default="")
    ap.add_argument("--work_dir", default="img_work", help="embedding caches + leakage-check outputs")
    ap.add_argument("--out_dir", default="preds", help="team-format .npz runs + look-alike hints")
    ap.add_argument("--cache_from", default="", help="folder with cached emb_*.npz / extra_clean_ids.txt to start from")
    ap.add_argument("--steps", default="leak,lookalike,predictor,zeroshot")
    ap.add_argument("--scopes", default="holdout,test", help="holdout: fold 0 (train on folds 1-4) | test: train on all")
    ap.add_argument("--extra_for_models", default="clean", choices=["clean", "all", "none"],
                    help="extra questions for look-alike / predictor: clean = what the leakage check kept")
    ap.add_argument("--siglip_id", default="google/siglip2-so400m-patch14-384")
    ap.add_argument("--text_id", default="BAAI/bge-m3")
    ap.add_argument("--grid", type=int, default=4, help="region vectors per image side (4 -> 16 regions)")
    ap.add_argument("--img_batch", type=int, default=32)
    ap.add_argument("--text_batch", type=int, default=128)
    # leakage check
    ap.add_argument("--img_drop", type=float, default=0.92, help="SigLIP cos at which an extra image counts as a copy")
    ap.add_argument("--img_review", type=float, default=0.80, help="pairs from here up go to leak_review.html")
    ap.add_argument("--q_drop", type=float, default=0.90, help="question cos for the same-question-item rule ...")
    ap.add_argument("--opt_overlap", type=int, default=3, help="... together with at least this many shared options")
    ap.add_argument("--scene_img", type=float, default=0.80, help="same scene: image cos ...")
    ap.add_argument("--scene_q", type=float, default=0.85, help="... and question cos")
    ap.add_argument("--review_max", type=int, default=400)
    ap.add_argument("--run_extra_per_epoch", type=int, default=2400, help="the current Qwen run's --extra_per_epoch")
    ap.add_argument("--run_epochs", type=int, default=3)
    # look-alike search
    ap.add_argument("--k_img", type=int, default=10)
    ap.add_argument("--k_q", type=int, default=20)
    ap.add_argument("--q_weight", type=float, default=0.5, help="ranking = image cos + q_weight * question cos")
    ap.add_argument("--dup_thr", type=float, default=0.95, help="never use a neighbour photo this similar (own photo)")
    ap.add_argument("--hint_k", type=int, default=3)
    ap.add_argument("--hint_min", type=float, default=0.6)
    # answer predictor
    ap.add_argument("--pred_epochs", type=int, default=30)
    ap.add_argument("--pred_seeds", type=int, default=3)
    ap.add_argument("--pred_bs", type=int, default=256)
    ap.add_argument("--pred_lr", type=float, default=0, help="0 = the preset's")
    ap.add_argument("--y_lr_mult", type=float, default=0.05, help="slower learning for the answer-side head (paper: x0.05)")
    ap.add_argument("--pred_size", default="small", choices=list(PRED_SIZES),
                    help="small ~10M, base ~45M, large ~105M trainable parameters (sets dim/layers/heads/dropout/lr)")
    ap.add_argument("--pred_dim", type=int, default=0, help="override the preset")
    ap.add_argument("--pred_layers", type=int, default=0, help="override the preset")
    ap.add_argument("--pred_heads", type=int, default=0, help="override the preset")
    ap.add_argument("--pred_dropout", type=float, default=-1, help="-1 = the preset's")
    ap.add_argument("--token_drop", type=float, default=0.15)
    ap.add_argument("--infonce", type=float, default=0.5)
    ap.add_argument("--comp_weight", type=int, default=2, help="competition questions count this many times")
    args = ap.parse_args(argv)
    pre = PRED_SIZES[args.pred_size]
    for k in ("dim", "layers", "heads", "lr"):
        if not getattr(args, "pred_" + k):
            setattr(args, "pred_" + k, pre[k])
    if args.pred_dim % args.pred_heads:
        raise SystemExit(f"--pred_dim {args.pred_dim} must be divisible by the number of heads ({args.pred_heads})")
    if args.pred_dropout < 0:
        args.pred_dropout = pre["dropout"]
    args.pred_key = "siglip2-jepa" + ("" if args.pred_size == "small" else "-" + args.pred_size)

    import torch
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if dev.type == "cuda" else torch.float32
    os.makedirs(args.work_dir, exist_ok=True)
    if args.cache_from and os.path.isdir(args.cache_from):
        for f in os.listdir(args.cache_from):
            if (f.startswith("emb_") and f.endswith(".npz")) or f == "extra_clean_ids.txt":
                if not os.path.exists(os.path.join(args.work_dir, f)):
                    shutil.copy(os.path.join(args.cache_from, f), args.work_dir)
                    print(f"[cache] copied {f}", flush=True)
    steps = args.steps.split(",")
    train, test, extra = load_data(args)
    E = Emb(args, train + test + extra, "zeroshot" in steps, dev, dtype)

    if "leak" in steps and extra:
        clean = leak_check(args, E, train, test, extra)
    else:
        clean = None
    if args.extra_for_models == "none":
        extra_m = []
    elif args.extra_for_models == "all":
        extra_m = extra
    elif clean is not None:
        extra_m = clean
    else:
        p = os.path.join(args.work_dir, "extra_clean_ids.txt")
        if os.path.exists(p):
            ok = set(open(p, encoding="utf-8").read().split("\n"))
            extra_m = [r for r in extra if r["id"] in ok]
        else:
            print("[warn] no leakage check yet (extra_clean_ids.txt): look-alike/predictor use NO extra questions. "
                  "Run with --steps leak first, or pass --extra_for_models all.", flush=True)
            extra_m = []
    print(f"[data] extra questions used by look-alike / predictor: {len(extra_m)}", flush=True)
    if "lookalike" in steps:
        lookalike(args, E, train, test, extra_m)
    if "predictor" in steps:
        predictor(args, E, train, test, extra_m, dev)
    if "zeroshot" in steps:
        zeroshot(args, E, train, test)


if __name__ == "__main__":
    main(NOTEBOOK_ARGS if "ipykernel" in sys.modules else None)
