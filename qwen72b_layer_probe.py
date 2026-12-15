# %% [markdown]
# # অন্বেষণ — 72B teacher probe: Qwen2.5-VL-72B on 2 × T4, one layer at a time
#
# **Question this answers:** would a 72B vision model, zero-shot, help us as a teacher? It scores the
# 596 held-out questions (fold 0) and compares with our own models' held-out scores.
#
# **How a 72B model runs on 32 GB of GPU memory.** The 4-bit model is 43 GB, so it cannot sit on the GPUs.
# A multiple-choice question needs only ONE forward pass (we read the probability of the letters A–E;
# nothing is generated), so the model can run layer by layer:
# 1. every question's image + text is turned into vectors (the "hidden states"), which stay on the GPUs;
# 2. layer 1 is loaded, all questions go through it, layer 1 is thrown away; then layer 2, ... layer 80;
# 3. the last layer's output at the final position gives the scores of A–E.
#
# The weight files are downloaded one by one (≈4 GB each) while the GPUs work, and deleted after use, so the
# disk never holds more than a few of them. Each 4-bit layer is unpacked to fp16 on the GPU (exact AWQ
# arithmetic), so the computation is ordinary fp16.
#
# **Run:** Accelerator GPU T4 x2, Internet ON (downloads the model: allowed for training/teacher notebooks).
# Attach the competition data and, for the comparison, any dataset holding our held-out score files
# (`*__train__*.npz`, e.g. Onneshon GemmaQwen Balsal). Optional Kaggle secret `HF_TOKEN` (faster downloads).
#
# **Output:** `qwen2.5-vl-72b-zs__train__bnsys__<perms>__s0of1.npz` (team format, held-out rows; the stacker
# picks it up like any other member) + `probe_report.json` + a verdict printed at the end.
#
# Model: Qwen/Qwen2.5-VL-72B-Instruct-AWQ (Qwen licence, open weights). Expected time ≈ 1–1.5 h for the
# held-out split with 2 option orders (the notebook prints a measured estimate after the first layer).

# %% Settings
MODEL_ID = "Qwen/Qwen2.5-VL-72B-Instruct-AWQ"
SPLIT = "heldout"            # heldout = fold 0 (596) | train = all 2,976 | test = the 3,947 test questions
ORDERS = ("id", "rev")       # option orders scored per question: id = as given, rev = reversed (removes letter bias)
PROMPT = "bnsys"             # the team's Bangla system prompt (same wording as our Qwen runs)
MAX_IMAGE_TOKENS = 640       # image size given to the model (each token = a 28×28 pixel patch)
LIMIT = 0                    # >0: only the first N questions (quick test)
KEY = "qwen2.5-vl-72b-zs"    # run name in the output file
OUT_DIR = "/kaggle/working" if __import__("os").path.isdir("/kaggle/working") else "out"
SHARD_DIR = "/tmp/q72_shards"
KEEP_SHARDS = None           # None = keep the weight files on disk when there is room (needed only for several passes)
HIDDEN_BUDGET_GB = 7.0       # per GPU, for the questions' hidden states; more questions than fit → several passes
MAX_HOURS = 11.3             # stop early (with a message) if the measured speed says the run cannot finish
OURS_GLOBS = ["*__train__*.npz"]   # our held-out score files to compare with (searched under the input folder)
INPUT = "/kaggle/input"
DTYPE = "float16"            # computation precision on GPU ("float32" / "bfloat16" for CPU tests)

# %% Imports, data helpers (same parsing and same fold 0 as all team scripts)
import gc
import glob
import json
import os
import re
import shutil
import threading
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")  # less fragmentation (set before torch)
import numpy as np
import torch

LETTERS = "ABCDE"
PROMPTS = {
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
PERMS = {"id": (0, 1, 2, 3, 4), "rev": (4, 3, 2, 1, 0)}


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


def _find_image(img, root):
    if not img:
        return None
    img = str(img).replace("\\", "/")
    cands = [img] if os.path.isabs(img) else [os.path.join(root, img)]
    base = os.path.basename(img)
    cands += [os.path.join(root, base), os.path.join(root, "images", base)]
    for c in cands:
        if os.path.exists(c):
            return c
    return cands[0]


def load_rows(path, root):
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
            r["id"] = str(_first(r, ["id", "qid", "question_id"]) or f"row{n}")
            r["img_path"] = _find_image(_first(r, ["image", "image_path", "img", "image_file", "file_name"]), root)
            rows.append(r)
    return rows


def folds_for(rows, k=5, seed=42):
    """The team's split: fold 0 = the same 596 held-out questions."""
    from sklearn.model_selection import StratifiedKFold
    y = np.array([r["y"] for r in rows])
    f = np.zeros(len(rows), int)
    for i, (_, va) in enumerate(StratifiedKFold(k, shuffle=True, random_state=seed).split(np.zeros(len(y)), y)):
        f[va] = i
    return f


def open_rgb(path):
    from PIL import Image, ImageOps
    with Image.open(path) as im0:
        im = ImageOps.exif_transpose(im0)
        if im.mode in ("RGBA", "LA", "PA") or (im.mode == "P" and "transparency" in im.info):
            im = im.convert("RGBA")
            bg = Image.new("RGB", im.size, (255, 255, 255))
            bg.paste(im, mask=im.split()[-1])
            im = bg
        im = im.convert("RGB")
    if min(im.size) < 32:
        im = im.resize((max(32, im.size[0]), max(32, im.size[1])))
    return im


def find_comp_dir():
    hits = sorted(glob.glob(os.path.join(INPUT, "**", "train.jsonl"), recursive=True))
    if not hits:
        raise SystemExit(f"no train.jsonl under {INPUT}: attach the competition data")
    return os.path.dirname(hits[0])


# %% Model files: config, processor, and the weight index (no weights yet)
def hf_token():
    t = os.environ.get("HF_TOKEN")
    if t:
        return t
    try:
        from kaggle_secrets import UserSecretsClient
        return UserSecretsClient().get_secret("HF_TOKEN")
    except Exception:
        return None


def model_file(name):
    if os.path.isdir(MODEL_ID):
        return os.path.join(MODEL_ID, name)
    from huggingface_hub import hf_hub_download
    return hf_hub_download(MODEL_ID, name, token=hf_token())


class Weights:
    """Reads tensors from the model's .safetensors files, downloading each file when first needed (the next one
    is fetched in the background) and deleting it once nothing still needs it."""

    def __init__(self, stages, keep):
        idx = model_file("model.safetensors.index.json") if self._has_index() else None
        if idx:
            self.where = json.load(open(idx))["weight_map"]
        else:  # single-file model (small test models)
            from safetensors import safe_open
            with safe_open(model_file("model.safetensors"), "pt") as f:
                self.where = {k: "model.safetensors" for k in f.keys()}
        self.keep, self.paths, self.lock = keep, {}, threading.Lock()
        self.pool = ThreadPoolExecutor(1)
        self.pending = {}
        # which stages use which file, to know when a file can go
        self.plan = []  # list of (stage name, files)
        for name, keys in stages:
            self.plan.append((name, sorted({self.where[k] for k in keys})))

    @staticmethod
    def _has_index():
        if os.path.isdir(MODEL_ID):
            return os.path.exists(os.path.join(MODEL_ID, "model.safetensors.index.json"))
        from huggingface_hub import HfApi
        return any(s.rfilename == "model.safetensors.index.json"
                   for s in HfApi().model_info(MODEL_ID, token=hf_token()).siblings)

    def _fetch(self, fname):
        if os.path.isdir(MODEL_ID):
            return os.path.join(MODEL_ID, fname)
        from huggingface_hub import hf_hub_download
        t0 = time.time()
        p = hf_hub_download(MODEL_ID, fname, local_dir=SHARD_DIR, token=hf_token())
        print(f"[weights] downloaded {fname} ({os.path.getsize(p) / 1e9:.1f} GB, {time.time() - t0:.0f} s)", flush=True)
        return p

    def prefetch(self, fname):
        with self.lock:
            if fname not in self.paths and fname not in self.pending:
                self.pending[fname] = self.pool.submit(self._fetch, fname)

    def path(self, fname):
        with self.lock:
            fut = self.pending.pop(fname, None)
        if fut is not None:
            self.paths[fname] = fut.result()
        elif fname not in self.paths:
            self.paths[fname] = self._fetch(fname)
        return self.paths[fname]

    def get(self, keys, device, dtype):
        from safetensors import safe_open
        by_file = {}
        for k in keys:
            by_file.setdefault(self.where[k], []).append(k)
        out = {}
        for fname, ks in by_file.items():
            with safe_open(self.path(fname), "pt", device="cpu") as f:
                for k in ks:
                    out[k] = f.get_tensor(k)
        return out

    def done_with(self, stage_index):
        """Delete files that no later stage needs; start fetching the next stage's files."""
        later = {f for _, fs in self.plan[stage_index + 1:] for f in fs}
        for f in self.plan[stage_index][1]:
            if f not in later and not self.keep and not os.path.isdir(MODEL_ID) and f in self.paths:
                try:
                    os.remove(self.paths.pop(f))
                except OSError:
                    pass
        for _, fs in self.plan[stage_index + 1:stage_index + 3]:
            for f in fs:
                self.prefetch(f)


AWQ_REVERSE_ORDER = [0, 4, 1, 5, 2, 6, 3, 7]


def awq_dequant(qweight, qzeros, scales, group, device, dtype, chunk=256):
    """AWQ 'gemm' 4-bit → dense weight (out, in), as torch.nn.Linear stores it. Works in slices of output columns
    so the temporary memory stays small (a 72B MLP matrix would otherwise need several GB)."""
    qzeros, scales = qzeros.to(device), scales.to(device)
    n_in, n_pack = qweight.shape
    out = torch.empty(n_pack * 8, n_in, device=device, dtype=dtype)
    shifts = torch.arange(0, 32, 4, device=device, dtype=torch.int32)
    rev = torch.tensor(AWQ_REVERSE_ORDER, device=device)
    for c0 in range(0, n_pack, chunk):
        c1 = min(n_pack, c0 + chunk)
        order = (torch.arange(c0 * 8, c1 * 8, device=device).view(-1, 8)[:, rev] - c0 * 8).reshape(-1)
        qw = qweight[:, c0:c1].to(device)
        iw = torch.bitwise_right_shift(qw[:, :, None], shifts).reshape(n_in, -1)[:, order] & 0xF
        iz = torch.bitwise_right_shift(qzeros[:, c0:c1, None], shifts).reshape(qzeros.shape[0], -1)[:, order] & 0xF
        sc = scales[:, c0 * 8:c1 * 8].float()
        w = (iw.view(-1, group, iw.shape[1]) - iz[:, None, :]).float() * sc[:, None, :]  # (groups, group, cols)
        out[c0 * 8:c1 * 8] = w.reshape(n_in, -1).t().to(dtype)
        del qw, iw, iz, sc, w
    return out


def dense_state(raw, prefix, device, dtype, group):
    """{module name: tensor} for one block, unpacking AWQ triples (qweight/qzeros/scales) into .weight."""
    out = {}
    for k, v in raw.items():
        name = k[len(prefix):]
        if name.endswith(".qweight"):
            base = name[: -len(".qweight")]
            out[base + ".weight"] = awq_dequant(v, raw[prefix + base + ".qzeros"], raw[prefix + base + ".scales"],
                                                group, device, dtype)
        elif name.endswith((".qzeros", ".scales")):
            continue
        else:
            out[name] = v.to(device=device, dtype=dtype if v.is_floating_point() else v.dtype)
    return out


# %% Positions for one image + text (Qwen2.5-VL "M-RoPE": text tokens share one counter; image tokens get
# (time, row, column) positions). Written out here so it does not depend on the transformers version.
def mrope_positions(ids, grid_thw, image_token_id, merge):
    ids = ids.tolist()
    pos = [[], [], []]
    nxt, i, img = 0, 0, 0
    while i < len(ids):
        if ids[i] == image_token_id:
            t, h, w = [int(x) for x in grid_thw[img]]
            h, w = h // merge, w // merge
            for tt in range(t):
                for hh in range(h):
                    for ww in range(w):
                        pos[0].append(nxt + tt)
                        pos[1].append(nxt + hh)
                        pos[2].append(nxt + ww)
            nxt = max(nxt + t, nxt + h, nxt + w)
            i += t * h * w
            img += 1
        else:
            for d in range(3):
                pos[d].append(nxt)
            nxt += 1
            i += 1
    return torch.tensor(pos, dtype=torch.long)[:, None, :]  # (3, 1, L)


# %% Score: vision + embeddings → 80 layers (streamed) → letters
def letter_ids(tok):
    ids = []
    for L in LETTERS:
        t = tok.encode(L, add_special_tokens=False)
        assert len(t) == 1, (L, t)
        ids.append(t[0])
    return ids


def run_probe(items, cfg, proc, devices, dtype, log=print):
    """items: list of dict(img=PIL image, text=chat text). Returns (N, 5) log-probs over the letters."""
    from transformers import Qwen2_5_VLForConditionalGeneration
    t_start = time.time()
    tcfg = getattr(cfg, "text_config", cfg)
    vcfg = cfg.vision_config
    for c in (cfg, tcfg, vcfg):
        c._attn_implementation = "sdpa"
    with torch.device("meta"):
        skel = Qwen2_5_VLForConditionalGeneration(cfg)
    inner = skel.model
    visual = getattr(inner, "visual", None) or getattr(skel, "visual")
    lm = getattr(inner, "language_model", None) or inner
    n_layers = tcfg.num_hidden_layers
    group = getattr(cfg, "awq_group", 128)
    # weight names in the file: old layout (model.layers.*, visual.*) or new (model.language_model.*, model.visual.*)
    idx_path = model_file("model.safetensors.index.json") if Weights._has_index() else None
    if idx_path:
        all_keys = list(json.load(open(idx_path))["weight_map"])
    else:
        from safetensors import safe_open
        with safe_open(model_file("model.safetensors"), "pt") as f:
            all_keys = list(f.keys())
    vis_keys = [k for k in all_keys if re.match(r"^(model\.)?visual\.", k)]
    emb_key = next(k for k in all_keys if k.endswith("embed_tokens.weight"))
    norm_key = next(k for k in all_keys if re.match(r"^model\.(language_model\.)?norm\.weight$", k))
    head_key = next((k for k in all_keys if k.startswith("lm_head.")), None) or emb_key  # tied (small models)
    layer_keys = {i: [] for i in range(n_layers)}
    layer_prefix = {}
    for k in all_keys:
        m = re.match(r"^(model\.(?:language_model\.)?layers\.(\d+)\.)", k)
        if m:
            layer_keys[int(m.group(2))].append(k)
            layer_prefix[int(m.group(2))] = m.group(1)
    stages = [("vision+embed", vis_keys + [emb_key])] + [(f"layer {i}", layer_keys[i]) for i in range(n_layers)] + \
             [("head", [norm_key, head_key])]
    keep = KEEP_SHARDS
    if keep is None:  # keeping all 43 GB of weight files only matters when there is more than one pass
        os.makedirs(SHARD_DIR, exist_ok=True)
        keep = shutil.disk_usage(SHARD_DIR).free / 1e9 > 60
    W = Weights(stages, keep=keep)
    for f in W.plan[0][1] + W.plan[1][1]:
        W.prefetch(f)

    tok = proc.tokenizer
    lids = letter_ids(tok)
    image_token_id = cfg.image_token_id
    merge = vcfg.spatial_merge_size

    # ---- tokenise every item (cheap) and split into passes that fit the per-GPU memory budget
    enc = []
    for it in items:
        e = proc(text=[it["text"]], images=[it["img"]], return_tensors="pt")
        enc.append(e)
    lens = [int(e["input_ids"].shape[1]) for e in enc]
    bytes_per = [L * tcfg.hidden_size * torch.tensor([], dtype=dtype).element_size() for L in lens]
    budget = HIDDEN_BUDGET_GB * 1e9 * len(devices)
    passes, cur, acc = [], [], 0.0
    for i, b in enumerate(bytes_per):
        if cur and acc + b > budget:
            passes.append(cur)
            cur, acc = [], 0.0
        cur.append(i)
        acc += b
    passes.append(cur)
    log(f"[probe] {len(items)} sequences, {np.mean(lens):.0f} tokens on average (max {max(lens)}), "
        f"{len(passes)} pass(es) over the {n_layers} layers, devices {devices}, keep weight files: {keep}")
    if len(passes) > 1 and not keep:
        log("[probe] note: several passes without keeping the weight files means downloading them again per pass")

    out = np.full((len(items), 5), np.nan, np.float32)
    LayerCls = type(lm.layers[0])
    RotCls = type(lm.rotary_emb)
    for p_i, members in enumerate(passes):
        if p_i > 0:  # restart the stage plan for the next pass
            for f in W.plan[0][1] + W.plan[1][1]:
                W.prefetch(f)
        # ---- stage 0: vision (fp32 for safety) + token embeddings, on device 0; results go to their device
        dev0 = devices[0]
        raw = W.get(vis_keys + [emb_key], "cpu", None)
        vprefix = re.match(r"^((model\.)?visual\.)", vis_keys[0]).group(1)
        vstate = {k[len(vprefix):]: v for k, v in raw.items() if k.startswith(vprefix)}
        vis_dtype = torch.float32
        visual_real = type(visual)._from_config(vcfg) if hasattr(type(visual), "_from_config") else type(visual)(vcfg)
        visual_real.load_state_dict({k: v.to(vis_dtype) for k, v in vstate.items()}, strict=True)
        visual_real = visual_real.to(dev0, vis_dtype).eval()
        del vstate
        # (a) images first, alone on GPU 0; features (small) wait on the CPU. Nothing else is on the GPUs yet.
        feats_cpu = {}
        with torch.no_grad():
            for i in members:
                e = enc[i]
                ck = items[i].get("img_key", ("item", i))
                if ck in feats_cpu:
                    continue
                o = visual_real(e["pixel_values"].to(dev0, vis_dtype), grid_thw=e["image_grid_thw"].to(dev0))
                feats = (o.pooler_output if hasattr(o, "pooler_output") else o)
                if isinstance(feats, (list, tuple)):
                    feats = torch.cat(list(feats), 0)
                feats_cpu[ck] = feats.to("cpu", dtype)
                del o, feats
        del visual_real
        gc.collect()
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
        # (b) token embeddings on the CPU (the 2.5 GB table never goes to a GPU), image features inserted, then
        # each question's hidden states go to the GPU with the least load. GPU 0 also unpacks every layer's
        # weights, so it gets ~15% fewer questions.
        emb = raw[emb_key].to(dtype)
        del raw
        H, POS, LAST, DEV = {}, {}, {}, {}
        dev_load = {d: 0 for d in devices}
        for i in members:
            e = enc[i]
            d = min(devices, key=lambda x: dev_load[x] * (1.15 if x == dev0 and len(devices) > 1 else 1.0))
            dev_load[d] += lens[i]
            ids = e["input_ids"][0]
            feats = feats_cpu[items[i].get("img_key", ("item", i))]
            h = emb[ids]
            mask = ids == image_token_id
            assert int(mask.sum()) == feats.shape[0], (int(mask.sum()), feats.shape)
            h[mask] = feats
            H[i] = h[None].to(d)
            POS[i] = mrope_positions(ids, e["image_grid_thw"], image_token_id, merge).to(d)
            LAST[i], DEV[i] = lens[i] - 1, d
        del emb, feats_cpu
        gc.collect()
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
        W.done_with(0)
        log(f"[probe] pass {p_i + 1}: vision + embeddings done at {(time.time() - t_start) / 60:.1f} min")
        # ---- rotary tables once per item (they do not change between layers)
        rot = {}
        for d in devices:  # the constructor's arguments differ between transformers versions
            with torch.device(d):
                try:
                    rot[d] = RotCls(config=tcfg)
                except TypeError:
                    rot[d] = RotCls(tcfg, device=d)
        PE = {}
        with torch.no_grad():
            for i in members:
                cos, sin = rot[DEV[i]](H[i], POS[i])
                PE[i] = (cos, sin)
        # ---- the layers
        mods = {}
        for d in devices:
            with torch.device(d):
                m = LayerCls(tcfg, 0)
            mods[d] = m.to(dtype).eval()
        t_layers = time.time()
        for li in range(n_layers):
            raw = W.get(layer_keys[li], "cpu", None)
            st = dense_state(raw, layer_prefix[li], devices[0], dtype, group)  # unpack once, copy to the other GPU
            for d in devices:
                mods[d].load_state_dict(st if d == devices[0] else {k: v.to(d) for k, v in st.items()}, strict=True)
            del raw, st
            W.done_with(li + 1)
            with torch.no_grad():
                for i in members:  # items alternate between devices, so both GPUs stay busy
                    r = mods[DEV[i]](H[i], attention_mask=None, position_ids=None, position_embeddings=PE[i])
                    H[i] = r[0] if isinstance(r, tuple) else r
            if li == 0 or (li + 1) % 10 == 0 or li + 1 == n_layers:
                bad = sum(int(not torch.isfinite(H[i]).all()) for i in members[:50])
                el = time.time() - t_layers
                eta = el / (li + 1) * (n_layers - li - 1)
                log(f"[probe] pass {p_i + 1}: layer {li + 1}/{n_layers} | {el / 60:.1f} min in layers | "
                    f"about {eta / 60:.0f} min left in this pass | non-finite: {bad}/{min(50, len(members))}")
                if li == 0:
                    total_h = (time.time() - t_start + eta * 1.05 + (len(passes) - 1) * (el * n_layers)) / 3600
                    log(f"[probe] estimated total {total_h:.1f} h")
                    if total_h > MAX_HOURS:
                        raise SystemExit(f"estimated {total_h:.1f} h > MAX_HOURS={MAX_HOURS}: lower MAX_IMAGE_TOKENS, "
                                         "use one order, or score fewer questions per run")
        del mods
        # ---- final norm + the 5 letter rows of the output layer
        raw = W.get([norm_key, head_key], "cpu", None)
        normw = raw[norm_key]
        head5 = raw[head_key][lids]
        W.done_with(len(stages) - 1)
        eps = tcfg.rms_norm_eps
        with torch.no_grad():
            for i in members:
                x = H[i][0, LAST[i]].float()
                x = x * torch.rsqrt(x.pow(2).mean() + eps) * normw.to(x.device).float()
                lg = head5.to(x.device).float() @ x
                out[i] = torch.log_softmax(lg, -1).cpu().numpy()
        del H, POS, PE
        gc.collect()
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
    log(f"[probe] done in {(time.time() - t_start) / 60:.1f} min")
    return out


# %% Build the questions, run, save in the team format
def build_items(rows, proc):
    items, where = [], []
    for qi, r in enumerate(rows):
        img = open_rgb(r["img_path"])
        for o in ORDERS:
            perm = PERMS[o]
            p = PROMPTS[PROMPT]
            block = "\n".join(p["opt"].format(L=L, x=r["opts"][j]) for L, j in zip(LETTERS, perm))
            msgs = ([{"role": "system", "content": p["system"]}] if p["system"] else []) + \
                   [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": p["user"].format(
                       q=r["q"], opts=block)}]}]
            text = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
            items.append(dict(img=img, text=text, img_key=r["id"]))
            where.append((qi, perm))
    return items, where


def to_option_probs(lp, where, n):
    """letter log-probs → probabilities in the original option order, shape (n, views, 5)."""
    P = np.full((n, len(ORDERS), 5), np.nan, np.float32)
    v = {}
    for k, (qi, perm) in enumerate(where):
        j = v.get(qi, 0)
        v[qi] = j + 1
        pr = np.exp(lp[k])
        for slot, opt in enumerate(perm):
            P[qi, j, opt] = pr[slot]
    return P


def save_run(rows, P, split, meta):
    os.makedirs(OUT_DIR, exist_ok=True)
    perms = "id" if len(ORDERS) == 1 else "rev"
    path = os.path.join(OUT_DIR, f"{KEY}__{split}__{PROMPT}__{perms}__s0of1.npz")
    np.savez(path, ids=np.array([r["id"] for r in rows]), probs=P,
             mass=np.full(P.shape[:2], np.nan, np.float32), ntok=np.zeros(len(rows), np.int32),
             secs=np.zeros(len(rows), np.float32), nan=~np.isfinite(P).all(-1),
             meta=np.array(json.dumps(dict(meta, key=KEY, split=split, prompt=PROMPT, perms=perms,
                                           perm_list=[list(PERMS[o]) for o in ORDERS]), ensure_ascii=False)))
    print(f"[saved] {path}", flush=True)
    return path


def main():
    from transformers import AutoConfig, AutoProcessor
    comp = find_comp_dir()
    train = load_rows(os.path.join(comp, "train.jsonl"), comp)
    if SPLIT in ("heldout", "train"):
        fold = folds_for(train)
        rows = [r for r, f in zip(train, fold) if f == 0] if SPLIT == "heldout" else train
        split = "train"
    else:
        rows = load_rows(os.path.join(comp, "test.jsonl"), comp)
        split = "test"
    if LIMIT:
        rows = rows[:LIMIT]
    print(f"[data] {SPLIT}: {len(rows)} questions × {len(ORDERS)} orders", flush=True)
    cfg = AutoConfig.from_pretrained(MODEL_ID, token=hf_token())
    qc = getattr(cfg, "quantization_config", None)
    cfg.quantization_config = None  # we unpack the 4-bit weights ourselves
    cfg.awq_group = (qc or {}).get("group_size", 128) if isinstance(qc, dict) else 128
    proc = AutoProcessor.from_pretrained(MODEL_ID, token=hf_token(), min_pixels=64 * 28 * 28,
                                         max_pixels=MAX_IMAGE_TOKENS * 28 * 28)
    devices = [torch.device(f"cuda:{i}") for i in range(torch.cuda.device_count())] or [torch.device("cpu")]
    dtype = getattr(torch, DTYPE) if devices[0].type == "cuda" or DTYPE != "float16" else torch.float32
    items, where = build_items(rows, proc)
    lp = run_probe(items, cfg, proc, devices, dtype)
    P = to_option_probs(lp, where, len(rows))
    path = save_run(rows, P, split, dict(model=MODEL_ID, max_image_tokens=MAX_IMAGE_TOKENS))
    if SPLIT == "heldout" or (SPLIT == "train"):
        compare(rows, P)
    return path


# %% Comparison with our models on the same questions: accuracy, questions it rescues, and a blend test
def compare(rows, P):
    y = np.array([r["y"] for r in rows])
    ids = [r["id"] for r in rows]
    lp72 = np.log(np.clip(P, 1e-9, 1)).mean(1)
    rep = {"n": len(rows), "acc_72b": float((lp72.argmax(1) == y).mean())}
    print(f"\n[compare] 72B zero-shot on {len(rows)} held-out questions: {rep['acc_72b']:.4f}", flush=True)
    ours = {}
    for g in OURS_GLOBS:
        for f in sorted(glob.glob(os.path.join(INPUT, "**", g), recursive=True)):
            name = os.path.basename(f)
            if name.startswith(KEY) or "26b" in name:
                continue
            try:
                z = np.load(f, allow_pickle=False)
                pos = {str(k): i for i, k in enumerate(z["ids"])}
                if not all(i in pos for i in ids):
                    continue
                pr = z["probs"][[pos[i] for i in ids]]
                ours.setdefault(name.split("__")[0], np.log(np.clip(pr, 1e-9, 1)).mean(1))
            except Exception as ex:
                print(f"[compare] skip {name}: {ex}")
    if not ours:
        print("[compare] none of our held-out files found under", INPUT, "- attach them for the comparison")
        json.dump(rep, open(os.path.join(OUT_DIR, "probe_report.json"), "w"), indent=1)
        return rep
    for k, v in ours.items():
        rep[f"acc_{k}"] = float((v.argmax(1) == y).mean())
        print(f"[compare] {k:28s} {rep[f'acc_{k}']:.4f}")
    from sklearn.model_selection import StratifiedKFold

    def zs(lp):  # per-member standardisation of log-probs so a single weight means the same for every member
        lp = lp - lp.max(1, keepdims=True)
        return lp / (lp.std() + 1e-9)

    base = np.mean([zs(v) for v in ours.values()], 0)
    rep["acc_ours_avg"] = float((base.argmax(1) == y).mean())
    ours_ok, big_ok = base.argmax(1) == y, lp72.argmax(1) == y
    rep["rescued"] = int((~ours_ok & big_ok).sum())
    rep["both_wrong"] = int((~ours_ok & ~big_ok).sum())
    rep["ours_wrong"] = int((~ours_ok).sum())
    print(f"[compare] our models averaged: {rep['acc_ours_avg']:.4f} | of their {rep['ours_wrong']} mistakes the 72B "
          f"gets {rep['rescued']} right")
    grid = np.linspace(0, 1.5, 16)
    acc_cv, acc_base = [], []
    for tr, va in StratifiedKFold(5, shuffle=True, random_state=0).split(base, y):
        best = max(grid, key=lambda w: ((base[tr] + w * zs(lp72)[tr]).argmax(1) == y[tr]).mean())
        acc_cv.append(((base[va] + best * zs(lp72)[va]).argmax(1) == y[va]).mean())
        acc_base.append((base[va].argmax(1) == y[va]).mean())
    rep["blend_cv"], rep["base_cv"] = float(np.mean(acc_cv)), float(np.mean(acc_base))
    gain = rep["blend_cv"] - rep["base_cv"]
    print(f"[compare] adding the 72B (weight chosen by 5-fold CV): {rep['base_cv']:.4f} -> {rep['blend_cv']:.4f} "
          f"({gain * 100:+.1f} points, {gain * len(rows):+.0f} questions)")
    verdict = ("USE IT as a teacher: score train + test next (SPLIT='train', then 'test')" if gain >= 0.015 else
               "BORDERLINE: try it in the full stacker before spending more GPU time" if gain >= 0.005 else
               "SKIP: it does not add to our models")
    rep["verdict"] = verdict
    print(f"[compare] verdict: {verdict}")
    json.dump(rep, open(os.path.join(OUT_DIR, "probe_report.json"), "w"), indent=1)
    return rep


if __name__ == "__main__":
    main()
