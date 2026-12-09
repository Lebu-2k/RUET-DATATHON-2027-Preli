#!/usr/bin/env python3
"""Qwen3.5-9B DoRA fine-tune WITH text RAG (Wikipedia passages in the prompt), on one RTX 3080.

Two steps, run one after the other:

  1) retrieve  (~15-25 min, GPU, once): for every competition question (train + test) and every extra question,
     search the bundle's text_rag index (bge-m3, 315k chunks) with the question + all options AND with the
     question + each single option (so knowledge about each option can be found), keep the best few passages
     (one per article), cut each to the part that mentions the question/option words, and fit the whole context
     into --ctx_tokens Qwen tokens. Banglapedia chunks are left out by default (copyright: all rights reserved).
     Writes rag_ctx.jsonl.

       python qwen9b_rag_3080.py retrieve --data_dir ".../ruet-cse-fest-2-k-27-datathon" \
           --extra_jsonl ".../img_work/extra_clean.jsonl" --extra_image_root ".../external_vqa/images" \
           --rag_dir ".../onneshon_offline_bundle/text_rag"

  2) train / score: exactly qwen9b_dora_3080.py (same flags, same resume/crash safety, same outputs), with the
     retrieved context put in front of every prompt, in training AND in scoring. Defaults changed here:
     --epochs 2, --key qwen3.5-9b-dora-rag, --work_dir ft_work_rag (never resumes the non-RAG run).

       python qwen9b_rag_3080.py train --rag_ctx rag_ctx.jsonl --mode holdout --data_dir ... \
           --extra_jsonl ... --extra_image_root ... --extra_per_epoch 2400 --teacher_npz ... --linear_kernel torch
       python qwen9b_rag_3080.py train --rag_ctx rag_ctx.jsonl --mode score --adapter ft_work_rag/adapter_holdout_fold0_e2 \
           --score_splits test --data_dir ... --linear_kernel torch

Optional: --hints preds/lookalike_hints_holdout.jsonl,preds/lookalike_hints_test.jsonl (from image_lookalike_jepa.py)
also puts the look-alike photos' question/answer in front of the prompt (competition questions only).

Needs qwen9b_dora_3080.py in the same folder, plus:  pip install faiss-cpu pyarrow pandas
"""
import argparse
import json
import os
import re
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
HEADER = "প্রাসঙ্গিক তথ্য (উইকিপিডিয়া থেকে খুঁজে পাওয়া; সব সময় সঠিক বা প্রাসঙ্গিক নাও হতে পারে):\n"


def ctx_key(q, opts):
    """Same question + same options (any order) = same context."""
    return q + "\x1f" + "\x1f".join(sorted(opts))


WORD = re.compile(r"[\wঀ-৿]+")


def words_of(text):
    return [w for w in WORD.findall(text.lower()) if len(w) >= 2]


# ------------------------------------------------------------------------------------------------ 1) retrieve
def embed_queries(texts, args, dev):
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.text_id)
    dtype = torch.float16 if dev.type == "cuda" else torch.float32
    try:
        model = AutoModel.from_pretrained(args.text_id, dtype=dtype)
    except TypeError:
        model = AutoModel.from_pretrained(args.text_id, torch_dtype=dtype)
    model = model.to(dev).eval()
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    out = np.zeros((len(texts), model.config.hidden_size), np.float16)
    t0 = time.time()
    for s in range(0, len(order), args.text_batch):
        ii = order[s:s + args.text_batch]
        enc = tok([texts[i] for i in ii], padding=True, truncation=True, max_length=256, return_tensors="pt").to(dev)
        with torch.no_grad():
            v = F.normalize(model(**enc).last_hidden_state[:, 0].float(), dim=-1)  # bge-m3 dense = CLS
        out[ii] = v.cpu().numpy().astype(np.float16)
        if (s // args.text_batch + 1) % 100 == 0:
            print(f"[embed] {s + len(ii)}/{len(texts)} queries, {(s + len(ii)) / (time.time() - t0):.0f}/s", flush=True)
    del model
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return out


def load_corpus(args):
    import faiss
    import pandas as pd
    files = os.listdir(args.rag_dir)
    idx_f = next((f for f in files if f.endswith(".faiss")), None)
    par_f = "rag_chunks.parquet" if "rag_chunks.parquet" in files else next((f for f in files if f.endswith(".parquet")), None)
    if not idx_f or not par_f:
        raise SystemExit(f"{args.rag_dir}: need a .faiss index and a .parquet chunk table, found {files}")
    chunks = pd.read_parquet(os.path.join(args.rag_dir, par_f))
    index = faiss.read_index(os.path.join(args.rag_dir, idx_f))
    if index.ntotal != len(chunks):
        raise SystemExit(f"index has {index.ntotal} vectors but {par_f} has {len(chunks)} rows: they must match 1:1")
    src = chunks["source"].astype(str).str.lower() if "source" in chunks else pd.Series([""] * len(chunks))
    excl = [x.strip().lower() for x in args.exclude_sources.split(",") if x.strip()]
    allowed = ~src.apply(lambda s: any(x in s for x in excl)).to_numpy()
    print(f"[rag] {len(chunks)} chunks ({idx_f}, {par_f}); sources {src.value_counts().to_dict()}; "
          f"left out ({','.join(excl) or 'none'}): {int((~allowed).sum())}", flush=True)
    return index, chunks, allowed


def search(index, Qv, allowed, k, dev):
    """Exact inner-product search. On a GPU: the index's vectors are copied out once (fp16, ~0.65 GB) and searched
    with matrix products (seconds). Otherwise FAISS on the CPU."""
    import torch
    k_raw = k * 3  # room for left-out sources
    if dev.type == "cuda":
        try:
            n, d = index.ntotal, index.d
            M = torch.empty((n, d), dtype=torch.float16, device=dev)
            for s in range(0, n, 50_000):
                e = min(n, s + 50_000)
                M[s:e] = torch.from_numpy(index.reconstruct_n(s, e - s)).to(dev, torch.float16)
            M[torch.from_numpy(~allowed).to(dev)] = 0
            Q = torch.from_numpy(Qv).to(dev)
            I = np.zeros((len(Qv), k), np.int64)
            S = np.zeros((len(Qv), k), np.float32)
            for s in range(0, len(Qv), 512):
                sc, ix = (Q[s:s + 512] @ M.T).float().topk(k, dim=1)
                S[s:s + 512], I[s:s + 512] = sc.cpu().numpy(), ix.cpu().numpy()
            del M
            torch.cuda.empty_cache()
            return S, I
        except RuntimeError as e:  # e.g. an index type without reconstruct
            print(f"[rag] GPU search unavailable ({str(e).splitlines()[0][:100]}), using FAISS on the CPU", flush=True)
    S, I = index.search(Qv.astype(np.float32), k_raw)
    S2, I2 = np.full((len(Qv), k), -1.0, np.float32), np.full((len(Qv), k), -1, np.int64)
    for r in range(len(Qv)):
        ok = [j for j in range(k_raw) if I[r, j] >= 0 and allowed[I[r, j]]][:k]
        S2[r, :len(ok)], I2[r, :len(ok)] = S[r, ok], I[r, ok]
    return S2, I2


def best_window(text, keys, n_words):
    """The n_words-long stretch of the passage that mentions the question/option words most often."""
    w = text.split()
    if len(w) <= n_words:
        return text
    hit = np.array([1 if any(k in x.lower() for k in keys) else 0 for x in w])
    c = np.convolve(hit, np.ones(n_words, int), "valid")
    s = int(c.argmax()) if c.max() > 0 else 0
    return ("… " if s else "") + " ".join(w[s:s + n_words]) + (" …" if s + n_words < len(w) else "")


def retrieve(argv):
    ap = argparse.ArgumentParser(prog="qwen9b_rag_3080.py retrieve")
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--extra_jsonl", default="", help="the extra questions you will train on (e.g. extra_clean.jsonl)")
    ap.add_argument("--extra_image_root", default="")
    ap.add_argument("--rag_dir", required=True, help="the bundle's text_rag folder (.faiss + rag_chunks.parquet)")
    ap.add_argument("--out", default="rag_ctx.jsonl")
    ap.add_argument("--text_id", default="BAAI/bge-m3")
    ap.add_argument("--qwen_id", default="Qwen/Qwen3.5-9B", help="tokenizer used to measure the context length")
    ap.add_argument("--exclude_sources", default="banglapedia", help="comma list; chunks whose source contains these are skipped")
    ap.add_argument("--k_per_query", type=int, default=8)
    ap.add_argument("--n_ctx", type=int, default=3, help="passages per question (at most one per article)")
    ap.add_argument("--ctx_tokens", type=int, default=320, help="Qwen tokens for the whole context (memory/time!)")
    ap.add_argument("--min_score", type=float, default=0.0, help="drop passages below this bge-m3 cosine")
    ap.add_argument("--text_batch", type=int, default=128)
    args = ap.parse_args(argv)

    import torch
    import qwen9b_dora_3080 as Q
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    rows = Q.load_rows(os.path.join(args.data_dir, "train.jsonl"), args.data_dir)
    tp = os.path.join(args.data_dir, "test.jsonl")
    rows += Q.load_rows(tp, args.data_dir) if os.path.exists(tp) else []
    if args.extra_jsonl:
        root = args.extra_image_root or os.path.dirname(os.path.abspath(args.extra_jsonl))
        rows += [r for r in Q.load_rows(args.extra_jsonl, root, prefix="ext_") if len(r["opts"]) == 5]
    items = {}
    for r in rows:
        items.setdefault(ctx_key(r["q"], r["opts"]), (r["q"], r["opts"]))
    keys = list(items)
    print(f"[rag] {len(rows)} questions, {len(keys)} distinct question+option sets -> {6 * len(keys)} searches", flush=True)
    # 6 searches per question: question + all options, and question + each option
    qtexts = []
    for k in keys:
        q, opts = items[k]
        qtexts.append(q + " " + " | ".join(opts))
        qtexts += [q + " " + o for o in opts]
    index, chunks, allowed = load_corpus(args)
    t0 = time.time()
    Qv = embed_queries(qtexts, args, dev)
    print(f"[rag] embedded {len(qtexts)} queries in {time.time() - t0:.0f}s", flush=True)
    t0 = time.time()
    S, I = search(index, Qv, allowed, args.k_per_query, dev)
    print(f"[rag] searched in {time.time() - t0:.0f}s", flush=True)
    try:
        from transformers import AutoTokenizer
        qtok = AutoTokenizer.from_pretrained(args.qwen_id)
    except Exception as e:  # rough fallback: ~3 Qwen tokens per Bangla word
        print(f"[rag] Qwen tokenizer not available ({str(e)[:80]}): estimating length from words", flush=True)
        qtok = None
    per = max(32, args.ctx_tokens // args.n_ctx - 4)  # room for the separators
    titles = chunks["title"].astype(str).tolist() if "title" in chunks else [""] * len(chunks)
    texts = chunks["text"].astype(str).tolist()
    ntoks, tops = [], []
    with open(args.out, "w", encoding="utf-8") as fh:
        for n, k in enumerate(keys):
            q, opts = items[k]
            best = {}
            for j in range(6):  # best score of each chunk over the 6 searches
                for s, i in zip(S[6 * n + j], I[6 * n + j]):
                    if i >= 0 and allowed[i] and s >= args.min_score and s > best.get(i, -9):
                        best[int(i)] = float(s)
            chosen, seen_t = [], set()
            for i, s in sorted(best.items(), key=lambda t: -t[1]):
                if titles[i] in seen_t:
                    continue
                seen_t.add(titles[i])
                chosen.append((i, s))
                if len(chosen) == args.n_ctx:
                    break
            kw = set(words_of(q + " " + " ".join(opts)))
            parts = []
            for m, (i, s) in enumerate(chosen):
                body = texts[i]
                if body.startswith(titles[i] + ":"):
                    body = body[len(titles[i]) + 1:].strip()
                seg = best_window(body, kw, max(20, int(per / 3.0)))  # Bangla: ~3 Qwen tokens per word
                piece = f"[{m + 1}] {titles[i]}: {seg}"
                if qtok is not None:
                    ids = qtok(piece, add_special_tokens=False)["input_ids"]
                    if len(ids) > per:
                        piece = qtok.decode(ids[:per]).rstrip() + " …"
                parts.append(piece)
            ctx = "\n".join(parts)
            nt = len(qtok(ctx, add_special_tokens=False)["input_ids"]) if qtok is not None else int(len(ctx.split()) * 3)
            ntoks.append(nt)
            tops.append(chosen[0][1] if chosen else 0.0)
            fh.write(json.dumps(dict(q=q, opts=sorted(opts), ctx=ctx, titles=[titles[i] for i, _ in chosen],
                                     scores=[round(s, 4) for _, s in chosen]), ensure_ascii=False) + "\n")
    ntoks, tops = np.array(ntoks), np.array(tops)
    print(f"[rag] wrote {args.out}: {len(keys)} contexts | context length {ntoks.mean():.0f} tokens on average "
          f"(max {ntoks.max()}, budget {args.ctx_tokens}) | best passage cosine: median {np.median(tops):.3f}, "
          f"{(tops >= 0.6).mean():.0%} >= 0.6", flush=True)


# ------------------------------------------------------------------------------------------------ 2) train / score
def train(argv):
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--rag_ctx", default="", help="rag_ctx.jsonl from the retrieve step")
    ap.add_argument("--hints", default="", help="comma list of lookalike_hints_*.jsonl from image_lookalike_jepa.py: "
                    "adds the look-alike photos' questions/answers to the prompt (holdout file for train + held-out, "
                    "test file for test)")
    known, rest = ap.parse_known_args(argv)
    if not known.rag_ctx and not known.hints:
        raise SystemExit("give --rag_ctx and/or --hints")
    ctx = {}
    if known.rag_ctx:
        with open(known.rag_ctx, encoding="utf-8") as fh:
            for line in fh:
                d = json.loads(line)
                ctx[ctx_key(d["q"], d["opts"])] = d["ctx"]
        print(f"[rag] {len(ctx)} contexts from {known.rag_ctx}", flush=True)
    import qwen9b_dora_3080 as Q
    hints = {}
    if known.hints:  # hint files are keyed by question id: map ids to question+options via the competition files
        dd = argparse.ArgumentParser(add_help=False)
        dd.add_argument("--data_dir", required=True)
        data_dir = dd.parse_known_args(rest)[0].data_dir
        by_id = {}
        for split in ("train", "test"):
            f = os.path.join(data_dir, f"{split}.jsonl")
            if os.path.exists(f):
                by_id.update({r["id"]: ctx_key(r["q"], r["opts"]) for r in Q.load_rows(f, data_dir)})
        for f in known.hints.split(","):
            with open(f, encoding="utf-8") as fh:
                for line in fh:
                    d = json.loads(line)
                    if d.get("hint_bn") and d["id"] in by_id:
                        hints[by_id[d["id"]]] = d["hint_bn"]
        print(f"[rag] look-alike hints for {len(hints)} competition questions (extra questions get none)", flush=True)
    orig = Q.build_prompt
    count = {"n": 0, "miss": 0, "said": False}

    def build_prompt(q, opts, perm, key):
        system, user = orig(q, opts, perm, key)
        k = ctx_key(q, opts)
        c, h = ctx.get(k), hints.get(k)
        count["n"] += 1
        parts = ([h] if h else []) + ([HEADER + c] if c else [])
        if parts:
            user = "\n\n".join(parts) + "\n\n" + user
        if ctx and not c:
            count["miss"] += 1
        if count["n"] == 300 and not count["said"]:
            count["said"] = True
            print(f"[rag] context found for {1 - count['miss'] / 300:.0%} of the first 300 prompts", flush=True)
            if count["miss"] > 15:
                print("[rag] WARNING: many questions have no context. Run retrieve with the same --data_dir and "
                      "--extra_jsonl you train with.", flush=True)
        return system, user
    Q.build_prompt = build_prompt  # qwen9b_dora_3080.main() looks the function up in its module at call time
    defaults = {"--epochs": "2", "--key": "qwen3.5-9b-dora-rag", "--work_dir": "ft_work_rag"}
    for flag, val in defaults.items():
        if not any(a == flag or a.startswith(flag + "=") for a in rest):
            rest += [flag, val]
    sys.argv = [os.path.join(HERE, "qwen9b_dora_3080.py")] + rest
    print("[rag] running qwen9b_dora_3080.py " + " ".join(rest), flush=True)
    Q.main()


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in ("retrieve", "train"):
        raise SystemExit(__doc__)
    (retrieve if sys.argv[1] == "retrieve" else train)(sys.argv[2:])
