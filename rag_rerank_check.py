#!/usr/bin/env python3
"""RAG check WITHOUT retraining, on one RTX 3080: does Wikipedia context help the Qwen DoRA you already have?

Three steps (all on the 596 held-out questions = fold 0, the same split as every other team number):

  1) retrieve  (~5-10 min for the held-out set): bge-m3 search over the bundle's text_rag index (6 searches per
     question, as in qwen9b_rag_3080.py), keep ~24 candidate passages (one per article), RERANK them with
     bge-reranker-v2-m3 (reads question+options and passage together), keep the best 2, and log the reranker
     scores. Writes rag_ctx_rr.jsonl (same format as qwen9b_rag_3080.py's rag_ctx.jsonl, plus rr scores).

       python rag_rerank_check.py retrieve --data_dir ".../ruet-cse-fest-2-k-27-datathon" \
           --rag_dir ".../onneshon_offline_bundle/text_rag" --splits holdout

  2) score the held-out set with your EXISTING held-out adapter twice (~20-30 min each, nothing is trained):
       # without context (skip if you already have this exact run in preds/)
       python qwen9b_dora_3080.py --mode score --adapter ft_work/adapter_holdout_fold0_e3 \
           --score_splits holdout --key qwen9b-dora-e3-noctx --data_dir ... --linear_kernel torch
       # with the reranked context in front of the prompt
       python qwen9b_rag_3080.py train --rag_ctx rag_ctx_rr.jsonl --mode score \
           --adapter ft_work/adapter_holdout_fold0_e3 --score_splits holdout \
           --key qwen9b-dora-e3-ctx --data_dir ... --linear_kernel torch

  3) stack (CPU, seconds): 5-fold CV stacker on the 596 questions, comparing
       base  = your members (e.g. the tiled 31B) + Qwen without context
       +ctx  = base + Qwen with context (always)
       gated = base + Qwen with context, whose weight switches on only when the reranker's top score >= a threshold
               (threshold picked inside each training fold, never on the fold being scored)
     and prints accuracy, the McNemar fixed/broken count against base, and accuracy by reranker-score bucket.

       python rag_rerank_check.py stack --data_dir ... --rag rag_ctx_rr.jsonl \
           --noctx preds/qwen9b-dora-e3-noctx__train__bn__rev__s0of1.npz \
           --ctx   preds/qwen9b-dora-e3-ctx__train__bn__rev__s0of1.npz \
           --members "preds/<31B tiled held-out run>.npz"

IMPORTANT: score with the HELD-OUT adapter (adapter_holdout_fold0_e*, trained on folds 1-4), never adapter_full:
the full adapter has seen these 596 answers and every number would be fake.

Needs qwen9b_dora_3080.py and qwen9b_rag_3080.py in the same folder.  pip install faiss-cpu pyarrow pandas
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


# ------------------------------------------------------------------------------------------------ 1) retrieve
def retrieve(argv):
    ap = argparse.ArgumentParser(prog="rag_rerank_check.py retrieve")
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--rag_dir", required=True, help="the bundle's text_rag folder (.faiss + rag_chunks.parquet)")
    ap.add_argument("--splits", default="holdout", help="comma list of holdout,train,test (train = all 2,976)")
    ap.add_argument("--extra_jsonl", default="", help="optional: extra training questions too (for a later retrain)")
    ap.add_argument("--extra_image_root", default="")
    ap.add_argument("--out", default="rag_ctx_rr.jsonl")
    ap.add_argument("--text_id", default="BAAI/bge-m3")
    ap.add_argument("--reranker_id", default="BAAI/bge-reranker-v2-m3")
    ap.add_argument("--qwen_id", default="Qwen/Qwen3.5-9B", help="tokenizer used to measure the context length")
    ap.add_argument("--exclude_sources", default="banglapedia")
    ap.add_argument("--k_per_query", type=int, default=10)
    ap.add_argument("--n_cand", type=int, default=24, help="passages (one per article) sent to the reranker")
    ap.add_argument("--cand_words", type=int, default=150, help="words of each passage the reranker reads")
    ap.add_argument("--n_ctx", type=int, default=2, help="passages kept in the prompt, best reranker score first")
    ap.add_argument("--ctx_tokens", type=int, default=320, help="Qwen tokens for the whole context")
    ap.add_argument("--min_rr", type=float, default=0.0, help="drop kept passages whose reranker score is below this")
    ap.add_argument("--text_batch", type=int, default=128)
    ap.add_argument("--rr_batch", type=int, default=32)
    args = ap.parse_args(argv)

    import torch
    import qwen9b_dora_3080 as Q
    import qwen9b_rag_3080 as R
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    rows = []
    want = {s.strip() for s in args.splits.split(",") if s.strip()}
    train_rows = Q.load_rows(os.path.join(args.data_dir, "train.jsonl"), args.data_dir)
    if "train" in want:
        rows += train_rows
    elif "holdout" in want:
        fold = Q.folds_for(train_rows)
        rows += [r for r, f in zip(train_rows, fold) if f == 0]
    tp = os.path.join(args.data_dir, "test.jsonl")
    if "test" in want and os.path.exists(tp):
        rows += Q.load_rows(tp, args.data_dir)
    if args.extra_jsonl:
        root = args.extra_image_root or os.path.dirname(os.path.abspath(args.extra_jsonl))
        rows += [r for r in Q.load_rows(args.extra_jsonl, root, prefix="ext_") if len(r["opts"]) == 5]
    items = {}
    for r in rows:
        items.setdefault(R.ctx_key(r["q"], r["opts"]), (r["q"], r["opts"]))
    keys = list(items)
    print(f"[rr] {len(rows)} questions ({args.splits}), {len(keys)} distinct -> {6 * len(keys)} searches", flush=True)

    # --- bge-m3 search (same 6 queries per question as qwen9b_rag_3080.py)
    qtexts = []
    for k in keys:
        q, opts = items[k]
        qtexts.append(q + " " + " | ".join(opts))
        qtexts += [q + " " + o for o in opts]
    index, chunks, allowed = R.load_corpus(args)
    t0 = time.time()
    Qv = R.embed_queries(qtexts, args, dev)
    S, I = R.search(index, Qv, allowed, args.k_per_query, dev)
    print(f"[rr] embedded + searched in {time.time() - t0:.0f}s", flush=True)
    titles = chunks["title"].astype(str).tolist() if "title" in chunks else [""] * len(chunks)
    texts = chunks["text"].astype(str).tolist()

    cands = []  # per question: [(chunk, bge cosine, passage window)]
    for n, k in enumerate(keys):
        q, opts = items[k]
        best = {}
        for j in range(6):
            for s, i in zip(S[6 * n + j], I[6 * n + j]):
                if i >= 0 and allowed[i] and s > best.get(int(i), -9):
                    best[int(i)] = float(s)
        kw = set(R.words_of(q + " " + " ".join(opts)))
        out, seen = [], set()
        for i, s in sorted(best.items(), key=lambda t: -t[1]):
            if titles[i] in seen:
                continue
            seen.add(titles[i])
            body = texts[i]
            if body.startswith(titles[i] + ":"):
                body = body[len(titles[i]) + 1:].strip()
            out.append((i, s, R.best_window(body, kw, args.cand_words)))
            if len(out) == args.n_cand:
                break
        cands.append(out)
    del index, Qv

    # --- rerank with bge-reranker-v2-m3 (cross-encoder: question+options and passage read together)
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    rtok = AutoTokenizer.from_pretrained(args.reranker_id)
    dtype = torch.float16 if dev.type == "cuda" else torch.float32
    try:
        rmod = AutoModelForSequenceClassification.from_pretrained(args.reranker_id, dtype=dtype)
    except TypeError:
        rmod = AutoModelForSequenceClassification.from_pretrained(args.reranker_id, torch_dtype=dtype)
    rmod = rmod.to(dev).eval()
    pairs, owner = [], []
    for n, k in enumerate(keys):
        q, opts = items[k]
        query = q + " " + " | ".join(opts)
        for m, (i, _, seg) in enumerate(cands[n]):
            pairs.append((query, f"{titles[i]}: {seg}"))
            owner.append((n, m))
    rr = np.zeros(len(pairs), np.float32)
    order = sorted(range(len(pairs)), key=lambda t: len(pairs[t][0]) + len(pairs[t][1]))
    t0 = time.time()
    for s in range(0, len(order), args.rr_batch):
        ii = order[s:s + args.rr_batch]
        enc = rtok([pairs[t][0] for t in ii], [pairs[t][1] for t in ii], padding=True, truncation=True,
                   max_length=512, return_tensors="pt").to(dev)
        with torch.no_grad():
            logit = rmod(**enc).logits.view(-1).float()
        rr[ii] = torch.sigmoid(logit).cpu().numpy()  # 0..1 relevance
        if (s // args.rr_batch + 1) % 200 == 0:
            print(f"[rr] reranked {s + len(ii)}/{len(pairs)} pairs, {(s + len(ii)) / (time.time() - t0):.0f}/s",
                  flush=True)
    print(f"[rr] reranked {len(pairs)} pairs in {time.time() - t0:.0f}s", flush=True)
    del rmod
    rr_of = [[0.0] * len(c) for c in cands]
    for (n, m), v in zip(owner, rr):
        rr_of[n][m] = float(v)

    # --- build the prompt context from the best reranked passages
    try:
        qtok = AutoTokenizer.from_pretrained(args.qwen_id)
    except Exception as e:
        print(f"[rr] Qwen tokenizer not available ({str(e)[:80]}): estimating length from words", flush=True)
        qtok = None
    per = max(32, args.ctx_tokens // args.n_ctx - 4)
    tops, moved = [], 0
    with open(args.out, "w", encoding="utf-8") as fh:
        for n, k in enumerate(keys):
            q, opts = items[k]
            ranked = sorted(range(len(cands[n])), key=lambda m: -rr_of[n][m])
            if ranked and ranked[0] != 0:
                moved += 1  # the reranker changed which passage is first
            kw = set(R.words_of(q + " " + " ".join(opts)))
            parts, kept = [], []
            for m in ranked:
                if len(kept) == args.n_ctx or rr_of[n][m] < args.min_rr:
                    break
                i = cands[n][m][0]
                body = texts[i]
                if body.startswith(titles[i] + ":"):
                    body = body[len(titles[i]) + 1:].strip()
                piece = f"[{len(kept) + 1}] {titles[i]}: {R.best_window(body, kw, max(20, int(per / 3.0)))}"
                if qtok is not None:
                    ids = qtok(piece, add_special_tokens=False)["input_ids"]
                    if len(ids) > per:
                        piece = qtok.decode(ids[:per]).rstrip() + " …"
                parts.append(piece)
                kept.append(m)
            all_rr = sorted(rr_of[n], reverse=True)
            tops.append(all_rr[0] if all_rr else 0.0)
            fh.write(json.dumps(dict(
                q=q, opts=sorted(opts), ctx="\n".join(parts),
                titles=[titles[cands[n][m][0]] for m in kept],
                scores=[round(cands[n][m][1], 4) for m in kept],      # bge-m3 cosine
                rr=[round(rr_of[n][m], 4) for m in kept],              # reranker score of kept passages
                rr_top=round(all_rr[0], 4) if all_rr else 0.0,
                rr_second=round(all_rr[1], 4) if len(all_rr) > 1 else 0.0), ensure_ascii=False) + "\n")
    tops = np.array(tops)
    print(f"[rr] wrote {args.out}: {len(keys)} contexts | reranker top score: median {np.median(tops):.3f}, "
          f">=0.5: {(tops >= 0.5).mean():.0%}, >=0.8: {(tops >= 0.8).mean():.0%} | reranker changed the first "
          f"passage for {moved / max(1, len(keys)):.0%} of questions", flush=True)


# ------------------------------------------------------------------------------------------------ 3) stack
def load_logp(path, ids):
    import qwen9b_dora_3080 as Q
    z = Q.read_pred_file(path)
    P = np.asarray(z["probs"], np.float64)
    if P.ndim == 2:
        P = P[:, None]
    pos = {str(i): k for k, i in enumerate(z["ids"])}
    miss = [i for i in ids if i not in pos]
    if miss:
        raise SystemExit(f"{path}: {len(miss)} held-out questions missing (e.g. {miss[:3]}). "
                         "Is it a held-out (train split) run of the same fold?")
    P = P[[pos[i] for i in ids]]
    L = np.log(np.clip(P, 1e-9, 1)).mean(1)  # average log-prob over the views (option orders)
    return L - np.logaddexp.reduce(L, axis=1, keepdims=True)


def fit_stack(X, gate, y, thr, steps=200):
    """X: (M, N, 5) log-probs. Member M-1 is the context member if gate is not None: its weight is w_lo below thr
    and w_hi at/above it. Returns a predict function. Weights = 1/temperature per member; 4 free letter biases."""
    import torch
    Xt = torch.tensor(X, dtype=torch.float64)
    M = X.shape[0]
    w = torch.full((M + (1 if gate is not None else 0),), 0.5, dtype=torch.float64, requires_grad=True)
    b = torch.zeros(4, dtype=torch.float64, requires_grad=True)
    yt = torch.tensor(y)
    g = torch.tensor((gate >= thr).astype(np.float64)) if gate is not None else None

    def logits(Xc, gc):
        if gc is None:
            z = (w[:M, None, None] * Xc).sum(0)
        else:
            z = (w[:M - 1, None, None] * Xc[:M - 1]).sum(0)
            wc = w[M - 1] * (1 - gc) + w[M] * gc
            z = z + wc[:, None] * Xc[M - 1]
        return z + torch.cat([torch.zeros(1, dtype=torch.float64), b])[None]

    opt = torch.optim.LBFGS([w, b], lr=0.5, max_iter=steps, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(logits(Xt, g), yt) + 1e-3 * (w ** 2).sum() + 1e-3 * (b ** 2).sum()
        loss.backward()
        return loss
    opt.step(closure)
    with torch.no_grad():
        loss = float(torch.nn.functional.cross_entropy(logits(Xt, g), yt))

    def predict(Xn, gn):
        with torch.no_grad():
            gg = torch.tensor((gn >= thr).astype(np.float64)) if gn is not None else None
            return logits(torch.tensor(Xn, dtype=torch.float64), gg).numpy()
    return predict, loss, w.detach().numpy().round(3)


def mcnemar(base_ok, new_ok):
    fixed = int((~base_ok & new_ok).sum())
    broken = int((base_ok & ~new_ok).sum())
    n, k = fixed + broken, min(fixed, broken)
    p = min(1.0, 2 * sum(math.comb(n, j) for j in range(k + 1)) / 2 ** n) if n else 1.0
    return fixed, broken, p


def stack(argv):
    ap = argparse.ArgumentParser(prog="rag_rerank_check.py stack")
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--rag", required=True, help="rag_ctx_rr.jsonl from the retrieve step")
    ap.add_argument("--noctx", required=True, help="held-out run of the Qwen adapter WITHOUT context (.npz)")
    ap.add_argument("--ctx", required=True, help="held-out run of the same adapter WITH context (.npz)")
    ap.add_argument("--members", default="", help="comma list of other held-out runs to stack with (e.g. tiled 31B)")
    ap.add_argument("--gate", default="rr_top", choices=["rr_top", "rr_margin"],
                    help="rr_top: best reranker score | rr_margin: best minus second best")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--out", default="rag_check_report.json")
    args = ap.parse_args(argv)

    import qwen9b_dora_3080 as Q
    import qwen9b_rag_3080 as R
    from sklearn.model_selection import StratifiedKFold
    train_rows = Q.load_rows(os.path.join(args.data_dir, "train.jsonl"), args.data_dir)
    fold = Q.folds_for(train_rows)
    hold = [r for r, f in zip(train_rows, fold) if f == 0]
    ids = [r["id"] for r in hold]
    y = np.array([r["y"] for r in hold])
    rr = {}
    with open(args.rag, encoding="utf-8") as fh:
        for line in fh:
            d = json.loads(line)
            rr[R.ctx_key(d["q"], d["opts"])] = d["rr_top"] - (d.get("rr_second", 0) if args.gate == "rr_margin" else 0)
    gate = np.array([rr.get(R.ctx_key(r["q"], r["opts"]), np.nan) for r in hold])
    if np.isnan(gate).any():
        raise SystemExit(f"{int(np.isnan(gate).sum())} held-out questions have no reranker score: run retrieve "
                         "with --splits holdout (or train) and the same --data_dir")
    names = [p for p in args.members.split(",") if p.strip()]
    base = [load_logp(p, ids) for p in names] + [load_logp(args.noctx, ids)]
    ctxL = load_logp(args.ctx, ids)
    def acc(L, m=None):
        return float((L.argmax(1) == y).mean()) if m is None else float((L[m].argmax(1) == y[m]).mean())
    print(f"[check] {len(ids)} held-out questions")
    for p, L in zip(names, base[:-1]):
        print(f"  member {os.path.basename(p)}: {acc(L):.4f}")
    print(f"  Qwen without context: {acc(base[-1]):.4f}\n  Qwen with context:    {acc(ctxL):.4f}")

    # how context changes Qwen alone, by reranker-score bucket
    qs = np.quantile(gate, [0, .25, .5, .75, 1])
    print(f"\n[check] Qwen alone, by {args.gate} quartile (does context help where the reranker is confident?)")
    buckets = []
    for a, bnd in zip(qs[:-1], qs[1:]):
        m = (gate >= a) & (gate <= bnd)
        f, br, _ = mcnemar(base[-1].argmax(1)[m] == y[m], ctxL.argmax(1)[m] == y[m])
        print(f"  {a:.3f}-{bnd:.3f} ({m.sum():3d} q): without {acc(base[-1], m):.3f} | with {acc(ctxL, m):.3f} | "
              f"fixed {f}, broken {br}")
        buckets.append(dict(lo=float(a), hi=float(bnd), n=int(m.sum()), without=acc(base[-1], m), with_=acc(ctxL, m),
                            fixed=f, broken=br))

    # 5-fold CV stacking on the 596 questions
    thr_grid = np.unique(np.quantile(gate, np.linspace(0, 0.9, 10)))
    variants = {"base": (np.stack(base), None), "+ctx": (np.stack(base + [ctxL]), None),
                "gated": (np.stack(base + [ctxL]), gate)}
    oof = {k: np.zeros((len(y), 5)) for k in variants}
    chosen_thr, weights = [], {}
    skf = StratifiedKFold(args.folds, shuffle=True, random_state=0)
    for tr, va in skf.split(np.zeros(len(y)), y):
        for name, (X, g) in variants.items():
            if g is None:
                pred, _, w = fit_stack(X[:, tr], None, y[tr], 0.0)
                oof[name][va] = pred(X[:, va], None)
            else:  # threshold picked on the training folds only
                fits = [(fit_stack(X[:, tr], g[tr], y[tr], t), t) for t in thr_grid]
                (pred, _, w), t = min(fits, key=lambda ft: ft[0][1])
                chosen_thr.append(float(t))
                oof[name][va] = pred(X[:, va], g[va])
            weights.setdefault(name, []).append(w.tolist())
    base_ok = oof["base"].argmax(1) == y
    print(f"\n[check] {args.folds}-fold CV stack (members: {len(names)} + Qwen)")
    report = dict(n=len(ids), members=names, qwen_without=acc(base[-1]), qwen_with=acc(ctxL), buckets=buckets,
                  gate=args.gate, thresholds=chosen_thr, stack={})
    for name in variants:
        ok = oof[name].argmax(1) == y
        f, br, p = mcnemar(base_ok, ok)
        line = f"  {name:6s}: {ok.mean():.4f}"
        if name != "base":
            line += f" | vs base: fixed {f}, broken {br}, McNemar p={p:.3f}"
        if name == "gated":
            line += f" | thresholds per fold {np.round(chosen_thr, 3).tolist()}"
        print(line)
        report["stack"][name] = dict(acc=float(ok.mean()), fixed=f, broken=br, p=p, weights=weights[name])
    print("  (weights per fold, last member(s) = Qwen; 'gated' has [.., w_below_thr, w_above_thr]):")
    for name in variants:
        print(f"    {name}: {np.round(np.mean(weights[name], 0), 3).tolist()}")
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=1)
    print(f"\n[check] saved {args.out}\nRead it like this: worth a retrain only if '+ctx' or 'gated' beats 'base' with "
          f"clearly more fixed than broken (e.g. 15 vs 5 of 20, p<0.05). A gain only in the top reranker quartile "
          f"means: use the gate.")


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in ("retrieve", "stack"):
        raise SystemExit(__doc__)
    (retrieve if sys.argv[1] == "retrieve" else stack)(sys.argv[2:])
