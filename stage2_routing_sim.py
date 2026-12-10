#!/usr/bin/env python3
"""Stage-2 routing simulation (CPU, seconds): which plan gives the best accuracy for 10,000 questions in 12 hours?

Uses what was already measured on the 596 held-out questions:
  * the 31B's first look (whole image, 560 tokens) for every question, and its tiled second look (whole + 4 tiles,
    5 option orders) for the 30% with the smallest first-look margin: ckpt_31b_heldout.npz from the
    onneshon_31b_heldout Kaggle notebook's output (Lb = first look, Lt = tiled, rows in the order of the ids in
    gemma4-31b-tiled__train__...npz);
  * your Qwen DoRA's held-out run (e.g. preds/qwen9b-dora-e3-noctx__train__bn__rev__s0of1.npz).

Plans tried (every combination of the grid):
  Q-first: Qwen answers every question; the 31B looks only at the share `to31` of questions Qwen is least sure of;
           of those, the 31B tiles the share `tiles` (of ALL questions) with the smallest 31B margin.
           For the questions the 31B saw, the answer is a stack of Qwen + 31B (or the 31B alone, see --combine).
  31B-first (to31 = 100%): the 31B sees everything, as now; Qwen optional.
Cost per question (Stage 2, both T4s, wall seconds, measured on Kaggle; change with the flags):
  Qwen 0.51 s per option order (two copies, one per T4) | 31B first look 4.43 s | tiled second look +8.91 s.
Hours for N questions = cost x N / 3600 + --overhead_h (model loading, image reading, safety).

LIMITS: tiles exist only for the 30% of held-out questions with the smallest 31B first-look margin. A plan that
tiles a question outside that set uses its first-look answer instead (pessimistic; tiles past ~20% added nothing on
the 300-question check anyway). Plans are compared on the same 596 questions that chose them, so the best one is a
little optimistic (+-2.9 points of noise); prefer plans that win by a clear margin AND fit with time to spare.

  python stage2_routing_sim.py --data_dir "ruet-cse-fest-2-k-27-datathon" \
      --ckpt "<31B held-out notebook output>/ckpt_31b_heldout.npz" \
      --t31 "patu_0.86/new_preds_31b/gemma4-31b-tiled__train__bnsys__id__s0of1.npz" \
      --qwen preds/qwen9b-dora-e3-noctx__train__bn__rev__s0of1.npz
"""
import argparse
import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def norm_logp(L):
    return L - np.logaddexp.reduce(L, axis=1, keepdims=True)


def load_ckpt(path):
    """Lb/Lt from ckpt_31b_heldout.npz, from a Kaggle download where they sit in a sub-folder of the archive
    (e.g. 'ckpt_31b_heldout/Lb'), or from an unpacked folder holding Lb.npy and Lt.npy (possibly one level down)."""
    import glob
    if os.path.isdir(path):
        found = {}
        for k in ("Lb", "Lt"):
            hits = sorted(glob.glob(os.path.join(path, "**", k + ".npy"), recursive=True))
            if hits:
                found[k] = np.load(hits[0])
        if len(found) == 2:
            return found["Lb"], found["Lt"]
        hits = sorted(glob.glob(os.path.join(path, "**", "*.npz"), recursive=True))
        if not hits:
            raise SystemExit(f"{path}: no Lb.npy/Lt.npy or .npz inside")
        path = hits[0]
    z = np.load(path, allow_pickle=False)
    names = {os.path.basename(n[:-4] if n.endswith(".npy") else n): n for n in z.files}
    if "Lb" not in names or "Lt" not in names:
        raise SystemExit(f"{path}: no Lb/Lt arrays inside, found {z.files[:10]}")
    return z[names["Lb"]], z[names["Lt"]]


def margin(L):
    s = np.sort(L, axis=1)
    return s[:, -1] - s[:, -2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--t31", required=True, help="31B held-out run (.npz): its ids give the row order of --ckpt")
    ap.add_argument("--ckpt", default="", help="ckpt_31b_heldout.npz (Lb first look, Lt tiled). Without it the tiled "
                    "run is used as the 31B answer for every routed question and tile time is still counted")
    ap.add_argument("--qwen", required=True, help="Qwen held-out run (.npz), 1 or 2 option orders")
    ap.add_argument("--qwen_views", type=int, default=0, help="option orders to use (0 = all in the file)")
    ap.add_argument("--combine", default="stack", choices=["stack", "31b"],
                    help="answer for questions the 31B saw: stack of Qwen + 31B, or the 31B alone")
    ap.add_argument("--n_test", type=int, default=10_000)
    ap.add_argument("--budget_h", type=float, default=12.0)
    ap.add_argument("--overhead_h", type=float, default=0.75, help="loading models, reading images, safety margin")
    ap.add_argument("--qwen_secs", type=float, default=0.51, help="per option order per question, both T4s")
    ap.add_argument("--base_secs", type=float, default=4.43, help="31B first look, 560 tokens")
    ap.add_argument("--tile_secs", type=float, default=8.91, help="31B tiled second look (extra)")
    ap.add_argument("--out", default="stage2_routing_sim.csv")
    args = ap.parse_args()

    import qwen9b_dora_3080 as Q
    import rag_rerank_check as RC
    from sklearn.model_selection import StratifiedKFold

    rows = Q.load_rows(os.path.join(args.data_dir, "train.jsonl"), args.data_dir)
    lab = {r["id"]: r["y"] for r in rows}
    z31 = Q.read_pred_file(args.t31)
    ids = [str(i) for i in z31["ids"]]
    y = np.array([lab[i] for i in ids])
    n = len(ids)
    T31 = norm_logp(np.log(np.clip(np.asarray(z31["probs"], np.float64), 1e-9, 1)).mean(1))
    if args.ckpt:
        Lb, Lt = load_ckpt(args.ckpt)
        Lb, Lt = norm_logp(np.asarray(Lb, np.float64)), norm_logp(np.asarray(Lt, np.float64))
        if len(Lb) != n:
            raise SystemExit(f"--ckpt has {len(Lb)} rows but --t31 has {n} ids: use files from the same notebook run")
        tiled_ok = np.zeros(n, bool)
        tiled_ok[np.argsort(margin(Lb))[:int(round(0.30 * n))]] = True  # the set that really got tiles
        print(f"[sim] 31B first look {np.mean(Lb.argmax(1) == y):.4f} | after tiles on 30% {np.mean(Lt.argmax(1) == y):.4f}"
              f" | final file {np.mean(T31.argmax(1) == y):.4f}")
    else:
        print("[sim] no --ckpt: the 31B's first look and tiled look cannot be told apart; every routed question "
              "gets the final tiled answer (optimistic for low tile shares). Get ckpt_31b_heldout.npz for real numbers.")
        Lb = Lt = T31
        tiled_ok = np.ones(n, bool)

    zq = Q.read_pred_file(args.qwen)
    pos = {str(i): k for k, i in enumerate(zq["ids"])}
    miss = [i for i in ids if i not in pos]
    if miss:
        raise SystemExit(f"--qwen is missing {len(miss)} of the held-out ids (e.g. {miss[:3]})")
    Pq = np.asarray(zq["probs"], np.float64)[[pos[i] for i in ids]]
    nv = Pq.shape[1] if not args.qwen_views else min(args.qwen_views, Pq.shape[1])
    Lq = norm_logp(np.log(np.clip(Pq[:, :nv], 1e-9, 1)).mean(1))
    print(f"[sim] Qwen ({nv} option order{'s' if nv > 1 else ''}) {np.mean(Lq.argmax(1) == y):.4f} on {n} questions")

    # out-of-fold stacks (Qwen + 31B first look, Qwen + 31B tiled), so no question is scored by weights fitted on it
    oof = {"b": np.zeros((n, 5)), "t": np.zeros((n, 5))}
    for tr, va in StratifiedKFold(5, shuffle=True, random_state=0).split(np.zeros(n), y):
        for k, L31 in (("b", Lb), ("t", Lt)):
            X = np.stack([L31, Lq])
            pred, _, _ = RC.fit_stack(X[:, tr], None, y[tr], 0.0)
            oof[k][va] = pred(X[:, va], None)
    ans_b = oof["b"] if args.combine == "stack" else Lb
    ans_t = oof["t"] if args.combine == "stack" else Lt
    conf_q = margin(Lq)
    m31 = margin(Lb)

    results = []
    grid_to31 = [0, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1.0]
    grid_tiles = [0, .05, .1, .15, .2, .25, .3]
    for use_q in (True, False):
        for to31 in (grid_to31 if use_q else [1.0]):
            routed = np.argsort(conf_q)[:int(round(to31 * n))] if use_q else np.arange(n)
            for tiles in grid_tiles:
                if tiles > to31 + 1e-9:
                    continue
                k = int(round(tiles * n))
                tiled = routed[np.argsort(m31[routed])[:k]]
                tiled = tiled[tiled_ok[tiled]]  # no tile result outside the measured set: first look stays
                if use_q:
                    final = Lq.argmax(1).copy()
                    final[routed] = ans_b[routed].argmax(1)
                    final[tiled] = ans_t[tiled].argmax(1)
                else:
                    final = Lb.argmax(1).copy()
                    final[tiled] = Lt[tiled].argmax(1)
                secs = (nv * args.qwen_secs if use_q else 0) + to31 * args.base_secs + tiles * args.tile_secs
                hours = secs * args.n_test / 3600 + args.overhead_h
                results.append(dict(plan=("Qwen first" if use_q else "31B only"), qwen_views=nv if use_q else 0,
                                    to_31b=to31, tiles=tiles, acc=float(np.mean(final == y)),
                                    secs_per_q=round(secs, 2), hours=round(hours, 2), fits=hours <= args.budget_h))
    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(results[0]))
        w.writeheader()
        w.writerows(results)

    def show(r):
        return (f"  {r['plan']:10s} 31B sees {r['to_31b']:4.0%} | tiles {r['tiles']:4.0%} | "
                f"{r['secs_per_q']:5.2f} s/q -> {r['hours']:5.1f} h | held-out {r['acc']:.4f}")
    ref = max((r for r in results if r["plan"] == "31B only" and abs(r["tiles"] - .3) < 1e-9), key=lambda r: r["acc"])
    print(f"\n[sim] today's recipe (31B on everything, tiles on 30%, no Qwen):\n{show(ref)}"
          f"{'' if ref['fits'] else '   <- does NOT fit'}")
    fit = sorted((r for r in results if r["fits"]), key=lambda r: (-r["acc"], r["hours"]))
    print(f"\n[sim] best plans that fit {args.n_test:,} questions in {args.budget_h:g} h "
          f"(incl. {args.overhead_h:g} h overhead):")
    for r in fit[:12]:
        print(show(r))
    if fit:
        best = fit[0]
        safe = [r for r in fit if r["hours"] <= args.budget_h - 1.0 and r["acc"] >= best["acc"] - 0.005]
        if safe:
            print(f"\n[sim] within 0.5 point of the best but with >=1 h spare (safer on the real day):\n{show(min(safe, key=lambda r: r['hours']))}")
    print(f"\n[sim] all {len(results)} plans in {args.out}. Next: time the chosen plan on 500 test questions on Kaggle "
          f"(real s/q can differ from the defaults; rerun this with --qwen_secs/--base_secs/--tile_secs).")


if __name__ == "__main__":
    main()
