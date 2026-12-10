#!/usr/bin/env python3
"""Build a leaderboard submission that follows the Stage-2 routing plan, from scores you already have (CPU, seconds).

Plan (from stage2_routing_sim.py): Qwen answers every test question; the 31B (first look, 560 tokens, no tiles) is
used only for the share --to31 of questions Qwen is least sure of, where the answer is a Qwen + 31B stack whose
weights are fitted on the 596 held-out questions. The rest keep Qwen's answer. Submitting this shows on the
leaderboard what the 12-hour plan scores, instead of today's 20-hour recipe.

Inputs:
  held-out (to fit the stack): --ckpt ckpt_31b_heldout.npz (Lb), --t31 the 31B held-out .npz (row order),
                               --qwen_held your Qwen held-out run
  test:                        --t31_test_base gemma4_31b_test_base_logits.npy (teammate's 31B dataset; rows in
                               test.jsonl order) or a .npz run with ids, --qwen_test your Qwen test run

  python stage2_plan_submission.py --data_dir "ruet-cse-fest-2-k-27-datathon" \
      --ckpt "patu_0.86/ckpt_31b_heldout.npz" \
      --t31 "patu_0.86/new_preds_31b/gemma4-31b-tiled__train__bnsys__id__s0of1.npz" \
      --qwen_held preds/qwen9b-dora-e3-noctx__train__bn__rev__s0of1.npz \
      --t31_test_base "<path>/gemma4_31b_test_base_logits.npy" \
      --qwen_test preds/qwen9b-dora-e3__test__bn__rev__s0of1.npz --to31 0.6
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def norm_logp(L):
    return L - np.logaddexp.reduce(L, axis=1, keepdims=True)


def margin(L):
    s = np.sort(L, axis=1)
    return s[:, -1] - s[:, -2]


def qwen_logp(path, ids, views):
    import qwen9b_dora_3080 as Q
    z = Q.read_pred_file(path)
    pos = {str(i): k for k, i in enumerate(z["ids"])}
    miss = [i for i in ids if i not in pos]
    if miss:
        raise SystemExit(f"{path}: missing {len(miss)} ids (e.g. {miss[:3]})")
    P = np.asarray(z["probs"], np.float64)[[pos[i] for i in ids]]
    nv = P.shape[1] if not views else min(views, P.shape[1])
    return norm_logp(np.log(np.clip(P[:, :nv], 1e-9, 1)).mean(1)), nv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--t31", required=True)
    ap.add_argument("--qwen_held", required=True)
    ap.add_argument("--t31_test_base", required=True)
    ap.add_argument("--qwen_test", required=True)
    ap.add_argument("--qwen_views", type=int, default=0)
    ap.add_argument("--to31", type=float, default=0.6, help="share of test questions the 31B looks at")
    ap.add_argument("--compare_csv", default="", help="an earlier submission, to count how many answers change")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    import qwen9b_dora_3080 as Q
    import rag_rerank_check as RC
    from stage2_routing_sim import load_ckpt

    # ---- fit the Qwen + 31B-first-look stack on the held-out questions
    lab = {r["id"]: r["y"] for r in Q.load_rows(os.path.join(args.data_dir, "train.jsonl"), args.data_dir)}
    hid = [str(i) for i in Q.read_pred_file(args.t31)["ids"]]
    y = np.array([lab[i] for i in hid])
    Lb, _ = load_ckpt(args.ckpt)
    Lb = norm_logp(np.asarray(Lb, np.float64))
    Lq, nv = qwen_logp(args.qwen_held, hid, args.qwen_views)
    pred, _, w = RC.fit_stack(np.stack([Lb, Lq]), None, y, 0.0)
    print(f"[plan] stack fitted on {len(y)} held-out questions: weights 31B {w[0]:.3f}, Qwen {w[1]:.3f} "
          f"(Qwen {nv} option order{'s' if nv > 1 else ''})")

    # ---- test
    test_rows = Q.load_rows(os.path.join(args.data_dir, "test.jsonl"), args.data_dir)
    tid = [r["id"] for r in test_rows]
    if args.t31_test_base.endswith(".npy"):
        Tb = np.load(args.t31_test_base).astype(np.float64)
        if Tb.ndim == 3:
            Tb = Tb.mean(1)
        if len(Tb) != len(tid):
            raise SystemExit(f"{args.t31_test_base}: {len(Tb)} rows but test.jsonl has {len(tid)} questions")
        print("[plan] 31B test logits: rows taken in test.jsonl order")
    else:
        z = Q.read_pred_file(args.t31_test_base)
        pos = {str(i): k for k, i in enumerate(z["ids"])}
        Tb = np.log(np.clip(np.asarray(z["probs"], np.float64)[[pos[i] for i in tid]], 1e-9, 1)).mean(1)
    Tb = norm_logp(Tb)
    Tq, _ = qwen_logp(args.qwen_test, tid, nv)
    n = len(tid)
    routed = np.argsort(margin(Tq))[:int(round(args.to31 * n))]
    ans = Tq.argmax(1)
    ans[routed] = pred(np.stack([Tb, Tq])[:, routed], None).argmax(1)
    full = pred(np.stack([Tb, Tq]), None).argmax(1)
    print(f"[plan] 31B used on {len(routed)} of {n} test questions ({args.to31:.0%}) | answers differ from the "
          f"31B+Qwen stack on all questions for {np.mean(ans != full):.1%} | Qwen alone vs 31B first look agree on "
          f"{np.mean(Tq.argmax(1) == Tb.argmax(1)):.1%}")
    out = args.out or f"submission_stage2plan_{int(round(args.to31 * 100))}.csv"
    with open(out, "w", encoding="utf-8") as fh:
        fh.write("id,answer\n")
        for i, a in zip(tid, ans):
            fh.write(f"{i},{Q.LETTERS[int(a)]}\n")
    print(f"[plan] wrote {out} ({n} rows)")
    if args.compare_csv:
        import csv
        old = {r["id"]: r["answer"] for r in csv.DictReader(open(args.compare_csv, encoding="utf-8"))}
        diff = sum(old.get(i) != Q.LETTERS[int(a)] for i, a in zip(tid, ans))
        print(f"[plan] {diff} answers ({diff / n:.1%}) differ from {os.path.basename(args.compare_csv)}")


if __name__ == "__main__":
    main()
