#!/usr/bin/env python3
"""Score-raising experiments for the RTX 3080 while the 31B fine-tune runs on Kaggle.

Everything is measured on the team's 596 held-out questions and judged the same way: accuracy, fixed/broken counts
against today's setup (McNemar), and, for Stage 2, accuracy of the Qwen-first plan at the same 31B share.

  analyze   (CPU, ~1 min)  uses files you already have
    E1  ceiling check: how many 31B mistakes Qwen gets right, how many of the 31B's ~99%-confident mistakes Qwen
        disagrees with (decides whether "disagreement-gated" second looks are worth Kaggle time)
    E2  stack check: 31B + Qwen stack, first look and tiled (today's numbers, the reference)
    E3  smarter Stage-2 router: instead of sending the questions with the smallest Qwen margin to the 31B, a small
        model predicts "Qwen is wrong here" from margin, top probability, entropy, option-order disagreement,
        question type and question length (+ the image models' votes if given). Same 31B time, better choice.
    E4  31B letter-bias check: does removing the 31B first look's favourite-letter habit (PriDe-style, fitted
        out-of-fold) help on its own?
    E5  any extra Qwen runs (--variants): alone, in the stack, and as the Stage-2 first model

  qwen     (3080 GPU, ~25-50 min each)  new Qwen held-out runs for E5; a rerun skips finished variants
    V1  higher resolution at test time (655,360 pixels instead of 401,408)
    V2  5 option orders (all cyclic shifts) instead of 2

  python exp3080.py qwen --data_dir "ruet-cse-fest-2-k-27-datathon" --adapter ft_work/adapter_holdout_fold0_e3
  python exp3080.py analyze --data_dir "ruet-cse-fest-2-k-27-datathon" \
      --ckpt "patu_0.86/ckpt_31b_heldout.npz" \
      --t31 "patu_0.86/new_preds_31b/gemma4-31b-tiled__train__bnsys__id__s0of1.npz" \
      --qwen preds/qwen9b-dora-e3-noctx__train__bn__rev__s0of1.npz \
      --members "preds/siglip2-lookalike__train__img__id__s0of1.npz" \
      --variants "preds/qwen9b-dora-e3-hires__train__bn__rev__s0of1.npz,preds/qwen9b-dora-e3-rot5__train__bn__rev__s0of1.npz"
"""
import argparse
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
SECS = dict(qwen=0.51, base=4.43, overhead=0.75)  # Stage-2 seconds per question (both T4s), as in the routing sim


def norm_logp(L):
    return L - np.logaddexp.reduce(L, axis=1, keepdims=True)


def margin(L):
    s = np.sort(L, axis=1)
    return s[:, -1] - s[:, -2]


def load_views(path, ids):
    import qwen9b_dora_3080 as Q
    z = Q.read_pred_file(path)
    pos = {str(i): k for k, i in enumerate(z["ids"])}
    miss = [i for i in ids if i not in pos]
    if miss:
        raise SystemExit(f"{path}: {len(miss)} held-out ids missing (e.g. {miss[:3]})")
    P = np.asarray(z["probs"], np.float64)[[pos[i] for i in ids]]
    return np.log(np.clip(P, 1e-9, 1))  # (N, V, 5)


def oof_stack(Xs, y, folds=5):
    import rag_rerank_check as RC
    from sklearn.model_selection import StratifiedKFold
    X = np.stack(Xs)
    out = np.zeros((len(y), 5))
    for tr, va in StratifiedKFold(folds, shuffle=True, random_state=0).split(np.zeros(len(y)), y):
        pred, _, _ = RC.fit_stack(X[:, tr], None, y[tr], 0.0)
        out[va] = pred(X[:, va], None)
    return out


def vs(base_ok, new_ok):
    import rag_rerank_check as RC
    f, b, p = RC.mcnemar(base_ok, new_ok)
    return f"fixed {f}, broken {b}, p={p:.2f}"


# ------------------------------------------------------------------------------------------------ analyze
def analyze(argv):
    ap = argparse.ArgumentParser(prog="exp3080.py analyze")
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--t31", required=True)
    ap.add_argument("--qwen", required=True, help="your Qwen held-out run (2 option orders)")
    ap.add_argument("--members", default="", help="optional image-model runs, used only as router features")
    ap.add_argument("--variants", default="", help="extra Qwen held-out runs to compare (E5)")
    ap.add_argument("--n_test", type=int, default=10_000)
    args = ap.parse_args(argv)

    import qwen9b_dora_3080 as Q
    from curate_extra import q_bucket
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    from stage2_routing_sim import load_ckpt

    rows = {r["id"]: r for r in Q.load_rows(os.path.join(args.data_dir, "train.jsonl"), args.data_dir)}
    ids = [str(i) for i in Q.read_pred_file(args.t31)["ids"]]
    y = np.array([rows[i]["y"] for i in ids])
    n = len(ids)
    Lb, Lt = load_ckpt(args.ckpt)
    Lb, Lt = norm_logp(np.asarray(Lb, np.float64)), norm_logp(np.asarray(Lt, np.float64))
    Vq = load_views(args.qwen, ids)
    Lq = norm_logp(Vq.mean(1))
    acc = lambda L: float(np.mean(L.argmax(1) == y))
    print(f"[data] {n} held-out questions | 31B first look {acc(Lb):.4f}, tiled {acc(Lt):.4f} | Qwen {acc(Lq):.4f}")

    # ---------------- E1 ceiling
    t_ok, q_ok = Lt.argmax(1) == y, Lq.argmax(1) == y
    conf = np.exp(Lt.max(1)) > 0.99
    print("\n=== E1  ceiling: where could a second opinion help? ===")
    print(f"  31B (tiled) wrong on {int((~t_ok).sum())}; Qwen right on {int((~t_ok & q_ok).sum())} of those "
          f"(oracle 'either right' = {np.mean(t_ok | q_ok):.4f})")
    ce = ~t_ok & conf
    print(f"  31B wrong while >99% sure: {int(ce.sum())}; Qwen disagrees on {int((ce & (Lq.argmax(1) != Lt.argmax(1))).sum())}"
          f", and is right on {int((ce & q_ok).sum())}")
    dis = conf & (Lq.argmax(1) != Lt.argmax(1))
    print(f"  all >99%-sure 31B answers that Qwen disagrees with: {int(dis.sum())} questions "
          f"({dis.mean():.1%}); the 31B is right on {int((dis & t_ok).sum())} of them")
    print("  -> a 'disagreement' second look can fix at most the 'Qwen is right' count above, and only if the second "
          "look itself gets them right; worth a Kaggle run only if that count is >= ~10.")

    # ---------------- E2 stack reference
    print("\n=== E2  stack reference (5-fold CV) ===")
    Sb, St = oof_stack([Lb, Lq], y), oof_stack([Lt, Lq], y)
    print(f"  31B first look + Qwen {acc(Sb):.4f} | 31B tiled + Qwen {acc(St):.4f}")

    # ---------------- E3 router
    print("\n=== E3  smarter Stage-2 router (Qwen first, 31B first look on the chosen share, no tiles) ===")
    Pq = np.exp(Lq)
    ent = -(Pq * Lq).sum(1)
    vdis = (Vq.argmax(2) != Vq[:, :1].argmax(2)).any(1).astype(float) if Vq.shape[1] > 1 else np.zeros(n)
    types = ["count", "color", "time", "place", "species", "person", "culture", "yesno", "general"]
    qt = np.array([[float(q_bucket(rows[i]["q"]) == t) for t in types] for i in ids])
    qlen = np.array([len(rows[i]["q"]) for i in ids], float)[:, None] / 100
    feats = [margin(Lq)[:, None], Pq.max(1, keepdims=True), ent[:, None], vdis[:, None], qt, qlen]
    for p in [m for m in args.members.split(",") if m.strip()]:
        M = norm_logp(load_views(p, ids).mean(1))
        feats += [(M.argmax(1) == Lq.argmax(1)).astype(float)[:, None], np.exp(M.max(1))[:, None]]
    F = np.hstack(feats)
    wrong = (~q_ok).astype(int)
    p_wrong = np.zeros(n)
    for tr, va in StratifiedKFold(5, shuffle=True, random_state=1).split(F, wrong):
        mu, sd = F[tr].mean(0), F[tr].std(0) + 1e-6
        clf = LogisticRegression(C=0.5, max_iter=2000).fit((F[tr] - mu) / sd, wrong[tr])
        p_wrong[va] = clf.predict_proba((F[va] - mu) / sd)[:, 1]

    def plan(order, share, qw=Lq, stack=Sb):
        k = int(round(share * n))
        final = qw.argmax(1).copy()
        r = order[:k]
        final[r] = stack[r].argmax(1)
        return final == y
    by_margin, by_model = np.argsort(margin(Lq)), np.argsort(-p_wrong)
    for share in (0.3, 0.4, 0.5, 0.6, 0.7):
        a, b = plan(by_margin, share), plan(by_model, share)
        h = (2 * SECS["qwen"] + share * SECS["base"]) * args.n_test / 3600 + SECS["overhead"]
        print(f"  31B on {share:.0%} ({h:4.1f} h): Qwen margin {a.mean():.4f} | learned router {b.mean():.4f} "
              f"({vs(a, b)})")
    print("  -> switch the Stage-2 notebook to the learned router only if it wins at 50-60% with clearly more fixed "
          "than broken.")

    # ---------------- E4 31B letter bias
    print("\n=== E4  31B first-look letter habit ===")
    pred_share = np.bincount(Lb.argmax(1), minlength=5) / n
    gold_share = np.bincount(y, minlength=5) / n
    print("  predicted letter share " + " ".join(f"{L}:{a:.2f}" for L, a in zip("ABCDE", pred_share))
          + " | true " + " ".join(f"{L}:{a:.2f}" for L, a in zip("ABCDE", gold_share)))
    deb = np.zeros((n, 5))
    for tr, va in StratifiedKFold(5, shuffle=True, random_state=2).split(np.zeros(n), y):
        prior = np.log(np.exp(Lb[tr]).mean(0) + 1e-9)  # PriDe-style: average predicted distribution = the habit
        deb[va] = Lb[va] - prior
    print(f"  31B first look {acc(Lb):.4f} -> letter habit removed {acc(deb):.4f} ({vs(Lb.argmax(1) == y, deb.argmax(1) == y)})")

    # ---------------- E5 variants
    var = [v for v in args.variants.split(",") if v.strip()]
    if var:
        print("\n=== E5  Qwen variants (alone | stack with tiled 31B | Stage-2 plan at 60%) ===")
        base60 = plan(by_margin, 0.6)
        print(f"  {'current Qwen':38s} {acc(Lq):.4f} | {acc(St):.4f} | {base60.mean():.4f}")
        for v in var:
            if not os.path.exists(v):
                print(f"  {os.path.basename(v)}: not found (run 'exp3080.py qwen' first)")
                continue
            Lv = norm_logp(load_views(v, ids).mean(1))
            Sv, Sbv = oof_stack([Lt, Lv], y), oof_stack([Lb, Lv], y)
            p60 = plan(np.argsort(margin(Lv)), 0.6, Lv, Sbv)
            print(f"  {os.path.basename(v)[:38]:38s} {acc(Lv):.4f} | {acc(Sv):.4f} ({vs(St.argmax(1) == y, Sv.argmax(1) == y)}) "
                  f"| {p60.mean():.4f} ({vs(base60, p60)})")
            Sboth = oof_stack([Lt, Lq, Lv], y)
            print(f"  {'   + both Qwen runs in the stack':38s}        | {acc(Sboth):.4f} ({vs(St.argmax(1) == y, Sboth.argmax(1) == y)})")
    print("\nRule for every line: a change is real only with clearly more fixed than broken (e.g. 15 vs 5 of 20).")


# ------------------------------------------------------------------------------------------------ qwen (GPU)
def qwen(argv):
    ap = argparse.ArgumentParser(prog="exp3080.py qwen")
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--adapter", required=True, help="HELD-OUT adapter (adapter_holdout_fold0_e*)")
    ap.add_argument("--key", default="qwen9b-dora-e3")
    ap.add_argument("--only", default="hires,rot5", help="which variants: hires, rot5")
    ap.add_argument("--dry", action="store_true", help="print the commands only")
    args = ap.parse_args(argv)
    if "full" in os.path.basename(args.adapter.rstrip("/")):
        raise SystemExit("use the held-out adapter (adapter_holdout_fold0_e*): adapter_full has seen these answers")
    common = [sys.executable, os.path.join(HERE, "qwen9b_dora_3080.py"), "--mode", "score", "--adapter", args.adapter,
              "--score_splits", "holdout", "--data_dir", args.data_dir, "--linear_kernel", "torch"]
    jobs = {"hires": ["--key", f"{args.key}-hires", "--max_pixels", "655360"],
            "rot5": ["--key", f"{args.key}-rot5", "--eval_perms", "rot5"]}
    for name in [s.strip() for s in args.only.split(",") if s.strip()]:
        out = os.path.join("preds", f"{args.key}-{name}__train__bn__rev__s0of1.npz")
        if os.path.exists(out):
            print(f"[qwen] {name}: {out} exists, skipped (delete it to redo)")
            continue
        cmd = common + jobs[name]
        print(f"[qwen] {name}: " + " ".join(cmd), flush=True)
        if not args.dry:
            r = subprocess.run(cmd)
            if r.returncode:
                print(f"[qwen] {name} stopped (code {r.returncode}); run the same command again to continue")
                return
    print("[qwen] done. Now run: python exp3080.py analyze ... --variants "
          + ",".join(os.path.join("preds", f"{args.key}-{n}__train__bn__rev__s0of1.npz") for n in args.only.split(",")))


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in ("analyze", "qwen"):
        raise SystemExit(__doc__)
    (analyze if sys.argv[1] == "analyze" else qwen)(sys.argv[2:])
