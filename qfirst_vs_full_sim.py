#!/usr/bin/env python3
"""Final round (10,000 questions, one 12 h session on 2×T4): is "Qwen answers everything, the fine-tuned 31B re-checks
only the questions Qwen is least sure of" as good as running the full 31B + Qwen ensemble on every question?

Simulated on the 596 held-out questions (fold 0) from the team's held-out files, in seconds on a CPU:
  * BEFORE: the 31B tiled pipeline on every question + the Qwen models, log-probabilities averaged (the preliminary
    submission's recipe). Accuracy, and how long it would take for 10,000 questions.
  * Q-FIRST: the Qwen ensemble on every question; the 31B's first look (560 tokens) on the share `to31` with the
    smallest Qwen margin; of those, the tiled pass on the share `tiles` (of all questions) with the smallest 31B
    margin. Answer = average of Qwen and the 31B where the 31B looked, Qwen alone elsewhere. Every plan that fits
    the time budget is tried.

Costs (s/question, 2×T4) come from the files' own `secs` (measured on Kaggle); a Qwen file's time is halved because
two copies run, one per T4 (--qwen_parallel 1 to turn that off). Each model is calibrated with one temperature
(fitted on the same 596 questions, for every plan alike). The best plan is picked on the same 596 questions, so it is
a little optimistic: one standard error is ≈ 1.5 points; differences below ~1 point are noise.

  python qfirst_vs_full_sim.py --data train.jsonl --g31 gemma4-31b-ft-full560__train__*.npz \\
      --g31_tiled gemma4-31b-ft-tiled__train__*.npz --qwen a.npz b.npz [--label ft31]
"""
import argparse
import itertools
import json

import numpy as np

LET = "ABCDE"


def load(path):
    z = np.load(path, allow_pickle=False)
    P = z["probs"].astype(np.float64)
    P = P.mean(1) if P.ndim == 3 else P
    secs = float(np.mean(z["secs"])) if "secs" in z.files else float("nan")
    return {str(i): np.log(p / p.sum() + 1e-12) for i, p in zip(z["ids"], P)}, secs


def fit_T(L, y):
    grid = np.exp(np.linspace(np.log(0.2), np.log(5), 60))
    def nll(T):
        Z = L / T
        Z = Z - np.logaddexp.reduce(Z, 1, keepdims=True)
        return -Z[np.arange(len(y)), y].mean()
    T = min(grid, key=nll)
    Z = L / T
    return Z - np.logaddexp.reduce(Z, 1, keepdims=True)


def margin(L):
    s = np.sort(L, 1)
    return s[:, -1] - s[:, -2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--g31", required=True, help="31B first look (full image, 560 tokens) held-out npz")
    ap.add_argument("--g31_tiled", help="31B tiled pipeline held-out npz (first look + tiles on the hardest 30%%)")
    ap.add_argument("--qwen", nargs="+", required=True)
    ap.add_argument("--label", default="31B")
    ap.add_argument("--n", type=int, default=10_000)
    ap.add_argument("--budget_h", type=float, default=12.0)
    ap.add_argument("--overhead_h", type=float, default=0.75, help="model loading ×2, image reading, safety")
    ap.add_argument("--qwen_parallel", type=int, default=2)
    ap.add_argument("--g31_secs", type=float, help="override the 31B first-look s/question")
    ap.add_argument("--tiled_frac", type=float, default=0.30, help="share the tiled file escalated")
    ap.add_argument("--json", help="write the results here")
    a = ap.parse_args()

    rows = [json.loads(l) for l in open(a.data, encoding="utf-8") if l.strip()]
    gold = {r["id"]: LET.index(r["answer"]) for r in rows}
    G, g_secs = load(a.g31)
    g_secs = a.g31_secs or g_secs
    ids = [i for i in G if i in gold]
    Qs = [load(p) for p in a.qwen]
    for (d, _), p in zip(Qs, a.qwen):
        ids = [i for i in ids if i in d]
    if a.g31_tiled:
        GT, gt_secs = load(a.g31_tiled)
        ids = [i for i in ids if i in GT]
    y = np.array([gold[i] for i in ids])
    N = len(ids)
    print(f"{N} held-out questions in all files")

    Lg = fit_T(np.stack([G[i] for i in ids]), y)
    Lq_each = [fit_T(np.stack([d[i] for i in ids]), y) for d, _ in Qs]
    q_cost = sum(s for _, s in Qs) / a.qwen_parallel
    Lq = fit_T(np.mean(Lq_each, 0), y)
    acc = lambda L: float((L.argmax(1) == y).mean())
    if a.g31_tiled:
        Lt = fit_T(np.stack([GT[i] for i in ids]), y)
        tile_cost = (gt_secs - g_secs) / a.tiled_frac      # extra seconds for one tiled question
        tiled_set = np.argsort(margin(Lg))[:int(round(a.tiled_frac * N))]
        has_tile = np.zeros(N, bool)
        has_tile[tiled_set] = True
    avail = (a.budget_h - a.overhead_h) * 3600 / a.n         # seconds per question for the whole pipeline

    print("\nsingle models (held-out accuracy, s/question on 2×T4):")
    for (d, s), p, L in zip(Qs, a.qwen, Lq_each):
        print(f"  {acc(L):.4f}  {s / a.qwen_parallel:5.2f} s  Qwen {p.split('/')[-1].split('__')[0]}")
    print(f"  {acc(Lq):.4f}  {q_cost:5.2f} s  Qwen ensemble (all of the above)")
    print(f"  {acc(Lg):.4f}  {g_secs:5.2f} s  {a.label} first look")
    if a.g31_tiled:
        print(f"  {acc(Lt):.4f}  {gt_secs:5.2f} s  {a.label} tiled pipeline (tiles on {a.tiled_frac:.0%}, +{tile_cost:.1f} s each)")

    res = {}
    def hours(cost):
        return cost * a.n / 3600 + a.overhead_h
    top = Lt if a.g31_tiled else Lg
    before = acc(fit_T((top + Lq) / 2, y))
    b_cost = (gt_secs if a.g31_tiled else g_secs) + q_cost
    res["before"] = dict(acc=before, hours=hours(b_cost))
    print(f"\nBEFORE (31B {'tiled' if a.g31_tiled else 'first look'} + Qwen ensemble on every question): {before:.4f} | "
          f"{hours(b_cost):.1f} h for {a.n:,} questions → {'fits' if hours(b_cost) <= a.budget_h else 'does NOT fit'} in {a.budget_h:g} h")
    g_only = acc(Lg)
    print(f"31B first look alone on every question: {g_only:.4f} | {hours(g_secs):.1f} h")

    # Q-FIRST plans
    qm_order = np.argsort(margin(Lq))           # least sure first
    plans = []
    for to31 in np.arange(0, 1.0001, 0.05):
        k = int(round(to31 * N))
        routed = np.zeros(N, bool)
        routed[qm_order[:k]] = True
        for tiles in ([0.0] + ([x for x in np.arange(0.05, a.tiled_frac + 1e-9, 0.05) if x <= to31 + 1e-9]
                               if a.g31_tiled else [])):
            cost = q_cost + to31 * g_secs + (tiles * tile_cost if tiles else 0)
            if cost > avail + 1e-9:
                continue
            Lg_use = Lg.copy()
            if tiles:
                kt = int(round(tiles * N))
                cand = np.where(routed)[0]
                pick = cand[np.argsort(margin(Lg)[cand])][:kt]
                pick = pick[has_tile[pick]]              # only where the tiled answer exists (pessimistic)
                Lg_use[pick] = Lt[pick]
            for comb in ("avg", "31B"):
                L = Lq.copy()
                L[routed] = ((Lq[routed] + Lg_use[routed]) / 2) if comb == "avg" else Lg_use[routed]
                plans.append(dict(to31=round(float(to31), 2), tiles=round(float(tiles), 2), combine=comb,
                                  acc=acc(L), hours=hours(cost)))
    plans.sort(key=lambda p: -p["acc"])
    res["plans"] = plans
    print(f"\nQ-FIRST plans that fit {a.n:,} questions in {a.budget_h:g} h (best 8; 'to31' = share the 31B re-checks):")
    print("   acc    hours  to31  tiles  answer on re-checked questions")
    for p in plans[:8]:
        print(f"  {p['acc']:.4f}  {p['hours']:5.1f}  {p['to31']:.0%}  {p['tiles']:.0%}   "
              f"{'Qwen + 31B averaged' if p['combine'] == 'avg' else '31B alone'}")
    if plans:
        best = plans[0]
        print(f"\nlargest 31B share that fits: {max(p['to31'] for p in plans):.0%} "
              f"(Qwen {q_cost:.2f} s + 31B {g_secs:.2f} s per re-checked question; {avail:.2f} s/question available)")
        d = best["acc"] - before
        print(f"best Q-first {best['acc']:.4f} vs BEFORE {before:.4f}: {d * 100:+.1f} points "
              f"({round(d * N):+d} of {N} questions)")
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
