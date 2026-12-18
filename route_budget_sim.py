# %% [markdown]
# # অন্বেষণ — which questions get the fine-tuned 31B, and how many get tiles, in 12 h? (CPU, ~10 min)
#
# The final run must answer the hidden set (~5,000 questions) in one 12 h session on 2×T4. Measured speeds:
# Qwen 9B ≈ 1 s/question per model, 31B first look ≈ 4.85 s, 31B tiled pass ≈ 14.35 s. So the 31B cannot both look at
# every question and tile many of them; this notebook finds the best use of the time, on the 596 held-out questions,
# with every option scored the same way as the 0.88 recipe (calibrated stacker, 5-fold cross-validation).
#
# **Routing (everything is decided from the Qwen answers, which are computed first for every question):**
# * **tiers** — the Qwen-least-sure share `T` goes straight to the 31B *tiled pass* (it contains the whole image too, so
#   no first look is needed), the next share `F` gets the 31B *first look*, the rest keep the Qwen answer.
# * **two-step** — the Qwen-least-sure share `X` gets the 31B first look; of those, the share `Y` (of all questions)
#   with the smallest 31B margin gets the tiled pass (the pipeline's own rule).
#
# For each 31B adapter and Qwen set, every split of the time budget is scored; the best ones are written as test
# submissions (`sub_*.csv`) to check on the public leaderboard. A difference of 0.002 is about 1 held-out question:
# prefer a setting that is good on held-out AND public.
#
# **Attach:** the competition data; for each 31B adapter the output of its `ft31_tiled_pipeline` run with **100%
# tiled on held-out** (`ckpt_ft31_heldout.npz`) and as much as possible on test (`ckpt_ft31_test.npz`); the Qwen files of
# the recipe (`qwen3.5-9b-ft-e3__{train,test}__…`, `qwen3.5-9b-ftx-e3__{train,test}__…`). CPU only.

# %% Settings
CANDIDATES = {                  # name: part of the path of that adapter's tiled-pipeline output (folder of its ckpt files)
    "ft31": "ft31-tiled-pipeline-30-90",
    "ft2": "FT2-TILED-PIPELINE-NOTEBOOK",       # ← put the slug of the notebook that ran the tiled pipeline with ft2
}
QWEN_FILES = {"e3": "qwen3.5-9b-ft-e3__{sp}__*", "ftx": "qwen3.5-9b-ftx-e3__{sp}__*"}
QWEN_SETS = {"both": ["e3", "ftx"], "ftx": ["ftx"], "e3": ["e3"]}
N_FINAL = 5000                  # questions in the final run
BUDGET_H = 12.0
SAFETY_H = 0.35                 # stop this long before 12 h (the notebook must still write its files)
LOAD_H = {"qwen_each": 0.10, "gemma31b": 0.25, "write": 0.05}   # loading the models (download included), writing
SECS_31B = {"first_look": 4.85, "tiles": 14.35}   # measured on 2×T4 (ft2 test run: 4.85 and 14.35 s/question)
QWEN_SECS = None                # s/question per Qwen model; None: read from the Qwen test files ("secs"), else e.g. 1.0
STEP = 0.05                     # grid step for the shares
CV_SEEDS = 5                    # 5-fold CV repeated with this many fold splits
TOP_K = 4                       # test submissions written per adapter (best held-out settings that fit)

# %% Code
import glob
import json
import os
from math import comb

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from sklearn.model_selection import StratifiedKFold

INPUT = os.environ.get("KAGGLE_INPUT_DIR", "/kaggle/input")
OUTPUT = os.environ.get("KAGGLE_OUTPUT_DIR", "/kaggle/working")
os.makedirs(OUTPUT, exist_ok=True)
LETTERS = list("ABCDE")


def find_all(pat):
    return sorted(h for h in glob.glob(f"{INPUT}/**/{pat}", recursive=True) if ".ipynb_checkpoints" not in h)


def find(pat):
    hits = [h for h in find_all(pat) if "rot5" not in os.path.basename(h)]
    return hits[0] if hits else None


def lsm(z):
    z = z - z.max(1, keepdims=True)
    return z - np.log(np.exp(z).sum(1, keepdims=True))


def nll(z, y):
    return -lsm(z)[np.arange(len(y)), y].mean()


def fit_stack(Ls, y):   # the recipe's stacker: a temperature per member, then member weights + 4 letter biases
    Ts = [minimize_scalar(lambda t, L=L: nll(L / t, y), bounds=(0.05, 50), method="bounded").x for L in Ls]
    C = [lsm(L / T) for L, T in zip(Ls, Ts)]
    k = len(C)
    th = minimize(lambda th: nll(sum(th[i] * C[i] for i in range(k)) + np.r_[0, th[k:]], y),
                  np.r_[np.full(k, 1.0 / k), np.zeros(4)], method="L-BFGS-B").x
    return Ts, th


def apply_stack(Ls, Ts, th):
    return sum(th[i] * lsm(L / T) for i, (L, T) in enumerate(zip(Ls, Ts))) + np.r_[0, th[len(Ls):]]


def margin(L):
    s = np.sort(L, 1)
    return s[:, -1] - s[:, -2]


def mcnemar(a, b):
    n01, n10 = int((~a & b).sum()), int((a & ~b).sum())
    n = n01 + n10
    return n01, n10, (1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(n01, n10) + 1)) / 2 ** n))


data = os.path.dirname(next(p for p in find_all("train.jsonl")
                            if "answer" in json.loads(open(p, encoding="utf-8").readline())))
train = pd.read_json(os.path.join(data, "train.jsonl"), lines=True)
train["id"] = train.id.astype(str)
gold = dict(zip(train.id, train.answer.map(LETTERS.index)))
TEST_IDS = pd.read_json(os.path.join(data, "test.jsonl"), lines=True).id.astype(str).tolist()


def load_ck(path, ids_want):
    z = np.load(path, allow_pickle=False)
    ids = [str(i) for i in z["ids"]]
    Lb, db = z["Lb"].astype(float), z["db"].astype(bool)
    assert db.all(), f"{path}: first look not complete"
    Lt = z["Lt"].astype(float) if z["Lt"].size else Lb.copy()
    dt = z["dt"].astype(bool) if z["dt"].size else np.zeros(0, bool)
    order = np.argsort(margin(Lb))                      # the pipeline's tiling order
    tiled = np.zeros(len(ids), bool)
    tiled[order[:len(dt)][dt]] = True
    pos = {i: k for k, i in enumerate(ids)}
    sel = [pos[i] for i in ids_want]
    return Lb[sel], Lt[sel], tiled[sel], (str(z["adapter"]) if "adapter" in z.files else "?")


def qwen(names, sp, ids):
    out = []
    for n in names:
        f = find(QWEN_FILES[n].format(sp=sp))
        assert f, f"attach {QWEN_FILES[n].format(sp=sp)}"
        z = np.load(f, allow_pickle=False)
        p = np.asarray(z["probs"], float)
        p = p if p.ndim == 2 else p.mean(1)
        p = p / p.sum(1, keepdims=True)
        m = dict(zip(map(str, z["ids"]), np.log(np.clip(p, 1e-9, 1))))
        out.append(np.stack([m[i] for i in ids]))
    return lsm(np.mean(out, 0))


def qwen_secs(names):
    if QWEN_SECS is not None:
        return QWEN_SECS * len(names)
    tot = 0.0
    for n in names:
        z = np.load(find(QWEN_FILES[n].format(sp="test")), allow_pickle=False)
        s = float(np.nanmean(z["secs"])) if "secs" in z.files else 0.0
        tot += s if s > 0.05 else 1.0
    return tot


def hours_needed(q_secs, n_qwen, t_share, f_share):
    sec = N_FINAL * (q_secs + t_share * SECS_31B["tiles"] + f_share * SECS_31B["first_look"])
    return sec / 3600 + LOAD_H["qwen_each"] * n_qwen + LOAD_H["gemma31b"] + LOAD_H["write"]


LIMIT_H = BUDGET_H - SAFETY_H


def answers(route, Lb, Lt, Q):
    """route: 0 Qwen only, 1 first look, 2 tiled → the 31B member (NaN where not asked) and the mask"""
    L31 = np.where((route == 2)[:, None], Lt, Lb)
    return L31, route > 0


def cv_score(route, Lb, Lt, Q, y):
    """held-out accuracy of the routed answers, stacker fitted on 4 folds and applied to the 5th"""
    L31, has = answers(route, Lb, Lt, Q)
    ok = np.zeros(len(y))
    for s in range(CV_SEEDS):
        pred = np.zeros(len(y), int)
        for a, b in StratifiedKFold(5, shuffle=True, random_state=s).split(np.zeros(len(y)), y):
            for grp in (True, False):          # questions with a 31B answer / Qwen only: own stacker each
                tr, te = a[has[a] == grp], b[has[b] == grp]
                if len(te) == 0:
                    continue
                Ls = [L31, Q] if grp else [Q]
                if len(tr) < 25:               # too few to fit: plain average
                    pred[te] = sum(lsm(L[te]) for L in Ls).argmax(1)
                    continue
                Ts, th = fit_stack([L[tr] for L in Ls], y[tr])
                pred[te] = apply_stack([L[te] for L in Ls], Ts, th).argmax(1)
        ok += pred == y
    return ok / CV_SEEDS


def routes(Q, Lb):
    """every routing that fits the budget, on the frontier (for each tiled share, the largest first-look share)"""
    n = len(Q)
    q_rank = np.argsort(np.argsort(margin(Q)))          # 0 = Qwen least sure
    grid = np.round(np.arange(0, 1 + 1e-9, STEP), 4)
    out = []
    for T in grid:                                      # tiers
        fits = [F for F in grid if T + F <= 1 + 1e-9 and hours_needed(QS, NQ, T, F) <= LIMIT_H]
        if not fits:
            continue
        F = max(fits)
        r = np.zeros(n, int)
        r[q_rank < round(T * n)] = 2
        r[(q_rank >= round(T * n)) & (q_rank < round((T + F) * n))] = 1
        out.append(("tiers", T, F, r))
    for X in grid:                                      # two-step
        fits = [Y for Y in grid if Y <= X + 1e-9 and hours_needed(QS, NQ, Y, X) <= LIMIT_H]
        if not fits:
            continue
        Y = max(fits)
        r = np.zeros(n, int)
        asked = q_rank < round(X * n)
        r[asked] = 1
        idx = np.where(asked)[0]
        r[idx[np.argsort(margin(Lb[idx]))[:round(Y * n)]]] = 2
        out.append(("two-step", Y, X, r))
    return out


H_IDS = None
summary = []
for cand, slug in CANDIDATES.items():
    fh = [f for f in find_all("ckpt_ft31_heldout.npz") if slug in f]
    ft = [f for f in find_all("ckpt_ft31_test.npz") if slug in f]
    if not fh:
        print(f"\n### {cand}: no ckpt_ft31_heldout.npz under a path containing '{slug}': skipped")
        continue
    z = np.load(fh[0], allow_pickle=False)
    H = [str(i) for i in z["ids"]]
    y = np.array([gold[i] for i in H])
    LbH, LtH, tH, fpH = load_ck(fh[0], H)
    print(f"\n### {cand}: held-out {fh[0]}\n    adapter {fpH} | first look {np.mean(LbH.argmax(1) == y):.4f} | "
          f"tiled {tH.mean():.0%} of held-out (tiled answers {np.mean(LtH[tH].argmax(1) == y[tH]):.4f} on those)")
    if not tH.all():
        print("    held-out must be 100% tiled to compare routings: run ft31_tiled_pipeline with SPLIT='heldout', "
              "FRACTION_TILED=1.0 for this adapter. Skipped")
        continue
    test_ck = load_ck(ft[0], TEST_IDS) if ft else None
    if test_ck:
        print(f"    test {ft[0]}: adapter {test_ck[3]}, tiled {test_ck[2].mean():.0%}")
        if test_ck[3] != "?" and fpH != "?" and test_ck[3] != fpH:
            raise RuntimeError(f"{cand}: held-out and test checkpoints come from different adapters")
    for qs, names in QWEN_SETS.items():
        QS, NQ = qwen_secs(names), len(names)
        QH = qwen(names, "train", H)
        res = []
        for kind, a, b, r in routes(QH, LbH):
            acc = cv_score(r, LbH, LtH, QH, y)
            res.append(dict(adapter=cand, qwen=qs, routing=kind, tiled=a, first_look=b,
                            share_31b=(a + b if kind == "tiers" else b),
                            hours=round(hours_needed(QS, NQ, a, b), 2), heldout=acc.mean(), _ok=acc, _r=r))
        best = max(res, key=lambda d: d["heldout"])
        print(f"  Qwen {qs} ({QS:.2f} s/question, alone {np.mean(QH.argmax(1) == y):.4f}): best "
              f"{best['routing']} tiled {best['tiled']:.0%}, first look {best['first_look']:.0%} → {best['heldout']:.4f}")
        for d in res:
            d["vs_best"] = "%d/%d p=%.2f" % mcnemar(best["_ok"] > .5, d["_ok"] > .5)
        summary += res
        if qs == "both":
            tab = pd.DataFrame([{k: v for k, v in d.items() if not k.startswith("_")} for d in res])
            with pd.option_context("display.width", 200, "display.max_rows", 200):
                print(tab.assign(tiled=lambda t: (t.tiled * 100).round().astype(int).astype(str) + "%",
                                 first_look=lambda t: (t.first_look * 100).round().astype(int).astype(str) + "%",
                                 share_31b=lambda t: (t.share_31b * 100).round().astype(int).astype(str) + "%",
                                 heldout=lambda t: t.heldout.round(4)).to_string(index=False))

    # ---- test submissions for the best settings of this adapter
    if test_ck is None:
        print(f"    no test checkpoint for {cand}: no submissions")
        continue
    LbT, LtT, tT, _ = test_ck
    mine = sorted([d for d in summary if d["adapter"] == cand], key=lambda d: -d["heldout"])
    done = set()
    for d in mine:
        key = (d["qwen"], d["routing"], d["tiled"], d["first_look"])
        if key in done or len(done) >= TOP_K:
            continue
        done.add(key)
        names = QWEN_SETS[d["qwen"]]
        QH, QT = qwen(names, "train", H), qwen(names, "test", TEST_IDS)
        n = len(TEST_IDS)
        q_rank = np.argsort(np.argsort(margin(QT)))
        r = np.zeros(n, int)
        if d["routing"] == "tiers":
            r[q_rank < round(d["tiled"] * n)] = 2
            r[(q_rank >= round(d["tiled"] * n)) & (q_rank < round((d["tiled"] + d["first_look"]) * n))] = 1
        else:
            asked = q_rank < round(d["first_look"] * n)
            r[asked] = 1
            idx = np.where(asked)[0]
            r[idx[np.argsort(margin(LbT[idx]))[:round(d["tiled"] * n)]]] = 2
        missing = int(((r == 2) & ~tT).sum())
        r_eff = np.where((r == 2) & ~tT, 1, r)          # not tiled in the test run: first look stands in
        L31H, hasH = answers(d["_r"], LbH, LtH, QH)
        L31T, hasT = answers(r_eff, LbT, LtT, QT)
        pred = np.zeros(n, int)
        for grp in (True, False):
            Ls_h, Ls_t = ([L31H, QH], [L31T, QT]) if grp else ([QH], [QT])
            Ts, th = fit_stack([L[hasH == grp] for L in Ls_h], y[hasH == grp])
            if (hasT == grp).any():
                pred[hasT == grp] = apply_stack([L[hasT == grp] for L in Ls_t], Ts, th).argmax(1)
        name = (f"sub_{cand}_{d['qwen']}_{d['routing']}_T{round(d['tiled'] * 100)}"
                f"_F{round(d['first_look'] * 100)}.csv")
        pd.DataFrame({"id": TEST_IDS, "answer": [LETTERS[k] for k in pred]}).to_csv(os.path.join(OUTPUT, name),
                                                                                    index=False)
        d["submission"] = name + (f" (approx.: {missing} tiled answers missing on test)" if missing else "")
        print(f"    wrote {d['submission']} | held-out {d['heldout']:.4f} | {d['hours']} h for {N_FINAL}")

out = pd.DataFrame([{k: v for k, v in d.items() if not k.startswith("_")} for d in summary])
if len(out):
    out.sort_values("heldout", ascending=False).to_csv(os.path.join(OUTPUT, "routing_results.csv"), index=False)
    print("\nBest settings that fit, all adapters and Qwen sets (routing_results.csv has every one):")
    with pd.option_context("display.width", 200):
        print(out.sort_values("heldout", ascending=False).head(15).drop(columns=["vs_best"]).to_string(index=False))
print(f"\nBudget: {BUDGET_H} h − {SAFETY_H} h safety; loading {LOAD_H}; 31B {SECS_31B} s/question; {N_FINAL} questions")
