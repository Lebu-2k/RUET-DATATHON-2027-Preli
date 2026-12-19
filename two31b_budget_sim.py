# %% [markdown]
# # অন্বেষণ — the 0.878 stack (two fine-tuned 31Bs + Qwen) inside 12 h for ~5,000 questions (CPU, ~10 min)
#
# The best private score (0.878357, `final-submission-creation`) stacks ft31 (tiled on 90%) + ft2 (first look) + the
# two Qwens on EVERY question. On 5,000 questions that needs ≈ 2 × 4.85 s (two first looks) + 0.9 × 14.35 s (tiles)
# + 2 s (Qwens) per question ≈ 33 h: it cannot be the final run. The extra point comes from two different 31Bs
# voting, so the plan here is to give BOTH 31Bs only the questions the Qwens are unsure of:
#
# 1. the Qwens answer every question (cheap);
# 2. the `X` share they are least sure of gets the first look of both 31Bs (the base 31B is loaded once; the two
#    adapters are switched, so the second costs no loading time);
# 3. of those, the `Y` share (of all questions) with the smallest first-look margin of one adapter gets that adapter's
#    tiled pass, which replaces its first look (the pipeline's rule);
# 4. the recipe's stacker (temperature per member, weights, 4 letter biases) combines them; questions the 31Bs did
#    not see keep a calibrated Qwen answer.
#
# Every (X, Y) that fits the budget is scored on the 596 held-out questions (5-fold CV, as the recipe), for both
# adapters together and for each alone, and the best are written as test submissions (`sub2_*.csv`) to check on the
# leaderboard. All answers come from the existing pipeline outputs: nothing is re-run on the GPU.
#
# **Attach:** competition data; the `ft31_tiled_pipeline` outputs of ft31 and of ft2 (`ckpt_ft31_heldout.npz`
# **100% tiled**, `ckpt_ft31_test.npz`); the recipe's Qwen files (`qwen3.5-9b-ft-e3__…`, `qwen3.5-9b-ftx-e3__…`).

# %% Settings
ADAPTERS = {      # name: (part of the path of its HELD-OUT ckpt_ft31_heldout.npz, part of the path of its TEST ckpt_ft31_test.npz)
    "ft31": ("ft31-tiled-pipeline-30-90", "ft31-tiled-pipeline-30-90"),
    # ft2: held-out = its FIRST-LOOK file (the one final-submission-creation uses); then ft2 is never tiled
    "ft2": ("gemma4-31b-ft2-full560__train__*.npz", "ft2-tiled-2"),
}
QWEN_FILES = {"e3": "qwen3.5-9b-ft-e3__{sp}__*", "ftx": "qwen3.5-9b-ftx-e3__{sp}__*"}
QWEN_SETS = {"both": ["e3", "ftx"], "ftx": ["ftx"], "e3": ["e3"]}
N_FINAL = 5000
BUDGET_H = 12.0
SAFETY_H = 0.35                 # the run stops tiling this long before 12 h and still writes its files
LOAD_H = {"qwen_each": 0.10, "gemma31b": 0.25, "adapter_each": 0.03, "write": 0.05}
SECS = {"first_look": 4.85, "tiles": 14.35}   # 31B, s/question on 2×T4 (measured in the ft2 test run)
QWEN_SECS = None                # s/question per Qwen; None: read from the Qwen test files ("secs")
STEP = 0.05
CV_SEEDS = 5
TOP_K = 3                       # test submissions per adapter set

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
LIMIT_H = BUDGET_H - SAFETY_H


def find_all(pat):
    return sorted(h for h in glob.glob(f"{INPUT}/**/{pat}", recursive=True) if ".ipynb_checkpoints" not in h)


def lsm(z):
    z = z - z.max(1, keepdims=True)
    return z - np.log(np.exp(z).sum(1, keepdims=True))


def nll(z, y):
    return -lsm(z)[np.arange(len(y)), y].mean()


def fit_stack(Ls, y):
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
TEST = pd.read_json(os.path.join(data, "test.jsonl"), lines=True).id.astype(str).tolist()


def load_ck(path, ids_want):
    z = np.load(path, allow_pickle=False)
    ids = [str(i) for i in z["ids"]]
    Lb, db = z["Lb"].astype(float), z["db"].astype(bool)
    assert db.all(), f"{path}: first look not complete"
    Lt = z["Lt"].astype(float) if z["Lt"].size else Lb.copy()
    dt = z["dt"].astype(bool) if z["dt"].size else np.zeros(0, bool)
    tiled = np.zeros(len(ids), bool)
    tiled[np.argsort(margin(Lb))[:len(dt)][dt]] = True          # the pipeline tiles least-confident first
    pos = {i: k for k, i in enumerate(ids)}
    sel = [pos[i] for i in ids_want]
    return dict(Lb=Lb[sel], Lt=Lt[sel], tiled=tiled[sel], fp=str(z["adapter"]) if "adapter" in z.files else "?")


def qwen(names, sp, ids):
    out = []
    for n in names:
        f = [h for h in find_all(QWEN_FILES[n].format(sp=sp)) if "rot5" not in os.path.basename(h)]
        assert f, f"attach {QWEN_FILES[n].format(sp=sp)}"
        z = np.load(f[0], allow_pickle=False)
        p = np.asarray(z["probs"], float)
        p = p if p.ndim == 2 else p.mean(1)
        p = p / p.sum(1, keepdims=True)
        m = dict(zip(map(str, z["ids"]), np.log(np.clip(p, 1e-9, 1))))
        out.append(np.stack([m[i] for i in ids]))
    return lsm(np.mean(out, 0))      # the recipe: the Qwens averaged in log-probability space


def qwen_secs(names):
    if QWEN_SECS is not None:
        return QWEN_SECS * len(names)
    tot = 0.0
    for n in names:
        f = [h for h in find_all(QWEN_FILES[n].format(sp="test")) if "rot5" not in os.path.basename(h)][0]
        z = np.load(f, allow_pickle=False)
        s = float(np.nanmean(z["secs"])) if "secs" in z.files else 0.0
        tot += s if s > 0.05 else 1.0
    return tot


def hours(q_secs, n_qwen, n_ad, X, Y):
    sec = N_FINAL * (q_secs + X * n_ad * SECS["first_look"] + Y * SECS["tiles"])
    return sec / 3600 + LOAD_H["qwen_each"] * n_qwen + (LOAD_H["gemma31b"] + LOAD_H["adapter_each"] * n_ad if n_ad
                                                          and X > 0 else 0) + LOAD_H["write"]


def route(Q, M, ads, tile_who, X, Y):
    """esc: questions the 31Bs see; members: one answer matrix per adapter (tiled where routed, else first look)"""
    n = len(Q)
    esc = np.argsort(np.argsort(margin(Q))) < round(X * n)
    mem, tiled_mask = [], np.zeros(n, bool)
    if Y > 0:
        idx = np.where(esc)[0]
        tiled_mask[idx[np.argsort(margin(M[tile_who]["Lb"][idx]))[:round(Y * n)]]] = True
    for a in ads:
        L = M[a]["Lb"].copy()
        if a == tile_who:
            L[tiled_mask] = M[a]["Lt"][tiled_mask]
        mem.append(L)
    return esc, mem, tiled_mask


def predict(esc_tr, mem_tr, Q_tr, y_tr, esc_te, mem_te, Q_te):
    pred = np.zeros(len(Q_te), int)
    for grp in (True, False):
        a, b = esc_tr == grp, esc_te == grp
        if not b.any():
            continue
        Ls_tr = ([m[a] for m in mem_tr] if grp else []) + [Q_tr[a]]
        Ls_te = ([m[b] for m in mem_te] if grp else []) + [Q_te[b]]
        if a.sum() < 25:
            pred[b] = sum(lsm(L) for L in Ls_te).argmax(1)
            continue
        Ts, th = fit_stack(Ls_tr, y_tr[a])
        pred[b] = apply_stack(Ls_te, Ts, th).argmax(1)
    return pred


def cv(esc, mem, Q, y):
    ok = np.zeros(len(y))
    for s in range(CV_SEEDS):
        pred = np.zeros(len(y), int)
        for a, b in StratifiedKFold(5, shuffle=True, random_state=s).split(np.zeros(len(y)), y):
            pred[b] = predict(esc[a], [m[a] for m in mem], Q[a], y[a], esc[b], [m[b] for m in mem], Q[b])
        ok += pred == y
    return ok / CV_SEEDS


# ---- load both adapters' pipeline outputs
H = None
MH, MT = {}, {}
print("checkpoints found:", find_all("ckpt_ft31_*.npz"))
for a, (slug_h, slug_t) in ADAPTERS.items():
    fh = find_all(slug_h) if slug_h.endswith(".npz") else [f for f in find_all("ckpt_ft31_heldout.npz") if slug_h in f]
    ft = [f for f in find_all("ckpt_ft31_test.npz") if slug_t in f]
    if len(fh) != 1 or len(ft) != 1:
        raise FileNotFoundError(f"{a}: need exactly one ckpt_ft31_heldout.npz under a path containing '{slug_h}' (found "
                                f"{fh}) and one ckpt_ft31_test.npz under '{slug_t}' (found {ft}): fix ADAPTERS")
    if H is None:
        H = [str(i) for i in np.load(fh[0], allow_pickle=False)["ids"]]
    if slug_h.endswith(".npz"):      # a first-look probability file: no tiled answers on held-out
        z = np.load(fh[0], allow_pickle=False)
        P = np.asarray(z["probs"], float)
        P = P if P.ndim == 2 else P.mean(1)
        pos = {str(i): k for k, i in enumerate(z["ids"])}
        Lb = np.log(np.clip(P / P.sum(1, keepdims=True), 1e-9, 1))[[pos[i] for i in H]]
        MH[a] = dict(Lb=Lb, Lt=Lb.copy(), tiled=np.zeros(len(H), bool), fp="?")
    else:
        MH[a] = load_ck(fh[0], H)
    MT[a] = load_ck(ft[0], TEST)
    if "?" not in (MH[a]["fp"], MT[a]["fp"]) and MH[a]["fp"] != MT[a]["fp"]:
        raise RuntimeError(f"{a}: held-out and test checkpoints were made by different adapters")
    print(f"{a}: test {ft[0]}")
    y = np.array([gold[i] for i in H])
    print(f"{a}: held-out {fh[0]}\n      first look {np.mean(MH[a]['Lb'].argmax(1) == y):.4f}, tiled "
          f"{MH[a]['tiled'].mean():.0%} (held-out) / {MT[a]['tiled'].mean():.0%} (test) | adapter {MH[a]['fp']}")
    if not MH[a]["tiled"].all():
        print(f"      {a}: held-out not fully tiled → used for its first look only (never tiled)")
y = np.array([gold[i] for i in H])
names = list(ADAPTERS)
if len(names) == 2:
    agree = np.mean(MH[names[0]]["Lb"].argmax(1) == MH[names[1]]["Lb"].argmax(1))
    print(f"first looks of {names[0]} and {names[1]} agree on {agree:.1%} of held-out "
          + ("(OK: two different adapters)" if agree < 0.99 else "→ STOP: these look like the SAME adapter"))

# ---- reference: the 0.878 recipe on every question (does not fit 12 h for 5,000)
QH = qwen(QWEN_SETS["both"], "train", H)
esc_all = np.ones(len(H), bool)
ref_mem = [np.where((np.argsort(np.argsort(margin(MH["ft31"]["Lb"]))) < round(.9 * len(H)))[:, None],
                    MH["ft31"]["Lt"], MH["ft31"]["Lb"]), MH["ft2"]["Lb"]] if {"ft31", "ft2"} <= set(MH) else None
if ref_mem:
    ref = cv(esc_all, ref_mem, QH, y)
    print(f"\nreference (final-submission-creation: ft31 tiled 90% + ft2 + both Qwens, every question): held-out "
          f"{ref.mean():.4f} | needs {hours(qwen_secs(QWEN_SETS['both']), 2, 2, 1.0, .9):.1f} h for {N_FINAL}")

grid = np.round(np.arange(0, 1 + 1e-9, STEP), 4)
rows = []
ad_sets = [tuple(names)] + [(a,) for a in names] if len(names) == 2 else [tuple(names)]
for qs, qn in QWEN_SETS.items():
    QSEC, Qh = qwen_secs(qn), qwen(qn, "train", H)
    for ads in ad_sets:
        for tile_who in [a for a in ads if MH[a]["tiled"].all()] or [ads[0]]:
            for X in grid:
                can_tile = MH[tile_who]["tiled"].all()
                fits = [Yv for Yv in grid if Yv <= X + 1e-9 and (can_tile or Yv == 0)
                        and hours(QSEC, len(qn), len(ads), X, Yv) <= LIMIT_H]
                if not fits:
                    continue
                Y = max(fits)
                if len(ads) == 2 and Y == 0 and tile_who != ads[0]:
                    continue                                   # no tiles: same as the other tile_who
                esc, mem, _ = route(Qh, MH, ads, tile_who, X, Y)
                ok = cv(esc, mem, Qh, y)
                rows.append(dict(adapters="+".join(ads), qwen=qs, tiles_by=tile_who if Y > 0 else "-",
                                 share_31b=X, tiled=Y, hours=round(hours(QSEC, len(qn), len(ads), X, Y), 2),
                                 heldout=ok.mean(), _ok=ok))
    best = max((r for r in rows if r["qwen"] == qs), key=lambda r: r["heldout"])
    print(f"Qwen {qs} ({QSEC:.2f} s/question): best {best['adapters']} on {best['share_31b']:.0%}, tiles "
          f"{best['tiled']:.0%} by {best['tiles_by']} → {best['heldout']:.4f}")

R = pd.DataFrame(rows)
if ref_mem:
    R["vs_reference"] = ["%d/%d p=%.2f" % mcnemar(ref > .5, r["_ok"] > .5) for r in rows]
R = R.sort_values("heldout", ascending=False)
R.drop(columns=["_ok"]).to_csv(os.path.join(OUTPUT, "two31b_results.csv"), index=False)
show = R.drop(columns=["_ok"]).copy()
for c in ("share_31b", "tiled"):
    show[c] = (show[c] * 100).round().astype(int).astype(str) + "%"
show["heldout"] = show.heldout.round(4)
with pd.option_context("display.width", 200):
    print("\nBest 25 settings that fit 12 h for", N_FINAL, "questions (two31b_results.csv has all):")
    print(show.head(25).to_string(index=False))
    for ads in ad_sets:
        sub = show[show.adapters == "+".join(ads)]
        print(f"\nbest per 31B share, {'+'.join(ads)}, Qwen both:")
        print(sub[sub.qwen == "both"].sort_values("share_31b", kind="stable").drop_duplicates("share_31b", keep="first")
              .to_string(index=False))

# ---- test submissions for the best settings of each adapter set
for ads in ad_sets:
    done = 0
    for r in R[R.adapters == "+".join(ads)].itertuples():
        if done >= TOP_K:
            break
        qn = QWEN_SETS[r.qwen]
        Qh, Qt = qwen(qn, "train", H), qwen(qn, "test", TEST)
        tw = r.tiles_by if r.tiles_by != "-" else ads[0]
        esc_h, mem_h, _ = route(Qh, MH, ads, tw, r.share_31b, r.tiled)
        esc_t, mem_t, tm_t = route(Qt, MT, ads, tw, r.share_31b, r.tiled)
        miss = int((tm_t & ~MT[tw]["tiled"]).sum())
        pred = predict(esc_h, mem_h, Qh, y, esc_t, mem_t, Qt)
        name = (f"sub2_{'+'.join(ads)}_{r.qwen}_X{round(r.share_31b * 100)}_Y{round(r.tiled * 100)}"
                f"{'_' + r.tiles_by if r.tiles_by != '-' else ''}.csv")
        pd.DataFrame({"id": TEST, "answer": [LETTERS[k] for k in pred]}).to_csv(os.path.join(OUTPUT, name),
                                                                                index=False)
        print(f"wrote {name} | held-out {r.heldout:.4f} | {r.hours} h"
              + (f" | {miss} tiled answers missing on test (first look used)" if miss else ""))
        done += 1
print(f"\nBudget {BUDGET_H} h − {SAFETY_H} h; 31B {SECS} s/question; loads {LOAD_H}; {N_FINAL} questions")
