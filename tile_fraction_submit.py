# %% [markdown]
# # অন্বেষণ — pick the share of tiled questions, then the 0.88 submission (CPU, a few minutes)
#
# Reads the checkpoints of `ft31_tiled_pipeline` (`ckpt_ft31_heldout.npz`, `ckpt_ft31_test.npz`), in which the
# fine-tuned 31B's tiled pass was run on the least-confident questions first. For every share in `FRACTIONS` it
# rebuilds the 31B answers exactly as the pipeline would at that `FRACTION_TILED` (tiled answer for the hardest
# share, first look for the rest), then scores the 0.880445 recipe on the 596 held-out questions:
# 31B + the two Qwens averaged, calibrated stacker, 5-fold CV × 20 fold splits (his check).
#
# The share used: 0.30 (what scored 0.880445) unless a larger share wins by `MIN_GAIN` with more questions fixed
# than broken, and the test checkpoint has that share tiled. Writes the 31B files at that share
# (`gemma4-31b-ft-tiled__{train,test}__…npz`, same format as the pipeline) and `submission.csv`;
# also `submission_tiled_XX.csv` for every share the test checkpoint covers.
#
# Attach / put under INPUT: the competition data, both checkpoints, and the Qwen files of the 0.88 recipe
# (`qwen3.5-9b-ft-e3__{train,test}__…`, `qwen3.5-9b-ftx-e3__{train,test}__…`; set QWEN_CURATED to use the
# 5-order `qwen3.5-9b-ftx-e3-rot5` files instead).

# %% Settings
FRACTIONS = [0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00]
BASELINE = 0.30           # the share behind 0.880445
MIN_GAIN = 0.005          # ≈ 3 of 596 questions
QWEN_E3 = "qwen3.5-9b-ft-e3__{sp}__*"
QWEN_CURATED = "qwen3.5-9b-ftx-e3__{sp}__*"   # or "qwen3.5-9b-ftx-e3-rot5__{sp}__bn__rev__*"
FORCE_FRACTION = None     # e.g. 0.5 to skip the automatic choice

# %% Code
import glob
import json
import os

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from sklearn.model_selection import StratifiedKFold

INPUT = os.environ.get("KAGGLE_INPUT_DIR", "/kaggle/input")
OUTPUT = os.environ.get("KAGGLE_OUTPUT_DIR", "/kaggle/working")
os.makedirs(OUTPUT, exist_ok=True)
LETTERS = list("ABCDE")


def find(pat, need=True):
    hits = sorted(h for h in glob.glob(f"{INPUT}/**/{pat}", recursive=True) if ".ipynb_checkpoints" not in h)
    hits = [h for h in hits if "rot5" in pat or "rot5" not in os.path.basename(h)]
    if not hits and need:
        raise FileNotFoundError(f"attach {pat}")
    return hits[0] if hits else None


def lsm(z):
    z = z - z.max(1, keepdims=True)
    return z - np.log(np.exp(z).sum(1, keepdims=True))


def nll(z, y):
    return -lsm(z)[np.arange(len(y)), y].mean()


def fit_stack(Ls, y):   # his: temperature per member, then weights + 4 letter biases
    Ts = [minimize_scalar(lambda t, L=L: nll(L / t, y), bounds=(0.05, 50), method="bounded").x for L in Ls]
    C = [lsm(L / T) for L, T in zip(Ls, Ts)]
    k = len(C)
    th = minimize(lambda th: nll(sum(th[i] * C[i] for i in range(k)) + np.r_[0, th[k:]], y),
                  np.r_[np.full(k, 1.0 / k), np.zeros(4)], method="L-BFGS-B").x
    return Ts, th


def apply_stack(Ls, Ts, th):
    return sum(th[i] * lsm(L / T) for i, (L, T) in enumerate(zip(Ls, Ts))) + np.r_[0, th[len(Ls):]]


def oof(Ls, y, seeds=range(20)):
    tot = np.zeros((len(y), 5))
    for s in seeds:
        for a, b in StratifiedKFold(5, shuffle=True, random_state=s).split(np.zeros(len(y)), y):
            Ts, th = fit_stack([L[a] for L in Ls], y[a])
            tot[b] += lsm(apply_stack([L[b] for L in Ls], Ts, th))
    return tot


def load_ck(path):
    z = np.load(path, allow_pickle=False)
    ids = [str(i) for i in z["ids"]]
    Lb, db = z["Lb"].astype(np.float64), z["db"].astype(bool)
    Lt = z["Lt"].astype(np.float64) if z["Lt"].size else Lb.copy()
    dt = z["dt"].astype(bool) if z["dt"].size else np.zeros(0, bool)
    assert db.all(), f"{os.path.basename(path)}: first look not complete ({int(db.sum())}/{len(ids)})"
    srt = np.sort(Lb, 1)
    order = np.argsort(srt[:, -1] - srt[:, -2])        # = the pipeline's tiling order (least confident first)
    done = int(np.argmin(dt)) if not dt.all() else len(dt)   # tiled in order, so the done ones are a prefix
    assert dt[:done].all() and not dt[done:].any(), "tiles not done in order: unexpected checkpoint"
    return ids, Lb, Lt, order, done


def at_fraction(ck, f):
    ids, Lb, Lt, order, done = ck
    n = int(round(len(ids) * f))
    if n > done:
        return None
    L = Lb.copy()
    L[order[:n]] = Lt[order[:n]]
    return L


def qwen_logp(pat, sp, ids):
    z = np.load(find(pat.format(sp=sp)), allow_pickle=False)
    p = np.asarray(z["probs"], np.float64)
    p = (p if p.ndim == 2 else p.mean(1))
    p = p / p.sum(1, keepdims=True)
    m = dict(zip(map(str, z["ids"]), np.log(p + 1e-12)))
    return np.stack([m[i] for i in ids])


def qwen_avg(sp, ids):   # his: the two Qwens averaged in log-probability space
    z = (np.log(np.clip(np.exp(qwen_logp(QWEN_E3, sp, ids)), 1e-9, 1))
         + np.log(np.clip(np.exp(qwen_logp(QWEN_CURATED, sp, ids)), 1e-9, 1))) / 2
    return lsm(z)


data = os.path.dirname(find("train.jsonl"))
train = pd.read_json(os.path.join(data, "train.jsonl"), lines=True)
train["id"] = train.id.astype(str)
gold = dict(zip(train.id, train.answer.map(LETTERS.index)))
sample = pd.read_csv(os.path.join(data, "sample_submission.csv"))
sample["id"] = sample.id.astype(str)

ckH = load_ck(find("ckpt_ft31_heldout.npz"))
f_te = find("ckpt_ft31_test.npz", need=False)
ckT = load_ck(f_te) if f_te else None
H = ckH[0]
y = np.array([gold[i] for i in H])
QH = qwen_avg("train", H)
print(f"held-out: {len(H)} questions, tiled {ckH[4]} ({ckH[4] / len(H):.0%})"
      + (f" | test: {len(ckT[0])} questions, tiled {ckT[4]} ({ckT[4] / len(ckT[0]):.1%})" if ckT else " | no test checkpoint"))

print(f"\n{'share':>6} | 31B alone | 0.88 recipe (CV × 20) | vs {BASELINE:.0%}: fixed / broken | test covered")
OK, ROWS = {}, []
for f in FRACTIONS:
    L = at_fraction(ckH, f)
    if L is None:
        print(f"{f:6.0%} | held-out not tiled that far")
        continue
    ok = oof([L, QH], y).argmax(1) == y
    OK[f] = ok
    base = OK.get(BASELINE)
    fx = br = 0
    if base is not None:
        fx, br = int((~base & ok).sum()), int((base & ~ok).sum())
    cover = ckT is not None and int(round(len(ckT[0]) * f)) <= ckT[4]
    ROWS.append((f, ok.mean(), fx, br, cover))
    print(f"{f:6.0%} | {np.mean(L.argmax(1) == y):.4f}    | {ok.mean():.4f}                | {fx:3d} / {br:3d}"
          f"            | {'yes' if cover else 'NO'}")
assert BASELINE in OK, "the held-out checkpoint must be tiled at least to the baseline share"

pick = BASELINE
for f, acc, fx, br, cover in ROWS:
    gain = acc - OK[BASELINE].mean()
    if cover and gain >= MIN_GAIN and fx > br and gain > OK[pick].mean() - OK[BASELINE].mean():
        pick = f
if FORCE_FRACTION is not None:
    pick = FORCE_FRACTION
print(f"\nshare used: {pick:.0%}" + (" (FORCE_FRACTION)" if FORCE_FRACTION is not None else
      f" ({BASELINE:.0%} unless a larger share gained ≥ {MIN_GAIN:.3f} with more fixed than broken and is tiled on test)"))


def softmax(L):
    z = np.exp(L - L.max(1, keepdims=True))
    return z / z.sum(1, keepdims=True)


def save_run(ids, L, tag, f):
    out = os.path.join(OUTPUT, f"gemma4-31b-ft-tiled__{tag}__bnsys__id__s0of1.npz")
    N = len(ids)
    np.savez(out, ids=np.array(ids), probs=softmax(L)[:, None].astype(np.float32), mass=np.full((N, 1), np.nan),
             ntok=np.zeros(N, np.int32), secs=np.zeros(N, np.float32), nan=np.zeros((N, 1), bool),
             meta=np.array(json.dumps({"key": "gemma4-31b-ft-tiled", "split": tag, "fraction_tiled": f})))
    return os.path.basename(out)


if ckT is None:
    raise SystemExit("no ckpt_ft31_test.npz: attach it to write the test files and the submission")
T = sample.id.tolist()
posT = {i: k for k, i in enumerate(ckT[0])}
assert set(T) <= set(posT), "the test checkpoint does not cover every sample_submission id"
QT = qwen_avg("test", T)
for f, acc, fx, br, cover in ROWS:
    if not cover:
        continue
    LhF, LtF = at_fraction(ckH, f), at_fraction(ckT, f)[[posT[i] for i in T]]
    Ts, th = fit_stack([LhF, QH], y)
    pred = apply_stack([LtF, QT], Ts, th).argmax(1)
    sub = pd.DataFrame({"id": T, "answer": [LETTERS[k] for k in pred]})
    sub.to_csv(os.path.join(OUTPUT, f"submission_tiled_{int(round(f * 100))}.csv"), index=False)
    if f == pick:
        sub.to_csv(os.path.join(OUTPUT, "submission.csv"), index=False)
        a_h = np.mean(LhF.argmax(1) == QH.argmax(1))
        a_t = np.mean(LtF.argmax(1) == QT.argmax(1))
        print(f"wrote {save_run(H, LhF, 'train', f)}, {save_run(ckT[0], at_fraction(ckT, f), 'test', f)}, submission.csv")
        print(f"temperatures {np.round(Ts, 2).tolist()} | weights {np.round(th[:2], 3).tolist()} | "
              f"letter bias {np.round(np.r_[0, th[2:]], 3).tolist()}")
        print(f"agreement 31B vs Qwens: held-out {a_h:.1%} | test {a_t:.1%} -> "
              + ("OK" if abs(a_h - a_t) <= 0.10 else "STOP: files look misaligned, do not submit"))
print("other shares written as submission_tiled_XX.csv")
