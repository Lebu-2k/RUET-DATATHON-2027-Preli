# %% [markdown]
# # অন্বেষণ — final stacked submission (CPU, ~10–20 min)
#
# **What this does.** It takes the saved answers of every model we trust (no GPU work here), learns how to combine
# them on the team's **596 held-out questions** (fold 0, which none of the fine-tuned models trained on), checks each
# way of combining *honestly* with nested cross-validation, and writes the submission.
#
# It keeps everything from the 0.8668 notebook (`onneshon_31b_heldout`) and the 0.852 pipeline (`allah-malum`):
# * the teammate's Gemma 4 31B run: 560-token first look, then whole image + 4 zoom tiles × 5 option orders for the
#   hardest 30% (his saved test outputs + the held-out checkpoint; nothing is re-scored);
# * his text-only TF-IDF model (stage 1), now a separate member so the stacker learns its weight
#   (his fixed weight was 0.05);
# * the calibrated stacker (one temperature per model, one weight per model, 4 letter biases).
#
# and adds what helped in our tests:
# * **the fine-tuned 31B** (tiled 31B + fine-tuned 31B was 0.862 on held-out vs 0.851 for tiled 31B + Qwen);
# * **Qwen with 5 option orders** (0.8557 vs 0.8507 in the stack).
#
# **Three ways of combining, compared fairly** (same folds, each tuned only on the training part of each fold):
# 1. `linear` — the 0.8668 stacker, with all available models and weights kept ≥ 0.
# 2. `optuna_linear` — Optuna picks which models to keep, how strongly to pull the weights together
#    (regularisation), and whether to use temperatures and letter biases.
# 3. `lgbm_mono` — a small LightGBM model that scores each option from every model's confidence, with
#    **monotonic constraints**: "a model is more confident in this option" can only raise the option's score.
#    That stops the trees from learning noise like "very confident → less likely right" from 596 questions.
#    (The linear stacker is already monotonic because its weights are kept ≥ 0.)
#
# **Which one is submitted.** `linear` unless another method beats it on the nested check by at least
# `MIN_GAIN` and fixes more questions than it breaks. With only 596 questions, small differences are noise, and
# Optuna on a small set can overfit; the nested check is what keeps that honest. All three are written as
# separate files so you can also submit them yourself.
#
# **Attach (Add Input):** the competition data; the teammate's `31b-pipeline` dataset (test logits); the output or
# dataset with the held-out files (`gemma4-31b-tiled__train__…npz`, `ckpt_31b_heldout.npz`); every member's
# held-out (`…__train__…`) and test (`…__test__…`) prediction files. A model is used only if both are found.
# Accelerator: none needed.

# %% Settings
USE_BASE_31B = True       # False = Stage-2 style: no base 31B (Stage 2 can only afford ONE 31B: the fine-tuned one)
MEMBERS = {   # name: (held-out file pattern, test file pattern); searched anywhere under /kaggle/input
    "31b_ft_tiled":   ("gemma4-31b-ft-tiled__train__*.npz", "gemma4-31b-ft-tiled__test__*.npz"),   # ft31_tiled_pipeline
    "31b_ft":         ("gemma4-31b-ft-full560__train__*.npz", "gemma4-31b-ft-full560__test__*.npz|test_probs_gemma31b_ft.csv"),
    "qwen_dora_rot5": ("qwen9b-dora-e3-rot5__train__bn__rev__*.npz", "qwen9b-dora-e3-rot5__test__bn__rev__*.npz"),
    "qwen_ft_e3":     ("qwen3.5-9b-ft-e3__train__*.npz", "qwen3.5-9b-ft-e3__test__*.npz"),
    "26b":            ("gemma4-26b-a4b__train__*.npz", "gemma4-26b-a4b__test__*.npz"),
}
USE_TEXT_MEMBER = True    # his TF-IDF text model as its own member (else his fixed 0.05 tie-break inside the 31B)
W_TEXT_FIXED = 0.05       # used only when the text model is not a separate member
CV_SEEDS = 5              # repeats of 5-fold CV for the plain comparison
N_TRIALS = 40             # Optuna trials per tuning run
OUTER_SEEDS = 2           # repeats of the outer 5-fold loop for the nested (honest) check
MIN_GAIN = 0.005          # another method must beat `linear` by this much on the nested check (≈ 3 questions)
FINAL_METHOD = "auto"     # "auto" | "linear" | "optuna_linear" | "lgbm_mono"
PREVIOUS_SUBMISSION = None   # e.g. "submission_0.8668.csv" (searched under /kaggle/input): counts changed answers
SEED = 42

# %% Setup
import glob
import json
import os
import re
import time
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore")
INPUT = os.environ.get("KAGGLE_INPUT_DIR", "/kaggle/input")
OUTPUT = os.environ.get("KAGGLE_OUTPUT_DIR", "/kaggle/working")
os.makedirs(OUTPUT, exist_ok=True)
LETTERS = list("ABCDE")
T0 = time.time()
try:
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
except ImportError:
    optuna = None
    print("optuna not installed: optuna_linear is skipped (Kaggle has it; locally: pip install optuna)")
try:
    import lightgbm as lgb
except ImportError:
    lgb = None
    print("lightgbm not installed: lgbm_mono is skipped")


def find(pattern):
    """First file matching any of the |-separated patterns, anywhere under INPUT (ignores .ipynb checkpoints)."""
    for pat in pattern.split("|"):
        hits = sorted(h for h in glob.glob(os.path.join(INPUT, "**", pat), recursive=True) if ".ipynb_checkpoints" not in h)
        if hits:
            return hits[0]
    return None


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


data_hits = [os.path.dirname(p) for p in glob.glob(os.path.join(INPUT, "**", "train.jsonl"), recursive=True)
             if os.path.exists(os.path.join(os.path.dirname(p), "test.jsonl"))
             and os.path.exists(os.path.join(os.path.dirname(p), "sample_submission.csv"))]
assert data_hits, f"competition data (train.jsonl, test.jsonl, sample_submission.csv) not found under {INPUT}"
DATA = data_hits[0]
train = load_jsonl(os.path.join(DATA, "train.jsonl"))
test = load_jsonl(os.path.join(DATA, "test.jsonl"))
sample = pd.read_csv(os.path.join(DATA, "sample_submission.csv"))
y_all = np.array([LETTERS.index(r["answer"]) for r in train])
_, va = next(iter(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(len(y_all)), y_all)))
HELD = [train[i]["id"] for i in va]
TEST = [r["id"] for r in test]
print(f"data: {DATA} | train {len(train)} | held-out fold 0: {len(HELD)} | test {len(TEST)}")


# %% Reading prediction files
def lsm(L):
    L = np.asarray(L, np.float64)
    L = np.where(np.isfinite(L), L, 0.0)
    L = L - L.max(1, keepdims=True)
    return L - np.log(np.exp(L).sum(1, keepdims=True))


def read_npz(path):
    """ids + probs (N, views, 5) from a run file; Kaggle downloads may nest the arrays under 'name/'."""
    z = np.load(path, allow_pickle=False)
    names = {os.path.basename(n[:-4] if n.endswith(".npy") else n): n for n in z.files}
    ids = [str(i) for i in z[names["ids"]]]
    P = np.asarray(z[names["probs"]], np.float64)
    return ids, P[:, None] if P.ndim == 2 else P


def load_member(path, ids):
    """(len(ids), 5) log-probs in the order of ids, averaged over option orders; None if any id is missing."""
    if path.endswith(".csv"):
        d = pd.read_csv(path)
        have, P = [str(i) for i in d["id"]], d[LETTERS].to_numpy(np.float64)[:, None]
    else:
        have, P = read_npz(path)
    pos = {i: k for k, i in enumerate(have)}
    miss = [i for i in ids if i not in pos]
    if miss:
        print(f"   {os.path.basename(path)}: {len(miss)} of {len(ids)} questions missing (e.g. {miss[:2]}) → skipped")
        return None
    P = P[[pos[i] for i in ids]]
    return lsm(np.log(np.clip(P, 1e-9, 1)).mean(1))


def load_ckpt_Lt(path):
    z = np.load(path, allow_pickle=False)
    names = {os.path.basename(n[:-4] if n.endswith(".npy") else n): n for n in z.files}
    return np.asarray(z[names["Lt"]], np.float64)


# %% His stage 1: the text-only model (exactly as in allah-malum), out-of-fold on train + averaged on test
def parse_options(options_bn):
    raw = ([str(options_bn.get(k, options_bn.get(k.lower(), ""))) for k in LETTERS] if isinstance(options_bn, dict)
           else [str(x) for x in options_bn])
    return [re.sub(r"^[A-Ea-e][\)\.\:\-]\s*", "", x.strip()) for x in raw]


def text_model():
    from scipy.sparse import hstack, csr_matrix
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    from sklearn.model_selection import GroupKFold
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    peer_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), max_features=20000)
    peer_vec.fit([o for r in train for o in parse_options(r["options_bn"])])

    def feats(rows, has_labels):
        texts, num, labels, groups = [], [], [], []
        for g, row in enumerate(rows):
            q, opts = row["question_bn"].strip(), parse_options(row["options_bn"])
            gold = LETTERS.index(str(row["answer"]).strip().upper()) if has_labels else -1
            lens = np.array([len(o) for o in opts], np.float32)
            mean_len = float(lens.mean()) + 1e-6
            len_ranks = np.argsort(np.argsort(lens)) / 4.0
            is_asc, is_desc = float(list(lens) == sorted(lens)), float(list(lens) == sorted(lens, reverse=True))
            q_words = set(q.split())
            sim = cosine_similarity(peer_vec.transform(opts))
            np.fill_diagonal(sim, 0.0)
            mean_sim, max_sim = sim.sum(1) / 4.0, sim.max(1)
            sim_ranks = np.argsort(np.argsort(mean_sim)) / 4.0
            for oi, opt in enumerate(opts):
                texts.append(f"{q} [SEP] {opt}")
                labels.append(int(oi == gold) if has_labels else 0)
                groups.append(g)
                num.append([lens[oi] / mean_len, float(lens[oi] == lens.max()), float(lens[oi] == lens.min()),
                            float(len_ranks[oi]), is_asc * (oi / 4.0), is_desc * (oi / 4.0),
                            len(q_words & set(opt.split())) / (len(q_words) + 1e-6), float("(" in opt or ")" in opt),
                            float("‌" in opt or "‍" in opt), float(bool(re.search(r"[A-Za-z]", opt))),
                            float("," in opt), float(mean_sim[oi]), float(max_sim[oi]), float(sim_ranks[oi]),
                            float(mean_sim[oi] == mean_sim.max()), float(mean_sim[oi] == mean_sim.min())])
        return texts, np.asarray(num, np.float32), np.asarray(labels), np.asarray(groups)

    tr_t, tr_n, tr_y, tr_g = feats(train, True)
    te_t, te_n, _, _ = feats(test, False)
    cv_ = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), max_features=40000, sublinear_tf=True)
    wv_ = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), max_features=20000, sublinear_tf=True)
    sc_ = StandardScaler()
    X_tr = hstack([cv_.fit_transform(tr_t), wv_.fit_transform(tr_t), csr_matrix(sc_.fit_transform(tr_n))]).tocsr()
    X_te = hstack([cv_.transform(te_t), wv_.transform(te_t), csr_matrix(sc_.transform(te_n))]).tocsr()
    oof, tst = np.zeros(len(tr_y)), np.zeros(len(te_t))
    for tr_i, dev_i in GroupKFold(n_splits=5).split(X_tr, tr_y, tr_g):
        clf = LogisticRegression(C=0.8, max_iter=1000).fit(X_tr[tr_i], tr_y[tr_i])
        oof[dev_i] = clf.decision_function(X_tr[dev_i])
        tst += clf.decision_function(X_te) / 5.0
    oof, tst = oof.reshape(len(train), 5), tst.reshape(len(test), 5)
    print(f"text model: out-of-fold accuracy on all train {np.mean(oof.argmax(1) == y_all):.4f}")
    return dict(zip([r["id"] for r in train], oof)), tst


TXT_TRAIN, TXT_TEST = text_model()
txt_held = np.stack([TXT_TRAIN[i] for i in HELD])

# %% Members: held-out + test log-probs for every model that has both
H, T, NAMES = [], [], []


def add(name, Lh, Lt):
    H.append(lsm(Lh)); T.append(lsm(Lt)); NAMES.append(name)
    print(f"   + {name:16s} held-out alone {np.mean(H[-1].argmax(1) == y_all[va]):.4f}")


print("members:")
# the teammate's tiled 31B: raw logits (held-out checkpoint + his test logits) if available, else the combined file
f_t31 = find("gemma4-31b-tiled__train__*.npz") if USE_BASE_31B else None
f_ck, f_tta5 = find("ckpt_31b_heldout.npz"), find("gemma4_31b_test_tiled_tta5_logits.npy")
if not USE_BASE_31B:
    print("   (base 31B left out: USE_BASE_31B = False)")
elif f_t31 and f_ck and f_tta5:
    ck_ids, _ = read_npz(f_t31)                     # the checkpoint rows follow this file's id order
    Lt_ck = load_ckpt_Lt(f_ck)
    assert len(Lt_ck) == len(ck_ids), "ckpt_31b_heldout.npz and the tiled .npz come from different runs"
    pos = {i: k for k, i in enumerate(ck_ids)}
    raw_h, raw_t = Lt_ck[[pos[i] for i in HELD]], np.load(f_tta5).astype(np.float64)
    assert raw_t.shape == (len(TEST), 5), raw_t.shape
    if USE_TEXT_MEMBER:
        add("31b_tiled", raw_h, raw_t)
    else:
        add("31b_tiled+text", raw_h + W_TEXT_FIXED * txt_held, raw_t + W_TEXT_FIXED * TXT_TEST)
elif f_t31 and find("gemma4-31b-tiled__test__*.npz"):
    print("   (raw 31B logits not found: using the combined tiled file, text tie-break already inside)")
    add("31b_tiled+text", load_member(f_t31, HELD), load_member(find("gemma4-31b-tiled__test__*.npz"), TEST))
else:
    raise SystemExit("USE_BASE_31B = True needs the teammate's tiled 31B files: gemma4-31b-tiled__train__*.npz plus either "
                     "ckpt_31b_heldout.npz + gemma4_31b_test_tiled_tta5_logits.npy or gemma4-31b-tiled__test__*.npz")
for name, (ph, pt) in MEMBERS.items():
    if name == "31b_ft" and "31b_ft_tiled" in NAMES:
        print("   - 31b_ft           not used: the fine-tuned tiled run already contains its first look")
        continue
    fh, ft = find(ph), find(pt)
    if not fh or not ft:
        print(f"   - {name:16s} not used: {'held-out' if not fh else 'test'} file not found ({ph if not fh else pt})")
        continue
    Lh, Lt = load_member(fh, HELD), load_member(ft, TEST)
    if Lh is not None and Lt is not None:
        add(name, Lh, Lt)
if USE_TEXT_MEMBER:
    add("text", txt_held, TXT_TEST)
assert NAMES and NAMES[0] != "text", "no 31B member found: attach the 31B files"
H, T = np.stack(H), np.stack(T)          # (M, 596, 5), (M, n_test, 5)
y = y_all[va]
M = len(NAMES)
print(f"{M} members: {NAMES}")


# %% Method 1/2: the calibrated linear stacker (weights ≥ 0 → monotonic), optionally regularised
def fit_linear(X, yy, use=None, lam=0.0, bias=True, temp=True):
    """X (M, N, 5). Temperature per member (fitted alone), then weights a ≥ 0 + letter biases by penalised NLL.
    lam pulls the weights towards their mean (λ·Σ(a−ā)²). Returns a predict function giving log-scores."""
    use = list(range(len(X))) if use is None else list(use)
    Ts = []
    for k in use:
        Ts.append(minimize_scalar(lambda t: -lsm(X[k] / t)[np.arange(len(yy)), yy].mean(), bounds=(0.05, 50),
                                  method="bounded").x if temp else 1.0)
    C = np.stack([lsm(X[k] / t) for k, t in zip(use, Ts)])
    n_b = 4 if bias else 0

    def f(th):
        a, b = th[:len(use)], np.r_[0, th[len(use):]] if bias else np.zeros(5)
        Z = lsm(np.tensordot(a, C, 1) + b)
        return -Z[np.arange(len(yy)), yy].mean() + lam * np.sum((a - a.mean()) ** 2)
    th = minimize(f, np.r_[np.full(len(use), 1.0 / len(use)), np.zeros(n_b)], method="L-BFGS-B",
                  bounds=[(0, None)] * len(use) + [(None, None)] * n_b).x
    a, b = th[:len(use)], np.r_[0, th[len(use):]] if bias else np.zeros(5)

    def predict(Xn):
        return lsm(np.tensordot(a, np.stack([lsm(Xn[k] / t) for k, t in zip(use, Ts)]), 1) + b)
    predict.info = dict(members=[NAMES[k] for k in use], weights=np.round(a, 3).tolist(),
                        temperatures=np.round(Ts, 2).tolist(), letter_bias=np.round(b, 2).tolist())
    return predict


def cv_scores(fit, X, yy, seeds=1, seed0=0):
    """Out-of-fold log-scores (summed over seeds) for a fit(Xtr, ytr) -> predict function."""
    out = np.zeros((X.shape[1], 5))
    for s in range(seeds):
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed0 + s).split(np.zeros(len(yy)), yy):
            out[te] += fit(X[:, tr], yy[tr])(X[:, te])
    return out


def nll(S, yy):
    return float(-lsm(S)[np.arange(len(yy)), yy].mean())


def linear_params(p):
    use = [k for k in range(M) if p.get(f"use_{k}", True)]
    return dict(use=use or [0], lam=p.get("lam", 0.0), bias=p.get("bias", True), temp=p.get("temp", True))


def tune_linear(X, yy, seed):
    """Optuna on (X, yy) only: which members, regularisation, letter bias, temperatures. Objective: 5-fold NLL."""
    def objective(trial):
        p = {f"use_{k}": trial.suggest_categorical(f"use_{k}", [True, False]) for k in range(M)}
        p.update(lam=trial.suggest_float("lam", 1e-4, 10.0, log=True), bias=trial.suggest_categorical("bias", [True, False]),
                 temp=trial.suggest_categorical("temp", [True, False]))
        q = linear_params(p)
        return nll(cv_scores(lambda a, b: fit_linear(a, b, **q), X, yy, seed0=seed + 1000), yy)
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.enqueue_trial({**{f"use_{k}": True for k in range(M)}, "lam": 1e-4, "bias": True, "temp": True})  # = linear
    study.optimize(objective, n_trials=N_TRIALS)
    return linear_params(study.best_params)


def fit_optuna_linear(X, yy, seed=SEED):
    q = tune_linear(X, yy, seed)
    pred = fit_linear(X, yy, **q)
    pred.info["optuna"] = dict(lam=round(q["lam"], 5), bias=q["bias"], temp=q["temp"])
    return pred


# %% Method 3: LightGBM option scorer with monotonic constraints
def option_features(X):
    """One row per (question, option). Per member: log-prob (+), gap to the best other option (+), rank (−),
    question margin (free). Plus: members voting for the option (+), option position (free)."""
    Mx, N, _ = X.shape
    cols, mono = [], []
    for k in range(Mx):
        L = X[k]
        srt = np.sort(L, 1)
        best_other = np.where(L == srt[:, -1:], srt[:, -2:-1], srt[:, -1:])
        rank = np.argsort(np.argsort(-L, 1), 1)
        cols += [L, L - best_other, rank, np.repeat(srt[:, -1:] - srt[:, -2:-1], 5, 1)]
        mono += [1, 1, -1, 0]
    votes = sum((X[k].argmax(1)[:, None] == np.arange(5)[None]).astype(float) for k in range(Mx))
    cols += [votes, np.tile(np.arange(5), (N, 1))]
    mono += [1, 0]
    return np.stack([c.reshape(-1) for c in cols], 1), mono


def fit_lgbm(X, yy, params):
    F, mono = option_features(X)
    target = (np.arange(5)[None] == yy[:, None]).reshape(-1).astype(int)
    model = lgb.LGBMClassifier(objective="binary", monotone_constraints=mono, monotone_constraints_method="advanced",
                               verbose=-1, random_state=SEED, n_jobs=4, **params).fit(F, target)

    def predict(Xn):
        Fn, _ = option_features(Xn)
        p = np.clip(model.predict_proba(Fn)[:, 1].reshape(-1, 5), 1e-6, 1)
        return lsm(np.log(p))
    predict.info = dict(params=params)
    return predict


LGB_DEFAULT = dict(n_estimators=200, learning_rate=0.03, num_leaves=7, min_child_samples=30, reg_lambda=1.0,
                   colsample_bytree=0.8, subsample=0.8, subsample_freq=1)


def tune_lgbm(X, yy, seed):
    def objective(trial):
        p = dict(n_estimators=trial.suggest_int("n_estimators", 50, 400, step=25),
                 learning_rate=trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
                 num_leaves=trial.suggest_int("num_leaves", 3, 15),
                 min_child_samples=trial.suggest_int("min_child_samples", 10, 80),
                 reg_lambda=trial.suggest_float("reg_lambda", 1e-3, 20.0, log=True),
                 colsample_bytree=trial.suggest_float("colsample_bytree", 0.4, 1.0),
                 subsample=trial.suggest_float("subsample", 0.5, 1.0), subsample_freq=1)
        return nll(cv_scores(lambda a, b: fit_lgbm(a, b, p), X, yy, seed0=seed + 2000), yy)
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.enqueue_trial({k: v for k, v in LGB_DEFAULT.items() if k != "subsample_freq"})
    study.optimize(objective, n_trials=N_TRIALS)
    return {**study.best_params, "subsample_freq": 1}


def fit_lgbm_mono(X, yy, seed=SEED):
    return fit_lgbm(X, yy, tune_lgbm(X, yy, seed) if optuna else LGB_DEFAULT)


# %% Honest comparison on the 596 held-out questions
def mcnemar(base_ok, new_ok):
    from math import comb
    f, b = int((~base_ok & new_ok).sum()), int((base_ok & ~new_ok).sum())
    n = f + b
    p = 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(f, b) + 1)) / 2 ** n)
    return f, b, p


print("\nsingle models and plain combinations (5-fold CV × %d seeds):" % CV_SEEDS)
for k in range(M):
    print(f"   {NAMES[k]:28s} {np.mean(H[k].argmax(1) == y):.4f}")
base_oof = cv_scores(lambda a, b: fit_linear(a, b), H, y, seeds=CV_SEEDS)
print(f"   {'linear, all members':28s} {np.mean(base_oof.argmax(1) == y):.4f}")
if M > 1:
    for k in range(M):   # leave-one-out: what each member adds
        rest = [j for j in range(M) if j != k]
        o = cv_scores(lambda a, b: fit_linear(a, b, use=rest), H, y, seeds=CV_SEEDS)
        print(f"   {'  without ' + NAMES[k]:28s} {np.mean(o.argmax(1) == y):.4f}")

METHODS = {"linear": lambda X, yy, seed: fit_linear(X, yy)}
if optuna:
    METHODS["optuna_linear"] = fit_optuna_linear
if lgb:
    METHODS["lgbm_mono"] = fit_lgbm_mono
print(f"\nnested check ({OUTER_SEEDS} × 5 outer folds; Optuna {N_TRIALS} trials inside each — a few minutes):")
NESTED = {}
for name, fit in METHODS.items():
    t = time.time()
    S = np.zeros((len(y), 5))
    for s in range(OUTER_SEEDS):
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=100 + s).split(np.zeros(len(y)), y):
            S[te] += fit(H[:, tr], y[tr], SEED + s)(H[:, te])
    NESTED[name] = S
    print(f"   {name:14s} accuracy {np.mean(S.argmax(1) == y):.4f} | log-loss {nll(S / OUTER_SEEDS, y):.4f} "
          f"| {time.time() - t:.0f} s")
ok = {k: S.argmax(1) == y for k, S in NESTED.items()}
pick = "linear"
for name in NESTED:
    if name == "linear":
        continue
    f, b, p = mcnemar(ok["linear"], ok[name])
    gain = ok[name].mean() - ok["linear"].mean()
    print(f"   {name} vs linear: {gain * 100:+.2f} points (fixed {f}, broken {b}, p={p:.2f})")
    if gain >= MIN_GAIN and f > b and gain > ok[pick].mean() - ok["linear"].mean():
        pick = name
if FINAL_METHOD != "auto":
    pick = FINAL_METHOD
print(f"\nsubmitting: {pick}" + (" (chosen by the nested check)" if FINAL_METHOD == "auto" else " (FINAL_METHOD)"))

# %% Fit every method on all 596 questions, write the submissions, safety checks
def write(name, S):
    sub = pd.DataFrame({"id": TEST, "answer": [LETTERS[k] for k in S.argmax(1)]}).set_index("id").loc[sample["id"]]
    sub = sub.reset_index()
    assert len(sub) == len(sample) and sub["answer"].isin(LETTERS).all()
    path = os.path.join(OUTPUT, f"submission_{name}.csv")
    sub.to_csv(path, index=False)
    return sub, path


FINAL = {}
for name, fit in METHODS.items():
    pred = fit(H, y, SEED)
    FINAL[name] = pred(T)
    sub, path = write(name, FINAL[name])
    print(f"{name}: {json.dumps(pred.info, ensure_ascii=False)}")
    print(f"   → {os.path.basename(path)} | letters {sub['answer'].value_counts(normalize=True).sort_index().round(3).to_dict()}")

chosen = FINAL[pick].argmax(1)
sub, _ = write(pick, FINAL[pick])
sub.to_csv(os.path.join(OUTPUT, "submission.csv"), index=False)

problems = []
print("\nsafety check — each member's agreement with the 31B on held-out vs test (misaligned files drop towards ~20%):")
for k in range(1, M):
    a_h, a_t = np.mean(H[0].argmax(1) == H[k].argmax(1)), np.mean(T[0].argmax(1) == T[k].argmax(1))
    print(f"   {NAMES[k]:16s} held-out {a_h:.1%} | test {a_t:.1%}")
    if abs(a_h - a_t) > 0.10:
        problems.append(NAMES[k])
print(f"   answers changed vs the 31B alone: {np.mean(chosen != T[0].argmax(1)):.1%} "
      f"(held-out: {np.mean(NESTED[pick].argmax(1) != H[0].argmax(1)):.1%})")
for other in FINAL:
    if other != pick:
        print(f"   {pick} vs {other}: {int((chosen != FINAL[other].argmax(1)).sum())} test answers differ")
if PREVIOUS_SUBMISSION:
    fp = find(PREVIOUS_SUBMISSION)
    if fp:
        old = pd.read_csv(fp).set_index("id")["answer"].reindex(sub["id"])
        print(f"   vs {os.path.basename(fp)}: {int((old.values != sub['answer'].values).sum())} of {len(sub)} answers differ")
print("\nCHECK: OK — submit /kaggle/working/submission.csv" if not problems else
      f"\nCHECK: STOP — {problems} agree with the 31B much less on test than on held-out: their test file is "
      "probably misaligned or broken. Do not submit; send this output.")
print(f"done in {(time.time() - T0) / 60:.1f} min")
