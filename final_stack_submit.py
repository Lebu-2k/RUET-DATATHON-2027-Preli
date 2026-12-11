# %% [markdown]
# # অন্বেষণ — final stacked submission (CPU, ~10–20 min)
#
# **What this does.** It takes the saved answers of every model (no GPU work here), learns how to combine them on
# the team's **596 held-out questions** (fold 0, which none of the fine-tuned models trained on), and writes the
# submission.
#
# **Step 1 — his 0.8804 recipe is the baseline.** Fine-tuned 31B with zoom tiles (`ft31_tiled_pipeline`) +
# ONE Qwen member that is the average of his two Qwen fine-tunes (`qwen3.5-9b-ft-e3` and the curated
# `qwen3.5-9b-ftx-e3`), combined by the calibrated stacker (one temperature + one weight per member, 4 letter
# biases). That is exactly what scored 0.8804.
#
# **Step 2 — other recipes, compared on the same 596 questions (5-fold CV × 20 seeds, his check):**
# * our **5-option-order Qwen** folded into the Qwen average (`qwen_avg3`) or as its own member;
# * the three Qwens as separate members;
# * his text-only TF-IDF model; the teammate's **base** tiled 31B.
# A recipe replaces the baseline only if it is better by `MIN_GAIN` (≈ 3 questions) **and** fixes more questions
# than it breaks. Every recipe is also written as `submission_recipe_<name>.csv`, so you can submit any of them.
#
# **Step 3 — three ways of combining the chosen recipe, checked with nested CV:** `linear` (the stacker above),
# `optuna_linear` (Optuna picks members/regularisation/biases), `lgbm_mono` (LightGBM with monotonic constraints:
# "a model is more confident in this option" can only raise its score). `linear` is kept unless another wins by
# `MIN_GAIN` with more fixed than broken.
#
# **Attach (Add Input):** the competition data, and the held-out (`…__train__…`) + test (`…__test__…`) files of:
# `gemma4-31b-ft-tiled`, `qwen3.5-9b-ft-e3`, `qwen3.5-9b-ftx-e3`, `qwen9b-dora-e3-rot5` (`__bn__rev__`, 5 orders);
# optionally the base 31B (`gemma4-31b-tiled__train__…npz`, `ckpt_31b_heldout.npz`, his `31b-pipeline` test logits).
# A model is used only if both its held-out and test files are found. Accelerator: none.

# %% Settings
USE_BASE_31B = True       # also load the teammate's BASE tiled 31B (only used if a recipe below includes "31b_tiled")
MEMBERS = {   # name: (held-out file pattern, test file pattern); searched anywhere under /kaggle/input
    "31b_ft_tiled":   ("gemma4-31b-ft-tiled__train__*.npz", "gemma4-31b-ft-tiled__test__*.npz"),   # ft31_tiled_pipeline
    "31b_ft":         ("gemma4-31b-ft-full560__train__*.npz", "gemma4-31b-ft-full560__test__*.npz|test_probs_gemma31b_ft.csv"),
    "qwen_ft_e3":     ("qwen3.5-9b-ft-e3__train__*.npz|qwen3.5-9b-ft-e3-*__train__*.npz", "qwen3.5-9b-ft-e3__test__*.npz|qwen3.5-9b-ft-e3-*__test__*.npz"),          # teammate, 1 order
    "qwen_ftx_e3":    ("qwen3.5-9b-ftx-e3__train__*.npz|qwen3.5-9b-ftx-e3-*__train__*.npz", "qwen3.5-9b-ftx-e3__test__*.npz|qwen3.5-9b-ftx-e3-*__test__*.npz"),        # teammate, curated extra
    "qwen_dora_rot5": ("qwen9b-dora-e3-rot5__train__bn__rev__*.npz", "qwen9b-dora-e3-rot5__test__bn__rev__*.npz"),  # ours, 5 orders
    "qwen_ft_e3_rot5":  ("qwen3.5-9b-ft-e3-rot5__train__*.npz", "qwen3.5-9b-ft-e3-rot5__test__*.npz"),    # his, rescored, 5 orders
    "qwen_ftx_e3_rot5": ("qwen3.5-9b-ftx-e3-rot5__train__*.npz", "qwen3.5-9b-ftx-e3-rot5__test__*.npz"),  # his, rescored, 5 orders
    "26b":            ("gemma4-26b-a4b__train__*.npz", "gemma4-26b-a4b__test__*.npz"),
}
# averaged members: the mean of the listed members' log-probs, used as ONE member (his 0.8804 trick "qwen3.5-9b-ft-avg2")
AVERAGES = {
    "qwen_avg2": ["qwen_ft_e3", "qwen_ftx_e3"],                      # exactly his
    "qwen_avg3": ["qwen_ft_e3", "qwen_ftx_e3", "qwen_dora_rot5"],    # his + our 5-order Qwen
    "qwen_avg3_rot5": ["qwen_ft_e3_rot5", "qwen_ftx_e3_rot5", "qwen_dora_rot5"],   # all three Qwens with 5 orders
}
# recipes = which members go into the stacker. The FIRST one is the baseline (his 0.8804 submission); another
# recipe replaces it only if it is better by MIN_GAIN on the held-out CV AND fixes more questions than it breaks.
RECIPES = {
    "his_0.8804":             ["31b_ft_tiled", "qwen_avg2"],
    "avg3 (+5-order qwen)":   ["31b_ft_tiled", "qwen_avg3"],
    "avg2 + rot5 separate":   ["31b_ft_tiled", "qwen_avg2", "qwen_dora_rot5"],
    "3 qwens separate":       ["31b_ft_tiled", "qwen_ft_e3", "qwen_ftx_e3", "qwen_dora_rot5"],
    "avg3 + text":            ["31b_ft_tiled", "qwen_avg3", "text"],
    "avg3 + base 31b":        ["31b_ft_tiled", "qwen_avg3", "31b_tiled"],
    "avg3 + base 31b + text": ["31b_ft_tiled", "qwen_avg3", "31b_tiled", "text"],
    "his_0.8804 + base 31b":  ["31b_ft_tiled", "qwen_avg2", "31b_tiled"],
    "avg3 all 5-order":       ["31b_ft_tiled", "qwen_avg3_rot5"],
    "avg3 all 5-order + text": ["31b_ft_tiled", "qwen_avg3_rot5", "text"],
}
RECIPE_SEEDS = 20         # repeats of 5-fold CV for the recipe comparison (his number)
FORCE_RECIPE = None       # e.g. "avg3 (+5-order qwen)" to skip the automatic choice
W_TEXT_FIXED = 0.05       # only for the base 31B when its raw logits are missing (text tie-break already inside)
CV_SEEDS = 5              # repeats of 5-fold CV for the leave-one-out table
N_TRIALS = 40             # Optuna trials per tuning run
OUTER_SEEDS = 2           # repeats of the outer 5-fold loop for the nested (honest) check
MIN_GAIN = 0.005          # a recipe / method must beat the baseline by this much (≈ 3 of 596 questions)
FINAL_METHOD = "auto"     # "auto" | "linear" | "optuna_linear" | "lgbm_mono"
PREVIOUS_SUBMISSION = None   # e.g. "submission_0.8804.csv" (searched under /kaggle/input): counts changed answers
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
        hits = sorted(h for h in glob.glob(os.path.join(INPUT, "**", pat), recursive=True) if ".ipynb_checkpoints" not in h
                      and ("rot5" in pat or "rot5" not in os.path.basename(h)))   # 5-order files only for 5-order members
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

# %% Method 1/2: the calibrated linear stacker (weights ≥ 0 → monotonic), optionally regularised
def fit_linear(X, yy, use=None, lam=0.0, bias=True, temp=True, names=None):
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
    predict.info = dict(members=[(names or NAMES)[k] for k in use], weights=np.round(a, 3).tolist(),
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


def mcnemar(base_ok, new_ok):
    from math import comb
    f, b = int((~base_ok & new_ok).sum()), int((base_ok & ~new_ok).sum())
    n = f + b
    p = 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(f, b) + 1)) / 2 ** n)
    return f, b, p


# %% Members: held-out + test log-probs for every model that has both
POOL = {}   # name -> (held-out (596, 5), test (n_test, 5)) log-probs


def add(name, Lh, Lt):
    POOL[name] = (lsm(Lh), lsm(Lt))
    print(f"   + {name:16s} held-out alone {np.mean(POOL[name][0].argmax(1) == y_all[va]):.4f}")


print("members:")
for name, (ph, pt) in MEMBERS.items():
    fh, ft = find(ph), find(pt)
    if not fh or not ft:
        print(f"   - {name:16s} not used: {'held-out' if not fh else 'test'} file not found ({ph if not fh else pt})")
        continue
    Lh, Lt = load_member(fh, HELD), load_member(ft, TEST)
    if Lh is not None and Lt is not None:
        add(name, Lh, Lt)
# the teammate's BASE tiled 31B: raw logits (held-out checkpoint + his test logits) if available, else the combined file
f_t31 = find("gemma4-31b-tiled__train__*.npz") if USE_BASE_31B else None
f_ck, f_tta5 = find("ckpt_31b_heldout.npz"), find("gemma4_31b_test_tiled_tta5_logits.npy")
if f_t31 and f_ck and f_tta5:
    ck_ids, _ = read_npz(f_t31)                     # the checkpoint rows follow this file's id order
    Lt_ck = load_ckpt_Lt(f_ck)
    assert len(Lt_ck) == len(ck_ids), "ckpt_31b_heldout.npz and the tiled .npz come from different runs"
    pos = {i: k for k, i in enumerate(ck_ids)}
    raw_t = np.load(f_tta5).astype(np.float64)
    assert raw_t.shape == (len(TEST), 5), raw_t.shape
    add("31b_tiled", Lt_ck[[pos[i] for i in HELD]], raw_t)
elif f_t31 and find("gemma4-31b-tiled__test__*.npz"):
    print("   (base 31B: raw logits not found, using the combined tiled file; its 0.05 text tie-break is inside)")
    add("31b_tiled", load_member(f_t31, HELD), load_member(find("gemma4-31b-tiled__test__*.npz"), TEST))
elif USE_BASE_31B:
    print("   - 31b_tiled        not used: base tiled 31B files not found")
add("text", txt_held, TXT_TEST)
for name, parts in AVERAGES.items():
    if all(p in POOL for p in parts):
        add(name, np.mean([POOL[p][0] for p in parts], 0), np.mean([POOL[p][1] for p in parts], 0))
    else:
        print(f"   - {name:16s} not built: missing {[p for p in parts if p not in POOL]}")
assert "31b_ft_tiled" in POOL or "31b_ft" in POOL, "no fine-tuned 31B found: attach the ft31_tiled_pipeline outputs"
if "31b_ft_tiled" not in POOL:   # fall back to the first look only
    print("   (no tiled fine-tuned 31B: recipes use the fine-tuned first look 31b_ft instead)")
    RECIPES = {k: ["31b_ft" if m == "31b_ft_tiled" else m for m in v] for k, v in RECIPES.items()}
y = y_all[va]


# %% Which recipe? 20-seed CV of the calibrated stacker on the 596 held-out questions (his check)
def stack_oof(names, seeds):
    X = np.stack([POOL[n][0] for n in names])
    return cv_scores(lambda a, b: fit_linear(a, b, names=names), X, y, seeds=seeds)


def write_csv(fname, S):
    sub = pd.DataFrame({"id": TEST, "answer": [LETTERS[k] for k in S.argmax(1)]}).set_index("id").loc[sample["id"]]
    sub = sub.reset_index()
    assert len(sub) == len(sample) and sub["answer"].isin(LETTERS).all()
    path = os.path.join(OUTPUT, fname)
    sub.to_csv(path, index=False)
    return sub, path


usable = {k: v for k, v in RECIPES.items() if all(m in POOL for m in v)}
for k, v in RECIPES.items():
    if k not in usable:
        print(f"recipe {k!r} skipped: missing {[m for m in v if m not in POOL]}")
assert usable, "no recipe has all its members: attach the files listed above"
base_name = next(iter(usable))
print(f"\nrecipes (calibrated stacker, 5-fold CV × {RECIPE_SEEDS} seeds; baseline = {base_name!r}):")
REC_OK = {}
for rname, mem in usable.items():
    S = stack_oof(mem, RECIPE_SEEDS)
    REC_OK[rname] = S.argmax(1) == y
    f, b, p = mcnemar(REC_OK[base_name], REC_OK[rname])
    print(f"   {rname:26s} {REC_OK[rname].mean():.4f} | log-loss {nll(S / RECIPE_SEEDS, y):.4f}"
          + ("" if rname == base_name else f" | vs baseline: fixed {f}, broken {b}, p={p:.2f}"))
    X = np.stack([POOL[m][0] for m in mem])
    pred = fit_linear(X, y, names=mem)
    write_csv("submission_recipe_" + re.sub(r"[^A-Za-z0-9.]+", "_", rname).strip("_") + ".csv",
              pred(np.stack([POOL[m][1] for m in mem])))
best = base_name
for rname in usable:
    f, b, _ = mcnemar(REC_OK[base_name], REC_OK[rname])
    gain = REC_OK[rname].mean() - REC_OK[base_name].mean()
    if gain >= MIN_GAIN and f > b and gain > REC_OK[best].mean() - REC_OK[base_name].mean():
        best = rname
if FORCE_RECIPE:
    assert FORCE_RECIPE in usable, f"FORCE_RECIPE {FORCE_RECIPE!r} is not usable: {list(usable)}"
    best = FORCE_RECIPE
print(f"recipe used below: {best!r}" + (" (FORCE_RECIPE)" if FORCE_RECIPE else
      " (the baseline unless another recipe won by MIN_GAIN with more fixed than broken)"))
NAMES = list(usable[best])
H = np.stack([POOL[n][0] for n in NAMES])   # (M, 596, 5)
T = np.stack([POOL[n][1] for n in NAMES])   # (M, n_test, 5)
M = len(NAMES)
print(f"{M} members: {NAMES}")


# %% Honest comparison of combining methods on the chosen recipe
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
    return write_csv(f"submission_{name}.csv", S)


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
REF = "31b_ft_tiled" if "31b_ft_tiled" in POOL else "31b_ft"
print(f"\nsafety check — each file's agreement with {REF} on held-out vs test (a misaligned or broken test file "
      "drops towards ~20%; only members of the chosen recipe can stop the submission):")
for name, (Lh, Lt) in POOL.items():
    if name == REF:
        continue
    a_h, a_t = np.mean(POOL[REF][0].argmax(1) == Lh.argmax(1)), np.mean(POOL[REF][1].argmax(1) == Lt.argmax(1))
    bad = abs(a_h - a_t) > 0.10
    print(f"   {name:16s} held-out {a_h:.1%} | test {a_t:.1%}" + ("   <-- PROBLEM" if bad else ""))
    if bad and name in NAMES:
        problems.append(name)
print(f"   answers changed vs {REF} alone: {np.mean(chosen != POOL[REF][1].argmax(1)):.1%} "
      f"(held-out: {np.mean(NESTED[pick].argmax(1) != POOL[REF][0].argmax(1)):.1%})")
for other in FINAL:
    if other != pick:
        print(f"   {pick} vs {other}: {int((chosen != FINAL[other].argmax(1)).sum())} test answers differ")
if PREVIOUS_SUBMISSION:
    fp = find(PREVIOUS_SUBMISSION)
    if fp:
        old = pd.read_csv(fp).set_index("id")["answer"].reindex(sub["id"])
        print(f"   vs {os.path.basename(fp)}: {int((old.values != sub['answer'].values).sum())} of {len(sub)} answers differ")
print("\nCHECK: OK — submit /kaggle/working/submission.csv" if not problems else
      f"\nCHECK: STOP — {problems} agree with {REF} very differently on test than on held-out: their test file is "
      "probably misaligned or broken. Do not submit; send this output.")
print(f"done in {(time.time() - T0) / 60:.1f} min")
