"""Stack any members (held-out file + test file each) and write a submission.

Each member is "HELD::TEST":
  HELD  held-out (fold 0) predictions: a team .npz (…__train__…) or eval_scores.jsonl from the fine-tune notebook
  TEST  test predictions: a team .npz (…__test__…) or a probs CSV (id,A,B,C,D,E[,source]) such as
        test_probs_gemma31b.csv from gemma31b_cascade_submit
The stacker (one weight per member + 4 letter biases) is checked with 5-fold CV on the 596 held-out questions,
then fitted on all 596 and applied to the test set.

  python stack_submit.py --data_dir ruet-cse-fest-2-k-27-datathon \
      --member "patu_0.86/new_preds_31b/gemma4-31b-tiled__train__bnsys__id__s0of1.npz::patu_0.86/new_preds_31b/gemma4-31b-tiled__test__bnsys__id__s0of1.npz" \
      --member "ft31/gemma4-31b-ft-full560__train__bnsys__id__s0of1.npz::ft31_test/test_probs_gemma31b.csv" \
      --out submission_tiled_ft.csv
"""
import argparse
import json
import os

import numpy as np

LETTERS = "ABCDE"


def norm(L):
    L = np.asarray(L, np.float64)
    return L - np.logaddexp.reduce(L, axis=1, keepdims=True)


def load(path, ids):
    """(N,5) normalised log-probs in the order of ids; averages option orders if a file holds several."""
    pos, arr = {}, None
    if path.endswith(".npz"):
        import qwen9b_dora_3080 as Q
        z = Q.read_pred_file(path)
        P = np.asarray(z["probs"], np.float64)
        if P.ndim == 2:
            P = P[:, None]
        arr = np.log(np.clip(P, 1e-9, 1)).mean(1)
        pos = {str(i): k for k, i in enumerate(z["ids"])}
    elif path.endswith(".jsonl"):
        rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
        arr = np.array([r["L"] for r in rows], np.float64)
        pos = {r["id"]: k for k, r in enumerate(rows)}
    elif path.endswith(".csv"):
        import pandas as pd
        d = pd.read_csv(path)
        arr = np.log(np.clip(d[list(LETTERS)].to_numpy(np.float64), 1e-9, 1))
        pos = {str(i): k for k, i in enumerate(d["id"])}
    else:
        raise SystemExit(f"unknown file type: {path}")
    miss = [i for i in ids if i not in pos]
    if miss:
        raise SystemExit(f"{path}: {len(miss)} of {len(ids)} questions missing (e.g. {miss[:3]})")
    return norm(arr[[pos[i] for i in ids]])


def main():
    import pandas as pd
    import rag_rerank_check as RC
    from sklearn.model_selection import StratifiedKFold

    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--member", action="append", required=True, help="HELD::TEST (repeat for each member)")
    ap.add_argument("--out", default="submission_stack.csv")
    ap.add_argument("--compare_csv", default="", help="an earlier submission, to count how many answers change")
    a = ap.parse_args()

    train = [json.loads(l) for l in open(os.path.join(a.data_dir, "train.jsonl"), encoding="utf-8")]
    test = [json.loads(l) for l in open(os.path.join(a.data_dir, "test.jsonl"), encoding="utf-8")]
    y_all = np.array([LETTERS.index(r["answer"]) for r in train])
    va = next(iter(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(len(y_all)), y_all)))[1]
    hid, y = [train[i]["id"] for i in va], y_all[va]
    tid = [r["id"] for r in test]

    pairs = [m.split("::") for m in a.member]
    if any(len(p) != 2 for p in pairs):
        raise SystemExit("each --member must be HELD::TEST")
    H = np.stack([load(h, hid) for h, _ in pairs])
    T = np.stack([load(t, tid) for _, t in pairs])
    for (h, _), L in zip(pairs, H):
        print(f"[held-out] {os.path.basename(h)[:60]:60s} alone {np.mean(L.argmax(1) == y):.4f}")

    tot = np.zeros((len(y), 5))  # CV estimate, averaged over 10 fold seeds
    for s in range(10):
        for tr, v in StratifiedKFold(5, shuffle=True, random_state=s).split(np.zeros(len(y)), y):
            pred, _, _ = RC.fit_stack(H[:, tr], None, y[tr], 0.0)
            tot[v] += norm(pred(H[:, v], None))
    print(f"[held-out] stack of {len(pairs)} members, 5-fold CV: {np.mean(tot.argmax(1) == y):.4f}")

    pred, _, w = RC.fit_stack(H, None, y, 0.0)
    ans = [LETTERS[k] for k in pred(T, None).argmax(1)]
    print(f"[fit] member weights {w[:len(pairs)]}")
    sub = pd.DataFrame({"id": tid, "answer": ans})
    sub.to_csv(a.out, index=False)
    print(f"[saved] {a.out} | letters {sub['answer'].value_counts().sort_index().to_dict()}")
    if a.compare_csv:
        old = pd.read_csv(a.compare_csv).set_index("id")["answer"]
        print(f"[compare] {int((sub.set_index('id')['answer'] != old.reindex(tid)).sum())} of {len(tid)} answers "
              f"differ from {a.compare_csv}")


if __name__ == "__main__":
    main()
