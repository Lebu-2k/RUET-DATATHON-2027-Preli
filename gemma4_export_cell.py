# %% [markdown]
# # Paste this as the LAST cell of the Gemma-4-26B-A4B notebook (after the test cell has finished)
#
# It writes two files that the JEV notebook's merge cell understands:
# * `probs_gemma4.csv`      test probabilities keyed by id (from gemma4_26b_a4b_test_probs.npy)
# * `val_probs_gemma4.csv`  Gemma scored on the SAME 300 validation rows the JEV notebook uses
#                           (train.jsonl shuffled with random.Random(42), first 300) — ~25 min at 4.5 s/row
# Attach this notebook's output to the JEV notebook; its last cell then picks calibration + blend weights.
# Uses this notebook's own CONFIG, test_data, train_data, load_image, parse_options, predict_tta.

# %%
import csv
import random

import numpy as np

GEMMA_TAG = "gemma4"
VAL_LIMIT = 300            # must match the JEV notebook
SEED = 42                  # must match the JEV notebook
RUN_GEMMA_VAL = True

probs_arr = np.load("/kaggle/working/gemma4_26b_a4b_test_probs.npy")
assert probs_arr.shape == (len(test_data), 5) and (probs_arr.sum(1) > 0).all(), "test probs incomplete"
with open(f"/kaggle/working/probs_{GEMMA_TAG}.csv", "w", newline="", encoding="utf-8") as handle:
    writer = csv.writer(handle)
    writer.writerow(["id", *LETTERS])
    for row, p in zip(test_data, probs_arr):
        writer.writerow([row["id"], *(f"{x:.6f}" for x in p / p.sum())])
print(f"Wrote probs_{GEMMA_TAG}.csv")

if RUN_GEMMA_VAL:
    shuffled = train_data[:]
    random.Random(SEED).shuffle(shuffled)     # identical to the JEV notebook's split
    val_rows = shuffled[:VAL_LIMIT]
    out = []
    for step, row in enumerate(tqdm(val_rows, desc="Gemma val (JEV split)")):
        p = predict_tta(load_image(row["image"]), row["question_bn"], parse_options(row["options_bn"]),
                        demo=None, n_shifts=CONFIG["tta_shifts"])
        out.append(p)
        if (step + 1) % 50 == 0:
            gc.collect()
            torch.cuda.empty_cache()
    out = np.array(out)
    gold = np.array([LETTERS.index(r["answer"]) for r in val_rows])
    print(f"Gemma val acc on the JEV split: {(out.argmax(1) == gold).mean():.4f}")
    lp = np.log(np.clip(out, 1e-9, 1))
    lp = lp - lp.mean(0)
    print(f"  with letter-bias calibration: {(lp.argmax(1) == gold).mean():.4f}")
    with open(f"/kaggle/working/val_probs_{GEMMA_TAG}.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", *LETTERS, "answer"])
        for row, p in zip(val_rows, out):
            writer.writerow([row["id"], *(f"{x:.6f}" for x in p / p.sum()), row["answer"]])
    print(f"Wrote val_probs_{GEMMA_TAG}.csv")
