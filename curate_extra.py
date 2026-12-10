#!/usr/bin/env python3
"""Curate the external VQA questions and package them as a Kaggle dataset (CPU, a few minutes).

Pipeline:
  1. Start from OUR leak-checked file: img_work/extra_clean.jsonl from image_lookalike_jepa.py --steps leak.
     That check is stricter than NB1's image-only filter: besides near-duplicate photos (SigLIP >= 0.92 or
     dHash <= 6) it also drops same-scene photos and near-copies of competition questions.
     (You can pass the raw external_vqa_5way_mcq.jsonl instead, but then there is NO leak check: not advised.)
  2. NB1's distractor clean-up, the same logic and seed as the teammate's notebook (cell "4. Clean & Rebalance"):
       - drop yes/no questions and answers longer than 80 characters;
       - drop wrong options written in a different script than the answer (English next to Bangla gives it away);
       - for colour / count / time questions keep only wrong options that are real answers of that type;
       - refill missing wrong options from same-type answers; drop the question if 4 cannot be found;
       - shuffle the 5 options (fixes the "answer is usually E" bias);
       - write competition-style fields: question_bn, options_bn, answer (letter), answer_text.
  3. Package: <out_dir>/curated_external_vqa.jsonl + <out_dir>/images/ (only the photos used) + README.md +
     dataset-metadata.json, ready for:  kaggle datasets create -p <out_dir> --dir-mode zip

  python curate_extra.py --in_jsonl img_work/extra_clean.jsonl \
      --image_dir "onneshon_offline_bundle/external_vqa/images" --out_dir onneshon-curated-extra \
      --kaggle_user YOUR_KAGGLE_USERNAME
"""
import argparse
import json
import os
import random
import re
import shutil
import unicodedata
from collections import Counter

LETTERS = ["A", "B", "C", "D", "E"]
SEED = 42


def norm_text(s):
    s = unicodedata.normalize("NFC", str(s)).replace("​", "").replace("\xa0", " ")
    return re.sub(r"\s+", " ", s).strip()


def q_bucket(q):  # NB1's question types, unchanged
    q = norm_text(q)
    if re.search(r"কয়টি|কতটি|কতজন|কয়জন|কয়টা|সংখ্যা", q): return "count"
    if re.search(r"রং|রঙ", q): return "color"
    if re.search(r"সময়|বেলা|দিন|রাত", q): return "time"
    if re.search(r"জেলা|কোথায়|অবস্থিত|স্থান|শহর|নদী|পাহাড়", q): return "place"
    if re.search(r"ফুল|ফল|মাছ|পাখি|গাছ|সবজি|প্রাণী", q): return "species"
    if re.search(r"কে\?|কারা\?|ব্যক্তি|শিল্পী|নেতা|খেলোয়াড়", q): return "person"
    if re.search(r"উৎসব|পূজা|ঈদ|অনুষ্ঠান|সংস্কৃতি", q): return "culture"
    if re.search(r"কি\s+আছে|কী\s+আছে|রয়েছে\s+কি", q): return "yesno"
    return "general"


def has_ascii_en(s):
    return bool(re.search(r"[A-Za-z]{3,}", s))


def field(r, *names):
    for n in names:
        if r.get(n) not in (None, ""):
            return r[n]
    return None


def answer_of(r, opts):
    """answer_text if present; else the option the answer letter/index points to."""
    a = field(r, "answer_text")
    if a:
        return norm_text(a)
    a = field(r, "answer", "answer_letter", "label")
    if isinstance(a, str) and a.strip().upper() in LETTERS and len(opts) == 5:
        return opts[LETTERS.index(a.strip().upper())]
    if isinstance(a, int) and 0 <= a < len(opts):
        return opts[a]
    return norm_text(a) if a else ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_jsonl", required=True, help="our leak-checked extra_clean.jsonl")
    ap.add_argument("--image_dir", required=True, help="folder with the external photos (external_vqa/images)")
    ap.add_argument("--out_dir", default="onneshon-curated-extra")
    ap.add_argument("--kaggle_user", default="", help="your Kaggle username, for dataset-metadata.json")
    ap.add_argument("--slug", default="onneshon-curated-extra")
    ap.add_argument("--title", default="Onneshon curated external VQA (leak-checked)")
    ap.add_argument("--no_images", action="store_true", help="write only the jsonl (images already on Kaggle)")
    ap.add_argument("--all_images", action="store_true",
                    help="copy EVERY photo in --image_dir, not only those the curated questions use "
                         "(includes photos the leak check flagged: they then sit in the dataset unused)")
    args = ap.parse_args()

    raw = [json.loads(l) for l in open(args.in_jsonl, encoding="utf-8") if l.strip()]
    if os.path.basename(args.in_jsonl) == "external_vqa_5way_mcq.jsonl":
        print("WARNING: this looks like the RAW external file: no leak check was applied. Run image_lookalike_jepa.py "
              "--steps leak first and pass its extra_clean.jsonl.")
    drop = Counter()
    rows = []
    for r in raw:
        img = field(r, "image_file", "image", "image_path")
        if not img or not os.path.isfile(os.path.join(args.image_dir, img)):
            drop["image missing"] += 1
            continue
        opts = field(r, "options_bn", "options", "choices")
        if isinstance(opts, dict):
            opts = [opts[k] for k in sorted(opts)]
        opts = [norm_text(o) for o in (opts or [])]
        rows.append(dict(src=r, img=img, q=norm_text(field(r, "question_bn", "question") or ""), opts=opts,
                         ans=answer_of(r, opts), letter=str(field(r, "answer") or "").strip().upper()))
    before_letters = Counter(x["letter"] for x in rows if x["letter"] in LETTERS)

    # NB1 step 4: same-type answer pools, then distractor clean-up and rebalancing
    bucket_answers = {}
    for x in rows:
        if x["ans"] and len(x["ans"]) <= 80:
            bucket_answers.setdefault(q_bucket(x["q"]), set()).add(x["ans"])
    bucket_answers = {k: sorted(v) for k, v in bucket_answers.items()}
    rng = random.Random(SEED)
    out, refilled = [], 0
    for x in rows:
        q, ans = x["q"], x["ans"]
        if not ans or len(ans) > 80:
            drop["no answer / answer > 80 chars"] += 1
            continue
        b = q_bucket(q)
        if b == "yesno":
            drop["yes/no question"] += 1
            continue
        ans_is_en = has_ascii_en(ans)
        valid = []
        for o in x["opts"]:
            if not o or o.lower() == ans.lower():
                continue
            if has_ascii_en(o) != ans_is_en:
                continue
            if b in ("color", "count", "time") and o not in bucket_answers.get(b, []):
                continue
            if o not in valid:
                valid.append(o)
        pool = bucket_answers.get(b, [])
        if len(valid) < 4 and len(pool) >= 10:
            refilled += 1
            for c in rng.sample(pool, min(len(pool), 25)):
                if c.lower() != ans.lower() and c not in valid and has_ascii_en(c) == ans_is_en:
                    valid.append(c)
                    if len(valid) == 4:
                        break
        if len(valid) < 4:
            drop["fewer than 4 usable wrong options"] += 1
            continue
        opts5 = [ans] + valid[:4]
        rng.shuffle(opts5)
        out.append({"id": f"ext_{len(out):05d}", "source": x["src"].get("source", "external"), "image_file": x["img"],
                    "question_bn": q, "options_bn": opts5, "answer": LETTERS[opts5.index(ans)], "answer_text": ans,
                    "q_type": b})

    # package
    os.makedirs(args.out_dir, exist_ok=True)
    jl = os.path.join(args.out_dir, "curated_external_vqa.jsonl")
    with open(jl, "w", encoding="utf-8") as fh:
        for r in out:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    n_img = 0
    if not args.no_images:
        dst = os.path.join(args.out_dir, "images")
        os.makedirs(dst, exist_ok=True)
        files = (sorted(os.path.relpath(os.path.join(d, f), args.image_dir) for d, _, fs in os.walk(args.image_dir)
                        for f in fs) if args.all_images else sorted({r["image_file"] for r in out}))
        for f in files:
            t = os.path.join(dst, f)
            os.makedirs(os.path.dirname(t), exist_ok=True)
            if not os.path.exists(t):
                shutil.copy2(os.path.join(args.image_dir, f), t)
            n_img += 1
    letters = Counter(r["answer"] for r in out)
    types = Counter(r["q_type"] for r in out)
    sources = Counter(r["source"] for r in out)
    stats = dict(input_rows=len(raw), kept=len(out), dropped=dict(drop), refilled_wrong_options=refilled,
                 letters_before=dict(sorted(before_letters.items())), letters_after=dict(sorted(letters.items())),
                 question_types=dict(types.most_common()), sources=dict(sources.most_common()), images=n_img)
    json.dump(stats, open(os.path.join(args.out_dir, "curation_stats.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    readme = f"""# {args.title}

Extra 5-option Bangla VQA questions for fine-tuning (Qwen3.5-9B, Gemma-4 31B) in the RUET datathon pipeline.

**How it was made**
1. Leak check (`image_lookalike_jepa.py --steps leak`): every external question whose photo or question is too close
   to a competition train/test question was removed: SigLIP image cosine >= 0.92, dHash <= 6 bits, question cosine
   >= 0.90 with >= 3 shared options, same scene (image >= 0.80 and question >= 0.85), or an identical question.
2. Distractor clean-up (from the team's NB1, seed 42): yes/no questions and answers over 80 characters dropped;
   wrong options in a different script than the answer removed; colour/count/time wrong options must be real answers
   of that type; missing wrong options refilled from same-type answers; options shuffled so the correct letter is
   balanced.

**Files**
- `curated_external_vqa.jsonl`: {len(out):,} questions. Fields: `id`, `source`, `image_file` (in `images/`),
  `question_bn`, `options_bn` (5), `answer` (letter), `answer_text`, `q_type`.
- `images/`: {n_img:,} photos ({"every photo of the source folder, including some no question uses" if args.all_images else "the photos these questions use"}).
- `curation_stats.json`: counts of what was kept and dropped.

**Stats**: input {len(raw):,} → kept {len(out):,}. Correct letter before {dict(sorted(before_letters.items()))},
after {dict(sorted(letters.items()))}. Question types: {dict(types.most_common())}.

**Use**: `--extra_jsonl curated_external_vqa.jsonl --extra_image_root <dataset>/images` (Qwen scripts) or
`EXTRA_JSONL = ["curated_external_vqa.jsonl"]` (31B notebook; images are found automatically).
Refilled wrong options are drawn from other questions' answers of the same type, so a few may also be correct
(e.g. synonyms); treat them as slightly noisy labels. Never evaluate on this set.
"""
    open(os.path.join(args.out_dir, "README.md"), "w", encoding="utf-8").write(readme)
    meta = {"title": args.title, "id": f"{args.kaggle_user or 'YOUR_KAGGLE_USERNAME'}/{args.slug}",
            "licenses": [{"name": "other"}],
            "description": "Leak-checked, distractor-cleaned external Bangla VQA questions. See README.md."}
    json.dump(meta, open(os.path.join(args.out_dir, "dataset-metadata.json"), "w", encoding="utf-8"), indent=1)

    print(f"[curate] {len(raw):,} in -> {len(out):,} kept | dropped {dict(drop)} | wrong options refilled for "
          f"{refilled:,}")
    print(f"[curate] correct letter before {dict(sorted(before_letters.items()))} -> after {dict(sorted(letters.items()))}")
    print(f"[curate] question types {dict(types.most_common())}")
    print(f"[curate] wrote {jl}, {n_img:,} images, README.md, curation_stats.json, dataset-metadata.json in {args.out_dir}")
    if not args.kaggle_user:
        print("[curate] set your Kaggle username in dataset-metadata.json (or rerun with --kaggle_user) before uploading")


if __name__ == "__main__":
    main()
