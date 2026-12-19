# RUET Datathon 2027 (Preliminary) — Bangla VQA (A–E)

| File | What it is |
|---|---|
| `jev_prep_upload.ipynb` | One-time, Internet ON: downloads AutoTrust-Labs/JEV-27B-VL from ModelScope and uploads it as a private Kaggle Model. |
| `jev27b_bangla_vqa.ipynb` | Main submission notebook (offline): NLLB Bangla→English translation, JEV-27B-VL in 4-bit with the JEV System 1 adapter + decision head, prompt-language/calibration choice on held-out train rows, optional extra LoRA, option-rotation TTA, shards, ensembling. |
| `gemma4_export_cell.ipynb` | Cell to paste at the end of the Gemma-4-26B-A4B notebook: exports its test probs and scores the same 300 validation rows, for ensembling. |
| `gemma31b_cascade_submit.ipynb` | **Submission notebook.** Gemma 4 31B (4-bit): every test question at the best image budget that fits the time limit (560 → 280 → 140 tokens), then full image + 4 zoomed tiles on the least-confident questions until `TIME_BUDGET_H` is used. Resumable; writes `submission.csv` as it goes. Scout evidence (V1's 100 val questions): V1 0.86, tiles 0.92, 30% lowest-confidence tiles cascade 0.92. |
| `test2h_cascade_qwen.ipynb` | **2-hour test** on 300 held-out training questions (V1's 100 + 200 fresh): 31B at 560, 31B with tiles (least-confident first), 31B at 280, Qwen3.5-9B zero-shot, image retrieval (SigLIP2) from the other training questions. Reports accuracy per variant, the cascade curve, ensemble weights chosen by 5-fold cross-validation, and what fits in Stage 1 / Stage 2. |
| `gemma31b_dora_train.ipynb` | Fine-tunes the 31B (4-bit) with **DoRA** (`ADAPTER="lora"` for plain QLoRA) on the training questions minus the 300 held-out ones; letter-only loss, shuffled options, time-budgeted, resumable; then compares fine-tuned vs base on the held-out 300. |
| `validation_experiments.ipynb` | Experimental validation for the Gemma 4 31B (4-bit) setup on 2×T4, offline: exact V1 baseline reproduction, 100/300/600-row splits + untouched holdout, prompt / few-shot / option-order TTA / resolution / crop / scoring-mode ablations, calibration, nested-CV Optuna, monotone LightGBM/XGBoost meta-models, paired significance tests, `final_config.json`. Results are cached in `/kaggle/working/exp_cache` so runs resume across sessions. |
| `bangla_vqa_lora.ipynb` | Qwen3.5 (default 9B) with optional LoRA fine-tuning; `SPLIT="eval300"` holds out the same 300 questions and writes `eval_scores_qwen.jsonl` for the 2-hour test; test probabilities go into the 31B submission via `ENSEMBLE`. |
| `qwen9b_dora_3080.py` | Local script (one RTX 3080, Linux/WSL2) that fine-tunes Qwen3.5-9B (4-bit) with **DoRA**, bf16, label smoothing, optional distillation from the 26B and optional extra questions. `--mode holdout` uses the same 5-fold split as the teammate's LoRA (fold 0 = 596 questions, his best 0.7315) and checks every epoch with 2 option orders; `--mode full` trains on all of train and scores test. Writes `.npz` files in the same format as `vqa_finetune.py`, so the existing stacker reads them. |
| `image_lookalike_jepa.py` / `.ipynb` | Image tools on SigLIP 2 + bge-m3 embeddings (cached, so re-runs take minutes): **stricter leakage check** of the extra questions against train and test (image similarity, dHash, question similarity + shared options; writes `extra_clean.jsonl`, a report, an HTML review page, and how many dropped questions the current Qwen run trained on), **look-alike photo search** (option scorer + Bangla prompt hints from the most similar labelled photos), **answer predictor** (VL-JEPA idea: predicts the answer's bge-m3 embedding from image + question; `--pred_size small|base|large`) and SigLIP zero-shot option scoring. All scorers write team-format `.npz` runs for fold 0 and test. |
| `qwen9b_rag_3080.py` | Text RAG for the Qwen DoRA fine-tune. `retrieve`: searches the bundle's `text_rag` index (bge-m3) with the question + all options and the question + each option, keeps the best passages (one per article, Banglapedia left out for copyright), trims them to ~320 Qwen tokens, writes `rag_ctx.jsonl`. `train`: runs `qwen9b_dora_3080.py` unchanged (same flags, resume, outputs) with that context in front of every prompt, in training and scoring; defaults `--epochs 2`, key `qwen3.5-9b-dora-rag`. |
| `rag_rerank_check.py` | RAG check without retraining. `retrieve`: bge-m3 search (6 queries per question), ~24 candidate passages reranked by bge-reranker-v2-m3, best 2 kept, reranker scores logged in `rag_ctx_rr.jsonl`. Then score the held-out fold with the existing held-out adapter with and without that context (`qwen9b_rag_3080.py train --mode score`). `stack`: 5-fold CV stacker on the 596 held-out questions comparing base / +context / reranker-gated context, with McNemar fixed/broken counts and accuracy by reranker-score quartile. |
| `vicrop_qwen_check.py` | ViCrop test (training-free zoom) on the Qwen DoRA, held-out fold. `run`: reads the attention from Qwen's 8 normal attention layers for the question and for a generic prompt, picks the window with the most extra attention, scores [whole image + zoomed crop from the original photo]; control = same-size centre crop. Crash-safe (resumes). `compare`: 5-fold CV stack with the 31B, base vs +ViCrop vs +centre crop, McNemar counts. |
| `stage2_routing_sim.py` | Stage-2 plan chooser (CPU, seconds). From the held-out 31B first-look/tiled scores (`ckpt_31b_heldout.npz`) and a Qwen held-out run, simulates every plan (Qwen answers first, 31B on the X% Qwen is least sure of, tiles on Y%; or 31B on everything) and prints held-out accuracy vs hours for 10,000 questions, marking which fit in 12 h. All plans saved to `stage2_routing_sim.csv`. |
| `stage2_plan_submission.py` | Leaderboard submission that follows the Stage-2 plan, built offline from existing scores: Qwen answers every test question, the 31B first look (`gemma4_31b_test_base_logits.npy`) is used for the `--to31` share Qwen is least sure of, combined by a Qwen + 31B stack fitted on the 596 held-out questions. |
| `curate_extra.py` | Curates the external VQA questions: starts from our leak-checked `extra_clean.jsonl`, applies NB1's distractor clean-up (same logic and seed: drops yes/no and long answers, removes wrong options in the other script, type-matched colour/count/time options, refills, reshuffles to balance letters) and packages `curated_external_vqa.jsonl` + used `images/` + README + `dataset-metadata.json` for `kaggle datasets create`. |
| `exp3080.py` | 3080 experiments on the 596 held-out questions. `analyze` (CPU): ceiling / disagreement check, 31B+Qwen stack reference, learned Stage-2 router vs Qwen-margin routing, 31B letter-habit removal, comparison of extra Qwen runs. `qwen` (GPU): Qwen held-out runs at higher resolution and with 5 option orders (`--eval_perms rot5`, new in `qwen9b_dora_3080.py`). |
| `*.py` | Same notebooks as plain scripts (`# %%` cells). `python3 py2nb.py file.py` rebuilds the `.ipynb`. |

## Running the main notebook on Kaggle
1. Attach: competition data, your `jev-27b-vl` Kaggle Model, and an NLLB-200 model (e.g. `facebook/nllb-200-distilled-1.3B`) if translating.
2. Accelerator: GPU T4 ×2. Run All.
3. Outputs: `submission.csv`, `probs_<tag>.csv`, `translations_en.json` (attach it later to skip translation).

## External models / data (to cite)
- JEV-27B-VL — https://www.modelscope.ai/models/AutoTrust-Labs/JEV-27B-VL (Apache-2.0; Qwen3.8-27B weights + JEV adapter)
- NLLB-200 — https://huggingface.co/facebook/nllb-200-distilled-1.3B (CC-BY-NC-4.0)
- Qwen3.5-4B / Qwen3.5-9B — https://huggingface.co/Qwen/Qwen3.5-9B (Apache-2.0)
- SigLIP2 (image retrieval test) — https://huggingface.co/google/siglip2-base-patch16-224 (Apache-2.0)

### Validation notebook: how to run
**Quick start (default, one session, ~3 h):** `PRESET = "scout3h"` tests 12 ideas on V1's 100 validation questions and writes `scout_summary.csv` (one verdict per idea). Re-test the PROMISING ones with `PRESET = "full"`, which uses the multi-session design below.

1. Attach the competition data and the Gemma 4 31B model (unsloth bnb-4bit) as Kaggle inputs; Internet OFF; GPU T4×2.
2. If the image lacks transformers ≥ 5.17 / bitsandbytes / optuna, attach a dataset of wheels and set `WHEELS_DIR`.
3. Session 1: defaults. Save Version. Session 2: attach Session 1's output, turn on `RUN_FEWSHOT`, `RUN_IMAGE_TTA`, `RUN_OPTION_TEXT`. Final session: `RUN_HOLDOUT_CONFIRM = True`.
4. Read `results_table.csv` (paired deltas vs the V1 baseline) and `final_config.json`.

Model cited: Gemma 4 31B instruction-tuned (Google, Gemma license), 4-bit quantised by Unsloth (`unsloth/gemma-4-31B-it-unsloth-bnb-4bit`).

## Improvement pipeline (fine-tuning, ensemble, retrieval)
All steps use the same 300 held-out training questions, so their numbers are comparable. No test labels are used anywhere.

| Step | Notebook | GPU time | Decides |
|---|---|---|---|
| 1 | `test2h_cascade_qwen` (defaults, Internet ON) | 2 h | is Qwen3.5-9B worth adding, does image retrieval help, real speeds for the runtime plan |
| 2 | `gemma31b_dora_train` (defaults: DoRA, attention layers, r=16, 280 image tokens) | ~10–11.5 h | does the fine-tuned 31B beat the base on the 300 held-out questions (FRESH column, p < 0.1) |
| 3 (if 2 won) | `test2h_cascade_qwen` with `GEMMA_ADAPTER_DIR` and step 1's output attached | 1–2 h | Qwen weight and cascade curve for the fine-tuned model |
| 4 (if Qwen helps) | `bangla_vqa_lora` with `DO_TRAIN=False` (or a LoRA), `TTA_SHIFTS=1` | ~1–2 h | Qwen test probabilities `probs_*.csv` |
| 5 | `gemma31b_cascade_submit` with `ADAPTER_DIR` / `ENSEMBLE` set from steps 2–4, `MODEL_SOURCE="kaggle"`, Internet OFF | 11 h | the submission |

Findings before any GPU run (CPU, real training data): question-text retrieval does not work — 275 training questions have an exact
text duplicate, but the duplicate's answer is among the options only 17% of the time and right only 49% of those times (different
images). No two training images are near-duplicates. The 31B's remaining mistakes are Bangladesh-specific recognition, which is
what fine-tuning targets.
| `stack_submit.py` | Stack any held-out/test member pairs (npz, eval_scores.jsonl or probs CSV) and write a submission |
| `final_stack_submit.ipynb` | Final CPU submission. Baseline = the 0.8804 recipe (fine-tuned 31B with tiles + the average of the two Qwen fine-tunes ft-e3/ftx-e3); compares recipes with the 5-order Qwen, text model and base 31B (5-fold CV × 20 seeds, switches only on ≥ 0.5 points and more fixed than broken), writes every recipe as a CSV; then linear vs Optuna vs monotone LightGBM stacker with nested CV |
| `peft_from_state.py` | Turns a raw PEFT state dict (`ckpt_holdout_fold0/adapter.pt`) into an adapter folder, so `qwen9b_dora_3080.py --mode score --adapter` can rescore it (e.g. with 5 option orders). Checks layer names/shapes against the full-run adapter |
| `ft31_tiled_pipeline.ipynb` | Fine-tuned 31B with the teammate's full pipeline (first look + tiles x 5 orders on hardest 30%); held-out report + Stage-2 routing table |
| `onneshon_0880_ftx5order.ipynb` | The 0.880445 submission notebook with one change: the curated Qwen (ftx-e3) rescored with 5 option orders on the 3080 (same held-out/full adapters). Held-out 0.8624 → 0.8674 (fixed 5, broken 2); 48 test answers differ from 0.880445 |
| `tile_fraction_submit.ipynb` | CPU. From the `ft31_tiled_pipeline` checkpoints, rebuilds the fine-tuned 31B at any share of tiled questions (30%…100%), scores the 0.880445 recipe on held-out for each, picks the share (30% unless a larger one wins clearly and is tiled on test), writes the 31B files + submission.csv (30% reproduces 0.880445 byte for byte) |
| `route_budget_sim.ipynb` | CPU. For the final run (~5,000 questions, 12 h, 2×T4): Qwen first on every question, then which Qwen-unsure share gets the fine-tuned 31B tiled pass / first look; every split of the time budget scored on held-out with the recipe's stacker (5-fold CV), best ones written as test submissions to check on the public leaderboard |
| `two31b_budget_sim.ipynb` | CPU. The 0.878 stack (ft31 + ft2 + Qwens) inside 12 h for ~5,000 questions: Qwens on every question, BOTH fine-tuned 31Bs (one base, two adapters) on the Qwen-unsure share X, one adapter's tiled pass on share Y; every (X, Y) that fits scored on held-out with the recipe's stacker, best ones written as test submissions |
| `build_curated_external_dataset.ipynb` | Builds `curated_external_vqa.jsonl` (onneshon-curated-extra) from public sources: BangladeshiVQA + BanglaVerse to 5-option questions (dHash filter, BGE-M3 wrong options), leakage check (SigLIP 2 grid 8 + BGE-M3, default thresholds) and curation, all code inside the notebook (no .py needed) |
| `qwen72b_layer_probe.ipynb` | Final round, teacher probe: Qwen2.5-VL-72B-Instruct-AWQ zero-shot on 2 × T4 by running it one layer at a time (weights streamed from the Hub, 4-bit unpacked to fp16 per layer). Scores held-out (or train/test) with 2 option orders, writes a team-format run file, compares with our held-out files (accuracy, mistakes it fixes, 5-fold CV blend gain) and prints a use/skip verdict |
| `gemma31b_ft5_train.ipynb` | Final round, 31B fine-tune v3: 5 epochs of LoRA r32 on every linear layer (attention + MLP) with 8-bit AdamW; answer position rotated each epoch (Latin square), zoom views as extra examples (full + close-up, full + 4 corner tiles = the inference tiled prompt), hard-question replay, curated extra questions, exact model soup of the last 3 epochs (LoRAs stacked side by side). Resumable across sessions and accounts; can continue from any epoch (`INIT_FROM`), optionally with our ensemble's test answers as soft targets (`TEACHER`) for a with/without-teacher comparison on the held-out questions |
| `kaggle/run_ft5.sh` | Runs the 31B fine-tune on Kaggle (GPU T4 ×2, Internet on) from a terminal with the Kaggle CLI: `start`, `next` (continue from the previous session's output, also from a teammate's account), `status`, `logs`, `output` |
