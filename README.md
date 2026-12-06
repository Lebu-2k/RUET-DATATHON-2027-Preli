# RUET Datathon 2027 (Preliminary) — Bangla VQA (A–E)

| File | What it is |
|---|---|
| `jev_prep_upload.ipynb` | One-time, Internet ON: downloads AutoTrust-Labs/JEV-27B-VL from ModelScope and uploads it as a private Kaggle Model. |
| `jev27b_bangla_vqa.ipynb` | Main submission notebook (offline): NLLB Bangla→English translation, JEV-27B-VL in 4-bit with the JEV System 1 adapter + decision head, prompt-language/calibration choice on held-out train rows, optional extra LoRA, option-rotation TTA, shards, ensembling. |
| `gemma4_export_cell.ipynb` | Cell to paste at the end of the Gemma-4-26B-A4B notebook: exports its test probs and scores the same 300 validation rows, for ensembling. |
| `gemma31b_cascade_submit.ipynb` | **Submission notebook.** Gemma 4 31B (4-bit): every test question at the best image budget that fits the time limit (560 → 280 → 140 tokens), then full image + 4 zoomed tiles on the least-confident questions until `TIME_BUDGET_H` is used. Resumable; writes `submission.csv` as it goes. Scout evidence (V1's 100 val questions): V1 0.86, tiles 0.92, 30% lowest-confidence tiles cascade 0.92. |
| `validation_experiments.ipynb` | Experimental validation for the Gemma 4 31B (4-bit) setup on 2×T4, offline: exact V1 baseline reproduction, 100/300/600-row splits + untouched holdout, prompt / few-shot / option-order TTA / resolution / crop / scoring-mode ablations, calibration, nested-CV Optuna, monotone LightGBM/XGBoost meta-models, paired significance tests, `final_config.json`. Results are cached in `/kaggle/working/exp_cache` so runs resume across sessions. |
| `bangla_vqa_lora.ipynb` | Smaller alternative: Qwen3.5-4B with LoRA fine-tuning. |
| `*.py` | Same notebooks as plain scripts (`# %%` cells). `python3 py2nb.py file.py` rebuilds the `.ipynb`. |

## Running the main notebook on Kaggle
1. Attach: competition data, your `jev-27b-vl` Kaggle Model, and an NLLB-200 model (e.g. `facebook/nllb-200-distilled-1.3B`) if translating.
2. Accelerator: GPU T4 ×2. Run All.
3. Outputs: `submission.csv`, `probs_<tag>.csv`, `translations_en.json` (attach it later to skip translation).

## External models / data (to cite)
- JEV-27B-VL — https://www.modelscope.ai/models/AutoTrust-Labs/JEV-27B-VL (Apache-2.0; Qwen3.8-27B weights + JEV adapter)
- NLLB-200 — https://huggingface.co/facebook/nllb-200-distilled-1.3B (CC-BY-NC-4.0)
- Qwen3.5-4B — https://huggingface.co/Qwen/Qwen3.5-4B (Apache-2.0)

### Validation notebook: how to run
**Quick start (default, one session, ~3 h):** `PRESET = "scout3h"` tests 12 ideas on V1's 100 validation questions and writes `scout_summary.csv` (one verdict per idea). Re-test the PROMISING ones with `PRESET = "full"`, which uses the multi-session design below.

1. Attach the competition data and the Gemma 4 31B model (unsloth bnb-4bit) as Kaggle inputs; Internet OFF; GPU T4×2.
2. If the image lacks transformers ≥ 5.17 / bitsandbytes / optuna, attach a dataset of wheels and set `WHEELS_DIR`.
3. Session 1: defaults. Save Version. Session 2: attach Session 1's output, turn on `RUN_FEWSHOT`, `RUN_IMAGE_TTA`, `RUN_OPTION_TEXT`. Final session: `RUN_HOLDOUT_CONFIRM = True`.
4. Read `results_table.csv` (paired deltas vs the V1 baseline) and `final_config.json`.

Model cited: Gemma 4 31B instruction-tuned (Google, Gemma license), 4-bit quantised by Unsloth (`unsloth/gemma-4-31B-it-unsloth-bnb-4bit`).
