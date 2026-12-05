# RUET Datathon 2027 (Preliminary) — Bangla VQA (A–E)

| File | What it is |
|---|---|
| `jev_prep_upload.ipynb` | One-time, Internet ON: downloads AutoTrust-Labs/JEV-27B-VL from ModelScope and uploads it as a private Kaggle Model. |
| `jev27b_bangla_vqa.ipynb` | Main submission notebook (offline): NLLB Bangla→English translation, JEV-27B-VL in 4-bit with the JEV System 1 adapter + decision head, prompt-language/calibration choice on held-out train rows, optional extra LoRA, option-rotation TTA, shards, ensembling. |
| `gemma4_export_cell.ipynb` | Cell to paste at the end of the Gemma-4-26B-A4B notebook: exports its test probs and scores the same 300 validation rows, for ensembling. |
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
