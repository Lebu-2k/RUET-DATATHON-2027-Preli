# %% [markdown]
# # One-time prep: download JEV-27B-VL from ModelScope and publish it as a private Kaggle Model
#
# Run this ONCE in a separate Kaggle notebook with **Internet ON** (any accelerator; CPU is fine).
# It is not your submission notebook. The submission notebook then attaches the Kaggle Model and runs offline.
#
# Before running:
# 1. Kaggle → Settings → Account → "Create New Token" gives your username and key.
# 2. In this notebook: Add-ons → Secrets → add `KAGGLE_USERNAME` and `KAGGLE_KEY`.
#
# Size: ~52 GB of bf16 weights + 0.45 GB adapter. The cell below checks free disk first.
#
# Source: https://www.modelscope.ai/models/AutoTrust-Labs/JEV-27B-VL (Apache-2.0; weights are Qwen3.8-27B
# unchanged + the JEV System 1 LoRA adapter and decision head). Cite it in your write-up.

# %%
KAGGLE_MODEL_HANDLE = "<your-kaggle-username>/jev-27b-vl/transformers/default"   # edit
DOWNLOAD_DIR = "/tmp/JEV-27B-VL"
UPLOAD_TO_KAGGLE = True

# %%
import os
import shutil
import subprocess
import sys

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "modelscope", "kagglehub>=0.3"], check=True)

free_gb = shutil.disk_usage(os.path.dirname(DOWNLOAD_DIR)).free / 1e9
print(f"Free disk at {os.path.dirname(DOWNLOAD_DIR)}: {free_gb:.0f} GB")
if free_gb < 58:
    raise RuntimeError(
        "Not enough disk for the 52 GB weights. Download on your own machine instead "
        "(pip install modelscope; same snapshot_download call), then upload with kagglehub.model_upload "
        "or the Kaggle website (New Model).")

# %%
os.environ["MODELSCOPE_DOMAIN"] = "www.modelscope.ai"   # the model is on the international site
os.environ["MODELSCOPE_PREFER_AI_SITE"] = "true"
from modelscope import snapshot_download

path = snapshot_download(
    "AutoTrust-Labs/JEV-27B-VL",
    local_dir=DOWNLOAD_DIR,
    allow_patterns=["*.json", "*.safetensors", "*.jinja", "*.txt", "LICENSE", "adapter_vllm/*"],
    ignore_patterns=["videos/*", "blog/*", "reports/*", "*.png", "*.mp4"],
)
total = sum(f.stat().st_size for f in __import__("pathlib").Path(path).rglob("*") if f.is_file())
print(f"Downloaded {total / 1e9:.1f} GB to {path}")
print(sorted(os.listdir(path)))
assert os.path.isfile(os.path.join(path, "adapter_vllm", "adapter_model.safetensors"))
assert os.path.isfile(os.path.join(path, "model.safetensors.index.json"))

# %%
if UPLOAD_TO_KAGGLE:
    from kaggle_secrets import UserSecretsClient

    secrets = UserSecretsClient()
    os.environ["KAGGLE_USERNAME"] = secrets.get_secret("KAGGLE_USERNAME")
    os.environ["KAGGLE_KEY"] = secrets.get_secret("KAGGLE_KEY")
    import kagglehub

    kagglehub.model_upload(
        KAGGLE_MODEL_HANDLE, path, license_name="Apache 2.0",
        version_notes="JEV-27B-VL from ModelScope AutoTrust-Labs/JEV-27B-VL (weights + adapter_vllm)",
    )
    print("Uploaded. Attach it in the submission notebook via Add Input → Models (it stays private).")
