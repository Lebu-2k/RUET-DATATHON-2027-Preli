#!/usr/bin/env bash
# Run the 31B fine-tune (gemma31b_ft5_train.ipynb) on Kaggle from a terminal (WSL/Linux).
#
#   One-time setup:  pip install -U kaggle
#                    Kaggle → Settings → API → "Create New Token" → save kaggle.json to ~/.kaggle/ (chmod 600)
#                    (a teammate's account: put their kaggle.json in another folder and use KAGGLE_CONFIG_DIR=that/folder)
#
#   kaggle/run_ft5.sh start  OWNER                 first session (new notebook OWNER/gemma31b-ft5-train)
#   kaggle/run_ft5.sh next   OWNER [PREV_OWNER]    next session: continues from the latest output of
#                                                  PREV_OWNER/gemma31b-ft5-train (default: OWNER's own)
#   kaggle/run_ft5.sh status OWNER                 running / complete / error
#   kaggle/run_ft5.sh logs   OWNER                 the log so far
#   kaggle/run_ft5.sh output OWNER [DIR]           download the outputs (default ./ft5_output)
#
# Extra settings for one push: SET='{"EXTRA_PER_EPOCH": 1500}' kaggle/run_ft5.sh start OWNER
# A notebook owned by another account must be shared with OWNER (Share → collaborator) before "next" can read it.
set -euo pipefail
cmd=${1:?start|next|status|logs|output}; owner=${2:?Kaggle user name}
slug=${SLUG:-gemma31b-ft5-train}
here=$(cd "$(dirname "$0")/.." && pwd)
case $cmd in
  status) kaggle kernels status "$owner/$slug"; exit ;;
  logs)   kaggle kernels logs "$owner/$slug"; exit ;;
  output) mkdir -p "${3:-ft5_output}"; kaggle kernels output "$owner/$slug" -p "${3:-ft5_output}"; exit ;;
  start|next) ;;
  *) echo "unknown command $cmd"; exit 1 ;;
esac
prev=${3:-$owner}
dir=$(mktemp -d)
SETTINGS=${SET:-{\}} CKPT=$([ "$cmd" = next ] && echo "$prev/$slug" || echo "") python3 - "$here/gemma31b_ft5_train.ipynb" "$dir/$slug.ipynb" <<'EOF'
import json, os, re, sys
nb = json.load(open(sys.argv[1]))
extra = json.loads(os.environ["SETTINGS"])
if os.environ["CKPT"]:
    extra["CKPT_NOTEBOOKS"] = [os.environ["CKPT"]]
cell = next(c for c in nb["cells"] if c["cell_type"] == "code" and "RUN_NAME =" in "".join(c["source"]))
src = "".join(cell["source"])
for k, v in extra.items():   # replace the setting's line in the Settings cell
    new, n = re.subn(rf"(?m)^{k} = .*$", f"{k} = {v!r}", src)
    if not n:
        sys.exit(f"setting {k} not found in the Settings cell")
    src = new
cell["source"] = src.splitlines(keepends=True)
json.dump(nb, open(sys.argv[2], "w"), ensure_ascii=False, indent=1)
print("settings changed:", extra or "none")
EOF
cat > "$dir/kernel-metadata.json" <<EOF
{
  "id": "$owner/$slug",
  "title": "$slug",
  "code_file": "$slug.ipynb",
  "language": "python",
  "kernel_type": "notebook",
  "is_private": "true",
  "enable_gpu": "true",
  "enable_internet": "true",
  "machine_shape": "NvidiaTeslaT4",
  "dataset_sources": ["siumghumayase/ruet-cse-fest-2k27-datathon", "lami2k/onneshon-curated-extra"],
  "competition_sources": [],
  "kernel_sources": [],
  "model_sources": []
}
EOF
kaggle kernels push -p "$dir" --accelerator NvidiaTeslaT4
echo "pushed: https://www.kaggle.com/code/$owner/$slug  (check with: kaggle/run_ft5.sh status $owner)"
rm -rf "$dir"
