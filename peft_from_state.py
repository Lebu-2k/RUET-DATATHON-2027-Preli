"""Turn a raw PEFT state dict (the teammate's ft_work/ckpt_holdout_fold0/adapter.pt) into a normal adapter folder
that `qwen9b_dora_3080.py --mode score --adapter <folder>` can load.

    python peft_from_state.py --state ckpt_holdout_fold0/adapter.pt --config_from adapter_full --out adapter_holdout_ftx

--config_from is any adapter folder of the SAME training recipe (his adapter_full): only its adapter_config.json is
copied (rank, alpha, target layers). The weights all come from --state.
"""
import argparse
import json
import os
import shutil

import torch
from safetensors.torch import save_file

ap = argparse.ArgumentParser()
ap.add_argument("--state", required=True, help="adapter.pt saved with torch.save(get_peft_model_state_dict(model))")
ap.add_argument("--config_from", required=True, help="adapter folder holding the matching adapter_config.json")
ap.add_argument("--out", required=True)
a = ap.parse_args()

sd = torch.load(a.state, map_location="cpu")
sd = {k: v.detach().contiguous() for k, v in sd.items() if torch.is_tensor(v)}
cfg_path = os.path.join(a.config_from, "adapter_config.json")
cfg = json.load(open(cfg_path))
ref = os.path.join(a.config_from, "adapter_model.safetensors")
if os.path.exists(ref):   # same layers and shapes as the full-run adapter?
    from safetensors import safe_open
    with safe_open(ref, "pt") as f:
        ref_shapes = {k: tuple(f.get_slice(k).get_shape()) for k in f.keys()}
    miss = sorted(set(ref_shapes) - set(sd))
    extra = sorted(set(sd) - set(ref_shapes))
    bad = [k for k in set(ref_shapes) & set(sd) if tuple(sd[k].shape) != ref_shapes[k]]
    print(f"compared with {ref}: {len(ref_shapes)} tensors there, {len(sd)} here | missing {len(miss)} | "
          f"extra {len(extra)} | wrong shape {len(bad)}")
    if miss or extra or bad:
        print("  e.g.", (miss + extra + bad)[:3])
        raise SystemExit("the state dict does not match --config_from: different recipe/rank? Nothing written.")
os.makedirs(a.out, exist_ok=True)
shutil.copy(cfg_path, os.path.join(a.out, "adapter_config.json"))
save_file(sd, os.path.join(a.out, "adapter_model.safetensors"))
nz = sum(int(v.abs().sum() > 0) for k, v in sd.items() if "lora_B" in k)
print(f"wrote {a.out}: {len(sd)} tensors (r={cfg.get('r')}, alpha={cfg.get('lora_alpha')}); "
      f"non-zero lora_B: {nz} of {sum('lora_B' in k for k in sd)}")
