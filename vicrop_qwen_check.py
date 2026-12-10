#!/usr/bin/env python3
"""ViCrop test on the RTX 3080: does ONE attention-guided zoom crop help your Qwen3.5-9B DoRA?

ViCrop (Zhang et al., ICLR 2025, arXiv 2502.17422), training-free:
  1. Run the question once and read where the model "looks": the attention from the answer position to the image
     tokens, in Qwen's 8 normal attention layers (the other 24 are linear-attention layers without attention maps).
  2. Run a generic prompt ("describe the image") the same way. Dividing 1 by 2 removes the spots the model always
     stares at, whatever the question ("relative attention").
  3. Pick the window with the most extra attention, cut it out of the ORIGINAL full-resolution photo, and score the
     question again with [whole image, zoomed crop].

Control: the same-size crop from the CENTRE of the photo, with no attention used. If ViCrop beats the centre crop,
the model's attention picks better places; if both are equal, "a second, bigger view" is what helps (or nothing).

Per question: 4 passes (question+attention = the baseline score, generic attention, whole+ViCrop, whole+centre),
about 1.5-2 h for the 596 held-out questions. Saves progress every 25 questions; rerun the same command to resume.

  python vicrop_qwen_check.py run --data_dir "ruet-cse-fest-2-k-27-datathon" \
      --adapter ft_work/adapter_holdout_fold0_e3 --linear_kernel torch
  (quick look first: add --limit 40; crops for the first 30 questions are saved in vicrop_examples/ to eyeball)

  python vicrop_qwen_check.py compare --data_dir "ruet-cse-fest-2-k-27-datathon" \
      --members "patu_0.86/new_preds_31b/gemma4-31b-tiled__train__bnsys__id__s0of1.npz"

Use the HELD-OUT adapter (adapter_holdout_fold0_e*), never adapter_full.
Needs qwen9b_dora_3080.py and rag_rerank_check.py in the same folder.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
GENERIC = "ছবিটির একটি সাধারণ বর্ণনা লিখুন।"  # "Write a general description of the image."
CROP_NOTE = "দ্বিতীয় ছবিটি প্রথম ছবির একটি অংশ বড় করে দেখানো হয়েছে।\n\n"  # "The 2nd image is a zoomed part of the 1st."
VARIANTS = ("base", "vicrop", "center")


def resize_max(im, max_pixels):
    from PIL import Image
    w, h = im.size
    if max_pixels and w * h > max_pixels:
        s = (max_pixels / (w * h)) ** 0.5
        im = im.resize((max(1, round(w * s)), max(1, round(h * s))), Image.LANCZOS)
    if min(im.size) < 32:
        im = im.resize((max(32, im.size[0]), max(32, im.size[1])))
    return im


def best_window(A, sizes):
    """A: (gh, gw) relative attention, >= 0. For each window size (fraction of each side) find the window with the
    largest attention sum; choose the size whose window holds the most attention ABOVE an even spread
    (sum - area share x total), so a big window does not win just for being big. Returns (x0, y0, x1, y1) in 0..1."""
    gh, gw = A.shape
    tot = A.sum() + 1e-9
    I = np.pad(A.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    best = (-1e9, (0.0, 0.0, 1.0, 1.0))
    for f in sizes:
        h, w = max(1, round(f * gh)), max(1, round(f * gw))
        S = I[h:, w:] - I[:-h, w:] - I[h:, :-w] + I[:-h, :-w]  # window sums, top-left (y, x)
        y, x = np.unravel_index(int(S.argmax()), S.shape)
        excess = S[y, x] / tot - (h * w) / (gh * gw)
        if excess > best[0]:
            best = (excess, (x / gw, y / gh, (x + w) / gw, (y + h) / gh))
    return best[1], float(best[0])


def run(argv):
    ap = argparse.ArgumentParser(prog="vicrop_qwen_check.py run")
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--adapter", default="", help="held-out adapter folder (adapter_holdout_fold0_e3)")
    ap.add_argument("--model_id", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--key", default="qwen9b-dora-e3")
    ap.add_argument("--out_dir", default="preds")
    ap.add_argument("--work", default="vicrop_work", help="progress + crop boxes (resume from here)")
    ap.add_argument("--prompt", default="bn")
    ap.add_argument("--max_pixels", type=int, default=401_408, help="same as training")
    ap.add_argument("--crop_max_pixels", type=int, default=401_408, help="size the crop is shown at")
    ap.add_argument("--sizes", default="0.35,0.5,0.65", help="window sizes, fraction of each side")
    ap.add_argument("--crop_note", type=int, default=1, help="tell the model the 2nd image is a zoomed part")
    ap.add_argument("--layers", default="all", help="'all' normal-attention layers, or e.g. '15,19,23'")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--save_examples", type=int, default=30)
    ap.add_argument("--quant", default="nf4", choices=["nf4", "none"])
    ap.add_argument("--linear_kernel", default="torch", help="accepted for the same command line; not used")
    args = ap.parse_args(argv)

    import torch
    import torch.nn.functional as F
    import transformers
    from PIL import ImageDraw
    import qwen9b_dora_3080 as Q
    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.work, exist_ok=True)
    ex_dir = "vicrop_examples"
    if args.save_examples:
        os.makedirs(ex_dir, exist_ok=True)
    cuda = torch.cuda.is_available()
    dev = torch.device("cuda:0" if cuda else "cpu")
    DT = (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) if cuda else torch.float32

    rows = Q.load_rows(os.path.join(args.data_dir, "train.jsonl"), args.data_dir)
    fold = Q.folds_for(rows)
    hold = [r for r, f in zip(rows, fold) if f == 0]
    if args.limit:
        hold = hold[:args.limit]

    # ---------------- progress (crash-safe)
    prog_f = os.path.join(args.work, "progress.json")
    done = json.load(open(prog_f, encoding="utf-8")) if os.path.exists(prog_f) else {}
    todo = [r for r in hold if r["id"] not in done]
    print(f"[vicrop] {len(hold)} held-out questions, {len(done)} already done, {len(todo)} to go", flush=True)

    if todo:
        # ---------------- model (same setup as qwen9b_dora_3080.py score mode)
        t0 = time.time()
        kw = dict(dtype=DT, device_map={"": 0} if cuda else None, attn_implementation="sdpa")
        if args.quant == "nf4":
            from transformers import BitsAndBytesConfig
            kw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=DT,
                llm_int8_skip_modules=["visual", "vision_tower", "vision_model", "multi_modal_projector", "lm_head",
                                       ".*visual", ".*vision_tower", ".*vision_model", ".*multi_modal_projector",
                                       ".*lm_head"])
        model, err = None, None
        for name in ("AutoModelForImageTextToText", "AutoModelForMultimodalLM"):
            cls = getattr(transformers, name, None)
            if cls is None:
                continue
            try:
                model = cls.from_pretrained(args.model_id, **kw)
                break
            except (ValueError, KeyError, TypeError) as e:
                err = e
        if model is None:
            raise RuntimeError(f"could not load {args.model_id}: {err}")
        from transformers import AutoProcessor
        proc = AutoProcessor.from_pretrained(args.model_id)
        tok = proc.tokenizer
        letter_ids = []
        for L in Q.LETTERS:
            ids = {int(t[0]) for s in (L, " " + L) for t in [tok.encode(s, add_special_tokens=False)] if len(t) == 1}
            letter_ids.append(sorted(ids))
        model.config.use_cache = False
        # memory savers, as in qwen9b_dora_3080.py: output layer cut to the letter rows, embeddings in CPU RAM
        head = model.get_output_embeddings()
        flat = sorted({i for ids in letter_ids for i in ids})
        small = torch.nn.Linear(head.weight.shape[1], len(flat), bias=False, device=head.weight.device,
                                dtype=head.weight.dtype)
        with torch.no_grad():
            small.weight.copy_(head.weight[flat])
        model.set_output_embeddings(small)
        LID = [[flat.index(i) for i in ids] for ids in letter_ids]
        del head
        if cuda and torch.cuda.get_device_properties(0).total_memory / 2**30 < 14:
            class CPUEmbedding(torch.nn.Module):
                def __init__(self, weight):
                    super().__init__()
                    self._w = weight.detach().to("cpu")
                    self.num_embeddings, self.embedding_dim = self._w.shape
                    self.padding_idx = None

                @property
                def weight(self):
                    return self._w

                def forward(self, ids):
                    return F.embedding(ids.to("cpu"), self._w).to(dev)
            emb = model.get_input_embeddings()
            model.set_input_embeddings(CPUEmbedding(emb.weight))
            del emb
        if args.adapter:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, args.adapter, is_trainable=False)
            print(f"[adapter] loaded {args.adapter}", flush=True)
        else:
            print("[adapter] NONE: scoring the plain model", flush=True)
        model.eval()
        if cuda:
            torch.cuda.empty_cache()
        print(f"[load] {time.time() - t0:.0f}s" + (f" | GPU {torch.cuda.memory_allocated() / 2**30:.2f} GB" if cuda
                                                  else ""), flush=True)

        # ---------------- attention capture on the text model's normal attention layers
        cfg = model.config
        attn_mods = [(n, m) for n, m in model.named_modules()
                     if type(m).__name__.endswith("Attention") and "visual" not in n and "vision" not in n
                     and hasattr(m, "q_proj") and getattr(m, "layer_idx", None) is not None]
        if args.layers != "all":
            keep = {int(x) for x in args.layers.split(",")}
            attn_mods = [(n, m) for n, m in attn_mods if m.layer_idx in keep]
        if not attn_mods:
            raise SystemExit("found no text attention layers to read attention from")
        print(f"[vicrop] reading attention from layers {[m.layer_idx for _, m in attn_mods]}", flush=True)
        cap = {"on": False, "rows": []}

        def hook(mod, inp, out):
            if cap["on"] and isinstance(out, tuple) and len(out) > 1 and out[1] is not None:
                cap["rows"].append(out[1][0, :, -1, :].float().mean(0).cpu())  # answer position, mean over heads
        hooks = [m.register_forward_hook(hook) for _, m in attn_mods]
        attn_cfgs = list({id(m.config): m.config for _, m in attn_mods if hasattr(m, "config")}.values())

        def set_attn(kind):
            for c in attn_cfgs:
                c._attn_implementation = kind
        img_tok = getattr(cfg, "image_token_id", None) or tok.convert_tokens_to_ids("<|image_pad|>")
        merge = getattr(getattr(cfg, "vision_config", None), "spatial_merge_size", 2)

        def to_dev(x):
            return {k: (v.to(dev).to(DT) if v.is_floating_point() else v.to(dev)) if hasattr(v, "to") else v
                    for k, v in x.items()}

        def inputs(text, images, system=None):
            content = [{"type": "image"} for _ in images] + [{"type": "text", "text": text}]
            msgs = [{"role": "user", "content": content}]
            if system:
                msgs.insert(0, {"role": "system", "content": [{"type": "text", "text": system}]})
            s = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            return to_dev(proc(text=[s], images=images, return_tensors="pt"))

        def letters(x, attention=False):
            cap["rows"], cap["on"] = [], attention
            set_attn("eager" if attention else "sdpa")  # eager only when the attention maps are needed
            try:
                with torch.inference_mode():
                    lg = model(**x, use_cache=False, logits_to_keep=1).logits[0, -1].float()
            finally:
                cap["on"] = False
                set_attn("sdpa")
            p = torch.softmax(torch.stack([torch.logsumexp(lg[ids], 0) for ids in LID]), 0).cpu().numpy()
            if not attention:
                return p, None
            if not cap["rows"]:
                raise SystemExit("no attention maps came back: this transformers version does not return them "
                                 "from Qwen3.5's attention layers in eager mode")
            pos = (x["input_ids"][0] == img_tok).nonzero().flatten().cpu()
            t, h, w = [int(v) for v in x["image_grid_thw"][0]]
            gh, gw = h // merge, w // merge
            att = torch.stack(cap["rows"]).mean(0)[pos].numpy()
            if len(att) != t * gh * gw:
                raise SystemExit(f"image token count {len(att)} != grid {t}x{gh}x{gw}")
            return p, att.reshape(t, gh, gw).mean(0)

        sizes = [float(s) for s in args.sizes.split(",")]
        t_start, n_new = time.time(), 0
        for r in todo:
            full = Q.load_image(r["img_path"], 0)  # original resolution, for cropping
            img = resize_max(full, args.max_pixels)
            system, text = Q.build_prompt(r["q"], r["opts"], Q.IDENTITY, args.prompt)
            try:
                p_base, a_q = letters(inputs(text, [img], system), attention=True)
                _, a_g = letters(inputs(GENERIC, [img]), attention=True)
                rel = a_q / (a_g + 1e-6)
                rel = np.clip(rel - np.median(rel), 0, None)  # keep only what stands out
                box, excess = best_window(rel, sizes)
                bw, bh = box[2] - box[0], box[3] - box[1]
                cbox = ((1 - bw) / 2, (1 - bh) / 2, (1 + bw) / 2, (1 + bh) / 2)
                W, H = full.size
                res = {"base": p_base.tolist(), "box": box, "excess": excess, "orig": [W, H]}
                note = CROP_NOTE if args.crop_note else ""
                for name, b in (("vicrop", box), ("center", cbox)):
                    crop = full.crop((round(b[0] * W), round(b[1] * H), round(b[2] * W), round(b[3] * H)))
                    p, _ = letters(inputs(note + text, [img, resize_max(crop, args.crop_max_pixels)], system))
                    res[name] = p.tolist()
                if args.save_examples and len(done) < args.save_examples:
                    vis = img.copy()
                    d = ImageDraw.Draw(vis)
                    for b, col in ((box, (255, 0, 0)), (cbox, (0, 160, 255))):
                        d.rectangle([b[0] * vis.width, b[1] * vis.height, b[2] * vis.width, b[3] * vis.height],
                                    outline=col, width=4)
                    vis.save(os.path.join(ex_dir, f"{r['id']}_y{Q.LETTERS[r['y']]}_base{Q.LETTERS[int(np.argmax(p_base))]}"
                                                  f"_vicrop{Q.LETTERS[int(np.argmax(res['vicrop']))]}.jpg"), quality=85)
            except (RuntimeError, OSError) as e:
                print(f"[warn] {r['id']}: {str(e).splitlines()[0][:150]}", flush=True)
                if cuda:
                    torch.cuda.empty_cache()
                res = {v: [0.2] * 5 for v in VARIANTS}
                res.update(box=[0, 0, 1, 1], excess=0.0, orig=[0, 0], failed=True)
            done[r["id"]] = res
            n_new += 1
            if n_new % 25 == 0 or n_new == len(todo):
                tmp = prog_f + ".tmp"
                json.dump(done, open(tmp, "w", encoding="utf-8"))
                os.replace(tmp, prog_f)
                el = time.time() - t_start
                print(f"[vicrop] {len(done)}/{len(hold)} | {el / n_new:.1f} s per question | "
                      f"~{el / n_new * (len(todo) - n_new) / 60:.0f} min left", flush=True)
        for hk in hooks:
            hk.remove()

    # ---------------- write runs in the team .npz format + quick summary
    ids = [r["id"] for r in hold]
    y = np.array([r["y"] for r in hold])
    acc = {}
    for v in VARIANTS:
        P = np.array([done[i][v] for i in ids], np.float32)[:, None]
        rec = dict(ids=ids, probs=P, mass=np.full((len(ids), 1), np.nan), ntok=np.zeros(len(ids), np.int32),
                   secs=np.zeros(len(ids), np.float32), nan=np.zeros((len(ids), 1), bool))
        path = os.path.join(args.out_dir, f"{args.key}-{v}__train__{args.prompt}__id__s0of1.npz")
        Q.save_run(path, rec, dict(key=f"{args.key}-{v}", split="train", prompt=args.prompt, perms="id",
                                   variant=v, adapter=args.adapter))
        acc[v] = float((P[:, 0].argmax(1) == y).mean())
        print(f"[saved] {path}", flush=True)
    import rag_rerank_check as RC
    b_ok = np.array([done[i]["base"] for i in ids]).argmax(1) == y
    print(f"\n[vicrop] Qwen alone on {len(ids)} held-out questions (1 option order):")
    for v in VARIANTS:
        line = f"  {v:7s} {acc[v]:.4f}"
        if v != "base":
            ok = np.array([done[i][v] for i in ids]).argmax(1) == y
            f, b, p = RC.mcnemar(b_ok, ok)
            line += f" | vs base: fixed {f}, broken {b}, McNemar p={p:.3f}"
        print(line)
    areas = np.array([(done[i]["box"][2] - done[i]["box"][0]) * (done[i]["box"][3] - done[i]["box"][1]) for i in ids])
    small = np.array([done[i]["orig"][0] * done[i]["orig"][1] <= args.max_pixels for i in ids])
    print(f"  crop covers {np.median(areas):.0%} of the photo (median) | {small.mean():.0%} of photos are no larger "
          f"than the model's view, so their 'zoom' is only an enlargement, not more detail")
    print("Next: python vicrop_qwen_check.py compare ... (adds the 31B and checks the stack)")


def compare(argv):
    ap = argparse.ArgumentParser(prog="vicrop_qwen_check.py compare")
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--key", default="qwen9b-dora-e3")
    ap.add_argument("--out_dir", default="preds")
    ap.add_argument("--prompt", default="bn")
    ap.add_argument("--members", default="", help="other held-out runs, e.g. the tiled 31B")
    ap.add_argument("--folds", type=int, default=5)
    args = ap.parse_args(argv)
    import qwen9b_dora_3080 as Q
    import rag_rerank_check as RC
    from sklearn.model_selection import StratifiedKFold
    rows = Q.load_rows(os.path.join(args.data_dir, "train.jsonl"), args.data_dir)
    fold = Q.folds_for(rows)
    hold = [r for r, f in zip(rows, fold) if f == 0]
    run_f = {v: os.path.join(args.out_dir, f"{args.key}-{v}__train__{args.prompt}__id__s0of1.npz") for v in VARIANTS}
    have = np.load(run_f["base"])["ids"].astype(str)
    hold = [r for r in hold if r["id"] in set(have)]  # works on a --limit run too
    ids = [r["id"] for r in hold]
    y = np.array([r["y"] for r in hold])
    mem = [RC.load_logp(p, ids) for p in args.members.split(",") if p.strip()]
    L = {v: RC.load_logp(run_f[v], ids) for v in VARIANTS}
    sets = {"base": mem + [L["base"]], "+vicrop": mem + [L["base"], L["vicrop"]],
            "+center": mem + [L["base"], L["center"]], "vicrop instead": mem + [L["vicrop"]]}
    oof = {k: np.zeros((len(y), 5)) for k in sets}
    for tr, va in StratifiedKFold(args.folds, shuffle=True, random_state=0).split(np.zeros(len(y)), y):
        for k, Xs in sets.items():
            X = np.stack(Xs)
            pred, _, _ = RC.fit_stack(X[:, tr], None, y[tr], 0.0)
            oof[k][va] = pred(X[:, va], None)
    b_ok = oof["base"].argmax(1) == y
    print(f"[compare] {len(ids)} held-out questions, {len(mem)} other member(s) + Qwen, {args.folds}-fold CV stack")
    for k in sets:
        ok = oof[k].argmax(1) == y
        f, b, p = RC.mcnemar(b_ok, ok)
        print(f"  {k:15s} {ok.mean():.4f}" + ("" if k == "base" else f" | vs base: fixed {f}, broken {b}, p={p:.3f}"))
    print("Worth more only if '+vicrop' beats base with clearly more fixed than broken AND beats '+center' "
          "(otherwise any second view does the same, and the attention part adds nothing).")


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in ("run", "compare"):
        raise SystemExit(__doc__)
    (run if sys.argv[1] == "run" else compare)(sys.argv[2:])
