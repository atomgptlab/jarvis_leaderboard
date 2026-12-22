"""Greedy DiffractGPT (vision-language) generation for the JARVIS-Leaderboard
dft_3d_diffract test set: formula + XRD pattern plot image -> crystal
structure.

Test records: test split of
https://huggingface.co/datasets/knc6/diffractgpt_dft_image (8,152).  LoRA
adapter: model_qwen3vl_8b in https://huggingface.co/knc6/diffractgpt_dft_models
(base unsloth/Qwen3-VL-8B-Instruct).  Chat template, greedy decoding,
max_new_tokens 768.

    python eval_diffractgpt_vlm.py --output gen.json
"""

import argparse
import json
import os

import torch
from datasets import load_dataset
from huggingface_hub import snapshot_download
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoProcessor

MODELS = "knc6/diffractgpt_dft_models"
DATA = "knc6/diffractgpt_dft_image"

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="model_qwen3vl_8b")
ap.add_argument("--output", required=True)
ap.add_argument("--start", type=int, default=0)
ap.add_argument("--end", type=int, default=None)
ap.add_argument("--batch", type=int, default=16)
a = ap.parse_args()

ds = load_dataset(DATA, split="test")
end = len(ds) if a.end is None else min(a.end, len(ds))
rows = json.load(open(a.output)) if os.path.exists(a.output) else []
done = {r["id"] for r in rows}
idx = [i for i in range(a.start, end) if ds[i]["id"] not in done]
adapter = os.path.join(
    snapshot_download(MODELS, allow_patterns=[a.model + "/*"]), a.model
)
cfg = json.load(open(os.path.join(adapter, "adapter_config.json")))
proc = AutoProcessor.from_pretrained(adapter)
proc.tokenizer.padding_side = "left"
model = AutoModelForImageTextToText.from_pretrained(
    cfg["base_model_name_or_path"], dtype=torch.bfloat16, device_map="cuda"
)
model = PeftModel.from_pretrained(model, adapter).eval()
for lo in range(0, len(idx), a.batch):
    rs = [ds[i] for i in idx[lo : lo + a.batch]]
    msg = [{"type": "image"}, {"type": "text", "text": None}]
    texts = []
    for r in rs:
        msg[1]["text"] = r["prompt"]
        texts.append(
            proc.apply_chat_template(
                [{"role": "user", "content": msg}],
                add_generation_prompt=True,
                tokenize=False,
            )
        )
    images = [r["image"].convert("RGB") for r in rs]
    enc = proc(text=texts, images=images, padding=True, return_tensors="pt")
    enc = enc.to(0)
    with torch.no_grad():
        gen = model.generate(
            **enc,
            max_new_tokens=768,
            use_cache=True,
            do_sample=False,
            pad_token_id=proc.tokenizer.pad_token_id,
        )
    n = enc["input_ids"].shape[1]
    dec = proc.batch_decode(gen[:, n:], skip_special_tokens=True)
    rows += [
        {"id": r["id"], "target": r["output"], "generated": g.strip()}
        for r, g in zip(rs, dec)
    ]
    print(f"{len(rows)} done", flush=True)
    json.dump(rows, open(a.output, "w"))
json.dump(rows, open(a.output, "w"))
print("wrote", a.output, len(rows))
