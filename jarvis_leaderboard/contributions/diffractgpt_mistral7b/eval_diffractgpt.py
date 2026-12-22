"""Greedy DiffractGPT (text) generation for the JARVIS-Leaderboard
dft_3d_diffract test set: formula + 2-theta XRD peaks -> crystal structure.

Test records: val.json of https://huggingface.co/datasets/knc6/diffractgpt_dft
(8,152).  LoRA adapters: https://huggingface.co/knc6/diffractgpt_dft_models
(model_qwen3_4b, model_mistral7b, model_glm4_9b).  Alpaca prompt, greedy
decoding, max_new_tokens 768, text cut at '###'.

    python eval_diffractgpt.py --model model_qwen3_4b --output gen.json
"""

import argparse
import json
import os

import torch
from huggingface_hub import hf_hub_download, snapshot_download
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

ALPACA = "### Instruction:\n{}\n### Input:\n{}\n### Output:\n{}"
MODELS = "knc6/diffractgpt_dft_models"
DATA = "knc6/diffractgpt_dft"

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True, help="adapter folder in " + MODELS)
ap.add_argument("--output", required=True)
ap.add_argument("--start", type=int, default=0)
ap.add_argument("--end", type=int, default=None)
ap.add_argument("--batch", type=int, default=32)
a = ap.parse_args()

test = hf_hub_download(DATA, "val.json", repo_type="dataset")
recs = json.load(open(test))[a.start : a.end]
rows = json.load(open(a.output)) if os.path.exists(a.output) else []
done = {r["id"] for r in rows}
recs = [r for r in recs if r["id"] not in done]
adapter = os.path.join(
    snapshot_download(MODELS, allow_patterns=[a.model + "/*"]), a.model
)
cfg = json.load(open(os.path.join(adapter, "adapter_config.json")))
tok = AutoTokenizer.from_pretrained(adapter)
tok = getattr(tok, "tokenizer", tok)
tok.pad_token = tok.pad_token or tok.unk_token or tok.eos_token
tok.padding_side = "left"
model = AutoModelForCausalLM.from_pretrained(
    cfg["base_model_name_or_path"], dtype=torch.bfloat16, device_map={"": 0}
)
model = PeftModel.from_pretrained(model, adapter).eval()
for lo in range(0, len(recs), a.batch):
    rs = recs[lo : lo + a.batch]
    prompts = [ALPACA.format(r["instruction"], r["input"], "") for r in rs]
    enc = tok(prompts, return_tensors="pt", padding=True).to(0)
    with torch.no_grad():
        gen = model.generate(
            **enc,
            max_new_tokens=768,
            use_cache=True,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
            pad_token_id=tok.pad_token_id,
            eos_token_id=tok.eos_token_id,
        )
    n = enc["input_ids"].shape[1]
    dec = tok.batch_decode(gen[:, n:], skip_special_tokens=True)
    rows += [
        {"id": r["id"], "target": r["output"], "generated": d.split("###")[0]}
        for r, d in zip(rs, dec)
    ]
    print(f"{len(rows)} done", flush=True)
    json.dump(rows, open(a.output, "w"))
json.dump(rows, open(a.output, "w"))
print("wrote", a.output, len(rows))
