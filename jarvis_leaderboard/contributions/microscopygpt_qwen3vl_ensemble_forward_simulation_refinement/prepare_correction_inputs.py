"""Build correction prompts for val (honest) and test (inputs only).
Proposal structure: ensemble medoid candidate closest to median a of
three greedy models, with median lattice applied, matching PR62 package.
"""
import argparse, io, json, os, sys
import numpy as np, pyarrow.parquet as pq
from PIL import Image
sys.path.insert(0, "../phase3_generative")
from common import parse_answer, parse_formula
from prepare_vlm_data import format_answer, fft_panel
from refine import load_pool

ap = argparse.ArgumentParser()
ap.add_argument("--mode", choices=["val", "test"], required=True)
ap.add_argument("--out", required=True)
args = ap.parse_args()
if args.mode == "val":
    rows = pq.read_table("../train.parquet").to_pylist()
    files = ["val_stage2_greedy.jsonl", "val_32b_v3_greedy.jsonl", "val_v2_greedy.jsonl"]
    order, pool = load_pool(files)
    rowmap = {r["id"]: r for r in rows}
    ids = order
else:
    rows = pq.read_table("../test_inputs_only.parquet").to_pylist()
    files = ["test_stage2_full_greedy.jsonl", "test_v2_full_greedy.jsonl",
             "test_32b_full_greedy.jsonl"]
    order, pool = load_pool(files)
    rowmap = {r["id"]: r for r in rows}
    ids = [r["id"] for r in rows]
os.makedirs(os.path.join(args.out, "images"), exist_ok=True)
recs = []
for i, rid in enumerate(ids):
    r = rowmap[rid]
    arr = np.asarray(Image.open(io.BytesIO(r["image"]["bytes"])), dtype=np.float64)
    path = os.path.join(args.out, "images", f"{args.mode}_{i}.png")
    Image.fromarray(np.clip(fft_panel(arr), 0, 255).astype(np.uint8)).save(path)
    cands = pool[rid]
    med_lat = np.median([c[0] for c in cands], axis=0)
    med_ang = np.median([c[1] for c in cands], axis=0)
    best = min(cands, key=lambda c: abs(c[0][0] - med_lat[0]) + abs(c[0][1] - med_lat[1]))
    proposal = format_answer(list(med_lat), list(med_ang), best[2])
    formula = parse_formula(r["question"])
    q = (f"The chemical formula is {formula}. The image shows a STEM "
         f"image and its FFT magnitude. A generative model proposed "
         f"this crystal structure:\n{proposal}\nA forward STEM "
         f"simulation of the proposal does not fully agree with the "
         f"image. Generate the corrected atomic structure description "
         f"with lattice lengths, angles, coordinates, and atom types. "
         f"Also predict the Miller index.")
    rec = {"id": rid, "image": path, "question": q, "proposal_a": float(med_lat[0])}
    if args.mode == "val":
        rec["answer"] = r["answer"]
    recs.append(rec)
with open(os.path.join(args.out, f"{args.mode}.jsonl"), "w") as f:
    for r in recs:
        f.write(json.dumps(r) + "\n")
print(args.mode, len(recs))
