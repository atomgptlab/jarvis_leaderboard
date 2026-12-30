"""Correction training data from train structures only.
Input: FFT panel STEM image, formula, current proposed structure.
Target: true structure. Proposals are perturbed true structures with
error magnitudes matching saved generative candidate errors.
Fold mode excludes fold0 val structures for honest validation.
"""
import argparse, io, json, os, sys
import numpy as np, pyarrow.parquet as pq
from PIL import Image
sys.path.insert(0, "../phase3_generative")
from common import parse_answer, parse_formula
from prepare_vlm_data import format_answer, fft_panel

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--fold", type=int, default=0)
ap.add_argument("--variants", type=int, default=10)
args = ap.parse_args()
rng = np.random.default_rng(11)
rows = pq.read_table("../train.parquet").to_pylist()
if args.fold >= 0:
    # replicate sklearn KFold(5, shuffle=True, random_state=1) fold0
    # without sklearn dependency on GPU box: use saved val ids instead
    val_ids = set()
    for line in open("../phase3_generative/val_stage2_greedy.jsonl"):
        val_ids.add(json.loads(line)["id"])
    train_rows = [r for r in rows if r["id"] not in val_ids]
    val_rows = [r for r in rows if r["id"] in val_ids]
else:
    train_rows, val_rows = rows, []
print("train structures", len(train_rows), "val", len(val_rows))
os.makedirs(os.path.join(args.out, "images"), exist_ok=True)
recs = []
for i, r in enumerate(train_rows):
    arr = np.asarray(Image.open(io.BytesIO(r["image"]["bytes"])), dtype=np.float64)
    panel = fft_panel(arr)
    path = os.path.join(args.out, "images", f"real_{i}.png")
    Image.fromarray(np.clip(panel, 0, 255).astype(np.uint8)).save(path)
    lat, ang, atoms = parse_answer(r["answer"])
    formula = parse_formula(r["question"])
    for v in range(args.variants):
        if v == 0:
            q = r["question"]
        else:
            tail = rng.random() < 0.2
            sig = 0.18 if tail else 0.07
            scale = np.exp(rng.normal(0, sig)); aniso = np.exp(rng.normal(0, 0.04))
            lat2 = [lat[0]*scale*aniso, lat[1]*scale/aniso,
                    lat[2]*np.exp(rng.normal(0, 0.02))]
            ang2 = [ang[0], ang[1], ang[2] + rng.normal(0, 2.0)]
            atoms2 = [(el, x+rng.normal(0, 0.01), y+rng.normal(0, 0.01),
                       z+rng.normal(0, 0.01)) for el, x, y, z in atoms]
            proposal = format_answer(lat2, ang2, atoms2)
            q = (f"The chemical formula is {formula}. The image shows a STEM "
                 f"image and its FFT magnitude. A generative model proposed "
                 f"this crystal structure:\n{proposal}\nA forward STEM "
                 f"simulation of the proposal does not fully agree with the "
                 f"image. Generate the corrected atomic structure description "
                 f"with lattice lengths, angles, coordinates, and atom types. "
                 f"Also predict the Miller index.")
        recs.append({"id": r["id"], "image": path, "question": q,
                     "answer": format_answer(lat, ang, atoms), "source": "correction"})
rng.shuffle(recs)
with open(os.path.join(args.out, "train.jsonl"), "w") as f:
    for r in recs:
        f.write(json.dumps(r) + "\n")
print("train records", len(recs))
