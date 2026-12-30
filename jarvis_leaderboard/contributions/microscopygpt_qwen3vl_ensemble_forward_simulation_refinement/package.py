"""Build leaderboard files from refined_test.jsonl.
Strategy choices: best_sim (unedited generated candidate), top10_weighted
(simulation weighted lattice, medoid atoms), scale_grid (forward simulation
refined lattice, disclose in submission)."""
import argparse, csv, io, json, os, sys, zipfile
sys.path.insert(0, "../phase3_generative")
from ensemble_package import to_poscar

ap = argparse.ArgumentParser()
ap.add_argument("--input", default="refined_test.jsonl")
ap.add_argument("--strategy", default="top10_weighted",
                choices=["best_sim", "top10_weighted", "scale_grid", "prior_lam01", "weighted_prior"])
ap.add_argument("--out", default="contribution_refinement")
args = ap.parse_args()
rows = [json.loads(l) for l in open(args.input)]
assert len(rows) == 352, len(rows)
assert len({r["id"] for r in rows}) == 352
props = ["a", "b", "c", "alpha", "beta", "gamma"]
vals = {p: [] for p in props}
poscars = []
for r in rows:
    if args.strategy == "weighted_prior":
        import numpy as np
        scores = np.array(r["cand_scores"]) - 0.15 * np.abs(np.array(r["cand_a"]) - r["prior_a"])
        w = np.exp((scores - scores.max()) / 0.015)
        lat, ang = list(r["weighted_lat"]), r["weighted_ang"]
        lat[0] = float(0.8 * np.sum(w * np.array(r["cand_a"])) / np.sum(w) + 0.2 * r["prior_a"])
    elif args.strategy == "prior_lam01":
        lat, ang = list(r["weighted_lat"]), r["weighted_ang"]
        lat[0] = r["preds"]["prior_lam01", "weighted_prior"]
    elif args.strategy == "top10_weighted":
        lat, ang = r["weighted_lat"], r["weighted_ang"]
    elif args.strategy == "scale_grid":
        lat, ang = r["chosen_lat"], r["chosen_ang"]
    else:
        lat, ang = r["chosen_lat"], r["chosen_ang"]
    for p, v in zip(props, list(lat) + list(ang)):
        vals[p].append(float(v))
    poscars.append(to_poscar(list(lat), list(ang), [tuple(a) for a in r["chosen_atoms"]]))
os.makedirs(args.out, exist_ok=True)
for p in props:
    fname = f"AI-AtomGen-stem_{p}-c2db-test-mae.csv"
    buf = io.StringIO(); w = csv.writer(buf); w.writerow(["id", "prediction"])
    for r, v in zip(rows, vals[p]):
        w.writerow([r["id"], f"{v:.6f}"])
    with zipfile.ZipFile(os.path.join(args.out, fname + ".zip"), "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(fname, buf.getvalue())
fname = "AI-AtomGen-stem-c2db-test-rmse.csv"
buf = io.StringIO(); w = csv.writer(buf); w.writerow(["id", "prediction"])
for r, pos in zip(rows, poscars):
    w.writerow([r["id"], pos])
with zipfile.ZipFile(os.path.join(args.out, fname + ".zip"), "w", zipfile.ZIP_DEFLATED) as z:
    z.writestr(fname, buf.getvalue())
print("wrote", args.out, "strategy", args.strategy, "rows", len(rows))
