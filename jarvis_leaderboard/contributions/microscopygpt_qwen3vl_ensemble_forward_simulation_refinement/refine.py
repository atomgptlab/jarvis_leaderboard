"""Score saved generative candidates by forward STEM simulation agreement.

Modes:
  val   fold0 honest validation, answers used only for final scoring
  test  test inputs only parquet, no labels read

Strategies reported:
  median3        coordinatewise median of three greedy models (val) or
                 median over all candidates (test, for reference)
  best_sim       single generated candidate with best simulation agreement
  topk_weighted  simulation weighted mean lattice of top k candidates
  prior_penalised best_sim with penalty for distance from candidate median
  scale_grid     continuous isotropic plus anisotropic lattice scale search
                 around best candidate, maximising simulation agreement.
                 Flagged separately: forward simulation refinement, must
                 be disclosed in submission text.
"""
import argparse, json, os
import numpy as np, pyarrow.parquet as pq
from common import parse_answer
from sim import Scorer, load_image, parse_generated

BASE = "../phase3_generative"
VAL_FILES = ["val_bank32_t06.jsonl", "val_stage2_s8.jsonl",
             "val_stage2_ckpt218_s8.jsonl", "val_32b_v3_greedy.jsonl",
             "val_v2_greedy.jsonl"]
TEST_FILES = ["test_stage2_full_greedy.jsonl", "test_stage2_full_s8.jsonl",
              "test_v2_full_greedy.jsonl", "test_v2_full_s8.jsonl",
              "test_32b_full_greedy.jsonl", "test_32b_full_s8.jsonl",
              "test_v3_8b_full_greedy.jsonl", "test_v3_8b_full_s8.jsonl"]

def load_pool(files):
    pool = {}
    order = []
    for fn in files:
        for line in open(os.path.join(BASE, fn)):
            r = json.loads(line)
            if r["id"] not in pool:
                pool[r["id"]] = []
                order.append(r["id"])
            for g in r["generations"]:
                p = parse_generated(g)
                if p:
                    pool[r["id"]].append(p)
    return order, pool

def weighted(vals, scores, temp=0.02):
    w = np.exp((np.array(scores) - max(scores)) / temp)
    return float(np.sum(w * np.array(vals)) / np.sum(w))

def scale_grid(scorer, lat, ang, atoms):
    best = (scorer.score(lat, ang, atoms)["total"], list(lat), list(ang))
    # coarse then fine isotropic and anisotropic search, gamma small steps
    for scales, anisos, gammas in [
            (np.arange(0.94, 1.061, 0.01), [0.98, 0.99, 1.0, 1.01, 1.02], [-1.0, 0.0, 1.0]),
            (np.arange(0.99, 1.011, 0.002), [0.996, 0.998, 1.0, 1.002, 1.004], [-0.4, 0.0, 0.4]),
            (np.arange(0.998, 1.0021, 0.0005), [0.999, 1.0, 1.001], [0.0])]:
        cur_lat, cur_ang = best[1], best[2]
        for s in scales:
            for an in anisos:
                for dg in gammas:
                    lat2 = [cur_lat[0] * s * an, cur_lat[1] * s / an, cur_lat[2]]
                    ang2 = [cur_ang[0], cur_ang[1], cur_ang[2] + dg]
                    sc = scorer.score(lat2, ang2, atoms)["total"]
                    if sc > best[0]:
                        best = (sc, lat2, ang2)
    return best

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["val", "test"], required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--L", type=float, default=12.92)
    ap.add_argument("--sigma", type=float, default=3.0)
    ap.add_argument("--alpha", type=float, default=1.7)
    ap.add_argument("--scale-grid", action="store_true")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    if args.mode == "val":
        rows = pq.read_table("../train.parquet",
                             columns=["id", "image", "answer"]).to_pylist()
        img = {r["id"]: r["image"]["bytes"] for r in rows}
        truth = {r["id"]: parse_answer(r["answer"]) for r in rows}
        order, pool = load_pool(VAL_FILES)
    else:
        rows = pq.read_table("../test_inputs_only.parquet",
                             columns=["id", "image"]).to_pylist()
        img = {r["id"]: r["image"]["bytes"] for r in rows}
        truth = {}
        order, pool = load_pool(TEST_FILES)
        order = [r["id"] for r in rows]
    if args.limit:
        order = order[args.offset:args.offset+args.limit] if args.limit else order[args.offset:]
    prior_files = ["val_stage2_greedy.jsonl", "val_32b_v3_greedy.jsonl", "val_v2_greedy.jsonl"] if args.mode == "val" else ["test_stage2_full_greedy.jsonl", "test_v2_full_greedy.jsonl", "test_32b_full_greedy.jsonl"]
    _, prior_pool = load_pool(prior_files)
    prior_a = {rid: float(np.median([c[0][0] for c in cs])) for rid, cs in prior_pool.items() if cs}
    out_rows = []
    strat = {k: [] for k in ["median_all", "best_sim", "top5_weighted", "top10_weighted", "prior_penalised", "scale_grid", "blend_best_prior", "prior_lam01", "prior_lam03", "prior_lam1"]}
    oracle = []
    for i, rid in enumerate(order):
        cands = pool.get(rid, [])
        if not cands:
            print("no candidates", rid); continue
        scorer = Scorer(load_image(img[rid]), args.L, args.sigma, args.alpha)
        scores = [scorer.score(lat, ang, atoms)["total"] for lat, ang, atoms in cands]
        order_idx = np.argsort(scores)[::-1]
        a_vals = [c[0][0] for c in cands]
        med_a = float(np.median(a_vals))
        preds = {}
        preds["median_all"] = med_a
        preds["best_sim"] = a_vals[order_idx[0]]
        for k in (5, 10):
            top = order_idx[:k]
            preds[f"top{k}_weighted"] = weighted([a_vals[j] for j in top],
                                                 [scores[j] for j in top])
        pa = prior_a.get(rid, med_a)
        pen = [scores[j] - 0.5 * abs(a_vals[j] - pa) for j in order_idx]
        preds["prior_penalised"] = a_vals[order_idx[int(np.argmax(pen))]]
        preds["median_all"] = pa
        preds["blend_best_prior"] = 0.5 * preds["best_sim"] + 0.5 * pa
        for lam, key in [(0.1, "prior_lam01"), (0.3, "prior_lam03"), (1.0, "prior_lam1")]:
            pen2 = [scores[j] - lam * abs(a_vals[j] - pa) for j in range(len(cands))]
            preds[key] = a_vals[int(np.argmax(pen2))]
        best_cand = cands[order_idx[0]]
        chosen_lat, chosen_ang, chosen_atoms = best_cand
        if args.scale_grid:
            sc, lat2, ang2 = scale_grid(scorer, chosen_lat, chosen_ang, chosen_atoms)
            preds["scale_grid"] = lat2[0]
            chosen_lat, chosen_ang = lat2, ang2
        else:
            preds["scale_grid"] = preds["best_sim"]
        top = order_idx[:10]
        wlat = [weighted([cands[j][0][d] for j in top], [scores[j] for j in top]) for d in range(3)]
        wang = [weighted([cands[j][1][d] for j in top], [scores[j] for j in top]) for d in range(3)]
        rec = {"id": rid, "n_candidates": len(cands), "weighted_lat": wlat, "weighted_ang": wang,
               "best_score": float(max(scores)), "preds": preds,
               "chosen_lat": chosen_lat, "chosen_ang": chosen_ang,
               "chosen_atoms": chosen_atoms, "cand_a": a_vals, "cand_scores": [float(x) for x in scores], "prior_a": pa}
        if rid in truth:
            ta = truth[rid][0][0]
            rec["true_a"] = ta
            oracle.append(min(abs(a - ta) for a in a_vals))
            for k, v in preds.items():
                strat[k].append(abs(v - ta))
        out_rows.append(rec)
        if (i + 1) % 50 == 0:
            msg = f"{i+1}/{len(order)}"
            if strat["best_sim"]:
                msg += " " + " ".join(f"{k}={np.mean(v):.4f}" for k, v in strat.items() if v)
            print(msg, flush=True)
    if strat["best_sim"]:
        print("FINAL", args.mode, "n", len(out_rows))
        for k, v in strat.items():
            if v:
                print(f"{k} MAE {np.mean(v):.4f} medAE {np.median(v):.4f} "
                      f"p90 {np.percentile(v, 90):.4f} max {np.max(v):.4f}")
        print(f"oracle_best_candidate MAE {np.mean(oracle):.4f}")
    out = args.out or f"refined_{args.mode}.jsonl"
    with open(out, "w") as f:
        for r in out_rows:
            f.write(json.dumps(r) + "\n")
    print("wrote", out, len(out_rows))

if __name__ == "__main__":
    main()
