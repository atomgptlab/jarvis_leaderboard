"""dft_3d_ph_heat_capacity — Run plan 3, Stage A (label-free structure+composition descriptors, LightGBM).
stage 'val':  fit on TRAIN only, evaluate configs on VAL (selection), write data/hc_selection.json. Never reads test labels.
stage 'test': refit chosen config on TRAIN+VAL, write the leaderboard csv. Does NOT compute a test metric (scored once by
              scripts/score_once.py). Refuses to run unless the val gate (<= 4.6) passed.
Targets tried: raw per-cell value, and per-atom value (y / n_sites) re-multiplied by n_sites (hypothesis from T6 memo)."""
import sys, os, json, zipfile, pickle, time, numpy as np, pandas as pd
sys.path.insert(0, "/home/ubuntu/baku_t6runs/runs/lib")
os.environ.setdefault("CRYS_MD", "0")
import lightgbm as lgb
from pymatgen.core import Structure, Lattice
W = "/home/ubuntu/baku_t6runs"; NJ = int(os.environ.get("NJ", "4")); stage = sys.argv[1]
BENCH = "/home/ubuntu/baku_t6runs/live/dl/dft_3d_ph_heat_capacity.json.zip"
s = json.loads(zipfile.ZipFile(BENCH).read("dft_3d_ph_heat_capacity.json"))
A = pickle.load(open(f"{W}/data/hc_atoms.pkl", "rb"))
def st(a): return Structure(Lattice(a["lattice_mat"]), a["elements"], a["coords"], coords_are_cartesian=a["cartesian"])
parts = ["train", "val", "test"]; ids = [k for p in parts for k in s[p]]
t0 = time.time(); S = [st(A[k]) for k in ids]; print("structures", len(S), round(time.time() - t0), "s", flush=True)
import crys_feats
F = crys_feats.get("dft3d_hc", S, n_jobs=NJ).astype(np.float32); print("features", F.shape, round(time.time() - t0), "s", flush=True)
nat = np.array([len(x) for x in S], float)
cut = np.cumsum([0] + [len(s[p]) for p in parts]); sl = {p: slice(cut[i], cut[i + 1]) for i, p in enumerate(parts)}
lab = lambda p: np.array([float(v) for v in s[p].values()])
CONFIGS = {  # (objective, num_leaves, lr, n_estimators, min_child, colsample)
    "l1_31": ("l1", 31, 0.03, 3000, 10, 0.5), "huber_63": ("huber", 63, 0.03, 3000, 10, 0.5),
    "l2_31": ("l2", 31, 0.03, 3000, 10, 0.5), "l1_15": ("l1", 15, 0.05, 2000, 5, 0.7)}
def model(c, seed=0):
    o, nl, lr, n, mc, cs = CONFIGS[c]
    return lgb.LGBMRegressor(objective=o, num_leaves=nl, learning_rate=lr, n_estimators=n, min_child_samples=mc, subsample=0.8,
                             subsample_freq=1, colsample_bytree=cs, reg_lambda=1.0, n_jobs=NJ, verbose=-1, random_state=seed)
def pred(c, Xtr, ytr, ntr, Xte, nte, mode, seeds=(0,)):
    out = []
    for sd in seeds:
        m = model(c, sd).fit(Xtr, ytr / ntr if mode == "peratom" else ytr)
        p = m.predict(Xte); out.append(p * nte if mode == "peratom" else p)
    return np.mean(out, 0)
if stage == "val":
    ytr, yva = lab("train"), lab("val")
    print("label/atom train: median", np.median(ytr / nat[sl["train"]]), "IQR", np.percentile(ytr / nat[sl["train"]], [25, 75]), flush=True)
    print("VAL mean-baseline MAE", round(np.abs(yva - ytr.mean()).mean(), 4), " n*median(per-atom) MAE",
          round(np.abs(yva - nat[sl["val"]] * np.median(ytr / nat[sl["train"]])).mean(), 4), flush=True)
    res = {}
    for mode in ["peratom", "raw"]:
        for c in CONFIGS:
            p = pred(c, F.values[sl["train"]], ytr, nat[sl["train"]], F.values[sl["val"]], nat[sl["val"]], mode)
            e = np.abs(p - yva); res[f"{mode}|{c}"] = float(e.mean())
            print(f"VAL {mode:8s} {c:9s} MAE {e.mean():.4f}  median {np.median(e):.3f} p90 {np.percentile(e, 90):.2f} max {e.max():.1f}"
                  f"  top10-share {np.sort(e)[-10:].sum() / e.sum():.3f}  {round(time.time() - t0)}s", flush=True)
    best = min(res, key=res.get); mode, c = best.split("|")
    p = pred(c, F.values[sl["train"]], ytr, nat[sl["train"]], F.values[sl["val"]], nat[sl["val"]], mode, seeds=(0, 1, 2))
    mae3 = float(np.abs(p - yva).mean()); print("RESULT VAL best", best, "single", round(res[best], 4), "3-seed", round(mae3, 4), flush=True)
    sel = dict(best=best, val_mae_single=res[best], val_mae_3seed=mae3, all=res, gate=4.6, gate_pass=bool(mae3 <= 4.6),
               n_features=int(F.shape[1]), time=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    json.dump(sel, open(f"{W}/data/hc_selection.json", "w"), indent=1); print("GATE", "PASS" if sel["gate_pass"] else "FAIL", flush=True)
else:
    sel = json.load(open(f"{W}/data/hc_selection.json")); assert sel["gate_pass"], "val gate failed: no test prediction"
    mode, c = sel["best"].split("|"); tv = np.r_[np.arange(*sl["train"].indices(len(ids))), np.arange(*sl["val"].indices(len(ids)))]
    p = pred(c, F.values[tv], np.r_[lab("train"), lab("val")], nat[tv], F.values[sl["test"]], nat[sl["test"]], mode, seeds=(0, 1, 2))
    os.makedirs(f"{W}/out/dft_3d_ph_heat_capacity", exist_ok=True)
    out = f"{W}/out/dft_3d_ph_heat_capacity/AI-SinglePropertyPrediction-ph_heat_capacity-dft_3d-test-mae.csv"
    with open(out, "w") as f:
        f.write("id,prediction\n"); [f.write(f"{k},{v:.6f}\n") for k, v in zip(s["test"].keys(), p)]
    print("WROTE", out, len(p), flush=True)
