"""Build the AmorphousMat structure benchmark and generative contributions.

Benchmark: benchmarks/AI/AtomGen/amorphmat_structure.json.zip, the aff80
split (13,058 train / 736 val / 703 test; JVASP-7565 left out) with each
ALIGNN-FF melt-quench glass stored as a POSCAR string (newlines escaped
as in the other AtomGen benchmarks).

Contributions (per model, 703 test glasses):
  AI-AtomGen-structure-amorphmat-test-ccrmsd.csv.zip  generated POSCARs
  AI-AtomGen-density-amorphmat-test-mae.csv.zip       generated densities

ALIGNN-Inverse gets only the structure file (its density entry exists).

Usage: python build_structure_bench.py DATA_DIR LEADERBOARD_DIR
DATA_DIR holds aff80_{train,val,test}.json, the AtomGPT-Inverse
eval_{e1,xtal,xtalm}_full.json files and, for ALIGNN-Inverse,
csp_eval_test_regen.json (eval_csp.py, seed 0, guidance 2.0; generated
atoms follow the element order of the test record).
"""

import io
import json
import os
import re
import sys
import zipfile

import numpy as np

from jarvis.core.atoms import Atoms
from jarvis.core.lattice import Lattice
from jarvis.io.vasp.inputs import Poscar

# HS (JVASP-7565): its reference glass has a density of 0.006 g/cm3 (the
# melt-quench vaporised), so it is not a usable structure reference; the
# paper's ccRMSD excludes it as well. Also dropped from amorphmat_density.
STRUCT_EXCLUDE = {"JVASP-7565"}

data_dir, lb_dir = sys.argv[1:3]
lb = os.path.join(lb_dir, "jarvis_leaderboard")

LLM_MODELS = {
    "atomgpt_inverse_qwen3_4b_amorphmat": (
        "eval_e1_full.json",
        "AtomGPT-Inverse (Qwen3-4B), formula + density prompt",
    ),
    "atomgpt_inverse_x_qwen3_4b_amorphmat": (
        "eval_xtal_full.json",
        "AtomGPT-Inverse-X (Qwen3-4B), crystal + supercell prompt",
    ),
    "atomgpt_inverse_x_mistral_7b_amorphmat": (
        "eval_xtalm_full.json",
        "AtomGPT-Inverse-X (Mistral-7B), crystal + supercell prompt",
    ),
}


def poscar_str(atoms):
    txt = Poscar(atoms, comment="System").to_string()
    return txt.replace("\n", "\\n")


def atoms_from_split(r):
    return Atoms(
        lattice_mat=r["lattice_mat"],
        coords=r["frac_coords"],
        elements=r["elements"],
        cartesian=False,
    )


def atoms_from_llm(text):
    """Parse the LLM text format: abc, angles, then 'El x y z' lines."""
    lines = [x.strip() for x in text.strip().splitlines() if x.strip()]
    abc = [float(x) for x in lines[0].split()[:3]]
    ang = [float(x) for x in lines[1].split()[:3]]
    els, xyz = [], []
    for ln in lines[2:]:
        p = ln.split()
        if len(p) >= 4 and re.match(r"^[A-Z][a-z]?$", p[0]):
            try:
                xyz.append([float(v) % 1.0 for v in p[1:4]])
                els.append(p[0])
            except ValueError:
                pass
    if not els:
        raise ValueError("no atoms")
    lat = Lattice.from_parameters(*abc, *ang).matrix
    return Atoms(lattice_mat=lat, coords=xyz, elements=els, cartesian=False)


def write_zip(path, name, text):
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(name, text)


# benchmark
splits = {}
for sp in ("train", "val", "test"):
    recs = json.load(open(os.path.join(data_dir, f"aff80_{sp}.json")))
    splits[sp] = {
        r["material_id"]: poscar_str(atoms_from_split(r))
        for r in recs
        if r["material_id"] not in STRUCT_EXCLUDE
    }
bench = os.path.join(lb, "benchmarks/AI/AtomGen/amorphmat_structure.json.zip")
write_zip(bench, "amorphmat_structure.json", json.dumps(splits))
print(
    "benchmark", {k: len(v) for k, v in splits.items()}, os.path.getsize(bench)
)

test_ids = [
    r["material_id"]
    for r in json.load(open(os.path.join(data_dir, "aff80_test.json")))
]
train = json.load(open(os.path.join(data_dir, "aff80_train.json")))
rho_fallback = float(np.mean([float(r["target"]) for r in train]))
den_ref = json.loads(
    zipfile.ZipFile(
        os.path.join(lb, "benchmarks/AI/AtomGen/amorphmat_density.json.zip")
    ).read("amorphmat_density.json")
)["test"]

for cdir, (fname, model_name) in LLM_MODELS.items():
    rows = {
        r["id"]: r
        for r in json.load(open(os.path.join(data_dir, fname)))["rows"]
    }
    s_csv = io.StringIO()
    d_csv = io.StringIO()
    s_csv.write("id,target,prediction\n")
    d_csv.write("id,target,prediction\n")
    n_fail = 0
    for i in test_ids:
        r = rows[i]
        pred, rho = "", None
        if r.get("ok"):
            try:
                pred = poscar_str(atoms_from_llm(r["gen"]))
                rho = float(r["rho_gen"])
            except Exception:
                pred, rho = "", None
        if rho is None:
            n_fail += 1
            rho = rho_fallback
        if i in splits["test"]:
            s_csv.write(f"{i},{splits['test'][i]},{pred}\n")
        if i not in STRUCT_EXCLUDE:
            d_csv.write(f"{i},{den_ref[i]},{round(rho, 4)}\n")
    out = os.path.join(lb, "contributions", cdir)
    os.makedirs(out, exist_ok=True)
    for kind, buf, metric in (
        ("structure", s_csv, "ccrmsd"),
        ("density", d_csv, "mae"),
    ):
        base = f"AI-AtomGen-{kind}-amorphmat-test-{metric}.csv"
        write_zip(os.path.join(out, base + ".zip"), base, buf.getvalue())
    print(
        cdir,
        "failed/unparsed:",
        n_fail,
        "fallback rho",
        round(rho_fallback, 4),
    )


# ALIGNN-Inverse (structure only; elements follow the test record order)
csp_path = os.path.join(data_dir, "csp_eval_test_regen.json")
if os.path.exists(csp_path):
    test_recs = {
        r["material_id"]: r
        for r in json.load(open(os.path.join(data_dir, "aff80_test.json")))
    }
    csp = {r["id"]: r for r in json.load(open(csp_path))["rows"]}
    buf = io.StringIO()
    buf.write("id,target,prediction\n")
    n_fail = 0
    for i in test_ids:
        if i not in splits["test"]:
            continue
        r, pred = csp.get(i), ""
        if r is not None and r.get("ok"):
            try:
                at = Atoms(
                    lattice_mat=r["lattice"],
                    coords=r["frac"],
                    elements=test_recs[i]["elements"],
                    cartesian=False,
                )
                pred = poscar_str(at)
            except Exception:
                pred = ""
        n_fail += pred == ""
        buf.write(f"{i},{splits['test'][i]},{pred}\n")
    out = os.path.join(lb, "contributions", "alignn_inverse_amorphmat")
    base = "AI-AtomGen-structure-amorphmat-test-ccrmsd.csv"
    write_zip(os.path.join(out, base + ".zip"), base, buf.getvalue())
    print("alignn_inverse_amorphmat structure, failed:", n_fail)
