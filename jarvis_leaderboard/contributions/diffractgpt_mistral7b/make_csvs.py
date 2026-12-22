"""Write the seven JARVIS-Leaderboard dft_3d_diffract contribution files
(AI-AtomGen-diffract*-dft_3d-test-*.csv.zip) from generated structure text.

Each generation ("a b c / alpha beta gamma / Element x y z ...") is parsed
into a jarvis-tools Atoms object; unparseable text becomes a one-atom H
placeholder in a unit cubic cell.  The prediction is the POSCAR string (rmse
file) or the lattice parameter rounded to 4 decimals (mae files); targets
are read from the benchmark files.

    python make_csvs.py --gen gen.json --out .
"""

import argparse
import csv
import io
import json
import os
import zipfile

import numpy as np
from jarvis.core.atoms import Atoms
from jarvis.core.lattice import Lattice
from jarvis.io.vasp.inputs import Poscar

HERE = os.path.dirname(os.path.abspath(__file__))
BENCH = os.path.join(HERE, "..", "..", "benchmarks", "AI", "AtomGen")
PROPS = ["a", "b", "c", "alpha", "beta", "gamma"]


def text2atoms(text):
    text = text.replace("</s>", "").replace("<|endoftext|>", "").strip()
    lines = [x for x in text.split("\n") if x.strip()]
    abc = [float(x) for x in lines[0].split()[:3]]
    ang = [float(x) for x in lines[1].split()[:3]]
    els, xyz = [], []
    for x in lines[2:]:
        t = x.split()
        if len(t) < 4:
            continue
        els.append(t[0])
        xyz.append([float(v) for v in t[1:4]])
    lat = Lattice.from_parameters(*abc, *ang)
    return Atoms(
        lattice_mat=lat.matrix, coords=xyz, elements=els, cartesian=False
    )


def to_atoms(text):
    try:
        at = text2atoms(text)
        assert at.num_atoms > 0
        return at
    except Exception:
        return Atoms(
            lattice_mat=np.eye(3),
            coords=[[0, 0, 0]],
            elements=["H"],
            cartesian=False,
        )


def bench(name):
    z = zipfile.ZipFile(os.path.join(BENCH, f"dft_3d_{name}.json.zip"))
    return json.load(z.open(z.namelist()[0]))["test"]


def write(path, rows):
    s = io.StringIO()
    w = csv.writer(s)
    w.writerow(["id", "target", "prediction"])
    w.writerows(rows)
    name = os.path.basename(path)[:-4]
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(name, s.getvalue())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", required=True)
    ap.add_argument("--out", default=".")
    a = ap.parse_args()
    gen = {r["id"]: r["generated"] for r in json.load(open(a.gen))}
    target = bench("diffract")
    missing = [i for i in target if i not in gen]
    assert not missing, f"{len(missing)} test ids missing, e.g. {missing[:3]}"
    atoms = {i: to_atoms(gen[i]) for i in target}
    rows = []
    for i, t in target.items():
        rows.append((i, t, Poscar(atoms[i]).to_string().replace("\n", "\\n")))
    write(f"{a.out}/AI-AtomGen-diffract-dft_3d-test-rmse.csv.zip", rows)
    for k, p in enumerate(PROPS):
        tgt = bench(f"diffract_{p}")
        rows = []
        for i, t in tgt.items():
            lat = atoms[i].lattice
            v = (list(lat.abc) + list(lat.angles))[k]
            rows.append((i, t, round(v, 4)))
        write(f"{a.out}/AI-AtomGen-diffract_{p}-dft_3d-test-mae.csv.zip", rows)
    print("wrote 7 files for", len(target), "test structures")
