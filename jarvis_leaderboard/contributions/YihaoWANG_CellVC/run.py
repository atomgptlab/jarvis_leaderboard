"""Reproduce Cell-VC on JARVIS-Leaderboard.

Run "bash run.sh" for a NumPy-only replay. With SciPy also installed,
"bash run.sh --refit" additionally checks calibration from the fitting IDs.
The optional calibration optimizer may vary slightly with the BLAS backend.
Set CELLVC_DATA to a directory of the public zip archives for offline use.
"""

import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
from time import perf_counter
from urllib.request import urlopen
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import halide
import mx
import numpy as np
from coreg import estimate, posterior

HERE = Path(__file__).resolve().parent
PIN = "2a29d295627b55ce7ba6813f0855582e582a38a8"
BASE = (
    "https://raw.githubusercontent.com/atomgptlab/jarvis_leaderboard/"
    + PIN
    + "/jarvis_leaderboard/"
)
SPLITS = "benchmarks/AI/SinglePropertyPrediction/"
FILES = {"mxene275": 41266233, "halide_peroskites": 44619562}
SHA = {
    "mxene275": "261da39f7a4a62c3bf84919399bdc74c1b33e84e90733249be1556eaadaa6014",
    "halide_peroskites": "affc51a5acd28d6e6901ec09bbee18efdb4acfb050df82f71c0c5cdf18a3b8f2",
    "mxene275_formation_energy": "cd3e5313e20ab38288e4e1399e8cc0616bee9bf7e9a3520df0b87902871274ce",
    "halide_peroskites_PBE_decomp_energy": "27c460c3750bab00ce98568933613e9a15f0aa0470830bbf637de9f8e6238535",
    "halide_peroskites_HSE_decomp_energy": "4097b12874e6fb37d6502bfab93813cccfadb6aed4e89f77efda1c45131f2cb4",
    "halide_peroskites_Ref_ind": "e8a19b4df06950dc73e6a27d0b8300439e401b325cc029d3509615130c09fac7",
    "halide_peroskites_HSE_gap": "01ec5d27bd56f6723d028a4783dc19eac1a294bb0a3bf58a02bd197d0209ce90",
}


def source(key):
    name = key + ".json.zip"
    cache = os.environ.get("CELLVC_DATA")
    local = HERE.parents[1] / SPLITS / name
    if cache and (Path(cache) / name).is_file():
        raw = (Path(cache) / name).read_bytes()
    elif key not in FILES and local.is_file():
        raw = local.read_bytes()
    else:
        link = (
            "https://ndownloader.figshare.com/files/" + str(FILES[key])
            if key in FILES
            else BASE + SPLITS + name
        )
        with urlopen(link, timeout=60) as response:
            raw = response.read(1000000)
    if hashlib.sha256(raw).hexdigest() != SHA[key]:
        raise ValueError("Source mismatch for " + name)
    with ZipFile(io.BytesIO(raw)) as archive:
        return json.loads(archive.read(key + ".json"))


def predict(dataset, task, fit, test_ids, atoms, models, refit=False):
    train_ids = list(fit)
    ids = train_ids + test_ids
    n = len(train_ids)
    expected = (247, 27) if dataset == "mxene275" else (183, 46)
    if (n, len(test_ids)) != expected or len(set(ids)) != len(ids):
        raise ValueError("Unexpected split")
    formulas = {k: tuple(sorted(atoms[k]["elements"])) for k in ids}
    if {formulas[k] for k in train_ids} & {formulas[k] for k in test_ids}:
        raise ValueError("Matching composition in training and test")
    rows = [atoms[k] for k in ids]
    target = np.array([fit[k] for k in train_ids], float)
    aggregation = []
    for model in models:
        version = model["version"]
        if dataset == "mxene275":
            # Predict cell energy and normalize by cell size.
            grams, scale = mx.combined(rows, version)
            y = target * scale[:n]
        else:
            grams, scale = (
                halide.build(rows, version)
                if version < 3
                else halide.extra(rows, version - 2)
            )
            # Lorentz-Lorenz transform of refractive index times volume.
            mode = int(task == "Ref_ind")
            y = halide.transform(target, scale[:n], mode)
        coef = estimate(grams, y, model["reg"]) if refit else model["coef"]
        yp = posterior(grams, y, coef)
        if dataset == "mxene275":
            values = yp / scale[n:]
        else:
            values = halide.transform(yp, scale[n:], mode, True)
        aggregation.append((values, model["weight"]))
    est = sum(p * w for p, w in aggregation) / sum(w for _, w in aggregation)
    if not np.isfinite(est).all() or len(est) != len(test_ids):
        raise ValueError("Invalid predictions")
    return dict(zip(test_ids, est))


def check_or_write(dataset, task, pred):
    name = f"AI-SinglePropertyPrediction-{task}-{dataset}-test-mae.csv"
    dest = HERE / (name + ".zip")
    if not dest.is_file():
        buf = io.StringIO()
        writer = csv.writer(buf, lineterminator="\n")
        writer.writerow(["id", "prediction"])
        writer.writerows((k, f"{v:.10f}") for k, v in pred.items())
        member = ZipInfo(name)
        member.create_system = 3
        member.external_attr = 0o100644 << 16
        with ZipFile(dest, "x") as out:
            out.writestr(member, buf.getvalue().encode(), ZIP_DEFLATED)
    with ZipFile(dest) as archive:
        if archive.namelist() != [name]:
            raise ValueError("Unexpected CSV archive")
        rows = list(csv.DictReader(io.StringIO(archive.read(name).decode())))
    submitted = {r["id"]: float(r["prediction"]) for r in rows}
    if len(rows) != len(pred) or set(pred) != set(submitted):
        raise ValueError("Missing or duplicate IDs")
    error = max(abs(v - submitted[k]) for k, v in pred.items())
    if not np.isfinite(list(submitted.values())).all() or error > 1e-7:
        raise ValueError(f"Replay mismatch {error:.6g}")
    print(f"{task}, rows {len(submitted)}, replay error {error:.3g}")
    return submitted


def main():
    options = argparse.ArgumentParser(description=__doc__)
    options.add_argument("--refit", action="store_true")
    args = options.parse_args()
    models = json.loads((HERE / "components.json").read_text(encoding="utf8"))
    fields = ["elements", "coords", "lattice_mat", "cartesian"]
    for dataset in FILES:
        # No scalar material properties from the source archive enter fitting.
        atoms = {
            r["id"]: {key: r["atoms"][key] for key in fields} for r in source(dataset)
        }
        for task, variants in models.items():
            if (dataset == "mxene275") != (task == "formation_energy"):
                continue
            split = source(dataset + "_" + task)
            fit = {**split["train"], **split.get("val", {})}
            start = perf_counter()
            inputs = (dataset, task, fit, list(split["test"]), atoms, variants)
            forecasts = predict(*inputs)
            submitted = check_or_write(dataset, task, forecasts)
            if args.refit:
                fresh = predict(*inputs, refit=True)
                diff = max(abs(fresh[k] - v) for k, v in submitted.items())
                print(f"  training replay maximum change {diff:.5g}")
            elapsed = perf_counter() - start
            # Test values are accessed only here, after forecasting.
            mae = np.mean(
                [abs(submitted[k] - float(y)) for k, y in split["test"].items()]
            )
            print(f"  MAE {mae:.10f} ({mae:.4f}), {elapsed:.2f} s", flush=True)


if __name__ == "__main__":
    main()
