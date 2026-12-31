"""LatticeTrees reproduction on public DFT splits. See run.sh.

The inputs are the official structure archive, Magpie elemental attributes
and the specified training labels. Raw compound properties are never passed
to feature construction. All files are verified before use.
"""

import csv
import hashlib
import io
import json
import os
import time
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np
from atoms3d import entries
from dftfeats import exact_structure, featurize, periodic_table
from dftlearner import enrich, predict

HERE = Path(__file__).resolve().parent
PIN = "2a29d295627b55ce7ba6813f0855582e582a38a8"
REPO = (
    "https://raw.githubusercontent.com/atomgptlab/jarvis_leaderboard/"
    + PIN
    + "/jarvis_leaderboard/"
)
SPLITS = "benchmarks/AI/SinglePropertyPrediction/"
DFT = "https://ndownloader.figshare.com/files/38521619"
ELEMENTS = (
    "https://raw.githubusercontent.com/usnistgov/jarvis/"
    "3b0c9d0f0c15759135de857dbc93e010db01eb29/jarvis/core/magpie.json"
)
SHA = {
    "dft_3d_spillage.json.zip": "495bed4377f32e4495e399920f90a88ac097470e793379b775d14af209c8e36a",
    "dft.zip": "d4c64660e9e1fa45c82bd8868a96ec10162195eed69636445972c05550d8d0d6",
    "magpie.json": "f80221c2af9f41006db195a403cd1a536d79ac829700d41ff50c921e53289dcc",
    "dft_3d_ph_heat_capacity.json.zip": "b521d42eb722ea82f2dc4ec7e9aee84cb848b9e0eefb65c634c6c16797216ab7",
    "dft_3d_encut.json.zip": "1c6a670dc7134eef85abfbd775c7edcc18ddb060fccc2b94acea62af4bb309a3",
    "dft_3d_kpoint_length_unit.json.zip": "35e305fa449118b0c3991c155c866fabb943854563e6df32e0ce393ca9259e78",
}


def load(filename, url, local=None):
    folder = os.environ.get("LATTICETREES_DATA")
    if folder and (Path(folder) / filename).is_file():
        raw = (Path(folder) / filename).read_bytes()
    elif local and local.is_file():
        raw = local.read_bytes()
    else:
        with urlopen(url, timeout=120) as rep:
            raw = rep.read(45000000)
    if hashlib.sha256(raw).hexdigest() != SHA[filename]:
        raise ValueError("Unexpected contents in " + filename)
    return raw


def get_split(task):
    fn = "dft_3d_" + task + ".json.zip"
    data = load(fn, REPO + SPLITS + fn, HERE.parents[1] / SPLITS / fn)
    with ZipFile(io.BytesIO(data)) as arc:
        return json.loads(arc.read(fn[:-4]))


def feature_table(ids, table):
    raw = load("dft.zip", DFT)
    matrix = {}
    structures = {}
    for key, atoms in entries(io.BytesIO(raw)):
        if key not in ids:
            continue
        if key in matrix:
            raise ValueError("Duplicate source ID")
        features = featurize(atoms, table).astype(np.float32)
        if len(features) != 313 or not np.isfinite(features).all():
            raise ValueError("Bad descriptor row")
        matrix[key] = features
        signature = str(exact_structure(atoms)).encode()
        structures[key] = hashlib.sha256(signature).digest()
    if set(matrix) != ids:
        raise ValueError("Incomplete structure archive")
    return matrix, structures


def select(split, matrix, structures):
    # Some published train, validation and test sets overlap. Remove any
    # matching ID, matching rounded input cell, or matching descriptor.
    def signature(k):
        return np.round(matrix[k], 4).tobytes()

    test = list(split["test"])
    fit = dict.fromkeys(list(split["train"]) + list(split["val"]))
    held = {structures[k] for k in test}
    held_features = {signature(k) for k in test}
    train = [
        k
        for k in fit
        if structures[k] not in held and signature(k) not in held_features
    ]
    if set(train) & set(test):
        raise ValueError("Overlapping IDs")
    y = np.array(
        [split["val"][k] if k in split["val"] else split["train"][k] for k in train],
        float,
    )
    x = np.array([matrix[k] for k in train + test])
    print(f"  {len(train)} fit, {len(fit) - len(train)} excluded, {len(test)} test")
    return x, y, test


def forecast(task, split, config, matrix, structures, table):
    x, y, ids = select(split, matrix, structures)
    if config["enrich"]:
        x = enrich(x, table)
    models = [predict(x, y, task, *args) for args in config["variants"]]
    values = np.average(models, axis=0, weights=config["weights"])
    if config["rounding"]:
        grid = np.unique(y)
        values = grid[np.argmin(np.abs(grid[None, :] - values[:, None]), axis=1)]
    if len(values) != len(ids) or not np.isfinite(values).all():
        raise ValueError("Bad prediction")
    return dict(zip(ids, values))


def check_archive(task, pred):
    name = f"AI-SinglePropertyPrediction-{task}-dft_3d-test-mae.csv"
    dest = HERE / (name + ".zip")
    if not dest.exists():
        stream = io.StringIO()
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["id", "prediction"])
        writer.writerows((k, f"{v:.9f}") for k, v in pred.items())
        member = ZipInfo(name)
        member.create_system = 3
        member.external_attr = 0o100644 << 16
        with ZipFile(dest, "x") as archive:
            archive.writestr(member, stream.getvalue().encode(), ZIP_DEFLATED)
    with ZipFile(dest) as archive:
        if archive.namelist() != [name]:
            raise ValueError("Unexpected archive layout")
        rows = list(csv.DictReader(io.StringIO(archive.read(name).decode())))
    saved = {r["id"]: float(r["prediction"]) for r in rows}
    if len(rows) != len(pred) or set(saved) != set(pred):
        raise ValueError("Missing or duplicate ID")
    error = max(abs(saved[k] - v) for k, v in pred.items())
    print(f"  maximum deviation from CSV {error:.4g}", flush=True)
    if not np.isfinite(list(saved.values())).all() or error > 1e-6:
        raise ValueError(
            "Different predictions. Check package versions and CPU environment."
        )
    return saved


def main():
    configs = json.loads((HERE / "parameters.json").read_text(encoding="utf8"))
    splits = {task: get_split(task) for task in configs}
    ids = {
        key for split in splits.values() for subset in split.values() for key in subset
    }
    table = periodic_table(json.loads(load("magpie.json", ELEMENTS)))
    start = time.perf_counter()
    matrix, structures = feature_table(ids, table)
    print(f"{len(matrix)} structures, {time.perf_counter() - start:.2f} s", flush=True)
    forecasts = {}
    for task, cfg in configs.items():
        print(task, flush=True)
        start = time.perf_counter()
        predictions = forecast(task, splits[task], cfg, matrix, structures, table)
        forecasts[task] = check_archive(task, predictions)
        print(f"  fit and replay took {time.perf_counter() - start:.2f} s", flush=True)
    # Consume official test targets only after finishing all forecasts.
    for task, pred in forecasts.items():
        test = splits[task]["test"]
        mae = np.mean([abs(pred[k] - float(v)) for k, v in test.items()])
        print(f"{task}: MAE {mae:.9f} ({mae:.4f})")


if __name__ == "__main__":
    main()
