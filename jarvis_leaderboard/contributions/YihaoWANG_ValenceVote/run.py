"""ValenceVote reproduction on public DFT splits. See run.sh.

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
from voter import forecast

HERE = Path(__file__).resolve().parent
PIN = "2a29d295627b55ce7ba6813f0855582e582a38a8"
REPO = (
    "https://raw.githubusercontent.com/atomgptlab/jarvis_leaderboard/"
    + PIN
    + "/jarvis_leaderboard/"
)
SPLITS = "benchmarks/AI/SinglePropertyClass/"
DFT = "https://ndownloader.figshare.com/files/38521619"
ELEMENTS = (
    "https://raw.githubusercontent.com/usnistgov/jarvis/"
    "3b0c9d0f0c15759135de857dbc93e010db01eb29/jarvis/core/magpie.json"
)
SHA = {
    "dft.zip": "d4c64660e9e1fa45c82bd8868a96ec10162195eed69636445972c05550d8d0d6",
    "magpie.json": "f80221c2af9f41006db195a403cd1a536d79ac829700d41ff50c921e53289dcc",
    "dft_3d_mbj_bandgap.json.zip": "4f33586b528b85092f030945c1bd9df5df4752f301bb73dc3e40ae5e7c363aee",
    "dft_3d_optb88vdw_bandgap.json.zip": "06d490bfb03c9326a46281506f28421f8e0f88ce250248751f4eaeae938c7782",
    "dft_3d_p_Seebeck.json.zip": "974811eb5a0f87d9b8075297c0837dce5274458b786fca183a1109766b7034c4",
    "dft_3d_slme.json.zip": "ffa80aa48dedef3deb8a5834b0b9fef74b029263a7e2233efdbba5b23b79c141",
}


def load(filename, url, local=None):
    folder = os.environ.get("VALENCEVOTE_DATA")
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


def check_archive(task, pred):
    name = f"AI-SinglePropertyClass-{task}-dft_3d-test-acc.csv"
    dest = HERE / (name + ".zip")
    if not dest.exists():
        stream = io.StringIO()
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["id", "prediction"])
        writer.writerows((k, str(int(v))) for k, v in pred.items())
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
    if not np.isfinite(list(saved.values())).all() or error != 0:
        raise ValueError(
            "Different predictions. Check package versions and CPU environment."
        )
    return saved


def main():
    configs = json.loads((HERE / "parameters.json").read_text(encoding="utf8"))
    splits = {task: get_split(task) for task in configs}
    wanted = {k for split in splits.values() for part in split.values() for k in part}
    table = periodic_table(json.loads(load("magpie.json", ELEMENTS)))
    start = time.perf_counter()
    matrix, signatures = feature_table(wanted, table)
    ids = list(matrix)
    features = np.asarray([matrix[k] for k in ids])
    digests = [signatures[k] for k in ids]
    print(f"{len(ids)} structures, {time.perf_counter() - start:.2f} s", flush=True)
    predictions = {}
    for task, config in configs.items():
        print(task, flush=True)
        start = time.perf_counter()
        pred = forecast(features, ids, digests, splits[task], table, config)
        predictions[task] = check_archive(task, pred)
        print(f"  fit and replay took {time.perf_counter() - start:.2f} s", flush=True)
    for task, pred in predictions.items():
        target = splits[task]["test"]
        correct = sum(int(target[k]) == v for k, v in pred.items())
        print(
            f"{task}: {correct}/{len(target)} correct, accuracy {correct / len(target):.8f}"
        )


if __name__ == "__main__":
    main()
