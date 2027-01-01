"""Rebuild the RadarAI site-based heat capacity predictions from public inputs."""

import argparse
from collections import Counter
import csv
from hashlib import sha256
from io import BytesIO, StringIO
import json
from math import gcd
import os
from pathlib import Path
import re
import time
from urllib.request import Request, urlopen
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

for variable in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ[variable] = "1"

# BLAS settings must be in place before NumPy is imported.
import numpy as np  # noqa: E402
from thermal import optimize, site_features, structure  # noqa: E402

SOURCE = "https://ndownloader.figshare.com/files/38521619"
SOURCE_SHA = "d4c64660e9e1fa45c82bd8868a96ec10162195eed69636445972c05550d8d0d6"
BENCHMARK = "dft_3d_ph_heat_capacity.json"
SPLIT = (
    "https://raw.githubusercontent.com/atomgptlab/jarvis_leaderboard/"
    "2a29d295627b55ce7ba6813f0855582e582a38a8/jarvis_leaderboard/benchmarks/"
    "AI/SinglePropertyPrediction/" + BENCHMARK + ".zip"
)
SPLIT_SHA = "b521d42eb722ea82f2dc4ec7e9aee84cb848b9e0eefb65c634c6c16797216ab7"
CSV_NAME = "AI-SinglePropertyPrediction-ph_heat_capacity-dft_3d-test-mae.csv"
PARAMETERS = (
    dict(seed=31),
    dict(seed=211, plain=True, width=(96, 48), lr=0.0024, power=0.9, epochs=105),
    dict(seed=131, width=(72, 48, 32), lr=0.0028, power=0.8, epochs=125),
)


def verified(path, url, expected):
    if path is None:
        with urlopen(
            Request(url, headers={"User-Agent": "RadarAI-thermal/1.0"}), timeout=120
        ) as response:
            blob = response.read(42000000)
    else:
        blob = path.read_bytes()
    if sha256(blob).hexdigest() != expected:
        raise ValueError("Public input digest failed: " + url)
    return ZipFile(BytesIO(blob))


def split_ids(path, validate):
    # The benchmark file has three flat ID maps. Parse only the permitted
    # labels. ID extraction skips values in both held-out maps.
    with verified(path, SPLIT, SPLIT_SHA) as archive:
        raw = archive.read(BENCHMARK)

    def partition(tag):
        return re.search(rb'"' + tag + rb'"\s*:\s*(\{[^{}]*\})', raw).group(1)

    def keys(body):
        return [key.decode("ascii") for key in re.findall(rb'"(JVASP-\d+)"\s*:', body)]

    training = json.loads(partition(b"train"))
    validation = keys(partition(b"val"))
    test = keys(partition(b"test"))
    assert (len(training), len(validation), len(test)) == (9644, 1205, 1205)
    assert len(set(training).union(validation, test)) == 12054
    actual = json.loads(partition(b"val")) if validate else None
    return training, validation, test, actual


def chunks(stream):
    # The checksum pins the source layout. Hold at most one partial record
    # between reads. Only the crystal ID and four structural keys are decoded.
    delim = b'{"jid": "'
    buf = b""
    while block := stream.read(1 << 20):
        parts = (buf + block).split(delim)
        buf = parts.pop()
        yield from parts
    yield buf


def crystals(path, wanted):
    decoder = json.JSONDecoder()
    materials = {}
    with verified(path, SOURCE, SOURCE_SHA) as archive:
        with archive.open("jdft_3d-12-12-2022.json") as stream:
            for record in chunks(stream):
                jid = record.partition(b'"')[0].decode("ascii")
                if jid not in wanted:
                    continue
                start = record.index(b'"atoms": {')
                atoms = record[start:].split(b"}", 1)[0].decode("utf-8")

                def field(name):
                    token = '"' + name + '": '
                    return decoder.raw_decode(atoms, atoms.index(token) + len(token))[0]

                materials[jid] = dict(
                    elements=field("elements"),
                    lattice=field("lattice_mat"),
                    coords=field("coords"),
                    cartesian=field("cartesian"),
                )
    assert set(materials) == wanted
    return materials


def formula(item):
    counts = Counter(item["elements"])
    common = gcd(*counts.values())
    return tuple(sorted((element, n // common) for element, n in counts.items()))


def design(materials, formulas, keys):
    env = [structure(materials[jid]) for jid in keys]
    z, j, d, u = [np.concatenate(channel) for channel in zip(*env)]
    site = np.repeat(np.arange(len(keys)), [len(row[0]) for row in env])
    n0 = np.array([sum(n for _, n in formulas[jid]) for jid in keys], dtype=float)
    f = site_features(z, j, d.astype("f4"), u.astype("f4"))
    return f, site, n0


def save(path, keys, pred):
    path.mkdir(parents=True, exist_ok=True)
    data = StringIO()
    writer = csv.writer(data, lineterminator="\n")
    writer.writerow(["id", "prediction"])
    for jid, value in zip(keys, pred, strict=True):
        writer.writerow([jid, f"{value:.8f}"])
    member = ZipInfo(CSV_NAME, date_time=(2026, 1, 1, 0, 0, 0))
    member.compress_type = ZIP_DEFLATED
    dest = path / (CSV_NAME + ".zip")
    with ZipFile(dest, "w") as archive:
        archive.writestr(member, data.getvalue().encode("ascii"))
    return sha256(dest.read_bytes()).hexdigest()


def run(source, split, output, validate):
    start = time.monotonic()
    training, validation, test, actual = split_ids(split, validate)
    materials = crystals(source, set(training).union(validation, test))
    formulas = {jid: formula(item) for jid, item in materials.items()}
    reserved = {formulas[jid] for jid in validation + test}
    test_formulas = {formulas[jid] for jid in test}
    # A conservative filter removes even different crystal polymorphs
    # with identical stoichiometry across partitions.
    tr = [jid for jid in training if formulas[jid] not in reserved]
    va = [jid for jid in validation if formulas[jid] not in test_formulas]
    assert (len(tr), len(va)) == (8447, 1116)
    query = va if validate else test
    assert not {formulas[jid] for jid in tr}.intersection(
        formulas[jid] for jid in query
    )
    print("Training crystals", len(tr), "prediction count", len(query), flush=True)
    f, site, n0 = design(materials, formulas, tr + query)
    ready = time.monotonic()
    print("Built features", f.shape, "seconds", round(ready - start, 3), flush=True)
    y = np.array([training[jid] for jid in tr], dtype=float)
    train_index = np.arange(len(tr))
    query_index = np.arange(len(query)) + len(tr)
    predictions = []
    for options in PARAMETERS:
        p = optimize(f, site, n0, y, train_index, query_index, **options)
        assert np.isfinite(p).all()
        predictions.append(p.astype(float))
        print(
            "Finished seed",
            options["seed"],
            "seconds",
            round(time.monotonic() - start, 3),
            flush=True,
        )
    pred = np.mean(predictions, axis=0)
    if validate:
        val_mae = np.mean(np.abs(pred - [actual[jid] for jid in va]))
        print("Validation MAE", round(float(val_mae), 8), flush=True)
    else:
        print("Archive SHA256", save(output, query, pred), flush=True)
    finish = time.monotonic()
    print(
        "Model seconds",
        round(finish - ready, 3),
        "overall seconds",
        round(finish - start, 3),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", type=Path, help="Local copy of the pinned JARVIS-DFT archive"
    )
    parser.add_argument(
        "--split", type=Path, help="Local copy of the pinned benchmark archive"
    )
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument(
        "--validate",
        action="store_true",
        help="Run the separate development check only",
    )
    run(**vars(parser.parse_args()))
