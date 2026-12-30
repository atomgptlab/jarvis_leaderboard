"""Rebuild the RadarAI bulk modulus predictions from public inputs."""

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
from features import reference, features  # noqa: E402
from model import predict  # noqa: E402

SOURCE = "https://ndownloader.figshare.com/files/38521619"
SOURCE_SHA = "d4c64660e9e1fa45c82bd8868a96ec10162195eed69636445972c05550d8d0d6"
BENCHMARK = "dft_3d_bulk_modulus_kv.json"
SPLIT = (
    "https://raw.githubusercontent.com/atomgptlab/jarvis_leaderboard/"
    "2a29d295627b55ce7ba6813f0855582e582a38a8/jarvis_leaderboard/benchmarks/"
    "AI/SinglePropertyPrediction/" + BENCHMARK + ".zip"
)
SPLIT_SHA = "5535abd36e95770708fb59404174a0de1b6ff9245ac5714dcffcc1ff57fb7239"
CSV_NAME = "AI-SinglePropertyPrediction-bulk_modulus_kv-dft_3d-test-mae.csv"


PUBCHEM = "https://pubchem.ncbi.nlm.nih.gov/rest/pug/periodictable/CSV"
PUBCHEM_SHA = "8180771620bba1dcef912a54b081f244aaa33d37949242ebd6442d34362ba1e9"


def verified(path, url, expected):
    if path is None:
        with urlopen(
            Request(url, headers={"User-Agent": "RadarAI-SiteBulk/1.0"}), timeout=120
        ) as response:
            blob = response.read(42000000)
    else:
        blob = path.read_bytes()
    if sha256(blob).hexdigest() != expected:
        raise ValueError("Public input digest failed: " + url)
    return blob if url == PUBCHEM else ZipFile(BytesIO(blob))


def split_ids(path):
    # Extract identifiers before selectively decoding training and validation labels.
    with verified(path, SPLIT, SPLIT_SHA) as archive:
        raw = archive.read(BENCHMARK)

    def partition(tag):
        return re.search(rb'"' + tag + rb'"\s*:\s*(\{[^{}]*\})', raw).group(1)

    def ids(tag):
        return [
            k.decode("ascii") for k in re.findall(rb'"(JVASP-\d+)"\s*:', partition(tag))
        ]

    tr, va, te = map(ids, (b"train", b"val", b"test"))
    assert (len(tr), len(va), len(te)) == (15744, 1968, 1968)
    assert len(set(te)) == len(te)

    def labels(tag, allowed):
        keep = set(allowed)
        values = {
            jid.decode("ascii"): float(value)
            for jid, value in re.findall(
                rb'"(JVASP-\d+)"\s*:\s*([-+.eE\d]+)', partition(tag)
            )
            if jid.decode("ascii") in keep
        }
        if set(values) != keep:
            raise ValueError("Missing training or validation values")
        return np.array([values[jid] for jid in allowed])

    return tr, va, te, labels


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


def save(path, keys, pred):
    path.mkdir(parents=True, exist_ok=True)
    if (path / (CSV_NAME + ".zip")).exists():
        raise FileExistsError("Choose a fresh --output directory.")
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


def run(source, split, elements, output, validate):
    start = time.monotonic()
    tr, va, te, labels = split_ids(split)
    table = reference(verified(elements, PUBCHEM, PUBCHEM_SHA))
    materials = crystals(source, set(tr).union(va, te))
    formula_by_id = {k: formula(item) for k, item in materials.items()}
    reserved = {formula_by_id[k] for k in va + te}
    held = {formula_by_id[k] for k in te}
    train = [k for k in tr if formula_by_id[k] not in reserved]
    validation = [k for k in va if formula_by_id[k] not in held]
    assert len(train) == 13274 and len(validation) == 1781
    assert not set(train).intersection(validation + te)
    assert not set(validation).intersection(te)
    query = validation if validate else te
    y = labels(b"train", train)
    print("Training rows", len(train), "prediction rows", len(query), flush=True)
    blocks = features([materials[k] for k in train + query], table)
    ready = time.monotonic()
    print("Feature preparation seconds", round(ready - start, 3), flush=True)
    result = predict(blocks, y)
    assert len(result) == len(query) and np.isfinite(result).all()
    if validate:
        print(
            "Validation MAE",
            round(float(np.mean(abs(labels(b"val", validation) - result))), 8),
            flush=True,
        )
    else:
        print("Archive SHA256", save(output, query, result), flush=True)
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
    parser.add_argument(
        "--elements",
        type=Path,
        help="Local copy of the pinned PubChem periodic table CSV",
    )
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument(
        "--validate",
        action="store_true",
        help="Predict only the held-out development samples",
    )
    run(**vars(parser.parse_args()))
