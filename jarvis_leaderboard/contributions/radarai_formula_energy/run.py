"""Rebuild the RadarAI SSUB formula-energy predictions from pinned public inputs."""

import argparse
import csv
from hashlib import sha256
from io import BytesIO, StringIO
import os
from pathlib import Path
import re
import time
from urllib.request import Request, urlopen
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

for key in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[key] = "1"
import numpy as np  # noqa: E402
from energy import counts, predict, read_table  # noqa: E402

SOURCE = "https://ndownloader.figshare.com/files/40084921"
SOURCE_SHA = "9f38f43040b174f96a12241f6c512ae1a210cca0ed50baedbeb2aad3e65eb7c8"
BENCHMARK = "ssub_formula_energy.json"
SPLIT = (
    "https://raw.githubusercontent.com/atomgptlab/jarvis_leaderboard/"
    "2a29d295627b55ce7ba6813f0855582e582a38a8/jarvis_leaderboard/benchmarks/"
    "AI/SinglePropertyPrediction/" + BENCHMARK + ".zip"
)
SPLIT_SHA = "516e0b1dede56bec2ef029621d367ac5fb0afef76e415e0c55ad8d375f1090ac"
TABLE = "https://pubchem.ncbi.nlm.nih.gov/rest/pug/periodictable/CSV"
TABLE_SHA = "8180771620bba1dcef912a54b081f244aaa33d37949242ebd6442d34362ba1e9"
CSV_NAME = "AI-SinglePropertyPrediction-formula_energy-ssub-test-mae.csv"


def verified(path, url, expected, member=None):
    if path is None:
        with urlopen(
            Request(url, headers={"User-Agent": "RadarAI-formula/1.0"}), timeout=45
        ) as r:
            data = r.read(250000)
    else:
        data = path.read_bytes()
    if sha256(data).hexdigest() != expected:
        raise ValueError("Input hash mismatch for " + url)
    if not member:
        return data
    with ZipFile(BytesIO(data)) as z:
        return z.read(member)


def isolate(source, split):
    raw = verified(source, SOURCE, SOURCE_SHA, "ssub.json")
    benchmark = verified(split, SPLIT, SPLIT_SHA, BENCHMARK)

    def field(k):
        return re.search(rb'"' + k + rb'"\s*:\s*(\{[^{}]*\})', benchmark).group(1)

    train, test = [re.findall(rb'"(\d+)"\s*:', field(k)) for k in (b"train", b"test")]
    assert len(train) == len(set(train)) == 1381 and len(test) == len(set(test)) == 345
    assert not set(train).intersection(test)
    formulas = {}
    for row in re.findall(rb"\{[^{}]*\}", raw):
        key = re.search(rb'"id"\s*:\s*(\d+)', row).group(1)
        formula = re.search(rb'"formula"\s*:\s*"([^"]+)"', row).group(1)
        formulas[key] = formula.decode("ascii")
    assert len(formulas) == 1727 and set(train + test) <= formulas.keys()
    assert len({counts(formulas[k]) for k in train + test}) == 1726
    labels = {
        k: float(v)
        for k, v in re.findall(rb'"(\d+)"\s*:\s*([-+.\deE]+)', field(b"train"))
    }
    assert set(labels) == set(train)
    ordered = sorted(train, key=formulas.get)
    return (
        [formulas[k] for k in ordered],
        np.array([labels[k] for k in ordered]),
        [(k.decode("ascii"), formulas[k]) for k in test],
    )


def save(output, query, pred):
    output.mkdir(parents=True, exist_ok=True)
    assert len(pred) == len(query) == 345 and np.isfinite(pred).all()
    buf = StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["id", "prediction"])
    for (key, _), value in zip(query, pred, strict=True):
        writer.writerow([key, format(value, ".10f")])
    dest = output / (CSV_NAME + ".zip")
    member = ZipInfo(CSV_NAME, date_time=(2026, 1, 1, 0, 0, 0))
    member.compress_type = ZIP_DEFLATED
    with ZipFile(dest, "w") as z:
        z.writestr(member, buf.getvalue().encode("ascii"))
    print("Archive SHA256", sha256(dest.read_bytes()).hexdigest())


def run(args):
    start = time.monotonic()
    rows, target, query = isolate(args.source, args.split)
    ref = read_table(verified(args.elements, TABLE, TABLE_SHA))
    print("Training rows", len(rows), flush=True)
    if args.validate:
        predict(rows, target, ref, True)
    else:
        save(
            args.output,
            query,
            predict(rows + [s for k, s in query], target, ref, False),
        )
    print("Elapsed seconds", round(time.monotonic() - start, 5))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path)
    p.add_argument("--split", type=Path)
    p.add_argument("--elements", type=Path)
    p.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    p.add_argument("--validate", action="store_true")
    run(p.parse_args())
