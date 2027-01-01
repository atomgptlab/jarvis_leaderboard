"""Predict the magnetic moment of Cr-based layered tellurides by formula."""

import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
from io import BytesIO, StringIO
import math
from pathlib import Path
import random
import re
import time
from urllib.request import Request, urlopen
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

SOURCE = "https://ndownloader.figshare.com/files/40720004"
SOURCE_SHA = "34dbcc45d81146f4f24d8ddf57b609aa665bc8abbc70f775f280c28267c72c76"
BENCHMARK = "mag2d_chem_magnetic_moment.json"
SPLIT = (
    "https://raw.githubusercontent.com/atomgptlab/jarvis_leaderboard/"
    "2a29d295627b55ce7ba6813f0855582e582a38a8/jarvis_leaderboard/benchmarks/"
    "AI/SinglePropertyPrediction/" + BENCHMARK + ".zip"
)
SPLIT_SHA = "28336c72961e809c83993b294a281db92f1501a016a56f20edb9ed38d6aad3e4"
CSV_NAME = "AI-SinglePropertyPrediction-magnetic_moment-mag2d_chem-test-mae.csv"

D_ROWS = (
    "Sc Ti V Cr Mn Fe Co Ni Cu Zn",
    "Y Zr Nb Mo Tc Ru Rh Pd Ag Cd",
    "La Hf Ta W Re Os Ir Pt Au Hg",
)
P_ROWS = (
    "B C N O F",
    "Al Si P S Cl",
    "Ga Ge As Se Br",
    "In Sn Sb Te I",
    "Tl Pb Bi Po At",
)
TRANSITION = {
    e: (p, g) for p, row in enumerate(D_ROWS, 4) for g, e in enumerate(row.split(), 3)
}
MAIN_GROUP = {
    e: (p, g) for p, row in enumerate(P_ROWS, 2) for g, e in enumerate(row.split(), 13)
}


def verified(path, url, expected, member):
    if path is None:
        with urlopen(
            Request(url, headers={"User-Agent": "RadarAI-magnetic/1.0"}), timeout=45
        ) as r:
            data = r.read(100000)
    else:
        data = path.read_bytes()
    if sha256(data).hexdigest() != expected:
        raise ValueError("Input hash mismatch for " + url)
    with ZipFile(BytesIO(data)) as z:
        return z.read(member)


def composition(formula):
    if not re.fullmatch(r"([A-Z][a-z]?\d*)+", formula):
        raise ValueError("Unsupported formula")
    counts = Counter()
    for atom, n in re.findall(r"([A-Z][a-z]?)(\d*)", formula):
        counts[atom] += int(n or 1)
    factor = math.gcd(*counts.values())
    return tuple(sorted((e, n // factor) for e, n in counts.items()))


def isolate(source, split):
    raw = verified(source, SOURCE, SOURCE_SHA, "mag2d_chem.json")
    benchmark = verified(split, SPLIT, SPLIT_SHA, BENCHMARK)

    def field(key):
        return re.search(rb'"' + key + rb'"\s*:\s*(\{[^{}]*\})', benchmark).group(1)

    # The test map is used only for its keys.
    train, test = [re.findall(rb'"(\d+)"\s*:', field(k)) for k in (b"train", b"test")]
    assert len(train) == len(set(train)) == 180 and len(test) == len(set(test)) == 46
    assert not set(train).intersection(test)
    formulas = {}
    for record in re.findall(rb"\{[^{}]*\}", raw):
        key = re.search(rb'"id"\s*:\s*(\d+)', record).group(1)
        formula = re.search(rb'"formula"\s*:\s*"([^"]+)"', record).group(1)
        formulas[key] = composition(formula.decode("ascii"))
    assert set(formulas) == set(train + test)
    held = {formulas[k] for k in test}
    kept = {k for k in train if formulas[k] not in held}
    assert len(kept) == 179 and len(held) == 45
    target = {
        k: float(v)
        for k, v in re.findall(rb'"(\d+)"\s*:\s*([-+.\deE]+)', field(b"train"))
        if k in kept
    }
    assert set(target) == kept
    rows = sorted((encode(formulas[k]), target[k]) for k in kept)
    assert len(set(formulas[k] for k in kept)) == 178
    return rows, [(k.decode("ascii"), formulas[k]) for k in test]


def encode(formula):
    # Work in the unit Cr M X Y Te6, with interchangeable X and Y.
    c = Counter(dict(formula))
    assert c["Te"] and 6 % c["Te"] == 0 and c["Cr"] > 0
    c = Counter({k: n * (6 // c["Te"]) for k, n in c.items()})
    c -= Counter({"Te": 6, "Cr": 1})
    (metal,) = [e for e in c.elements() if e in TRANSITION]
    c[metal] -= 1
    x, y = sorted(MAIN_GROUP[e] for e in c.elements())
    period, group = TRANSITION[metal]
    return period, group, x[1] + y[1] - 28, x[0], y[0], abs(x[1] - y[1])


def smooth(pairs):
    # Take a weighted median, then a weighted mean clipped around it.
    total = sum(w for _, w in pairs)
    acc = 0.0
    for value, weight in sorted(pairs):
        acc += weight
        if acc + 1.0e-12 >= 0.5 * total:
            return (
                value
                + sum(w * max(-0.22, min(0.22, v - value)) for v, w in pairs) / total
            )
    raise ValueError("No neighbors")


def fit(rows):
    bins = defaultdict(list)
    for code, y in rows:
        bins[code[:3]].append((code, y))
    return bins


def predict(bins, x):
    def local(key):
        pairs = []
        for other, y in bins[key]:
            d = abs(x[3] - other[3]) + abs(x[4] - other[4]) + 0.4 * abs(x[5] - other[5])
            pairs.append((y, math.exp(-0.5 * d)))
        return smooth(pairs)

    if x[:3] in bins:
        return local(x[:3])
    # When a bin is absent, borrow from nearby transition metals
    # with the same total p-block valence.
    candidates = [k for k in bins if k[2] == x[2]] or list(bins)
    pairs = []
    for k in candidates:
        d = 0.9 * abs(k[0] - x[0]) + 2.2 * abs(k[1] - x[1]) + 2 * abs(k[2] - x[2])
        pairs.append((local(k), math.exp(-d)))
    return smooth(pairs)


def validate(rows):
    groups = sorted(set(x for x, y in rows))
    assert len(groups) == 177
    errors = []
    for seed in (13, 22, 31, 40, 49, 58, 67):
        order = groups.copy()
        random.Random(seed).shuffle(order)
        fold_by_key = {k: i % 5 for i, k in enumerate(order)}
        err = []
        for fold in range(5):
            bins = fit([(x, y) for x, y in rows if fold_by_key[x] != fold])
            err.extend(
                abs(y - predict(bins, x)) for x, y in rows if fold_by_key[x] == fold
            )
        assert len(err) == len(rows)
        errors.append(math.fsum(err) / len(rows))
    print("Five-fold MAEs", *[round(v, 8) for v in errors])
    print("Validation MAE", round(math.fsum(errors) / len(errors), 8))


def save(output, query, bins):
    output.mkdir(parents=True, exist_ok=True)
    buf = StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["id", "prediction"])
    for key, formula in query:
        pred = predict(bins, encode(formula))
        assert math.isfinite(pred)
        writer.writerow([key, format(pred, ".12f")])
    dest = output / (CSV_NAME + ".zip")
    member = ZipInfo(CSV_NAME, date_time=(2026, 1, 1, 0, 0, 0))
    member.compress_type = ZIP_DEFLATED
    with ZipFile(dest, "w") as z:
        z.writestr(member, buf.getvalue().encode("ascii"))
    print("Archive SHA256", sha256(dest.read_bytes()).hexdigest())


def run(args):
    start = time.monotonic()
    rows, query = isolate(args.source, args.split)
    print("Training rows", len(rows))
    if args.validate:
        validate(rows)
    else:
        save(args.output, query, fit(rows))
    print("Elapsed seconds", round(time.monotonic() - start, 6))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path)
    p.add_argument("--split", type=Path)
    p.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    p.add_argument("--validate", action="store_true")
    run(p.parse_args())
