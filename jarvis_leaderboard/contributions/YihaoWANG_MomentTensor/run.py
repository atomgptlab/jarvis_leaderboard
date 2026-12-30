"""Rebuild mlearn potentials and prediction files from the pinned source data."""

from pathlib import Path
import argparse, hashlib, json, time, zipfile
from urllib.request import urlopen
from urllib.error import URLError
import numpy as np
from scipy.linalg import lstsq
from moments import descriptors

HERE = Path(__file__).resolve().parent
ORIGIN = (
    "https://raw.githubusercontent.com/materialyzeai/mlearn/10c427a5480c6281c15c64efaf869b03be04818f/data/"
)
HASHES = json.loads((HERE / "checksums.json").read_text(encoding="utf-8"))
KBAR = 1602.1766208
# Model shape: cutoff, radial count, maximum pair angular rank, and
# radial truncations for the two four-body families, lower radial scale.
METAL = (5.3, 10, 4, 5, 4, 1.35)
COVALENT = (6.0, 11, 5, 7, 7, 1.45)
# One jointly fitted potential per element. Force weight is always 1.
# Values: model shape, energy per atom weight, virial weight, ridge strength.
CONFIG = {
    "Si": (COVALENT, 120.0, 0.05, 1.0e-8),
    "Ge": (COVALENT, 120.0, 0.05, 1.0e-10),
    "Cu": (METAL, 3.0, 0.05, 1.0e-9),
    "Li": (METAL, 100.0, 0.05, 1.0e-9),
    "Ni": (METAL, 30.0, 0.2, 1.0e-9),
    "Mo": (METAL, 100.0, 0.25, 1.0e-9),
}
# The shear order was inferred on training data from force derivatives.
SHEAR_A = ([0, 1, 2, 0, 1, 0], [0, 1, 2, 1, 2, 2])  # xy, yz, xz
SHEAR_B = ([0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2])  # xy, xz, yz
# The benchmark expands the raw six entries into nine slots this way.
FULL = [0, 5, 4, 5, 1, 3, 4, 3, 2]
PROPS = ("energy", "forces", "stresses")


def source(element, split, local):
    key = f"{element}_{split}.json"
    if local:
        payload = (local / key).read_bytes()
    else:
        for attempt in range(3):
            try:
                with urlopen(f"{ORIGIN}{element}/{split}.json", timeout=60) as stream:
                    payload = stream.read()
                break
            except (URLError, TimeoutError):
                if attempt == 2:
                    raise
                time.sleep(2**attempt)
    if hashlib.sha256(payload).hexdigest() != HASHES[key]:
        raise ValueError(f"Unexpected file contents: {key}")
    data = json.loads(payload)
    if split == "test":
        return [entry["structure"] for entry in data]
    return data


def design(st, element):
    pos = np.array([site["xyz"] for site in st["sites"]], dtype=float)
    cell = np.asarray(st["lattice"]["matrix"], dtype=float)
    n = len(pos)
    vol = abs(np.linalg.det(cell))
    d = descriptors(pos, cell, *CONFIG[element][0])
    e = np.r_[1.0, d["Xsum"] / n]
    f = np.zeros((3 * n, len(e)))
    f[:, 1:] = -d["dEdr"].reshape(3 * n, -1)
    v = np.zeros((6, len(e)))
    v[:, 1:] = d["virial"][SHEAR_A if element in {"Li", "Si", "Ge"} else SHEAR_B]
    return n, vol, e, f, v


def train(data, element):
    """Weighted ridge via an augmented, scaled least-squares system."""
    _, we, wv, ridge = CONFIG[element]
    n_obs = sum(7 + 3 * len(entry["structure"]["sites"]) for entry in data)
    offset = 0
    for entry in data:
        n, volume, e, f, v = design(entry["structure"], element)
        if offset == 0:
            m = len(e)
            X = np.zeros((n_obs + m, m), order="F")
            y = np.zeros(n_obs + m)
        output = entry["outputs"]
        X[offset] = we * e
        y[offset] = we * float(output["energy"]) / n
        offset += 1
        X[offset : offset + 3 * n] = f
        y[offset : offset + 3 * n] = np.asarray(output["forces"]).ravel()
        offset += 3 * n
        X[offset : offset + 6] = wv * v
        y[offset : offset + 6] = -wv * volume / KBAR * np.asarray(output["virial_stress"])
        offset += 6
    scale = np.sqrt(np.einsum("ij,ij->j", X, X))
    scale[scale == 0] = 1.0
    X /= scale
    X[n_obs:].flat[:: m + 1] = np.sqrt(ridge)
    coef, _, rank, _ = lstsq(X, y, lapack_driver="gelsy", overwrite_a=True, overwrite_b=True)
    if rank != m:
        raise ArithmeticError(f"Rank deficient augmented system: {element}")
    return coef / scale


def predict(st, element, c):
    n, vol, e, f, v = design(st, element)
    return np.array([(e @ c) * n]), f @ c, (-(v @ c) * KBAR / vol)[FULL]


def write(folder, element, prop, ids, vectors):
    metric = "mae" if prop == "energy" else "multimae"
    name = f"AI-MLFF-{prop}-mlearn_{element}-test-{metric}.csv"
    rows = ["id,prediction"]
    for key, vec in zip(ids, vectors, strict=True):
        if not np.isfinite(vec).all():
            raise ValueError(key)
        rows.append(key + "," + ";".join(f"{val:.10f}" for val in vec))
    info = zipfile.ZipInfo(name, (2026, 12, 30, 0, 0, 0))
    info.compress_type = zipfile.ZIP_DEFLATED
    with zipfile.ZipFile(folder / (name + ".zip"), "w") as z:
        z.writestr(info, "\n".join(rows) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", type=Path, help="Local directory with source JSONs named as in checksums.json"
    )
    parser.add_argument("--out", type=Path, default=HERE)
    parser.add_argument("--elements", nargs="+", choices=CONFIG, default=list(CONFIG))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for element in args.elements:
        training = source(element, "training", args.source)
        start = time.perf_counter()
        coef = train(training, element)
        seconds = time.perf_counter() - start
        structures = source(element, "test", args.source)
        start = time.perf_counter()
        ids = [f"{element}-{len(training) + 1 + i}" for i in range(len(structures))]
        preds = [predict(st, element, coef) for st in structures]
        for prop, vectors in zip(PROPS, zip(*preds), strict=True):
            write(args.out, element, prop, ids, vectors)
        print(
            json.dumps(
                dict(
                    element=element,
                    coefficients=len(coef),
                    training=len(training),
                    test=len(ids),
                    fit_seconds=round(seconds, 4),
                    predict_and_write_seconds=round(time.perf_counter() - start, 4),
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
