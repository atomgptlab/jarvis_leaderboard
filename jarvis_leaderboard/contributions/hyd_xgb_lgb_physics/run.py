"""Generate magnetic classification predictions with the frozen CPU ensemble."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from hashlib import sha256
import json
import lzma
import os
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import ijson
import numpy as np
import xgboost as xgb

import feature_enrich
import spin_features

HERE = Path(__file__).resolve().parent
NAME = "AI-SinglePropertyClass-magmom_oszicar-dft_3d-test-acc.csv"


def test_ids(path):
    """Only use the ordered keys from the test map."""
    ids = []
    with ZipFile(path) as archive:
        name, = [n for n in archive.namelist() if n.endswith(".json")]
        with archive.open(name) as stream:
            for prefix, event, value in ijson.parse(stream):
                if prefix == "test" and event == "map_key":
                    ids.append(str(value))
                elif prefix == "test" and event == "end_map":
                    break
    if len(ids) != 5222 or len(set(ids)) != len(ids):
        raise ValueError("Expected exactly 5,222 unique official test IDs")
    return ids


def row(item):
    jid, atoms, width = item
    pieces = [feature_enrich.featurize_atoms(atoms, jid), spin_features.featurize_atoms(atoms, jid)]
    if width == 858:
        import hopping
        import symmetry
        pieces.extend([hopping.featurize_atoms(atoms, jid), symmetry.featurize_atoms(atoms, jid)])
    return np.concatenate(pieces)


def make_matrix(raw, ids, width, workers):
    atoms = feature_enrich.old_features.read_atoms(raw, set(ids))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        items = ((jid, atoms[jid], width) for jid in ids)
        matrix = np.stack(list(pool.map(row, items, chunksize=32))).astype(np.float32)
    if matrix.shape != (len(ids), width) or not np.isfinite(matrix).all():
        raise ValueError("Invalid feature matrix")
    return matrix


def probability(matrix, config):
    probs = []
    for entry in config["models"]:
        blob = (HERE / entry["file"]).read_bytes()
        if sha256(blob).hexdigest() != entry["sha256"]:
            raise ValueError("Checksum mismatch for " + entry["file"])
        width = entry["features"]
        x = np.ascontiguousarray(matrix[:, :width])
        if entry["family"] == "xgboost":
            booster = xgb.Booster()
            booster.load_model(bytearray(blob))
            booster.set_param({"device": "cpu", "nthread": 8})
            shape = (booster.num_features(), booster.num_boosted_rounds())
            probs.append(booster.inplace_predict(x))
        elif entry["family"] == "lightgbm":
            import lightgbm as lgb
            booster = lgb.Booster(model_str=lzma.decompress(blob).decode("utf-8"))
            shape = (booster.num_feature(), booster.current_iteration())
            probs.append(booster.predict(x, num_threads=8))
        else:
            raise ValueError("Unknown model family")
        if shape != (width, entry["rounds"]):
            raise ValueError("Model dimensions do not match the manifest")
    if len(probs) != 6:
        raise ValueError("Expected three models for each of two families")
    return np.mean(probs, axis=0, dtype=np.float64)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", required=True, type=Path)
    parser.add_argument("--split", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=HERE)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    config = json.loads((HERE / "model_config.json").read_text(encoding="utf-8"))
    ids = test_ids(args.split)
    width = max(m["features"] for m in config["models"])
    matrix = make_matrix(args.raw, ids, width, args.workers)
    pred = (probability(matrix, config) >= config["threshold"]).astype(np.int8)
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / NAME
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["id", "prediction"])
        writer.writerows(zip(ids, pred.tolist()))
    payload = path.read_bytes()
    with ZipFile(str(path) + ".zip", "w") as archive:
        archive.writestr(ZipInfo(NAME), payload, compress_type=ZIP_DEFLATED, compresslevel=9)
    print(json.dumps({"rows": len(ids), "prediction_csv_sha256": sha256(payload).hexdigest()}))


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
