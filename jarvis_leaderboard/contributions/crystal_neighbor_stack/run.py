"""Recompute both JARVIS predictions from the team's frozen first-stage outputs."""

import argparse
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np
import pandas as pd
from stack import design, fit_mae, kernel

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "benchmarks" / "AI" / "SinglePropertyPrediction"
PROPERTIES = {"energy": "formation_energy_peratom", "gap": "optb88vdw_bandgap"}


def benchmark(folder, prop):
    """Use test keys only for the ID checks and exclusion from the index."""
    stem = f"dft_3d_{prop}.json"
    with ZipFile(folder / (stem + ".zip")) as z:
        split = json.loads(z.read(stem))
    test = set(split["test"])
    train = {i: v for i, v in split["train"].items() if i not in test}
    val = split["val"]
    if (len(train), len(val), len(test)) != (44567, 5572, 5572) or not set(
        val
    ).isdisjoint(train.keys() | test):
        raise ValueError("Unexpected JARVIS split")
    return train, val, test


def read_features(part, ids):
    df = pd.read_csv(
        HERE / f"{part}.csv.gz", index_col="jid", float_precision="round_trip"
    )
    if not df.index.is_unique or set(df.index) != set(ids):
        raise ValueError(f"Misaligned {part} inputs")
    df["neighbors"] = df["neighbors"].fillna("")
    if not np.array_equal(df.seen.astype(bool), df.neighbors.ne("")):
        raise ValueError("Inconsistent same-composition flags")
    return df


def rebuild_geometry(raw_dir, train, frames):
    from geometry import regenerate

    ids = [i for df in frames.values() for i in df.index]
    features = regenerate(raw_dir, list(train), ids)
    for df in frames.values():
        fresh = features.loc[df.index]
        if not fresh.neighbors.equals(df.neighbors):
            raise ValueError("Rebuilt training neighbors differ")
        numeric = fresh.columns.drop("neighbors")
        np.testing.assert_allclose(
            fresh[numeric], df[numeric], rtol=1e-6, atol=1e-8, equal_nan=True
        )
        df[fresh.columns] = fresh


def attach_targets(df, task, train):
    # Neighbor IDs were chosen before looking up any property values.
    # The dictionary contains only allowed training IDs, including for near ties.
    df["nn_" + task] = [
        np.median([train[i] for i in s.split("|")]) if s else np.nan
        for s in df.neighbors
    ]


def predict(df, task, cfg, weights):
    base, x = design(df, task, cfg["level"])
    center = base + x @ weights
    if task == "gap":
        center = np.where(center < 0.025, 0, center)
    result, _ = kernel(df, task, center, cfg["bandwidth"], cfg["agreement"])
    if not np.isfinite(result).all():
        raise ValueError("Non-finite prediction")
    return result


def refit(df, task, cfg, val):
    """Use validation labels for second-stage fitting and report grouped OOF error."""
    base, x = design(df, task, cfg["level"])
    y = np.array([val[i] for i in df.index])
    folds = df.fold.to_numpy()
    if set(folds) != set(range(1, 6)):
        raise ValueError("Invalid fold indices")
    oof = np.empty(len(df))
    for f in range(1, 6):
        use = folds != f
        w = fit_mae(base[use], x[use], y[use], cfg["alpha"], task)
        oof[~use] = predict(df.loc[~use], task, cfg, w)
    print(task, "validation OOF MAE", np.mean(np.abs(oof - y)))
    return fit_mae(base, x, y, cfg["alpha"], task)


def export(out, prop, ids, values):
    filename = f"AI-SinglePropertyPrediction-{prop}-dft_3d-test-mae.csv"
    data = pd.DataFrame({"id": ids, "prediction": values})
    csv = data.to_csv(index=False, lineterminator="\n").encode("ascii")
    out.mkdir(parents=True, exist_ok=True)
    with ZipFile(out / (filename + ".zip"), "w") as archive:
        archive.writestr(ZipInfo(filename), csv, compress_type=ZIP_DEFLATED)
    print("Wrote", filename + ".zip", len(data), "rows")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmarks", type=Path, default=DATA)
    parser.add_argument("--out", type=Path, default=HERE)
    parser.add_argument(
        "--refit",
        action="store_true",
        help="Refit the two residual models on validation rows.",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        help="Rebuild geometry and verify all training-neighbor lists.",
    )
    args = parser.parse_args()
    settings = json.loads((HERE / "weights.json").read_text(encoding="utf-8"))
    splits = {k: benchmark(args.benchmarks, v) for k, v in PROPERTIES.items()}
    train, val, test = splits["energy"]
    if any(set(x) != set(y) for x, y in zip(splits["energy"], splits["gap"])):
        raise ValueError("Tasks must use the same ID sets")
    frames = {"test": read_features("test", test)}
    if args.refit:
        frames["val"] = read_features("val", val)
    if args.raw_dir:
        rebuild_geometry(args.raw_dir, train, frames)
    for task, prop in PROPERTIES.items():
        cfg = settings[task]
        training, validation, _ = splits[task]
        for df in frames.values():
            attach_targets(df, task, training)
        w = (
            refit(frames["val"], task, cfg, validation)
            if args.refit
            else np.array(cfg["weights"])
        )
        pred = predict(frames["test"], task, cfg, w)
        export(args.out, prop, frames["test"].index, pred)


if __name__ == "__main__":
    main()
