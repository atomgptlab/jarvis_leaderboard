"""Self-contained reproduction script for SimPhys-Mag2D on JARVIS-Leaderboard `mag2d_chem_magnetic_moment`.

Method (Locked Candidate C3_full_elec_mag — Composition-Only Physics-Informed ICL):
  - Analytical Physics Representation (220 non-constant descriptors on full 180-sample train):
      SimPhys Inorganic Electronic (149 non-constant dims)
      + Analytical Octahedral 2D Magnetism Blocks M1-M4 (37 non-constant dims)
      + train-fitted atomic elemental fractions (34 dims)
  - Estimator:
      SimPhysRegressor(TabICLv2, n_estimators=32, output_type="median",
                       use_dual_scale=False, clip_non_negative=True,
                       batch_size=4, random_state=42)

Evaluation & archive-protection design:
  - The candidate set and model-selection criteria were specified in a locally
    version-controlled protocol before evaluation. Model selection was performed
    exclusively on the official 180-sample training partition.
  - Test targets are excluded from feature construction, model fitting,
    configuration selection, and prediction. They are used solely for
    post-prediction evaluation and submission formatting.
  - By default, reproduction writes to `reproduced_predictions/` rather than
    overwriting the archived official submission ZIP.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import sys
import time
import urllib.request
import warnings
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

# Always prioritize the bundled self-contained `simphys/` package in this directory
HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from simphys.core import SimPhysRegressor
from simphys.domains import MagnetismFeaturizer

warnings.filterwarnings("ignore", category=UserWarning)

SOURCE_URL = "https://ndownloader.figshare.com/files/40720004"
SOURCE_SHA256 = "34dbcc45d81146f4f24d8ddf57b609aa665bc8abbc70f775f280c28267c72c76"
SPLIT_URL = (
    "https://raw.githubusercontent.com/atomgptlab/jarvis_leaderboard/"
    "767233c4e1b7778cc292b987c9a7ba633982012f/jarvis_leaderboard/benchmarks/"
    "AI/SinglePropertyPrediction/mag2d_chem_magnetic_moment.json.zip"
)
SPLIT_SHA256 = "28336c72961e809c83993b294a281db92f1501a016a56f20edb9ed38d6aad3e4"

SUBMISSION_CSV_NAME = "AI-SinglePropertyPrediction-magnetic_moment-mag2d_chem-test-mae.csv"
SUBMISSION_ZIP_NAME = f"{SUBMISSION_CSV_NAME}.zip"
DEFAULT_REPRO_ZIP = HERE / "reproduced_predictions" / SUBMISSION_ZIP_NAME


def _default_cache_dir() -> Path:
    env_dir = os.environ.get("SIMPHYS_MAG2D_CACHE_DIR") or os.environ.get("SIMPHYS_CACHE_DIR")
    if env_dir:
        return Path(env_dir)
    return Path.home() / ".cache" / "simphys" / "jarvis_mag2d"


def _fetch_verified(cache_path: Path, url: str, expected_sha256: str) -> Path:
    if cache_path.exists():
        if hashlib.sha256(cache_path.read_bytes()).hexdigest() == expected_sha256:
            return cache_path
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    raw = urllib.request.urlopen(req, timeout=60).read()
    got = hashlib.sha256(raw).hexdigest()
    if got != expected_sha256:
        raise ValueError(f"SHA-256 mismatch for {url}: got {got}, expected {expected_sha256}")
    cache_path.write_bytes(raw)
    return cache_path


def _stable_id_sort_key(item_id: str) -> Tuple[int, Any]:
    return (0, int(item_id)) if item_id.isdigit() else (1, item_id)


def load_mag2d_inputs(
    cache_dir: Path,
    *,
    verify_hashes: bool = True,
) -> Tuple[List[str], List[str], np.ndarray, List[str], List[str]]:
    """Load official mag2d_chem training set (180) and test formulas (46).

    Extracts magnetic moments strictly for official training IDs.
    Test targets are excluded from feature construction, fitting, and prediction.
    """
    src_path = cache_dir / "mag2d_chem_40720004.zip"
    split_path = cache_dir / "mag2d_chem_magnetic_moment.json.zip"
    if verify_hashes:
        src_path = _fetch_verified(src_path, SOURCE_URL, SOURCE_SHA256)
        split_path = _fetch_verified(split_path, SPLIT_URL, SPLIT_SHA256)

    with zipfile.ZipFile(split_path) as zf:
        split_obj = json.loads(zf.read(zf.namelist()[0]).decode("utf-8"))
    train_map: Dict[str, float] = {str(k): float(v) for k, v in split_obj["train"].items()}
    test_ids: List[str] = [str(k) for k in split_obj["test"].keys()]
    del split_obj

    if not set(train_map.keys()).isdisjoint(set(test_ids)):
        raise ValueError("Train/test ID overlap detected!")
    train_ids = sorted(train_map.keys(), key=_stable_id_sort_key)

    with zipfile.ZipFile(src_path) as zf:
        records = json.loads(zf.read(zf.namelist()[0]).decode("utf-8"))
    id_to_formula: Dict[str, str] = {}
    train_set = set(train_ids)
    for rec in records:
        rid = str(rec["id"])
        id_to_formula[rid] = str(rec["formula"]).strip()
        if rid in train_set:
            if abs(float(rec["magnetic_moment"]) - train_map[rid]) >= 1e-9:
                raise ValueError(f"Training target mismatch for ID {rid}")

    train_formulas = [id_to_formula[i] for i in train_ids]
    train_y = np.array([train_map[i] for i in train_ids], dtype=np.float64)
    test_formulas = [id_to_formula[i] for i in test_ids]
    return train_ids, train_formulas, train_y, test_ids, test_formulas


def load_mag2d_test_targets(
    cache_dir: Path,
    expected_test_ids: List[str],
    *,
    verify_hashes: bool = True,
) -> np.ndarray:
    """Load official held-out test targets solely for post-prediction evaluation & CSV export."""
    src_path = cache_dir / "mag2d_chem_40720004.zip"
    split_path = cache_dir / "mag2d_chem_magnetic_moment.json.zip"
    if verify_hashes:
        src_path = _fetch_verified(src_path, SOURCE_URL, SOURCE_SHA256)
        split_path = _fetch_verified(split_path, SPLIT_URL, SPLIT_SHA256)

    with zipfile.ZipFile(split_path) as zf:
        split_obj = json.loads(zf.read(zf.namelist()[0]).decode("utf-8"))
    test_map: Dict[str, float] = {str(k): float(v) for k, v in split_obj["test"].items()}
    if list(test_map.keys()) != expected_test_ids:
        raise ValueError("Test ID ordering mismatch!")

    with zipfile.ZipFile(src_path) as zf:
        records = json.loads(zf.read(zf.namelist()[0]).decode("utf-8"))
    id_to_val = {str(r["id"]): float(r["magnetic_moment"]) for r in records if str(r["id"]) in test_map}

    test_y = np.array([test_map[i] for i in expected_test_ids], dtype=np.float64)
    for tid, val in zip(expected_test_ids, test_y):
        if abs(id_to_val[tid] - val) >= 1e-9:
            raise ValueError(f"Test target mismatch for ID {tid}")
    return test_y


def fit_predict_locked_model(
    train_formulas: List[str],
    train_y: np.ndarray,
    test_formulas: List[str],
    *,
    device: str = "cpu",
    n_estimators: int = 32,
    batch_size: int = 4,
    random_state: int = 42,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Fit locked C3_full_elec_mag strictly on train_formulas and predict test_formulas."""
    t0 = time.perf_counter()
    feat = MagnetismFeaturizer(include_electronic=True, include_fractions=True)
    X_tr = feat.fit_transform(train_formulas).to_numpy(dtype=np.float32)
    X_te = feat.transform(test_formulas).to_numpy(dtype=np.float32)

    reg = SimPhysRegressor(
        device=device,
        n_estimators=n_estimators,
        output_type="median",
        use_dual_scale=False,
        clip_non_negative=True,
        batch_size=batch_size,
        random_state=random_state,
    )
    preds = reg.fit_predict(X_tr, train_y, X_te)
    if not np.all(np.isfinite(preds)):
        raise RuntimeError("Non-finite predictions detected!")
    return preds, {
        "n_features": int(X_tr.shape[1]),
        "n_elec_cols": len(feat.selected_elec_cols_),
        "n_mag_cols": len(feat.selected_mag_cols_),
        "n_atomic_elements": len(feat.elements_),
        "elapsed_seconds": round(float(time.perf_counter() - t0), 2),
    }


def write_submission_zip(
    out_zip: Path,
    test_ids: List[str],
    test_y: np.ndarray,
    preds: np.ndarray,
) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["id", "target", "prediction"])
    for tid, yt, yp in zip(test_ids, test_y, preds):
        writer.writerow([str(tid), f"{float(yt):.12g}", f"{float(yp):.10f}"])
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_zip, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(SUBMISSION_CSV_NAME, buf.getvalue().encode("utf-8"))
    return hashlib.sha256(out_zip.read_bytes()).hexdigest()


def _guard_archived_submission(out_zip: Path, *, overwrite_archived: bool) -> None:
    archived_zip = (HERE / SUBMISSION_ZIP_NAME).resolve()
    if out_zip.resolve() == archived_zip and not overwrite_archived:
        raise SystemExit(
            f"Refusing to overwrite archived submission {archived_zip}. "
            "Use the default reproduced_predictions/ path, pass a custom --out-zip, "
            "or pass --overwrite-archived explicitly."
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Self-contained reproduction of SimPhys-Mag2D on JARVIS-Leaderboard mag2d_chem_magnetic_moment"
    )
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--n-estimators", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--cache-dir", type=Path, default=_default_cache_dir())
    parser.add_argument(
        "--out-zip",
        type=Path,
        default=DEFAULT_REPRO_ZIP,
        help="Destination path for reproduced submission ZIP (defaults to reproduced_predictions/).",
    )
    parser.add_argument(
        "--overwrite-archived",
        action="store_true",
        help="Explicitly allow overwriting the archived submission ZIP in this directory.",
    )
    args = parser.parse_args()

    _guard_archived_submission(args.out_zip, overwrite_archived=args.overwrite_archived)
    print(f"SimPhys-Mag2D | device={args.device}, n_estimators={args.n_estimators}, batch_size={args.batch_size}", flush=True)

    tr_ids, tr_f, tr_y, te_ids, te_f = load_mag2d_inputs(args.cache_dir)
    print(f"Loaded official mag2d_chem inputs: train={len(tr_ids)}, test={len(te_ids)} (test targets excluded).", flush=True)

    preds, info = fit_predict_locked_model(
        tr_f,
        tr_y,
        te_f,
        device=args.device,
        n_estimators=args.n_estimators,
        batch_size=args.batch_size,
        random_state=args.random_state,
    )

    te_y = load_mag2d_test_targets(args.cache_dir, te_ids)
    sha256 = write_submission_zip(args.out_zip, te_ids, te_y, preds)

    err = np.abs(preds - te_y)
    mae = float(np.mean(err))
    rmse = float(np.sqrt(np.mean((preds - te_y) ** 2)))
    r2 = float(1.0 - np.sum((te_y - preds) ** 2) / np.sum((te_y - np.mean(te_y)) ** 2))
    print(
        f"Done in {info['elapsed_seconds']}s | features={info['n_features']}d "
        f"(elec={info['n_elec_cols']}, mag={info['n_mag_cols']}, at={info['n_atomic_elements']}) | "
        f"Test MAE={mae:.6f} mu_B | RMSE={rmse:.6f} | R^2={r2:.6f}",
        flush=True,
    )
    print(f"Saved: {args.out_zip} (SHA-256: {sha256})", flush=True)


if __name__ == "__main__":
    main()
