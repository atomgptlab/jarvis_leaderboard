"""Self-contained reproduction script for SimPhys-Thermo on JARVIS-Leaderboard `ssub_formula_energy`.

Method (Dual-View Physics-Informed In-Context Learning):
  - Full Physics View (194 analytical descriptors):
      SimPhys Inorganic Electronic (156 non-constant dims on SSUB train)
      + Thermochemical T1/T2/T3 (38 dims)
      -> TabICLv2 conditional median regressor (n_estimators=32, raw scale)
  - Compact Thermochemical View (38 analytical descriptors):
      Thermochemical T1 (higher-order NIST ionization energies, oxidation shells, 6s^2)
      + T2 (NIST-JANAF/CRC atomization enthalpies, Kapustinskii, Born-Haber, polarizability)
      + T3 (Takeuchi-Inoue 2005 Miedema mixing enthalpies)
      -> TabICLv2 conditional median regressor (n_estimators=32, raw scale)
  - Pre-locked dual-view fusion (selected strictly on the 1,381-sample train split):
      y_hat = 0.75 * y_full + 0.25 * y_compact

Evaluation & archive-protection design:
  - Test targets are excluded from feature construction, model fitting,
    hyperparameter selection, and prediction. They are used only for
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
from simphys.domains import ThermodynamicsFeaturizer

warnings.filterwarnings("ignore", category=UserWarning)

SOURCE_URL = "https://ndownloader.figshare.com/files/40084921"
SOURCE_SHA256 = "9f38f43040b174f96a12241f6c512ae1a210cca0ed50baedbeb2aad3e65eb7c8"
SPLIT_URL = (
    "https://raw.githubusercontent.com/atomgptlab/jarvis_leaderboard/"
    "2a29d295627b55ce7ba6813f0855582e582a38a8/jarvis_leaderboard/benchmarks/"
    "AI/SinglePropertyPrediction/ssub_formula_energy.json.zip"
)
SPLIT_SHA256 = "516e0b1dede56bec2ef029621d367ac5fb0afef76e415e0c55ad8d375f1090ac"

SUBMISSION_CSV_NAME = "AI-SinglePropertyPrediction-formula_energy-ssub-test-mae.csv"
SUBMISSION_ZIP_NAME = f"{SUBMISSION_CSV_NAME}.zip"
DEFAULT_REPRO_ZIP = HERE / "reproduced_predictions" / SUBMISSION_ZIP_NAME

LOCKED_W_FULL = 0.75
LOCKED_W_COMPACT = 0.25


def _default_cache_dir() -> Path:
    env_dir = os.environ.get("SIMPHYS_CACHE_DIR")
    if env_dir:
        return Path(env_dir)
    return Path.home() / ".cache" / "simphys" / "jarvis_ssub"


def _fetch_verified(cache_path: Path, url: str, expected_sha256: str) -> Path:
    if cache_path.exists():
        if hashlib.sha256(cache_path.read_bytes()).hexdigest() == expected_sha256:
            return cache_path
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "SimPhys-Thermo/1.0"})
    raw = urllib.request.urlopen(req, timeout=60).read()
    got = hashlib.sha256(raw).hexdigest()
    if got != expected_sha256:
        raise ValueError(f"SHA-256 mismatch for {url}: got {got}, expected {expected_sha256}")
    cache_path.write_bytes(raw)
    return cache_path


def _resolve_device(requested: str) -> str:
    if requested != "auto":
        return requested
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
    except Exception:
        pass
    return "cpu"


def load_ssub_inputs(
    cache_dir: Path,
) -> Tuple[List[str], List[str], np.ndarray, List[str], List[str]]:
    """Load official SSUB training set (1,381) and test formulas (345).

    Extracts and parses formation energies strictly for official training IDs.
    Test targets are excluded from feature construction, fitting, and prediction.
    """
    src_path = _fetch_verified(cache_dir / "ssub_40084921.zip", SOURCE_URL, SOURCE_SHA256)
    split_path = _fetch_verified(cache_dir / "ssub_formula_energy.json.zip", SPLIT_URL, SPLIT_SHA256)

    with zipfile.ZipFile(split_path) as zf:
        split_obj = json.loads(zf.read(zf.namelist()[0]).decode("utf-8"))

    train_map: Dict[str, float] = {str(k): float(v) for k, v in split_obj["train"].items()}
    test_ids: List[str] = [str(k) for k in split_obj["test"].keys()]
    del split_obj

    train_id_set = set(train_map.keys())
    assert len(train_map) == 1381, f"Expected 1381 train records, got {len(train_map)}"
    assert len(test_ids) == 345, f"Expected 345 test IDs, got {len(test_ids)}"
    assert train_id_set.isdisjoint(set(test_ids)), "Train/test ID overlap!"

    with zipfile.ZipFile(src_path) as zf:
        records = json.loads(zf.read(zf.namelist()[0]).decode("utf-8"))

    id_to_formula: Dict[str, str] = {}
    train_id_to_raw_energy: Dict[str, float] = {}
    for rec in records:
        rid = str(rec["id"])
        id_to_formula[rid] = str(rec["formula"]).strip()
        if rid in train_id_set:
            train_id_to_raw_energy[rid] = float(rec["formula_energy"])

    train_ids = sorted(train_map.keys(), key=lambda x: int(x))
    train_formulas = [id_to_formula[i] for i in train_ids]
    train_y = np.array([train_map[i] for i in train_ids], dtype=np.float64)
    for tid, val in zip(train_ids, train_y):
        assert abs(train_id_to_raw_energy[tid] - val) < 1e-9

    test_formulas = [id_to_formula[i] for i in test_ids]
    return train_ids, train_formulas, train_y, test_ids, test_formulas


def fit_predict_dual_view(
    train_formulas: List[str],
    train_y: np.ndarray,
    test_formulas: List[str],
    *,
    device: str,
    n_estimators: int = 32,
    random_state: int = 42,
    batch_size: int = 4,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Fit locked Dual-View SimPhys-Thermo strictly on training formulas and targets."""
    t0 = time.perf_counter()

    # View 1: Full Physics Representation (156 electronic + 38 thermochemical = 194 dims)
    t_f1 = time.perf_counter()
    feat_full = ThermodynamicsFeaturizer(
        include_electronic=True,
        include_t1=True,
        include_t2=True,
        include_t3=True,
        include_fractions=False,
        include_wt=False,
    )
    X_tr_full = feat_full.fit_transform(train_formulas).to_numpy(dtype=np.float32)
    X_te_full = feat_full.transform(test_formulas).to_numpy(dtype=np.float32)
    pred_full = SimPhysRegressor(
        device=device,
        n_estimators=n_estimators,
        output_type="median",
        use_dual_scale=False,
        batch_size=batch_size,
        random_state=random_state,
    ).fit_predict(X_tr_full, train_y, X_te_full)
    t_full = time.perf_counter() - t_f1

    # View 2: Compact Thermochemical Representation (38 dims: T1 + T2 + T3)
    t_f2 = time.perf_counter()
    feat_compact = ThermodynamicsFeaturizer(
        include_electronic=False,
        include_t1=True,
        include_t2=True,
        include_t3=True,
        include_fractions=False,
        include_wt=False,
    )
    X_tr_comp = feat_compact.fit_transform(train_formulas).to_numpy(dtype=np.float32)
    X_te_comp = feat_compact.transform(test_formulas).to_numpy(dtype=np.float32)
    pred_comp = SimPhysRegressor(
        device=device,
        n_estimators=n_estimators,
        output_type="median",
        use_dual_scale=False,
        batch_size=batch_size,
        random_state=random_state,
    ).fit_predict(X_tr_comp, train_y, X_te_comp)
    t_comp = time.perf_counter() - t_f2

    preds = LOCKED_W_FULL * pred_full + LOCKED_W_COMPACT * pred_comp
    if not np.all(np.isfinite(preds)):
        raise ValueError("Non-finite predictions generated.")

    info = {
        "device": device,
        "n_estimators": int(n_estimators),
        "random_state": int(random_state),
        "n_features_full": int(X_tr_full.shape[1]),
        "n_features_compact": int(X_tr_comp.shape[1]),
        "w_full": LOCKED_W_FULL,
        "w_compact": LOCKED_W_COMPACT,
        "elapsed_full_seconds": round(float(t_full), 3),
        "elapsed_compact_seconds": round(float(t_comp), 3),
        "elapsed_total_seconds": round(float(time.perf_counter() - t0), 3),
    }
    return preds, info


def write_and_verify_submission(
    out_zip: Path,
    cache_dir: Path,
    test_ids: List[str],
    preds: np.ndarray,
) -> Dict[str, Any]:
    """Post-prediction only: attach official test targets, write CSV-ZIP, and verify MAE."""
    split_path = _fetch_verified(cache_dir / "ssub_formula_energy.json.zip", SPLIT_URL, SPLIT_SHA256)
    with zipfile.ZipFile(split_path) as zf:
        test_map: Dict[str, float] = json.loads(zf.read(zf.namelist()[0]).decode("utf-8"))["test"]

    test_y = np.array([float(test_map[tid]) for tid in test_ids], dtype=np.float64)

    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["id", "target", "prediction"])
    for tid, yt, yp in zip(test_ids, test_y, preds):
        writer.writerow([str(tid), f"{float(yt):.12g}", f"{float(yp):.10f}"])
    csv_bytes = buf.getvalue().encode("utf-8")

    out_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_zip, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(SUBMISSION_CSV_NAME, csv_bytes)

    # Independent read-back verification
    with zipfile.ZipFile(out_zip, mode="r") as zf:
        assert zf.namelist() == [SUBMISSION_CSV_NAME]
        rows = list(csv.DictReader(io.StringIO(zf.read(SUBMISSION_CSV_NAME).decode("utf-8"))))

    assert len(rows) == 345
    assert [r["id"] for r in rows] == test_ids
    y_chk = np.array([float(r["target"]) for r in rows], dtype=np.float64)
    p_chk = np.array([float(r["prediction"]) for r in rows], dtype=np.float64)
    assert np.max(np.abs(y_chk - test_y)) < 1e-8
    assert np.all(np.isfinite(p_chk))

    err = np.abs(p_chk - test_y)
    mae = float(np.mean(err))
    rmse = float(np.sqrt(np.mean((p_chk - test_y) ** 2)))
    ss_res = float(np.sum((test_y - p_chk) ** 2))
    ss_tot = float(np.sum((test_y - np.mean(test_y)) ** 2))
    return {
        "n_rows": len(rows),
        "mae": mae,
        "rmse": rmse,
        "r2": float(1.0 - ss_res / ss_tot),
        "max_error": float(np.max(err)),
        "zip_sha256": hashlib.sha256(out_zip.read_bytes()).hexdigest(),
    }


def _guard_archived_submission(out_zip: Path, *, overwrite_archived: bool) -> None:
    archived_zip = (HERE / SUBMISSION_ZIP_NAME).resolve()
    if out_zip.resolve() == archived_zip and archived_zip.exists() and not overwrite_archived:
        raise SystemExit(
            f"Refusing to overwrite archived submission {archived_zip}. "
            "Use the default reproduced_predictions/ path, specify another --out-zip, "
            "or pass --overwrite-archived explicitly."
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Self-contained reproduction of SimPhys-Thermo for JARVIS-Leaderboard SSUB"
    )
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--n-estimators", type=int, default=32)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--cache-dir", type=Path, default=_default_cache_dir())
    parser.add_argument("--out-zip", type=Path, default=DEFAULT_REPRO_ZIP)
    parser.add_argument(
        "--overwrite-archived",
        action="store_true",
        help="Explicitly allow overwriting the archived official submission ZIP in this directory.",
    )
    args = parser.parse_args()

    _guard_archived_submission(args.out_zip, overwrite_archived=args.overwrite_archived)

    device = _resolve_device(args.device)
    print(f"SimPhys-Thermo | device={device} | n_estimators={args.n_estimators}", flush=True)
    tr_ids, tr_formulas, tr_y, te_ids, te_formulas = load_ssub_inputs(args.cache_dir)
    print(f"Loaded official SSUB inputs: train={len(tr_ids)}, test={len(te_ids)}.", flush=True)

    preds, info = fit_predict_dual_view(
        tr_formulas,
        tr_y,
        te_formulas,
        device=device,
        n_estimators=args.n_estimators,
        random_state=args.random_state,
    )
    metrics = write_and_verify_submission(args.out_zip, args.cache_dir, te_ids, preds)
    print(
        f"Completed in {info['elapsed_total_seconds']:.2f}s | "
        f"MAE={metrics['mae']:.6f} eV/atom | RMSE={metrics['rmse']:.6f} | "
        f"R2={metrics['r2']:.6f} | MaxErr={metrics['max_error']:.4f}",
        flush=True,
    )
    print(f"Saved archive: {args.out_zip} (SHA-256: {metrics['zip_sha256']})", flush=True)


if __name__ == "__main__":
    main()
