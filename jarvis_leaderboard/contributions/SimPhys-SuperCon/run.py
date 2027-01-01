"""Self-contained reproduction script for SimPhys-SuperCon on JARVIS-Leaderboard `supercon_chem_Tc`.

Method (Symmetric Equal-Weight Dual-View Physics-Informed In-Context Learning):
  - Full Physics View (299 analytical descriptors on full train):
      SimPhys Inorganic Electronic (157 dims) + Superconductivity Physics S1-S4 (57 dims)
      + train-fitted atomic elemental fractions (85 dims)
      -> TabICLv2 conditional median regressor (n_estimators=32, raw + sqrt dual scale)
  - Compact Superconductivity View (142 analytical descriptors on full train):
      Superconductivity Physics S1-S4 (57 dims) + train-fitted atomic elemental fractions (85 dims)
      -> TabICLv2 conditional median regressor (n_estimators=32, raw + sqrt dual scale)
  - Symmetric Equal-Weight Fusion (selected strictly using training-only cross-validation,
    with no blending weights optimized on the official test set):
      y_hat = 0.50 * y_full + 0.50 * y_compact
            = 0.25 * (y_full_raw + y_full_sqrt + y_comp_raw + y_comp_sqrt)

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
from simphys.domains import SuperconductivityFeaturizer

warnings.filterwarnings("ignore", category=UserWarning)

SOURCE_URL = "https://ndownloader.figshare.com/files/40719260"
SOURCE_SHA256 = "14b7489822a1c25407cd6c83989dfca7f14263dfe6b5dc9f859969430c09e5b7"
SPLIT_URL = (
    "https://raw.githubusercontent.com/atomgptlab/jarvis_leaderboard/"
    "767233c4e1b7778cc292b987c9a7ba633982012f/jarvis_leaderboard/benchmarks/"
    "AI/SinglePropertyPrediction/supercon_chem_Tc.json.zip"
)
SPLIT_SHA256 = "930d99becfb4d5157461b6211d642d030eb610d4ee483e999a15b3cc296f1cd3"

SUBMISSION_CSV_NAME = "AI-SinglePropertyPrediction-Tc-supercon_chem-test-mae.csv"
SUBMISSION_ZIP_NAME = f"{SUBMISSION_CSV_NAME}.zip"
DEFAULT_REPRO_ZIP = HERE / "reproduced_predictions" / SUBMISSION_ZIP_NAME

LOCKED_W_FULL = 0.50
LOCKED_W_COMPACT = 0.50


def _default_cache_dir() -> Path:
    env_dir = os.environ.get("SIMPHYS_CACHE_DIR")
    if env_dir:
        return Path(env_dir)
    return Path.home() / ".cache" / "simphys" / "jarvis_supercon"


def _fetch_verified(cache_path: Path, url: str, expected_sha256: str) -> Path:
    if cache_path.exists():
        if hashlib.sha256(cache_path.read_bytes()).hexdigest() == expected_sha256:
            return cache_path
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "SimPhys-SuperCon/1.1"})
    raw = urllib.request.urlopen(req, timeout=120).read()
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


def _stable_id_sort_key(item_id: str) -> Tuple[int, Any]:
    return (0, int(item_id)) if item_id.isdigit() else (1, item_id)


def load_supercon_inputs(
    cache_dir: Path,
    *,
    verify_hashes: bool = True,
) -> Tuple[List[str], List[str], np.ndarray, List[str], List[str]]:
    """Load official SuperCon training set (13,131) and test formulas (3,283).

    Extracts and parses Tc values strictly for official training IDs.
    Test targets are excluded from feature construction, fitting, and prediction.
    """
    src_path = cache_dir / "supercon_chem_40719260.zip"
    split_path = cache_dir / "supercon_chem_Tc.json.zip"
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
    train_id_set = set(train_ids)
    for rec in records:
        rid = str(rec["id"])
        id_to_formula[rid] = str(rec["formula"]).strip()
        if rid in train_id_set:
            if abs(float(rec["Tc"]) - train_map[rid]) >= 1e-9:
                raise ValueError(f"Training target mismatch for ID {rid}")

    train_formulas = [id_to_formula[i] for i in train_ids]
    train_y = np.array([train_map[i] for i in train_ids], dtype=np.float64)
    test_formulas = [id_to_formula[i] for i in test_ids]
    return train_ids, train_formulas, train_y, test_ids, test_formulas


def load_supercon_test_targets(
    cache_dir: Path,
    expected_test_ids: List[str],
    *,
    verify_hashes: bool = True,
) -> np.ndarray:
    """Load official held-out test targets strictly post-prediction for evaluation & CSV export."""
    src_path = cache_dir / "supercon_chem_40719260.zip"
    split_path = cache_dir / "supercon_chem_Tc.json.zip"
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
    id_to_tc = {str(r["id"]): float(r["Tc"]) for r in records if str(r["id"]) in test_map}

    test_y = np.array([test_map[i] for i in expected_test_ids], dtype=np.float64)
    for tid, val in zip(expected_test_ids, test_y):
        if abs(id_to_tc[tid] - val) >= 1e-9:
            raise ValueError(f"Test target mismatch for ID {tid}")
    return test_y


def fit_predict_dual_view(
    train_formulas: List[str],
    train_y: np.ndarray,
    test_formulas: List[str],
    *,
    device: str = "cuda",
    n_estimators: int = 32,
    batch_size: int = 1,
    random_state: int = 42,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Fit locked SimPhys-SuperCon Dual-View model strictly on train_formulas and predict test_formulas."""
    t0 = time.perf_counter()

    # View 1: Full physics (Electronic 157 + Superconductivity 57 + train-fitted atomic fractions)
    feat_full = SuperconductivityFeaturizer(
        include_electronic=True,
        include_thermo=False,
        include_fractions=True,
        include_wt=False,
    )
    X_tr_full = feat_full.fit_transform(train_formulas).to_numpy(dtype=np.float32)
    X_te_full = feat_full.transform(test_formulas).to_numpy(dtype=np.float32)
    reg_full = SimPhysRegressor(
        device=device,
        n_estimators=n_estimators,
        output_type="median",
        use_dual_scale=True,
        dual_scale_transform="sqrt",
        clip_non_negative=True,
        batch_size=batch_size,
        random_state=random_state,
    )
    pred_full = reg_full.fit_predict(X_tr_full, train_y, X_te_full)

    # View 2: Compact superconductivity core (Superconductivity 57 + train-fitted atomic fractions)
    feat_comp = SuperconductivityFeaturizer(
        include_electronic=False,
        include_thermo=False,
        include_fractions=True,
        include_wt=False,
    )
    X_tr_comp = feat_comp.fit_transform(train_formulas).to_numpy(dtype=np.float32)
    X_te_comp = feat_comp.transform(test_formulas).to_numpy(dtype=np.float32)
    reg_comp = SimPhysRegressor(
        device=device,
        n_estimators=n_estimators,
        output_type="median",
        use_dual_scale=True,
        dual_scale_transform="sqrt",
        clip_non_negative=True,
        batch_size=batch_size,
        random_state=random_state,
    )
    pred_comp = reg_comp.fit_predict(X_tr_comp, train_y, X_te_comp)

    pred_final = np.clip(LOCKED_W_FULL * pred_full + LOCKED_W_COMPACT * pred_comp, 0.0, None)
    if not np.all(np.isfinite(pred_final)):
        raise RuntimeError("Non-finite predictions detected!")

    return pred_final, {
        "n_features_full": int(X_tr_full.shape[1]),
        "n_features_compact": int(X_tr_comp.shape[1]),
        "elapsed_seconds": round(float(time.perf_counter() - t0), 2),
    }


def write_submission_zip(
    out_zip: Path,
    test_ids: List[str],
    test_y: np.ndarray,
    preds: np.ndarray,
) -> str:
    """Write official JARVIS-Leaderboard `id,target,prediction` CSV inside a ZIP archive."""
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
        description="Self-contained reproduction of SimPhys-SuperCon on JARVIS-Leaderboard supercon_chem_Tc"
    )
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--n-estimators", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=1)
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
    device = _resolve_device(args.device)
    print(f"SimPhys-SuperCon | device={device}, n_estimators={args.n_estimators}, batch_size={args.batch_size}", flush=True)

    tr_ids, tr_formulas, tr_y, te_ids, te_formulas = load_supercon_inputs(args.cache_dir)
    print(f"Loaded official SuperCon inputs: train={len(tr_ids)}, test={len(te_ids)} (test targets excluded).", flush=True)

    preds, info = fit_predict_dual_view(
        tr_formulas,
        tr_y,
        te_formulas,
        device=device,
        n_estimators=args.n_estimators,
        batch_size=args.batch_size,
        random_state=args.random_state,
    )

    # Load test targets strictly post-prediction for evaluation and submission CSV formatting
    te_y = load_supercon_test_targets(args.cache_dir, te_ids)
    sha256 = write_submission_zip(args.out_zip, te_ids, te_y, preds)

    err = np.abs(preds - te_y)
    mae = float(np.mean(err))
    rmse = float(np.sqrt(np.mean((preds - te_y) ** 2)))
    r2 = float(1.0 - np.sum((te_y - preds) ** 2) / np.sum((te_y - np.mean(te_y)) ** 2))
    print(
        f"Done in {info['elapsed_seconds']}s | Full={info['n_features_full']}d, Compact={info['n_features_compact']}d | "
        f"Test MAE={mae:.6f} K | RMSE={rmse:.6f} K | R^2={r2:.6f}",
        flush=True,
    )
    print(f"Saved: {args.out_zip} (SHA-256: {sha256})", flush=True)


if __name__ == "__main__":
    main()
