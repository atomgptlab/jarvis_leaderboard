"""Optional refit of the frozen model configurations on the official train split."""
import argparse
from hashlib import sha256
import json
import lzma
from pathlib import Path
from zipfile import ZipFile

import ijson
import lightgbm as lgb
import numpy as np
import xgboost as xgb

from run import HERE, make_matrix


def train_labels(split):
    labels = {}
    with ZipFile(split) as archive:
        name, = [n for n in archive.namelist() if n.endswith(".json")]
        with archive.open(name) as stream:
            for prefix, event, value in ijson.parse(stream):
                if prefix == "train" and event == "end_map":
                    break
                if prefix == "test":
                    raise ValueError("Training map must precede test")
                if prefix.startswith("train.") and event in ("number", "boolean"):
                    if value not in (0, 1):
                        raise ValueError("Expected binary labels")
                    labels[prefix.split(".", 1)[1]] = int(value)
    if len(labels) != 41766:
        raise ValueError("Unexpected number of train IDs")
    return labels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--xgb-device", choices=("cpu", "cuda:0"), default="cpu")
    args = parser.parse_args()
    if args.output.resolve() == HERE:
        raise ValueError("Use a separate refit directory to preserve published weights")
    config = json.loads((HERE / "model_config.json").read_text(encoding="utf-8"))
    labels = train_labels(args.split)
    y = np.array(list(labels.values()), dtype=np.int8)
    features = make_matrix(args.raw, list(labels), 858, args.workers)
    args.output.mkdir(parents=True, exist_ok=True)
    for entry in config["models"]:
        cfg = entry["parameters"]
        x = np.ascontiguousarray(features[:, :entry["features"]])
        if entry["family"] == "xgboost":
            cfg["device"] = args.xgb_device
            model = xgb.XGBClassifier(**cfg)
            model.fit(x, y, verbose=False)
            blob = model.get_booster().save_raw(raw_format="ubj")
        elif entry["family"] == "lightgbm":
            model = lgb.LGBMClassifier(**cfg)
            model.fit(x, y)
            blob = lzma.compress(model.booster_.model_to_string().encode("utf-8"))
        else:
            raise ValueError("Unknown model family")
        (args.output / entry["file"]).write_bytes(blob)
        entry["sha256"] = sha256(blob).hexdigest()
        print(entry["file"], entry["sha256"], flush=True)
    manifest = args.output / "model_config.json"
    manifest.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
