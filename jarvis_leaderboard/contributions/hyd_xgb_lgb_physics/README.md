# Magnetic classification with XGBoost and LightGBM

The hyd-team entry for `AI/SinglePropertyClass/dft_3d_magmom_oszicar` predicts one binary class for each of 5,222 official test IDs. Class 1 denotes a magnetic material. Class 0 denotes a nonmagnetic material.

## Model

The classifier takes the mean of six positive-class probabilities. It assigns class 1 at a mean of 0.475 or higher. We retained this threshold from the previous XGBoost entry. It was chosen on training-internal holdouts.

| Model | Seeds | Rounds | Inputs |
| --- | --- | ---: | --- |
| XGBoost | 17, 43, 97 | 960 | 772 composition and local environment features |
| LightGBM | 17, 43, 97 | 230 | The same 772 features plus 86 structure and chemistry features |

Each model was fit on the 41,766 official training rows. The XGBoost weights are unchanged from the previous submission. The 434 base descriptors were independently reconstructed, with no claim of exact equivalence to earlier teammate implementations. The 338 additional descriptors in `feature_enrich.py` describe magnetic elements and their neighbors.

LightGBM adds 40 electron-count and ligand-field descriptors in `spin_features.py`, 28 orbital-overlap and ligand-bridge descriptors in `hopping.py` and 18 symmetry descriptors in `symmetry.py`. Nominal ionic charges and spin counts are heuristic. The crystal symmetry calculation uses a 0.05 Å tolerance. The inputs are atomic structures and fixed elemental reference properties. No computed properties of the target compound enter the features. The ID is used to retrieve the structure and preserve output order.

## Evaluation

| Comparison | Previous XGBoost | Selected blend |
| --- | ---: | ---: |
| Training-internal grouped CV accuracy | 39,361 / 41,766 (94.2417%) | 39,456 / 41,766 (94.4692%) |
| Training-internal grouped CV log loss | 0.15026 | 0.14243 |
| Development validation accuracy | 4,995 / 5,221 (95.6713%) | 4,998 / 5,221 (95.7288%) |
| Development validation log loss | 0.11889 | 0.11428 |
| Validation accuracy on unseen reduced formulas | 3,090 / 3,250 (95.0769%) | 3,095 / 3,250 (95.2308%) |

We used three stratified folds on the training split, grouping by reduced formula (31,678 groups, split seed 20261219). Each fold used one CPU model per family with matched seeds across comparisons. The blend gained 33, 31 and 31 correct decisions across the folds. The CV results describe training-time candidate comparisons. The final six-model ensemble was evaluated separately on development validation.

LightGBM used the lowest grouped log loss among 180, 230, 280 and 350 rounds. We compared XGBoost feature sets, LightGBM and CatBoost on training folds. We also compared blends on the previously observed development set, excluding one validation ID shared with training. The selected blend corrected 23 development errors and introduced 20. This small net change is uncertain (paired two-sided exact McNemar p = 0.761). These results are development measurements. Test labels were excluded from fitting, tuning and selection.

## Reproduce the submitted predictions

Use Python 3.12 in this directory. Extract `jdft_3d-12-12-2022.json` from the [JARVIS-DFT 3D archive](https://ndownloader.figshare.com/files/38521619) and keep the [official split](../../benchmarks/AI/SinglePropertyClass/dft_3d_magmom_oszicar.json.zip) zipped. Set an output directory separate from the contribution.

```sh
python -m pip install -r requirements.txt
export JARVIS_RAW=/path/to/jdft_3d-12-12-2022.json
export JARVIS_SPLIT=../../benchmarks/AI/SinglePropertyClass/dft_3d_magmom_oszicar.json.zip
export JARVIS_OUTPUT=./reproduced
bash run.sh
```

The CPU runner reads the test map keys, verifies the six weight hashes and prints the SHA-256 of the uncompressed CSV. One measured eight-worker run took 22.356 seconds including feature generation and output writing. Training and environment setup are excluded. The expected CSV digest is `6ff2cab98d92a61c4de7b52bc283376dd8e0b3ae387444d6f8ea3d9280ff2053`.

```sh
python - <<'PY'
import os
from pathlib import Path
from zipfile import ZipFile

name = "AI-SinglePropertyClass-magmom_oszicar-dft_3d-test-acc.csv"
with ZipFile(name + ".zip") as z:
    assert (Path(os.environ["JARVIS_OUTPUT"]) / name).read_bytes() == z.read(name)
print("The reproduced CSV matches the submitted CSV.")
PY
```

## Optional refit

`model_config.json` records the fixed settings, input hashes and model checksums. To refit from the official training split, use a separate output directory.

```sh
python train.py --raw "$JARVIS_RAW" --split "$JARVIS_SPLIT" --output ./refit
```

The default refit uses the CPU. Add `--xgb-device cuda:0` for the original XGBoost training device type. Hardware and software differences can change fitted trees. Use the supplied weights for exact prediction reproduction.
