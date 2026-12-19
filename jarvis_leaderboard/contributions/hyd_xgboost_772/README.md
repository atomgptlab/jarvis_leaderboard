# Magnetic classification with 772 structure descriptors and XGBoost

The hyd-team submission covers all 5,222 test IDs in the JARVIS `AI/SinglePropertyClass/dft_3d_magmom_oszicar` benchmark. Class 1 denotes a magnetic material and class 0 a nonmagnetic material.

## Method and evaluation

- Each structure yields 434 independently reconstructed composition and geometry features and 338 magnetic chemistry and local environment features. The inputs are the JARVIS atomic structure and fixed elemental properties. The feature code does not use computed material DFT properties. Equivalence to the original teammate's 434-feature package has not been established.
- The classifier averages the positive-class probabilities of three XGBoost models trained for 960 rounds each with seeds 17, 43 and 97. A mean probability of at least 0.475 gives class 1.
- Grouped splits within the training set determined the configuration and threshold. We selected XGBoost after comparing model families on the development validation set. The `training/` directory records the search code and configuration.
- **Development validation accuracy was 95.6713%** (4,995 of 5,221). We excluded one validation ID shared with training. This score is specific to development validation. Test labels were excluded from training, model selection and threshold tuning.

## Reproduce the predictions

Run the following commands from this directory in a Python 3.12 environment. Extract `jdft_3d-12-12-2022.json` from the [JARVIS-DFT 3D archive](https://ndownloader.figshare.com/files/38521619). Keep the [official split](../../benchmarks/AI/SinglePropertyClass/dft_3d_magmom_oszicar.json.zip) zipped. Set `JARVIS_OUTPUT` to a separate directory to preserve the submitted ZIP.

```sh
python -m pip install -r requirements.txt
export JARVIS_RAW=/path/to/jdft_3d-12-12-2022.json
export JARVIS_SPLIT=../../benchmarks/AI/SinglePropertyClass/dft_3d_magmom_oszicar.json.zip
export JARVIS_OUTPUT=./reproduced
bash run.sh
```

On Windows, use the same environment variables in PowerShell and run `python run.py --raw "$env:JARVIS_RAW" --split "$env:JARVIS_SPLIT" --output "$env:JARVIS_OUTPUT"`.

`run.py` uses the test map keys to preserve ID order, reads only `jid` and `atoms` for feature generation and verifies the three model checksums against `model_config.json`. The recorded 19.656 seconds covers one local CPU run from process launch through feature generation, inference and output writing with eight workers. Training and environment setup are excluded.

## Verify the output

The CSV contains an `id,prediction` header and 5,222 unique IDs in benchmark order. The submitted predictions comprise 4,166 zeros and 1,056 ones. Compare the uncompressed CSV bytes because ZIP timestamps may vary between runs.

```sh
python - <<'PY'
import hashlib
import os
from pathlib import Path
from zipfile import ZipFile

name = "AI-SinglePropertyClass-magmom_oszicar-dft_3d-test-acc.csv"
csv = (Path(os.environ["JARVIS_OUTPUT"]) / name).read_bytes()
with ZipFile(name + ".zip") as archive:
    assert csv == archive.read(name)
assert hashlib.sha256(csv).hexdigest() == "88558d920c323830210ed300cb8a11ac6e3505512ade0463f77f22de3aebbfc7"
print("Reproduced the submitted CSV byte for byte.")
PY
```
