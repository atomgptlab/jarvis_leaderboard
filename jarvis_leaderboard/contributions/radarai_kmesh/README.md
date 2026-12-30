# RadarAI KMesh

KMesh predicts the k-point length unit from crystal structures in the
JARVIS-DFT 3D benchmark. Its three gradient-boosted tree regressors use
elemental, ionic, bond, lattice and symmetry features. A small neural
network estimates the logarithm of the same length.

## Reproduction

Use Python 3.11 in a clean environment. On macOS, the LightGBM wheel may
require the OpenMP runtime. From this directory, run the following commands.

```sh
python3 -m pip install -r requirements.txt
sh run.sh --validate
sh run.sh
```

The optional validation run evaluates development examples only. The
second run trains from scratch and writes the prediction archive here.
To keep the supplied archive intact, pass `--output /absolute/path`.
The included Dockerfile also supports a mounted output directory.

```sh
docker build -t radarai-kmesh .
docker run --rm -v "$PWD:/out" radarai-kmesh --output /out
```

The script verifies the following public inputs with SHA-256. Use the
corresponding options with absolute paths for an offline run.

* `--source` [JARVIS-DFT 3D, Figshare file 38521619](https://ndownloader.figshare.com/files/38521619)
* `--split` [K-point benchmark at revision 2a29d29](https://raw.githubusercontent.com/atomgptlab/jarvis_leaderboard/2a29d295627b55ce7ba6813f0855582e582a38a8/jarvis_leaderboard/benchmarks/AI/SinglePropertyPrediction/dft_3d_kpoint_length_unit.json.zip)
* `--elements` [PubChem Periodic Table](https://pubchem.ncbi.nlm.nih.gov/rest/pug/periodictable/CSV)

## Data separation

The only crystal fields used are the element symbols, lattice vectors,
coordinates and Cartesian-coordinate flag. Elemental data come from
PubChem. Identifiers serve only to join records and write predictions.
The script extracts keys only from the test map.

The published partitions share one ID. To keep related compositions
apart, we remove all training rows whose reduced chemical formula also
occurs in either validation or test, including different polymorphs.
We also remove validation formulas that occur in the test split. The
filtered split has 36,498 training and 4,912 validation examples. The
test set retains all 5,539 examples. Development scores informed the
model settings. The final fit uses only the filtered training rows.

## Method

Two LightGBM regressors learn log length. The third uses a power of 0.23.
Each regressor contributes 30% of the final blend after inverting its
target transform. A three-hidden-layer network supplies the remaining
10%. It uses a robust loss on log lengths, dropout, and moving averages
of the parameters. It runs for 20 epochs of a 95-epoch learning rate
schedule. We expand deviations from the training median by 2% and round
to the length increment obtained from the training labels.

The development MAE was 8.14434039. On the full test split the local
benchmark scorer reported an MAE of 8.1314. The elapsed time in
metadata covers one fit and prediction run from cached input files,
including feature extraction and archive generation on one CPU thread.

RadarAI developed this method and generated the code with OpenAI Codex.
Please use the GitHub pull request for questions. Metadata uses a public
GitHub commit address.
