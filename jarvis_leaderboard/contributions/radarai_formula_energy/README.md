# RadarAI FormulaEnergy

FormulaEnergy estimates `formula_energy` from element counts and
periodic-table properties for the JARVIS SSUB task.

## Reproduction

Use Python 3.11 in a clean environment, from this directory.

```sh
python3 -m pip install -r requirements.txt
sh run.sh --validate
sh run.sh
```

Validation operates on the training partition. The second command fits
the final model and writes the prediction archive here. Use
`--output /absolute/path` to preserve the supplied archive. The included
Dockerfile supports a mounted output directory.

```sh
docker build -t radarai-formula .
docker run --rm -v "$PWD:/out" radarai-formula --output /out
```

The script verifies all three input files against their SHA-256 digests.
For offline use supply local paths to the following inputs.

* `--source` [SSUB, Figshare file 40084921](https://doi.org/10.6084/m9.figshare.22583677.v1)
* `--split` [Benchmark archive at revision 2a29d29](https://raw.githubusercontent.com/atomgptlab/jarvis_leaderboard/2a29d295627b55ce7ba6813f0855582e582a38a8/jarvis_leaderboard/benchmarks/AI/SinglePropertyPrediction/ssub_formula_energy.json.zip)
* `--elements` [PubChem Periodic Table](https://pubchem.ncbi.nlm.nih.gov/rest/pug/periodictable/CSV)

## Data separation

Only identifiers and formula strings are extracted from the source archive.
Identifiers align the inputs and name output rows. The predictor uses
element counts, together with the public elemental table. The official
split specifies 1,381 training and 345 test entries, all with different
reduced formulas. One of the 1,727 source records falls outside the
benchmark. We ignore it. The script reads only training target values
from the split and takes only keys from the test partition.

## Method

The model estimates likely cation and anion roles from composition and
elemental properties. It assigns approximate positive charges by balancing
a preference for common oxidation states against net charge. These
approximate assignments serve as descriptors.

Four kernels compare weighted pairs of these sites using elemental and
charge similarities. A fifth uses a quadratic similarity between the
element-fraction vectors. Each kernel is normalized by its average
training diagonal. We average these five terms, solve a kernel ridge
regression, and update the diagonal noise twice using leave-one-out
residuals. The initial regularizer is 0.01 and the residual scale is 0.32.

Repeated five-fold cross-validation on the training partition informed
the model settings. The release runs seven partitions and obtained a mean
development MAE of 0.08710945. The official scoring function yielded a
local test MAE of 0.0803. The metadata runtime covers one fit and
prediction from cached files, including archive generation, on one CPU
thread.

RadarAI developed this method and generated the code with OpenAI Codex.
Please use the GitHub pull request for questions. Metadata uses a public
GitHub commit address.
