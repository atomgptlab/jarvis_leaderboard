# Crystal neighbor stack for JARVIS-DFT 3D

CreamBee25 and collaborators

We use a robust residual model to combine predictions from several crystal graph and tree models. A second component retrieves training crystals with the same reduced composition and similar local structure. It interpolates between the regression output and a training-neighbor estimate.

| Target | Test IDs | MAE before retrieval | MAE with retrieval |
| --- | ---: | ---: | ---: |
| Formation energy per atom | 5,572 | 0.027901 eV/atom | 0.027114 eV/atom |
| OptB88-vdW band gap | 5,572 | 0.092124 eV | 0.089675 eV |

These are local results on the public test split. Our team evaluated earlier models on these same IDs. The two test targets were excluded from the input features, fitting objectives, neighbor database and parameter selection. The validation split was used both to select earlier checkpoints and to fit the second stage.

## Reproduce the two prediction files

Run the following in this contribution directory in a checkout of the leaderboard. The default path uses the benchmark JSON archives in the same repository. Python 3.13.3 was used for the checks.

```bash
python -m pip install -r requirements.txt
bash run.sh --out /tmp/neighbor-replay
bash run.sh --refit --out /tmp/neighbor-refit
```

Without `--out`, the script rewrites the two prediction archives here. The first command with `run.sh` applies the saved regression coefficients and computes the neighbor contribution from the allowed training labels. The second refits both regressions and prints the grouped out-of-fold validation MAE. A combined replay of the two targets took about 3 seconds on an i9-14900HX CPU. Both timing entries describe that same replay, excluding the cost of generating the input features.

The reproduction starts from frozen first-stage outputs for the benchmark IDs. We include the numerical outputs and code for the second stage. The first-stage checkpoints are unavailable in this contribution. Predicting a new, arbitrary crystal would require those earlier models. Refit results may vary slightly with numerical libraries.

### Rebuild the geometry inputs

This optional check uses the public [crystal structures](https://ndownloader.figshare.com/files/38521619) and [Matminer feature archive](https://ndownloader.figshare.com/files/40389173). It rebuilds the structural features and lists of neighbor IDs before applying the stack. File digests are checked in `geometry.py`. The code uses only structure fields, the material ID for joining, and the final 273 Matminer columns of the original feature table.

```bash
python -m pip install pymatgen==2026.10.24 pymatgen-core==2026.10.31
mkdir -p raw
curl -fL https://ndownloader.figshare.com/files/38521619 -o raw/jdft_3d-12-12-2022.json.zip
curl -fL https://ndownloader.figshare.com/files/40389173 -o raw/X_dft_3d.csv.zip
bash run.sh --raw-dir raw --refit --out /tmp/neighbor-geometry
```

### Container for the cached geometry path

```bash
docker build -t crystal-neighbor-stack .
mkdir -p output
docker run --rm -v "$(cd ../../benchmarks/AI/SinglePropertyPrediction && pwd):/benchmarks:ro" \
  -v "$PWD/output:/output" crystal-neighbor-stack
```

## Inputs, fitting and limitations

- We removed JVASP-113961 and JVASP-116461 from the official training set because their IDs also occur in the test set. The clean training set has 44,567 entries. All 5,572 validation and 5,572 test entries are retained.
- `val.csv.gz` and `test.csv.gz` contain ID-indexed model outputs, structure features, distances and training-neighbor IDs. They contain no target columns. The validation table also has the fold index. IDs are used for alignment and retrieval.
- Our team's first stage consists of four multitask graph architectures (four- and five-layer angular and bond-update networks), each trained with two seeds. Columns beginning with `s` and `r` followed by a seed number contain the energy, direct gap, conditional positive gap and positive-gap probability. The four codes 401, 402, 501 and 502 identify the architectures. The second set used seeds offset by 1,000. The graphs use 12 periodic neighbors and angular features. A separate five-layer energy network supplies `specialist`. The auxiliary `v2_energy` comes from an earlier tree/graph ensemble. The two sets of XGBoost predictions for band gap have prefixes `tree_` and `new_`.
- For each target, we fit a residual correction with a smoothed absolute loss and L2 penalty. The design in `stack.py` uses disagreement between models and chemistry or structure features. We explored feature sets, regularization and retrieval scales on five validation folds grouped by reduced composition. The final coefficients use all validation entries. The fold estimates evaluate the second stage only.
- For retrieval, we search only the clean training set, restricted to the same reduced composition. Distance uses the distribution of the first 24 periodic interatomic distances, volume per atom, element-sensitive radial statistics and the 128 structural Matminer features. We take the median training label over near ties (distance at most 1.01 times the minimum plus 1e-8). The full list is stored in `neighbors`, separated by vertical bars. Disagreement with the regressor and larger structural distance reduce the neighbor weight. No match means zero weight.
- There are 2,207 test crystals whose composition occurs in the training set, including some very similar structures with distinct IDs. On the other 3,365, retrieval is inactive. The MAEs there are 0.028712 eV/atom and 0.096832 eV. This benchmark does not establish generalization to new chemical systems or experimental targets.

We used OpenAI Codex for coding, reproducibility checks and preparing this contribution.
