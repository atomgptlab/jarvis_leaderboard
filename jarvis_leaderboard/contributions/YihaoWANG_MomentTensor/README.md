# Joint moment-tensor fits for the mlearn force-field benchmarks

Yihao WANG

This contribution fits one scalar potential for each of Cu, Ge, Li, Mo, Ni and Si. The same potential supplies the cell energy and its analytical position and strain derivatives for an element's three prediction files.

## Reproduction

Use Python 3.14 with the packages in `requirements.txt`. From this directory run

```sh
python -m pip install -r requirements.txt
python -B check_gradients.py
bash run.sh --out reproduced
```

The first command installs the dependencies. The second checks directional derivatives and invariance on a synthetic periodic cell. The last command downloads the pinned JSON files into memory, checks their digests, fits the models from scratch and generates 18 CSV archives. Without `--out`, archives are written to this directory. For an offline run, add `--source /path/to/data` with the twelve files named as in `checksums.json`. To run one element append `--elements Si`. Python entry point `run.py` accepts the same flags. Allow for initial Numba compilation and some last-digit variation across numerical libraries and machines.

## Data and units

The [mlearn dataset](https://github.com/materialyzeai/mlearn/tree/10c427a5480c6281c15c64efaf869b03be04818f/data) comes from [Zuo et al., J. Phys. Chem. A 124 (2020)](https://doi.org/10.1021/acs.jpca.9b08723). Only the training structures and their labels enter fitting. The inference path passes only test structures to the model. The upstream files include public test labels, so these are reproducible fixed-split benchmark comparisons. IDs serve solely to align predictions with benchmark records.

- Energies are total cell energies in eV. The fit uses energy per atom.
- Forces in eV/angstrom are the negative position gradients in site and Cartesian order.
- Stress entries in kbar are negative strain derivatives times 1602.1766208 divided by the cell volume in cubic angstroms.

The raw data have two distinct shear-order conventions. To resolve them we compared preliminary energy-and-force fits against **training** stresses. Following the three normal components, the observed order is xy, yz, xz for Li, Si and Ge, and xy, xz, yz for Cu, Ni and Mo. The benchmark serializes the raw six slots into nine slots with zero-based indices `0,5,4,5,1,3,4,3,2`. We apply that expansion once at export. The serialized arrays should be interpreted in the benchmark's data convention.

## Model

The model follows [moment-tensor potentials](https://doi.org/10.1137/15M1054183). For each site it sums powers of bond directions weighted by Chebyshev radial functions and a squared cosine cutoff. Scalar contractions of these moments yield rotation-invariant features. In addition to radial and pair contractions the basis includes scalar triple products, scalar multiples of pair contractions, vector-matrix-vector products and traces of matrix triples. A per-atom constant supplies the energy offset. All derivatives come from these same features.

We compared candidate basis sizes and residual weights with five-fold training-set validation using random seed 20261230, retaining whole structures within each fold. Force accuracy received extra weight when comparing the three validation errors. The final configurations are fixed in `run.py`. The refit solves a column-normalized ridge problem by augmented, pivoted QR. No model checkpoints or pretrained weights are needed.

Timings in `metadata.json` cover fitting, inference and writing on one CPU thread for each element, excluding downloads. The first element includes JIT compilation. Each of its three rows refers to the same joint run.
