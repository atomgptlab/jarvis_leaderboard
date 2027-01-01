# RadarAI ThermalSites

ThermalSites predicts `ph_heat_capacity` on the JARVIS-DFT 3D benchmark.
Three small neural networks each estimate a heat contribution per atomic
site. The program sums their site contributions per reduced formula unit
and averages the three predictions.

## Reproduction

Use Python 3.11 in a clean environment. Run from this directory.

```sh
python3 -m pip install -r requirements.txt
sh run.sh --validate
sh run.sh
```

The validation command checks the development split without producing
test predictions. The second command trains from scratch and writes the
submission archive here. Use `--output /absolute/path` to keep the supplied
archive intact. Docker users can build the supplied image and run it
with an output directory mounted at `/out`.

```sh
docker build -t thermal-sites .
docker run --rm -v "$PWD:/out" thermal-sites --output /out
```

The script verifies both input archives with SHA-256. For an offline run,
pass `--source` and `--split` with absolute paths to these files.

* [JARVIS-DFT 3D, Figshare file 38521619](https://ndownloader.figshare.com/files/38521619)
* [Heat capacity benchmark at revision 2a29d29](https://raw.githubusercontent.com/atomgptlab/jarvis_leaderboard/2a29d295627b55ce7ba6813f0855582e582a38a8/jarvis_leaderboard/benchmarks/AI/SinglePropertyPrediction/dft_3d_ph_heat_capacity.json.zip)

## Data separation

The only crystal inputs are element identities, cell vectors, coordinates
and the Cartesian-coordinate flag. IDs join the public files and identify
output rows. The predictor never uses IDs as features. It extracts keys
only from the test map. Only the optional validation run reads validation
values.

We exclude every training crystal whose reduced chemical formula occurs
in the validation or test split, including different polymorphs. We also
exclude validation formulas that occur in the test split. This leaves
8,447 training examples, 1,116 development examples and all 1,205 test
examples. No validation rows are added back for the final fit.

## Method and results

For each atomic site, the code finds its 24 nearest periodic neighbors.
It uses interatomic distances, directional moments and local contrasts in
elemental properties. Each network predicts a bounded heat deficit from
a per-atom reference of 24.943387854, with an initial dependence on mass
and nearest-neighbor distance. The loss is a smoothed absolute error
with formula-size weighting. The ensemble uses three fixed seeds
(`31`, `211`, `131`) and averages weights near the end of each fit.

On the reference machine, the development MAE was 1.00645. The frozen
predictions scored 1.0990 MAE locally with the benchmark scoring function.
The reported runtime includes local archive reads, feature construction,
training and prediction on a single CPU thread. It excludes downloads
and dependency installation. Floating-point differences across platforms
can affect training.

RadarAI developed this method and generated the code with OpenAI Codex.
Please use the GitHub pull request for questions. The metadata uses
a public GitHub commit address.
