# RadarAI Magnetic

This entry estimates `magnetic_moment` from chemical formulas on the
JARVIS `mag2d_chem` benchmark. It uses only Python's standard library.

## Reproduction

Use Python 3.11. From this directory run the following commands.

```sh
sh run.sh --validate
sh run.sh
```

The first command performs grouped cross-validation on training examples.
The second writes the prediction archive here. Pass `--output /absolute/path`
to keep the supplied archive intact. The Dockerfile supports a mounted
output directory.

```sh
docker build -t radarai-magnetic .
docker run --rm -v "$PWD:/out" radarai-magnetic --output /out
```

The script verifies the SHA-256 digest of each input. Provide absolute
paths to local copies for an offline run.

* `--source` [JARVIS mag2d_chem, Figshare file 40720004](https://doi.org/10.6084/m9.figshare.22976285.v1)
* `--split` [Benchmark archive at revision 2a29d29](https://raw.githubusercontent.com/atomgptlab/jarvis_leaderboard/2a29d295627b55ce7ba6813f0855582e582a38a8/jarvis_leaderboard/benchmarks/AI/SinglePropertyPrediction/mag2d_chem_magnetic_moment.json.zip)

## Data separation

Only formula strings and record identifiers are extracted from the source
archive. The script reads the test keys to exclude any matching reduced
chemical formulas from training. It then reads only the retained training
labels from the benchmark. Identifiers are used only for joining records
and writing output rows. The predictor uses integer element counts.

The official split has 180 training rows and 46 test rows. One training
row shares a reduced formula with the test set. We remove it before
fitting. The remaining 179 rows cover 178 reduced formulas and 177
distinct descriptors. The 46 test IDs cover 45 reduced formulas.

## Method

We normalize to six tellurium atoms and remove one chromium atom and
six tellurium atoms. The remaining transition metal and two main-group
elements define the descriptor. The transition metal and the combined
valence of the main-group pair determine a neighborhood. Within each
neighborhood, the weight decays exponentially with distance in the two
periods and in the difference between the two group numbers.

A weighted median anchors each prediction. A weighted average of
residuals clipped to ±0.22 corrects the median. For empty neighborhoods
we borrow predictions from nearby transition metals with matching
main-group valence when available.

Seven repeated five-fold splits keep identical descriptors together.
These development scores guided parameter selection. The mean development
MAE was 0.20557283. The official scoring function yielded a local test
MAE of 0.2576. With cached inputs, the recorded runtime covers data
loading, training, prediction and archive generation on one CPU thread.

RadarAI developed this method and generated the code with OpenAI Codex.
Please use the GitHub pull request for questions. Metadata uses a public
GitHub commit address.
