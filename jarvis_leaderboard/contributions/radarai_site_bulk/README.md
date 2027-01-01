# RadarAI SiteBulk

SiteBulk uses the atomic structure of a crystal to estimate its Voigt bulk
modulus in the JARVIS-DFT 3D benchmark.

## Reproduction

Start in this directory with Python 3.11. The validation and test commands
each fit the full ensemble from scratch.

```sh
python3 -m pip install -r requirements.txt
sh run.sh --validate
sh run.sh --output sitebulk-results
```

Choose a new output directory for each run. The optional arguments
`--source`, `--split` and `--elements` accept existing local copies of
the public [JARVIS-DFT data](https://ndownloader.figshare.com/files/38521619),
[benchmark split](https://raw.githubusercontent.com/atomgptlab/jarvis_leaderboard/2a29d295627b55ce7ba6813f0855582e582a38a8/jarvis_leaderboard/benchmarks/AI/SinglePropertyPrediction/dft_3d_bulk_modulus_kv.json.zip)
and [PubChem periodic table](https://pubchem.ncbi.nlm.nih.gov/rest/pug/periodictable/CSV).
The runner checks their SHA-256 digests. Without local paths, it downloads
these inputs. If a live source changes, provide the matching original snapshot.

## Training

From the JARVIS-DFT archive we extract only the lattice, atomic positions,
coordinate convention and element symbols. The entry identifiers link the
structures to the benchmark split. The runner excludes training compositions
that also occur in validation or test, even when the crystal structures
differ. It similarly removes validation formulas present in the test split.
The resulting training set contains 13,274 materials. Only its labels and
feature statistics enter each fit. The validation set of 1,781 materials
informed the ensemble choice. The final predictions cover all 1,968 test
identifiers. Test labels are never decoded by the runner.

For each site we construct 24 periodic neighbors and describe their
distances, directions, relative radii and chemical differences. The site
encoder pools the means and smoothed standard deviations of hidden
activations into a crystal representation. A second network learns a
correction to a volume-dependent estimate of the log modulus. Eight fits
vary in width, initialization, feature scaling, loss or training schedule.
The result is the pointwise median of their predictions.

The development MAE was 7.98356004. Local evaluation using the benchmark
scoring function produced a test MAE of 8.0324. The recorded time covers
loading cached inputs, feature extraction, training, prediction and
writing the ZIP archive on one CPU thread. A different numerical library
or platform may change the last digits of the predictions.

RadarAI developed this method and generated the code with OpenAI Codex.
The metadata uses a public GitHub commit address. Please direct questions
to the pull request.
