# SimPhys-Mag2D — JARVIS-Leaderboard `mag2d_chem_magnetic_moment`

Submission package for **SimPhys-Mag2D** on the [JARVIS-Leaderboard `mag2d_chem_magnetic_moment`](https://atomgptlab.github.io/jarvis_leaderboard/AI/SinglePropertyPrediction/mag2d_chem_magnetic_moment/) benchmark (`AI/SinglePropertyPrediction/mag2d_chem_magnetic_moment`, DFT-computed total magnetic moment in $\mu_B$ per 10-atom unit cell derived from Materials Cloud [`10.24435/materialscloud:2019.0020/v1`](https://doi.org/10.24435/materialscloud:2019.0020/v1), 180 train / 46 test).

## Method Overview

**SimPhys-Mag2D** is a composition-only **Physics-Informed In-Context Learning** model built on the [SimPhys](https://github.com/simoje/SimPhys) framework and the open-source pre-trained tabular transformer **TabICLv2** (`tabicl==2.2.1`, BSD-3-Clause; Hugging Face checkpoint `jingang/TabICL` / `tabicl-regressor-v2-20260212.ckpt`).

- **Inputs & Physical Scope**: Requires only nominal chemical formulas (no 3D crystal structures, no candidate-material DFT runs, and no material-level DFT database lookups; `simphys/domains/electronic.py` invokes `pymatgen.core.molecular_orbitals.MolecularOrbitals`, which uses NIST free-atom LDA reference orbital eigenvalues for isolated elements).
- **Analytical Physics Representation (`220` non-constant descriptors on the 180-sample training split)**:
  - **149 non-constant inorganic electronic descriptors** (`simphys/domains/electronic.py`);
  - **37 non-constant analytical 2D octahedral magnetism descriptors** (`simphys/domains/magnetism.py`, 42 total prior to train-only zero-variance filtering):
    - **Block M1**: Sublattice fractions, $3d/4d/5d$ group/period indicators, formal charge-balanced oxidation state $z_{M_2}$, and effective $d$-electron counts ($d^n$);
    - **Block M2**: Octahedral crystal-field high-spin and low-spin unpaired electron counts, period-adapted spin-moment proxy ($3d$ high-spin vs. $4d/5d$ low-spin), free-atom Hund's-rule unpaired-electron count ($2S$), ferromagnetic ($\mu_1 + \mu_2$) and ferrimagnetic ($|\mu_1 - \mu_2|$) coupling bounds, and high-spin $e_g$ occupancy;
    - **Block M3**: Qualitative Goodenough–Kanamori–Anderson $90^\circ$ superexchange proxies, heuristic Stoner tendency scale, relativistic spin–orbit coupling scaling $(Z/24)^4$, ligand–metal electronegativity difference, covalent radius mismatch, and first ionization energy;
    - **Block M4**: $p$-block dimer valence electron count, electron/hole doping deviation relative to group-14 dimers, and dimer electronegativity/radius asymmetry;
  - **34 train-fitted elemental atomic fractions**.
- **Protocol & Loss-Aligned Inference**: The candidate set (5 pre-specified TabICLv2 configurations `C1`–`C5`) and model-selection criteria were specified in a locally version-controlled protocol before evaluation. Model selection was performed exclusively on the official 180-sample training partition via 25-fold `RepeatedKFold(n_splits=5, n_repeats=5, random_state=42)` (MAE with a $0.001\,\mu_B$ simplicity tie-break), automatically selecting `C3_full_elec_mag` (`TabICLRegressor`, `n_estimators=32`, `output_type="median"`, raw scale with non-negative clipping, `batch_size=4`, `random_state=42`). Test targets are excluded from feature construction, model fitting, configuration selection, and prediction. They are used solely for post-prediction evaluation and submission formatting.

## Official Held-Out Test Results (`N = 46`)

Compared against the top-5 published models on the [JARVIS-Leaderboard `mag2d_chem_magnetic_moment` leaderboard](https://atomgptlab.github.io/jarvis_leaderboard/AI/SinglePropertyPrediction/mag2d_chem_magnetic_moment/) and open PRs as of 2027-01-02 (independently re-scored from official prediction archives; JARVIS ranks officially by MAE in $\mu_B$ per 10-atom unit cell, while RMSE and $R^2$ are supplementary metrics):

| Model | Status (as of 2027-01-02) | Test MAE ↓ ($\mu_B$) | Test RMSE ↓ ($\mu_B$) | Test $R^2$ ↑ | Relative MAE vs. Published Best |
|---|---|---:|---:|---:|---:|
| **SimPhys-Mag2D (this submission)** | Local official held-out evaluation | **0.2350** (`0.235019`) | 0.7020 | 0.6253 | **−21.59%** |
| [RadarAI](https://github.com/atomgptlab/jarvis_leaderboard/pull/78) | Open [PR #78](https://github.com/atomgptlab/jarvis_leaderboard/pull/78) | 0.2576 (`0.257576`) | 0.7297 | 0.5952 | −14.07% |
| [SitePair-KR](https://github.com/atomgptlab/jarvis_leaderboard/pull/70) | Open [PR #70](https://github.com/atomgptlab/jarvis_leaderboard/pull/70) | 0.2815 (`0.281526`) | 0.7245 | 0.6009 | −6.08% |
| [ElemNet2_TL](https://atomgptlab.github.io/jarvis_leaderboard/AI/SinglePropertyPrediction/mag2d_chem_magnetic_moment/) | Published leaderboard #1 | 0.2997 (`0.299741`) | 0.7237 | 0.6018 | — |
| BNet | Published leaderboard #2 | 0.3203 (`0.320349`) | 0.7113 | 0.6153 | +6.88% |
| BRNet | Published leaderboard #3 | 0.3304 (`0.330350`) | 0.7059 | 0.6212 | +10.21% |
| matminer_rf | Published leaderboard #4 | 0.3455 (`0.345463`) | 0.7262 | 0.5991 | +15.25% |
| matminer_xgboost | Published leaderboard #5 | 0.3472 (`0.347166`) | **0.6732** | **0.6554** | +15.82% |

- **Statistical & sensitivity diagnostics (post-hoc audit on `N = 46`)**:
  - Note on supplementary metrics: SimPhys-Mag2D achieves the lowest official primary metric (MAE), whereas `matminer_xgboost` achieves lower RMSE (`0.6732`) and higher $R^2$ (`0.6554`).
  - Paired 100,000-resample bootstrap 95% CIs on $\Delta\text{MAE} = \text{SimPhys} - \text{ref}$: vs. `SitePair-KR` $[-0.0690, -0.0264]\,\mu_B$ (38/46 wins); vs. `RadarAI` $[-0.0535, +0.0049]\,\mu_B$ (23 wins / 23 losses); vs. `ElemNet2_TL` $[-0.1804, +0.0360]\,\mu_B$ (35/46 wins). Because $N = 46$ is small, confidence intervals against `RadarAI` and `ElemNet2_TL` span zero.
  - Overlap & leave-one-out robustness: Excluding the single train/test duplicate formula (`Cr1Tc1Sn2Te6`, `N = 45`) yields MAE = `0.2402` (still lowest); leaving out any single test record (46/46) or any single transition-metal substituent (19/19) preserves the lowest MAE across all 14 compared models.
  - Physical boundary case: `V1Cr1Si2Te6` (`y_true = 1.016`, `y_pred = 5.100`, error `4.084` $\mu_B$) accounts for 37.8% of total absolute error and 73.6% of total squared error; original Materials Cloud spin labels confirm antiparallel ordering for `V1Cr1Si2Te6` versus parallel ordering for `V1Cr1Ge2Te6` (`5.078`) and `V1Cr1Si1Ge1Te6` (`5.110`) in training. Excluding this single record yields MAE = `0.1495` $\mu_B$.
- **Train-only CV summary (`N = 180`, `cv_n_estimators = 16`, CPU)**:
  - `RepeatedKFold(5×5)` (25 folds): Atomic fractions (`0.3512`) → `C1` Electronic+Atomic (`0.2428`) → `C2` Compact Magnetism (`0.2322`) → Magpie (`0.2315`) → **`C3` Full Electronic+Magnetism (`0.2275`)** (−6.32% over `C1`, −1.72% over Magpie). Equal-weight Dual-View (`C4` `0.2277`, `C5` `0.2281`) did not outperform the best single view on this benchmark (a negative result for the pre-specified Dual-View hypothesis).
  - Unseen transition-metal extrapolation (`GroupKFold` by substituent $M$, 5 folds): Atomic fractions (`0.7914`) → `C1` (`0.4589`) → Magpie (`0.4548`) → `C3` (`0.4547`) → `C2` Compact Magnetism (**`0.4175`**, −8.2% vs. Magpie and `C3`; advantage persists when excluding the shared `Cr` group: `0.3908` vs. `0.4220`). Note that all 19 substituents in the official 46-sample test set appear in the training set.
- **Runtime**: Final locked `C3` featurization and prediction runs in **`27.8 s` on CPU** (prior 30-fold train-only candidate selection required ~41 min on CPU).

## Reproduction & Reference Environment

This submission bundles all required `simphys/` core source files so no external `SimPhys` repository checkout is needed. First-time execution requires network access to install Python dependencies, fetch the SHA-256-verified official `mag2d_chem` dataset/split, and download the TabICLv2 checkpoint (`jingang/TabICL` / `tabicl-regressor-v2-20260212.ckpt`) from Hugging Face.

| Package / Component | Exact Reference Version |
|---|---|
| Python | `3.11.18` |
| `numpy` | `2.2.6` |
| `pandas` | `2.3.3` |
| `pymatgen` / `pymatgen-core` | `2026.10.24` / `2026.10.31` |
| `torch` | `2.6.0+cu124` |
| `tabicl` | `2.2.1` (`tabicl-regressor-v2-20260212.ckpt`) |
| `scikit-learn` / `scipy` *(env)* | `1.9.1` / `1.17.1` |

By default, `run.sh` / `run.py` runs on CPU (~30 s) and writes reproduced predictions to `reproduced_predictions/AI-SinglePropertyPrediction-magnetic_moment-mag2d_chem-test-mae.csv.zip` without overwriting the archived submission ZIP:

```bash
pip install -r requirements.txt
sh run.sh
# Or explicitly:
python run.py --device cpu --out-zip /tmp/simphys_mag2d_repro.csv.zip
```

## License

MIT License — Copyright (c) 2026–2027 Simoje.
