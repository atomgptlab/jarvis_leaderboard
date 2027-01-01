# SimPhys-Thermo — JARVIS-Leaderboard `ssub_formula_energy`

Submission package for **SimPhys-Thermo** on the [JARVIS-Leaderboard `ssub_formula_energy`](https://atomgptlab.github.io/jarvis_leaderboard/AI/SinglePropertyPrediction/ssub_formula_energy/) experimental formation energy benchmark (`AI/SinglePropertyPrediction/ssub_formula_energy`, SGTE Solid SUBstance database, 1,381 train / 345 test).

## Method Overview

**SimPhys-Thermo** is a composition-only, **Dual-View Physics-Informed In-Context Learning** model built on the [SimPhys](https://github.com/simoje/SimPhys) framework and the open-source pre-trained tabular transformer **TabICLv2** (`tabicl==2.2.1`, BSD-3-Clause; Hugging Face checkpoint `jingang/TabICL` / `tabicl-regressor-v2-20260212.ckpt`).

- **Inputs & Physical Scope**: Requires only nominal chemical formulas. It requires **no crystal structures**, **no candidate-material DFT runs**, **no material-level DFT formation-energy lookups**, and **no transfer learning from large DFT datasets** (note: `simphys/domains/electronic.py` calls `pymatgen.core.molecular_orbitals.MolecularOrbitals`, which uses NIST free-atom LDA reference orbital eigenvalues for isolated elements).
- **Dual-View Physics Representation (label-free analytical descriptors)**:
  1. **Full Physics View (194 non-constant descriptors on SSUB train)**:
     - 156 inorganic electronic descriptors (`simphys/domains/electronic.py`: oxidation-state charge balance, Pauling ionicity, Butler–Ginley band centers, electronegativity-ordered 4-slot anion–cation tensors, bonding-valence rules, Bloch–Wilson parity proxies, and NIST free-atom orbital energies);
     - 38 modular thermochemical descriptors (`simphys/domains/thermodynamics.py`):
       - **Block T1 (16 dims)**: oxidation-state assignment, cumulative/marginal higher-order NIST ionization energies ($\sum_{k=1}^{z_+} I_k$, $I_{z_+}$, $I_2$, $I_3$), anion electron affinity gain, post-oxidation $d^0/d^5/d^{10}$ shell stability, and heavy-metal $6s^2$ inert-pair cation fraction;
       - **Block T2 (16 dims)**: NIST-JANAF/CRC standard elemental atomization enthalpies, Kapustinskii electrostatic lattice-energy proxy, Born–Haber cycle balance proxy, Fajans polarizing power, atomic dipole polarizability, covalent radius mismatch, Pauling pair-enthalpy proxy, and elemental reference flag;
       - **Block T3 (6 dims)**: Takeuchi–Inoue (2005) 75-element Miedema binary mixing enthalpy dual-track complement.
  2. **Compact Thermochemical View (38 descriptors: T1 + T2 + T3 only)**: Provides a complementary, compact representation focused on thermochemical interactions and bonding energetics.
- **Loss-Aligned Inference & Locked Fusion**: Both views use `TabICLRegressor` (`n_estimators=32`, `output_type="median"`, raw signed target scale, `random_state=42`) to align directly with the L1 (MAE) metric. Final prediction uses the pre-locked fusion:

  $$\hat{y} = 0.75\,\hat{y}_{\text{full-194d}} + 0.25\,\hat{y}_{\text{compact-38d}}$$

  Test targets are excluded from feature construction, model fitting, hyperparameter selection, and prediction. They are used only for post-prediction evaluation and submission formatting.

## Held-Out Official Test Results (`N = 345`)

Compared against the [JARVIS-Leaderboard SSUB leaderboard](https://atomgptlab.github.io/jarvis_leaderboard/AI/SinglePropertyPrediction/ssub_formula_energy/) and open submissions as of 2027-01-01:

| Model | Status (as of 2027-01-01) | Test MAE ↓ (eV/atom) | Relative vs. Published Best |
|---|---|---:|---:|
| **SimPhys-Thermo (this submission)** | Local official held-out evaluation | **0.0784** (`0.078376`) | **−15.2%** |
| [RadarAI-FormulaEnergy](https://github.com/atomgptlab/jarvis_leaderboard/pull/78) | Open [PR #78](https://github.com/atomgptlab/jarvis_leaderboard/pull/78) | 0.0803 (`0.080277`) | −13.1% |
| [ElemNet2_TL](https://atomgptlab.github.io/jarvis_leaderboard/AI/SinglePropertyPrediction/ssub_formula_energy/) | Published leaderboard best | 0.0924 (`0.092423`) | — |
| BRNet | Published leaderboard #2 | 0.1143 (`0.114293`) | +23.7% |
| matminer_xgboost | Published leaderboard #3 | 0.1244 (`0.124397`) | +34.6% |

- **Full test metrics (`N = 345`)**: MAE = `0.078376 eV/atom`, RMSE = `0.135224 eV/atom`, $R^2 = 0.9857$, Max Error = `0.9508 eV/atom`.
- **Diagnostic subsets (post-hoc audit)**:
  - Compounds only (`N = 325`, excluding 20 elemental references): MAE = `0.0831 eV/atom` (vs. `0.0852` for RadarAI, `0.0939` for `ElemNet2_TL`).
  - Unseen chemical systems (`N = 168`, element sets absent from training): MAE = `0.0935 eV/atom` (−17.0% vs. `0.1127` for `ElemNet2_TL`).
- **Train-only 5-fold CV progression (`N = 1,381`)**:
  - Random 5-fold CV: Element fractions (`0.1270`) → Magpie (`0.0863`) → SimPhys Electronic (`0.0741`) → Full-194d (`0.0713`) → Dual-View Scheme A (**`0.0702`**).
  - Chemical-system Group 5-fold CV (zero chemsys overlap): Element fractions (`0.1479`) → Magpie (`0.1054`) → SimPhys Electronic (`0.0923`) → Full-194d (`0.0876`) → Dual-View Scheme A (**`0.0858`**, winning 5/5 folds over Full-194d).
- **Runtime**: `20.81 s` end-to-end on a single NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM) for locked two-view featurization, fitting, and inference on 1,381 train / 345 test samples (excluding dataset download, weight download, and prior train-only ablation runs).

## Reproduction & Reference Environment

This submission bundles all required `simphys/` core source files so no external `SimPhys` repository checkout is needed. First-time execution requires network access to install Python dependencies, fetch the SHA-256-verified official SSUB dataset/split, and download the TabICLv2 pre-trained regression checkpoint (`jingang/TabICL` / `tabicl-regressor-v2-20260212.ckpt`) from Hugging Face.

| Package / Component | Exact Reference Version |
|---|---|
| Python | `3.11.18` |
| `numpy` | `2.2.6` |
| `pandas` | `2.3.3` |
| `pymatgen` / `pymatgen-core` | `2026.10.24` / `2026.10.31` |
| `torch` | `2.6.0+cu124` |
| `tabicl` | `2.2.1` (`tabicl-regressor-v2-20260212.ckpt`) |
| `scikit-learn` / `scipy` *(env)* | `1.9.1` / `1.17.1` |

By default, `run.sh` / `run.py` writes reproduced predictions to `reproduced_predictions/AI-SinglePropertyPrediction-formula_energy-ssub-test-mae.csv.zip` so the archived submission file in this directory is never overwritten accidentally:

```bash
pip install -r requirements.txt
sh run.sh --device cuda
# Or on CPU (or --device auto):
sh run.sh --device cpu
```

To explicitly write to a custom output path:

```bash
python run.py --device cuda --out-zip /tmp/simphys_thermo_repro.csv.zip
```

## License

MIT License — Copyright (c) 2026–2027 Simoje.
