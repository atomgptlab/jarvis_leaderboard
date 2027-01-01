# SimPhys-SuperCon — JARVIS-Leaderboard `supercon_chem_Tc`

Submission package for **SimPhys-SuperCon** on the [JARVIS-Leaderboard `supercon_chem_Tc`](https://atomgptlab.github.io/jarvis_leaderboard/AI/SinglePropertyPrediction/supercon_chem_Tc/) experimental superconducting critical temperature ($T_c$) benchmark (`AI/SinglePropertyPrediction/supercon_chem_Tc`, derived from the NIMS SuperCon database, 13,131 train / 3,283 test).

## Method Overview

**SimPhys-SuperCon** is a composition-only, **Dual-View Physics-Informed In-Context Learning** model built on the [SimPhys](https://github.com/simoje/SimPhys) framework and the open-source pre-trained tabular transformer **TabICLv2** (`tabicl==2.2.1`, BSD-3-Clause; Hugging Face checkpoint `jingang/TabICL` / `tabicl-regressor-v2-20260212.ckpt`).

- **Inputs & Physical Scope**: Requires only nominal chemical formulas. It uses **no crystal structures**, **no candidate-material DFT runs**, **no material-level DFT database lookups**, and **no transfer learning from external DFT datasets** (note: `simphys/domains/electronic.py` invokes `pymatgen.core.molecular_orbitals.MolecularOrbitals`, which uses NIST free-atom LDA reference orbital eigenvalues for isolated elements).
- **Deterministic Label-Free Formula Sanitizer (`simphys/domains/superconductivity.py`)**: Resolves archival SuperCon formatting typos (inline negative stoichiometries, OCR `!` before digits, trailing formal-charge/perturbation tags) and replaces archival unspecified-oxygen cuprate placeholders (`...OY` or bare multi-Cu `...O`/`O1`, flagged by `sc_o_unspecified`) with a charge-neutral stoichiometric approximation rather than spurious yttrium (`Y1`) or `O1`.
- **Dual-View Analytical Physics Representation**:
  1. **Full Physics View (299 descriptors on full train)**:
     - 157 inorganic electronic descriptors (`simphys/domains/electronic.py`: oxidation-state charge balance, Pauling ionicity, Butler–Ginley band centers, electronegativity-ordered 4-slot anion–cation tensors, bonding-valence rules, Bloch–Wilson parity proxies, and NIST free-atom orbital energies);
     - 57 modular superconductivity descriptors (`simphys/domains/superconductivity.py`):
       - **Block S1 (24 dims)**: Cuprate high-$T_c$ proxies — charge-balanced Cu valence, YBCO-123-inspired empirical chain–plane charge partitioning approximation ($p_{\text{plane}} = 0.16 + 0.75\,(v_{\text{Cu}} - 2.27)$, applied uniformly to 123/124-like RE-Ba-Cu-O formulas), Presland–Tallon parabolic dome $1 - 82.6\,(p_{\text{plane}} - 0.16)^2$, $n$-type electron-doped dome, $\text{CuO}_2$ layer-count proxy, heavy-metal charge-reservoir fractions (Hg/Tl/Bi/Pb), Attfield A-site cation radius variance $\sigma^2(r_A)$, composition-based pair-breaking proxy (Zn/Ni/Fe/Co/Mn/Pr relative to Cu), and cuprate subfamily flags (123/214/Bi/Tl/Hg);
       - **Block S2 (10 dims)**: Iron-based pnictide/chalcogenide proxies & magnetic pair-breaking — Fe $3d$ filling shift, anion covalent radius proxy (Lee-plot height), 1111/122/11 flags, $3d$ spin-moment scale, and rare-earth $4f$ de Gennes factor $(g_J - 1)^2 J(J+1)$;
       - **Block S3 (12 dims)**: Conventional BCS / Matthias rules — valence electron concentration ($e/a$) and dual-peak distances ($4.7$, $6.5$), isotope mass proxies ($\langle M^{-1/2}\rangle$, $M_{\min}^{-1/2}$, harmonic mass), analytical Debye temperature proxy $\sqrt{B/M}\,V_m^{1/6}$, light covalent phonon frameworks (B/C/N/H), and strong-coupling transition-metal fractions;
       - **Block S4 (11 dims)**: Chemical complexity, micro-doping scale ($-\ln c_{\min}$), weak-coupling non-oxide noble/alkali proxies, log mass dispersion, weighted elemental thermal conductivity, and `sc_o_unspecified`.
     - 85 train-fitted elemental atomic fractions.
  2. **Compact Superconductivity View (142 descriptors on full train)**: 57 superconductivity descriptors + 85 train-fitted elemental atomic fractions, offering an empirically complementary low-dimensional view alongside the full 299-descriptor representation.
- **Loss-Aligned Monotone Dual-Scale Inference & Symmetric Fusion**: Both views use `TabICLRegressor` (`n_estimators=32`, `output_type="median"`, `batch_size=1`, `random_state=42`) on both the raw target scale ($y$) and square-root scale ($\sqrt{y}$, inverted via $\max(\hat{z}, 0)^2$, preserving conditional-median equivariance for L1/MAE without over-compressing high-$T_c$ cuprates). The final model uses symmetric equal-weight averaging across two complementary feature views and two target scales:

  $$\hat{y} = 0.50\,\hat{y}_{\text{full-299d}} + 0.50\,\hat{y}_{\text{compact-142d}} = \frac{1}{4}\bigl(\hat{y}_{\text{full}}^{\text{raw}} + \hat{y}_{\text{full}}^{\text{sqrt}} + \hat{y}_{\text{comp}}^{\text{raw}} + \hat{y}_{\text{comp}}^{\text{sqrt}}\bigr)$$

  The configuration was selected using training-only cross-validation, with no blending weights optimized on the official test set. Test targets are excluded from feature construction, model fitting, configuration selection, and prediction. They are used solely for post-prediction evaluation and submission formatting.

## Official Held-Out Test Results (`N = 3,283`)

Compared against the top-5 published models on the [JARVIS-Leaderboard `supercon_chem_Tc` leaderboard](https://atomgptlab.github.io/jarvis_leaderboard/AI/SinglePropertyPrediction/supercon_chem_Tc/) as of 2027-01-01 (all 12 published entries independently re-scored from official prediction archives; JARVIS ranks officially by MAE, while RMSE and $R^2$ are supplementary metrics computed on the same predictions):

| Model | Status (as of 2027-01-01) | Test MAE ↓ (K) | Test RMSE ↓ (K) | Test $R^2$ ↑ | Relative MAE vs. Published Best |
|---|---|---:|---:|---:|---:|
| **SimPhys-SuperCon (this submission)** | Local official held-out evaluation | **4.0002** (`4.000234`) | **10.4683** | **0.8483** | **−6.14%** |
| [zim_boost](https://atomgptlab.github.io/jarvis_leaderboard/AI/SinglePropertyPrediction/supercon_chem_Tc/) | Published leaderboard #1 | 4.2619 (`4.261917`) | 10.6363 | 0.8434 | — |
| matminer_rf | Published leaderboard #2 | 4.8511 (`4.851130`) | 10.5940 | 0.8446 | +13.83% |
| matminer_xgboost | Published leaderboard #3 | 4.9295 (`4.929471`) | 10.5148 | 0.8470 | +15.66% |
| cfid_chem | Published leaderboard #4 | 5.0326 (`5.032619`) | 10.6506 | 0.8430 | +18.08% |
| ElemNet2_SC | Published leaderboard #5 | 5.1140 (`5.113973`) | 12.6001 | 0.7802 | +19.99% |

- **Paired statistical comparison vs. `zim_boost` (`N = 3,283`)**: $\Delta\text{MAE} = -0.2617\text{ K}$ (−6.14%); 10,000-resample paired sample bootstrap 95% CI $[-0.4526, -0.0756]\text{ K}$, and 50,000-resample chemical-system cluster bootstrap 95% CI $[-0.4575, -0.0701]\text{ K}$.
- **Composition-overlap sensitivity (post-hoc audit)**: The official random split contains 154 test records (4.69%) whose sanitized normalized atomic fractions match a training record (109 under raw `pymatgen` reduction, 3.32%). Excluding all 154 overlapping records (`N = 3,129`), SimPhys-SuperCon achieves MAE = `4.1319 K` vs. `4.4065 K` for `zim_boost` (−6.23%), maintaining the lowest MAE among all 12 published baselines.
- **Additional post-hoc diagnostic breakdowns (not official JARVIS sub-leaderboards)**:
  - Target regimes: $T_c > 0$ (`N = 2,523`): `3.6600 K` vs. `4.0483 K` for `zim_boost` (−9.59%); $T_c = 0$ records (`N = 760`, which in SuperCon include both non-superconductors and unreported-$T_c$ entries): `5.1297 K` vs. `4.9712 K`; exploratory high-$T_c$ slice $T_c \ge 77\text{ K}$ (`N = 248`): `8.3446 K` vs. `9.5034 K` (−12.19%).
  - Component views: Full-299d alone `4.0121 K`, Compact-142d alone `4.0736 K`, Dual-View `4.0002 K`.
  - Seen vs. unseen chemical systems: seen chemical systems (`N = 2,828`): `4.1514 K` vs. `4.4542 K` for `zim_boost` (−0.3029 K); unseen chemical systems (`N = 455`, element sets absent from training): `3.0608 K` vs. `3.0665 K` for `zim_boost` and `4.3932 K` for `matminer_rf` (gains over `zim_boost` on the official split are concentrated in seen chemical systems).
  - Author-defined post-hoc chemical groups vs. `zim_boost` (lowest MAE across all 5 groups among all 13 compared models):
    - Cuprates (`n = 1,087`): **`8.9364`** vs. `9.3566 K` (−4.5%)
    - Iron-based systems (`n = 303`): **`4.3547`** vs. `4.6421 K` (−6.2%)
    - Other compounds and intermetallics (`n = 1,371`): **`0.8704`** vs. `0.9924 K` (−12.3%)
    - Borides, carbides, and nitrides (`n = 359`): **`1.8350`** vs. `2.0931 K` (−12.3%)
    - Other oxides (`n = 163`): **`1.5178`** vs. `1.8569 K` (−18.3%)
- **Train-only 5-fold dual-CV progression (`N = 13,131`, `n_estimators = 16`)**:
  - Random 5-fold CV (`kfold_5`): Magpie (`4.3966`) → SimPhys Electronic (`4.3609`) → Full-299d (`4.2303`) / Compact-142d (`4.2411`) → Symmetric Dual-View (**`4.1771 ± 0.0790 K`**, RMSE `10.473 K`).
  - Chemical-system Group 5-fold CV (`chemsys_group_kfold_5`, zero chemsys overlap): Magpie (`7.2097`) → SimPhys Electronic (`6.7717`) → Full-299d (`6.6031`) / Compact-142d (`6.6110`) → Symmetric Dual-View (**`6.4846 ± 0.4234 K`**, −10.1% vs. Magpie, RMSE `13.304 K`).
- **Runtime**: `1,326.89 s` (`22.1 min`) end-to-end on a single consumer NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM, `batch_size=1`) for locked dual-view featurization, fitting, and inference on 13,131 train / 3,283 test samples (excluding dataset download, weight download, and prior train-only CV runs).

## Reproduction & Reference Environment

This submission bundles all required `simphys/` source files so no external `SimPhys` repository checkout is needed. First-time execution requires network access to install Python dependencies, fetch the SHA-256-verified official SuperCon dataset/split, and download the TabICLv2 checkpoint (`jingang/TabICL` / `tabicl-regressor-v2-20260212.ckpt`) from Hugging Face.

| Package / Component | Exact Reference Version |
|---|---|
| Python | `3.11.18` |
| `numpy` | `2.2.6` |
| `pandas` | `2.3.3` |
| `pymatgen` / `pymatgen-core` | `2026.10.24` / `2026.10.31` |
| `torch` | `2.6.0+cu124` |
| `tabicl` | `2.2.1` (`tabicl-regressor-v2-20260212.ckpt`) |
| `scikit-learn` / `scipy` *(env)* | `1.9.1` / `1.17.1` |

By default, `run.sh` / `run.py` writes reproduced predictions to `reproduced_predictions/AI-SinglePropertyPrediction-Tc-supercon_chem-test-mae.csv.zip` so the archived submission file in this directory is never overwritten accidentally:

```bash
pip install -r requirements.txt
sh run.sh --device cuda
# Or on CPU (or --device auto):
sh run.sh --device cpu
```

To write to a custom output path:

```bash
python run.py --device cuda --out-zip /tmp/simphys_supercon_repro.csv.zip
```

## License

MIT License — Copyright (c) 2026–2027 Simoje.
