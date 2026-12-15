# dft_3d_ph_heat_capacity (JARVIS-Leaderboard) — staged locally, NOT submitted

**Result:** test MAE **1.4046** on all 1,205 official test ids (n_merged 1,205, no merge errors).
Scored once 2026-12-15T21:35:00Z, csv sha256 c4dcac23…521e (scoring/TEST_SCORINGS_hc.log).

| model | test MAE | note |
|---|---|---|
| **this entry (t6_gbdt_raw, LightGBM l2 num_leaves=31)** | **1.4046** | 3-seed blend, raw target |
| live #1 matminer_rf (re-scored here) | 5.2757 | reproduced exactly by the harness |
| matminer_xgboost | 5.4700 (per T6_SWEEP memo) | |
| alignn_model (re-scored here) | 9.6064 | reproduced exactly by the harness |
| pre-registered win rule (leader − 1 SE, also > 5%) | ≤ 4.78 | |

Win rule met by a very wide margin (73% under the leader). The harness reproduces matminer_rf's 5.2757 and alignn's
9.6064 exactly, so the metric is not systematically off.

## What was run (Stage A only)
- **Data:** JARVIS `dft_3d` (jdft_3d-12-12-2022.json, figshare file 38521619, sha256 d4c64660…). Streamed into RAM by
  frozen_script/hc_prep.py and decoded object-by-object; **only the `atoms` field** of the 12,054 benchmark ids was kept
  (no other DFT property retained — those are other boards' labels). Nothing was unzipped to disk (budget: disk ≥ 6 GiB).
- **Features (844):** label-free structure + composition descriptors from frozen_script/crys_feats.py (+ fx_feats.py),
  the same featurizer used for matbench_phonons/dielectric in baku_matbench. No MACE / pretrained-model descriptors were
  used (env CRYS_MD=0).
- **Model:** LightGBM. 8 configs were evaluated on the official val split (train-only fit); selection picked `raw|l2_31`
  (num_leaves 31, lr 0.03, 3000 trees, raw target). The test stage refit on TRAIN+VAL (3 seeds) and wrote the csv; it does
  not compute any metric. Scored once externally by scoring/score_once.py with an untouched rebuild.py (sha 456721bc…).
- **Val selection record** (frozen_script/hc_selection.json): best raw|l2_31 single 1.4751, 3-seed 1.4469; gate ≤4.6 PASS.

## Hypothesis note (honest)
The T6_SWEEP memo hypothesized a *per-atom* target would help. On val that was the wrong direction: per-atom best 2.52,
whereas the **raw per-cell target** gave 1.475 (and raw huber blew up at 5.99). Selection, made on val only, chose raw l2.

## Size-scaling (extensivity) check — how much does atom count alone explain? (train/val only, CEO 22:05Z)
The target is per-cell C_p, an **extensive** quantity (Dulong–Petit high-T limit ≈ 24.9 J/mol·K per atom), so one must
check the win is real signal and not just "count the atoms." Computed from TRAIN/VAL only (scripts/hc_sizecheck.py):

| predictor (fit on train, eval on val) | val MAE | R² |
|---|---|---|
| mean baseline | 40.84 | 0.00 |
| atom count, proportional `y = 17.20·n` | 51.78 | −0.96 |
| atom count, OLS `y = 58.38 + 6.214·n` | 32.54 | 0.31 |
| **our full crys_feats model (3-seed)** | **1.4469** | ~0.99 |

corr(n_atoms, C_p) on train = 0.593. So atom count alone explains only ~31% of the variance and is a *poor* predictor
(val MAE 32.5); our model is ~22× better. **The result is genuine composition/structure signal, not a size artifact** —
this refutes the "target mostly tracks cell size" worry. (Physically: C_p depends on the phonon spectrum / Debye temperature,
which composition and bonding set, not just atom count — that is exactly what crys_feats encodes.)

## Leakage check (structure-level, CEO/auditor request)
By structure hash (skey) over the official split: identical-structure overlap is train∩test **27** of 1205 test (2.2%),
train∩val 16, val∩test 2. These are duplicate/near-duplicate polymorph entries inherent to JARVIS `dft_3d`; the same
duplication is present for every board entry (incl. the matminer_rf leader), so the comparison is fair. Its effect on the
score is negligible: even if all 27 were predicted perfectly, the other 1178 test rows would still carry MAE ≈ 1.44.
There is no *pipeline* leakage: features are label-free (coords/elements only) and selection used train/val only.

## Disclosures
- **No MACE / no pretrained force field used**, so there is no MACE-MP-0 pretraining-overlap issue (Stage B was not run:
  Stage A already cleared the win bar by ~3.4 MAE, so the memo's "Stage B only if A not decisive" clause applied).
- Self-scored on public labels (the benchmark json ships test labels). Selection used train/val only; test scored once
  (lock file locks/dft_3d_ph_heat_capacity.scored).
- Leader's SE is large (0.49), i.e. heavy-tailed errors; our val error distribution p90 ≈ 3.4, max ≈ 60 (a few outliers),
  consistent with test 1.40. Nothing submitted; a PR needs the owner's decision.
