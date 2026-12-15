# hmof_co2 (JARVIS-Leaderboard, atomgptlab fork only) — staged locally, NOT submitted

**Result:** test MAE **0.3966** on all 13,766 official test ids (n_merged 13,766, no merge errors).
Scored once at 2026-12-15T21:20:09Z, csv sha256 7b9f5da1…b7c9 (see scoring/TEST_SCORINGS_hmof_co2.log).

| | MAE |
|---|---|
| **this entry (poregrid_lgbm refit)** | **0.3966** |
| live #1 alignn2_knn (re-scored here with the same harness) | 0.4687 |
| baseline_mean | 2.2327 |
| pre-registered win rule (5% under 0.4687) | ≤ 0.4453 |

Win rule met. The entry is 15.4% under the leader, about 10 leader-SE (the leader's SE is 0.0069, per T6_SWEEP.md).

## Which leader score is current (resolved 2026-12-15 21:01Z)
- atomgptlab/jarvis_leaderboard main @ 73a97740 (2026-12-10) has the hmof_co2 board, with 2 entries. #1 is alignn2_knn at 0.4687; its rendered page and my re-score agree.
- usnistgov/jarvis_leaderboard main @ 57afc55f has no hmof_co2 board, and the pages.nist.gov page returns 404.
- 0.4622 was the #1 on a *different* board, `hmof_max_co2_adsp` (matminer_xgboost). It is not the hmof_co2 bar.

## What was run
- The recipe is frozen from `baku_matbench/verified/jarvis_hmof_max_co2/frozen_gl_hmof_v1/gl_hmof_final.py` (sha ae1912af…). Hyperparameters are unchanged: a mean of LightGBM huber(seed 0), huber(seed 1) and l2(seed 0), with 3500/3500/4000 trees. The features are the cached, label-free poregrid descriptors (f_a/f_b).
- Only three things changed (frozen_script/hmof_co2_final.py, header diff): the split now comes from the official `hmof_co2.json` (sha e67bfa5e…); the output path; and the test stage no longer computes any metric.
- The val stage is a diagnostic only, with nothing selected from it: fit on TRAIN, VAL blend MAE 0.3986.
- The test stage refits on TRAIN+VAL and writes the csv. It was scored externally by `scoring/score_once.py`, which runs an **untouched** `rebuild.py` (sha 456721bc…, the same file as atomgptlab main) through `get_metric_value`. That harness re-scores alignn2_knn at exactly 0.4687.
- **Why a refit:** id `hMOF-34934` was in VAL for the earlier hmof_max_co2_adsp run and is in TEST here. This refit uses the hmof_co2 split end to end, so no test label touched training or selection.

## Disclosures
- Self-scored on public labels; the benchmark json ships test labels. Selection used only train/val, and the test set was scored exactly once (lock file in locks/).
- This is the same target as `hmof_max_co2_adsp`, a board we already hold: identical train ids, and 13,765 of the 13,766 test ids are shared. It adds a hMOF entry; it is not a new kind of result.
- The board exists on the fork only and has 2 entries.
- No MACE or other pretrained model is used, so there is no pretraining-overlap issue.
- Nothing has been submitted. A PR to atomgptlab/jarvis_leaderboard needs the owner's decision.
