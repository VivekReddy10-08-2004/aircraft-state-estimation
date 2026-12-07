# Phase A results: pilot 2 (2023-01-16 18:00 UTC, Northeast)

Phase A of Task 7 runs the full four-estimator comparison end to end on one
hour of OpenSky data. Its purpose is to prove the pipeline, not to produce
findings. This document records what was run, the evidence that it ran
correctly, the results, and the limits on interpreting them.

| Item | Value |
| --- | --- |
| Status | Complete. Segmentation and post-segmentation pool-cap issues resolved (sections 9 and 14); zero-delay defect resolved (section 15); selection/reporting overlap resolved (section 16). |
| Runs | Original: 2026-12-01, 2 h 10 min 30 s; segmentation fix: 2026-12-02, 19 min 09 s; full-pool: 2026-12-02, 29 min 15 s; correction gate: 2026-12-03, 29 min 25 s; reporting split: 2026-12-03, 56 min 58 s |
| Code | Original `59434b4`; segmentation fix `7168209`; full-pool `bb8c0f4`; correction gate `e5a3183`; reporting split `effebca` |
| Data | one hour, partition `1673892000`, Northeast box |
| Evaluated partition | `validation` (dataset role `development_only`) |
| Scenario grid | 5 fixed delays × 4 packet-loss levels = 20 scenarios |
| Estimators | causal dead reckoning (DR), EKF, GRU, LSTM |
| Runner checks | all passed (the runner aborts on any failure) |

> **These are pipeline-check numbers, not project results.** Sections 2–8
> preserve the original run for comparison. Section 9 records the repaired
> rerun. Read [Caveats](#1-caveats-read-first) before quoting any figure.

## Contents

1. [Caveats (read first)](#1-caveats-read-first)
2. [Summary of results](#2-summary-of-results)
3. [Provenance and reproduction](#3-provenance-and-reproduction)
4. [Pipeline as run](#4-pipeline-as-run)
5. [Runner checks](#5-runner-checks)
6. [Recurrent training evidence](#6-recurrent-training-evidence)
7. [Detailed results](#7-detailed-results)
8. [Selection-overlap analysis](#8-selection-overlap-analysis)
9. [Resolved issue: trajectory fragmentation](#9-resolved-issue-trajectory-fragmentation)
10. [Defects fixed before this run](#10-defects-fixed-before-this-run)
11. [Runtime and resources](#11-runtime-and-resources)
12. [Artifact inventory](#12-artifact-inventory)
13. [Next steps](#13-next-steps)
14. [Full-pool rerun and data scaling](#14-full-pool-rerun-and-data-scaling)
15. [Resolved issue: zero-delay error](#15-resolved-issue-zero-delay-error)
16. [Resolved issue: selection/reporting overlap](#16-resolved-issue-selectionreporting-overlap)

---

## 1. Caveats (read first)

### 1.1 The EKF is untuned

The EKF is worse than dead reckoning in every scenario. At 5 s delay with no
loss, horizontal MAE is 28.5 m against DR's 19.0 m; vertical MAE is 6.7 m
against 4.5 m. EKF noise tuning is Phase E step 3 (validation only), so these
numbers are not an EKF result.

Development history: before the coordinate-frame fix (section 10.3), the same
comparison on a one-scenario check was 29.1 m vs 19.3 m horizontal and
24.1 m vs 8.2 m vertical. The frame fix, included in this run, removed most
of the vertical gap. The remaining gap is attributed to tuning.

### 1.2 Checkpoint selection overlaps evaluation

The original run chose checkpoints on 464 of the 1,887 evaluated validation
trajectories. After segmentation repair, the capped rerun used 91 of 348
(26.1%). The corrected full-pool run uses all 348 for checkpoint selection,
so selection and reporting now overlap completely. This is acceptable only
for this development pipeline and scaling check. Phase B must split
validation by aircraft into disjoint selection and reporting parts before
model comparisons are treated as results. **Resolved in `effebca`
(section 16):** checkpoints are now selected and scored on disjoint aircraft.

### 1.3 `development_only` is a label, not an exclusion

The configuration declares this hour `development_only`, and the runner
refuses `test` as the evaluation partition. Nothing in the runner itself
prevents hour `2023-01-16T18` from entering a later dataset. **Resolved in the
Phase B sampling plan:** the entire pilot date is excluded from every final
split. Aircraft seen in the pilot remain eligible on later dates because
cross-date airframe overlap is accepted by design; the final report includes a
pre-registered sensitivity analysis excluding those aircraft. The test
partition of this hour was evaluated once, for one scenario, during the first
smoke run (section 10.1), before the D7 fix.

### 1.4 Runtime and memory versus expectation

Expected before the run: about 2–2.5 h and 7–8 GiB peak. Measured:
**2 h 10 min 30 s (7,830 s)** and **8.16 GiB** (8,760,348,672 bytes) peak
resident memory, under the 16 GiB limit. Section 11 breaks the time down.

### 1.5 Further limits

- **One hour, one region, one training seed.** No confidence intervals.
  Differences of a few metres between models may be noise.
- **Trajectory fragmentation affected the original run** (section 9): a
  segmentation defect split tracks about 20× too often. The repaired rerun
  removes this limitation; sections 2–8 retain the original numbers only as a
  comparison baseline.
- **Same delay grid for training and evaluation.** Evaluation schedules use
  different seeds, but delays the models never saw (e.g. 7 s, 30 s) are
  untested.
- **Fixed delays only.** No observation arrives out of order, so the D4
  late-observation path (skip older events) was never exercised in this run
  (0 skipped observations in all 20 scenarios). Unit tests cover it.
- **Recurrent models add error at short horizons.** At 0 s delay the correct
  correction to dead reckoning is zero, yet GRU/LSTM horizontal MAE is
  11.1/6.0 m against DR's 0.0 m. Resolved by the correction gate
  (section 15); DR still leads at 2–5 s.
- **Timings are not latency.** Per-estimator times are end-to-end batch
  times. GRU/LSTM times exclude the ~75 s of window building they depend on.
- **Velocity and position frames.** Fixed in `59434b4` (section 10.3); runs
  before that commit are not comparable.

---

## 2. Summary of results

Mean horizontal position error (m) on targets predicted by all four
estimators, at 10% packet loss:

| Delay | DR | EKF | GRU | LSTM | Lowest |
| --- | --- | --- | --- | --- | --- |
| 0 s | **1.3** | 11.0 | 12.0 | 7.1 | DR |
| 2 s | **13.9** | 18.0 | 18.3 | 16.0 | DR |
| 5 s | **19.4** | 28.9 | 21.5 | 20.8 | DR |
| 10 s | 36.9 | 55.2 | **34.8** | 36.3 | GRU |
| 15 s | 64.0 | 90.2 | **60.1** | 64.0 | GRU |

Observations (to be confirmed in Phase E):

1. **Delay dominates; packet loss barely matters.** Going from 0% to 20% loss
   adds 1–3 m. At 1 Hz a lost packet adds about 1 s to the prediction
   horizon.
2. **Dead reckoning is best up to 5 s** on mean error, and best at every delay
   on **median** error (23.8 m vs GRU 33.5 m at 15 s, no loss).
3. **The GRU's advantage at 10–15 s is a tail effect.** At 15 s (no loss) its
   95th-percentile error is 206 m against DR's 327 m, and its RMSE 104.9 m
   against 134.9 m, while its median is worse. The recurrent models handle
   manoeuvres better and straight flight worse.
4. **The GRU's 10–15 s advantage holds on trajectories never used for
   checkpoint selection** (section 8). The LSTM's parity with DR partly does
   not.
5. **The EKF is last** in horizontal error everywhere (untuned, see 1.1).
6. **Vertical error is close** for DR, GRU and LSTM (12.1–12.6 m at 15 s).
7. **Coverage falls with delay** (1.000 → 0.862 for DR/EKF from 0 s to 15 s)
   because early targets in each trajectory have nothing arrived yet; short
   trajectories (section 9) amplify this.

---

## 3. Provenance and reproduction

### 3.1 Code

| Item | Value |
| --- | --- |
| Commit | `59434b4` "enhance ENU coordinate conversion and velocity calculations" |
| Commit time | 2026-12-01 19:38:39 −0500 |
| Run start | 2026-12-01 19:44:44 −0500 (output directory creation) |
| Working tree during run | clean (checked at 20:39) |
| Entry point | `compare-estimators` → `aircraft_state_estimation.comparison_pipeline:main` |

Code changed after the run (GPU-resident training, early stopping, parallel
scenarios) is not part of this result.

### 3.2 Input data

| Item | Value |
| --- | --- |
| Source | OpenSky Trino, `state_vectors_data4` |
| Hour partition | `1673892000` (2023-01-16 18:00–19:00 UTC) |
| Region | lat 39.0–45.5°, lon −76.0 to −66.0° |
| Ingestion run ID | `e96441dced704fedb6e0f6da1165e226` |
| Ingestion time | 2026-11-30 23:38:39 UTC |
| Normalized rows | 1,543,569 |
| Cleaned rows | 1,227,475 |
| Unique aircraft (manifest) | 1,059 |
| Timestamp range | 1673892001 – 1673895599 |
| Cleaning | ground states removed; contact/position age ≤ 15 s; ground speed ≤ 400 m/s; vertical rate ≤ 100 m/s; duplicate aircraft-timestamps removed |

### 3.3 Environment

| Component | Version |
| --- | --- |
| OS | Linux 6.8.0-38-generic, glibc 2.39 |
| CPU | Intel Core i9-14900, 32 logical CPUs |
| RAM | 31 GiB |
| GPU | NVIDIA GeForce RTX 4090, 24,564 MiB, driver 535.183.01 |
| Python | 3.12.4 |
| PyTorch | 2.11.0+cu128 (CUDA 12.8, cuDNN 9.19.0) |
| NumPy / pandas | 2.5.4 / 3.0.6 |
| pyproj / pyarrow | 3.8.0 / 26.0.0 |

### 3.4 Checksums (SHA-256)

| File | SHA-256 |
| --- | --- |
| `ingestion/…/cleaned.parquet` | `90c08cba6596679d467ae562ad2d3ef4ad5cc0c60aee55b33c8419233bbe5eb3` |
| `ingestion/…/normalized.parquet` | `4e66765626f7dfe5fcb6c74a8776cfa89145ce090bc38734fdcd592d558c7f2c` |
| `ingestion/…/ingestion-manifest.json` | `18c038a424023ee558144b7fe2474c112c562d531cc0431ffbb9cce44bb9597d` |
| `comparison/…/run-report.json` | `2c6d8fa80306deb633de58820b259abe8810910efb74a08a793f041d645bbfd5` |
| `comparison/…/metrics.csv` | `32b01e69bd0e99b13f2eabc6cf3f5227786988aecdda171c416c4de527f46d0d` |
| `comparison/…/models/gru.pt` | `c4a477bd84a2f19f8744e57e1961dc6a8a57648423f70b45b26a6be5e978f431` |
| `comparison/…/models/lstm.pt` | `939319cb1bf0a6af61847bc1a8506013721a7a0a4766f5d66ff1af704cff0729` |
| `comparison/…/prepared/observations.parquet` | `eda2576b2e53b63104f6ee0c892bdd1dbc7ef6280b4eddb62111774ab35c9634` |
| `comparison/…/prepared/split-manifest.parquet` | `c996e498ee8a21d033ac75840a7edb033d5ef9d26b07a2eb44427cef9b8de21a` |
| `comparison/…/prepared/trajectory-summary.parquet` | `e7a916d5ac7d296ac6130a3f9f3bb4c8b47c62f0d8b1e38e0599bed9bfbc23c4` |

Paths are relative to `artifacts/`. The evaluation target key set (all
`(trajectory_id, event_time_s)` pairs) hashes to
`b6624fbc14eb90f6d0819f81306d16bf39ce74457efc9c3f23a10ea519b7c0e3`, identical
in every scenario.

### 3.5 Reproduction

```bash
git checkout 59434b4
# requires artifacts/ingestion/trino-pilot2-2023-01-16T18-northeast
# with the cleaned.parquet checksum above
/usr/bin/time -v uv run compare-estimators \
  --config configs/comparison-pilot2-1hz.yaml
```

Schedules, windows, DR and EKF are deterministic given the seeds. GRU/LSTM
training on CUDA uses cuDNN recurrent kernels, which are not guaranteed
bit-reproducible, so recurrent metrics may differ slightly on a rerun.

---

## 4. Pipeline as run

### 4.1 Configuration (`configs/comparison-pilot2-1hz.yaml` at `59434b4`)

| Section | Settings |
| --- | --- |
| Trajectory | max gap 120 s; max implied ground speed 450 m/s; max implied vertical speed 100 m/s; min 6 points; boundary tolerance 10 s |
| Split | by aircraft, 70/15/15, seed 42 |
| Windows | 30 history steps (1 Hz); at least 2 observations |
| Recurrent | hidden 64, 1 layer, dropout 0, Adam lr 0.001, batch 256, 25 epochs, seed 42, CUDA |
| Scenarios | delays 0/2/5/10/15 s × loss 0/0.05/0.10/0.20; training seeds 10000–10019, evaluation seeds 20000–20019 |
| Mixture | 50,000 training + 10,000 validation windows per scenario |
| Evaluation | partition `validation`, role `development_only` |

### 4.2 Data lineage

| Stage | Rows | Trajectories | Notes |
| --- | --- | --- | --- |
| Cleaned input | 1,227,475 | n/a | from ingestion |
| Preliminary segmentation (`timestamp_s`) | 1,227,475 | 21,226 | see section 9 |
| Repeated-position reduction | 992,965 | n/a | 234,510 repeated rows removed; 0 missing, 0 backward position times |
| Final segmentation (`event_time_s`) | 992,965 | 21,943 | 10,728 short (< 6 points) |
| Eligible (non-short) | 967,349 | 11,215 | |

| Partition | Rows | Trajectories | Aircraft |
| --- | --- | --- | --- |
| train | 667,637 | 7,618 | 702 |
| validation | 150,995 | 1,887 | 152 |
| test | 148,717 | 1,710 | 149 |

Eligible data properties:

| Property | Value |
| --- | --- |
| Observation interval, median / p75 / p90 / p99 | 1.016 / 1.148 / 1.561 / 4.113 s |
| Trajectory length, p10 / median / p90 | 7 / 18 / 198 points |
| Trajectory duration, p10 / median / p90 | 6.8 / 23.2 / 245.7 s |
| Model altitude (baro, else geometric) | −15.2 m to 13,723.6 m |
| `up_m` range (includes Earth curvature in the local tangent plane) | −20,163 m to 10,835 m |

### 4.3 Estimator inputs

All four estimators consume the same persisted schedule and the same accepted
input stream: non-dropped observations ordered by `(arrival_time_s,
event_time_s)`, keeping only strictly increasing event times. At target time
`t` an estimator may use only accepted observations with `arrival_time_s ≤ t`.

| Estimator | Input | Output |
| --- | --- | --- |
| DR | newest arrived observation | constant-velocity extrapolation |
| EKF | all arrived observations, delay-compensated to arrival time | state predicted to `t`; state [E, N, U, speed, heading, vrate] |
| GRU / LSTM | last 30 arrived observations, positions relative to the newest | correction to the DR prediction, added back to the DR baseline |

Recurrent features: `east_m, north_m, up_m` (relative), `velocity_east_mps,
velocity_north_mps, velocity_up_mps`, `telemetry_age_s`, `simulated_delay_s`,
`missing_indicator`. The scenario ID is never a feature. Targets: six-state
correction to DR. Scaler fit on training-partition windows only, saved in the
checkpoint.

### 4.4 Scenario schedules

All 20 evaluation schedules cover the 150,995 validation observations.
Schedule hashes are SHA-256 over a canonical CSV serialization (first 16 hex
digits shown).

| Delay (s) | Loss | Seed | Scenario ID | Schedule SHA-256 | Windows | Skipped late |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 0.00 | 20000 | `61377cf39c2e4274` | `72b39225db1881a9…` | 149,085 | 0 |
| 0 | 0.05 | 20001 | `cf6a596e3368027e` | `471373617322233f…` | 148,886 | 0 |
| 0 | 0.10 | 20002 | `0622124a6b576634` | `63b17f66ee986a4e…` | 148,683 | 0 |
| 0 | 0.20 | 20003 | `2afde679dbd3b325` | `a271ae9bbfa834a6…` | 148,149 | 0 |
| 2 | 0.00 | 20004 | `d0009e78d282da85` | `154f7ccb75f652db…` | 144,906 | 0 |
| 2 | 0.05 | 20005 | `5e1b8f7ec48b0e46` | `6e0c78f7775af55c…` | 144,708 | 0 |
| 2 | 0.10 | 20006 | `02f8d093f0c698b2` | `074cf7a967a84b54…` | 144,498 | 0 |
| 2 | 0.20 | 20007 | `26e7b746eaa4a135` | `9065f4101830eebf…` | 143,969 | 0 |
| 5 | 0.00 | 20008 | `d6ee21b1f449217f` | `476396f022aa5d03…` | 140,249 | 0 |
| 5 | 0.05 | 20009 | `5df5f8a04a59acb0` | `b402e51ee59bd272…` | 140,051 | 0 |
| 5 | 0.10 | 20010 | `2617dbd63b380f04` | `61aa2b133d74def2…` | 139,865 | 0 |
| 5 | 0.20 | 20011 | `fc3dae8bbc9b6755` | `e333170c0df1ae1e…` | 139,317 | 0 |
| 10 | 0.00 | 20012 | `204f97a4152217ed` | `0a05f1833ded1e1f…` | 133,802 | 0 |
| 10 | 0.05 | 20013 | `7d52ca6e55b8fc28` | `a21b283c4900824f…` | 133,620 | 0 |
| 10 | 0.10 | 20014 | `b2e974a8a87583a5` | `7a44627b7e3aff07…` | 133,520 | 0 |
| 10 | 0.20 | 20015 | `5e5d6bd8752ce6ea` | `a42d2dada8e83cda…` | 133,142 | 0 |
| 15 | 0.00 | 20016 | `d79ba21043b0423b` | `b57a0c589873dc46…` | 128,815 | 0 |
| 15 | 0.05 | 20017 | `42ac847edf2ab47d` | `0936b869ea9dc4cd…` | 128,692 | 0 |
| 15 | 0.10 | 20018 | `302fc9b4a369062c` | `787fa41f9ae61df4…` | 128,557 | 0 |
| 15 | 0.20 | 20019 | `4e5ec3ece4b15cc6` | `b4ec44e770a49bb4…` | 128,224 | 0 |

Full hashes are in `run-report.json` and each
`schedules/evaluation/<id>/schedule-manifest.json`. Training schedules (seeds
10000–10019) are in `schedules/training/`; 40 schedule manifests in total.

---

## 5. Runner checks

The runner asserts these on every run and aborts on failure. The run
completed, so all passed.

| Check | Enforcement | Evidence from this run |
| --- | --- | --- |
| No aircraft in more than one partition | `_assert_aircraft_split` | 0 of 1,003 eligible aircraft span partitions (recomputed independently) |
| Evaluation partition is not `test` | config loader and `run_comparison` | report: `evaluation_partition: validation` |
| Recurrent mixture has no test windows | assertion after mixture build | mixture: 1,000,000 train + 200,000 validation windows, 0 test |
| Training and evaluation seeds disjoint | assertion | 10000–10019 vs 20000–20019 |
| Persisted schedule hash matches after reload | `save_…` / `load_degradation_schedule` + assertion | 40 manifests verified |
| Estimators refuse mismatched input identity | `load_degradation_schedule` | all loads used the evaluation input identity |
| Target set identical across scenarios | target-key digest assertion | `b6624fbc…` in all 20 scenarios |
| No dropped observation in estimator input | `_assert_accepted_stream` | passed, 20 scenarios |
| Accepted event times strictly increasing | `_assert_accepted_stream` | passed, 20 scenarios |
| No prediction uses an unarrived observation | `_assert_prediction_causality` (all four models) | passed, 80 model-scenario runs |
| Metrics on common targets only | `_common_prediction_keys` | recomputed from prediction files; counts match the report |
| Scaler fit on training windows only | by construction (`fit_sequence_standardizer`) | not a runner assertion |

---

## 6. Recurrent training evidence

### 6.1 Training data

| Run | Train trajectories / rows | Validation trajectories / rows |
| --- | ---: | ---: |
| Original fragmented data | 2,325 / 201,294 | 464 / 40,021 |
| Segmentation fixed, old row cap | 388 / 200,096 | 91 / 40,193 |
| Segmentation fixed, full pool | **1,321 / 684,721** | **348 / 155,080** |

The old rule stopped adding trajectories after reaching four times the window
budget. Once trajectories became longer, that unchanged row threshold reduced
training to 388 of 1,321 available trajectories and validation to 91 of 348.
`bb8c0f4` removes the row cap: the normal run now uses every eligible train
and validation trajectory. Each of the 20 scenarios still samples exactly
50,000 train and 10,000 validation windows, for mixtures of 1,000,000 and
200,000 windows. Sections 6.2–6.3 preserve the original run's model evidence;
the current full-pool evidence is in section 14.

### 6.2 Models

| Model | Parameters | Best epoch | Best validation MSE | Training time |
| --- | --- | --- | --- | --- |
| GRU | 14,790 | 9 | 0.4152 | 834 s (13.9 min) |
| LSTM | 19,590 | 9 | 0.4062 | 850 s (14.2 min) |

MSE is in standardized target units (correction to DR, scaled by
training-window statistics).

### 6.3 Training curves

| Epoch | GRU train | GRU val | LSTM train | LSTM val |
| --- | --- | --- | --- | --- |
| 1 | 0.8486 | 0.4626 | 0.8852 | 0.5169 |
| 2 | 0.6777 | 0.4398 | 0.7272 | 0.4700 |
| 3 | 0.6133 | 0.4271 | 0.6419 | 0.4395 |
| 4 | 0.5732 | 0.4500 | 0.5958 | 0.4471 |
| 5 | 0.5440 | 0.4243 | 0.5603 | 0.4313 |
| 6 | 0.5264 | 0.4342 | 0.5294 | 0.4279 |
| 7 | 0.5090 | 0.4214 | 0.5131 | 0.4185 |
| 8 | 0.4961 | 0.4200 | 0.4997 | 0.4139 |
| **9** | **0.4990** | **0.4152** | **0.4837** | **0.4062** |
| 10 | 0.4744 | 0.4450 | 0.4685 | 0.4223 |
| 11 | 0.4643 | 0.4237 | 0.4653 | 0.4144 |
| 12 | 0.4627 | 0.4702 | 0.4450 | 0.4324 |
| 13 | 0.4641 | 0.4234 | 0.4422 | 0.4319 |
| 14 | 0.4515 | 0.4282 | 0.4296 | 0.4183 |
| 15 | 0.4463 | 0.4554 | 0.4324 | 0.4269 |
| 16 | 0.4362 | 0.4389 | 0.4151 | 0.4177 |
| 17 | 0.4353 | 0.5204 | 0.4164 | 0.4248 |
| 18 | 0.4503 | 0.4263 | 0.4041 | 0.4209 |
| 19 | 0.4364 | 0.4203 | 0.4016 | 0.4178 |
| 20 | 0.4233 | 0.4320 | 0.3944 | 0.4200 |
| 21 | 0.4223 | 0.4314 | 0.3965 | 0.4276 |
| 22 | 0.4184 | 0.4302 | 0.3874 | 0.4241 |
| 23 | 0.4117 | 0.4275 | 0.3848 | 0.4204 |
| 24 | 0.4154 | 0.4390 | 0.3807 | 0.4137 |
| 25 | 0.4118 | 0.4824 | 0.3844 | 0.4286 |

Interpretation:

- After epoch 9 training MSE keeps falling while validation MSE stalls and
  becomes noisy: mild overfitting. The saved checkpoints are from epoch 9,
  before it.
- Validation MSE below training MSE throughout is not a warning sign; the
  training mixture contains harder trajectories. Memorization would show the
  opposite.
- Epochs 10–25 (about 9 min per model) were wasted. Early stopping was added
  after this run.

---

## 7. Detailed results

All metrics are computed on the targets predicted by all four estimators
(common targets), recomputed directly from the saved prediction files.
Coverage is reported separately (7.6).

### 7.1 Horizontal position error, mean (m)

| Delay | Loss | DR | EKF | GRU | LSTM |
| --- | --- | --- | --- | --- | --- |
| 0 | 0.00 | 0.0 | 10.7 | 11.1 | 6.0 |
| 0 | 0.05 | 0.6 | 10.8 | 11.5 | 6.5 |
| 0 | 0.10 | 1.3 | 11.0 | 12.0 | 7.1 |
| 0 | 0.20 | 2.5 | 11.3 | 13.1 | 8.2 |
| 2 | 0.00 | 13.6 | 17.5 | 17.9 | 15.6 |
| 2 | 0.05 | 13.7 | 17.7 | 18.1 | 15.8 |
| 2 | 0.10 | 13.9 | 18.0 | 18.3 | 16.0 |
| 2 | 0.20 | 14.3 | 18.5 | 18.8 | 16.6 |
| 5 | 0.00 | 19.0 | 28.5 | 20.9 | 20.2 |
| 5 | 0.05 | 19.2 | 28.6 | 21.2 | 20.5 |
| 5 | 0.10 | 19.4 | 28.9 | 21.5 | 20.8 |
| 5 | 0.20 | 20.0 | 29.5 | 22.5 | 22.0 |
| 10 | 0.00 | 36.2 | 54.8 | 33.7 | 35.1 |
| 10 | 0.05 | 36.5 | 54.9 | 34.2 | 35.6 |
| 10 | 0.10 | 36.9 | 55.2 | 34.8 | 36.3 |
| 10 | 0.20 | 37.7 | 55.7 | 36.5 | 38.3 |
| 15 | 0.00 | 63.1 | 89.8 | 58.6 | 62.0 |
| 15 | 0.05 | 63.4 | 90.0 | 59.1 | 62.7 |
| 15 | 0.10 | 64.0 | 90.2 | 60.1 | 64.0 |
| 15 | 0.20 | 65.1 | 91.0 | 62.4 | 66.8 |

### 7.2 Horizontal error distribution (m), 0% loss

| Delay | Statistic | DR | EKF | GRU | LSTM |
| --- | --- | --- | --- | --- | --- |
| 2 | median | **8.4** | 10.2 | 13.4 | 10.8 |
| 2 | RMSE | **32.0** | 37.9 | 36.1 | 32.6 |
| 2 | p95 | **39.9** | 58.5 | 44.6 | 41.6 |
| 5 | median | **11.0** | 13.9 | 15.4 | 14.6 |
| 5 | RMSE | 40.6 | 58.2 | 42.5 | **39.7** |
| 5 | p95 | 63.3 | 119.1 | 52.1 | **51.4** |
| 10 | median | **16.5** | 21.4 | 21.9 | 22.9 |
| 10 | RMSE | 76.0 | 112.1 | 64.1 | **63.1** |
| 10 | p95 | 164.4 | 269.4 | **98.9** | 103.4 |
| 15 | median | **23.8** | 31.4 | 33.5 | 35.1 |
| 15 | RMSE | 134.9 | 185.0 | **104.9** | 107.5 |
| 15 | p95 | 326.6 | 467.9 | **206.0** | 215.4 |

DR has the lowest median at every delay; the recurrent models have the
lowest RMSE and p95 from 5 s onward. The recurrent advantage in mean error
comes from fewer large errors, not from better typical predictions.

### 7.3 Vertical position error, mean (m)

| Delay | Loss | DR | EKF | GRU | LSTM |
| --- | --- | --- | --- | --- | --- |
| 0 | 0.00 | 0.0 | 3.0 | 1.2 | 0.8 |
| 0 | 0.20 | 0.5 | 3.1 | 1.6 | 1.3 |
| 2 | 0.00 | 3.1 | 4.4 | 3.3 | 3.2 |
| 2 | 0.20 | 3.3 | 4.6 | 3.5 | 3.4 |
| 5 | 0.00 | 4.5 | 6.7 | 4.5 | 4.5 |
| 5 | 0.20 | 4.7 | 7.0 | 4.7 | 4.7 |
| 10 | 0.00 | 8.0 | 11.4 | 7.8 | 7.8 |
| 10 | 0.20 | 8.2 | 11.8 | 8.1 | 8.1 |
| 15 | 0.00 | 12.5 | 16.7 | 12.1 | 12.2 |
| 15 | 0.20 | 12.7 | 17.0 | 12.5 | 12.5 |

### 7.4 Velocity error, mean (m/s)

| Delay | Loss | DR | EKF | GRU | LSTM |
| --- | --- | --- | --- | --- | --- |
| 0 | 0.00 | 0.0 | 1.0 | 1.2 | 0.7 |
| 2 | 0.00 | 1.5 | 2.1 | 1.6 | 1.5 |
| 5 | 0.00 | 2.9 | 3.3 | 2.6 | 2.6 |
| 10 | 0.00 | 5.0 | 5.0 | 4.5 | 4.7 |
| 15 | 0.00 | 6.9 | 6.6 | 6.8 | 7.0 |

Loss levels change velocity error by at most 0.4 m/s; full table in
`metrics.csv`.

### 7.5 By causal-horizon bucket, 10% loss

Horizon = target time − event time of the newest accepted observation.
Buckets are fixed by D6. Mean horizontal error (m); `n` is the number of
common targets.

| Delay | Bucket | n | DR | EKF | GRU | LSTM |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | [0, 1.5) | 145,549 | **1.0** | 10.8 | 11.8 | 6.8 |
| 0 | [1.5, 3.5) | 2,790 | **11.8** | 15.1 | 18.3 | 14.2 |
| 0 | [3.5, 7.5) | 289 | **15.6** | 26.5 | 25.2 | 19.1 |
| 2 | [1.5, 3.5) | 127,030 | **13.1** | 16.4 | 17.3 | 15.1 |
| 2 | [3.5, 7.5) | 16,574 | **15.2** | 23.7 | 19.1 | 16.8 |
| 2 | [7.5, 12.5) | 593 | **33.9** | 51.7 | 40.7 | 36.2 |
| 5 | [3.5, 7.5) | 134,533 | **18.2** | 27.3 | 20.1 | 19.6 |
| 5 | [7.5, 12.5) | 4,814 | 31.4 | 51.9 | 31.9 | **30.4** |
| 5 | [12.5, 20) | 241 | **86.1** | 111.4 | 95.7 | 89.1 |
| 10 | [7.5, 12.5) | 128,317 | 34.8 | 52.6 | **32.2** | 33.9 |
| 10 | [12.5, 20) | 4,705 | 65.7 | 96.5 | **62.2** | 62.3 |
| 10 | [20, 60) | 438 | **261.3** | 291.1 | 329.5 | 320.1 |
| 15 | [12.5, 20) | 127,274 | 62.2 | 88.3 | **57.5** | 61.6 |
| 15 | [20, 60) | 1,199 | **217.8** | 258.3 | 257.9 | 259.4 |
| 15 | [60, ∞) | 84 | **597.1** | 663.2 | 1,093.0 | 949.4 |

Buckets with fewer than ~1,000 targets are noisy. In the rare long-horizon
buckets (20 s and over) the recurrent models are much worse than DR; these
horizons lie outside most of their training data.

### 7.6 Coverage

Coverage = predictions / evaluation targets (150,995). DR and EKF need one
arrived observation, GRU/LSTM need two.

| Delay | Loss | DR / EKF | GRU / LSTM | Common targets |
| --- | --- | --- | --- | --- |
| 0 | 0.00 | 1.000 | 0.987 | 149,085 |
| 0 | 0.20 | 0.997 | 0.981 | 148,149 |
| 2 | 0.00 | 0.972 | 0.960 | 144,906 |
| 2 | 0.20 | 0.969 | 0.953 | 143,969 |
| 5 | 0.00 | 0.942 | 0.929 | 140,249 |
| 5 | 0.20 | 0.938 | 0.923 | 139,317 |
| 10 | 0.00 | 0.896 | 0.886 | 133,802 |
| 10 | 0.20 | 0.894 | 0.882 | 133,142 |
| 15 | 0.00 | 0.862 | 0.853 | 128,815 |
| 15 | 0.20 | 0.859 | 0.849 | 128,224 |

Of the 150,995 targets, 150,972 have a complete six-state truth.

---

## 8. Selection-overlap analysis

To measure the bias described in caveat 1.2, validation trajectories were
split into the 464 used for checkpoint selection and the 1,423 never used.
The table gives mean horizontal error relative to DR on common targets,
averaged over the four loss levels (below 1.0 means better than DR).

| Delay | Targets (not used / used) | GRU/DR not used | GRU/DR used | LSTM/DR not used | LSTM/DR used |
| --- | --- | --- | --- | --- | --- |
| 2 s | 106,075 / 38,445 | 1.327 | 1.285 | 1.152 | 1.152 |
| 5 s | 102,582 / 37,289 | 1.116 | 1.088 | 1.077 | 1.073 |
| 10 s | 97,770 / 35,751 | 0.944 | 0.946 | 0.989 | 0.975 |
| 15 s | 93,983 / 34,589 | 0.939 | 0.941 | 1.009 | 0.969 |

- **GRU:** the ~6% advantage over DR at 10–15 s is the same on unseen
  trajectories. No measurable selection leak.
- **LSTM:** about 4% better relative to DR on selection trajectories at 15 s;
  on unseen trajectories it is level with DR at 10 s and 1% worse at 15 s.
  Part of its apparent parity comes from the overlap, though a 4% gap on one
  hour may also be chance.

---

## 9. Resolved issue: trajectory fragmentation

**Resolved in `7168209` and verified by a complete Phase A rerun.** In the
original run, 1,059 aircraft produced 21,943 final trajectories and the median
eligible trajectory was 18 points (23 s). The original diagnosis is retained
below, followed by the fix and rerun evidence.

### 9.1 Cause

Break attribution, recomputed on the cleaned input with the run's
configuration:

| Break rule | Preliminary segmentation (`timestamp_s`) | Final segmentation (`event_time_s`) |
| --- | --- | --- |
| Time gap > 120 s | 188 | 10 |
| Position jump (implied speed > 450 m/s) | **19,722** | 423 |
| Altitude jump (implied vertical speed > 100 m/s) | 401 | 308 |
| Non-positive time step | 0 | 0 |

The preliminary stage (D1 step 1) runs on all cleaned rows, including
repeated positions. OpenSky repeats the last known position while
`timestamp_s` advances. When the position finally updates, the step spans
1 s of `timestamp_s` but a median 3.3 s (p90 9.6 s) of position time:

| At the 19,722 position-jump breaks | Value |
| --- | --- |
| `timestamp_s` step, median / p90 | 1.0 / 1.0 s |
| Implied speed using `timestamp_s`, median | 562 m/s |
| Position-time step (`last_position_update_s`), median / p90 | 3.3 / 9.6 s |
| Implied speed using position time, median | 194 m/s |
| Share still > 450 m/s using position time | 0.2% |

About 99.8% of these breaks are artefacts. D1 forbids the final segmentation
from merging preliminary trajectories, so the artefact persists.

### 9.2 Effect on these results

- 10,728 trajectories fall below 6 points and are dropped (rows are mostly
  retained: 967,349 of 992,965 reduced rows are eligible).
- Most trajectories are shorter than the 30-step history, so recurrent
  windows are mostly padded.
- Every fragment starts with no arrived observation, which inflates the
  coverage loss at long delays (0.862 at 15 s).
- Results are dominated by short track fragments rather than full flights.

### 9.3 Implemented fix

The preliminary pass now splits only on `timestamp_s` gaps over 120 s and
non-positive time steps. Its position- and altitude-jump flags remain present
and are always false. After repeated positions are removed, the final pass
applies the gap, position-jump, and altitude-jump checks against
`event_time_s`, which is the actual position-update time.

`construct_trajectories` gained an `apply_jump_checks` switch that defaults to
true, so the baseline pipeline retains its previous behavior. Only the first
pass of `construct_position_observations` disables it. Regression tests cover
a 250 m/s repeated-position track, a real 2 km teleport, a gap over 120 s, the
second-pass altitude check, and the default constructor behavior.

### 9.4 Rerun evidence

The repaired run used the same input, split seed, 20 scenarios, training
window budget, and model configuration. It wrote to
`artifacts/comparison/pilot2-2023-01-16T18-northeast-segmentation-fix/`; the
original artifacts were preserved.

| Property | Original | Repaired |
| --- | ---: | ---: |
| Preliminary trajectories | 21,226 | **1,207** |
| Preliminary time-gap breaks | 188 | **188** |
| Preliminary position-jump breaks | 19,722 | **0** |
| Preliminary altitude-jump breaks | 401 | **0** |
| Reduced observations | 992,965 | 992,850 |
| Final trajectories | 21,943 | **2,153** |
| Short final trajectories | 10,728 | **195** |
| Eligible trajectories | 11,215 | **1,958** |
| Eligible median points | 18 | **306** |
| Eligible median duration | 23.2 s | **419.4 s** |
| Ideal zero-delay windows with all 30 history steps | 79.1% | **94.8%** |
| Final position-jump breaks | 423 | 467 |
| Final altitude-jump breaks | 308 | 494 |

The slightly higher final jump counts are expected: genuine checks that were
previously hidden behind false preliminary boundaries now run on one
continuous position-update sequence. The gate is satisfied: first-pass breaks
fell to the 188 real time gaps, final trajectories fell to a few thousand, and
the median trajectory is much longer than 30 observations.

That rerun also exposed a separate training-pool issue because the old pool
rule capped rows rather than trajectories:

| Pool | Before segmentation fix | Segmentation fix with old cap | Available / full-pool rerun |
| --- | ---: | ---: | ---: |
| Training trajectories | 2,325 | 388 | **1,321** |
| Training rows | 201,294 | 200,096 | **684,721** |
| Validation trajectories | 464 | 91 | **348** |
| Validation rows | 40,021 | 40,193 | **155,080** |

The segmentation gate itself remains valid. The pool-cap correction and its
separate full-pool rerun are recorded in section 14.

At 15 s delay and 10% loss, recurrent coverage rose from 0.851 to 0.972 and
common scoring targets rose from 128,557 to 150,692. Fragment starts no longer
remove a large share of long-delay targets.

### 9.5 Metric comparison

Mean horizontal error at 10% loss, in metres (`original → repaired`):

| Delay | DR | EKF | GRU | LSTM |
| --- | ---: | ---: | ---: | ---: |
| 0 s | 1.3 → 1.3 | 11.0 → 11.6 | 12.0 → 10.7 | 7.1 → 6.8 |
| 2 s | 13.9 → 14.7 | 18.0 → 18.9 | 18.3 → 18.9 | 16.0 → 17.8 |
| 5 s | 19.4 → 20.6 | 28.9 → 30.0 | 21.5 → 22.2 | 20.8 → 22.6 |
| 10 s | 36.9 → 38.0 | 55.2 → 55.9 | 34.8 → 35.5 | 36.3 → 36.7 |
| 15 s | 64.0 → 65.2 | 90.2 → 90.7 | 60.1 → 60.9 | 64.0 → 62.0 |

The qualitative ordering is unchanged: DR is best through 5 s, GRU is best at
10–15 s, and the untuned EKF is last. The repaired run is the valid Phase A
pipeline check because its coverage is no longer dominated by false fragment
starts.

---

## 10. Defects fixed before this run

Each defect was found in a pre-run check on pilot 2 and fixed before
commit `59434b4`.

### 10.1 Recurrent models predicted absolute positions (fixed in `49c2d23`)

First smoke run (`artifacts/comparison/pilot2-phase-a-smoke`, commit
`5034472`; 0 s delay, 0% loss, 1 epoch, 5,000 windows): targets were
trajectory-local ENU positions with a spread of about 49 km. Horizontal MAE
in the [0, 1.5) s bucket:

| DR | EKF | GRU | LSTM |
| --- | --- | --- | --- |
| 0.0 m | 11.2 m | **41,523 m** | **44,345 m** |

Fix: inputs relative to the newest accepted position; targets are
corrections to DR. This smoke run evaluated the `test` partition, before the
D7 fix (caveat 1.3).

### 10.2 Other fixes in `49c2d23`

| Defect | Fix |
| --- | --- |
| Phase A evaluated the test partition | evaluates `validation`; `test` rejected; `development_only` role recorded |
| Training budget too small (233 / 58 trajectories, about 300 gradient steps) | 50,000 / 10,000 windows per scenario, batch 256, 25 epochs |
| Models scored on different target sets | metrics on the common targets; coverage reported separately |
| Peak memory not recorded | `peak_memory_bytes` in the run report |
| Altitude outliers (up to 33 km) | split trajectories at implied vertical speed > 100 m/s; altitude now −15 m to 13,724 m |

### 10.3 Velocity and position in different frames (fixed in `59434b4`)

Positions were in the tangent plane at each trajectory's first point;
velocities were in the local frame of each observation. The frames diverge
about 1° per 111 km. Velocity is now rotated through ECEF into the reference
frame. Median |position rate − reported velocity| over 1–2 s steps on pilot 2:

| Distance from first point | Vertical before | Vertical after | East before | East after | North before | North after |
| --- | --- | --- | --- | --- | --- | --- |
| 0–50 km | 1.18 | 1.00 | 4.52 | 4.52 | 3.94 | 3.93 |
| 50–100 km | 2.22 | 0.72 | 5.97 | 5.94 | 4.81 | 4.58 |
| 100–200 km | 3.68 | 0.87 | 6.31 | 6.19 | 5.96 | 5.32 |
| 200–300 km | 6.63 | 1.26 | 5.80 | 5.42 | 6.77 | 4.83 |
| > 300 km | 11.42 | 1.18 | 7.15 | 6.50 | 9.35 | 4.34 |

Values in m/s. Effect on a one-scenario check (5 s delay, 10% loss,
5 epochs), [3.5, 7.5) s bucket:

| Model | Horizontal before → after | Vertical before → after |
| --- | --- | --- |
| DR | 19.3 → 18.2 m | 8.2 → 4.3 m |
| EKF | 29.1 → 27.2 m | 24.1 → 6.6 m |
| GRU | 19.3 → 18.9 m | 5.1 → 4.3 m |
| LSTM | 19.4 → 19.0 m | 5.0 → 4.2 m |

Before the fix the GRU appeared 3 m better than DR vertically; that
advantage was an artefact of the frame mismatch, which the recurrent models
could partly learn from their position history and DR could not. Regression
test: `test_enu_velocity_shares_the_position_frame_far_from_origin`.

---

## 11. Runtime and resources

### 11.1 Timeline (file modification times, EST)

| Stage | Start | End | Duration |
| --- | --- | --- | --- |
| Load, segment, project, split | 19:44:44 | 19:45:21 | 0.6 min |
| Training windows, 20 scenarios | 19:45:34 | ~20:25 | ~39 min (~2 min per scenario) |
| GRU training, 25 epochs | ~20:25 | 20:39:05 | 13.9 min |
| LSTM training, 25 epochs | 20:39:05 | 20:53:15 | 14.2 min |
| Evaluation, 20 scenarios | 20:53:15 | 21:55:12 | 62 min (~3.1 min per scenario) |
| Report written | | 21:55:14 | |
| **Total** | | | **7,830 s (2 h 10 min 30 s)** |

### 11.2 Per-scenario evaluation stages

Mean over 20 scenarios (ranges in brackets):

| Stage | Time |
| --- | --- |
| Causal window building | 74.4 s (68.8–78.6) |
| Dead reckoning | 34.7 s (30.5–37.0) |
| EKF | 59.8 s (55.1–64.5) |
| GRU inference (batched, GPU) | 1.9 s (1.4–5.3) |
| LSTM inference (batched, GPU) | 1.6 s (1.4–3.6) |

### 11.3 Resources

| Resource | Value |
| --- | --- |
| Peak resident memory | 8.16 GiB (limit 16 GiB) |
| CPU | one core at ~100% throughout |
| GPU utilization during training | 1–3% (Python data loading was the bottleneck) |

Improvements made after this run (not used here): GPU-resident training
batches and fused Adam (~16 s per epoch at 1M windows, from ~34 s), early
stopping, and parallel scenario workers. A 6-scenario test with 3 workers
completed in 16 min; a full 20-scenario run with 6 workers is estimated at
25–35 min.

### 11.4 Repaired rerun

The segmentation-fix rerun used those improvements with six workers:

| Resource | Value |
| --- | --- |
| Runner elapsed time | 1,142.7 s (19 min 03 s) |
| External wall time (`/usr/bin/time -v`) | 1,149.3 s (19 min 09 s) |
| Peak resident memory (run report) | 8.07 GiB (8,670,171,136 bytes) |
| Peak resident memory (`/usr/bin/time -v`) | 8,466,964 KiB |
| GRU | best epoch 13/18; validation MSE 0.4197; 321.0 s |
| LSTM | best epoch 6/11; validation MSE 0.4390; 200.0 s |
| Worker peak RSS | 1.92 GiB (2,066,255,872 bytes) |

The run completed all 20 scenarios with exit status 0. It stayed below the
16 GiB limit and finished faster than the 25–35 minute estimate.

Repaired artifact checksums (SHA-256):

| File | SHA-256 |
| --- | --- |
| `run-report.json` | `4d8b116ba5cc43634cb84eb5b5b2be44b77818a57ecfa341dbda20a950531b17` |
| `metrics.csv` | `1d02277b135a365e72491afe9e09b8fd5d0fe0985d6f64687b6954743e12d534` |
| `models/gru.pt` | `5e73cdac807e3102afba35ffa71474dfd0a092580768165a9adb6bdc0399a9c0` |
| `models/lstm.pt` | `5242a4faab6528d0efbd4625938a944a8f8d3b821e900b044028a4bb0c33b8e9` |
| `prepared/observations.parquet` | `56fa46315959cd7957ce809c2494c1ec0ffe339b79fb24c53c6782514363e7ff` |
| `prepared/trajectory-summary.parquet` | `37267c6edf6b862ab523338c61bed0d2008248a54afb3cfc5e5aca69bc2dff7a` |

---

## 12. Artifact inventory

`artifacts/comparison/pilot2-2023-01-16T18-northeast/` (2.0 GB, git-ignored):

| Path | Contents |
| --- | --- |
| `run-report.json` | configuration, counts, training summary, per-scenario reports, timings, peak memory |
| `metrics.csv` | per model × scenario × horizon-bucket metrics on common targets |
| `prepared/observations.parquet` | eligible observations with ENU states and partitions |
| `prepared/trajectory-summary.parquet` | all 21,943 final trajectories |
| `prepared/split-manifest.parquet` | trajectory → partition |
| `models/gru.pt`, `models/lstm.pt` | best checkpoints with scaler, history, config |
| `schedules/training/<id>/` | 20 training schedules and manifests |
| `schedules/evaluation/<id>/` | 20 evaluation schedules and manifests |
| `evaluation/<id>/<model>/predictions.parquet` | every prediction with truth, horizon, bucket, errors |
| `evaluation/<id>/<model>/metrics.csv` | per-scenario metrics |

Development smoke runs referenced in section 10 (other than the first) ran
in a temporary directory and were not kept; their numbers are recorded here
only.

---

## 13. Next steps

1. **Phase B:** complete. The tracked sampling plan excludes the pilot date,
   separates validation selection and reporting aircraft, and fixes the
   multi-block analysis before collection.
2. **Short-horizon recurrent error:** fix the recurrent models' unnecessary
   correction at zero delay before Phase B. Done in `e5a3183` (section 15).
3. **Phases C–E:** implement the block pipeline, tune and select on validation,
   then evaluate the frozen test blocks once using block-level intervals.

---

## 14. Full-pool rerun and data scaling

### 14.1 Method

The corrected runner uses every eligible training trajectory by default.
For this check, seed 42 deterministically selected nested prefixes containing
25%, 50%, and 100% of the 1,321 training trajectories. All runs used all 348
validation trajectories and the same fixed budget of 50,000 train plus 10,000
validation windows per scenario. This isolates trajectory diversity; it does
not increase optimizer steps with the pool size.

The evaluation target digest and all 20 evaluation schedule hashes match
across the three runs. DR and EKF metric rows are identical, confirming that
only recurrent training data changed.

### 14.2 Pool, training, and resources

| Train fraction | Train trajectories | Train rows | Validation trajectories / rows | GRU best epoch / run | GRU val MSE | LSTM best epoch / run | LSTM val MSE | External wall time | Peak RSS |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 25% | 331 | 165,205 | 348 / 155,080 | 4 / 9 | 0.5645 | 6 / 11 | 0.5980 | 17m 33s | 8.11 GiB |
| 50% | 661 | 344,376 | 348 / 155,080 | 9 / 14 | **0.4876** | 10 / 15 | 0.4864 | 22m 25s | 8.13 GiB |
| 100% | **1,321** | **684,721** | 348 / 155,080 | 13 / 18 | 0.5032 | 15 / 20 | **0.4860** | 29m 15s | 8.32 GiB |

Every scenario produced exactly its requested window count. All runs remained
below the 16 GiB limit.

### 14.3 Scaling result

Mean horizontal error at 10% packet loss, in metres:

| Delay | DR | GRU 25% | GRU 50% | GRU 100% | LSTM 25% | LSTM 50% | LSTM 100% |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 s | **1.3** | 10.2 | 12.9 | 11.7 | 7.8 | 7.7 | 7.5 |
| 2 s | **14.7** | 18.5 | 20.2 | 19.7 | 17.4 | 16.7 | 16.4 |
| 5 s | **20.6** | 22.1 | 23.7 | 22.4 | 21.9 | 21.5 | 21.1 |
| 10 s | 38.0 | 35.5 | 34.7 | **33.3** | 37.9 | 34.4 | **33.3** |
| 15 s | 65.2 | 60.1 | 56.1 | **54.6** | 66.0 | 57.3 | **55.2** |

The scaling check passes its intended diagnostic: at 10–15 s, where learned
motion corrections help, both recurrent models improve as trajectory diversity
increases. The full-pool GRU reduces 15 s error by 5.5 m relative to 25%; the
LSTM reduces it by 10.8 m. Short-horizon GRU error is not monotonic, and GRU
validation MSE is slightly lower at 50% than 100%. With one seed and complete
checkpoint-selection/reporting overlap, neither difference supports a model
claim.

The zero-delay defect remains: at 10% loss, DR is 1.3 m while the full-pool
GRU/LSTM are 11.7/7.5 m. More data did not solve it; it must be addressed
before Phase B. Section 15 resolves it.

### 14.4 Artifacts

| Fraction | Directory | Run-report SHA-256 |
| ---: | --- | --- |
| 25% | `artifacts/comparison/pilot2-2023-01-16T18-northeast-scale-25/` | `fdf64ca3f61644f6670e0be272a33119a6b439fbb8773e779790566118c66568` |
| 50% | `artifacts/comparison/pilot2-2023-01-16T18-northeast-scale-50/` | `c8a7e537d290805b68e8a197b2ec031e26a019178096ca54d816e8ec0a30427f` |
| 100% | `artifacts/comparison/pilot2-2023-01-16T18-northeast-full-pool/` | `315d0c22547a116e8f3fdf0b9635b82aabfbb43edab8422d1a0eb6f1272542b3` |

The 100% `metrics.csv` SHA-256 is
`29270dcf52ffe1e4afbf84ac07ee107f30316fc8dc81d99e5300654743aad28e`.

---

## 15. Resolved issue: zero-delay error

### 15.1 Defect

At zero prediction horizon the dead-reckoning (DR) baseline equals the newest
observation, so the correct correction is exactly zero. The recurrent models
nevertheless added error: in the full-pool run (section 14), at 0 s delay and
10% loss, horizontal MAE was 11.7 m (GRU) and 7.5 m (LSTM) against DR's
1.3 m. More training data did not reduce it.

### 15.2 Fix (`e5a3183`)

The network output is multiplied by a horizon gate before it is used as a
correction to DR:

```text
correction = network_output × clip(h / 5 s, 0, 1)
```

where `h` is the window's `prediction_horizon_s`. The gate is applied
identically in the training loss, the validation loss, and prediction. The
target-scaling mean is fixed at zero, so a gated output of zero is a
correction of zero metres; the output layer's bias absorbs any offset. The
ramp, `CORRECTION_RAMP_S = 5.0`, is a module constant and was not tuned.

A regression test asserts that a zero-horizon window predicts exactly the DR
baseline and that a 2.5 s window does not.

Checkpoints trained before `e5a3183` are gated on load and do not reproduce
their original predictions.

### 15.3 Rerun

Same input, configuration, split, full training pool (1,321 trajectories),
schedules, and seeds as the full-pool run; only the recurrent code changed.
The working tree matched `e5a3183`, which was committed after the run.

| Property | Full-pool (`bb8c0f4`) | Correction gate (`e5a3183`) |
| --- | ---: | ---: |
| Evaluation target digest | `7715c893317e…` | `7715c893317e…` (identical) |
| GRU best epoch / epochs run | 13 / 18 | 13 / 18 |
| GRU best validation MSE | 0.5032 | 0.4944 |
| LSTM best epoch / epochs run | 15 / 20 | 13 / 18 |
| LSTM best validation MSE | 0.4860 | 0.4908 |
| GRU / LSTM training time | 308 s / 347 s | 330 s / 334 s |
| External wall time | 29 min 15 s | 29 min 25 s |
| Peak RSS (`/usr/bin/time`) | 8.32 GiB | 8.21 GiB |

DR and EKF results are identical to the full-pool run.

### 15.4 Results

Horizontal error on common targets at 10% packet loss, in metres
(`full-pool → gated`):

| Delay | DR mean | EKF mean | GRU mean | LSTM mean | DR median | GRU median | LSTM median |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 s | 1.3 | 11.6 | 11.7 → **1.4** | 7.5 → **1.3** | 0.0 | 9.7 → **0.0** | 5.8 → **0.0** |
| 2 s | 14.7 | 18.9 | 19.7 → 17.4 | 16.4 → 16.5 | 8.8 | 14.4 → 11.7 | 10.9 → 11.0 |
| 5 s | 20.6 | 30.0 | 22.4 → 24.1 | 21.1 → 22.6 | 11.5 | 15.7 → 17.3 | 14.6 → 15.8 |
| 10 s | 38.0 | 55.9 | 33.3 → 34.0 | 33.3 → 32.9 | 17.0 | 21.6 → 22.6 | 21.7 → 21.4 |
| 15 s | 65.2 | 90.7 | 54.6 → 54.8 | 55.2 → 54.3 | 24.4 | 31.0 → 31.2 | 31.7 → 30.7 |

At 0% loss and 0 s delay both gated models score exactly 0.0 m in mean,
median, and p95, matching DR. At 15 s and 10% loss, p95 is 194.6 → 192.9 m
(GRU) and 192.6 → 192.6 m (LSTM), against 330.3 m for DR.

### 15.5 Interpretation

- **Resolved:** at 0 s the recurrent models now equal DR.
- **Preserved:** at 10–15 s, mean, median, and p95 change by less than 1 m;
  the recurrent advantage over DR in mean and tail error is unchanged.
- **Improved:** GRU mean error at 2 s fell by 2.3 m.
- **Regressed:** mean error at 5 s rose by about 1.5 m for both models. The
  GRU's 5 s error varied by a similar amount across the 25/50/100% scaling
  runs (22.1–23.7 m), so with one seed this change cannot be distinguished
  from run-to-run variation.
- **Open:** DR still has the lowest mean error at 2–5 s and the lowest median
  at every delay. The gate prevents unnecessary corrections at zero horizon;
  it does not make the models better than DR where DR is already accurate.
  Tuning the ramp on validation, or a multi-seed comparison, would address
  this.

### 15.6 Artifacts

| Item | Value |
| --- | --- |
| Directory | `artifacts/comparison/pilot2-2023-01-16T18-northeast-horizon-gate/` |
| `run-report.json` SHA-256 | `85db18aaa6b5e455749c5858fe1ae61ecbfc934b8031374baf2f8fd20446d2e8` |
| `metrics.csv` SHA-256 | `2fa7f22a89ffb93512d8c3d0f6f2270dfdd2e10876c3bfa488ad0360d44c625f` |
| Command | `/usr/bin/time -v uv run compare-estimators --config configs/comparison-pilot2-1hz.yaml --output-dir artifacts/comparison/pilot2-2023-01-16T18-northeast-horizon-gate` |

---

## 16. Resolved issue: selection/reporting overlap

### 16.1 Change (`effebca`)

After the aircraft split, half of the validation aircraft, chosen with the
split seed (42), move to a new `reporting` partition:

- `validation` aircraft: checkpoint selection and early stopping only;
- `reporting` aircraft: scored metrics only.

The runner evaluates only `reporting` (or `train` for diagnostics); `validation`
and `test` are rejected. It aborts if a `test` or `reporting` window enters the
training mixture. The split is recorded in `prepared/split-manifest.parquet`.

### 16.2 Split

| Partition | Aircraft | Eligible trajectories | Role |
| --- | ---: | ---: | --- |
| train | 705 | 1,321 | fitting |
| validation | 76 | 153 | checkpoint selection |
| reporting | 77 | 195 | evaluation |
| test | 149 | 289 | held out |

No aircraft appears in both `validation` and `reporting`. Aircraft counts are
from the split manifest; the run report counts 75 validation aircraft because
it excludes aircraft with only short trajectories.

### 16.3 Run

| Property | Value |
| --- | ---: |
| Evaluation targets | 76,478 |
| GRU best epoch / epochs run / validation MSE | 7 / 12 / 0.4829 |
| LSTM best epoch / epochs run / validation MSE | 22 / 25 / 0.4483 |
| GRU / LSTM training time | 378 s / 784 s |
| Wall time | 56 min 58 s |
| Peak RSS | 6.72 GiB |

Wall time roughly doubled because an unrelated process was occupying about
31 CPU cores during the run; this does not affect the results. Validation MSE
is computed on fewer aircraft than in earlier runs and is not comparable.

### 16.4 Results

Horizontal error on common reporting targets at 10% packet loss, in metres:

| Delay | DR mean | EKF mean | GRU mean | LSTM mean | DR median | GRU median | LSTM median |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 s | **1.3** | 11.4 | 1.4 | 1.4 | 0.0 | 0.0 | 0.0 |
| 2 s | **14.7** | 18.5 | 17.3 | 16.3 | **8.5** | 11.2 | 10.6 |
| 5 s | **20.2** | 29.1 | 24.4 | 21.8 | **11.1** | 17.4 | 15.5 |
| 10 s | 37.2 | 54.4 | 34.5 | **32.3** | **16.8** | 22.7 | 20.8 |
| 15 s | 63.7 | 88.2 | 54.8 | **53.4** | **24.5** | 30.8 | 30.8 |

At 15 s, p95 is 317.0 m (DR), 193.3 m (GRU), and 183.0 m (LSTM).

These are the first Phase A numbers in which no scored aircraft influenced
checkpoint selection. The conclusions are unchanged: DR leads through 5 s and
on median error at every delay; the recurrent models lead on mean and tail
error at 10–15 s; the untuned EKF is last. The scored set is about half the
earlier validation set, so values differ slightly from sections 14–15.

### 16.5 Artifacts

| Item | Value |
| --- | --- |
| Directory | `artifacts/comparison/pilot2-2023-01-16T18-northeast-reporting-split/` |
| `run-report.json` SHA-256 | `616be895efbfe1c005c2f02ce32aef06ae9a7fc3cd51da7d7ecb0e10dd8ce8b2` |
| `metrics.csv` SHA-256 | `e0f0b08437fa5d4fb4426db0212a55a86b7c62065e59bf2ad9296a7af52c9482` |
| Command | `/usr/bin/time -v uv run compare-estimators --config configs/comparison-pilot2-1hz.yaml --output-dir artifacts/comparison/pilot2-2023-01-16T18-northeast-reporting-split` |

---

## 17. Clean stage-timing baseline

This run repeated the section 16 reporting-split experiment from committed
code after stopping the Inkling GPU server and pausing the unrelated 31-core
process. It used existing local ingestion artifacts and made no Trino request.

| Property | Value |
| --- | ---: |
| Completed scenarios | 20 / 20 |
| Evaluation partition / dataset role | reporting / development-only |
| Runner elapsed time | 1,517.0 s (25 min 17 s) |
| External wall time (`/usr/bin/time -v`) | 25 min 23.37 s |
| Peak RSS (run report) | 8,853,594,112 bytes (8.25 GiB) |
| Peak RSS (`/usr/bin/time -v`) | 8,646,088 KiB (8.25 GiB) |
| Peak worker RSS | 3,201,818,624 bytes (2.98 GiB) |
| Output size | 1.3 GiB |

Stage wall times from `run-report.json`:

| Stage | Seconds | Share of runner time |
| --- | ---: | ---: |
| Preparation | 24.6 | 1.6% |
| Training mixture | 645.7 | 42.6% |
| Recurrent training | 661.5 | 43.6% |
| Evaluation | 184.8 | 12.2% |

Per-scenario `window_build_elapsed_s` ranged from 14.46 to 15.65 s, with a
15.24 s mean and 304.89 s summed across scenarios. Scenarios run with six CPU
workers, so that sum is intentionally greater than evaluation wall time. The
runner filters to the reporting partition before dispatching scenario window
construction; the timing therefore excludes train, validation, and test
aircraft.

The clean measurement replaces the earlier runtime estimate. Training-mixture
construction and recurrent training account for 86.2% of runner time; initial
preparation is not the bottleneck. Peak RSS remains below the 16 GiB Phase A
limit. The `metrics.csv` hash exactly matches the section 16 reporting-split
run, confirming that the timing instrumentation and clean rerun did not change
the scored results.

| Artifact | SHA-256 |
| --- | --- |
| `run-report.json` | `f43f050bb4012ea2d8f316bb0a39f7154400d59903011de4d02d63cf843a75d5` |
| `metrics.csv` | `e0f0b08437fa5d4fb4426db0212a55a86b7c62065e59bf2ad9296a7af52c9482` |
| `models/gru.pt` | `117f443893581e166b8afccf7a8dd20b3bd14ce5f3c0445b65fdb44af584bcd1` |
| `models/lstm.pt` | `34ab0cfbe80d2b123f3caab5ccdf031c295c6f956ebd0722a4f9972dc60fc3b2` |

Directory: `artifacts/comparison/pilot2-2023-01-16T18-northeast-timing-baseline/`.
