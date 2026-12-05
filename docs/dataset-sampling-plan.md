# Dataset sampling plan (Task 7, Phase B)

This plan fixes which OpenSky hours are collected and which split each belongs
to, before any data beyond the pilot is downloaded. Once approved, the block
schedule in section 5 is the split manifest of record. It is frozen before any
EKF tuning or neural training on the new data (section 10).

| Item | Value |
| --- | --- |
| Status | Reviewed; fixed for Phase C implementation |
| Total budget | 84 hours in 28 blocks of 3 contiguous hours |
| Per extractor run | at most one block (3 hours) |
| Years | 2023–2024 |
| Regions | Northeast (all splits); Great Lakes (test only) |
| Excluded | Pilot hour 2023-01-16 18:00 UTC, and all known data gaps |

---

## 1. Evidence from Phase A

The budget and design follow from the pilot results
(`docs/phase-a-pilot2-results.md`):

| Finding | Consequence for the plan |
| --- | --- |
| One Northeast hour yields 1,227,475 cleaned rows and 1,321 training trajectories | Volume per hour is large; diversity, not row count, is the constraint |
| Mean 15 s error kept falling from 50% to 100% of trajectories (GRU 56.1 → 54.6 m, LSTM 57.3 → 55.2 m) | More trajectories from more conditions are expected to help |
| One hour costs about 3 min of query time and 95 MB of Parquet | 84 hours cost about 4.5 h of sequential queries and about 8.0 GB before prepared and prediction artifacts |
| One hour peaks at 6.7–8.3 GiB in the comparison runner | The runner cannot load many hours at once (section 8) |
| Trino returned data for Jan/Apr/Jul/Oct 2023 and Jan 2024; 2018–2022 returned nothing | Only 2023–2024 is eligible; other months must be confirmed on extraction |

---

## 2. Budget

| Split | Region | Blocks | Hours |
| --- | --- | ---: | ---: |
| train | Northeast | 12 | 36 |
| validation | Northeast | 4 | 12 |
| test | Northeast | 8 | 24 |
| test | Great Lakes | 4 | 12 |
| **Total** | | **28** | **84** |

Blocks are 3 contiguous hours, so fewer tracks are cut at boundaries than with
isolated hours. A block is never extended, merged with another block, or
split across splits.

---

## 3. Regions

| Region | Latitude | Longitude | Use |
| --- | --- | --- | --- |
| Northeast | 39.0–45.5° N | 76.0–66.0° W | train, validation, test |
| Great Lakes | 39.0–45.5° N | 90.0–80.0° W | test only |

Both boxes are 6.5° × 10°; this plan sets that as the region size cap used by
the Phase C extractor. The Great Lakes box covers busy airspace (Chicago,
Detroit) of comparable density and does not overlap the Northeast box. It
contributes zero training or validation rows. It is a robustness check for a
mild airspace shift, not evidence for a general Great Lakes regional finding.
The primary claim uses only the eight Northeast test blocks.

---

## 4. Eligibility

A block is eligible only if:

1. it lies in 2023 or 2024;
2. it does not overlap a known OpenSky data gap
   (`docs/important_consideration.md`), including 2023-01-02/03,
   2023-01-18 to 01-23, 2023-06-21, 2023-11-15/16, 2023-11-20, 2023-12-02 to
   12-05, and 2024-05-20/21;
3. it is not on 2023-01-16, the development-only pilot date;
4. it lies within one UTC date;
5. it lies before the 2026-08-13 OpenSky processing change (all blocks do).

Every block in section 5 was checked against rules 1–5.

---

## 5. Block schedule

Time-of-day slots, in UTC (Northeast local time is UTC−5 in winter, UTC−4 in
summer):

| Slot | UTC hours | Local period | Traffic |
| --- | --- | --- | --- |
| A | 12:00–15:00 | morning | high |
| B | 17:00–20:00 | afternoon | high |
| C | 21:00–24:00 | evening | medium |
| D | 03:00–06:00 | night | low |

`First partition` is the Trino `hour` value of the block's first hour; the
next two hours add 3,600 and 7,200.

### Train (Northeast)

| # | Date | Day | Slot | First partition |
| ---: | --- | --- | --- | ---: |
| T1 | 2023-02-07 | Tue | A | 1675771200 |
| T2 | 2023-02-25 | Sat | B | 1677344400 |
| T3 | 2023-03-14 | Tue | C | 1678827600 |
| T4 | 2023-04-17 | Mon | B | 1681750800 |
| T5 | 2023-04-29 | Sat | A | 1682769600 |
| T6 | 2023-05-18 | Thu | D | 1684378800 |
| T7 | 2023-06-10 | Sat | C | 1686430800 |
| T8 | 2023-07-17 | Mon | B | 1689613200 |
| T9 | 2023-07-30 | Sun | A | 1690718400 |
| T10 | 2023-08-23 | Wed | C | 1692824400 |
| T11 | 2023-09-09 | Sat | D | 1694228400 |
| T12 | 2023-09-26 | Tue | A | 1695729600 |

Coverage: February to September; 7 weekday and 5 weekend blocks; slots
A 4, B 3, C 3, D 2.

### Validation (Northeast)

| # | Date | Day | Slot | First partition |
| ---: | --- | --- | --- | ---: |
| V1 | 2023-10-16 | Mon | B | 1697475600 |
| V2 | 2023-10-28 | Sat | A | 1698494400 |
| V3 | 2023-11-08 | Wed | C | 1699477200 |
| V4 | 2023-11-26 | Sun | D | 1700967600 |

### Test (Northeast)

| # | Date | Day | Slot | First partition |
| ---: | --- | --- | --- | ---: |
| S1 | 2024-01-17 | Wed | B | 1705510800 |
| S2 | 2024-02-10 | Sat | A | 1707566400 |
| S3 | 2024-03-05 | Tue | C | 1709672400 |
| S4 | 2024-03-24 | Sun | D | 1711249200 |
| S5 | 2024-01-30 | Tue | A | 1706616000 |
| S6 | 2024-02-24 | Sat | B | 1708794000 |
| S7 | 2024-03-10 | Sun | C | 1710104400 |
| S8 | 2024-03-19 | Tue | D | 1710817200 |

### Test (Great Lakes, held-out region)

| # | Date | Day | Slot | First partition |
| ---: | --- | --- | --- | ---: |
| H1 | 2024-01-24 | Wed | B | 1706115600 |
| H2 | 2024-03-16 | Sat | C | 1710622800 |
| H3 | 2024-02-03 | Sat | A | 1706961600 |
| H4 | 2024-03-12 | Tue | D | 1710212400 |

The Northeast test set has one weekday and one weekend block in every slot.
The Great Lakes check covers every slot once and includes two weekdays and two
weekends. S5–S8 and H3–H4 were chosen only to fill those missing calendar
cells while spreading dates across January–March; no telemetry from those
dates was inspected. All six avoid the known gaps in section 4.

T4, T8 and V1 contain the 18:00 UTC hour of the existing seasonal configs
(`configs/trino-northeast-2023-*.yaml`).

---

## 6. Split rules

1. **Split by date.** Every date belongs to exactly one split. Dates are UTC.
   Train dates (Feb–Sep 2023) precede validation dates (Oct–Nov 2023), which
   precede test dates (Jan–Mar 2024).
2. **No split inside a date.** Because no date is shared, no
   (aircraft, date) pair can appear in two splits.
3. **Validation selection and reporting.** Across all validation blocks,
   unique aircraft are divided 50/50 into `validation` (EKF tuning and
   checkpoint selection) and `reporting` (development metrics), as in Phase
   A (`effebca`). One aircraft cannot have both roles, even if it appears in
   more than one validation block.
4. **Segmentation stays within a block.** Trajectories never span two blocks.
5. **Known overlap.** The same aircraft (same `icao24`) can appear on train
   and test dates. This is accepted: the split separates days and airspace,
   not airframes. The methodology must state it.
6. **Pilot.** The pilot date is excluded from every split. Pilot aircraft
   remain eligible because cross-date aircraft overlap is accepted by rule 5.
   Test results excluding those aircraft are a pre-registered sensitivity
   analysis, not the primary sample.

### Test-aircraft sample

Every test block must have at least 150 eligible aircraft after preparation.
Exactly 150 are sampled without replacement from sorted unique `icao24`
values. The random seed is the first eight bytes of SHA-256 over
`"<sampling seed>:<block ID>"`, interpreted as an unsigned integer. The
sampling seed is 42. A selected aircraft contributes all of its trajectories
in that block, and the saved membership list is reused for every scenario,
estimator, and neural training seed. A block with fewer than 150 eligible
aircraft follows the substitution rule before any estimator is run.

---

## 7. Substitution rule

If a block returns an empty partition, fails a per-hour acceptance check
(Task 7, Phase D), or is later found to overlap a newly published data gap, it
is replaced by the same weekday and slot one week later. If that also fails,
one week earlier. The replacement must stay inside its split's date range and
satisfy section 4. Every substitution is recorded in this document, with the
reason, before the replacement is extracted.

---

## 8. Pipeline requirements for multi-block data

The Phase A runner holds one hour in memory and peaks at 6.7–8.3 GiB. Before
Phase E, the pipeline must process the data block by block:

1. **Tracked block manifest.** `configs/blocks.yaml` mirrors section 5 with
   one strict entry per block: ID, split, region, and first UTC hour. It is the
   machine-readable source for every later command.
2. **Extraction checkpoints by hour.** A block opens one authenticated Trino
   connection and issues the adapter's existing single-partition query for
   each of its three hours, sequentially. Each normalized hour is written and
   checksummed before the next query. The current adapter's range loop fetches
   sequentially but retains all raw frames until the range completes, so Phase
   C must expose that loop as a per-hour iterator; it must not add a second SQL
   builder. A rerun skips only checksum-valid completed hours.
3. **Observations per block.** The three completed hours are segmented,
   reduced, and projected together so trajectories may cross hour boundaries
   but never block boundaries. Prepared output goes to
   `prepared/<block ID>/` with the code commit, config hash, input hashes,
   counts, and peak memory.
4. **Manifest-assigned partitions.** Train, validation, and test come from the
   block manifest, not fraction-based splitting. Validation aircraft are
   divided globally as specified in rule 6.3.
5. **Fixed training budget.** Blocks contribute reservoir-sampled windows in
   proportion to eligible rows, with the block quotas and realized counts
   recorded. The total stays at 50,000 training and 10,000 validation windows
   per scenario. No test or reporting window may enter fitting or checkpoint
   selection.
6. **Evaluation per block.** The saved 150-aircraft membership is applied
   before causal windows are built. Estimators run one block at a time and
   predictions are written per block; aggregation reads those files from disk.

### Pilot reproduction and resource gates

Before collection, the pilot hour is represented as one development block.
Its block path must reproduce the current Phase A target keys and metrics for
the same checkpoints and schedules.

Then extract and prepare T1:

- peak RSS must remain below 12 GiB; otherwise amend this plan to 2-hour blocks
  before collecting T2;
- record extraction and preparation wall times;
- extrapolate raw, prepared, schedule, checkpoint, and prediction storage to
  all 28 blocks, and require that projected total plus 20% headroom is free.

The comparison runner now records preparation, training-mixture, recurrent
training, and evaluation stage times. Before estimating Phase E duration,
rerun `configs/comparison-pilot2-1hz.yaml` with the machine otherwise idle
under `/usr/bin/time -v`. In the current code,
`window_build_elapsed_s` is measured after filtering to the configured
evaluation partition, so it covers only evaluated aircraft.

---

## 9. Pre-registered analysis

### Primary scenario and estimand

The primary scenario is **15 s fixed simulated delay with 10% independent
packet loss**. It represents the longest "several seconds" delay in the fixed
proposal grid and directly tests the question about longer delays. It was
fixed before test extraction. Natural OpenSky `position_age_s` is not used
to choose this value: it is source-update age, not simulated network delay
(the pilot median is 0.427 s).

GRU and LSTM are each trained with seeds 42, 43, and 44. Degradation schedules
and test-aircraft samples are fixed across seeds and estimators. On the common
targets predicted by all compared estimators:

1. compute mean horizontal error for each sampled aircraft;
2. average those aircraft means to obtain one equally weighted block mean;
3. average the three seed-specific block means for each recurrent
   architecture;
4. define paired block differences for each recurrent architecture against DR
   and against the tuned EKF separately.

This yields eight Northeast block differences for each of four pre-registered
contrasts (GRU−DR, GRU−EKF, LSTM−DR, and LSTM−EKF). Report each contrast's mean
and a Bonferroni-adjusted 98.75% two-sided t-interval (four contrasts, family
alpha 0.05), plus every raw block value. An architecture passes only when both
of its intervals have upper endpoints below zero and both mean gains exceed
its seed spread. Seed spread is the range of the three seed-level errors after
each seed has been averaged across the same eight blocks. The project succeeds
on accuracy if at least one recurrent architecture passes; failure to pass is
a valid result. Accuracy and measured computational cost are reported
separately rather than collapsed into an arbitrary combined score.

### Secondary results

Report without pass/fail claims:

- the same paired analysis at 10 s and 10% loss;
- mean, RMSE, median, and p95 error for every delay/loss scenario;
- separate contrasts against DR and tuned EKF;
- each neural seed, coverage, vertical and velocity errors;
- straight, turn, climb, and descent strata;
- per-slot results and results excluding pilot-aircraft ICAO24 values;
- all four Great Lakes blocks as a mild region-shift robustness check;
- scalar CPU/GPU latency, batch throughput, parameter count, and peak memory
  under documented hardware and synchronization conditions.

The eight dates, not aircraft rows or neural seeds, are the uncertainty units.
With only eight blocks, the interval describes this fixed calendar sample; it
does not establish population-wide regional performance.

---

## 10. Collection, freeze, and test access

1. Collect train blocks, then validation blocks, then test blocks.
2. During test collection, inspect only predefined quality fields, prepared
   eligible-aircraft counts, checksums, and saved sample membership. Do not
   run an estimator or inspect an error metric.
3. Apply section 7 substitutions and record them before extracting a
   replacement.
4. Tag a commit containing the final block manifest, sampling rule, analysis
   plan, and configs before the first EKF tuning or neural training run.
   Changing any frozen item restarts tuning and training.
5. Tune the EKF and select three-seed recurrent checkpoints on validation
   aircraft only; development scores use reporting aircraft only.
6. Evaluate all 12 test blocks once from the tagged commit, then hash and
   report the outputs under section 9.

---

## 11. Review checks

| Check | Result |
| --- | --- |
| No date assigned to two splits | pass: 28 distinct dates |
| No (aircraft, date) pair in two splits | pass by construction (rule 6.2) |
| Held-out region has zero train or validation rows | pass: Great Lakes blocks are test only |
| All dates are UTC dates; each block within one date | pass |
| No block overlaps a known data gap or the pilot date | pass: all 28 blocks checked |
| Test calendar cells are balanced | pass: Northeast has weekday/weekend in A/B/C/D; Great Lakes covers A/B/C/D |
| Primary analysis is fixed before test extraction | pass: section 9 fixes scenario, seeds, units, contrasts, interval, and success rule |
| Trajectories segmented within a block | required of the pipeline (section 8) |

---

## 12. Remaining operational measurements

These do not reopen the sampling or analysis design:

1. **Month availability.** Trino data is confirmed only for Jan/Apr/Jul/Oct
   2023 and Jan 2024. Other months remain untested; empty or rejected blocks
   follow the pre-registered substitution rule.
2. **Clean timing baseline.** The current runner must be rerun idle after the
   stage-timing change, under `/usr/bin/time -v`, before Phase E runtime is
   estimated.
3. **Later-stage cost.** EKF tuning and three-seed multi-block training times
   are measured on validation and training data, respectively, without test
   access.
4. **OAuth longevity.** The extractor must prove that one authenticated
   connection survives a three-hour block, or stop with a resumable hourly
   checkpoint when reauthentication is required.

The fixed test season is winter to early spring 2024. Training includes
February 2023 winter conditions but not December or January; this remains a
stated limitation, not a reason to alter the test set after collection.
