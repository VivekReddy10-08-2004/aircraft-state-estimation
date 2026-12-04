# Dataset sampling plan (Task 7, Phase B)

This plan fixes which OpenSky hours are collected and which split each belongs
to, before any data beyond the pilot is downloaded. Once approved, the block
schedule in section 5 is the split manifest of record. It is frozen before any
EKF tuning or neural training on the new data (section 9).

| Item | Value |
| --- | --- |
| Status | Draft, awaiting review |
| Total budget | 66 hours in 22 blocks of 3 contiguous hours |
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
| One hour costs about 3 min of query time and 95 MB of Parquet | 66 hours cost about 3.5 h of sequential queries and about 6.3 GB |
| One hour peaks at 6.7–8.3 GiB in the comparison runner | The runner cannot load many hours at once (section 8) |
| Trino returned data for Jan/Apr/Jul/Oct 2023 and Jan 2024; 2018–2022 returned nothing | Only 2023–2024 is eligible; other months must be confirmed on extraction |

---

## 2. Budget

| Split | Region | Blocks | Hours |
| --- | --- | ---: | ---: |
| train | Northeast | 12 | 36 |
| validation | Northeast | 4 | 12 |
| test | Northeast | 4 | 12 |
| test | Great Lakes | 2 | 6 |
| **Total** | | **22** | **66** |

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
the Phase C extractor. The Great Lakes box covers
busy airspace (Chicago, Detroit) of comparable density and does not overlap
the Northeast box. It contributes zero training or validation rows, so it
measures generalization to unseen airspace.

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

### Test (Great Lakes, held-out region)

| # | Date | Day | Slot | First partition |
| ---: | --- | --- | --- | ---: |
| H1 | 2024-01-24 | Wed | B | 1706115600 |
| H2 | 2024-03-16 | Sat | C | 1710622800 |

Validation and test each cover every slot once, with weekdays and weekends.
T4, T8 and V1 contain the 18:00 UTC hour of the existing seasonal configs
(`configs/trino-northeast-2023-*.yaml`).

---

## 6. Split rules

1. **Split by date.** Every date belongs to exactly one split. Dates are UTC.
   Train dates (Feb–Sep 2023) precede validation dates (Oct–Nov 2023), which
   precede test dates (Jan–Mar 2024).
2. **No split inside a date.** Because no date is shared, no
   (aircraft, date) pair can appear in two splits.
3. **Validation selection and reporting.** Within the validation blocks,
   aircraft are divided 50/50 into `validation` (checkpoint selection) and
   `reporting` (scored), as in Phase A (`effebca`).
4. **Segmentation stays within a block.** Trajectories never span two blocks.
5. **Known overlap.** The same aircraft (same `icao24`) can appear on train
   and test dates. This is accepted: the split separates days and airspace,
   not airframes. The methodology must state it.
6. **Pilot.** The pilot hour is excluded from every split. Pilot aircraft are
   not excluded, since aircraft recur across dates by design (rule 5).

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

1. **Observations per block.** Segmentation, repeated-position reduction,
   and ENU projection run on one block at a time and are written to disk.
2. **Training mixture by sampling.** Each block contributes windows to the
   training mixture by reservoir sampling, with a quota proportional to its
   eligible rows. The total window budget stays fixed (currently 50,000 train
   and 10,000 validation windows per scenario), so training memory does not
   grow with the number of blocks.
3. **Evaluation per block.** Each estimator runs on one block at a time;
   predictions are written per block and metrics are aggregated from disk.
4. **Memory gate.** The first block processed must peak below 12 GiB, leaving
   headroom under the 16 GiB limit. If it does not, blocks shrink to 2 hours
   and the budget table is amended before further collection.

---

## 9. Collection order and test access

1. Collect train blocks, then validation blocks, then test blocks.
2. For test blocks, only per-hour quality reports are read during collection
   (row counts, cadence, staleness, flag counts). No estimator is run on test
   data before Phase E.
3. The block schedule, including any substitutions, is frozen before the
   first EKF tuning run or neural training run on the new data. After that,
   changing it requires restarting tuning and training.

---

## 10. Review checks

| Check | Result |
| --- | --- |
| No date assigned to two splits | pass: 22 distinct dates |
| No (aircraft, date) pair in two splits | pass by construction (rule 6.2) |
| Held-out region has zero train or validation rows | pass: Great Lakes blocks are test only |
| All dates are UTC dates; each block within one date | pass |
| No block overlaps a known data gap or the pilot date | pass: all 22 blocks checked |
| Trajectories segmented within a block | required of the pipeline (section 8) |

---

## 11. Open points for review

1. **Budget size.** 66 hours is a first allocation. If the first training
   runs show continued gains from more data, extra train blocks can be added
   only before the freeze (section 9).
2. **Month availability.** Trino data is confirmed only for Jan/Apr/Jul/Oct
   2023 and Jan 2024. Other months are expected to work but are untested;
   empty blocks follow the substitution rule.
3. **Test season.** Test is winter–early spring 2024. Training covers
   February 2023 for winter conditions but no December or January.
4. **Pilot aircraft.** Rule 6.6 keeps pilot aircraft eligible for test. The
   alternative, excluding them, would remove a large share of recurring
   airline aircraft.
