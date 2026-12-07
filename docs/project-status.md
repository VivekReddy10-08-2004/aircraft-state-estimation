# Project status and next action

Status date: 2026-12-06

This is the handoff page for the current implementation state. The frozen
dataset and analysis design remains in
[`dataset-sampling-plan.md`](dataset-sampling-plan.md); measured development
results remain in [`phase-a-pilot2-results.md`](phase-a-pilot2-results.md).

## Objective

Determine whether GRU or LSTM state estimation improves enough under controlled
telemetry delay and packet loss to justify its computational cost relative to
causal dead reckoning and a tuned EKF. Final claims require multiple frozen
test dates; the one-hour pilot is development evidence only.

## Current state

| Area | State | Evidence or remaining boundary |
| --- | --- | --- |
| Canonical ingestion | complete | Archive and Trino adapters produce the same normalized contract |
| Cleaning and trajectories | complete | Gap-only preliminary segmentation, repeated-position reduction, and jump-aware final segmentation |
| Telemetry degradation | complete | Persisted causal schedules with independent event and arrival times |
| Estimators | complete for development | Causal DR, delay-aware EKF, GRU, and LSTM use shared schedules and targets |
| Phase A pilot | complete | Full 20-scenario development grid; known segmentation, pool, zero-delay, and selection-overlap defects resolved |
| Phase B design | complete and frozen for implementation | 84 hours in 28 blocks; deterministic sampling and block-level primary analysis fixed in advance |
| Clean timing baseline | pending | Stage timers exist, but the current runner has not been rerun idle under `/usr/bin/time -v` |
| Phase C1 manifest | complete | Commit `3647fcb`; `configs/blocks.yaml` and strict validation match all 28 planned blocks |
| Phase C2 extraction | complete offline | Commit `7b7d46a`; guarded sequential queries, strict checkpoints, resume/idempotency, provenance, cancellation, and non-networked query printing are tested |
| Phase C3–C7 | not implemented | Per-block preparation, manifest partitions, training mixture, test sampling/evaluation, and aggregation remain |
| Phase D collection | not started | No block has been accepted into `artifacts/blocks/` |
| Phase E final experiment | not started | No final EKF tuning, three-seed training, or frozen test evaluation has run |

Local commits are ahead of `origin/master`. Phase C1 and C2 are committed and
the extractor has passed its offline acceptance boundary. At the latest review,
all 122 tests, scoped Ruff (`src`, `tests`, and `scripts`), mypy, and
`git diff --check` passed. No live OpenSky query was used to validate C2.

The CUDA environment is ready for later training (PyTorch CUDA 12.8 sees the
RTX 4090). Storage is not ready: the filesystem had about 80 GB free at 92%
usage, while existing artifacts already occupied about 15 GB. T1 must supply a
measured full-experiment storage projection before collection continues.

## Recommended next action: measure the clean timing baseline

Do not query T1 yet. With the machine otherwise idle, rerun the existing
development comparison from committed code into a new output directory:

```sh
/usr/bin/time -v uv run compare-estimators \
  --config configs/comparison-pilot2-1hz.yaml \
  --output-dir artifacts/comparison/pilot2-2023-01-16T18-northeast-timing-baseline
```

This reads the already-ingested pilot data; it does not connect to Trino.
Record the external elapsed time and maximum RSS, plus `elapsed_s`,
`peak_memory_bytes`, all four `stage_elapsed_s` values, and per-scenario
`window_build_elapsed_s` from `run-report.json`. Confirm the output completed
all 20 scenarios and that window building still occurs after filtering to the
reporting partition.

After recording that baseline, implement Phase C3 per-block preparation. Do
not collect T1 yet: first reproduce the pilot hour through the block path, then
use the live-run gates below for the one allowed T1 resource measurement.

## Mandatory OpenSky directions for agents

Before writing, reviewing, or running any OpenSky Trino code, read
[`important_consideration.md`](important_consideration.md) completely and use
it as the operational source of truth. In particular:

- every `state_vectors_data4` statement must contain one literal `hour = ...`
  partition predicate; a time predicate is not a substitute;
- keep this project to one sequential query at a time, below OpenSky's limit of
  two concurrent and two queued queries;
- retain the manifest region predicate so a three-hour block is three bounded
  regional partition queries, never one broad scan;
- stop and investigate any query over five minutes or any 100 GB scan-limit
  rejection; do not broaden the query or retry it unchanged;
- keep the Trino UI open and filtered to the account during every live run;
  kill a stuck or unintended server query there;
- never use ad-hoc global or multi-day bulk queries;
- validate every block against the known UTC data gaps before connecting;
- if `important_consideration.md` changes its gaps or processing boundaries,
  update the machine-readable validation and its tests before the next query.

Live Trino execution is a manual integration action, not part of an automated
test suite. An agent must not start it merely because offline tests pass.

## Gates before the first live T1 run

All of these must be true:

1. the working tree is clean at a named commit containing C1/C2;
2. the full offline suite, Ruff, and mypy pass;
3. `uv run extract-blocks --block T1 --print-queries` shows exactly three SQL
   statements, each with its own `hour` and Northeast bounds;
4. the operator has the Trino UI open and knows how to kill the query;
5. no other project query is running;
6. the output location has enough free space for T1 and its temporary files.

Only then run one T1 extraction under `/usr/bin/time -v`. Do not proceed to T2.
Prepare T1, measure peak RSS and total disk amplification, and apply the gates
in sampling-plan section 8: below 12 GiB peak RSS and projected full storage
plus 20% headroom available. If either fails, amend the plan before any further
collection.

## Later order of work

1. C3: prepare each three-hour block together and preserve cross-hour tracks.
2. C4: assign partitions from the block manifest and split validation aircraft
   globally into selection and reporting groups.
3. C5: build proportional fixed-budget training mixtures without loading all
   blocks together.
4. C6: persist the deterministic 150-aircraft sample and evaluate one test
   block at a time.
5. C7: aggregate aircraft-equal block metrics and the pre-registered paired
   intervals from disk.
6. Reproduce Phase A through the block path, then pass T1 resource gates.
7. Collect train, validation, and finally test blocks under the frozen access
   rules. Test error metrics remain unopened until Phase E.

