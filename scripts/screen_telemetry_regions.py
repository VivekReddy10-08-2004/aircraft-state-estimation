#!/usr/bin/env python3
"""Screen candidate regions for naturally degraded OpenSky telemetry."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from textwrap import dedent

import pandas as pd
from pyopensky.trino import Trino
from sqlalchemy import text

# Four isolated Tuesday hours at 18:00 UTC provide seasonal samples while
# keeping every Trino request restricted to one hour partition.
DEFAULT_HOURS = (
    1642528800,  # 2022-01-18 18:00 UTC
    1650391200,  # 2022-04-19 18:00 UTC
    1658253600,  # 2022-07-19 18:00 UTC
    1666116000,  # 2022-10-18 18:00 UTC
)

REGION_CASE = dedent(
    """
    CASE
        WHEN lat BETWEEN 39.0 AND 45.5 AND lon BETWEEN -76.0 AND -66.0
            THEN 'Northeast Corridor'
        WHEN lat BETWEEN 24.0 AND 34.0 AND lon BETWEEN -88.0 AND -79.0
            THEN 'Southeast / Florida'
        WHEN lat BETWEEN 35.0 AND 45.0 AND lon BETWEEN -115.0 AND -104.0
            THEN 'Mountain West'
        WHEN lat BETWEEN 35.0 AND 48.0 AND lon > -104.0 AND lon <= -94.0
            THEN 'Great Plains'
        WHEN lat BETWEEN 42.0 AND 49.0 AND lon BETWEEN -125.0 AND -116.0
            THEN 'Pacific Northwest'
        WHEN lat BETWEEN 57.0 AND 65.0 AND lon BETWEEN -154.0 AND -140.0
            THEN 'Southcentral Alaska'
    END
    """
).strip()

REGION_FILTER = dedent(
    """
    (lat BETWEEN 39.0 AND 45.5 AND lon BETWEEN -76.0 AND -66.0)
    OR (lat BETWEEN 24.0 AND 34.0 AND lon BETWEEN -88.0 AND -79.0)
    OR (lat BETWEEN 35.0 AND 45.0 AND lon BETWEEN -115.0 AND -104.0)
    OR (lat BETWEEN 35.0 AND 48.0 AND lon > -104.0 AND lon <= -94.0)
    OR (lat BETWEEN 42.0 AND 49.0 AND lon BETWEEN -125.0 AND -116.0)
    OR (lat BETWEEN 57.0 AND 65.0 AND lon BETWEEN -154.0 AND -140.0)
    """
).strip()


def screening_query(hour: int) -> str:
    """Return one explicitly hour-partitioned aggregate query."""
    return dedent(
        f"""
        WITH regional_states AS (
            SELECT
                {REGION_CASE} AS region,
                icao24,
                time,
                time - lastposupdate AS position_age_s,
                time - lastcontact AS contact_age_s,
                cardinality(serials) AS receiver_count
            FROM state_vectors_data4
            WHERE hour = {hour}
              AND onground = false
              AND ({REGION_FILTER})
        ),
        states_with_gaps AS (
            SELECT
                *,
                CAST(
                    time - lag(time) OVER (
                        PARTITION BY region, icao24 ORDER BY time
                    ) AS double
                ) AS observation_gap_s
            FROM regional_states
        )
        SELECT
            {hour} AS partition_hour,
            region,
            count(*) AS observations,
            count(DISTINCT icao24) AS aircraft,
            round(approx_percentile(position_age_s, 0.50), 2)
                AS position_age_p50_s,
            round(approx_percentile(position_age_s, 0.95), 2)
                AS position_age_p95_s,
            round(100.0 * count_if(position_age_s > 15) / count(*), 3)
                AS stale_position_pct,
            round(approx_percentile(contact_age_s, 0.95), 2)
                AS contact_age_p95_s,
            round(100.0 * count_if(contact_age_s > 15) / count(*), 3)
                AS stale_contact_pct,
            round(approx_percentile(observation_gap_s, 0.50), 2)
                AS gap_p50_s,
            round(approx_percentile(observation_gap_s, 0.95), 2)
                AS gap_p95_s,
            round(avg(receiver_count), 2) AS mean_receivers,
            round(100.0 * count_if(receiver_count <= 1) / count(*), 3)
                AS single_receiver_pct,
            round(100.0 * count_if(receiver_count IS NULL) / count(*), 3)
                AS missing_receivers_pct
        FROM states_with_gaps
        GROUP BY region
        ORDER BY region
        """
    ).strip()


def diagnostic_query(hour: int) -> str:
    """Return a minimal one-partition query that identifies an empty stage."""
    return dedent(
        f"""
        SELECT
            {hour} AS partition_hour,
            count(*) AS partition_rows,
            count_if(lat IS NOT NULL AND lon IS NOT NULL) AS positioned_rows,
            count_if(onground = false) AS airborne_rows,
            count_if({REGION_FILTER}) AS regional_rows,
            count_if(onground = false AND ({REGION_FILTER}))
                AS regional_airborne_rows,
            min(time) AS minimum_time,
            max(time) AS maximum_time
        FROM state_vectors_data4
        WHERE hour = {hour}
        """
    ).strip()


def weighted_mean(group: pd.DataFrame, column: str) -> float:
    values = pd.to_numeric(group[column], errors="coerce")
    weights = pd.to_numeric(group["observations"], errors="coerce")
    valid = values.notna() & weights.notna() & weights.gt(0)
    if not valid.any():
        return float("nan")
    return float((values.loc[valid] * weights.loc[valid]).sum() / weights.loc[valid].sum())


def rank_regions(detail: pd.DataFrame) -> pd.DataFrame:
    """Aggregate hourly results and compute a transparent relative-risk score."""
    rows: list[dict[str, float | int | str]] = []
    weighted_columns = (
        "position_age_p50_s",
        "position_age_p95_s",
        "stale_position_pct",
        "contact_age_p95_s",
        "stale_contact_pct",
        "gap_p50_s",
        "gap_p95_s",
        "mean_receivers",
        "single_receiver_pct",
        "missing_receivers_pct",
    )

    for region, group in detail.groupby("region", sort=True):
        row: dict[str, float | int | str] = {
            "region": str(region),
            "partitions": int(group["partition_hour"].nunique()),
            "observations": int(group["observations"].sum()),
            "mean_aircraft_per_hour": float(group["aircraft"].mean()),
        }
        row.update({column: weighted_mean(group, column) for column in weighted_columns})
        rows.append(row)

    ranked = pd.DataFrame(rows)
    risk_components = {
        "stale_position_pct": 0.35,
        "stale_contact_pct": 0.20,
        "gap_p95_s": 0.30,
        "single_receiver_pct": 0.15,
    }
    ranked["degradation_score"] = 0.0
    for column, weight in risk_components.items():
        percentile_rank = ranked[column].rank(method="average", pct=True)
        ranked["degradation_score"] += weight * percentile_rank * 100.0

    ranked["degradation_score"] = ranked["degradation_score"].round(1)
    ranked = ranked.sort_values(
        ["degradation_score", "stale_position_pct"], ascending=False
    ).reset_index(drop=True)
    ranked.insert(0, "rank", ranked.index + 1)
    return ranked


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--hour",
        type=int,
        action="append",
        dest="hours",
        help="UTC hour-start Unix timestamp; repeat for multiple sequential queries",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/telemetry-screening"),
    )
    parser.add_argument(
        "--diagnose",
        action="store_true",
        help="run only a staged count for exactly one --hour partition",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    hours = tuple(args.hours or DEFAULT_HOURS)
    if args.diagnose:
        if args.hours is None or len(hours) != 1:
            raise SystemExit("--diagnose requires exactly one explicit --hour")
        hour = hours[0]
        print(f"Diagnosing one hour partition: {hour}", flush=True)
        client = Trino()
        with client.connect() as connection:
            result = connection.execute(text(diagnostic_query(hour)))
            frame = pd.DataFrame.from_records(
                result.fetchall(), columns=list(result.keys())
            )
        if frame.empty:
            raise RuntimeError("Trino returned no row for the diagnostic aggregate.")
        print(frame.to_string(index=False))
        return

    args.output_dir.mkdir(parents=True, exist_ok=True)
    detail_path = args.output_dir / "hourly_metrics.csv"
    if detail_path.exists():
        all_detail = pd.read_csv(detail_path)
        completed_hours = set(
            pd.to_numeric(all_detail["partition_hour"], errors="coerce")
            .dropna()
            .astype(int)
        )
    else:
        all_detail = pd.DataFrame()
        completed_hours = set()

    pending_hours = [hour for hour in hours if hour not in completed_hours]
    if pending_hours:
        # Reuse one authenticated connection for all sequential requests. This
        # avoids repeated OAuth prompts and bypasses a pyOpenSky 2.17 progress
        # cursor race that can discard small aggregate result sets.
        client = Trino()
        with client.connect() as connection:
            for hour in pending_hours:
                started = time.monotonic()
                print(f"Querying one hour partition: {hour}", flush=True)
                result = connection.execute(text(screening_query(hour)))
                frame = pd.DataFrame.from_records(
                    result.fetchall(), columns=list(result.keys())
                )
                elapsed = time.monotonic() - started
                if frame.empty:
                    raise RuntimeError(
                        f"Trino returned zero regional aggregate rows for {hour}; "
                        "the hour was not checkpointed. Diagnose the partition with: "
                        "uv run python scripts/screen_telemetry_regions.py "
                        f"--diagnose --hour {hour}"
                    )

                all_detail = pd.concat([all_detail, frame], ignore_index=True)
                all_detail = all_detail.drop_duplicates(
                    ["partition_hour", "region"], keep="last"
                ).sort_values(["partition_hour", "region"])
                all_detail.to_csv(detail_path, index=False)
                print(
                    f"Completed {hour} in {elapsed:.1f} seconds "
                    f"({len(frame)} regions); checkpoint saved",
                    flush=True,
                )
                if elapsed > 300:
                    raise RuntimeError(
                        "A query exceeded five minutes; stopping before requesting "
                        "another partition. Narrow the regions or inspect Trino first."
                    )
    else:
        print("All requested hour partitions are already checkpointed.")

    detail = all_detail.loc[all_detail["partition_hour"].isin(hours)].copy()
    if detail.empty:
        raise RuntimeError("No completed screening partitions are available to rank.")

    ranked = rank_regions(detail)
    ranked.to_csv(args.output_dir / "region_ranking.csv", index=False)

    display_columns = [
        "rank",
        "region",
        "degradation_score",
        "stale_position_pct",
        "stale_contact_pct",
        "gap_p95_s",
        "single_receiver_pct",
        "mean_receivers",
        "observations",
    ]
    print("\nCandidate-region ranking (higher score = more degraded):")
    print(ranked[display_columns].to_string(index=False))
    print(f"\nResults written to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
