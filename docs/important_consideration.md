## Tools & Performance Considerations¶

## Repeated failure to follow these guidelines will result in your account being suspended.

Always filter on the partition column. Always.

Python Libraries
traffic and pyOpenSky are the recommended tools for most users. They provide high-level APIs for trajectory extraction, flight filtering, and more, and they query Trino natively without requiring you to write raw SQL.

The performance rules below apply equally whether you are writing raw SQL or using traffic / pyOpenSky. Both libraries ultimately issue Trino queries on your behalf. If you request a large, unpartitioned time range through the Python API, you will trigger exactly the same full-table scan as a poorly written SQL query. Always scope your requests to the smallest time window you actually need.

# Performance Guidelines¶
    1. Always filter on the partition column.

Every query must include a WHERE clause on the appropriate partition column:

hour - used by the state-vector and decoded-message tables described above, including flarm_decoded.

day - used by flights_data4 and flights_data5.

The partition value is the Unix timestamp at the start of the respective hour or day. Without this filter, Trino performs a full table scan across the entire dataset, which is extremely slow and degrades performance for all users. Note that this is now automatically enforced by Trino since upgrading to version 479 and violating queries will be rejected.

-- Correct: partition filter present
SELECT * FROM state_vectors_data4
WHERE hour = 1480762800
  AND icao24 = 'a0d724';

-- WRONG: no partition filter - will scan the entire table
SELECT * FROM state_vectors_data4
WHERE icao24 = 'a0d724';
Note

For flights_data4 and flights_data5, always use WHERE day = <unix_day_timestamp> instead of hour. Filtering on time alone is not sufficient - you must also include the partition column.

2. Break large queries into smaller chunks.

Multiple targeted queries - each covering a short partition range - are faster and less resource-intensive than a single query spanning many days or weeks.

3. Limit parallel queries.

The system is a shared resource. Each user is limited to two concurrent queries and two queued queries. Global limits also apply; if you receive a queue error, wait and retry.

4. Avoid long-running queries.

The maximum query duration is 30 minutes, including queuing time. If a query takes more than five minutes, reduce the time frame and/or split it into batches.

5. Avoid large table scans.

If a query gets rejected with Exceeded scan limit of 100GB, reduce the time frame and/or split it into batches.

6. Do not run large global bulk downloads via ad-hoc queries.

Downloading all data there is in a given table globally for a week or more is not the purpose of a database interface such as Trino and almost never needed for a research project, which typically focuses on specific areas and/or aircraft. If you truly need many full-day datasets, i.e. complete table snapshots like these examples https://opensky-network.org/data/scientific#d11, contact us for alternative bulk-download solutions. Note that this is truly a very rare need and possible only in very exceptional cases, not for general student work, and may require an extraction fee to cover our time investment.

Killing Queries¶
If your process is stuck or running an unintended query, open the Trino UI, filter by your username, navigate to the query subpage, and click KILL in the top-right corner.

Useful Query Examples¶
The examples below are illustrative. For production use, consider the traffic and pyOpenSky libraries, which handle many of these patterns for you.

Latest Position per Aircraft (Every Minute)¶
SELECT v.*
FROM state_vectors_data4 v
JOIN (
    SELECT FLOOR(time / 60) AS minute,
           MAX(time)        AS recent,
           icao24
    FROM state_vectors_data4
    WHERE hour = 1480762800
    GROUP BY icao24, FLOOR(time / 60)
) m
  ON  v.icao24 = m.icao24
  AND v.time   = m.recent
WHERE v.hour = 1480762800;
Last Position Seen by a Specific Receiver¶
SELECT v.*
FROM state_vectors_data4 v
JOIN (
    SELECT MAX(t.time) AS recent,
           COUNT(*)    AS cnt,
           t.icao24
    FROM state_vectors_data4 t
    CROSS JOIN UNNEST(t.serials) AS s(item)
    WHERE t.hour   = 1480762800
      AND s.item   = 1344390019
    GROUP BY t.icao24
    HAVING COUNT(*) > 30
) m
  ON  v.icao24 = m.icao24
  AND v.time   = m.recent
WHERE v.hour = 1480762800;
Note

The HAVING COUNT(*) > 30 filter reduces noise from erroneous receiver associations. You can refine results further with latitude and longitude constraints.

Count Distinct Aircraft in an Airspace Sector¶
Example: Frankfurt Airport vicinity.

SELECT COUNT(DISTINCT icao24)
FROM state_vectors_data4
WHERE lat  BETWEEN 49.98 AND 50.07
  AND lon  BETWEEN 8.48  AND 8.62
  AND hour = 1493892000;
Known Data Gaps¶
Due to outages, some historical data was permanently lost. Exclude the periods below from your research to ensure accuracy (all times UTC):

Start

End

2023-01-02 23:00

2023-01-03 10:00

2023-01-18 11:00

2023-01-23 07:00

2023-06-21 13:00

2023-06-21 22:00

2023-11-15 06:00

2023-11-16 08:00

2023-11-20 01:00

2023-11-20 03:00

2023-12-02 08:00

2023-12-05 03:00

2024-05-20 10:00

2024-05-21 05:00

2026-01-02 19:00

2026-01-03 18:00

2026-01-24 08:00

2026-01-24 17:00

Processing Changes¶
The processing pipeline changed at the times below. Data from each start time onwards was produced by the new version, so results can differ across these boundaries (all times UTC):

Data interval start

Change

2026-08-13 12:10

ADS-B decoder fixes and state vector fixes

2026-08-14 08:10

Refactored code for better performance

You are now ready to query OpenSky’s historical dataset. If you discover anything noteworthy or have suggestions for improving this guide, please reach out to us.

