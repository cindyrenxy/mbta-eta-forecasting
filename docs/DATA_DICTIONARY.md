# Data Dictionary and Stop-Event to Segment Transformation

Last updated: 2026-10-16.

> **Publication note (2026-11-29).** Counts, missing percentages and verifications marked "8 weeks" include Week 8
> (2026-10-05 to 2026-10-11); the development population is weeks 1-7. The raw files are not published. Column
> descriptions paraphrase the LAMP dictionary. Identifiers in the worked example were removed.
>
> **Arrival-source precedence.** The LAMP dictionary says GTFS-RT first, TransitMaster as fallback. The data does not
> follow this at terminals: where both sources exist, the terminal arrival equals TransitMaster rather than GTFS-RT on
> 71.2% of rows (weeks 4-7; [diagnostics](../modeling/baseline_terminal_diagnostics/REPORT.md)). Which source is correct
> is not known.

**Sources**
- Official definitions: [LAMP data dictionary](https://github.com/mbta/lamp/blob/main/Data_Dictionary.md).
- Observed types and missingness: the local data.

**Datasets**
- `eda/data/bus_events/YYYY-MM-DD.parquet`: the 8-week extract.
  - Coverage: 2026-08-17 to 2026-10-11.
  - Size: 19,629,531 rows, 31 of the 61 raw columns.
  - Columns are chosen by `WINDOW_COLUMNS` in `eda/download_or_load_sample.py`.
- `eda/data/LAMP_RECENT_Bus_Events.parquet`: the 7-day sample with all 61 columns. Used for the audit only.

## 1. Raw column dictionary

**Missing %**
- Measured on the 8-week extract.
- † marks columns that are not in the extract. Their values come from the 6 complete days of the 7-day sample.

**"Available at prediction time"** refers to the target row *k* when the bus departs stop *k-1*. "Planned" means the value is known from the schedule before the trip starts.

| # | Column | Type | In 8-week extract | Missing % | Description | Modeling relevance | Available at prediction time (row k) |
|---|---|---|---|---|---|---|---|
| 1 | `service_date` | DATE | Yes | 0.00 | Scheduled service day; starts at 03:00 and can extend past midnight. | Key, calendar features | Yes (planned) |
| 2 | `route_id` | VARCHAR | Yes | 0.00 | GTFS route identifier. | Key, feature | Yes (planned) |
| 3 | `trip_id` | VARCHAR | Yes | 0.00 | GTFS trip identifier. | Key (trip partition) | Yes (planned) |
| 4 | `tm_pullout_id` | VARCHAR | Yes | 0.00 | TransitMaster id that separates vehicles serving the same trip. | Deduplication only | Yes, but used as an id only |
| 5 | `start_time` | BIGINT | Yes | 5.30 | Trip start time in seconds after service-date midnight (GTFS-RT trip descriptor). | Low (plan_start_time preferred) | Yes (planned) |
| 6 | `start_dt` | TIMESTAMP | No | 5.57 † | service_date combined with start_time. | No | Yes (planned) |
| 7 | `stop_count` | UINTEGER | Yes | 0.00 | Total number of stop events recorded for the trip. | No | No (depends on the whole observed trip) |
| 8 | `direction_id` | TINYINT | Yes | 0.00 | Direction of travel code (0/1). | Key, feature | Yes (planned) |
| 9 | `stop_id` | VARCHAR | Yes | 0.00 | Current stop k (GTFS stop id). | Key (segment) | Yes (planned) |
| 10 | `checkpoint_id` | VARCHAR | No | 77.08 † | GTFS checkpoint identifier. | Low | Yes (planned) |
| 11 | `gtfs_stop_sequence` | BIGINT | No | 0.80 † | Stop sequence in GTFS stop_times. | Low | Yes (planned) |
| 12 | `stop_sequence` | UINTEGER | Yes | 0.00 | Rank of this stop crossing within (service_date, trip, pullout); used to order events. | Key (ordering), feature | Yes (planned) |
| 13 | `vehicle_label` | VARCHAR | Yes | 0.00 | Vehicle label from GTFS-RT. | Key (trip partition) | Yes (assigned vehicle) |
| 14 | `gtfs_first_in_transit_dt` | TIMESTAMP | No | 18.72 † | Earliest GTFS-RT IN_TRANSIT_TO timestamp toward this stop. | No | Borderline (around departure from k-1); not used |
| 15 | `gtfs_last_in_transit_dt` | TIMESTAMP | No | 5.57 † | Latest GTFS-RT IN_TRANSIT_TO timestamp for the vehicle. | No | No |
| 16 | `previous_stop_id` | VARCHAR | Yes | 3.50 | Previous stop k-1 on the trip (no description in the official dictionary). | Key (segment) | Yes (planned) |
| 17 | `latitude` | DOUBLE | Yes | 5.30 | Vehicle latitude at its earliest IN_TRANSIT_TO position toward this stop (not the stop location). | Low (segment-length proxy only) | Borderline; use GTFS static stop coordinates instead |
| 18 | `longitude` | DOUBLE | Yes | 5.30 | Vehicle longitude at the same position. | Low | Borderline; see latitude |
| 19 | `tm_stop_sequence` | BIGINT | No | 1.81 † | TransitMaster stop-crossing rank. | No | Yes (planned) |
| 20 | `timepoint_order` | UINTEGER | No | 1.81 † | Order of planned timepoints in the route pattern. | Low | Yes (planned) |
| 21 | `timepoint_id` | BIGINT | Yes | 76.33 | TransitMaster timepoint id; non-null marks a timepoint stop. | Feature (is_timepoint) | Yes (planned) |
| 22 | `pattern_id` | BIGINT | No | 1.80 † | TransitMaster pattern id. | Low | Yes (planned) |
| 23 | `tm_actual_arrival_dt` | TIMESTAMP | Yes | 78.29 | TransitMaster actual arrival at the stop. | Data-source flag only | No (event at stop k) |
| 24 | `tm_actual_departure_dt` | TIMESTAMP | No | 78.35 † | TransitMaster actual departure from the stop. | No | No (event at stop k) |
| 25 | `tm_actual_arrival_time_sam` | BIGINT | No | 78.35 † | tm_actual_arrival_dt as seconds after service date. | No | No |
| 26 | `tm_actual_departure_time_sam` | BIGINT | No | 78.35 † | tm_actual_departure_dt as seconds after service date. | No | No |
| 27 | `tm_planned_sequence_end` | BIGINT | No | 1.81 † | TransitMaster sequence of the planned end timepoint. | No | Yes (planned) |
| 28 | `timepoint_abbr` | VARCHAR | No | 76.43 † | Timepoint abbreviation. | No | Yes (planned) |
| 29 | `timepoint_name` | VARCHAR | No | 76.43 † | Timepoint name. | No | Yes (planned) |
| 30 | `schedule_joined` | VARCHAR | Yes | 0.00 | Schedule source: GTFS, TM or JOIN (both). | Slicing only | Yes (schedule metadata) |
| 31 | `trip_id_gtfs` | VARCHAR | No | 5.57 † | Raw GTFS-RT trip id before cleanup. | No | Yes |
| 32 | `block_id` | VARCHAR | Yes | 0.80 | GTFS block (vehicle duty) id. | Experimental | Yes (planned) |
| 33 | `service_id` | VARCHAR | No | 0.00 † | GTFS service calendar id. | Low | Yes (planned) |
| 34 | `route_pattern_id` | VARCHAR | Yes | 0.00 | GTFS route pattern id. | Feature (optional) | Yes (planned) |
| 35 | `route_pattern_typicality` | BIGINT | Yes | 0.00 | Typicality of the route pattern (1 = typical; 4 = shuttles in this window). | Scope filter, feature | Yes (planned) |
| 36 | `direction` | VARCHAR | No | 0.00 † | Human-readable direction. | No (duplicate of direction_id) | Yes |
| 37 | `direction_destination` | VARCHAR | No | 0.00 † | Trip terminus. | No | Yes |
| 38 | `plan_stop_count` | UINTEGER | No | 0.00 † | Number of scheduled stops on the trip. | Optional | Yes (planned) |
| 39 | `plan_start_time` | BIGINT | Yes | 0.00 | Scheduled trip start, seconds after service-date midnight. | Optional | Yes (planned) |
| 40 | `plan_start_dt` | TIMESTAMP | No | 0.00 † | Scheduled trip start timestamp. | No | Yes (planned) |
| 41 | `stop_name` | VARCHAR | No | 0.80 † | GTFS stop name. | No (documentation only) | Yes |
| 42 | `plan_stop_departure_dt` | TIMESTAMP | No | 0.00 † | Scheduled departure timestamp. Inconsistent in the data (local time - 4 h); do not use. | No | Yes, but unreliable |
| 43 | `plan_stop_departure_sam` | BIGINT | Yes | 0.00 | Scheduled departure at stop k, seconds after local midnight of service_date. | Feature (time of day) | Yes (planned) |
| 44 | `plan_travel_time_seconds` | BIGINT | Yes | 4.29 | Scheduled departure-to-departure time from stop k-1 (1-minute resolution). | Feature (schedule) | Yes (planned) |
| 45 | `plan_route_direction_headway_seconds` | BIGINT | Yes | 3.68 | Planned headway to the NEXT trip on the same route and direction. | Optional | Yes (planned) |
| 46 | `plan_direction_destination_headway_seconds` | BIGINT | No | 3.35 † | Planned headway to the next trip with the same destination. | No | Yes (planned) |
| 47 | `stop_arrival_dt` | TIMESTAMP | No | 7.97 † | Estimated arrival at stop k (documented as GTFS-RT first, TransitMaster fallback; not followed at terminals, see note). | Target construction | No (event at stop k) |
| 48 | `stop_departure_dt` | TIMESTAMP | No | 7.97 † | Estimated departure from stop k. | Target construction (row k+1) | No (event at stop k) |
| 49 | `gtfs_first_in_transit_seconds` | BIGINT | No | 18.72 † | gtfs_first_in_transit_dt as seconds after service date. | No | Borderline |
| 50 | `stop_arrival_seconds` | BIGINT | Yes | 7.67 | stop_arrival_dt as seconds after local midnight of service_date. | Target construction | No (event at stop k) |
| 51 | `stop_departure_seconds` | BIGINT | Yes | 7.67 | stop_departure_dt as seconds after local midnight; row k-1's value defines the prediction time. | Target construction, lag features | Row k: No. Row k-1: Yes |
| 52 | `travel_time_seconds` | BIGINT | Yes | 10.98 | Arrival at stop k minus the last observed departure before it (single segment only if k-1 departure is observed). | TARGET | No (it is the label) |
| 53 | `stopped_duration_seconds` | BIGINT | Yes | 7.67 | Estimated time stopped at stop k (departure - arrival). | Lag feature only (from earlier stops) | Row k: No. Earlier rows: Yes |
| 54 | `route_direction_headway_seconds` | BIGINT | Yes | 13.38 | Actual time between the previous bus and this bus at stop k (same route, direction). | Lag feature only (row k-1) | Row k: No. Row k-1: Yes |
| 55 | `direction_destination_headway_seconds` | BIGINT | No | 13.37 † | Same as above by destination. | No | Row k: No |
| 56 | `gtfs_departure_dt` | TIMESTAMP | No | 12.55 † | Earliest GTFS-RT STOPPED_AT timestamp for the trip-stop pair. | No | No |
| 57 | `gtfs_arrival_dt` | TIMESTAMP | Yes | 9.37 | Earliest GTFS-RT STOPPED_AT timestamp at stop k. | Data-source flag only | No (event at stop k) |
| 58 | `is_full_trip` | BOOLEAN | Yes | 0.00 | True if the trip has both a start and an end point. | No | No (depends on the trip end) |
| 59 | `point_type` | VARCHAR | Yes | 75.91 | start / mid / end marker; NULL for most stops. | First-stop filter only | Partly ('end' depends on trip end) |
| 60 | `public_operator_id` | BIGINT | No | 5.02 † | Anonymized operator id. | No (sensitive; not extracted) | Not used |
| 61 | `waiver_remark` | VARCHAR | No | 99.38 † | Bus Ops waiver code. | No | No (post hoc) |

**Notes**
- `latitude`/`longitude` are **vehicle positions**, not stop coordinates. The EDA uses their per-stop median only as a rough segment-length proxy. Modeling should use GTFS static stop coordinates (the LAMP GTFS archive) if distance is needed.
- Timestamps marked `_dt` are stored as naive timestamps.
  - `stop_*_dt` equal local wall-clock time.
  - `plan_stop_departure_dt` is 4 h behind `plan_stop_departure_sam` and must not be used.
- Use the `*_sam` / `*_seconds` fields for all time arithmetic.

## 2. Derived fields (computed in `eda/build_eda_tables.py`, `build_base_tables()`)

| Derived field | Definition | Source columns |
|---|---|---|
| `week` | `(service_date - 2026-08-17) // 7 + 1`. Values 1-8; Monday-Sunday weeks. | `service_date` |
| `day_type` | `Weekday`, `Saturday` or `Sunday` | `service_date` |
| `is_holiday` | `service_date` in the holiday list (Labor Day 2026-09-07) | `service_date` |
| `schedule_period` | `summer` before 2026-09-06, `fall` from that date | `service_date` |
| `is_complete_day` | Last actual arrival is within 1 h of the last planned departure | `stop_arrival_seconds`, `plan_stop_departure_sam` |
| `hour` | `floor(plan_stop_departure_sam / 3600) % 24` (local clock hour) | `plan_stop_departure_sam` |
| `time_period` | early 03-06, am_peak 07-09, midday 10-15, pm_peak 16-18, evening 19-21, night 22-02 | `hour` |
| `is_first_stop` | `stop_sequence = 1 OR point_type = 'start'` | `stop_sequence`, `point_type` |
| `is_timepoint` | `timepoint_id IS NOT NULL` | `timepoint_id` |
| `is_shuttle` | `route_id LIKE 'Shuttle%'` | `route_id` |
| `prev_departure_sec` | `LAG(stop_departure_seconds)` over (service_date, trip_id, vehicle_label) ordered by `stop_sequence` | `stop_departure_seconds` |
| `has_prev_departure` | `prev_departure_sec IS NOT NULL` | as above |
| segment key | `(route_id, direction_id, previous_stop_id, stop_id)` | raw ids |
| `segment_distance_m` | Haversine distance between per-stop median vehicle positions (a proxy) | `latitude`, `longitude` |
| `has_gtfs_rt_arrival` / `has_transitmaster_arrival` | Timestamp source flags | `gtfs_arrival_dt`, `tm_actual_arrival_dt` |

## 3. Stop-event to segment transformation

### 3.1 What one raw row is

One raw row is **one stop event**: one vehicle serving one trip at one stop on one service date. LAMP describes the grain as `trip_id` / `stop_sequence` / `vehicle_label` per `service_date`. The row records:

- the scheduled departure at that stop,
- the estimated arrival and departure at that stop,
- `travel_time_seconds`, which describes how the bus **reached** this stop from earlier stops.

There is no separate segment table. A segment observation is the *k*-th stop event, read together with the departure at stop *k-1*.

### 3.2 Identifying trips and adjacent stops

- **Trip partition:** `(service_date, trip_id, vehicle_label)`.
  - `vehicle_label` is required because 44,600 rows share `(service_date, trip_id, stop_sequence)` with another vehicle (multi-vehicle trips).
  - 873 rows remain duplicated even with `vehicle_label`. They differ only by `tm_pullout_id`, and are left as-is in the EDA. The modeling pipeline needs no de-duplication because none of them is eligible (854 duplicated keys in weeks 1-7, `modeling/outputs/dataset_checks.csv`).
- **Order:** `stop_sequence` within the partition.
- **Previous stop:** given directly by `previous_stop_id`. The previous *event* (and its departure time) is found with `LAG(...) OVER (PARTITION BY service_date, trip_id, vehicle_label ORDER BY stop_sequence)`.
- **Consecutive events:** in 99.9997% of eligible rows (8 weeks) the previous event has `stop_sequence - 1`.

### 3.3 Segment id and segment travel time

- `segment_id = route_id | direction_id | previous_stop_id | stop_id`.
  - Route is part of the key, so segments are nested in routes by construction.
  - Physically, 50% of rows lie on stop pairs that are served by several routes.
- **Target:**
  - LAMP: `travel_time_seconds = stop_arrival_seconds(k) - last observed stop_departure_seconds before k`.
  - This is a **single-segment** time only when the departure at stop *k-1* is observed. In that case it equals `stop_arrival_seconds(k) - prev_departure_sec`. This was verified on all 16,684,541 eligible rows.

### 3.4 Missing timestamps, skipped stops and incomplete trips

| Situation | Count (8 weeks, in-scope rows) | What happens in LAMP | Handling |
|---|---|---|---|
| No arrival at stop *k* from either source | 1,342,986 target NULL | `travel_time_seconds` is NULL | Not eligible; never imputed |
| Departure at stop *k-1* missing, but arrival at *k* present | 788,717 | Target spans back to the last observed departure (several segments) | **Not eligible** (`has_prev_departure` rule, added 2026-10-16) |
| First stop of a trip | 655,461 | No previous stop; target NULL | Not a segment |
| Whole trip without any arrival | 8,687 trip-vehicle-days | All targets NULL | Rows drop out; nothing is imputed |
| Rail-replacement shuttle routes | 157,824 | No targets | Out of scope |
| Target > 7,200 s | 5 (2 remain after the rules above) | Valid number | Removed by the validity cap |

**Skipped stops.** A stop the bus did not serve, or that LAMP did not record, is a missing *event*. The row is either absent or has NULL timestamps. In both cases the next observed row's target spans the gap, and the `has_prev_departure` rule removes it.

## 4. Worked example (route 1, service date 2026-09-30)

Columns:
- `seq` = `stop_sequence`
- `prev` / `stop` = `previous_stop_id` / `stop_id`
- `plan_dep` = `plan_stop_departure_sam`
- `arr` / `dep` = `stop_arrival_seconds` / `stop_departure_seconds`
- `tt` = `travel_time_seconds`

**Trip A (complete case)**

| seq | prev → stop | point_type | plan_dep | plan_tt | arr | dep | tt | prev_departure_sec |
|---|---|---|---|---|---|---|---|---|
| 1 | – → 64 | start | 32340 | – | 32176 | 32340 | – | – |
| 2 | 64 → 1 | – | 32400 | 60 | 32363 | 32370 | 23 | 32340 |
| 3 | 1 → 2 | mid (timepoint) | 32460 | 60 | 32411 | 32419 | 41 | 32370 |
| 4 | 2 → 6 | – | 32520 | 60 | 32439 | 32499 | 20 | 32419 |

The trip produces three segment observations, each with an observed departure at the previous stop:

| segment_id | Prediction time (departure at *k-1*) | Target |
|---|---|---|
| 1\|0\|64\|1 | 32,340 s (08:59:00) | 32363 − 32340 = **23 s** |
| 1\|0\|1\|2 | 32,370 s | 32411 − 32370 = **41 s** |
| 1\|0\|2\|6 | 32,419 s | 32439 − 32419 = **20 s** |

Notes:
- Row 1 is the trip start, so it is not a segment.
- The scheduled values (`plan_tt` = 60 s) are departure-to-departure times at 1-minute resolution, not the same quantity as the target.

**Trip B (missing event)**

| seq | prev → stop | arr | dep | tt | prev_departure_sec | Eligible? |
|---|---|---|---|---|---|---|
| 3 | 1 → 2 | 72163 | 72251 | 38 | 72125 | Yes (38 s) |
| 4 | 2 → 6 | NULL | NULL | NULL | 72251 | No (target missing) |
| 5 | 6 → 10003 | 72318 | 72344 | **67** | NULL | **No: multi-segment** |
| 6 | 10003 → 57 | 72374 | 72424 | 30 | 72344 | Yes (30 s) |

- Row 5 is labelled as segment 6 → 10003, but its target is 72318 − 72251 = 67 s. That is the time from leaving stop 2 to arriving at stop 10003, which covers two segments.
- Before 2026-10-16 such rows were treated as eligible. They are now excluded because `prev_departure_sec` is NULL.

## 5. Code responsible for each step

| Step | File | Function / object |
|---|---|---|
| Column selection and extraction (31 columns, one file per day) | `eda/download_or_load_sample.py` | `WINDOW_COLUMNS`, `download_window()` |
| Complete-day flag, derived calendar fields, previous-stop departure | `eda/build_eda_tables.py` | `build_base_tables()`: tables `raw_days`, `ev` |
| Eligibility filter and segment distance | `eda/build_eda_tables.py` | `build_base_tables()`: table `elig` (WHERE clause) |
| Segment medians (descriptive, all weeks) | `eda/build_eda_tables.py` | `build_base_tables()`: table `seg_median` |
| Filter funnel and data quality counts | `eda/build_eda_tables.py` | `coverage_and_quality()` |
| Lag signals (previous bus, upstream segment) | `eda/build_eda_tables.py` | `persistence()`: table `pers` |
| Out-of-time baselines | `eda/build_eda_tables.py` | `baseline_readiness()`, `baseline_rolling_origin()` |
