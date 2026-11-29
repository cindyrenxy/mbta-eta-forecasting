"""Download MBTA LAMP bus-event data.

Default: download the small LAMP_RECENT_Bus_Events sample (last ~7 days).
With --window: extract WINDOW_START..WINDOW_END from the multi-GB all-history export
using DuckDB HTTP range reads (the export has one row group per service_date, so only
the requested days are transferred). Writes one Parquet file per service date plus a
manifest for reproducibility.
"""

from __future__ import annotations

import argparse
import subprocess
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import duckdb
import pandas as pd


RECENT_URL = "https://performancedata.mbta.com/lamp/tableau/bus/LAMP_RECENT_Bus_Events.parquet"
ALL_URL = "https://performancedata.mbta.com/lamp/tableau/bus/LAMP_ALL_Bus_Events.parquet"
DATA_DIR = Path(__file__).resolve().parent / "data"
SAMPLE_PATH = DATA_DIR / "LAMP_RECENT_Bus_Events.parquet"

# 8 complete Mon-Sun weeks. Planned split for modeling: 6 train / 1 validation / 1 test weeks.
WINDOW_START = date(2026, 8, 17)
WINDOW_END = date(2026, 10, 11)
WINDOW_DIR = DATA_DIR / "bus_events"
MANIFEST_PATH = Path(__file__).resolve().parent / "outputs" / "expanded" / "download_manifest.csv"
WINDOW_COLUMNS = [
    "service_date", "route_id", "trip_id", "tm_pullout_id", "direction_id", "stop_id",
    "previous_stop_id", "stop_sequence", "stop_count", "vehicle_label", "timepoint_id",
    "point_type", "is_full_trip", "route_pattern_id", "route_pattern_typicality",
    "schedule_joined", "block_id", "latitude", "longitude", "plan_start_time", "start_time",
    "plan_stop_departure_sam", "plan_travel_time_seconds", "plan_route_direction_headway_seconds",
    "stop_arrival_seconds", "stop_departure_seconds", "travel_time_seconds",
    "stopped_duration_seconds", "route_direction_headway_seconds", "gtfs_arrival_dt",
    "tm_actual_arrival_dt",
]


def run_curl(args: list[str]) -> None:
    subprocess.run(["curl", *args], check=True)


def download(force: bool = False) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    print("Official MBTA LAMP bus-event exports:")
    print(f"  recent: {RECENT_URL}")
    print(f"  all:    {ALL_URL}")
    print()
    print("Checking remote headers...")
    run_curl(["-I", RECENT_URL])
    print()
    run_curl(["-I", ALL_URL])
    print()

    if SAMPLE_PATH.exists() and not force:
        print(f"Sample already exists: {SAMPLE_PATH}")
        print(f"Local file size: {SAMPLE_PATH.stat().st_size / 1024**2:,.1f} MiB")
        return

    print(f"Downloading recent sample to {SAMPLE_PATH} ...")
    run_curl(["-L", "--fail", "-C", "-", "-o", str(SAMPLE_PATH), RECENT_URL])
    print(f"Done. Local file size: {SAMPLE_PATH.stat().st_size / 1024**2:,.1f} MiB")


def last_modified(url: str) -> str:
    """Return the Last-Modified header via curl (avoids Python SSL certificate setup issues)."""
    headers = subprocess.run(["curl", "-sI", "--fail", url], check=True, capture_output=True, text=True).stdout
    for line in headers.splitlines():
        if line.lower().startswith("last-modified:"):
            return line.split(":", 1)[1].strip()
    return "unknown"


def download_window(force: bool = False) -> None:
    """Extract WINDOW_START..WINDOW_END from the all-history export, one file per service date.

    Skips dates already on disk unless force=True. Checks rows written against the
    remote row-group metadata and records the source Last-Modified header in a manifest.
    """
    WINDOW_DIR.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    source_modified = last_modified(ALL_URL)
    print(f"Source: {ALL_URL}\nLast-Modified: {source_modified}")

    con = duckdb.connect()
    con.execute("INSTALL httpfs; LOAD httpfs; SET enable_http_metadata_cache = true;")
    remote_rows = con.execute(
        f"""
        SELECT stats_min AS service_date, SUM(row_group_num_rows) AS remote_rows,
               COUNT(*) AS row_groups, BOOL_AND(stats_min = stats_max) AS single_date_row_groups
        FROM parquet_metadata('{ALL_URL}')
        WHERE path_in_schema = 'service_date'
        GROUP BY stats_min
        """
    ).fetchdf().set_index("service_date")
    print(f"Remote export covers {remote_rows.index.min()} to {remote_rows.index.max()}")

    columns = ", ".join(WINDOW_COLUMNS)
    records = []
    day = WINDOW_START
    while day <= WINDOW_END:
        key = day.isoformat()
        path = WINDOW_DIR / f"{key}.parquet"
        if key not in remote_rows.index:
            print(f"{key}: MISSING in remote export")
            records.append({"service_date": key, "status": "missing_in_source"})
            day += timedelta(days=1)
            continue
        if force or not path.exists():
            con.execute(
                f"""
                COPY (
                  SELECT {columns} FROM read_parquet('{ALL_URL}')
                  WHERE service_date = DATE '{key}'
                ) TO '{path}' (FORMAT parquet, COMPRESSION zstd)
                """
            )
        written = con.execute(f"SELECT COUNT(*) FROM read_parquet('{path}')").fetchone()[0]
        expected = int(remote_rows.loc[key, "remote_rows"])
        status = "ok" if written == expected else "row_count_mismatch"
        print(f"{key}: {written:,} rows ({status})")
        records.append({
            "service_date": key,
            "status": status,
            "rows_written": written,
            "rows_in_source_metadata": expected,
            "single_date_row_groups": bool(remote_rows.loc[key, "single_date_row_groups"]),
            "file_mib": round(path.stat().st_size / 1024**2, 2),
        })
        day += timedelta(days=1)

    manifest = pd.DataFrame(records)
    manifest["source_url"] = ALL_URL
    manifest["source_last_modified"] = source_modified
    manifest["source_last_modified_after"] = last_modified(ALL_URL)
    manifest["extracted_at_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    manifest.to_csv(MANIFEST_PATH, index=False)
    print(f"wrote {MANIFEST_PATH}")
    if (manifest["source_last_modified"] != manifest["source_last_modified_after"]).any():
        print("WARNING: source file changed during extraction; rerun with --force for consistency.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="redownload even if files exist")
    parser.add_argument("--window", action="store_true", help="extract WINDOW_START..WINDOW_END from the all-history export")
    args = parser.parse_args()
    if args.window:
        download_window(force=args.force)
    else:
        download(force=args.force)
