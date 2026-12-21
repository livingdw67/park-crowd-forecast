"""Ride wait-time snapshots from queue-times.com (Powered by Queue-Times.com, https://queue-times.com/).

A GitHub Actions job (ops/fetch_wait_times.py) saves each park's raw JSON every hour to a Unity Catalog
volume as park_<id>/<YYYY-MM-DD>/<HHMMSS>.json, named by the UTC fetch time. Once a day,
src/01_load_wait_times.py parses the files it hasn't loaded yet with these functions and merges the
readings into raw_wait_times.
"""
import re
from datetime import datetime, timedelta, timezone

_SNAPSHOT = re.compile(r"park_(\d+)/(\d{4}-\d\d-\d\d)/(\d{6})\.json$")


def snapshot_path(park_id, fetched_at):
    """Where a snapshot goes, relative to the volume's queue_times folder."""
    return f"park_{park_id}/{fetched_at:%Y-%m-%d}/{fetched_at:%H%M%S}.json"


def snapshot_key(path):
    """(park_id, fetched_at) from a snapshot's path. The fetch time comes from the file name, not from when
    the file was loaded: the crowd index drops readings more than an hour older than their fetch."""
    match = _SNAPSHOT.search(str(path).replace("\\", "/"))
    if not match:
        raise ValueError(f"not a wait-time snapshot: {path}")
    fetched_at = datetime.strptime(match[2] + match[3], "%Y-%m-%d%H%M%S").replace(tzinfo=timezone.utc)
    return int(match[1]), fetched_at


def days_to_scan(today, lookback_days):
    """The date folders to look in, newest first. Listing every folder ever written gets slower each day,
    so the load looks back a fixed number of days; a longer outage needs a run with a longer lookback."""
    return [(today - timedelta(days=d)).isoformat() for d in range(lookback_days + 1)]


def parse_snapshot(payload, park_id, park_name, fetched_at):
    """One row per ride. Rides sit under "lands" in most parks, but some parks list them in a flat
    top-level "rides" array."""
    groups = [(land["name"], land["rides"]) for land in payload.get("lands", [])]
    groups.append((None, payload.get("rides", [])))
    return [
        {
            "park_id": park_id,
            "park_name": park_name,
            "land_name": land_name,
            "ride_id": ride["id"],
            "ride_name": ride["name"],
            "is_open": ride["is_open"],
            "wait_time": ride["wait_time"],
            "last_updated": datetime.fromisoformat(ride["last_updated"].replace("Z", "+00:00")),
            "fetched_at": fetched_at,
        }
        for land_name, rides in groups
        for ride in rides
    ]


def first_readings(rows):
    """One row per ride and last_updated, from the earliest fetch that saw it.

    queue-times refreshes about every 5 minutes, but a closed ride keeps the same reading for hours, so the
    same reading turns up in many hourly files. The hourly job stored it once, at the first fetch, and a day's
    files loaded together have to match that: a MERGE that only inserts would add every copy.
    """
    first = {}
    for row in rows:
        key = (row["ride_id"], row["last_updated"])
        if key not in first or row["fetched_at"] < first[key]["fetched_at"]:
            first[key] = row
    return sorted(first.values(), key=lambda r: (r["fetched_at"], r["park_id"], r["ride_id"]))
