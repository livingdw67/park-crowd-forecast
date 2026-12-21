import sys
from datetime import date, datetime, timezone
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "databricks" / "src"))

from parks_lib.wait_times import days_to_scan, first_readings, parse_snapshot, snapshot_key, snapshot_path

FETCHED = datetime(2026, 7, 15, 14, 7, 3, tzinfo=timezone.utc)

# Trimmed queue-times snapshot: rides under lands, plus one in the flat top-level list some parks use.
PAYLOAD = {
    "lands": [
        {"id": 1, "name": "Minion Land", "rides": [
            {"id": 101, "name": "Despicable Me Minion Mayhem", "is_open": True, "wait_time": 45,
             "last_updated": "2026-07-15T14:03:11.000Z"},
            {"id": 102, "name": "Illumination's Villain-Con Minion Blast", "is_open": False, "wait_time": 0,
             "last_updated": "2026-07-15T09:58:40.000Z"},
        ]},
    ],
    "rides": [
        {"id": 201, "name": "Hogwarts Express", "is_open": True, "wait_time": 20,
         "last_updated": "2026-07-15T14:04:00.000Z"},
    ],
}


def test_a_snapshot_path_gives_back_its_park_and_fetch_time():
    path = snapshot_path(65, FETCHED)
    assert path == "park_65/2026-07-15/140703.json"
    assert snapshot_key(path) == (65, FETCHED)
    assert snapshot_key(f"/Volumes/workspace/parks/raw_files/queue_times/{path}") == (65, FETCHED)
    assert snapshot_key("queue_times\\park_334\\2026-07-15\\220700.json")[0] == 334


def test_a_file_that_isnt_a_snapshot_is_refused():
    with pytest.raises(ValueError, match="not a wait-time snapshot"):
        snapshot_key("park_65/2026-07-15/notes.txt")


def test_days_to_scan_runs_back_from_today():
    assert days_to_scan(date(2026, 3, 1), 2) == ["2026-03-01", "2026-02-28", "2026-02-27"]


def test_rides_under_lands_and_in_the_flat_list_are_both_parsed():
    rows = parse_snapshot(PAYLOAD, 65, "Universal Studios", FETCHED)
    assert [(r["ride_id"], r["land_name"]) for r in rows] == [(101, "Minion Land"), (102, "Minion Land"), (201, None)]
    first = rows[0]
    assert first["park_name"] == "Universal Studios" and first["wait_time"] == 45 and first["is_open"]
    assert first["last_updated"] == datetime(2026, 7, 15, 14, 3, 11, tzinfo=timezone.utc)
    assert {r["fetched_at"] for r in rows} == {FETCHED}


def test_a_reading_seen_in_several_files_is_kept_once_from_the_earliest_fetch():
    later = FETCHED.replace(hour=15)
    rows = parse_snapshot(PAYLOAD, 65, "Universal Studios", later) + parse_snapshot(PAYLOAD, 65, "Universal Studios", FETCHED)
    # A new reading for one ride an hour later is a separate row.
    moved = dict(rows[0], wait_time=60, last_updated=later, fetched_at=later)
    kept = first_readings(rows + [moved])
    assert len(kept) == 4
    assert {r["fetched_at"] for r in kept if r["last_updated"] != later} == {FETCHED}
    assert kept[-1]["wait_time"] == 60
