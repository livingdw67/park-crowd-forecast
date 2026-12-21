# Databricks notebook source
# MAGIC %md
# MAGIC # 01 Load: ride wait times into a bronze Delta table
# MAGIC
# MAGIC Every hour from 8am to 10pm Eastern, a GitHub Actions job saves each park's current wait times from the
# MAGIC queue-times.com API (Powered by [Queue-Times.com](https://queue-times.com/)) as raw JSON in the
# MAGIC `raw_files` volume (`ops/fetch_wait_times.py`). This first task of the daily-features job parses the files
# MAGIC it hasn't loaded yet and merges the readings into `raw_wait_times`.
# MAGIC
# MAGIC - A ride's reading is keyed by `last_updated`. A reading that hasn't changed between fetches is stored
# MAGIC   once, from the earliest fetch.
# MAGIC - `fetched_at` comes from the file name (the UTC fetch time), so the crowd index can still drop readings
# MAGIC   more than an hour older than their fetch.
# MAGIC - `raw_wait_time_files` records each file loaded, so a rerun loads only new files. If a run dies between
# MAGIC   the MERGE and that record, the next run merges the same readings again and adds nothing.
# MAGIC
# MAGIC Until December 2026 this notebook was an hourly Databricks job that fetched the data itself. Fifteen
# MAGIC serverless runs a day were about 70% of the Free Edition workspace's compute.

# COMMAND ----------

dbutils.widgets.text("catalog", "workspace")
dbutils.widgets.text("schema", "parks")
dbutils.widgets.text("lookback_days", "35")   # Free Edition can turn compute off for weeks; files older than this need a longer run
dbutils.widgets.text("table", "raw_wait_times")
dbutils.widgets.text("files_table", "raw_wait_time_files")
catalog = dbutils.widgets.get("catalog")
schema = dbutils.widgets.get("schema")
lookback_days = int(dbutils.widgets.get("lookback_days"))
table = f"{catalog}.{schema}.{dbutils.widgets.get('table')}"
files_table = f"{catalog}.{schema}.{dbutils.widgets.get('files_table')}"

spark.sql(f"CREATE SCHEMA IF NOT EXISTS {catalog}.{schema}")
spark.sql(f"CREATE VOLUME IF NOT EXISTS {catalog}.{schema}.raw_files")
volume_dir = f"/Volumes/{catalog}/{schema}/raw_files/queue_times"

spark.sql(f"""
    CREATE TABLE IF NOT EXISTS {table} (
        park_id INT, park_name STRING, land_name STRING, ride_id INT, ride_name STRING,
        is_open BOOLEAN, wait_time INT, last_updated TIMESTAMP, fetched_at TIMESTAMP
    )
""")
spark.sql(f"""
    CREATE TABLE IF NOT EXISTS {files_table} (
        path STRING, park_id INT, fetched_at TIMESTAMP, readings INT, loaded_at TIMESTAMP
    )
""")

# COMMAND ----------

import glob
import json
import os
from datetime import datetime, timezone

from parks_lib.wait_times import days_to_scan, snapshot_key

now = datetime.now(timezone.utc)
days = days_to_scan(now.date(), lookback_days)
listed = sorted(
    os.path.relpath(path, volume_dir)
    for day in days
    for path in glob.glob(f"{volume_dir}/park_*/{day}/*.json")
)
loaded = {
    row.path
    for row in spark.table(files_table).where(f"fetched_at >= DATE'{days[-1]}'").select("path").collect()
}
new_files = [path for path in listed if path not in loaded]
print(f"{len(listed):,} snapshot files in the last {lookback_days} days, {len(new_files):,} not loaded yet")

# COMMAND ----------

import urllib.request

from parks_lib.queue_times import USER_AGENT


def fetch_json(url):
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=30) as response:
        return json.loads(response.read())


# Park names aren't in the snapshots. If queue-times' park list is down, the names already stored will do.
try:
    park_names = {p["id"]: p["name"] for group in fetch_json("https://queue-times.com/parks.json") for p in group["parks"]}
except Exception as e:  # noqa: BLE001
    print(f"parks.json unavailable ({type(e).__name__}: {e}); using the names already in {table}")
    park_names = {r.park_id: r.park_name for r in spark.sql(
        f"SELECT park_id, max(park_name) AS park_name FROM {table} GROUP BY park_id").collect()}

# COMMAND ----------

from parks_lib.wait_times import first_readings, parse_snapshot

rows, files, unreadable = [], [], []
for path in new_files:
    park_id, fetched_at = snapshot_key(path)
    try:
        with open(f"{volume_dir}/{path}") as f:
            parsed = parse_snapshot(json.load(f), park_id, park_names.get(park_id), fetched_at)
    except (ValueError, KeyError, TypeError) as e:
        unreadable.append(f"{path}: {type(e).__name__}: {e}")
        continue
    rows += parsed
    files.append({"path": path, "park_id": park_id, "fetched_at": fetched_at, "readings": len(parsed), "loaded_at": now})

readings = first_readings(rows)
print(f"{len(rows):,} ride readings in {len(files):,} files, {len(readings):,} after dropping repeats")

# COMMAND ----------

if readings:
    spark.createDataFrame(readings, schema=spark.table(table).schema).createOrReplaceTempView("new_readings")
    merged = spark.sql(f"""
        MERGE INTO {table} t
        USING new_readings s
        ON t.ride_id = s.ride_id AND t.last_updated = s.last_updated
        WHEN NOT MATCHED THEN INSERT *
    """).first()
    print(f"New readings stored: {merged['num_inserted_rows']:,}")
if files:
    spark.createDataFrame(files, schema=spark.table(files_table).schema).write.mode("append").saveAsTable(files_table)
print(f"Total rows in {table}: {spark.table(table).count():,}")

# A bad file stays unrecorded, so every run retries it and fails, and the failure email asks for a person.
if unreadable:
    raise ValueError(f"{len(unreadable)} snapshot files couldn't be read:\n" + "\n".join(unreadable[:20]))
