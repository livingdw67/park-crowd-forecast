"""Hourly ride wait times, fetched on GitHub Actions and saved to the Databricks volume.

Until December 2026 a Databricks job (wait-time-ingest) did this every hour from 8am to 10pm Eastern. Each run
started serverless compute for about a minute of work. Over the 45 days to December 21 that job used 154 of the
workspace's 347 DBUs, about 70% of a normal day once a one-off Genie spike is set aside (system.billing.usage).
Free Edition turns compute off for the rest of the day, or longer, when a workspace goes over its quota, and
with it the app's Databricks page.

Fetching JSON needs no Spark. So this script fetches each park's snapshot from queue-times.com and uploads it
unchanged, through the Files API, to the volume folder the job used:
/Volumes/workspace/parks/raw_files/queue_times/park_<id>/<UTC date>/<UTC HHMMSS>.json. Uploading a file
starts no cluster or warehouse. The daily-features job loads the new files into raw_wait_times once a day
(databricks/src/01_load_wait_times.py).

The workflow (.github/workflows/fetch-wait-times.yml) runs hourly on UTC hours that cover 8am-10pm Eastern in
both winter and summer time; this script skips the hour that falls outside the window. Problems exit 1 and,
on Actions, show as warnings without failing the run. A snapshot that fails to upload is saved under --out in the same folder layout and kept as a workflow artifact, so it can be copied
up later:  databricks fs cp -r <artifact folder> dbfs:/Volumes/workspace/parks/raw_files/queue_times

Needs DATABRICKS_HOST and DATABRICKS_TOKEN. Standard library only:
    python ops/fetch_wait_times.py [--force] [--out unsent]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "databricks" / "src"))

from parks_lib.wait_times import snapshot_path  # noqa: E402

PARK_IDS = (65, 64, 334, 67)   # the bundle's park_ids: Universal Studios, Islands of Adventure, Epic Universe, Volcano Bay
VOLUME_DIR = "/Volumes/workspace/parks/raw_files/queue_times"
SOURCE = "https://queue-times.com/parks/{park_id}/queue_times.json"
USER_AGENT = "park-crowd-forecast (portfolio project)"

EASTERN = ZoneInfo("America/New_York")
FIRST_HOUR, LAST_HOUR = 8, 22   # Eastern, inclusive: the old job's 8am-10pm, which covers Orlando park hours

RETRY_WAITS_S = (5, 20)   # two retries; queue-times and Databricks both have the odd slow minute


def in_window(now: datetime) -> bool:
    """Whether a moment falls in the Eastern hours the parks are fetched."""
    return FIRST_HOUR <= now.astimezone(EASTERN).hour <= LAST_HOUR


def fetch_snapshot(park_id: int, opener=urllib.request.urlopen) -> bytes:
    """A park's current wait times, re-serialized the way the Databricks job wrote them (json.dump defaults)."""
    request = urllib.request.Request(SOURCE.format(park_id=park_id), headers={"User-Agent": USER_AGENT})
    with opener(request, timeout=30) as response:
        payload = json.load(response)
    # A rate-limit or maintenance page can come back as JSON without rides; don't save it as a reading.
    if not isinstance(payload, dict) or not ("lands" in payload or "rides" in payload):
        raise ValueError(f"park {park_id}: the response has no lands or rides")
    return json.dumps(payload).encode()


class Volume:
    """Uploads to a Unity Catalog volume through the Files API. `opener` is urllib's urlopen, swappable in tests."""

    def __init__(self, host: str, token: str, opener=urllib.request.urlopen):
        self.host = (host if host.startswith("http") else f"https://{host}").rstrip("/")
        self.token, self.opener = token, opener

    def _put(self, path: str, data: bytes | None = None) -> None:
        headers = {"Authorization": f"Bearer {self.token}"}
        if data is not None:
            headers["Content-Type"] = "application/octet-stream"
        request = urllib.request.Request(self.host + path, data=data, method="PUT", headers=headers)
        with self.opener(request, timeout=60) as response:
            response.read()

    def upload(self, path: str, data: bytes) -> None:
        """Create the date folder (a no-op when it exists), then the file. overwrite=false, so a rerun can't
        replace a snapshot already saved."""
        folder = str(PurePosixPath(path).parent)
        self._put("/api/2.0/fs/directories" + urllib.parse.quote(folder))
        self._put("/api/2.0/fs/files" + urllib.parse.quote(path) + "?overwrite=false", data)


def with_retries(step, sleep=time.sleep):
    """Run a step, retrying network errors and server-side failures. A 4xx other than 429 is not retried:
    a bad token or a missing volume won't fix itself in 20 seconds."""
    for wait in (*RETRY_WAITS_S, None):
        try:
            return step()
        except urllib.error.HTTPError as e:
            if wait is None or (400 <= e.code < 500 and e.code != 429):
                raise
        except (urllib.error.URLError, TimeoutError, ConnectionError, ValueError):
            if wait is None:
                raise
        sleep(wait)


def describe(error: Exception) -> str:
    """One line for the log. For an HTTP error, the status plus the message in its body, as the watchdog does."""
    if not isinstance(error, urllib.error.HTTPError):
        return f"{type(error).__name__}: {error}"[:300]
    try:
        body = error.read().decode("utf-8", "replace")
        message = json.loads(body).get("message", "")
    except Exception:  # noqa: BLE001, no body or not JSON
        message = ""
    hint = ": the token may have expired or been revoked" if error.code in (401, 403) else ""
    return f"HTTP {error.code} {error.reason}{hint}" + (f" ({' '.join(str(message).split())[:200]})" if message else "")


def fetch_all(now: datetime, fetch, upload, out_dir: Path, park_ids=PARK_IDS, sleep=time.sleep) -> list[str]:
    """Fetch and upload every park. Returns one line per problem; an empty list means all were saved."""
    problems = []
    for park_id in park_ids:
        relative = snapshot_path(park_id, now)
        try:
            data = with_retries(lambda: fetch(park_id), sleep)
        except Exception as e:  # noqa: BLE001, the other parks still get fetched
            problems.append(f"park {park_id}: fetch failed: {describe(e)}")
            continue
        try:
            with_retries(lambda: upload(f"{VOLUME_DIR}/{relative}", data), sleep)
            print(f"saved {relative} ({len(data):,} bytes)")
        except Exception as e:  # noqa: BLE001
            kept = out_dir / relative
            kept.parent.mkdir(parents=True, exist_ok=True)
            kept.write_bytes(data)
            problems.append(f"park {park_id}: upload failed, kept as {kept.as_posix()}: {describe(e)}")
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--force", action="store_true", help="fetch even outside 8am-10pm Eastern")
    parser.add_argument("--out", default="unsent", help="where snapshots that fail to upload are kept")
    args = parser.parse_args(argv)

    now = datetime.now(timezone.utc).replace(microsecond=0)
    if not args.force and not in_window(now):
        print(f"{now.astimezone(EASTERN):%H:%M} Eastern is outside {FIRST_HOUR}:00-{LAST_HOUR}:59; nothing to fetch.")
        return 0
    host, token = os.environ.get("DATABRICKS_HOST", ""), os.environ.get("DATABRICKS_TOKEN", "")
    if not (host and token):
        print("::warning::" if os.environ.get("GITHUB_ACTIONS") == "true" else "", end="", file=sys.stderr)
        print("DATABRICKS_HOST and DATABRICKS_TOKEN must both be set.", file=sys.stderr)
        return 1

    problems = fetch_all(now, fetch_snapshot, Volume(host, token).upload, Path(args.out))
    # On Actions, a warning annotation shows on the run's page; the workflow doesn't fail the run (see its header).
    prefix = "::warning::" if os.environ.get("GITHUB_ACTIONS") == "true" else ""
    for line in problems:
        print(prefix + line, file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
