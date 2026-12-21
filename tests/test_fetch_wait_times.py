import io
import json
import re
import sys
import urllib.error
from contextlib import nullcontext
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ops"))

import fetch_wait_times as fwt

SUMMER = datetime(2026, 7, 15, 14, 7, 0, tzinfo=timezone.utc)
WINTER = datetime(2026, 1, 15, 14, 7, 0, tzinfo=timezone.utc)


def cron_hours():
    """The UTC hours in the workflow's cron line, e.g. "7 0-3,12-23 * * *"."""
    workflow = (ROOT / ".github" / "workflows" / "fetch-wait-times.yml").read_text(encoding="utf-8")
    hours_field = re.search(r'cron: "\S+ (\S+) \* \* \*"', workflow).group(1)
    hours = set()
    for part in hours_field.split(","):
        start, _, end = part.partition("-")
        hours.update(range(int(start), int(end or start) + 1))
    return hours


@pytest.mark.parametrize("day", [WINTER, SUMMER], ids=["winter", "summer"])
def test_the_cron_and_the_window_fetch_8am_to_10pm_eastern_once_an_hour(day):
    midnight = day.replace(hour=0, minute=7)
    runs = [midnight + timedelta(hours=h) for h in sorted(cron_hours())]
    fetched = sorted(run.astimezone(fwt.EASTERN).hour for run in runs if fwt.in_window(run))
    assert fetched == list(range(8, 23))


def test_the_hour_outside_the_window_is_skipped():
    assert not fwt.in_window(WINTER.replace(hour=12))   # 7:07am EST
    assert not fwt.in_window(SUMMER.replace(hour=3))    # 11:07pm EDT
    assert fwt.in_window(SUMMER.replace(hour=2))        # 10:07pm EDT


def answer(body: bytes, sent: list | None = None):
    def opener(request, timeout):
        if sent is not None:
            sent.append(request)
        return nullcontext(io.BytesIO(body))
    return opener


def test_a_snapshot_is_fetched_with_the_project_user_agent():
    sent = []
    data = fwt.fetch_snapshot(65, answer(b'{"lands": [], "rides": []}', sent))
    assert json.loads(data) == {"lands": [], "rides": []}
    assert sent[0].full_url == "https://queue-times.com/parks/65/queue_times.json"
    assert sent[0].get_header("User-agent") == fwt.USER_AGENT


def test_a_response_without_rides_is_not_saved():
    with pytest.raises(ValueError, match="no lands or rides"):
        fwt.fetch_snapshot(65, answer(b'{"error": "rate limited"}'))


def test_upload_creates_the_date_folder_then_the_file():
    sent = []
    volume = fwt.Volume("dbc-example.cloud.databricks.com", "secret", answer(b"", sent))
    volume.upload(f"{fwt.VOLUME_DIR}/park_65/2026-07-15/140700.json", b"{}")
    folder, upload = sent
    base = "https://dbc-example.cloud.databricks.com/api/2.0/fs"
    assert (folder.method, folder.full_url) == ("PUT", f"{base}/directories{fwt.VOLUME_DIR}/park_65/2026-07-15")
    assert (upload.method, upload.full_url) == ("PUT", f"{base}/files{fwt.VOLUME_DIR}/park_65/2026-07-15/140700.json?overwrite=false")
    assert upload.data == b"{}" and upload.get_header("Content-type") == "application/octet-stream"
    assert upload.get_header("Authorization") == "Bearer secret"


def http_error(code, message=""):
    body = json.dumps({"message": message}).encode() if message else b""
    return urllib.error.HTTPError("https://h", code, "Error", {}, io.BytesIO(body))


def test_server_errors_are_retried_and_a_bad_token_is_not():
    waits, calls = [], []

    def flaky():
        calls.append(1)
        if len(calls) < 3:
            raise http_error(503)
        return "saved"

    assert fwt.with_retries(flaky, waits.append) == "saved" and waits == list(fwt.RETRY_WAITS_S)

    calls.clear()

    def refused():
        calls.append(1)
        raise http_error(403)

    with pytest.raises(urllib.error.HTTPError):
        fwt.with_retries(refused, waits.append)
    assert len(calls) == 1


def test_one_park_failing_doesnt_stop_the_others_and_an_unsent_snapshot_is_kept(tmp_path):
    uploaded = {}

    def fetch(park_id):
        if park_id == 334:
            raise urllib.error.URLError("timed out")
        return f'{{"lands": [], "park": {park_id}}}'.encode()

    def upload(path, data):
        if "park_67/" in path:
            raise http_error(403, "Invalid access token.")
        uploaded[path] = data

    problems = fwt.fetch_all(SUMMER, fetch, upload, tmp_path, sleep=lambda s: None)
    assert sorted(uploaded) == [f"{fwt.VOLUME_DIR}/park_64/2026-07-15/140700.json",
                                f"{fwt.VOLUME_DIR}/park_65/2026-07-15/140700.json"]
    assert problems[0].startswith("park 334: fetch failed: URLError")
    assert "park 67: upload failed" in problems[1] and "token may have expired" in problems[1]
    assert "(Invalid access token.)" in problems[1]
    kept = tmp_path / "park_67" / "2026-07-15" / "140700.json"
    assert kept.read_bytes() == b'{"lands": [], "park": 67}'


def test_main_needs_credentials(monkeypatch, capsys):
    monkeypatch.delenv("DATABRICKS_HOST", raising=False)
    monkeypatch.delenv("DATABRICKS_TOKEN", raising=False)
    assert fwt.main(["--force"]) == 1
    assert "must both be set" in capsys.readouterr().err
