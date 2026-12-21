"""Pipeline watchdog: checks the Databricks jobs and tables from outside Databricks.

A check that runs inside Databricks can't report a scheduler that has stopped, because it stops with it.
That happened in November 2026: no job ran for five days while every schedule still read UNPAUSED. So
this runs once a day on GitHub Actions (.github/workflows/watchdog.yml) and asks the Databricks REST API:

1. Jobs. Has each scheduled job succeeded recently? Has the scheduler itself started a run recently?
   The second question separates "the scheduler stopped" from "the runs are failing".
2. Tables. Freshness (the newest load stamp in each table) and volume (wait-time rows in the last
   24 hours against a normal day), because a job can succeed and still write nothing.
3. The forecast monitor's latest decision (retune_log). If an automatic retune didn't help and the problem
   came back, the monitor stops retuning and asks for a person; this check turns that into an issue.

With --wake, a daily job whose scheduler has stopped is also started once by hand. In December 2026 the
scheduler stopped again (Dec 1 to Dec 11) and the SQL warehouse refused to start ("serverless compute ...
disabled"), while the workspace's own settings still said enabled. Signing in and reading the API changed
nothing; one run started by hand brought the warehouse back within minutes. Free Edition seems to idle a
workspace nobody is using, and a person starting a run wakes it.

Any problem exits 1; the workflow then opens or comments on a GitHub issue. The issue is public, so the
report leaves out the workspace URL and development mode's "[dev user]" name prefix.

Needs DATABRICKS_HOST and DATABRICKS_TOKEN (DATABRICKS_WAREHOUSE_ID is optional). Standard library only:
    python ops/watchdog.py [--wake] [--report report.md]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone

CATALOG, SCHEMA = "workspace", "parks"

# Scheduled jobs and the most hours allowed since their last success, and since the scheduler last
# started one. Each limit is the schedule's gap plus a little slack, judged at the workflow's check time
# (about 10:30am Eastern): a daily job that missed this morning is 28+ hours old by then. The hourly wait
# times are fetched on GitHub Actions now (ops/fetch_wait_times.py), so no Databricks job runs hourly.
JOB_LIMITS_H = {
    "crowd-calendar-ingest": 26,                # daily 6:00 ET
    "daily-features": 26,                       # daily 6:30 ET
    "train-forecast": 7 * 24 + 2,               # Mondays 7:00 ET
    "comparison-calendar-ingest": 7 * 24 + 2,   # Mondays 5:00 ET
}

# The jobs --wake starts by hand when their scheduler has stopped: the cheap daily ones, in schedule order. They
# start together, so daily-features may read yesterday's crowd calendar; the scheduler catches up the next day.
# The weekly jobs (retrain, comparison parks) wait for their Monday run.
WAKE_JOBS = ("crowd-calendar-ingest", "daily-features")

# Tables, the column that stamps each load, and the most hours allowed since the newest load.
TABLE_LIMITS_H = {
    # Loaded by daily-features at 6:30 ET. Its newest fetch is the previous night's 10pm one, which is
    # 12-14 hours old at check time; a missed fetch day or load makes it 36+.
    "raw_wait_times": ("fetched_at", 16),
    "raw_crowd_calendar": ("scraped_at", 26),
    "raw_weather_daily": ("fetched_at", 26),
    "crowd_forecast": ("scored_at", 26),
    "forecast_replay": ("replayed_at", 7 * 24 + 2),   # weekly, after train-forecast
}
# The daily monitor (src/12_monitor.py) appends one decision a day to this table.
RETUNE_LOG, MONITOR_LIMIT_H = "retune_log", 26

# Wait-time rows fetched in the last 24 hours must reach this share of a normal day: the median of the
# previous 14 days that had any rows. Days with none are left out, so an outage doesn't lower the bar.
# With the load once a day, this morning's fetches aren't loaded yet at check time, so the last 24 hours
# hold about 11-12 of a day's 15 fetches: a share near 75% is normal.
MIN_VOLUME_SHARE = 0.5

RUNS_TO_READ = 25


@dataclass
class Check:
    name: str
    status: str   # "ok", or a short problem label
    detail: str

    @property
    def ok(self) -> bool:
        return self.status == "ok"


def short_name(name: str) -> str:
    """The job name without development mode's "[dev user] " prefix."""
    return re.sub(r"^\[[^\]]*\]\s*", "", name)


def hours_since(ms: int, now: datetime) -> float:
    return (now - datetime.fromtimestamp(ms / 1000, timezone.utc)).total_seconds() / 3600


def fmt_age(hours: float) -> str:
    return f"{hours:.0f}h" if hours < 48 else f"{hours / 24:.1f} days"


def check_job(name: str, limit_h: float, job: dict | None, runs: list[dict], now: datetime) -> Check:
    """One scheduled job, from its settings and its completed runs (newest first)."""
    label = f"job `{name}`"
    if job is None:
        return Check(label, "missing", "not deployed in the workspace")
    if job.get("settings", {}).get("schedule", {}).get("pause_status") == "PAUSED":
        return Check(label, "paused", "the schedule is paused")

    success = next((r for r in runs if r.get("state", {}).get("result_state") == "SUCCESS"), None)
    scheduled = next((r for r in runs if r.get("trigger") == "PERIODIC"), None)
    success_age = hours_since(success["start_time"], now) if success else None
    since_success = f"last success {fmt_age(success_age)} ago" if success else f"no success in the last {len(runs)} runs"

    if scheduled is None or hours_since(scheduled["start_time"], now) > limit_h:
        when = f"in {fmt_age(hours_since(scheduled['start_time'], now))}" if scheduled else "in its recent runs"
        return Check(label, "not firing", f"the scheduler hasn't started a run {when} (limit {limit_h}h); {since_success}")
    if success is None or success_age > limit_h:
        latest = runs[0].get("state", {})
        message = (latest.get("state_message") or "").strip()[:150]
        return Check(label, "failing", f"{since_success} (limit {limit_h}h); latest run "
                                       f"{latest.get('result_state', 'unknown')}" + (f": {message}" if message else ""))
    return Check(label, "ok", since_success)


def check_freshness(rows: list[list]) -> list[Check]:
    """Rows of [table, latest load stamp, hours since it] from freshness_sql."""
    checks = []
    for table, latest, age_h in rows:
        label, limit_h = f"table `{table}`", TABLE_LIMITS_H[table][1]
        if latest is None:
            checks.append(Check(label, "empty", "no rows"))
        elif float(age_h) > limit_h:
            checks.append(Check(label, "stale", f"newest load {fmt_age(float(age_h))} ago (limit {limit_h}h)"))
        else:
            checks.append(Check(label, "ok", f"newest load {fmt_age(float(age_h))} ago"))
    return checks


def check_volume(last_24h, normal_day) -> Check:
    """Wait-time rows in the last 24 hours against the median of the previous 14 days."""
    label = "volume `raw_wait_times`"
    if normal_day is None or float(normal_day) == 0:
        return Check(label, "no history", "no rows in the previous 14 days to compare with")
    share = int(last_24h or 0) / float(normal_day)
    detail = f"{int(last_24h or 0):,} rows in the last 24h, {share:.0%} of a normal day ({float(normal_day):,.0f})"
    return Check(label, "ok" if share >= MIN_VOLUME_SHARE else "low", detail)


def check_retune(rows) -> Check:
    """The monitor's latest decision: [action, reason, hours since]. It asks for a person when an automatic
    retune didn't help and the problem came back."""
    label = "monitor `retune_log`"
    if not rows:
        return Check(label, "empty", "the monitor hasn't logged a decision yet")
    action, reason, age_h = rows[0]
    if float(age_h) > MONITOR_LIMIT_H:
        return Check(label, "stale", f"last decision {fmt_age(float(age_h))} ago (limit {MONITOR_LIMIT_H}h)")
    if action == "needs a person":
        return Check(label, "needs a person", reason)
    return Check(label, "ok", f"{action} ({fmt_age(float(age_h))} ago)" + (f": {reason}" if action != "none" else ""))


def freshness_sql(table: str, catalog: str = CATALOG, schema: str = SCHEMA) -> str:
    column = TABLE_LIMITS_H[table][0]
    return (f"SELECT '{table}' AS tbl, CAST(max({column}) AS STRING) AS latest, "
            f"timestampdiff(MINUTE, max({column}), current_timestamp()) / 60.0 AS age_h "
            f"FROM {catalog}.{schema}.{table}")


def retune_sql(catalog: str = CATALOG, schema: str = SCHEMA) -> str:
    return (f"SELECT action, reason, timestampdiff(MINUTE, checked_at, current_timestamp()) / 60.0 AS age_h "
            f"FROM {catalog}.{schema}.{RETUNE_LOG} ORDER BY checked_at DESC LIMIT 1")


def volume_sql(catalog: str = CATALOG, schema: str = SCHEMA) -> str:
    return (
        "WITH days AS ("
        " SELECT floor(timestampdiff(MINUTE, fetched_at, current_timestamp()) / 1440) AS days_ago, count(*) AS n"
        f" FROM {catalog}.{schema}.raw_wait_times"
        " WHERE fetched_at >= current_timestamp() - INTERVAL 15 DAYS GROUP BY 1) "
        "SELECT coalesce(sum(n) FILTER (WHERE days_ago = 0), 0) AS last_24h,"
        " percentile(n, 0.5) FILTER (WHERE days_ago BETWEEN 1 AND 14) AS normal_day FROM days")


class Databricks:
    """The few REST calls the watchdog needs. `opener` is urllib's urlopen, swappable in tests."""

    def __init__(self, host: str, token: str, opener=urllib.request.urlopen, sleep=time.sleep):
        self.host = (host if host.startswith("http") else f"https://{host}").rstrip("/")
        self.token, self.opener, self.sleep = token, opener, sleep

    def call(self, method: str, path: str, params: dict | None = None, body: dict | None = None) -> dict:
        url = self.host + path + (f"?{urllib.parse.urlencode(params)}" if params else "")
        request = urllib.request.Request(url, method=method, data=json.dumps(body).encode() if body else None,
                                         headers={"Authorization": f"Bearer {self.token}",
                                                  "Content-Type": "application/json"})
        with self.opener(request, timeout=60) as response:
            return json.load(response)

    def jobs(self) -> list[dict]:
        jobs, params = [], {"limit": 100}
        while True:
            page = self.call("GET", "/api/2.2/jobs/list", params)
            jobs += page.get("jobs", [])
            if not page.get("next_page_token"):
                return jobs
            params = {"limit": 100, "page_token": page["next_page_token"]}

    def runs(self, job_id: int) -> list[dict]:
        page = self.call("GET", "/api/2.2/jobs/runs/list",
                         {"job_id": job_id, "completed_only": "true", "limit": RUNS_TO_READ})
        return page.get("runs", [])

    def run_now(self, job_id: int) -> int:
        return self.call("POST", "/api/2.2/jobs/run-now", body={"job_id": job_id})["run_id"]

    def warehouse_id(self) -> str:
        if os.environ.get("DATABRICKS_WAREHOUSE_ID"):
            return os.environ["DATABRICKS_WAREHOUSE_ID"]
        warehouses = self.call("GET", "/api/2.0/sql/warehouses").get("warehouses", [])
        if not warehouses:
            raise RuntimeError("no SQL warehouse in the workspace")
        return warehouses[0]["id"]

    def sql(self, statement: str, warehouse_id: str, poll_s: float = 5, max_polls: int = 36) -> list[list]:
        """Run one statement on the warehouse (it may need to start) and return its rows."""
        result = self.call("POST", "/api/2.0/sql/statements", body={
            "warehouse_id": warehouse_id, "statement": statement, "wait_timeout": "50s",
            "format": "JSON_ARRAY", "disposition": "INLINE", "on_wait_timeout": "CONTINUE"})
        for _ in range(max_polls):
            state = result.get("status", {}).get("state")
            if state == "SUCCEEDED":
                return result.get("result", {}).get("data_array", [])
            if state not in ("PENDING", "RUNNING"):
                error = result.get("status", {}).get("error", {}).get("message", "")
                raise RuntimeError(f"statement {state}: {error[:200]}")
            self.sleep(poll_s)
            result = self.call("GET", f"/api/2.0/sql/statements/{result['statement_id']}")
        raise RuntimeError("statement still running after the polling limit")


def job_checks(db: Databricks, now: datetime, wake: bool = False) -> list[Check]:
    by_name = {}
    for job in db.jobs():
        by_name.setdefault(short_name(job.get("settings", {}).get("name", "")), job)
    checks = []
    for name, limit in JOB_LIMITS_H.items():
        job = by_name.get(name)
        check = check_job(name, limit, job, db.runs(job["job_id"]) if job else [], now)
        # The check stays a problem after a wake: only the next scheduled run shows the scheduler is back.
        if wake and check.status == "not firing" and name in WAKE_JOBS:
            check.detail += "; " + start_by_hand(db, job["job_id"])
        checks.append(check)
    return checks


def start_by_hand(db: Databricks, job_id: int) -> str:
    try:
        return f"started run {db.run_now(job_id)} by hand to wake the workspace"
    except urllib.error.HTTPError as e:
        return f"couldn't start a run by hand: {http_error_detail(e)}"
    except Exception as e:  # noqa: BLE001, the check itself still gets reported
        return f"couldn't start a run by hand: {type(e).__name__}: {e}"[:300]


def table_checks(db: Databricks) -> list[Check]:
    """One statement per table, so a missing or broken table is reported on its own line."""
    warehouse = db.warehouse_id()
    checks = []
    for table in TABLE_LIMITS_H:
        checks += safely(f"table {table}", lambda t=table: check_freshness(db.sql(freshness_sql(t), warehouse)))
    checks += safely("volume", lambda: [check_volume(*(db.sql(volume_sql(), warehouse) or [[0, None]])[0])])
    checks += safely("monitor", lambda: [check_retune(db.sql(retune_sql(), warehouse))])
    return checks


def http_error_detail(e: urllib.error.HTTPError) -> str:
    """The status plus Databricks' own message from the error body. In December 2026 the report said only
    "HTTP 400 Bad Request" for ten days; the body said serverless compute had been switched off."""
    try:
        body = e.read().decode("utf-8", "replace")
    except Exception:  # noqa: BLE001, no body is fine
        body = ""
    try:
        message = json.loads(body).get("message", "")
    except (ValueError, AttributeError):
        message = body
    detail = f"HTTP {e.code} {e.reason}"
    if e.code in (401, 403):
        detail += ": the token may have expired or been revoked"
    message = " ".join(str(message).split())
    return detail + (f" ({message[:200]})" if message else "")


def safely(area: str, run) -> list[Check]:
    """A check that can't run is itself a problem (an expired token, say), not a crash."""
    try:
        return run()
    except urllib.error.HTTPError as e:
        return [Check(f"watchdog ({area})", "error", http_error_detail(e))]
    except Exception as e:  # noqa: BLE001, report anything rather than die without a report
        return [Check(f"watchdog ({area})", "error", f"{type(e).__name__}: {e}"[:300])]


def run_checks(db: Databricks, now: datetime, wake: bool = False) -> list[Check]:
    return safely("jobs", lambda: job_checks(db, now, wake)) + safely("tables", lambda: table_checks(db))


def render(checks: list[Check], now: datetime, host: str = "") -> str:
    problems = [c for c in checks if not c.ok]
    headline = (f"**{len(problems)} problem{'s' if len(problems) != 1 else ''}** found." if problems
                else "All checks passed.")
    lines = [f"## Pipeline watchdog, {now:%Y-%m-%d %H:%M} UTC", "", headline, "",
             "| Check | Status | Detail |", "|---|---|---|"]
    lines += [f"| {c.name} | {'ok' if c.ok else f'**{c.status}**'} | {c.detail.replace('|', '/')} |"
              for c in sorted(checks, key=lambda c: c.ok)]
    report = "\n".join(lines) + "\n"
    bare_host = re.sub(r"^https?://", "", host).rstrip("/")
    return report.replace(bare_host, "<workspace>") if bare_host else report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--report", help="also write the markdown report to this file")
    parser.add_argument("--wake", action="store_true",
                        help=f"start each stopped daily job once by hand ({', '.join(WAKE_JOBS)})")
    args = parser.parse_args(argv)

    now = datetime.now(timezone.utc)
    host, token = os.environ.get("DATABRICKS_HOST", ""), os.environ.get("DATABRICKS_TOKEN", "")
    if host and token:
        checks = run_checks(Databricks(host, token), now, wake=args.wake)
    else:
        checks = [Check("watchdog", "error", "DATABRICKS_HOST and DATABRICKS_TOKEN must both be set")]

    report = render(checks, now, host)
    print(report)
    for path, mode in [(args.report, "w"), (os.environ.get("GITHUB_STEP_SUMMARY"), "a")]:
        if path:
            with open(path, mode, encoding="utf-8") as out:
                out.write(report)
    return 0 if all(c.ok for c in checks) else 1


if __name__ == "__main__":
    sys.exit(main())
