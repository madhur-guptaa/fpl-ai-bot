"""Unattended FPL data collector.

Saves raw FPL API responses (gzipped JSON) three times per gameweek so the decision-time
state can be replayed later with whatever pipeline code exists then:

  pre      ~3 h before the deadline: prices, status/news, fixtures, every player's history,
           and each tracked manager's history, transfers and latest picks. Cannot be
           recovered after the deadline, so a miss is recorded as a gap.
  post     >= 1 h after the deadline: each tracked manager's picks and transfers for the
           gameweek (the human baseline). Recoverable later, so it catches up.
  results  once the gameweek is finished and data_checked: live points and fixtures.

The process wakes every CHECK_MINUTES, works out what is due and runs it. Every finished
capture writes a done marker, and files already on disk are skipped, so a crash or reboot
resumes where it stopped instead of starting over. Data is stored per season
(DATA_DIR/2026-27/gwNN/...), so a new season starts a fresh tree. Standard library only.
"""
import argparse
import datetime as dt
import gzip
import json
import logging
import math
import os
import random
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

API = "https://fantasy.premierleague.com/api"
USER_AGENT = "Mozilla/5.0 (compatible; fpl-data-collector)"
OVERALL_LEAGUE = 314
PAGE_SIZE = 50

DATA_DIR = Path(os.environ.get("DATA_DIR", "/data"))
CHECK_MINUTES = float(os.environ.get("CHECK_MINUTES", "15"))
PRE_HOURS = float(os.environ.get("PRE_HOURS", "3"))
POST_HOURS = float(os.environ.get("POST_HOURS", "1"))
REQUESTS_PER_SECOND = float(os.environ.get("REQUESTS_PER_SECOND", "5"))
TOP_MANAGERS = int(os.environ.get("TOP_MANAGERS", "100"))
SAMPLED_MANAGERS = int(os.environ.get("SAMPLED_MANAGERS", "100"))
# Extra manager IDs to track (e.g. your own), comma-separated. Keep them in .env, not in git.
EXTRA_MANAGERS = [int(x) for x in os.environ.get("EXTRA_MANAGERS", "").replace(" ", "").split(",") if x]
# A capture with failed requests is retried every pass, up to this many times (96 = one day).
MAX_ATTEMPTS = int(os.environ.get("MAX_ATTEMPTS", "96"))
# A capture stops early (and resumes next pass) after this many failed requests in a row.
MAX_CONSECUTIVE_FAILURES = int(os.environ.get("MAX_CONSECUTIVE_FAILURES", "5"))
# Manager selection must finish this long before a due pre capture's deadline, or it is skipped.
SELECTION_MARGIN_MINUTES = float(os.environ.get("SELECTION_MARGIN_MINUTES", "30"))

log = logging.getLogger("collector")


# --------------------------------------------------------------------------- HTTP

class NotFound(Exception):
    pass


class DeadlinePassed(Exception):
    pass


def check_deadline(stop_at):
    if stop_at and utcnow() >= stop_at:
        raise DeadlinePassed()


class Client:
    def __init__(self, rate=REQUESTS_PER_SECOND, retries=6):
        self.min_interval = 1.0 / rate
        self.retries = retries
        self._last = 0.0
        self.requests = 0

    def _throttle(self):
        wait = self._last + self.min_interval - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        self._last = time.monotonic()

    def get_bytes(self, path, stop_at=None):
        """GET API + path. Retries 429/5xx/network errors with backoff; 404 raises NotFound.

        With stop_at, raises DeadlinePassed rather than start an attempt, or return a body,
        after that time, so retries cannot carry a pre-deadline fetch past the deadline.
        """
        url = f"{API}/{path}"
        for attempt in range(self.retries + 1):
            check_deadline(stop_at)
            self._throttle()
            self.requests += 1
            try:
                req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
                with urllib.request.urlopen(req, timeout=30) as resp:
                    body = resp.read()
                # while "the game is being updated" FPL may serve HTML, or a 200 with a JSON string
                if not isinstance(json.loads(body), (dict, list)):
                    raise ValueError("unexpected response body")
                check_deadline(stop_at)
                return body
            except urllib.error.HTTPError as e:
                if e.code == 404:
                    raise NotFound(path) from None
                if e.code not in (429, 500, 502, 503, 504) or attempt == self.retries:
                    raise
                reason = f"HTTP {e.code}"
            except (urllib.error.URLError, TimeoutError, ConnectionError, ValueError) as e:
                if attempt == self.retries:
                    raise
                reason = type(e).__name__
            backoff = min(300, 5 * 2 ** attempt) + random.uniform(0, 2)
            log.warning("%s on %s, retry %d in %.0fs", reason, path, attempt + 1, backoff)
            time.sleep(backoff)

    def get_json(self, path, stop_at=None):
        return json.loads(self.get_bytes(path, stop_at=stop_at))


# --------------------------------------------------------------------------- storage

def utcnow():
    return dt.datetime.now(dt.timezone.utc)


def parse_time(s):
    return dt.datetime.fromisoformat(s.replace("Z", "+00:00"))


def write_atomic(path: Path, data: bytes):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def season_of(events):
    """'2026-27' for a season whose first deadline is in 2026. Data is stored per season."""
    year = parse_time(events[0]["deadline_time"]).year
    return f"{year}-{(year + 1) % 100:02d}"


def save(client, capture_dir: Path, path: str, name: str, errors: list, stop_at=None):
    """Fetch path into capture_dir/name.json.gz unless it is already there (resume).

    Returns "ok", "skipped", "404" or "failed". With stop_at, raises DeadlinePassed instead of
    keeping anything fetched after that time, so a pre capture never holds post-deadline data.
    """
    target = capture_dir / f"{name}.json.gz"
    if target.exists():
        return "skipped"
    check_deadline(stop_at)
    try:
        write_atomic(target, gzip.compress(client.get_bytes(path, stop_at=stop_at)))
        return "ok"
    except DeadlinePassed:
        raise
    except NotFound:
        errors.append({"path": path, "error": "404"})
        return "404"
    except Exception as e:  # keep going; one bad endpoint should not lose the capture
        log.error("failed %s: %s", path, e)
        errors.append({"path": path, "error": str(e)})
        return "failed"


class Season:
    """Paths and markers for one season's data: DATA_DIR/<season>/gwNN/<capture>/..."""

    def __init__(self, name):
        self.name = name
        self.root = DATA_DIR / name

    def gw_dir(self, gw):
        return self.root / f"gw{gw:02d}"

    def marker(self, gw, kind, suffix="done"):
        return self.gw_dir(gw) / f"{kind}.{suffix}"

    def is_done(self, gw, kind):
        return self.marker(gw, kind).exists() or self.marker(gw, kind, "gap").exists()

    def record_gap(self, gw, kind, reason):
        partial = (self.gw_dir(gw) / kind).exists()  # whatever was fetched in time is kept
        log.warning("gap: %s gw%d %s (partial data kept: %s)", kind, gw, reason, partial)
        write_atomic(self.marker(gw, kind, "gap"), json.dumps(
            {"recorded": utcnow().isoformat(), "reason": reason, "partial_data": partial}).encode())

    def start_gw(self, events):
        """First gameweek collected this season: the current one when the season was first seen."""
        path = self.root / "start_gw"
        if not path.exists():
            write_atomic(path, str(default_start_gw(events)).encode())
        return int(path.read_text())


# --------------------------------------------------------------------------- managers

def sample_pages(total_players, n, skip_top, seed=17):
    """n distinct standings pages below the top block: half log-spaced (covers every rank band,
    from 10k to 10M), half uniform over ranks (representative of a typical manager)."""
    last_page = max(1, math.ceil(total_players / PAGE_SIZE))
    first_page = skip_top // PAGE_SIZE + 1
    if n <= 0 or last_page - first_page < n:
        return []
    rng = random.Random(seed)
    n_log = n // 2
    lo, hi = math.log(first_page), math.log(last_page)
    pages = set()
    for i in range(n_log):
        frac = (i + rng.random()) / n_log
        pages.add(min(last_page, max(first_page, int(math.exp(lo + frac * (hi - lo))))))
    while len(pages) < n:
        pages.add(rng.randint(first_page, last_page))
    return sorted(pages)


def load_or_build_managers(client, season, stop_at=None):
    """The season's tracked managers, chosen once and frozen so weeks are comparable.

    Returns (ids, ready). Before the first gameweek's standings exist there are no ranks:
    then only EXTRA_MANAGERS are returned, with ready=False, and selection is tried again on
    later passes. With stop_at, raises DeadlinePassed rather than run past that time.
    """
    path = season.root / "managers.json"
    if path.exists():
        managers = json.loads(path.read_text())["managers"]
    else:
        boot = client.get_json("bootstrap-static/", stop_at=stop_at)
        rng = random.Random(17)
        top, sampled = [], []
        for page in range(1, math.ceil(TOP_MANAGERS / PAGE_SIZE) + 1):
            rows = client.get_json(f"leagues-classic/{OVERALL_LEAGUE}/standings/?page_standings={page}",
                                   stop_at=stop_at)
            top += [{"entry": r["entry"], "rank_at_selection": r["rank"], "group": "top"}
                    for r in rows["standings"]["results"]]
        top = top[:TOP_MANAGERS]
        if len(top) < TOP_MANAGERS:
            log.info("standings not available yet; tracking only EXTRA_MANAGERS for now")
            return list(EXTRA_MANAGERS), False
        for page in sample_pages(boot["total_players"], SAMPLED_MANAGERS, TOP_MANAGERS):
            rows = client.get_json(f"leagues-classic/{OVERALL_LEAGUE}/standings/?page_standings={page}",
                                   stop_at=stop_at)
            results = rows["standings"]["results"]
            if results:
                r = rng.choice(results)
                sampled.append({"entry": r["entry"], "rank_at_selection": r["rank"], "group": "sampled"})
        managers = top + sampled
        write_atomic(path, json.dumps({"selected_at": utcnow().isoformat(), "total_players": boot["total_players"],
                                       "managers": managers}, indent=1).encode())
        log.info("%s: selected %d top + %d sampled managers", season.name, len(top), len(sampled))
    ids = [m["entry"] for m in managers]
    return ids + [i for i in EXTRA_MANAGERS if i not in ids], True


# --------------------------------------------------------------------------- captures

class CaptureAborted(Exception):
    pass


def fetch_capture(client, capture_dir, kind, gw, events, managers, errors, stop_at=None):
    consecutive_failures = 0

    def get(path, name):
        """Save one file; give up on the capture after a run of failures (FPL down or blocking us),
        so one pass cannot stall for hours. The next pass resumes it."""
        nonlocal consecutive_failures
        outcome = save(client, capture_dir, path, name, errors, stop_at)
        if outcome == "failed":
            consecutive_failures += 1
        elif outcome != "skipped":  # files already on disk say nothing about FPL right now
            consecutive_failures = 0
        if consecutive_failures >= MAX_CONSECUTIVE_FAILURES:
            raise CaptureAborted(f"{consecutive_failures} requests in a row failed")

    get("bootstrap-static/", "bootstrap-static")
    if kind == "pre":
        get("fixtures/", "fixtures")
        boot_file = capture_dir / "bootstrap-static.json.gz"
        elements = []
        if boot_file.exists():  # else: already in errors, so the capture retries next pass
            try:
                elements = json.loads(gzip.decompress(boot_file.read_bytes()))["elements"]
            except (OSError, ValueError, KeyError, TypeError) as e:  # bad body: refetch next pass
                boot_file.unlink()
                errors.append({"path": "bootstrap-static/", "error": f"malformed: {e}"})
        for e in elements:
            get(f"element-summary/{e['id']}/", f"element-summary/{e['id']}")
        last_gw = max((ev["id"] for ev in events if parse_time(ev["deadline_time"]) < utcnow()), default=None)
        for m in managers:
            get(f"entry/{m}/", f"entry/{m}/entry")
            get(f"entry/{m}/history/", f"entry/{m}/history")
            get(f"entry/{m}/transfers/", f"entry/{m}/transfers")
            if last_gw:
                get(f"entry/{m}/event/{last_gw}/picks/", f"entry/{m}/picks-gw{last_gw}")
    elif kind == "post":
        for m in managers:
            get(f"entry/{m}/event/{gw}/picks/", f"entry/{m}/picks-gw{gw}")
            get(f"entry/{m}/transfers/", f"entry/{m}/transfers")
    elif kind == "results":
        get(f"event/{gw}/live/", f"event-{gw}-live")
        get(f"fixtures/?event={gw}", f"fixtures-gw{gw}")
    else:
        raise ValueError(kind)


def run_capture(client, season, kind, gw, events, managers, stop_at=None, managers_error=None):
    """Run (or resume) one capture into <season>/gwNN/<kind>/.

    Marked done only when every request succeeded (404s, e.g. a deleted team, are accepted).
    Otherwise an .incomplete marker counts attempts and the next pass fetches only what is
    missing; after MAX_ATTEMPTS it is marked done with its errors listed. A pre capture still
    running at stop_at (the deadline) stops and is recorded as a partial gap. managers=None
    means the manager list could not be loaded: everything else is fetched and the capture
    stays incomplete, so the manager files are fetched on a later pass.
    """
    capture_dir = season.gw_dir(gw) / kind
    incomplete = season.marker(gw, kind, "incomplete")
    attempts = 1 + (json.loads(incomplete.read_text())["attempts"] if incomplete.exists() else 0)
    started, before, errors = utcnow(), client.requests, []
    if managers is None:
        errors.append({"path": "managers.json", "error": f"manager list unavailable: {managers_error}"})
        managers = []
    log.info("capture %s gw%d: start, attempt %d (%d managers)", kind, gw, attempts, len(managers))
    try:
        fetch_capture(client, capture_dir, kind, gw, events, managers, errors, stop_at)
    except DeadlinePassed:
        season.record_gap(gw, kind, "deadline passed mid-capture")
        incomplete.unlink(missing_ok=True)
        return
    except CaptureAborted as e:
        log.warning("capture %s gw%d: stopped early, %s", kind, gw, e)
        errors.append({"path": "*", "error": f"aborted: {e}"})
    failed = [e for e in errors if e["error"] != "404"]
    info = {"kind": kind, "gw": gw, "season": season.name, "started": started.isoformat(),
            "finished": utcnow().isoformat(), "attempts": attempts, "requests": client.requests - before,
            "managers": len(managers), "errors": errors}
    if failed and attempts < MAX_ATTEMPTS:
        write_atomic(incomplete, json.dumps(info, indent=1).encode())
        log.warning("capture %s gw%d: %d failed requests, will retry next pass", kind, gw, len(failed))
        return
    write_atomic(season.marker(gw, kind), json.dumps(info, indent=1).encode())
    incomplete.unlink(missing_ok=True)
    log.info("capture %s gw%d: done, %d requests, %d errors", kind, gw, info["requests"], len(errors))


# --------------------------------------------------------------------------- scheduling

def default_start_gw(events):
    for flag in ("is_current", "is_next"):
        for e in events:
            if e[flag]:
                return e["id"]
    return events[0]["id"]


def due_tasks(events, now, done, start_gw, pre_hours=PRE_HOURS, post_hours=POST_HOURS):
    """What to do now: a list of (action, gw, kind) with action 'capture' or 'gap'.

    done(gw, kind) -> bool says whether a capture (or gap) is already recorded.
    """
    tasks = []
    for e in events:
        gw = e["id"]
        if gw < start_gw or not e.get("deadline_time"):
            continue
        deadline = parse_time(e["deadline_time"])
        if not done(gw, "pre"):
            if deadline - dt.timedelta(hours=pre_hours) <= now < deadline:
                tasks.append(("capture", gw, "pre"))
            elif now >= deadline:
                tasks.append(("gap", gw, "pre"))
        if now >= deadline + dt.timedelta(hours=post_hours) and not done(gw, "post"):
            tasks.append(("capture", gw, "post"))
        if e.get("finished") and e.get("data_checked") and not done(gw, "results"):
            tasks.append(("capture", gw, "results"))
    # pre captures cannot be recovered after the deadline, so they go before any catch-up work
    return sorted(tasks, key=lambda t: t[2] != "pre")


def heartbeat(status):
    write_atomic(DATA_DIR / "heartbeat.json", json.dumps({"time": utcnow().isoformat(), **status}).encode())


def tick(client):
    events = client.get_json("bootstrap-static/")["events"]
    season = Season(season_of(events))
    start_gw = season.start_gw(events)
    deadlines = {e["id"]: parse_time(e["deadline_time"]) for e in events if e.get("deadline_time")}
    tasks = due_tasks(events, utcnow(), season.is_done, start_gw)
    # Selecting managers (~100 requests) must not eat into a pre capture's window.
    pre_deadlines = [deadlines[gw] for action, gw, kind in tasks if action == "capture" and kind == "pre"]
    selection_stop = min(pre_deadlines) - dt.timedelta(minutes=SELECTION_MARGIN_MINUTES) if pre_deadlines else None
    state = {"managers": None, "ready": False, "error": None}
    failures, ran = [], []

    def managers():
        """Load (or select) the managers once per pass; a failure leaves captures incomplete."""
        if state["managers"] is None and state["error"] is None:
            try:
                state["managers"], state["ready"] = load_or_build_managers(client, season, stop_at=selection_stop)
            except DeadlinePassed:
                state["error"] = "no time left to select managers before the deadline"
                log.warning("%s; pre runs without them", state["error"])
            except Exception as e:
                log.exception("could not load the manager list")
                state["error"] = str(e)
                failures.append(f"managers: {e}")
        return state["managers"]

    for action, gw, kind in tasks:
        try:  # one failing task must not block the others
            if action == "gap":
                season.record_gap(gw, kind, "missed: deadline passed before the capture ran")
                continue
            ids = [] if kind == "results" else managers()
            if kind == "post" and ids is not None and not state["ready"]:
                # recoverable later: wait for the full manager list rather than mark it done without it
                log.info("post gw%d waits until managers are selected (standings not ready)", gw)
                continue
            run_capture(client, season, kind, gw, events, ids,
                        stop_at=deadlines[gw] if kind == "pre" else None, managers_error=state["error"])
            ran.append(f"{kind} gw{gw}")
        except Exception as e:
            log.exception("%s gw%d failed", kind, gw)
            failures.append(f"{kind} gw{gw}: {e}")
    if not pre_deadlines and not (season.root / "managers.json").exists():
        selection_stop = None
        managers()  # select as soon as the standings exist, outside any pre window
    nxt = next((e for e in events if e["is_next"]), None)
    return {"ok": not failures, "season": season.name, "start_gw": start_gw, "ran": ran, "failures": failures,
            "next_gw": nxt and nxt["id"], "next_deadline": nxt and nxt["deadline_time"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd")
    sub.add_parser("run", help="loop forever (default)")
    sub.add_parser("once", help="run one scheduling pass and exit")
    cap = sub.add_parser("capture", help="force one capture now (current season, no deadline cut-off)")
    cap.add_argument("kind", choices=["pre", "post", "results"])
    cap.add_argument("gw", type=int)
    args = parser.parse_args()

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout),
                                  logging.FileHandler(DATA_DIR / "collector.log")])
    client = Client()

    if args.cmd == "capture":
        events = client.get_json("bootstrap-static/")["events"]
        season = Season(season_of(events))
        run_capture(client, season, args.kind, args.gw, events, load_or_build_managers(client, season)[0])
        return
    while True:
        try:
            heartbeat(tick(client))
        except Exception as e:
            log.exception("pass failed")
            heartbeat({"ok": False, "error": str(e)})
        if args.cmd == "once":
            return
        time.sleep(CHECK_MINUTES * 60)


if __name__ == "__main__":
    main()
