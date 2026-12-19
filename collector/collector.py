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
resumes where it stopped instead of starting over. Standard library only.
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
START_GW = int(os.environ["START_GW"]) if os.environ.get("START_GW") else None

log = logging.getLogger("collector")


# --------------------------------------------------------------------------- HTTP

class NotFound(Exception):
    pass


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

    def get_bytes(self, path):
        """GET API + path. Retries 429/5xx/network errors with backoff; 404 raises NotFound."""
        url = f"{API}/{path}"
        for attempt in range(self.retries + 1):
            self._throttle()
            self.requests += 1
            try:
                req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
                with urllib.request.urlopen(req, timeout=30) as resp:
                    body = resp.read()
                json.loads(body)  # FPL serves an HTML/text page while "the game is being updated"
                return body
            except urllib.error.HTTPError as e:
                if e.code == 404:
                    raise NotFound(path) from None
                if e.code not in (429, 500, 502, 503, 504) or attempt == self.retries:
                    raise
                reason = f"HTTP {e.code}"
            except (urllib.error.URLError, TimeoutError, ConnectionError, json.JSONDecodeError) as e:
                if attempt == self.retries:
                    raise
                reason = type(e).__name__
            backoff = min(300, 5 * 2 ** attempt) + random.uniform(0, 2)
            log.warning("%s on %s, retry %d in %.0fs", reason, path, attempt + 1, backoff)
            time.sleep(backoff)

    def get_json(self, path):
        return json.loads(self.get_bytes(path))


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


def gw_dir(gw):
    return DATA_DIR / f"gw{gw:02d}"


def marker(gw, kind, suffix="done"):
    return gw_dir(gw) / f"{kind}.{suffix}"


def save(client, capture_dir: Path, path: str, name: str, errors: list):
    """Fetch path into capture_dir/name.json.gz unless it is already there (resume)."""
    target = capture_dir / f"{name}.json.gz"
    if target.exists():
        return
    try:
        write_atomic(target, gzip.compress(client.get_bytes(path)))
    except NotFound:
        errors.append({"path": path, "error": "404"})
    except Exception as e:  # keep going; one bad endpoint should not lose the capture
        log.error("failed %s: %s", path, e)
        errors.append({"path": path, "error": str(e)})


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


def load_or_build_managers(client):
    """The tracked managers, chosen once and frozen so weeks are comparable."""
    path = DATA_DIR / "managers.json"
    if path.exists():
        managers = json.loads(path.read_text())
    else:
        boot = client.get_json("bootstrap-static/")
        rng = random.Random(17)
        top, sampled = [], []
        for page in range(1, math.ceil(TOP_MANAGERS / PAGE_SIZE) + 1):
            rows = client.get_json(f"leagues-classic/{OVERALL_LEAGUE}/standings/?page_standings={page}")
            top += [{"entry": r["entry"], "rank_at_selection": r["rank"], "group": "top"}
                    for r in rows["standings"]["results"]]
        top = top[:TOP_MANAGERS]
        for page in sample_pages(boot["total_players"], SAMPLED_MANAGERS, TOP_MANAGERS):
            rows = client.get_json(f"leagues-classic/{OVERALL_LEAGUE}/standings/?page_standings={page}")
            results = rows["standings"]["results"]
            if results:
                r = rng.choice(results)
                sampled.append({"entry": r["entry"], "rank_at_selection": r["rank"], "group": "sampled"})
        managers = {"selected_at": utcnow().isoformat(), "total_players": boot["total_players"],
                    "managers": top + sampled}
        write_atomic(path, json.dumps(managers, indent=1).encode())
        log.info("selected %d top + %d sampled managers", len(top), len(sampled))
    ids = [m["entry"] for m in managers["managers"]]
    return ids + [i for i in EXTRA_MANAGERS if i not in ids]


# --------------------------------------------------------------------------- captures

def run_capture(client, kind, gw, events, managers):
    """Run one capture into gwNN/<kind>/, resuming a partial one, then write the done marker."""
    capture_dir = gw_dir(gw) / kind
    started = utcnow()
    before = client.requests
    errors = []
    log.info("capture %s gw%d: start (%d managers)", kind, gw, len(managers))

    save(client, capture_dir, "bootstrap-static/", "bootstrap-static", errors)
    if kind == "pre":
        save(client, capture_dir, "fixtures/", "fixtures", errors)
        boot = json.loads(gzip.decompress((capture_dir / "bootstrap-static.json.gz").read_bytes()))
        for e in boot["elements"]:
            save(client, capture_dir, f"element-summary/{e['id']}/", f"element-summary/{e['id']}", errors)
        last_gw = max((ev["id"] for ev in events if parse_time(ev["deadline_time"]) < utcnow()), default=None)
        for m in managers:
            save(client, capture_dir, f"entry/{m}/", f"entry/{m}/entry", errors)
            save(client, capture_dir, f"entry/{m}/history/", f"entry/{m}/history", errors)
            save(client, capture_dir, f"entry/{m}/transfers/", f"entry/{m}/transfers", errors)
            if last_gw:
                save(client, capture_dir, f"entry/{m}/event/{last_gw}/picks/", f"entry/{m}/picks-gw{last_gw}", errors)
    elif kind == "post":
        for m in managers:
            save(client, capture_dir, f"entry/{m}/event/{gw}/picks/", f"entry/{m}/picks-gw{gw}", errors)
            save(client, capture_dir, f"entry/{m}/transfers/", f"entry/{m}/transfers", errors)
    elif kind == "results":
        save(client, capture_dir, f"event/{gw}/live/", f"event-{gw}-live", errors)
        save(client, capture_dir, f"fixtures/?event={gw}", f"fixtures-gw{gw}", errors)
    else:
        raise ValueError(kind)

    info = {"kind": kind, "gw": gw, "started": started.isoformat(), "finished": utcnow().isoformat(),
            "requests": client.requests - before, "managers": len(managers), "errors": errors}
    write_atomic(marker(gw, kind), json.dumps(info, indent=1).encode())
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
    return tasks


def is_done(gw, kind):
    return marker(gw, kind).exists() or marker(gw, kind, "gap").exists()


def heartbeat(status):
    write_atomic(DATA_DIR / "heartbeat.json", json.dumps({"time": utcnow().isoformat(), **status}).encode())


def start_gw_for(events):
    path = DATA_DIR / "start_gw"
    if START_GW is not None:
        return START_GW
    if not path.exists():
        write_atomic(path, str(default_start_gw(events)).encode())
    return int(path.read_text())


def tick(client):
    events = client.get_json("bootstrap-static/")["events"]
    start_gw = start_gw_for(events)
    tasks = due_tasks(events, utcnow(), is_done, start_gw)
    managers = None
    for action, gw, kind in tasks:
        if action == "gap":
            log.warning("gap: missed the %s capture for gw%d (deadline passed)", kind, gw)
            partial = (gw_dir(gw) / kind).exists()  # a capture cut off by the deadline is kept, flagged partial
            write_atomic(marker(gw, kind, "gap"),
                         json.dumps({"recorded": utcnow().isoformat(), "partial_data": partial}).encode())
            continue
        managers = managers or load_or_build_managers(client)
        run_capture(client, kind, gw, events, managers)
    nxt = next((e for e in events if e["is_next"]), None)
    return {"start_gw": start_gw, "ran": [f"{k} gw{g}" for a, g, k in tasks if a == "capture"],
            "next_gw": nxt and nxt["id"], "next_deadline": nxt and nxt["deadline_time"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd")
    sub.add_parser("run", help="loop forever (default)")
    sub.add_parser("once", help="run one scheduling pass and exit")
    cap = sub.add_parser("capture", help="force one capture now")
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
        run_capture(client, args.kind, args.gw, events, load_or_build_managers(client))
        return
    while True:
        try:
            status = tick(client)
            heartbeat({"ok": True, **status})
        except Exception as e:
            log.exception("tick failed")
            heartbeat({"ok": False, "error": str(e)})
        if args.cmd == "once":
            return
        time.sleep(CHECK_MINUTES * 60)


if __name__ == "__main__":
    main()
