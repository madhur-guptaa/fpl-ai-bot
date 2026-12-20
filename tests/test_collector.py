"""Scheduling logic of the data collector (no network)."""
import datetime as dt
import gzip
import json

import pytest

from collector import collector as c

DEADLINE = "2026-12-26T11:00:00Z"
D = c.parse_time(DEADLINE)


def event(gw=17, finished=False, data_checked=False, deadline=DEADLINE):
    return {"id": gw, "deadline_time": deadline, "finished": finished, "data_checked": data_checked,
            "is_current": False, "is_next": False}


def tasks(events, now, done=(), start_gw=1):
    return c.due_tasks(events, now, lambda gw, kind: (gw, kind) in done, start_gw, pre_hours=3, post_hours=1)


def test_nothing_due_long_before_deadline():
    assert tasks([event()], D - dt.timedelta(hours=5)) == []


def test_pre_due_inside_window():
    assert tasks([event()], D - dt.timedelta(hours=2)) == [("capture", 17, "pre")]


def test_pre_not_repeated_once_done():
    assert tasks([event()], D - dt.timedelta(hours=2), done={(17, "pre")}) == []


def test_missed_pre_is_a_gap_and_post_waits_an_hour():
    assert tasks([event()], D + dt.timedelta(minutes=30)) == [("gap", 17, "pre")]


def test_post_catches_up_after_deadline():
    assert tasks([event()], D + dt.timedelta(days=2), done={(17, "pre")}) == [("capture", 17, "post")]


def test_results_need_finished_and_data_checked():
    now = D + dt.timedelta(days=4)
    done = {(17, "pre"), (17, "post")}
    assert tasks([event(finished=True)], now, done) == []
    assert tasks([event(finished=True, data_checked=True)], now, done) == [("capture", 17, "results")]


def test_gameweeks_before_start_are_ignored():
    assert tasks([event(gw=15, finished=True, data_checked=True)], D, start_gw=16) == []


def test_sample_pages_spread_and_skip_top():
    pages = c.sample_pages(total_players=11_000_000, n=100, skip_top=100)
    assert len(pages) == 100
    assert min(pages) > 2 and max(pages) <= 220_000
    assert sum(p < 1000 for p in pages) >= 15 and sum(p > 50_000 for p in pages) >= 40


# --------------------------------------------------------------------------- captures (fake client)


class FakeClient:
    """Serves a minimal bootstrap; paths in `failing` raise, paths in `missing` 404."""

    def __init__(self, failing=(), missing=(), late=(), elements=2, events=()):
        self.failing = failing if callable(failing) else set(failing)
        self.missing, self.late = set(missing), set(late)
        self.elements, self.events, self.requests, self.fetched = elements, list(events), 0, []
        self.standings = []  # no ranks yet, as before the first gameweek is scored

    def get_json(self, path, stop_at=None):
        return json.loads(self.get_bytes(path, stop_at))

    def get_bytes(self, path, stop_at=None):
        c.check_deadline(stop_at)
        self.requests += 1
        self.fetched.append(path)
        if path in self.late:  # a retry that would have finished after the deadline
            raise c.DeadlinePassed()
        if callable(self.failing):
            if self.failing(path):
                raise ConnectionError("FPL is being updated")
        elif path in self.failing:
            raise ConnectionError("FPL is being updated")
        if path in self.missing:
            raise c.NotFound(path)
        if path == "bootstrap-static/":
            return json.dumps({"elements": [{"id": i} for i in range(1, self.elements + 1)],
                               "events": self.events}).encode()
        if path.startswith("leagues-classic/"):
            return json.dumps({"standings": {"results": self.standings}}).encode()
        return b"{}"


@pytest.fixture
def season(tmp_path, monkeypatch):
    monkeypatch.setattr(c, "DATA_DIR", tmp_path)
    return c.Season("2026-27")


EVENTS = [event(gw=16, deadline="2026-12-19T11:00:00Z"), event(gw=17)]


def test_season_of_uses_first_deadline_year():
    assert c.season_of([event(deadline="2026-08-15T10:00:00Z"), event()]) == "2026-27"
    assert c.season_of([event(deadline="2099-08-15T10:00:00Z")]) == "2099-00"


def test_failed_requests_leave_capture_incomplete_then_retry_only_missing(season):
    flaky = FakeClient(failing={"element-summary/2/"})
    c.run_capture(flaky, season, "pre", 17, EVENTS, [5])
    assert not season.is_done(17, "pre")
    assert json.loads(season.marker(17, "pre", "incomplete").read_text())["attempts"] == 1

    healthy = FakeClient()
    c.run_capture(healthy, season, "pre", 17, EVENTS, [5])
    assert season.is_done(17, "pre") and not season.marker(17, "pre", "incomplete").exists()
    assert healthy.fetched == ["element-summary/2/"]  # everything else was already on disk


def test_404s_do_not_block_done(season):
    c.run_capture(FakeClient(missing={"entry/5/event/17/picks/"}), season, "post", 17, EVENTS, [5])
    assert season.is_done(17, "post")


def test_gives_up_after_max_attempts(season, monkeypatch):
    monkeypatch.setattr(c, "MAX_ATTEMPTS", 2)
    for _ in range(2):
        c.run_capture(FakeClient(failing={"event/17/live/"}), season, "results", 17, EVENTS, [])
    info = json.loads(season.marker(17, "results").read_text())
    assert info["attempts"] == 2 and info["errors"]


def test_missing_bootstrap_does_not_crash_pre(season):
    c.run_capture(FakeClient(failing={"bootstrap-static/"}), season, "pre", 17, EVENTS, [5])
    assert season.marker(17, "pre", "incomplete").exists()


def test_pre_stops_at_deadline_and_records_partial_gap(season):
    client = FakeClient()
    past = c.utcnow() - dt.timedelta(seconds=1)
    c.run_capture(client, season, "pre", 17, EVENTS, [5], stop_at=past)
    assert client.fetched == []
    gap = json.loads(season.marker(17, "pre", "gap").read_text())
    assert season.is_done(17, "pre") and gap["reason"] == "deadline passed mid-capture"


def test_seasons_have_separate_markers(season):
    c.run_capture(FakeClient(), season, "results", 17, EVENTS, [])
    assert season.is_done(17, "results")
    assert not c.Season("2027-28").is_done(17, "results")


def test_client_refuses_to_start_a_request_after_the_deadline():
    with pytest.raises(c.DeadlinePassed):
        c.Client().get_bytes("bootstrap-static/", stop_at=c.utcnow() - dt.timedelta(seconds=1))


def test_response_arriving_after_deadline_is_not_kept(season):
    c.run_capture(FakeClient(late={"element-summary/2/"}), season, "pre", 17, EVENTS, [5])
    pre = season.gw_dir(17) / "pre"
    assert (pre / "element-summary/1.json.gz").exists()
    assert not (pre / "element-summary/2.json.gz").exists()
    assert json.loads(season.marker(17, "pre", "gap").read_text())["partial_data"] is True


def test_pre_runs_before_catch_up_work():
    events = [event(gw=16, finished=True, data_checked=True, deadline="2026-12-19T11:00:00Z"), event(gw=17)]
    due = tasks(events, D - dt.timedelta(hours=1))
    assert due.index(("capture", 17, "pre")) < due.index(("capture", 16, "results"))


def test_capture_stops_after_a_run_of_failures(season):
    client = FakeClient(failing=lambda path: path.startswith("element-summary/"), elements=50)
    c.run_capture(client, season, "pre", 17, EVENTS, [5])
    assert len(client.fetched) == 2 + c.MAX_CONSECUTIVE_FAILURES  # bootstrap, fixtures, then 5 failures
    assert season.marker(17, "pre", "incomplete").exists()


def test_without_managers_pre_still_saves_the_rest_and_stays_incomplete(season):
    c.run_capture(FakeClient(), season, "pre", 17, EVENTS, None, managers_error="standings 500")
    assert (season.gw_dir(17) / "pre" / "element-summary/2.json.gz").exists()
    assert season.marker(17, "pre", "incomplete").exists()


def test_failed_manager_list_does_not_block_results(season, monkeypatch):
    events = [event(gw=16, finished=True, data_checked=True, deadline="2026-12-19T11:00:00Z"),
              event(gw=17)]
    events[1]["is_next"] = True
    for kind in ("pre", "post"):
        c.write_atomic(season.marker(16, kind), b"{}")
    c.write_atomic(season.root / "start_gw", b"16")
    monkeypatch.setattr(c, "season_of", lambda ev: "2026-27")
    monkeypatch.setattr(c, "utcnow", lambda: D - dt.timedelta(hours=1))
    calls = []

    def broken(client, s, stop_at=None):
        calls.append(1)
        raise ConnectionError("standings down")

    monkeypatch.setattr(c, "load_or_build_managers", broken)
    status = c.tick(FakeClient(events=events))
    assert season.is_done(16, "results")                 # did not need managers
    assert season.marker(17, "pre", "incomplete").exists()  # everything but managers fetched
    assert len(calls) == 1 and not status["ok"]


def tick_at(season, monkeypatch, now, events, client):
    c.write_atomic(season.root / "start_gw", str(events[0]["id"]).encode())
    monkeypatch.setattr(c, "season_of", lambda ev: "2026-27")
    monkeypatch.setattr(c, "utcnow", lambda: now)
    monkeypatch.setattr(c, "EXTRA_MANAGERS", [5])
    return c.tick(client)


def test_gw1_post_waits_for_standings_and_pre_uses_extra_managers(season, monkeypatch):
    gw1 = event(gw=1)
    tick_at(season, monkeypatch, D - dt.timedelta(hours=1), [gw1], FakeClient(events=[gw1]))
    assert season.is_done(1, "pre")
    assert (season.gw_dir(1) / "pre" / "entry/5/history.json.gz").exists()

    status = tick_at(season, monkeypatch, D + dt.timedelta(hours=2), [gw1], FakeClient(events=[gw1]))
    assert not season.is_done(1, "post") and status["ran"] == []  # deferred, not marked done
    assert not (season.root / "managers.json").exists()


def test_manager_selection_does_not_run_into_the_pre_deadline(season, monkeypatch):
    gw17 = event(gw=17)
    client = FakeClient(events=[gw17])
    client.standings = [{"entry": i, "rank": i} for i in range(1, 51)]
    tick_at(season, monkeypatch, D - dt.timedelta(minutes=20), [gw17], client)  # inside the 30-min margin
    assert not any(path.startswith("leagues-classic/") for path in client.fetched)
    assert (season.gw_dir(17) / "pre" / "element-summary/2.json.gz").exists()
    assert season.marker(17, "pre", "incomplete").exists()


def test_malformed_saved_bootstrap_is_refetched_not_fatal(season):
    pre = season.gw_dir(17) / "pre"
    c.write_atomic(pre / "bootstrap-static.json.gz", gzip.compress(b'"The game is being updated."'))
    c.run_capture(FakeClient(), season, "pre", 17, EVENTS, [5])
    assert season.marker(17, "pre", "incomplete").exists()
    c.run_capture(FakeClient(), season, "pre", 17, EVENTS, [5])
    assert season.is_done(17, "pre") and (pre / "element-summary/2.json.gz").exists()


def test_client_retries_a_non_object_body(monkeypatch):
    bodies = [b'"The game is being updated."', b'{"ok": 1}']

    class Resp:
        def __init__(self, body): self.body = body
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def read(self): return self.body

    monkeypatch.setattr(c.urllib.request, "urlopen", lambda req, timeout: Resp(bodies.pop(0)))
    monkeypatch.setattr(c.time, "sleep", lambda s: None)
    assert json.loads(c.Client(rate=1000).get_bytes("bootstrap-static/")) == {"ok": 1}
