"""Scheduling logic of the data collector (no network)."""
import datetime as dt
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

    def __init__(self, failing=(), missing=()):
        self.failing, self.missing, self.requests, self.fetched = set(failing), set(missing), 0, []

    def get_bytes(self, path):
        self.requests += 1
        self.fetched.append(path)
        if path in self.failing:
            raise ConnectionError("FPL is being updated")
        if path in self.missing:
            raise c.NotFound(path)
        if path == "bootstrap-static/":
            return json.dumps({"elements": [{"id": 1}, {"id": 2}], "events": []}).encode()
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
