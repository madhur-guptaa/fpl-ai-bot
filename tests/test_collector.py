"""Scheduling logic of the data collector (no network)."""
import datetime as dt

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
