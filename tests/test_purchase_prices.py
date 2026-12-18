import sqlite3

import pandas as pd
import pytest

from fpl_bot import utils


@pytest.fixture
def conn():
    c = sqlite3.connect(":memory:")
    pd.DataFrame({"player_id": [1, 2], "round": [1, 1], "value": [75, 50]}).to_sql("player_gameweek_stats", c)
    yield c
    c.close()


def _fake_fetch(responses):
    def fetch(url):
        for suffix, response in responses.items():
            if url.endswith(suffix):
                return response
        return {}
    return fetch


def test_transfer_price_beats_first_gameweek_price(monkeypatch, conn):
    monkeypatch.setattr(utils, "fetch_json", _fake_fetch({
        "/transfers/": [{"element_in": 1, "element_in_cost": 80, "event": 10, "time": "t"}],
        "/entry/7/": {"started_event": 1},
    }))
    assert utils._purchase_prices(7, [1, 2], {}, conn) == {1: 80, 2: 50}


def test_failed_transfer_fetch_returns_no_prices(monkeypatch, conn):
    """A failed fetch must not be read as 'no transfers' (player 1 was bought at 80, not 75)."""
    monkeypatch.setattr(utils, "fetch_json", _fake_fetch({"/transfers/": {}, "/entry/7/": {"started_event": 1}}))
    assert utils._purchase_prices(7, [1, 2], {}, conn) == {}


def test_preseason_stats_table_without_price_columns(monkeypatch):
    conn = sqlite3.connect(":memory:")
    pd.DataFrame(columns=["player_id", "goals_scored", "assists"]).to_sql("player_gameweek_stats", conn)
    monkeypatch.setattr(utils, "fetch_json", _fake_fetch({"/transfers/": [], "/entry/7/": {"started_event": 1}}))
    assert utils._purchase_prices(7, [1, 2], {}, conn) == {}
