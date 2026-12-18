import sqlite3

import main
from fpl_bot import config


def test_historical_tables_need_rows(tmp_path, monkeypatch):
    db = tmp_path / "fpl.db"
    monkeypatch.setattr(config, "DB_NAME", str(db))
    assert not main.historical_tables_exist()                     # no database

    with sqlite3.connect(db) as conn:
        conn.execute(f"CREATE TABLE {config.DESTINATION_TABLE} (name TEXT)")
    assert not main.historical_tables_exist()                     # empty table left by a failed build

    with sqlite3.connect(db) as conn:
        conn.execute(f"INSERT INTO {config.DESTINATION_TABLE} VALUES ('Saka')")
    assert main.historical_tables_exist()
