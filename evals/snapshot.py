"""
Freeze everything one evaluation needs: the database, the vector index and a manager's
squad context. Every model is then scored on identical inputs, offline, so differences
come from the model and not from a price change or a new gameweek.

    python -m evals.snapshot --team-id 1234567 --name gw15

Run the data refresh (main.py option 2) first. Snapshots contain your squad and rank,
so evals/snapshots/ is git-ignored.
"""
import argparse
import json
import shutil
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

from fpl_bot import config, utils

SNAPSHOT_ROOT = Path(config.PROJECT_ROOT) / "evals" / "snapshots"
INDEX_FILES = {
    "faiss_index.bin": "FAISS_INDEX_PATH",
    "documents.pkl": "DOCUMENTS_PATH",
    "metadata.pkl": "METADATA_PATH",
}


@dataclass
class Snapshot:
    path: Path
    current_gw: int
    next_gw: int
    user_team: Dict[str, Any]
    user_team_list: str
    user_context: str


def _json_default(value):
    """numpy scalars -> Python numbers."""
    return value.item() if hasattr(value, "item") else str(value)


def create_snapshot(team_id: int, name: str) -> Path:
    from fpl_bot import assistant  # heavy import (UI, embeddings): only when snapshotting

    out = SNAPSHOT_ROOT / name
    if out.exists():
        raise FileExistsError(f"Snapshot '{out}' already exists. Pick another --name.")

    current_gw, next_gw = utils.get_current_gw(), utils.get_next_gw()
    user_team, user_team_list, user_context = assistant.load_team_state(team_id)

    out.mkdir(parents=True)
    with sqlite3.connect(config.DB_NAME) as src, sqlite3.connect(out / "fpl_data.db") as dst:
        src.backup(dst)  # consistent copy even if the DB is open elsewhere
    for filename, config_attr in INDEX_FILES.items():
        shutil.copy2(getattr(config, config_attr), out / filename)

    (out / "snapshot.json").write_text(json.dumps({
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "current_gw": current_gw,
        "next_gw": next_gw,
        "user_team": user_team,
        "user_team_list": user_team_list,
        "user_context": user_context,
    }, indent=2, default=_json_default))
    return out


def load_snapshot(path: str) -> Snapshot:
    """
    Point the app's config at the snapshot's DB and index files and pin the gameweek,
    so nothing reads live data. Call before any service is instantiated.
    """
    snap_dir = Path(path)
    data = json.loads((snap_dir / "snapshot.json").read_text())

    config.DB_NAME = str(snap_dir / "fpl_data.db")
    for filename, config_attr in INDEX_FILES.items():
        setattr(config, config_attr, str(snap_dir / filename))
    utils.get_current_gw = lambda: data["current_gw"]
    utils.get_next_gw = lambda: data["next_gw"]

    # The squad list is formatting (code under test), so rebuild it from the frozen data
    # rather than replay the string saved when the snapshot was taken.
    return Snapshot(path=snap_dir, current_gw=data["current_gw"], next_gw=data["next_gw"],
                    user_team=data["user_team"], user_team_list=utils.format_squad_list(data["user_team"]["player_data"]),
                    user_context=data["user_context"])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--team-id", type=int, required=True, help="FPL team (entry) ID to snapshot")
    parser.add_argument("--name", required=True, help="Snapshot name, e.g. gw15")
    args = parser.parse_args()
    out = create_snapshot(args.team_id, args.name)
    print(f"✅ Snapshot saved to {out}")


if __name__ == "__main__":
    main()
