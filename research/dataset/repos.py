"""Dated files from the two public FPL dataset repos, read from their git history."""
import io
import subprocess
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import List, Optional, Tuple

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "research"
REPOS = {
    "vaastav": "https://github.com/vaastav/Fantasy-Premier-League",
    "core": "https://github.com/olbauday/FPL-Core-Insights",
}


def _git(repo: str, *args: str) -> bytes:
    return subprocess.run(["git", "-C", str(DATA_DIR / "repos" / repo), *args],
                          check=True, capture_output=True).stdout


def update_clones() -> None:
    """Clone (history only; file contents are fetched when read) or update both repos."""
    for name, url in REPOS.items():
        path = DATA_DIR / "repos" / name
        if path.exists():
            _git(name, "fetch", "-q", "origin", "HEAD")
            _git(name, "update-ref", "HEAD", "FETCH_HEAD")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(["git", "clone", "-q", "--filter=blob:none", "--no-checkout", url, str(path)], check=True)
    commits.cache_clear()
    list_dir.cache_clear()


@lru_cache(maxsize=None)
def commits(repo: str, path: str) -> Tuple[Tuple[datetime, str], ...]:
    """(commit time in UTC, sha) of every commit that changed `path`, oldest first."""
    lines = _git(repo, "log", "--format=%ct %H", "--", path).decode().split("\n")
    pairs = (line.split() for line in lines if line)
    return tuple(sorted((datetime.fromtimestamp(int(t), timezone.utc), sha) for t, sha in pairs))


def last_commit_before(repo: str, path: str, when: datetime) -> Optional[Tuple[datetime, str]]:
    earlier = [c for c in commits(repo, path) if c[0] < when]
    return earlier[-1] if earlier else None


@lru_cache(maxsize=None)
def list_dir(repo: str, sha: str, path: str) -> List[str]:
    out = _git(repo, "ls-tree", "-z", "--name-only", sha, path.rstrip("/") + "/").decode()
    return [p.rsplit("/", 1)[-1] for p in out.split("\0") if p]


def read_csv(repo: str, sha: str, path: str) -> pd.DataFrame:
    """The file as it was at commit `sha`. A few old files have stray bytes or malformed rows."""
    return pd.read_csv(io.BytesIO(_git(repo, "show", f"{sha}:{path}")), encoding="utf-8",
                       encoding_errors="replace", on_bad_lines="warn", low_memory=False)
