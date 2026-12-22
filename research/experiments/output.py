"""Where experiment results go."""
from pathlib import Path

from research.dataset.repos import DATA_DIR


def results_dir() -> Path:
    folder = DATA_DIR / "experiments"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def save_and_print(name: str, text: str) -> None:
    print(text)
    (results_dir() / name).write_text(text + "\n")
