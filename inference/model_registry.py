"""
Finds and loads the model artifact produced by training/train.py.

train.py writes a `latest.txt` pointer file next to the model artifacts
every time it saves a new one — that's the source of truth here. Falls
back to picking the newest .joblib by filename (which embeds a sortable
UTC timestamp) if the pointer is missing.
"""
from pathlib import Path
from typing import Optional

import joblib

from common import config


def latest_model_path(model_dir: Optional[Path] = None) -> Path:
    model_dir = Path(model_dir or config.MODEL_DIR)
    pointer = model_dir / "latest.txt"
    if pointer.exists():
        name = pointer.read_text().strip()
        candidate = model_dir / name
        if candidate.exists():
            return candidate
    candidates = sorted(model_dir.glob("btc_model_*.joblib"))
    if not candidates:
        raise FileNotFoundError(
            f"No trained model found in {model_dir}. Run training/train.py first."
        )
    return candidates[-1]  # filenames are sortable by trained_at timestamp


def load_latest(model_dir: Optional[Path] = None) -> dict:
    path = latest_model_path(model_dir)
    artifact = joblib.load(path)
    artifact["_path"] = str(path)
    return artifact
