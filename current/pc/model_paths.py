"""Locate hand models and check their bytes without deserializing checkpoints."""
import hashlib
import json
from pathlib import Path

BASE = Path(__file__).resolve().parents[1] / "Models"
# A fresh checkout includes the manifest before any local assets are linked.
MANIFEST = BASE / "manifest.json"
if not MANIFEST.is_file():
    MANIFEST = BASE.parents[1] / "Models" / "manifest.json"
MODELS = json.loads(MANIFEST.read_text(encoding="utf-8"))


def model_path(name):
    record = MODELS[name]
    path = BASE / record["path"]
    if name == "mediapipe" and not path.exists():
        path = BASE.parent / "References/hand_landmarker.task"
    with path.open("rb") as stream:
        sha = hashlib.file_digest(stream, "sha256").hexdigest()
    if sha != record["sha256"]:
        raise ValueError(f"SHA-256 mismatch: {path}")
    return path


if __name__ == "__main__":
    for key in MODELS:
        print(key, model_path(key))
