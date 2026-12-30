"""Restore pinned reference checkouts. Never reset or update an existing source tree."""
import hashlib
import json
from pathlib import Path
import subprocess
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / "References"
MODEL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
SHA = "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1"


def git(path, *args):
    return subprocess.check_output(["git", "-C", str(path), *args], text=True).strip()


def main():
    for entry in json.loads((ROOT / "docs/upstream.lock.json").read_text(encoding="utf-8")):
        path = REF / "upstream" / entry["name"]
        commit = entry["commit"]
        if not path.exists():
            path.mkdir(parents=True)
            git(path, "init", "-q")
            git(path, "remote", "add", "origin", entry["url"])
        if not (path / ".git").is_dir() or git(path, "remote", "get-url", "origin") != entry["url"]:
            raise RuntimeError(f"Unexpected checkout at {path}")
        if git(path, "status", "--porcelain"):
            raise RuntimeError(f"Preserving local edits at {path}")
        if git(path, "rev-parse", "--revs-only", "HEAD") == "":
            git(path, "fetch", "--depth=1", "origin", commit)
            git(path, "checkout", "-q", "--detach", commit)
        if git(path, "rev-parse", "HEAD") != commit:
            raise RuntimeError(f"Unexpected revision at {path}")
        if entry["name"] == "mtofalib":
            sub = path / "include/VL53L5CX_I2C_DRIVER"
            if not (sub / ".git").exists():
                git(path, "submodule", "update", "--init", "--depth", "1")
            if git(sub, "rev-parse", "HEAD") != "4cf5c1f33a87ca78135e031e9166402a183984c8":
                raise RuntimeError("Unexpected mtofalib driver")
        print(path.name, commit[:12])
    target = ROOT / "Models/mediapipe/hand_landmarker.task"
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        legacy = REF / target.name
        if legacy.exists():
            data = legacy.read_bytes()
        else:
            with urllib.request.urlopen(MODEL, timeout=60) as response:
                data = response.read()
        if hashlib.sha256(data).hexdigest() != SHA:
            raise RuntimeError("Unexpected model download")
        with target.open("xb") as file:
            file.write(data)
    if hashlib.sha256(target.read_bytes()).hexdigest() != SHA:
        raise RuntimeError("Unexpected local model")
    print(target.name, SHA)


if __name__ == "__main__":
    main()
