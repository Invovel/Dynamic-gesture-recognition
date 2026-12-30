import json
from pathlib import Path

out = Path("build")
out.mkdir(exist_ok=True)
rows = []
for file in sorted(Path("Database/Mainview/labels").glob("*.json")):
    data = json.loads(file.read_text(encoding="utf-8-sig"))
    points = sorted(data["points"], key=lambda p: p["id"])
    assert [p["id"] for p in points] == list(range(15))
    for p in points:
        q = {"visible":255, "estimated":1, "derived":255, "derived_estimated":1}.get(p["state"],0)
        assert bool(q) == (p["x"] is not None and p["y"] is not None)
        rows.append(f'{p["x"] or 0} {p["y"] or 0} {q}')
(out/"points.txt").write_text("\n".join(rows))
print(len(rows)//15, "local frames")
